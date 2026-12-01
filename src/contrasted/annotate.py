"""Annotate protein sequences using k-NN search in a vector index.

The pipeline is a chain of composable stages:

1. ``project`` -- project query embeddings through the head.
2. ``knn_vote`` -- search the reference index for annotations.
3. ``attach_tmalign_scores`` -- (optional) attach TM-align structural scores.
4. ``write_predictions_tsv`` -- atomically write the results as TSV.

``annotate`` composes these stages for cached or direct inputs.
"""

import csv
import json
import logging
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean, median

import numpy as np
import torch

from contrasted.concat import (
    concat_aa_di_rows,
    extract_3di_from_pdbs,
    extract_aa_and_3di_from_pdbs,
    read_3di_sequences,
    resolve_foldseek,
)
from contrasted.data import (
    EmbeddingStore,
    load_domain_ids_from_fasta,
    load_domain_lengths_from_fasta,
    read_fasta_sequences,
    resolve_store,
    validate_store_for_projection_head,
)
from contrasted.data_home import locate, registry
from contrasted.embed import EncodeConfig, ProstT5Encoder
from contrasted.projection import ProjectionHead, project
from contrasted.search import VectorIndex
from contrasted.utils import get_device, load_labels

logger = logging.getLogger(__name__)

UNKNOWN = "unknown"
MISSING_EMBEDDING = "missing_embedding"


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class Prediction:
    """One row of the annotation TSV."""

    query_id: str
    predicted_annotation: str
    nearest_domain: str | None = None
    distance: float | None = None
    length_ratio: float | None = None
    confidence: float | None = None
    true_annotation: str | None = None
    tm_score: float | None = None
    rmsd: float | None = None
    tm_coverage: float | None = None
    # Neighbour index used for structural rerank (top-1 DB row, or -1).
    top1_db_idx: int = field(default=-1, repr=False)


# ---------------------------------------------------------------------------
# Stage 1: k-NN vote
# ---------------------------------------------------------------------------


def _build_annotation_tables(
    index: VectorIndex,
    id_to_annotation: dict[str, int],
    idx_to_annotation: dict[int, str],
) -> tuple[np.ndarray, dict[int, str]]:
    """Encode each DB row as an int and return the decoder dict.

    If ``index.labels`` is populated, the index's own label strings are
    interned into a local int vocabulary. Otherwise each DB row's ``id`` is
    looked up in ``id_to_annotation`` and the external ``idx_to_annotation``
    is used as the decoder.

    Returns ``(row_to_ann_int, int_to_string)`` where ``row_to_ann_int[i]``
    is the annotation int for DB row ``i`` (``-1`` for unmapped rows).
    """
    if index.labels is not None:
        vocab: dict[str, int] = {}
        arr = np.array(
            [
                -1 if label is None else vocab.setdefault(label, len(vocab))
                for label in index.labels
            ],
            dtype=np.int64,
        )
        return arr, {v: k for k, v in vocab.items()}

    if index.ids is None:
        return np.full(len(index), -1, dtype=np.int64), dict(idx_to_annotation)

    arr = np.asarray(
        [id_to_annotation.get(db_id, -1) for db_id in index.ids],
        dtype=np.int64,
    )
    return arr, dict(idx_to_annotation)


def _decode(decoder: dict[int, str], ann_int: int) -> str:
    return UNKNOWN if ann_int < 0 else decoder.get(ann_int, UNKNOWN)


def _vote(row: np.ndarray) -> tuple[int, int]:
    """Majority-vote helper.

    ``row`` is a 1-D array of annotation indices (``-1`` for invalid).
    Returns ``(winner_ann_idx, vote_count)``. Ties broken by earliest
    (closest) occurrence.
    """
    valid = row[row >= 0]
    if valid.size == 0:
        return -1, 0
    counts = np.bincount(valid)
    max_count = counts.max()
    # Earliest-occurrence tiebreak: scan the row in order (closest neighbour
    # first) and return the first annotation whose count equals the max. Some
    # element always matches, so the loop is guaranteed to return.
    for ann in valid:
        if counts[ann] == max_count:
            return int(ann), int(max_count)
    raise AssertionError("unreachable: no annotation matched the max count")


def knn_vote(
    vectors: torch.Tensor,
    found_ids: list[str],
    missing_ids: list[str],
    index: VectorIndex,
    *,
    k: int,
    distance_cutoff: float,
    id_to_annotation: dict[str, int],
    idx_to_annotation: dict[int, str],
    search_chunk_size: int = 1024,
    min_length_ratio: float | None = None,
    query_lengths: Sequence[int] | None = None,
    db_chunk_size: int = 16384,
    _tables: tuple[np.ndarray, dict[int, str]] | None = None,
    _ref_lengths: np.ndarray | None = None,
) -> list[Prediction]:
    """Search the index and aggregate k-NN votes into ``Prediction``s.

    Missing queries are returned with ``predicted_annotation = 'missing_embedding'``;
    queries whose nearest neighbour exceeds ``distance_cutoff`` (or fails
    ``min_length_ratio``) are
    returned as ``'unknown'`` with confidence ``0.0``.
    """
    predictions: list[Prediction] = [
        Prediction(query_id=qid, predicted_annotation=MISSING_EMBEDDING)
        for qid in missing_ids
    ]

    if min_length_ratio is not None and not 0 <= min_length_ratio <= 1:
        raise ValueError("min_length_ratio must be between 0 and 1.")
    if min_length_ratio:
        if _ref_lengths is None:
            _ref_lengths = _index_lengths(index)
        if (
            query_lengths is None
            or len(query_lengths) != len(found_ids)
            or any(length <= 0 for length in query_lengths)
        ):
            raise ValueError(_LENGTH_ERROR)
    if not found_ids:
        return predictions

    similarities, neighbor_rows = index.search(
        vectors, k=k, query_chunk_size=search_chunk_size, db_chunk_size=db_chunk_size
    )
    distances = (1.0 - similarities).cpu().numpy()
    neighbor_rows_np = neighbor_rows.cpu().numpy()

    row_to_ann, decoder = _tables or _build_annotation_tables(
        index, id_to_annotation, idx_to_annotation
    )

    # (B, k) int array of annotation indices, -1 for invalid entries.
    ann_idx = np.where(
        neighbor_rows_np >= 0, row_to_ann[neighbor_rows_np.clip(min=0)], -1
    )
    # Mask out neighbours beyond the distance cutoff. A query whose nearest
    # neighbour already exceeds the cutoff has every entry masked to -1, so it
    # votes to UNKNOWN with confidence 0.0 through the general path below.
    ann_idx = np.where(distances > distance_cutoff, -1, ann_idx)

    top1_ratios: list[float | None] = [None] * len(found_ids)
    if min_length_ratio:
        q_lens = np.asarray(query_lengths, dtype=np.float64)[:, None]
        assert _ref_lengths is not None
        r_lens = _ref_lengths[neighbor_rows_np.clip(min=0)]
        ratios = np.minimum(q_lens, r_lens) / np.maximum(q_lens, r_lens)
        ann_idx = np.where(ratios < min_length_ratio, -1, ann_idx)
        top1_ratios = [round(r, 4) for r in ratios[:, 0].tolist()]

    index_ids = index.ids
    if k == 1:
        return predictions + [
            Prediction(
                query_id=did,
                predicted_annotation=_decode(decoder, ann),
                nearest_domain=index_ids[row]
                if index_ids is not None and row >= 0
                else None,
                distance=dist,
                length_ratio=ratio,
                confidence=float(ann >= 0),
                top1_db_idx=row,
            )
            for did, ann, dist, row, ratio in zip(
                found_ids,
                ann_idx[:, 0].tolist(),
                distances[:, 0].tolist(),
                neighbor_rows_np[:, 0].tolist(),
                top1_ratios,
                strict=True,
            )
        ]

    for j, query_id in enumerate(found_ids):
        winner, count = _vote(ann_idx[j])
        top1_row = int(neighbor_rows_np[j, 0])
        predictions.append(
            Prediction(
                query_id=query_id,
                predicted_annotation=_decode(decoder, winner),
                nearest_domain=index_ids[top1_row]
                if index_ids is not None and top1_row >= 0
                else None,
                distance=float(distances[j, 0]),
                length_ratio=top1_ratios[j],
                confidence=count / k if count else 0.0,
                top1_db_idx=top1_row,
            )
        )

    return predictions


def attach_true_annotations(
    predictions: list[Prediction],
    id_to_annotation: dict[str, int],
    idx_to_annotation: dict[int, str],
) -> None:
    """Populate ``Prediction.true_annotation`` in place from the label tables.

    Queries absent from ``id_to_annotation`` get ``true_annotation = None`` so
    metrics can exclude them rather than treating missing truth as the
    prediction sentinel ``"unknown"``.
    """
    for p in predictions:
        true_idx = id_to_annotation.get(p.query_id)
        p.true_annotation = (
            idx_to_annotation.get(true_idx) if true_idx is not None else None
        )


# ---------------------------------------------------------------------------
# Stage 2: attach TM-align scores
# ---------------------------------------------------------------------------


def attach_tmalign_scores(
    predictions: list[Prediction],
    index: VectorIndex,
    structure_dir: Path,
    *,
    binary: str = "TMalign",
) -> None:
    """Attach TM-align scores for each prediction's top-1 DB neighbour.

    Populates ``tm_score`` / ``rmsd`` / ``tm_coverage`` in place. Does not
    change predicted labels. Logs and skips predictions whose structures
    cannot be located.
    """
    from contrasted.tmalign import resolve_structure_path, run_tmalign

    if index.ids is None:
        logger.warning("Index has no ids; cannot attach TM-align scores.")
        return

    for p in predictions:
        if p.predicted_annotation in {UNKNOWN, MISSING_EMBEDDING} or p.top1_db_idx < 0:
            continue

        target_id = index.ids[p.top1_db_idx]
        query_struct = resolve_structure_path(p.query_id, structure_dir)
        target_struct = resolve_structure_path(target_id, structure_dir)

        if query_struct is None or target_struct is None:
            missing = [
                name
                for name, path in [
                    (p.query_id, query_struct),
                    (target_id, target_struct),
                ]
                if path is None
            ]
            logger.warning("Structure file(s) not found for: %s", ", ".join(missing))
            continue

        try:
            result = run_tmalign(query_struct, target_struct, binary=binary)
        except (RuntimeError, ValueError) as e:
            logger.warning("TMalign failed for %s vs %s: %s", p.query_id, target_id, e)
            continue

        p.tm_score = result.tm_score
        p.rmsd = result.rmsd
        p.tm_coverage = result.coverage


# ---------------------------------------------------------------------------
# Stage 3: TSV writer
# ---------------------------------------------------------------------------


def _format_optional(value: object | None) -> str:
    return "" if value is None else str(value)


def _active_columns(
    *,
    return_true_annotation: bool,
    return_nearest_domain: bool,
    return_distance: bool,
    return_length_ratio: bool,
    return_confidence: bool,
    include_tmalign: bool,
) -> list[str]:
    """Output TSV column names, in order.

    Each name is also a ``Prediction`` attribute, so the same list drives
    both the header row and per-prediction value lookup (keeping them in sync).
    """
    columns = ["query_id", "predicted_annotation"]
    if return_true_annotation:
        columns.append("true_annotation")
    if return_nearest_domain:
        columns.append("nearest_domain")
    if return_distance:
        columns.append("distance")
    if return_length_ratio:
        columns.append("length_ratio")
    if return_confidence:
        columns.append("confidence")
    if include_tmalign:
        columns += ["tm_score", "rmsd", "tm_coverage"]
    return columns


def write_predictions_tsv(
    predictions: list[Prediction],
    output_path: Path,
    *,
    return_true_annotation: bool = False,
    return_nearest_domain: bool = False,
    return_distance: bool = False,
    return_length_ratio: bool = False,
    return_confidence: bool = False,
    include_tmalign: bool = False,
) -> None:
    """Atomically write predictions to a TSV at ``output_path``."""
    columns = _active_columns(
        return_true_annotation=return_true_annotation,
        return_nearest_domain=return_nearest_domain,
        return_distance=return_distance,
        return_length_ratio=return_length_ratio,
        return_confidence=return_confidence,
        include_tmalign=include_tmalign,
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_fd, tmp_name = tempfile.mkstemp(
        dir=output_path.parent, suffix=".tmp", prefix=output_path.stem
    )
    tmp_path = Path(tmp_name)
    try:
        with open(tmp_fd, "w", newline="") as f:
            writer = csv.writer(f, delimiter="\t", lineterminator="\n")
            writer.writerow(columns)
            for p in predictions:
                writer.writerow(
                    [_format_optional(getattr(p, name)) for name in columns]
                )
        tmp_path.replace(output_path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


# ---------------------------------------------------------------------------
# Summary helpers
# ---------------------------------------------------------------------------


def summarize(predictions: list[Prediction]) -> dict:
    """Compute counts and confidence summary stats for a list of predictions."""
    unknown = missing = 0
    confidences: list[float] = []
    for p in predictions:
        ann = p.predicted_annotation
        if ann == UNKNOWN:
            unknown += 1
        elif ann == MISSING_EMBEDDING:
            missing += 1
        elif p.confidence is not None:
            confidences.append(p.confidence)
    total = len(predictions)
    annotated = total - unknown - missing
    return {
        "total": total,
        "annotated": annotated,
        "unknown": unknown,
        "missing": missing,
        "mean_confidence": mean(confidences) if confidences else 0.0,
        "median_confidence": median(confidences) if confidences else 0.0,
    }


# ---------------------------------------------------------------------------
# Metrics (used when labels are available)
# ---------------------------------------------------------------------------


def compute_metrics(predictions: list[Prediction]) -> dict[str, float]:
    """Accuracy over predictions with a known truth annotation.

    Queries labelled ``unknown`` / ``missing_embedding`` or lacking a
    ``true_annotation`` are excluded.
    """
    pairs = [
        (p.predicted_annotation, p.true_annotation)
        for p in predictions
        if p.true_annotation
        and p.predicted_annotation not in {UNKNOWN, MISSING_EMBEDDING}
    ]
    if not pairs:
        return {"accuracy": 0.0}
    correct = sum(pred == true for pred, true in pairs)
    return {"accuracy": correct / len(pairs)}


def selective_curve(
    predictions: list[Prediction], *, num_thresholds: int = 50
) -> list[tuple[float, float, float]]:
    """Accuracy vs. coverage as the distance threshold sweeps [min, max].

    The denominator for both metrics is the set of queries that have *both* a
    top-1 distance and a known truth annotation (queries missing either are
    excluded). Coverage at threshold ``t`` is the fraction of that set with
    distance <= ``t``; accuracy is over that covered subset, counting
    ``unknown`` assignments as wrong.
    """
    rows = [
        (p.distance, p.predicted_annotation == p.true_annotation)
        for p in predictions
        if p.distance is not None and p.true_annotation
    ]
    if not rows:
        return []
    distances = np.fromiter((r[0] for r in rows), dtype=np.float64, count=len(rows))
    correct = np.fromiter((r[1] for r in rows), dtype=bool, count=len(rows))
    thresholds = np.linspace(distances.min(), distances.max(), num_thresholds)
    covered = distances[:, None] <= thresholds[None, :]
    n_covered = covered.sum(axis=0)
    coverage = n_covered / len(distances)
    acc = np.divide(
        (correct[:, None] & covered).sum(axis=0),
        n_covered,
        out=np.zeros_like(coverage, dtype=np.float64),
        where=n_covered > 0,
    )
    return [
        (float(t), float(c), float(a))
        for t, c, a in zip(thresholds, coverage, acc, strict=True)
    ]


def write_metrics_and_curve(
    predictions: list[Prediction],
    output_dir: Path,
    input_name: str,
    *,
    num_thresholds: int = 50,
) -> dict[str, float]:
    """Write ``{input_name}`` metrics.json + selective_curve.tsv; return the metrics."""
    metrics = compute_metrics(predictions)
    (output_dir / f"{input_name}_metrics.json").write_text(
        json.dumps(metrics, indent=2)
    )
    curve_path = output_dir / f"{input_name}_selective_curve.tsv"
    with open(curve_path, "w", newline="") as f:
        writer = csv.writer(f, delimiter="\t", lineterminator="\n")
        writer.writerow(["threshold", "coverage", "accuracy"])
        writer.writerows(selective_curve(predictions, num_thresholds=num_thresholds))
    return metrics


def log_summary(output_path: Path, summary: dict, elapsed: float) -> None:
    """Log the per-input annotation counts and timing."""
    total = summary["total"]
    logger.info(f"Saved annotations to: {output_path}")
    logger.info(f"  Total: {total}")
    if total == 0:
        logger.warning("  No sequences were processed")
        return
    annotated, unknown = summary["annotated"], summary["unknown"]
    logger.info(f"  Annotated: {annotated} ({100 * annotated / total:.1f}%)")
    logger.info(f"  Unknown: {unknown} ({100 * unknown / total:.1f}%)")
    logger.info(f"  Missing: {summary['missing']}")
    logger.info(
        f"  Confidence (annotated): mean={summary['mean_confidence']:.3f} "
        f"median={summary['median_confidence']:.3f}"
    )
    logger.info(f"  Time: {elapsed:.2f}s ({elapsed / total * 1000:.2f}ms per query)")


# ---------------------------------------------------------------------------
# Configured pipeline
# ---------------------------------------------------------------------------


_LENGTH_ERROR = (
    "The length filter requires positive query and index lengths. Provide full "
    "FASTA sequences or stored lengths, or pass --min-length-ratio 0 to disable it."
)


def _index_lengths(index: VectorIndex) -> np.ndarray:
    if index.lengths is None:
        raise ValueError(_LENGTH_ERROR)
    lengths = np.asarray(index.lengths)
    if lengths.shape != (len(index),) or np.any(lengths <= 0):
        raise ValueError(_LENGTH_ERROR)
    return lengths


@dataclass(frozen=True, slots=True)
class AnnotateConfig:
    """Inputs and calibrated defaults for domain annotation."""

    input: str | Path | None = None
    embedding_dir: str | Path | None = None
    pdb_dir: Path | None = None
    di_fasta: Path | None = None
    head: str | Path | None = None
    index: str | Path | None = None
    output: Path | None = None
    labels: Path | None = None
    k: int = 1
    distance_cutoff: float = 0.25
    min_length_ratio: float = 0.60
    num_threads: int | None = None
    device: str | torch.device | None = None
    batch_size: int = 4096
    query_chunk_size: int = 1024
    db_chunk_size: int = 16384
    encode: EncodeConfig | None = None
    foldseek: Path | None = None
    foldseek_threads: int = 16
    tm_align: bool = False
    structure_dir: Path | None = None
    tmalign_binary: str | None = None
    return_distance: bool = True
    return_confidence: bool = False


def _encode_queries(cfg: AnnotateConfig, head: ProjectionHead) -> EmbeddingStore:
    if cfg.input is None:
        if cfg.pdb_dir is None:
            raise ValueError(
                "Direct annotation requires --pdb-dir or --input with FASTA sequences."
            )
        if head.input_dim != 2048:
            raise ValueError("Direct structure annotation requires a 2048-d head.")
        if cfg.di_fasta is not None:
            raise ValueError(
                "Use --input alongside --di-fasta, or pass --pdb-dir alone."
            )
        with tempfile.TemporaryDirectory(prefix="contrasted-foldseek-") as tmp:
            sequences, di = extract_aa_and_3di_from_pdbs(
                foldseek=resolve_foldseek(cfg.foldseek),
                pdb_dir=cfg.pdb_dir,
                domain_ids=None,
                work_dir=Path(tmp),
                threads=cfg.foldseek_threads,
            )
    else:
        sequences = read_fasta_sequences(cfg.input)
        if head.input_dim == 2048:
            if (cfg.di_fasta is None) == (cfg.pdb_dir is None):
                raise ValueError(
                    "AA∥3Di annotation requires either --di-fasta or --pdb-dir."
                )
            if cfg.di_fasta is not None:
                di = read_3di_sequences(cfg.di_fasta, sequences)
            else:
                assert cfg.pdb_dir is not None
                with tempfile.TemporaryDirectory(prefix="contrasted-foldseek-") as tmp:
                    di = extract_3di_from_pdbs(
                        foldseek=resolve_foldseek(cfg.foldseek),
                        pdb_dir=cfg.pdb_dir,
                        domain_ids=list(sequences),
                        work_dir=Path(tmp),
                        threads=cfg.foldseek_threads,
                    )
        else:
            if cfg.di_fasta is not None or cfg.pdb_dir is not None:
                raise ValueError("Direct AA∥3Di annotation requires a 2048-d head.")
            di = None

    with ProstT5Encoder(cfg.encode) as encoder:
        aa_vectors = encoder.encode(sequences)
        di_vectors = (
            encoder.encode(
                {did: di[did] for did in sequences if did in di}, modality="3di"
            )
            if di
            else {}
        )
    ids = [d for d in sequences if d in aa_vectors and (di is None or d in di_vectors)]
    aa = np.stack([aa_vectors[did] for did in ids]) if ids else np.empty((0, 1024))
    if di is not None:
        if ids:
            embeddings = concat_aa_di_rows(
                aa.astype(np.float16, copy=False),
                np.stack([di_vectors[did] for did in ids]).astype(
                    np.float16, copy=False
                ),
            )
        else:
            embeddings = np.empty((0, 2048), dtype=np.float16)
    else:
        embeddings = aa
    return EmbeddingStore(
        embeddings=embeddings,
        ids=ids,
        labels=None,
        id_to_idx={did: i for i, did in enumerate(ids)},
        lengths=np.asarray([len(sequences[did]) for did in ids], dtype=np.int64),
    )


def annotate(cfg: AnnotateConfig) -> list[Prediction]:
    """Annotate one FASTA or all cached rows and optionally write a TSV."""
    if cfg.batch_size <= 0:
        raise ValueError("batch_size must be positive.")
    if cfg.input is None and cfg.embedding_dir is None and cfg.pdb_dir is None:
        raise ValueError(
            "Provide --pdb-dir or --input for direct annotation, or --embedding-dir."
        )
    if not 0 <= cfg.min_length_ratio <= 1:
        raise ValueError("min_length_ratio must be between 0 and 1.")
    if cfg.embedding_dir is not None and (
        cfg.pdb_dir is not None or cfg.di_fasta is not None
    ):
        raise ValueError(
            "Use --embedding-dir for cached annotation or supply direct inputs."
        )
    structure_dir = cfg.structure_dir or cfg.pdb_dir
    tmalign_binary = None
    if cfg.tm_align:
        from contrasted.tmalign import find_tmalign_binary

        if structure_dir is None:
            raise ValueError("TM-align requires a structure directory.")
        if not structure_dir.is_dir():
            raise FileNotFoundError(f"Structure directory not found: {structure_dir}")
        tmalign_binary = str(find_tmalign_binary(cfg.tmalign_binary))

    device = cfg.device or get_device()
    head = ProjectionHead.load(
        locate(cfg.head or registry()["default_head"], kind="Projection head")
    ).to(device)
    index = VectorIndex.load(
        locate(cfg.index or registry()["default_index"], kind="Vector index"),
        device=device,
    )
    index.num_threads = cfg.num_threads
    k = cfg.k
    ref_lengths = _index_lengths(index) if cfg.min_length_ratio else None

    id_to_annotation, idx_to_annotation = (
        load_labels(cfg.labels) if cfg.labels else ({}, {})
    )
    if index.labels is None and (index.ids is None or cfg.labels is None):
        raise ValueError(
            "The index requires labels or IDs that can be joined to --labels."
        )
    tables = _build_annotation_tables(index, id_to_annotation, idx_to_annotation)

    if cfg.embedding_dir is not None:
        store = resolve_store(embedding_dir=cfg.embedding_dir)
        validate_store_for_projection_head(store, input_dim=head.input_dim)
    else:
        store = _encode_queries(cfg, head)
    ids = load_domain_ids_from_fasta(cfg.input) if cfg.input else store.ids
    fasta_lengths = (
        load_domain_lengths_from_fasta(cfg.input)
        if cfg.input and cfg.min_length_ratio
        else {}
    )

    predictions = []
    for start in range(0, len(ids), cfg.batch_size):
        batch_ids = ids[start : start + cfg.batch_size]
        if cfg.input is None:
            selection = slice(start, start + len(batch_ids))
            rows = range(selection.start, selection.stop)
            found, missing = batch_ids, []
        else:
            rows, found, missing = store.resolve(batch_ids)
            selection = rows
        lengths = None
        if cfg.min_length_ratio:
            lengths = store.residue_lengths(found, rows, fasta_lengths)
            if any(length <= 0 for length in lengths) or any(
                fasta_lengths.get(did, 0) <= 0 for did in missing
            ):
                raise ValueError(_LENGTH_ERROR)
        vectors = project(
            head,
            store.embeddings,
            selection,
            device=device,
            batch_size=cfg.batch_size,
            desc=None,
        )
        hits = knn_vote(
            vectors,
            found,
            missing,
            index,
            k=k,
            distance_cutoff=cfg.distance_cutoff,
            id_to_annotation=id_to_annotation,
            idx_to_annotation=idx_to_annotation,
            search_chunk_size=cfg.query_chunk_size,
            db_chunk_size=cfg.db_chunk_size,
            min_length_ratio=cfg.min_length_ratio,
            query_lengths=lengths,
            _tables=tables,
            _ref_lengths=ref_lengths,
        )
        if missing:
            by_id = {hit.query_id: hit for hit in hits}
            hits = [by_id[did] for did in batch_ids]
        predictions.extend(hits)

    if cfg.labels:
        attach_true_annotations(predictions, id_to_annotation, idx_to_annotation)
    if tmalign_binary is not None and structure_dir is not None:
        attach_tmalign_scores(predictions, index, structure_dir, binary=tmalign_binary)
    if cfg.output is not None:
        write_predictions_tsv(
            predictions,
            cfg.output,
            return_true_annotation=cfg.labels is not None,
            return_nearest_domain=cfg.return_distance and index.ids is not None,
            return_distance=cfg.return_distance,
            return_length_ratio=cfg.return_distance and bool(cfg.min_length_ratio),
            return_confidence=cfg.return_confidence,
            include_tmalign=cfg.tm_align,
        )
    return predictions
