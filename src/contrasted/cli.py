"""Command-line entry point for ContrasTED."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from contrasted import __version__


def _add_encoder_options(
    parser: argparse.ArgumentParser | argparse._ArgumentGroup,
) -> None:
    parser.add_argument(
        "--half",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Use fp16 ProstT5 inference on CUDA (ignored on CPU/MPS).",
    )
    parser.add_argument("--revision", help="Hugging Face model and tokenizer revision.")
    parser.add_argument("--model-name", help="Override the ProstT5 model identifier.")
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Require ProstT5 weights in the local Hugging Face cache.",
    )


def _add_structure_options(
    parser: argparse.ArgumentParser | argparse._ArgumentGroup,
) -> None:
    parser.add_argument(
        "--structures",
        "--pdb-dir",
        dest="pdb_dir",
        type=Path,
        help="Domain structure file or directory (.pdb, .cif, .pdb.gz, .cif.gz).",
    )
    parser.add_argument("--di-fasta", type=Path, help="Precomputed 3Di FASTA.")
    parser.add_argument("--foldseek", type=Path, help="Path to the foldseek binary.")
    parser.add_argument(
        "--foldseek-threads",
        type=int,
        default=16,
        help="Threads for Foldseek 3Di extraction (default: 16).",
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="contrasted", description="Classify protein domains with ContrasTED."
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {__version__}"
    )
    commands = parser.add_subparsers(dest="command", required=True)

    sub = commands.add_parser(
        "annotate", help="Annotate domain structures, FASTAs, or cached embeddings."
    )
    inputs = sub.add_argument_group("inputs")
    _add_structure_options(inputs)
    inputs.add_argument(
        "--input",
        type=Path,
        help="Query AA FASTA (optional with --structures; defaults to all cached IDs).",
    )
    inputs.add_argument(
        "--embedding-dir",
        type=Path,
        help="Precomputed AA∥3Di embedding store directory.",
    )
    inputs.add_argument(
        "--head",
        type=Path,
        help="Projection head path (default: aa3di_s20_seed40_head.pt in cache).",
    )
    inputs.add_argument(
        "--index",
        type=Path,
        help="Reference index path (default: cath_s95_index.pt in cache).",
    )
    inputs.add_argument(
        "--labels",
        type=Path,
        help="Optional ground-truth label TSV (domain_id, superfamily).",
    )

    output = sub.add_argument_group("output")
    output.add_argument(
        "--output", type=Path, required=True, help="Output annotations TSV path."
    )
    output.add_argument(
        "--distance",
        dest="return_distance",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Include nearest_domain, distance, and length_ratio columns (default: on)."
        ),
    )
    output.add_argument(
        "--confidence",
        dest="return_confidence",
        action="store_true",
        help="Include vote confidence column.",
    )
    output.add_argument(
        "--metrics",
        action="store_true",
        help="Write accuracy metrics and selective coverage curve (requires --labels).",
    )

    thresholds = sub.add_argument_group("classification")
    thresholds.add_argument(
        "--k", type=int, help="Number of nearest neighbours (default: 1)."
    )
    thresholds.add_argument(
        "--distance-cutoff",
        type=float,
        help="Maximum cosine distance for assignment (default: 0.25).",
    )
    thresholds.add_argument(
        "--min-length-ratio",
        type=float,
        help="Minimum shorter/longer residue length ratio (default: 0.60; 0 disables).",
    )

    perf = sub.add_argument_group("performance")
    perf.add_argument("--device", help="Device: auto, cpu, cuda, or mps.")
    perf.add_argument("--num-threads", type=int, help="CPU threads for search.")
    perf.add_argument(
        "--batch-size", type=int, help="Queries per projection batch (default: 4096)."
    )
    perf.add_argument(
        "--query-chunk-size",
        type=int,
        help="Query rows per search block (default: 1024).",
    )
    perf.add_argument(
        "--db-chunk-size",
        type=int,
        help="Reference rows per search block (default: 16384).",
    )

    tm = sub.add_argument_group("optional TM-align validation")
    tm.add_argument(
        "--tm-align",
        action="store_true",
        help="Run TM-align against top-1 reference structures.",
    )
    tm.add_argument(
        "--structure-dir",
        type=Path,
        help="Directory containing query and reference structures for TM-align.",
    )
    tm.add_argument("--tmalign-binary", help="Path to the TMalign binary.")

    enc = sub.add_argument_group("ProstT5 encoder (direct mode)")
    _add_encoder_options(enc)
    sub.set_defaults(handler=_annotate)

    sub = commands.add_parser("embed", help="Encode FASTA sequences with ProstT5.")
    sub.add_argument("--input", type=Path, nargs="+", required=True)
    sub.add_argument("--output-dir", type=Path, required=True)
    sub.add_argument("--modality", choices=("aa", "3di"), default="aa")
    sub.add_argument("--labels", type=Path)
    sub.add_argument(
        "--batch-size", type=int, help="Maximum sequences per encoder batch."
    )
    sub.add_argument("--device")
    sub.add_argument("--overwrite", action="store_true")
    _add_encoder_options(sub)
    sub.set_defaults(handler=_embed)

    sub = commands.add_parser("concat", help="Assemble an AA∥3Di embedding store.")
    sub.add_argument("--aa-store", type=Path, required=True)
    sub.add_argument("--output-dir", type=Path, required=True)
    sub.add_argument("--di-cache-npy", type=Path)
    sub.add_argument("--di-cache-ids", type=Path)
    sub.add_argument("--domain-ids", type=Path)
    sub.add_argument("--split-fastas", type=Path, nargs="+")
    sub.add_argument("--overwrite", action="store_true")
    _add_structure_options(sub)
    _add_encoder_options(sub)
    sub.set_defaults(handler=_concat)

    sub = commands.add_parser(
        "make-db", help="Project a reference store into an index."
    )
    sub.add_argument("--input", type=Path, required=True)
    sub.add_argument("--embedding-dir", type=Path, required=True)
    sub.add_argument("--output", type=Path, required=True)
    sub.add_argument("--head", type=Path)
    sub.add_argument("--labels", type=Path)
    sub.add_argument("--dtype", choices=("float16", "float32"), default="float32")
    sub.add_argument("--batch-size", type=int, default=4096)
    sub.add_argument("--device")
    sub.set_defaults(handler=_make_db)

    sub = commands.add_parser(
        "train", help="Train a projection head from a YAML recipe."
    )
    sub.add_argument("--config", type=Path, required=True)
    for name in (
        "seed",
        "max-epochs",
        "patience",
        "input-dim",
        "hidden-dim",
        "output-dim",
        "batch-size",
        "num-workers",
        "m-per-class",
        "batches-per-epoch",
        "sampler-seed",
        "warmup-epochs",
    ):
        sub.add_argument(f"--{name}", type=int)
    for name in (
        "min-delta",
        "gradient-clip",
        "lr",
        "min-lr",
        "weight-decay",
        "dropout",
        "margin",
        "scale",
        "label-smoothing",
        "temperature",
        "alpha",
    ):
        sub.add_argument(f"--{name}", type=float)
    for name in (
        "output-dir",
        "embedding-dir",
        "train-fasta",
        "val-fasta",
        "test-fasta",
        "knn-index-fasta",
        "device",
    ):
        sub.add_argument(f"--{name}")
    for name in (
        "deterministic",
        "controlled-init",
        "test-after-fit",
        "strict-split-checks",
    ):
        sub.add_argument(
            f"--{name}", action=argparse.BooleanOptionalAction, default=None
        )
    sub.add_argument("--lambda", dest="lambda_", type=float)
    sub.add_argument("--split-expectations", choices=("s20", "s40"))
    sub.add_argument("--precision", choices=("fp32", "bf16", "fp16"))
    sub.add_argument("--loss", choices=("ccl", "proxy_anchor", "supcon", "triplet"))
    sub.set_defaults(handler=_train)

    sub = commands.add_parser("download", help="Fetch and verify registered artifacts.")
    sub.add_argument("--files", nargs="+")
    sub.add_argument("--dest", type=Path)
    sub.add_argument("--url")
    sub.add_argument("--force", action="store_true")
    sub.set_defaults(handler=_download)
    return parser


def _encode_config(args: argparse.Namespace, *, batch_size: int | None = None):
    from torch import device

    from contrasted.embed import EncodeConfig

    cfg = EncodeConfig(local_files_only=args.local_files_only)
    for key in ("half", "revision", "model_name"):
        value = getattr(args, key)
        if value is not None:
            setattr(cfg, key, value)
    if target := getattr(args, "device", None):
        if target != "auto":
            cfg.device = device(target)
    if batch_size is not None:
        if batch_size <= 0:
            raise ValueError("--batch-size must be positive.")
        cfg.max_batch = batch_size
    return cfg


def _annotate(args: argparse.Namespace) -> None:
    from dataclasses import fields

    from contrasted.annotate import (
        AnnotateConfig,
        annotate,
        log_summary,
        summarize,
        write_metrics_and_curve,
    )

    if args.metrics and args.labels is None:
        raise ValueError("--metrics requires --labels.")
    from time import perf_counter

    start = perf_counter()
    options = {
        f.name: value
        for f in fields(AnnotateConfig)
        if (value := getattr(args, f.name, None)) is not None
    }
    if args.device == "auto":
        options.pop("device")
    if args.embedding_dir is None:
        options["encode"] = _encode_config(args)
    predictions = annotate(AnnotateConfig(**options))
    log_summary(args.output, summarize(predictions), perf_counter() - start)
    if args.metrics:
        write_metrics_and_curve(
            predictions, args.output.parent, args.output.stem, num_thresholds=50
        )


def _embed(args: argparse.Namespace) -> None:
    from contrasted.data import resolve_fasta_paths
    from contrasted.embed import encode_fasta_to_dir

    inputs = [
        fasta for path in args.input for fasta in resolve_fasta_paths(path).values()
    ]
    if not inputs:
        raise ValueError("No FASTA inputs found.")
    encode_fasta_to_dir(
        inputs,
        args.output_dir,
        modality=args.modality,
        labels_path=args.labels,
        config=_encode_config(args, batch_size=args.batch_size),
        overwrite=args.overwrite,
    )


def _concat(args: argparse.Namespace) -> None:
    import numpy as np

    from contrasted.concat import (
        ConcatStoreRequest,
        build_aa_3di_concat_store,
        read_3di_sequences,
    )
    from contrasted.data import (
        load_domain_ids_from_fasta,
        read_ids_txt,
    )

    if (args.di_cache_npy is None) != (args.di_cache_ids is None):
        raise ValueError("Provide --di-cache-npy and --di-cache-ids together.")
    if not (args.di_cache_npy or args.di_fasta or args.pdb_dir):
        raise ValueError("Provide a 3Di cache, --di-fasta, or --pdb-dir.")
    ids = read_ids_txt(args.domain_ids) if args.domain_ids else []
    for path in args.split_fastas or []:
        ids.extend(load_domain_ids_from_fasta(path))
    if not ids:
        ids = read_ids_txt(args.aa_store / "ids.txt")
    di_sequences = (
        read_3di_sequences(args.di_fasta, set(ids)) if args.di_fasta else None
    )
    build_aa_3di_concat_store(
        ConcatStoreRequest(
            args.aa_store,
            args.output_dir,
            ids,
            di_embeddings=np.load(args.di_cache_npy, mmap_mode="r")
            if args.di_cache_npy
            else None,
            di_ids=read_ids_txt(args.di_cache_ids) if args.di_cache_ids else None,
            di_sequences=di_sequences,
            pdb_dir=args.pdb_dir,
            foldseek=args.foldseek,
            foldseek_threads=args.foldseek_threads,
            encode_config=_encode_config(args),
            overwrite=args.overwrite,
        )
    )


def _make_db(args: argparse.Namespace) -> None:
    from contrasted.make_db import MakeDbConfig, build_index

    build_index(
        MakeDbConfig(
            args.input,
            args.embedding_dir,
            args.output,
            head=args.head,
            labels=args.labels,
            dtype=args.dtype,
            batch_size=args.batch_size,
            device=None if args.device == "auto" else args.device,
        )
    )


def _train(args: argparse.Namespace) -> None:
    from dataclasses import fields

    from contrasted.train import TrainConfig, train

    cfg = TrainConfig.from_yaml(args.config)
    for section in (cfg, cfg.data, cfg.model, cfg.loss, cfg.optimizer):
        for parameter in fields(section):
            if parameter.name == "loss":
                continue
            value = getattr(args, parameter.name, None)
            if value is not None:
                setattr(section, parameter.name, value)
    if args.loss is not None and args.loss != cfg.loss.name:
        cfg.loss.name = args.loss
        # Recipes pin a loss-specific margin. Use the new loss's default
        # unless the command line explicitly specifies a margin.
        cfg.loss.margin = args.margin
    print(train(cfg))


def _download(args: argparse.Namespace) -> None:
    from contrasted.data_home import download_assets

    for path in download_assets(
        args.files, base_url=args.url, dest_dir=args.dest, force=args.force
    ):
        print(path)


def main(argv: list[str] | None = None) -> None:
    """Dispatch the selected subcommand."""
    parser = _parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        args.handler(args)
    except (ValueError, OSError, ImportError) as error:
        parser.exit(2, f"{parser.prog}: error: {error}\n")


if __name__ == "__main__":
    main()
