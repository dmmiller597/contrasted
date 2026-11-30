#!/usr/bin/env python3
"""Rank-1 TED vs CATH S95 Foldseek hits with E / TM / coverage gates.

Takes Foldseek's first hit per query (structure-bit order, not TM-reranked)
from the TED-vs-S95 ``.m8.gz`` shards. Accepts H when:

* ``E <= 0.05``
* ``min(qTM, tTM) >= 0.50``
* ``min(qcov, tcov) >= 0.60``

The stored search is ``--alignment-type 2``; qTM/tTM are TM-scores of that
alignment. Streams gzip via ``gzip -cd``. Never loads a shard into RAM.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import subprocess
from collections.abc import Iterable, Iterator
from pathlib import Path

logger = logging.getLogger(__name__)

EVALUE_MAX = 0.05
MIN_TM = 0.50
MIN_COV = 0.60
HEADER = (
    "query_id",
    "neighbor_id",
    "predicted_h",
    "evalue",
    "qtmscore",
    "ttmscore",
    "qcov",
    "tcov",
)
UNKNOWN_H = "-"
Rank1 = tuple[str, str, float, float, float, float, float]


def rank1_accepts(
    evalue: float,
    query_tm: float,
    target_tm: float,
    query_coverage: float,
    target_coverage: float,
    *,
    max_evalue: float = EVALUE_MAX,
    min_tm: float = MIN_TM,
    min_coverage: float = MIN_COV,
) -> bool:
    """True when rank-1 passes E, min TM, and min coverage."""
    if evalue > max_evalue:
        return False
    if min(query_tm, target_tm) < min_tm:
        return False
    return min(query_coverage, target_coverage) >= min_coverage


def load_sfam_map(path: Path) -> dict[str, str]:
    """Load target_id -> CATH H from whitespace ``id sfam`` rows."""
    mapping: dict[str, str] = {}
    with path.open() as handle:
        for line in handle:
            parts = line.split()
            if len(parts) < 2:
                continue
            mapping[parts[0]] = parts[1]
    return mapping


def parse_m8_fields(line: str) -> Rank1 | None:
    """Return query, target, evalue, qTM, tTM, qcov, tcov, or None if short."""
    parts = line.split("\t")
    if len(parts) < 10:
        return None
    return (
        parts[0],
        parts[1],
        float(parts[3]),
        float(parts[6]),
        float(parts[7]),
        float(parts[8]),
        float(parts[9]),
    )


def iter_rank1_records(lines: Iterable[str]) -> Iterator[Rank1]:
    """Yield the first m8 record per query in file order."""
    previous: str | None = None
    for raw in lines:
        tab = raw.find("\t")
        if tab <= 0:
            continue
        query = raw[:tab]
        if query == previous:
            continue
        parsed = parse_m8_fields(raw.rstrip("\n"))
        if parsed is None:
            continue
        previous = query
        yield parsed


def empty_counts() -> dict[str, int]:
    return {
        "n_rank1": 0,
        "accepted": 0,
        "unknown": 0,
        "fail_e": 0,
        "fail_tm": 0,
        "fail_cov": 0,
        "unmapped": 0,
    }


def consider_rank1(
    record: Rank1,
    sfam: dict[str, str],
    counts: dict[str, int],
    *,
    max_evalue: float,
    min_tm: float,
    min_coverage: float,
) -> tuple[str, str, str, float, float, float, float, float] | None:
    """Update counts; return an output row if the hit is accepted."""
    query, target, evalue, qtm, ttm, qcov, tcov = record
    counts["n_rank1"] += 1
    e_ok = evalue <= max_evalue
    tm_ok = min(qtm, ttm) >= min_tm
    cov_ok = min(qcov, tcov) >= min_coverage
    if not e_ok:
        counts["fail_e"] += 1
    if not tm_ok:
        counts["fail_tm"] += 1
    if not cov_ok:
        counts["fail_cov"] += 1
    if not (e_ok and tm_ok and cov_ok):
        counts["unknown"] += 1
        return None
    annotation = sfam.get(target, UNKNOWN_H)
    if annotation == UNKNOWN_H:
        counts["unmapped"] += 1
    counts["accepted"] += 1
    return query, target, annotation, evalue, qtm, ttm, qcov, tcov


def gzip_lines(path: Path) -> Iterator[str]:
    """Stream decompressed text from a ``.gz`` via the gzip binary."""
    proc = subprocess.Popen(
        ["gzip", "-cd", str(path)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1 << 20,
    )
    assert proc.stdout is not None
    try:
        yield from proc.stdout
    finally:
        proc.stdout.close()
        stderr = proc.stderr.read() if proc.stderr is not None else ""
        code = proc.wait()
        if code != 0:
            raise RuntimeError(f"gzip -cd {path} failed ({code}): {stderr.strip()}")


def filter_shard(
    m8: Path,
    mapping: Path,
    out_tsv: Path,
    counts_path: Path,
    *,
    max_evalue: float = EVALUE_MAX,
    min_tm: float = MIN_TM,
    min_coverage: float = MIN_COV,
) -> dict[str, int | float | str]:
    """Filter one shard to passing rank-1 H assignments."""
    sfam = load_sfam_map(mapping)
    counts = empty_counts()
    out_tsv.parent.mkdir(parents=True, exist_ok=True)
    with out_tsv.open("w", newline="") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(HEADER)
        for record in iter_rank1_records(gzip_lines(m8)):
            row = consider_rank1(
                record,
                sfam,
                counts,
                max_evalue=max_evalue,
                min_tm=min_tm,
                min_coverage=min_coverage,
            )
            if row is not None:
                writer.writerow(row)
    summary = {
        **counts,
        "m8": str(m8),
        "mapping": str(mapping),
        "max_evalue": max_evalue,
        "min_tm": min_tm,
        "min_coverage": min_coverage,
        "tm_mode": "min(qtm,ttm)",
        "cov_mode": "min(qcov,tcov)",
        "method": "foldseek_rank1",
        "annotations_tsv": str(out_tsv),
    }
    counts_path.write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def merge_counts(paths: list[Path]) -> dict[str, int]:
    """Sum integer counters from shard JSON files."""
    totals = empty_counts()
    for path in paths:
        payload = json.loads(path.read_text())
        for key in totals:
            totals[key] += int(payload[key])
    return totals


def count_keep_overlap(tsv: Path, keep_list: Path) -> int:
    """How many passing query ids are in the keep-list (external sort/join)."""
    tmp = tsv.parent / "_keep_join"
    tmp.mkdir(parents=True, exist_ok=True)
    pass_ids = tmp / "pass.ids"
    keep_ids = tmp / "keep.ids"
    overlap = tmp / "overlap.ids"
    with tsv.open() as src, pass_ids.open("w") as handle:
        next(src, None)
        for line in src:
            query, _, _ = line.partition("\t")
            handle.write(query)
            handle.write("\n")
    sort_env = {**os.environ, "LC_ALL": "C"}
    subprocess.run(
        ["sort", "-u", "-S", "2G", "-o", str(pass_ids), str(pass_ids)],
        check=True,
        env=sort_env,
    )
    if keep_list.suffix == ".gz":
        with keep_ids.open("w") as handle:
            subprocess.run(["gzip", "-cd", str(keep_list)], check=True, stdout=handle)
    else:
        keep_ids.write_bytes(keep_list.read_bytes())
    subprocess.run(
        ["sort", "-u", "-S", "4G", "-o", str(keep_ids), str(keep_ids)],
        check=True,
        env=sort_env,
    )
    with overlap.open("w") as handle:
        subprocess.run(
            ["join", "-t", "\t", str(pass_ids), str(keep_ids)],
            check=True,
            stdout=handle,
            env=sort_env,
        )
    n = 0
    with overlap.open() as handle:
        for _ in handle:
            n += 1
    return n


def concat_shards(shard_tsvs: list[Path], out_tsv: Path) -> None:
    """Concatenate shard TSVs with a single header."""
    out_tsv.parent.mkdir(parents=True, exist_ok=True)
    with out_tsv.open("w") as out:
        out.write("\t".join(HEADER) + "\n")
        for path in shard_tsvs:
            with path.open() as handle:
                next(handle, None)
                for line in handle:
                    out.write(line)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    shard = sub.add_parser("shard", help="Filter one .m8.gz shard")
    shard.add_argument("--m8", type=Path, required=True)
    shard.add_argument("--mapping", type=Path, required=True)
    shard.add_argument("--output-tsv", type=Path, required=True)
    shard.add_argument("--counts", type=Path, required=True)
    shard.add_argument("--max-evalue", type=float, default=EVALUE_MAX)
    shard.add_argument("--min-tm", type=float, default=MIN_TM)
    shard.add_argument("--min-coverage", type=float, default=MIN_COV)

    merge = sub.add_parser("merge", help="Concatenate shards and write summary.json")
    merge.add_argument("--shard-dir", type=Path, required=True)
    merge.add_argument("--output-dir", type=Path, required=True)
    merge.add_argument("--keep-list", type=Path, default=None)
    merge.add_argument("--max-evalue", type=float, default=EVALUE_MAX)
    merge.add_argument("--min-tm", type=float, default=MIN_TM)
    merge.add_argument("--min-coverage", type=float, default=MIN_COV)

    args = parser.parse_args()
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        datefmt="%H:%M:%S",
    )
    if args.cmd == "shard":
        summary = filter_shard(
            args.m8,
            args.mapping,
            args.output_tsv,
            args.counts,
            max_evalue=args.max_evalue,
            min_tm=args.min_tm,
            min_coverage=args.min_coverage,
        )
        logger.info("%s", json.dumps(summary, indent=2))
        return

    shard_dir: Path = args.shard_dir
    count_paths = sorted(shard_dir.glob("chunk_*.json"))
    tsv_paths = sorted(shard_dir.glob("chunk_*.tsv"))
    if not count_paths or len(count_paths) != len(tsv_paths):
        raise RuntimeError(
            f"expected matching chunk_*.tsv/json in {shard_dir}, "
            f"got {len(tsv_paths)} tsv and {len(count_paths)} json"
        )
    totals = merge_counts(count_paths)
    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = (
        f"ted_s95_foldseek_rank1_e{args.max_evalue:g}"
        f"_tm{args.min_tm:g}_cov{args.min_coverage:g}"
    )
    tsv = out_dir / f"{stem}_h.tsv"
    concat_shards(tsv_paths, tsv)
    n_rank1 = totals["n_rank1"]
    summary: dict[str, int | float | str | None] = {
        **totals,
        "coverage": totals["accepted"] / n_rank1 if n_rank1 else 0.0,
        "n_shards": len(tsv_paths),
        "max_evalue": args.max_evalue,
        "min_tm": args.min_tm,
        "min_coverage": args.min_coverage,
        "tm_mode": "min(qtm,ttm)",
        "cov_mode": "min(qcov,tcov)",
        "method": "foldseek_rank1",
        "k": 1,
        "alignment_type_of_search": 2,
        "annotations_tsv": str(tsv),
        "keep_accepted": None,
    }
    if args.keep_list is not None:
        logger.info("join passing ids against keep-list")
        summary["keep_accepted"] = count_keep_overlap(tsv, args.keep_list)
        summary["keep_list"] = str(args.keep_list)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    logger.info("%s", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
