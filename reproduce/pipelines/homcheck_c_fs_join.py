#!/usr/bin/env python3
"""Join TED v6 Contrasted 1-NN and Foldseek rank-1 into HomCheck assignments.

Contrasted H: distance <= 0.25, length ratio >= 0.60, and a CATH superfamily
label. Foldseek H: E <= 0.01 and a CATH superfamily label. The Foldseek file
already keeps E <= 0.05, min TM >= 0.50, and min coverage >= 0.60, so every
other labeled Foldseek row is a T-band seed.

Writes three gzip TSVs. Domains where both methods abstain are counted and
not written. Foldseek queries absent from the Contrasted file are not v6.
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
import shutil
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import BinaryIO, TextIO

DISTANCE_MAX = 0.25
LENGTH_MIN = 0.60
EVALUE_H_MAX = 0.01
EXPECTED_CONTRASTED_FIELDS = 5
EXPECTED_FOLDSEEK_FIELDS = 8

AGREED_HEADER = (
    "query_id",
    "h",
    "contrasted_neighbor",
    "distance",
    "length_ratio",
    "foldseek_neighbor",
    "evalue",
    "qtmscore",
    "ttmscore",
    "qcov",
    "tcov",
)
HELD_HEADER = (
    "query_id",
    "status",
    "contrasted_h",
    "foldseek_h",
    "contrasted_neighbor",
    "distance",
    "length_ratio",
    "foldseek_neighbor",
    "evalue",
    "qtmscore",
    "ttmscore",
    "qcov",
    "tcov",
)
T_SEED_HEADER = (
    "query_id",
    "veto_h",
    "topology",
    "foldseek_neighbor",
    "evalue",
    "qtmscore",
    "ttmscore",
    "qcov",
    "tcov",
    "contrasted_neighbor",
    "distance",
    "length_ratio",
)

STATUS_AGREED = "agreed"
STATUS_DISAGREE = "disagree"
STATUS_CONTRASTED_ONLY = "contrasted_only"
STATUS_FOLDSEEK_ONLY = "foldseek_only"
STATUS_CONTRASTED_H_FOLDSEEK_T = "contrasted_h_foldseek_t"
STATUS_T_SEED = "t_seed"
STATUS_SKIP = "skip"


def is_superfamily(label: str) -> bool:
    """True for a four-field CATH superfamily code."""
    parts = label.split(".")
    return len(parts) == 4 and all(part.isdigit() for part in parts)


def topology_of(superfamily: str) -> str:
    """Class.architecture.topology from a superfamily code."""
    return ".".join(superfamily.split(".")[:3])


def contrasted_is_h(annotation: str, distance: float, length_ratio: float) -> bool:
    """HomCheck Contrasted gate. The stored file used a looser distance."""
    if not is_superfamily(annotation):
        return False
    return distance <= DISTANCE_MAX and length_ratio >= LENGTH_MIN


def foldseek_role(predicted_h: str, evalue: float) -> str:
    """'h', 't', or 'none'. The file has already applied the T-band gates."""
    if not is_superfamily(predicted_h):
        return "none"
    if evalue <= EVALUE_H_MAX:
        return "h"
    return "t"


def assignment_status(
    contrasted_h: bool,
    foldseek_role_name: str,
    contrasted_label: str,
    foldseek_label: str,
) -> str:
    """Classify one v6 domain. Foldseek role is 'h', 't', or 'none'."""
    if contrasted_h and foldseek_role_name == "h":
        if contrasted_label == foldseek_label:
            return STATUS_AGREED
        return STATUS_DISAGREE
    if contrasted_h and foldseek_role_name == "t":
        return STATUS_CONTRASTED_H_FOLDSEEK_T
    if contrasted_h:
        return STATUS_CONTRASTED_ONLY
    if foldseek_role_name == "h":
        return STATUS_FOLDSEEK_ONLY
    if foldseek_role_name == "t":
        return STATUS_T_SEED
    return STATUS_SKIP


def _reject_non_ascii(query_id: str, line_no: int, source: str) -> None:
    if any(ord(char) > 127 for char in query_id):
        raise RuntimeError(
            f"{source} line {line_no}: non-ascii query id {query_id!r}"
        )


def parse_contrasted(line: str, line_no: int) -> tuple[str, str, str, str, str, float, float]:
    """Return id, annotation, neighbour, distance text, length text, floats."""
    parts = line.rstrip("\r\n").split("\t")
    if len(parts) != EXPECTED_CONTRASTED_FIELDS:
        raise RuntimeError(
            f"contrasted line {line_no}: expected {EXPECTED_CONTRASTED_FIELDS} "
            f"fields, got {len(parts)}"
        )
    query_id, annotation, neighbor, distance_text, length_text = parts
    if query_id == "query_id":
        raise RuntimeError("contrasted input still has a header; strip it before sort")
    _reject_non_ascii(query_id, line_no, "contrasted")
    try:
        distance = float(distance_text)
        length_ratio = float(length_text)
    except ValueError as exc:
        raise RuntimeError(f"contrasted line {line_no}: {exc}") from exc
    return (
        query_id,
        annotation,
        neighbor,
        distance_text,
        length_text,
        distance,
        length_ratio,
    )


def parse_foldseek(line: str, line_no: int) -> tuple[str, str, str, str, str, str, str, str, float]:
    """Return id, neighbour, H, and the five score texts, plus evalue."""
    parts = line.rstrip("\r\n").split("\t")
    if len(parts) != EXPECTED_FOLDSEEK_FIELDS:
        raise RuntimeError(
            f"foldseek line {line_no}: expected {EXPECTED_FOLDSEEK_FIELDS} "
            f"fields, got {len(parts)}"
        )
    query_id = parts[0]
    if query_id == "query_id":
        raise RuntimeError("foldseek input still has a header; strip it before sort")
    _reject_non_ascii(query_id, line_no, "foldseek")
    try:
        evalue = float(parts[3])
    except ValueError as exc:
        raise RuntimeError(f"foldseek line {line_no}: {exc}") from exc
    return (
        query_id,
        parts[1],
        parts[2],
        parts[3],
        parts[4],
        parts[5],
        parts[6],
        parts[7],
        evalue,
    )


def iter_parsed(handle: TextIO, parser, source: str) -> Iterator:
    """Yield parsed rows, rejecting duplicate ids in sort order."""
    previous = ""
    for line_no, line in enumerate(handle, start=1):
        if line.strip() == "":
            raise RuntimeError(f"{source} line {line_no}: empty line")
        row = parser(line, line_no)
        query_id = row[0]
        if query_id == previous:
            raise RuntimeError(f"{source} line {line_no}: duplicate id {query_id}")
        if previous and query_id < previous:
            raise RuntimeError(
                f"{source} line {line_no}: not LC_ALL=C sorted "
                f"({previous!r} then {query_id!r})"
            )
        previous = query_id
        yield row


def _blank_foldseek() -> tuple[str, str, str, str, str, str]:
    return ("", "", "", "", "", "")


def _write(handle: BinaryIO, fields: tuple[str, ...]) -> None:
    handle.write(("\t".join(fields) + "\n").encode())


def merge_sorted(
    contrasted: TextIO,
    foldseek: TextIO,
    agreed: BinaryIO,
    held: BinaryIO,
    t_seeds: BinaryIO,
    *,
    log_every: int = 5_000_000,
) -> dict[str, int]:
    """Stream a sort-merge. Both inputs are headerless and sorted by id."""
    counts = {
        "n_contrasted": 0,
        "n_foldseek": 0,
        "n_foldseek_non_v6": 0,
        "n_agreed": 0,
        "n_disagree": 0,
        "n_contrasted_only": 0,
        "n_foldseek_only": 0,
        "n_contrasted_h_foldseek_t": 0,
        "n_t_seeds": 0,
        "n_unlabeled_foldseek": 0,
        "n_neither": 0,
    }
    _write(agreed, AGREED_HEADER)
    _write(held, HELD_HEADER)
    _write(t_seeds, T_SEED_HEADER)

    contrasted_rows = iter_parsed(contrasted, parse_contrasted, "contrasted")
    foldseek_rows = iter_parsed(foldseek, parse_foldseek, "foldseek")
    current_c = next(contrasted_rows, None)
    current_f = next(foldseek_rows, None)

    def consume_pair(c_row, f_row) -> None:
        c_h = contrasted_is_h(c_row[1], c_row[5], c_row[6])
        role = "none"
        foldseek_label = ""
        foldseek_fields = _blank_foldseek()
        if f_row is not None:
            role = foldseek_role(f_row[2], f_row[8])
            # neighbour, evalue, qtm, ttm, qcov, tcov. The H label is separate.
            foldseek_fields = (f_row[1], f_row[3], f_row[4], f_row[5], f_row[6], f_row[7])
            if role == "none":
                counts["n_unlabeled_foldseek"] += 1
            else:
                foldseek_label = f_row[2]
        status = assignment_status(c_h, role, c_row[1] if c_h else "", foldseek_label)
        contrasted_h = c_row[1] if c_h else ""
        evidence = (c_row[2], c_row[3], c_row[4], *foldseek_fields)
        if status == STATUS_AGREED:
            _write(agreed, (c_row[0], contrasted_h, *evidence))
            counts["n_agreed"] += 1
        elif status == STATUS_T_SEED:
            _write(
                t_seeds,
                (
                    c_row[0],
                    foldseek_label,
                    topology_of(foldseek_label),
                    *foldseek_fields,
                    c_row[2],
                    c_row[3],
                    c_row[4],
                ),
            )
            counts["n_t_seeds"] += 1
        elif status == STATUS_SKIP:
            counts["n_neither"] += 1
        else:
            _write(held, (c_row[0], status, contrasted_h, foldseek_label, *evidence))
            counts[f"n_{status}"] += 1

    while current_c is not None or current_f is not None:
        if current_f is None or (
            current_c is not None and current_c[0] < current_f[0]
        ):
            assert current_c is not None
            counts["n_contrasted"] += 1
            consume_pair(current_c, None)
            current_c = next(contrasted_rows, None)
        elif current_c is None or current_f[0] < current_c[0]:
            assert current_f is not None
            counts["n_foldseek"] += 1
            counts["n_foldseek_non_v6"] += 1
            current_f = next(foldseek_rows, None)
        else:
            counts["n_contrasted"] += 1
            counts["n_foldseek"] += 1
            consume_pair(current_c, current_f)
            current_c = next(contrasted_rows, None)
            current_f = next(foldseek_rows, None)
        seen = counts["n_contrasted"]
        if log_every and seen and seen % log_every == 0:
            print(f"merged contrasted rows {seen:,}", file=sys.stderr, flush=True)

    return counts


def assert_sane(counts: dict[str, int], *, expect_contrasted: int, expect_foldseek: int) -> None:
    """Refuse to publish a join that does not match the source inventories."""
    if expect_contrasted and counts["n_contrasted"] != expect_contrasted:
        raise RuntimeError(
            f"contrasted rows {counts['n_contrasted']} != expected {expect_contrasted}"
        )
    if expect_foldseek and counts["n_foldseek"] != expect_foldseek:
        raise RuntimeError(
            f"foldseek rows {counts['n_foldseek']} != expected {expect_foldseek}"
        )
    written = (
        counts["n_agreed"]
        + counts["n_disagree"]
        + counts["n_contrasted_only"]
        + counts["n_foldseek_only"]
        + counts["n_contrasted_h_foldseek_t"]
        + counts["n_t_seeds"]
    )
    v6 = counts["n_contrasted"]
    if written + counts["n_neither"] != v6:
        raise RuntimeError(
            f"written {written} + neither {counts['n_neither']} != v6 {v6}"
        )
    if v6 < 1_000_000:
        return
    if counts["n_agreed"] < 1_000_000:
        raise RuntimeError(f"agreed H count {counts['n_agreed']} is below 1e6")
    if counts["n_t_seeds"] < 100_000:
        raise RuntimeError(f"T-seed count {counts['n_t_seeds']} is below 1e5")
    if counts["n_neither"] < 1_000_000:
        raise RuntimeError(f"neither count {counts['n_neither']} is below 1e6")


class PigzWriter:
    """Stream gzip through pigz so compression does not stall the merge."""

    def __init__(self, path: Path) -> None:
        self._file = path.open("wb")
        self._proc = subprocess.Popen(
            ["pigz", "-1", "-p", "4", "-c"],
            stdin=subprocess.PIPE,
            stdout=self._file,
        )
        if self._proc.stdin is None:
            raise RuntimeError("pigz stdin was not a pipe")
        self._stdin = io.BufferedWriter(self._proc.stdin, buffer_size=1 << 20)

    def write(self, data: bytes) -> int:
        return self._stdin.write(data)

    def close(self) -> None:
        self._stdin.flush()
        self._stdin.close()
        code = self._proc.wait()
        self._file.close()
        if code != 0:
            raise RuntimeError(f"pigz exited {code}")

    def __enter__(self) -> "PigzWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        try:
            self.close()
        except RuntimeError:
            if exc_type is None:
                raise


def open_gzip_writer(path: Path) -> BinaryIO:
    """Level-1 gzip. pigz uses a few cores; the stdlib fallback is one core."""
    if shutil.which("pigz"):
        return PigzWriter(path)
    return gzip.open(path, "wb", compresslevel=1)


def run_merge(
    contrasted_path: Path,
    foldseek_path: Path,
    output_dir: Path,
    *,
    expect_contrasted: int = 0,
    expect_foldseek: int = 0,
    log_every: int = 5_000_000,
) -> dict[str, int]:
    """Merge sorted inputs into output_dir and write summary.json."""
    output_dir.mkdir(parents=True, exist_ok=True)
    agreed_path = output_dir / "agreed_h.tsv.gz"
    held_path = output_dir / "held.tsv.gz"
    t_path = output_dir / "t_seeds.tsv.gz"
    summary_path = output_dir / "summary.json"
    with contrasted_path.open() as contrasted, foldseek_path.open() as foldseek:
        with open_gzip_writer(agreed_path) as agreed, open_gzip_writer(
            held_path
        ) as held, open_gzip_writer(t_path) as t_seeds:
            counts = merge_sorted(
                contrasted,
                foldseek,
                agreed,
                held,
                t_seeds,
                log_every=log_every,
            )
    assert_sane(
        counts,
        expect_contrasted=expect_contrasted,
        expect_foldseek=expect_foldseek,
    )
    summary = {
        "gates": {
            "contrasted_distance_max": DISTANCE_MAX,
            "contrasted_length_min": LENGTH_MIN,
            "foldseek_h_evalue_max": EVALUE_H_MAX,
            "foldseek_file_already": "E<=0.05, min(qTM,tTM)>=0.50, min(qcov,tcov)>=0.60",
        },
        "counts": counts,
        "outputs": {
            "agreed_h": str(agreed_path),
            "held": str(held_path),
            "t_seeds": str(t_path),
        },
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    return counts


def preflight(contrasted_path: Path, foldseek_path: Path, sample: int) -> None:
    """Parse the header and a few data rows of each unsorted source."""
    _check_header(
        contrasted_path,
        ("query_id", "predicted_annotation", "neighbor_id", "distance", "length_ratio"),
        parse_contrasted,
        sample,
    )
    _check_header(
        foldseek_path,
        (
            "query_id",
            "neighbor_id",
            "predicted_h",
            "evalue",
            "qtmscore",
            "ttmscore",
            "qcov",
            "tcov",
        ),
        parse_foldseek,
        sample,
    )


def _check_header(path: Path, expected: tuple[str, ...], parser, sample: int) -> None:
    with path.open() as handle:
        header = handle.readline().rstrip("\r\n").split("\t")
        if tuple(header) != expected:
            raise RuntimeError(f"{path} header {header} != {expected}")
        for line_no, line in enumerate(handle, start=2):
            if line_no - 1 > sample:
                break
            parser(line, line_no)
    print(f"preflight ok {path} sample={sample}", file=sys.stderr)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    check = sub.add_parser("preflight", help="Check headers and sample rows")
    check.add_argument("--contrasted", type=Path, required=True)
    check.add_argument("--foldseek", type=Path, required=True)
    check.add_argument("--sample", type=int, default=20)

    merge = sub.add_parser("merge", help="Merge headerless LC_ALL=C sorted TSVs")
    merge.add_argument("--contrasted", type=Path, required=True)
    merge.add_argument("--foldseek", type=Path, required=True)
    merge.add_argument("--output-dir", type=Path, required=True)
    merge.add_argument("--expect-contrasted", type=int, default=0)
    merge.add_argument("--expect-foldseek", type=int, default=0)
    merge.add_argument("--log-every", type=int, default=5_000_000)

    args = parser.parse_args()
    if args.cmd == "preflight":
        preflight(args.contrasted, args.foldseek, args.sample)
        return
    counts = run_merge(
        args.contrasted,
        args.foldseek,
        args.output_dir,
        expect_contrasted=args.expect_contrasted,
        expect_foldseek=args.expect_foldseek,
        log_every=args.log_every,
    )
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    main()
