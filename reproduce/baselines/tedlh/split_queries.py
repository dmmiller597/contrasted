#!/usr/bin/env python3
"""Split a multi-FASTA into one file per CATH domain id (Table 1 test headers)."""

from __future__ import annotations

import argparse
import re
from pathlib import Path

HEADER_RE = re.compile(r"^>cath\|[^|]+\|([^/\s|]+)")


def domain_id(header: str) -> str:
    m = HEADER_RE.match(header)
    if m:
        return m.group(1)
    # Fallback: first token after '>'
    return header[1:].split()[0].split("/")[0]


def split_fasta(fasta: Path, out_dir: Path, ids: set[str] | None) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    qid: str | None = None
    chunks: list[str] = []
    with fasta.open() as fh:
        for line in fh:
            if line.startswith(">"):
                if qid is not None and (ids is None or qid in ids):
                    (out_dir / f"{qid}.fasta").write_text("".join(chunks))
                    n += 1
                qid = domain_id(line.rstrip("\n"))
                chunks = [f">{qid}\n"]
            else:
                if qid is not None:
                    chunks.append(line)
        if qid is not None and (ids is None or qid in ids):
            (out_dir / f"{qid}.fasta").write_text("".join(chunks))
            n += 1
    return n


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--fasta", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument(
        "--ids",
        type=Path,
        default=None,
        help="Optional id list; default = all sequences in FASTA",
    )
    p.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on number of ids (smoke)",
    )
    args = p.parse_args()
    ids: set[str] | None = None
    if args.ids is not None:
        ordered = [ln.strip() for ln in args.ids.read_text().splitlines() if ln.strip()]
        if args.limit is not None:
            ordered = ordered[: args.limit]
        ids = set(ordered)
    elif args.limit is not None:
        # Read first N ids from fasta order
        ordered = []
        with args.fasta.open() as fh:
            for line in fh:
                if line.startswith(">"):
                    ordered.append(domain_id(line.rstrip("\n")))
                    if len(ordered) >= args.limit:
                        break
        ids = set(ordered)
    n = split_fasta(args.fasta, args.out_dir, ids)
    print(f"wrote {n} query FASTAs → {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
