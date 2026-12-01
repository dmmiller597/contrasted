#!/usr/bin/env python3
"""Build a train-only TEDLH gallery by subsetting ffindex files.

Every TEDLH profile is keyed ``<CATH_SEED_DOMAIN>_<TED_ID>``. Table 1's contract
is "lookup = CATH train only", so a fair gallery keeps only profiles whose seed
domain is in that split's ``train_ids.txt``.

ffindex is a plain ``(key, offset, length)`` table over a shared ``.ffdata`` blob,
so restricting the gallery only means dropping index rows: the ~5 GB of ``.ffdata``
is shared by symlink and never rewritten. All three index types must be filtered --
``cs219`` drives the prefilter, so leaving it intact would silently keep the full
gallery searchable.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[3]))  # repository root
from reproduce.paths import SAN  # noqa: E402  (set in .env)

import argparse
from pathlib import Path

CLASSES = ("tedlh_class1", "tedlh_class2", "tedlh_class3")
INDEX_KINDS = ("hhm", "a3m", "cs219")


def seed_domain(key: str) -> str:
    """``133lA00_P069629`` -> ``133lA00`` (the CATH domain the profile is built on)."""
    return key.rsplit("_", 1)[0]


def filter_index(src: Path, dest: Path, keep: set[str]) -> tuple[int, int]:
    """Copy ffindex rows whose seed domain is in ``keep``. Returns (kept, total)."""
    kept_lines = []
    total = 0
    with src.open() as fh:
        for line in fh:
            if not line.strip():
                continue
            total += 1
            if seed_domain(line.split("\t", 1)[0]) in keep:
                kept_lines.append(line)
    # Source order is already sorted by key; filtering preserves it, which
    # ffindex's binary search depends on.
    dest.write_text("".join(kept_lines))
    return len(kept_lines), total


def link_data(src: Path, dest: Path) -> None:
    """Point at the original .ffdata rather than copying ~5 GB per split."""
    if dest.is_symlink() or dest.exists():
        dest.unlink()
    dest.symlink_to(src.resolve())


def build_split(
    *, split: str, full_dir: Path, out_dir: Path, train_ids: set[str]
) -> None:
    for class_name in CLASSES:
        src_dir = full_dir / class_name
        dest_dir = out_dir / class_name
        dest_dir.mkdir(parents=True, exist_ok=True)
        for kind in INDEX_KINDS:
            stem = f"{class_name}_{kind}"
            kept, total = filter_index(
                src_dir / f"{stem}.ffindex", dest_dir / f"{stem}.ffindex", train_ids
            )
            link_data(src_dir / f"{stem}.ffdata", dest_dir / f"{stem}.ffdata")
            if kind == "hhm":
                pct = 100 * kept / total if total else 0.0
                print(
                    f"  {split} {class_name}: {kept:,}/{total:,} profiles ({pct:.1f}%)"
                )


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=("S20", "S40"), required=True)
    p.add_argument(
        "--root",
        type=Path,
        default=Path(SAN),
    )
    p.add_argument("--full-dir", type=Path, default=None)
    p.add_argument("--out-dir", type=Path, default=None)
    args = p.parse_args()

    cache = args.root / ".cache/tedlh/dbs"
    full_dir = args.full_dir or cache / "tedlh-full"
    out_dir = args.out_dir or cache / f"tedlh-trainonly-{args.split.lower()}"

    train_path = args.root / f"data/cath_{args.split.lower()}_split/train_ids.txt"
    train_ids = {
        line.strip() for line in train_path.read_text().split() if line.strip()
    }
    print(f"[{args.split}] {len(train_ids):,} train domains -> {out_dir}")

    build_split(
        split=args.split, full_dir=full_dir, out_dir=out_dir, train_ids=train_ids
    )
    print(f"[{args.split}] done")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
