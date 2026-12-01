#!/usr/bin/env python3
"""List test queries whose superfamily is reachable in the train-only TEDLH gallery.

TEDLH spans only part of CATH, so a train-only gallery cannot contain every
training superfamily. Queries outside its span have no correct answer available
at any HH-suite sensitivity, which caps TEDLH's full-roster accuracy below the
other Table 1 methods. This script writes the subset on which all methods can be
compared without that handicap.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[3]))  # repository root
from reproduce.paths import SAN  # noqa: E402  (set in .env)

import argparse
import json
from pathlib import Path

CLASSES = ("tedlh_class1", "tedlh_class2", "tedlh_class3")


def gallery_seed_domains(gallery_dir: Path) -> set[str]:
    """CATH seed domains present in a gallery, from ``<seed>_<ted_id>`` index keys."""
    seeds: set[str] = set()
    for class_name in CLASSES:
        index = gallery_dir / class_name / f"{class_name}_hhm.ffindex"
        for line in index.read_text().splitlines():
            if line.strip():
                seeds.add(line.split("\t", 1)[0].rsplit("_", 1)[0])
    return seeds


def load_label_map(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    with path.open() as fh:
        for line in fh:
            parts = line.split()
            if len(parts) >= 2:
                out[parts[0]] = parts[1]
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=("S20", "S40"), required=True)
    p.add_argument(
        "--root",
        type=Path,
        default=Path(SAN),
    )
    p.add_argument(
        "--gallery-dir",
        type=Path,
        default=None,
        help="Train-only TEDLH gallery (class1/2/3 ffindex). "
        "Default: <root>/.cache/tedlh/dbs/tedlh-trainonly-<split>.",
    )
    p.add_argument("--out-dir", type=Path, default=None)
    args = p.parse_args()

    lower = args.split.lower()
    split_dir = args.root / f"data/cath_{lower}_split"
    gallery_dir = args.gallery_dir or (
        args.root / f".cache/tedlh/dbs/tedlh-trainonly-{lower}"
    )
    out_dir = args.out_dir or args.root / "analysis/baselines/tedlh/reachability"
    out_dir.mkdir(parents=True, exist_ok=True)

    label_map = load_label_map(args.root / "data/cath-domain-sf-list-c123.txt")
    train_ids = {
        ln.strip()
        for ln in (split_dir / "train_ids.txt").read_text().split()
        if ln.strip()
    }
    test_ids = [
        ln.strip()
        for ln in (split_dir / "test_ids.txt").read_text().splitlines()
        if ln.strip()
    ]

    gallery_sfs = {
        label_map[d] for d in gallery_seed_domains(gallery_dir) if d in label_map
    }
    train_sfs = {label_map[d] for d in train_ids if d in label_map}

    reachable = [qid for qid in test_ids if label_map[qid] in gallery_sfs]
    (out_dir / f"reachable_{lower}.txt").write_text("\n".join(reachable) + "\n")

    summary = {
        "split": args.split,
        "n_test": len(test_ids),
        "n_reachable": len(reachable),
        "frac_reachable": len(reachable) / len(test_ids),
        "gallery_superfamilies": len(gallery_sfs),
        "train_superfamilies": len(train_sfs),
    }
    (out_dir / f"reachability_{lower}.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
