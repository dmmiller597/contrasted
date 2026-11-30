#!/usr/bin/env python3
"""Sample 50 train-only CATH superfamilies as a shared H50 holdout.

Eligible: H in locked train, absent from val/test, at least 11 S100 members.
Draw: uniform over those H, seed 42. Used for both the OOD distance gate and
the discovery novel-H set. Does not reuse the S40 roster.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from contrasted.data import load_domain_ids_from_fasta, parse_fasta_header

N_HOLDOUT = 50
SEED = 42
MIN_MEMBERS = 11


def load_sf_map(path: Path) -> dict[str, str]:
    mapping: dict[str, str] = {}
    with path.open() as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            domain_id, superfamily = line.split()
            mapping[domain_id] = superfamily
    return mapping


def parse_fasta(path: Path) -> list[tuple[str, str, str]]:
    """Return (domain_id, header, sequence) in file order."""
    records: list[tuple[str, str, str]] = []
    header: str | None = None
    chunks: list[str] = []
    with path.open() as handle:
        for raw in handle:
            line = raw.strip()
            if line.startswith(">"):
                if header is not None:
                    domain_id = parse_fasta_header(">" + header)
                    records.append((domain_id, header, "".join(chunks)))
                header = line[1:]
                chunks = []
            else:
                chunks.append(line)
        if header is not None:
            domain_id = parse_fasta_header(">" + header)
            records.append((domain_id, header, "".join(chunks)))
    return records


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-dir", type=Path, default=Path("data/cath_s20_split"))
    parser.add_argument(
        "--assignments",
        type=Path,
        default=Path("data/cath-domain-sf-list-c123.txt"),
    )
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--n-holdout", type=int, default=N_HOLDOUT)
    parser.add_argument("--min-members", type=int, default=MIN_MEMBERS)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    split_dir: Path = args.split_dir
    out_sfs = split_dir / "holdout_superfamilies.txt"
    if out_sfs.exists() and not args.force:
        raise SystemExit(f"Refusing to overwrite {out_sfs}. Pass --force.")

    sf_map = load_sf_map(args.assignments)
    train = parse_fasta(split_dir / "train.fasta")
    val_ids = load_domain_ids_from_fasta(split_dir / "val.fasta")
    test_ids = load_domain_ids_from_fasta(split_dir / "test.fasta")
    eval_sfs = {sf_map[i] for i in val_ids} | {sf_map[i] for i in test_ids}
    train_counts: Counter[str] = Counter(sf_map[did] for did, _, _ in train)
    eligible = sorted(
        sf
        for sf, n in train_counts.items()
        if sf not in eval_sfs and n >= args.min_members
    )
    if len(eligible) < args.n_holdout:
        raise SystemExit(
            f"Only {len(eligible)} train-only SFs with >={args.min_members} "
            f"members; need {args.n_holdout}"
        )

    rng = random.Random(args.seed)
    pool = list(eligible)
    rng.shuffle(pool)
    chosen = pool[: args.n_holdout]
    if len(chosen) != args.n_holdout or len(set(chosen)) != args.n_holdout:
        raise SystemExit("holdout sample is not unique")
    if set(chosen) & eval_sfs:
        raise SystemExit("holdout overlaps val/test")

    holdout = set(chosen)
    holdout_records = [
        (did, header, seq) for did, header, seq in train if sf_map[did] in holdout
    ]
    keep_records = [
        (did, header, seq) for did, header, seq in train if sf_map[did] not in holdout
    ]
    out_sfs.write_text("".join(f"{sf}\n" for sf in chosen))
    (split_dir / "holdout_ids.txt").write_text(
        "".join(f"{did}\n" for did, _, _ in holdout_records)
    )
    with (split_dir / "holdouts.fasta").open("w") as handle:
        for _, header, seq in holdout_records:
            handle.write(f">{header}\n{seq}\n")
    with (split_dir / "train_excl_holdouts.fasta").open("w") as handle:
        for _, header, seq in keep_records:
            handle.write(f">{header}\n{seq}\n")
    (split_dir / "train_excl_holdouts_ids.txt").write_text(
        "".join(f"{did}\n" for did, _, _ in keep_records)
    )
    sizes = [train_counts[sf] for sf in chosen]
    manifest = {
        "protocol": "train_only_ge11_uniform",
        "seed": args.seed,
        "n_holdout": args.n_holdout,
        "min_members": args.min_members,
        "n_eligible": len(eligible),
        "holdout_superfamilies": chosen,
        "holdout_domains": len(holdout_records),
        "train_excl_holdouts": len(keep_records),
        "size_min": min(sizes),
        "size_max": max(sizes),
        "sha256": {
            "holdout_superfamilies.txt": sha256_file(out_sfs),
            "holdouts.fasta": sha256_file(split_dir / "holdouts.fasta"),
            "train_excl_holdouts.fasta": sha256_file(
                split_dir / "train_excl_holdouts.fasta"
            ),
        },
        "note": (
            "Uniform sample of train-only H with >=11 S100 members. "
            "Shared OOD-gate and discovery novel set. Not the S40 roster."
        ),
    }
    (split_dir / "holdout_summary.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )
    print(
        json.dumps(
            {
                "n_eligible": manifest["n_eligible"],
                "holdout_domains": manifest["holdout_domains"],
                "size_min": manifest["size_min"],
                "size_max": manifest["size_max"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
