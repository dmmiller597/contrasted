#!/usr/bin/env python3
"""Parse HH-suite .hhr files into a Table-1-style prediction TSV.

Variants differ only in which gallery was searched:

``lite``       ~50k one-profile-per-CATH-domain HMMs (single ``.hhr`` per query)
``full``       ~934k TED-member profiles, class1/2/3 (three ``.hhr`` per query)
``trainonly``  ``full`` restricted to profiles seeded by training-split domains

``--exclude-self`` drops hits whose seed domain is the query itself. That is a
leakage *diagnostic* for the ``full`` gallery, not a fair-gallery substitute: it
removes the query's own profile but keeps the near-identical domains the split
deliberately excluded from training. Use ``trainonly`` for reportable numbers.
"""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[3]))  # repository root
from reproduce.paths import SAN, SCRATCH  # noqa: E402  (set in .env)

import argparse
import re
from dataclasses import dataclass
from pathlib import Path

CATH_H_RE = re.compile(r"\b(\d+\.\d+\.\d+\.\d+)\b")
# HH-suite summary lines look like:
#   No Hit                             Prob E-value ...
#    1 name                            99.8 3.4E-28 ...
HIT_RE = re.compile(r"^\s*(\d+)\s+(\S+)\s+(\d+\.\d+)\s+([0-9.eE+-]+)\s+")


@dataclass(frozen=True)
class Variant:
    """Where a variant's .hhr files live and how they are laid out."""

    run_suffix: str
    per_class: bool


VARIANTS = {
    "lite": Variant("", per_class=False),
    "full": Variant("_full", per_class=True),
    "trainonly": Variant("_trainonly", per_class=True),
}


@dataclass(frozen=True)
class Hit:
    """One row of an .hhr summary table."""

    rank: int
    target: str
    prob: float
    line: str

    @property
    def seed_domain(self) -> str | None:
        """Names are ``SFAM|SEED_DOMAIN|TED_ID|...``; lite names are bare ids."""
        parts = self.target.split("|")
        return parts[1] if len(parts) > 1 else None


def load_label_map(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    with path.open() as fh:
        for line in fh:
            parts = line.split()
            if len(parts) >= 2:
                out[parts[0]] = parts[1]
    return out


def cath_id_from_hit_name(name: str) -> str:
    """TEDLH-lite hit names are CATH domain ids, often with a .faa suffix."""
    base = name.split()[0]
    for suffix in (".faa", ".hhm"):
        if base.endswith(suffix):
            return base[: -len(suffix)]
    return base


def parse_hits(hhr_text: str) -> tuple[list[Hit], list[str]]:
    """Return every summary-table row (HH-suite emits them in descending Prob)."""
    lines = hhr_text.splitlines()
    hits: list[Hit] = []
    in_hits = False
    for line in lines:
        if line.lstrip().startswith("No Hit"):
            in_hits = True
            continue
        if not in_hits:
            continue
        if not line.strip():
            break
        m = HIT_RE.match(line)
        if not m:
            # End of summary table (alignment section starts with "No 1").
            stripped = line.lstrip()
            if stripped.startswith("No ") or stripped.startswith("Done"):
                break
            continue
        hits.append(Hit(int(m.group(1)), m.group(2), float(m.group(3)), line))
    return hits, lines


def resolve_sf(hit: Hit, lines: list[str], label_map: dict[str, str]) -> str | None:
    """Superfamily of a hit: from the name, else the alignment header, else the map."""
    cath = CATH_H_RE.search(hit.target) or CATH_H_RE.search(hit.line)
    if cath:
        return cath.group(1)

    block_re = re.compile(rf"^No {hit.rank}\s+(.+)$")
    for line in lines:
        bm = block_re.match(line)
        if bm:
            cath = CATH_H_RE.search(bm.group(1))
            return cath.group(1) if cath else None
    # TEDLH-lite: map CATH-PDB representative id -> SF via label map.
    return label_map.get(cath_id_from_hit_name(hit.target))


def best_hit(
    paths: list[Path], label_map: dict[str, str], *, exclude_self: str | None
) -> tuple[Hit, str | None] | None:
    """Highest-Prob acceptable hit across the query's .hhr files."""
    candidates: list[tuple[Hit, list[str]]] = []
    for path in paths:
        if not path.is_file() or path.stat().st_size == 0:
            continue
        hits, lines = parse_hits(path.read_text(errors="replace"))
        candidates.extend((hit, lines) for hit in hits)

    candidates.sort(key=lambda pair: -pair[0].prob)
    for hit, lines in candidates:
        if exclude_self is not None and hit.seed_domain == exclude_self:
            continue
        return hit, resolve_sf(hit, lines, label_map)
    return None


def hhr_paths_for_query(hhr_dir: Path, qid: str, variant: Variant) -> list[Path]:
    if variant.per_class:
        return [hhr_dir / f"{qid}.{tag}.hhr" for tag in ("c1", "c2", "c3")]
    return [hhr_dir / f"{qid}.hhr"]


def build_tsv(
    *,
    split_dir: Path,
    hhr_dir: Path,
    label_map: dict[str, str],
    out_tsv: Path,
    min_prob: float,
    variant: Variant,
    exclude_self: bool,
    partition: str = "test",
) -> tuple[int, int]:
    ids = [
        ln.strip()
        for ln in (split_dir / f"{partition}_ids.txt").read_text().splitlines()
        if ln.strip()
    ]
    missing_labels = [qid for qid in ids if qid not in label_map]
    if missing_labels:
        raise KeyError(
            f"{len(missing_labels)} ids lack labels (e.g. {missing_labels[:3]})"
        )

    lines = ["query_id\ttarget_id\ttrue_sf\tpredicted_sf\tscore"]
    answered = 0
    for qid in ids:
        found = best_hit(
            hhr_paths_for_query(hhr_dir, qid, variant),
            label_map,
            exclude_self=qid if exclude_self else None,
        )
        target, score, pred = "", "", "no_hit"
        if found is not None:
            hit, sf = found
            target = hit.target
            score = f"{hit.prob:.1f}"
            if sf and hit.prob >= min_prob:
                pred = sf
                answered += 1
        lines.append(f"{qid}\t{target}\t{label_map[qid]}\t{pred}\t{score}")

    out_tsv.parent.mkdir(parents=True, exist_ok=True)
    out_tsv.write_text("\n".join(lines) + "\n")
    return len(ids), answered


def pred_name_for(
    split: str,
    variant_name: str,
    exclude_self: bool,
    partition: str = "test",
) -> str:
    suffix = "_selfexcl" if exclude_self else ""
    partition_suffix = "_val" if partition == "val" else ""
    return f"{split}_tedlh_{variant_name}{suffix}{partition_suffix}"


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=("S20", "S40"), required=True)
    p.add_argument("--variant", choices=tuple(VARIANTS), default="lite")
    p.add_argument("--partition", choices=("test", "val"), default="test")
    p.add_argument(
        "--exclude-self",
        action="store_true",
        help="Drop hits seeded by the query itself (diagnostic; see module docstring).",
    )
    p.add_argument(
        "--root",
        type=Path,
        default=Path(SAN),
    )
    p.add_argument("--scratch", type=Path, default=Path(SCRATCH))
    p.add_argument("--min-prob", type=float, default=50.0)
    p.add_argument(
        "--label-map",
        type=Path,
        default=None,
        help="Default: <root>/data/cath-domain-sf-list-c123.txt",
    )
    p.add_argument(
        "--hhr-dir",
        type=Path,
        default=None,
        help="Override the default scratch tedlh_runs/.../hhr directory.",
    )
    p.add_argument(
        "--out-tsv",
        type=Path,
        default=None,
        help="Override the default table1_preds TSV path.",
    )
    args = p.parse_args()

    variant = VARIANTS[args.variant]
    split_dir = args.root / f"data/cath_{args.split.lower()}_split"
    out_root = args.scratch / "outputs/classification_accuracy"
    partition_suffix = "_val" if args.partition == "val" else ""
    hhr_dir = args.hhr_dir or (
        out_root
        / "tedlh_runs"
        / f"{args.split}{variant.run_suffix}{partition_suffix}"
        / "hhr"
    )
    pred_name = pred_name_for(
        args.split, args.variant, args.exclude_self, args.partition
    )
    out_tsv = args.out_tsv or (
        out_root / "table1_preds" / pred_name / "tedlh_results.tsv"
    )

    label_map = load_label_map(
        args.label_map or args.root / "data/cath-domain-sf-list-c123.txt"
    )
    n, answered = build_tsv(
        split_dir=split_dir,
        hhr_dir=hhr_dir,
        label_map=label_map,
        out_tsv=out_tsv,
        min_prob=args.min_prob,
        variant=variant,
        exclude_self=args.exclude_self,
        partition=args.partition,
    )
    print(
        f"{pred_name}: wrote {out_tsv} "
        f"({answered}/{n} answered above Prob>={args.min_prob})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
