"""Compare the threshold-sensitivity runs (sens_setup.py) per S50 tier: clusters, known, related, novel superfamilies,
novel folds, and novel superfamilies with no structural precedent (not covered by ECOD / PDB / CATH class 4, not
membrane-like; s6_tiers.py). The main run (all clusters >= 2 S50) is listed for reference.
Writes WORK/sensitivity/compare.tsv.
Usage: sens_compare.py CONFIG
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

CFG = json.load(open(sys.argv[1])); W = Path(CFG["paths"]["work"])


def one(d: Path, label: str) -> pd.DataFrame:
    r = pd.read_csv(d / "s5_report/report_tiers.tsv", sep="\t")
    a = pd.read_csv(d / "s6_annotate/annot_tiers.tsv", sep="\t"); a = a[a.set == "novel_groups"]
    r["related"] = r.related_profile + r.related_via_link
    x = r[["min_s50", "stage2_clusters", "known", "related", "novel_superfamilies", "novel_fold"]].merge(
        a[["min_s50", "no_precedent", "no_precedent_novel_fold"]], on="min_s50")
    x.insert(0, "run", label); return x


def main() -> None:
    rows = [one(W, "main t0.35 (>= 2 S50 clusters)")]
    for d in sorted((W / "sensitivity").glob("t*_s*")):
        if (d / "s6_annotate/annot_tiers.tsv").exists():
            rows.append(one(d, d.name))
    tab = pd.concat(rows, ignore_index=True); tab = tab[tab.min_s50 >= 5]
    tab.to_csv(W / "sensitivity/compare.tsv", sep="\t", index=False); print(tab.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
