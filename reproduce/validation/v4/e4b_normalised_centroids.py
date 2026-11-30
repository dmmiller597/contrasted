#!/usr/bin/env python3
"""E4b: normalised-centroid sensitivity row for Supplementary Table 31 (review.md M14, 2026-11-16).

The pre-specified grouping links novel-fold clusters by size-weighted average linkage on
1 - <m_i, m_j> with m the unnormalised member mean, which equals the mean pairwise cosine
distance between members. The sensitivity re-normalises each mean to unit length before the
same UPGMA (centroid cosine distance at the first step, Lance-Williams average afterwards).

Control recall and false links for re-normalised centroids at tau = 0.25 come from the
existing ws4 post hoc (outputs/natcomms_v3/ws4/posthoc_distance_variants.tsv, written by
analysis/natcomms_v3/ws4_posthoc.py); this script adds the novel-set partition.

  uv run --frozen --no-sync python analysis/natcomms_v4/e4b_normalised_centroids.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis/natcomms_v4"))
import e4_cluster_link_calibration as e4  # noqa: E402

TAU = 0.25
VARIANTS = ROOT / "outputs/natcomms_v3/ws4/posthoc_distance_variants.tsv"


def partition(means: np.ndarray, sizes: np.ndarray, tau: float = TAU) -> dict:
    merges = e4.upgma_weighted(means, sizes.astype(float), stop_sim=1.0 - tau - 1e-6)
    return e4.group_row(
        e4.avg_linkage_groups(merges, len(means), tau), sizes.astype(float)
    )


def main() -> None:
    units, sizes, means = e4.load_units()
    unit = means / np.linalg.norm(means, axis=1, keepdims=True)
    out = {"tau": TAU, "units": len(units)}
    out["unnormalised"] = partition(means, sizes)
    out["normalised"] = partition(unit, sizes)

    v = pd.read_csv(VARIANTS, sep="\t")
    for key, control in (
        ("seen", "seen (production head"),
        ("withheld", "unseen (H50 head"),
    ):
        for name, dist in (
            ("unnormalised", "mean_pairwise"),
            ("normalised", "normalised_centroid"),
        ):
            r = v[
                v.control.str.startswith(control) & v.distance.str.startswith(dist)
            ].iloc[0]
            out[name][f"{key}_recall"] = float(r.recall)
            out[name][f"{key}_flr"] = float(r.flr)
            out[name][f"{key}_n_same_div"] = int(r.n_same_div)

    ref = pd.read_csv(e4.OUT / "novel_application_curve.tsv", sep="\t")
    ref = ref[
        (ref.rule == "a_avg_linkage")
        & (ref["set"] == "novel")
        & np.isclose(ref.tau, TAU)
    ].iloc[0]
    if (ref.units_in_groups, ref.multi_unit_groups) != (
        out["unnormalised"]["units_in_groups"],
        out["unnormalised"]["multi_unit_groups"],
    ):
        raise SystemExit("unnormalised partition does not reproduce E4 stage 3")
    path = e4.OUT / "normalised_centroid_sensitivity.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
