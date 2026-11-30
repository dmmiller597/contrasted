"""Superfamily-equivalents: how many CATH-superfamily-sized units the novel groups correspond to, calibrated on known clusters.

The merge rule is applied unchanged among known clusters (qc_purity.py -> qc_purity/groups.parquet, `group_reciprocal`).
At S50 tier k, known groups with >= k S50 clusters are counted per superfamily (majority superfamily of each group's clusters
is not needed: a group is attributed to each superfamily it carries). Three estimators of superfamilies per group:
  global        n_superfamilies / n_groups over all known superfamilies (pulled down by giant superfamilies)
  size_matched  each known group weighs 1 / (groups of its superfamily at tier k); the mean weight is taken within bins of
                group size (S50 clusters) and applied to the novel groups' own sizes. Matches on an observable of the
                novel group, so no assumption about the (unknown) size of novel superfamilies.
  no_giants     global, excluding the largest quarter of superfamilies by total S50 clusters (giants unlikely among novel)
95% intervals: 500 bootstrap resamples of known superfamilies.
Applied to novel groups and to no-precedent groups (s6_tiers.py definition).
Writes WORK/qc_purity/sf_equivalents.tsv and sf_equivalents_bins.tsv.
Usage: sf_equivalents.py CONFIG
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s6_tiers import no_precedent  # noqa: E402

CFG = json.load(open(sys.argv[1])); PAR = CFG["params"]; W = Path(CFG["paths"]["work"]); O = W / "qc_purity"
TIERS = [PAR["report_min_s50"], *PAR["report_tiers"]]
BINS = [0, 5, 10, 20, 50, 100, 300, 1000, np.inf]
RNG = np.random.default_rng(0); NBOOT = 500


def known_groups(kn: pd.DataFrame, k: int) -> pd.DataFrame:
    """One row per (group, superfamily) for groups with >= k S50; weight = 1 / groups of that superfamily."""
    gs = kn.groupby("group_reciprocal").s50.sum()
    sub = kn[kn.group_reciprocal.map(gs) >= k]
    gsf = sub.groupby(["group_reciprocal", "sf"]).size().reset_index()[["group_reciprocal", "sf"]]
    gsf["size"] = gsf.group_reciprocal.map(gs).values
    gsf["n_groups_sf"] = gsf.sf.map(gsf.sf.value_counts()).values
    gsf["sf_s50"] = gsf.sf.map(kn.groupby("sf").s50.sum()).values
    # a group carrying m superfamilies counts 1/m towards each, so weights sum to the number of superfamilies
    gsf["share"] = 1 / gsf.group_reciprocal.map(gsf.group_reciprocal.value_counts()).values
    return gsf


def estimators(sf_id: np.ndarray, share: np.ndarray, w: np.ndarray, gbin: np.ndarray, giant: np.ndarray,
               nbin_novel: np.ndarray) -> tuple[dict, np.ndarray]:
    """Row-level (group x superfamily) form; a group's shares sum to 1, so sums of `share` count groups exactly.
    sf_per_group in a size bin = sum(w) / sum(share) = mean over the bin's groups of their weight."""
    nb = len(BINS) - 1
    sw = np.bincount(gbin, w, nb); ss = np.bincount(gbin, share, nb)
    bw = np.divide(sw, ss, out=np.full(nb, np.nan), where=ss > 0)
    bw = np.where(np.isnan(bw), w.sum() / share.sum(), bw)
    n_sf = len(np.unique(sf_id)); ng = ~giant
    return ({"global": len(nbin_novel) * n_sf / share.sum(), "size_matched": float(bw[nbin_novel].sum()),
             "no_giants": len(nbin_novel) * len(np.unique(sf_id[ng])) / share[ng].sum()}, bw)


def main() -> None:
    kn = pd.read_parquet(O / "groups.parquet")
    ga = pd.read_parquet(W / "s6_annotate/groups_annot.parquet"); nov = ga[ga.status == "novel"].copy()
    nov["no_precedent"] = no_precedent(nov)
    rows, bins_out = [], []
    for k in TIERS:
        gsf = known_groups(kn, k).sort_values("sf", kind="mergesort").reset_index(drop=True)
        sf_codes, sfs = pd.factorize(gsf.sf)
        share, w = gsf.share.values, (gsf.share / gsf.n_groups_sf).values
        gbin = np.digitize(gsf["size"].values, BINS[1:-1])
        giant = (gsf.sf_s50 > gsf.drop_duplicates("sf").sf_s50.quantile(0.75)).values
        start = np.searchsorted(sf_codes, np.arange(len(sfs))); stop = np.append(start[1:], len(gsf))
        for what, sel in [("novel", nov.s50 >= k), ("no_precedent", (nov.s50 >= k) & nov.no_precedent)]:
            nbin = np.digitize(nov.s50[sel].values, BINS[1:-1])
            est, bw = estimators(sf_codes, share, w, gbin, giant, nbin)
            boot = []
            for _ in range(NBOOT):
                pick = RNG.integers(0, len(sfs), len(sfs))     # resampled superfamilies keep their own rows
                lens = stop[pick] - start[pick]
                idx = np.repeat(start[pick] - np.cumsum(np.r_[0, lens[:-1]]), lens) + np.arange(lens.sum())
                boot.append(estimators(np.repeat(np.arange(len(pick)), lens), share[idx], w[idx], gbin[idx], giant[idx], nbin)[0])
            r = {"min_s50": k, "set": what, "groups": int(sel.sum()), "known_sf": len(sfs), "known_groups": int(gsf.group_reciprocal.nunique())}
            for e in est:
                v = np.array([x[e] for x in boot])
                r[e] = round(est[e]); r[f"{e}_lo"] = round(np.quantile(v, 0.025)); r[f"{e}_hi"] = round(np.quantile(v, 0.975))
            rows.append(r)
            if what == "novel":
                bins_out.append(pd.DataFrame({"min_s50": k, "size_bin": [f"[{BINS[i]}, {BINS[i + 1]})" for i in range(len(BINS) - 1)],
                                              "sf_per_group": bw, "known_groups": np.bincount(gbin, share, len(BINS) - 1).round().astype(int),
                                              "novel_groups": np.bincount(nbin, minlength=len(BINS) - 1)}))
            print(r, flush=True)
    tab = pd.DataFrame(rows); tab.to_csv(O / "sf_equivalents.tsv", sep="\t", index=False)
    pd.concat(bins_out).to_csv(O / "sf_equivalents_bins.tsv", sep="\t", index=False)
    print(tab.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
