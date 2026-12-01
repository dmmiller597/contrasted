#!/usr/bin/env python3
"""E1b: do annotated catalytic / binding residues of ContrasTED-gained domains align to annotated site residues of same-SF domains more than to same-topology analogues?

Pairs come from exhaustive Foldseek AA+3Di alignments (pairs/hits_*.m8). Per PRESPEC E1b: for each query, <= 10 reference domains of its SF (other protein) and <= 10 of the same CATH
topology but another SF; statistic = excess = f_obs - f_null per pair, weighted by the number of aligned query site residues, matched on bitscore deciles.
usage: analysis.py OUTDIR
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from residue_mapping import aligned_pairs
from domain_data import OUT, SEED, log

outd = Path(sys.argv[1])
outd.mkdir(exist_ok=True)
D = OUT / "pairs"
dom = pd.read_csv(D / "dom_table.tsv", sep="\t", dtype={"acc": str, "sf": str}, keep_default_na=False).set_index("id")
import os
_ds = pd.read_csv(D / "dom_sites.tsv", sep="\t")
if os.environ.get("SITE_KIND"):
    _ds = _ds[_ds["kind"] == os.environ["SITE_KIND"]]
sites = _ds.groupby("id")["idx"].apply(set).to_dict()
topo = lambda s: ".".join(s.split(".")[:3])
rng = np.random.default_rng(SEED)
rows = []
accof, sfof, hcof = dom["acc"].to_dict(), dom["sf"].to_dict(), dom["hc"].to_dict()
for name in ("e1b_gain", "e1b_ctrl"):
    cur, res = None, {"homologue": [], "analogue": []}
    seen = {"homologue": 0, "analogue": 0}

    def finalize(q):
        if q is None:
            return
        qs = sites.get(q, set())
        for kind, lines in res.items():
            for ln in lines:
                f = ln.rstrip("\n").split("\t")
                ts = sites.get(f[1], set())
                ap = aligned_pairs(int(f[6]), f[10], int(f[8]), f[11])
                qsite_cols = [(a_, b_) for a_, b_ in ap if a_ in qs]
                if not qsite_cols or not ts or not ap:
                    continue
                n_a = len(qsite_cols)
                f_obs = sum(b_ in ts for _, b_ in qsite_cols) / n_a
                f_null = sum(b_ in ts for _, b_ in ap) / len(ap)
                rows.append({"set": name, "query": q, "acc": accof[q], "target": f[1], "kind": kind, "bits": float(f[5]), "fident": float(f[2]), "n_a": n_a,
                             "f_obs": f_obs, "f_null": f_null, "excess": f_obs - f_null, "q_sf": sfof[q], "hc": int(hcof[q]), "len_aln": len(ap)})

    n_lines = 0
    with open(D / f"hits_{name}.m8") as fh:
        for line in fh:
            n_lines += 1
            f = line.split("\t", 3)
            q, t = f[0], f[1]
            if q != cur:
                finalize(cur)
                cur, res, seen = q, {"homologue": [], "analogue": []}, {"homologue": 0, "analogue": 0}
            if q == t or accof.get(q) == accof.get(t):
                continue
            qs_, ts_ = sfof.get(q, ""), sfof.get(t, "")
            if not qs_ or not ts_:
                continue
            kind = "homologue" if qs_ == ts_ else ("analogue" if topo(qs_) == topo(ts_) else "")
            if not kind:
                continue
            seen[kind] += 1
            if len(res[kind]) < 10:
                res[kind].append(line)
            else:
                j = int(rng.integers(0, seen[kind]))
                if j < 10:
                    res[kind][j] = line
    finalize(cur)
    log(f"{name}: {n_lines:,} hit lines streamed")
pr = pd.DataFrame(rows)
pr.to_csv(outd / "e1b_pairs.tsv", sep="\t", index=False)
log(f"pairs {len(pr):,}: " + str(pr.groupby(["set", "kind"]).size().to_dict()))


def matched(df, n_boot=1000):
    """Excess difference homologue - analogue, bitscore-decile matched, weighted by aligned query site residues; bootstrap over query proteins."""
    df = df.reset_index(drop=True)
    if (df.kind == "homologue").sum() < 10 or (df.kind == "analogue").sum() < 10:
        return np.nan, np.nan, np.nan, np.nan, np.nan, int((df.kind == "homologue").sum()), int((df.kind == "analogue").sum())
    edges = np.unique(np.quantile(df.loc[df.kind == "homologue", "bits"], np.linspace(0, 1, 11)))
    edges[0], edges[-1] = -np.inf, np.inf
    bits, ex, w = df["bits"].to_numpy(), df["excess"].to_numpy(), df["n_a"].to_numpy(float)
    hom = (df["kind"] == "homologue").to_numpy()
    dec = np.digitize(bits, edges) - 1
    K = len(edges) - 1

    def est(ix):
        diffs, wts, mh_, ma_ = [], [], [], []
        for k in range(K):
            xh = ix[(dec[ix] == k) & hom[ix]]
            xa = ix[(dec[ix] == k) & ~hom[ix]]
            if len(xh) and len(xa) and w[xh].sum() > 0 and w[xa].sum() > 0:
                eh, ea = np.average(ex[xh], weights=w[xh]), np.average(ex[xa], weights=w[xa])
                diffs.append(eh - ea); wts.append(len(xh)); mh_.append(eh); ma_.append(ea)
        if not diffs:
            return np.nan, np.nan, np.nan
        return np.average(diffs, weights=wts), np.average(mh_, weights=wts), np.average(ma_, weights=wts)

    d0, h0, a0 = est(np.arange(len(df)))
    groups = [g.to_numpy() for _, g in df.groupby("acc").groups.items()]
    bs = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(groups), size=len(groups))
        bs.append(est(np.concatenate([groups[i] for i in pick]))[0])
    bs = np.array([b for b in bs if not np.isnan(b)])
    return d0, np.quantile(bs, 0.025), np.quantile(bs, 0.975), h0, a0, int(hom.sum()), int((~hom).sum())


out = []
for label, sub in (("gain_co_ct", pr[pr["set"] == "e1b_gain"]), ("gain_co_only", pr[(pr["set"] == "e1b_gain") & (pr["hc"] == 3)]),
                   ("gain_ct", pr[(pr["set"] == "e1b_gain") & (pr["hc"] == 5)]), ("agreed_control", pr[pr["set"] == "e1b_ctrl"])):
    d, lo, hi, eh, ea, nh, na = matched(sub)
    out.append({"group": label, "query_domains": sub["query"].nunique(), "query_proteins": sub["acc"].nunique(), "hom_pairs": nh, "ana_pairs": na,
                "excess_homologue": eh, "excess_analogue": ea, "difference": d, "lo": lo, "hi": hi})
res = pd.DataFrame(out)
res.to_csv(outd / "e1b_summary.tsv", sep="\t", index=False)
pd.set_option("display.width", 220)
print(res.to_string(index=False))
