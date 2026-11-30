#!/usr/bin/env python3
"""E11: (a) functional-site transfer by ContrasTED distance band; (b) enzyme-function (EC) agreement for same-superfamily vs same-topology references.

Pairs are the E1b pairs (17_e1b_analysis.py: per query domain, up to 10 same-superfamily and 10 same-topology / other-superfamily reference domains of other reviewed
proteins, exhaustive Foldseek AA+3Di). Homologue and analogue pairs are compared within deciles of Foldseek bit score, as in E1b; 95% intervals from 1,000 bootstrap
samples of query proteins (seed 20261112).
(a) excess (E1b statistic) for ContrasTED additions by the query's ContrasTED distance to the nearest CATH reference (sp_frame.tsv d): <=0.10, 0.10-0.15, 0.15-0.20, 0.20-0.25.
(b) EC numbers from the Swiss-Prot DE lines (uniprot_sprot.dat.gz, 2026-10). A pair is evaluable when both proteins have an EC number; y = the two proteins share an EC number
    to the third level (x.y.z) / to all four levels. Shown for ContrasTED additions, agreed controls and additions by distance band.

usage: 27_e11_ec_bands.py OUTDIR
"""
import gzip
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from v7lib import OUT, P, SEED, log

outd = Path(sys.argv[1])
outd.mkdir(exist_ok=True)
rng = np.random.default_rng(SEED)
BANDS = [(0.0, 0.10, "<= 0.10"), (0.10, 0.15, "0.10-0.15"), (0.0, 0.15, "<= 0.15"), (0.15, 0.20, "0.15-0.20"), (0.20, 0.25, "0.20-0.25")]

# ---- EC numbers per Swiss-Prot accession (primary accession)
EC = re.compile(r"EC=([0-9n.\-]+)")
ec = {}
acc = None
with gzip.open(P / "data/external_2026-10/uniprot_sprot.dat.gz", "rt") as fh:
    for line in fh:
        if line.startswith("AC   ") and acc is None:
            acc = line[5:].split(";")[0].strip()
        elif line.startswith("DE   ") and acc:
            for e in EC.findall(line):
                ec.setdefault(acc, set()).add(e.rstrip(";"))
        elif line.startswith("//"):
            acc = None
log(f"Swiss-Prot accessions with EC: {len(ec):,}")


def ec_level(es: set, k: int) -> set:
    out = set()
    for e in es:
        parts = e.split(".")
        if len(parts) >= k and all(p.isdigit() for p in parts[:k]):
            out.add(".".join(parts[:k]))
    return out


dom = pd.read_csv(OUT / "pairs/dom_table.tsv", sep="\t", usecols=["id", "acc"], dtype=str).set_index("id")["acc"]
dist = pd.read_csv(OUT / "sp_frame.tsv", sep="\t", usecols=["id", "d"]).set_index("id")["d"]


def matched(df: pd.DataFrame, col: str, wcol: str | None, n_boot: int = 1000):
    """Homologue minus analogue mean of `col`, within bit-score deciles of the homologue pairs, weighted by `wcol`; bootstrap over query proteins."""
    df = df.reset_index(drop=True)
    nh, na = int((df.kind == "homologue").sum()), int((df.kind == "analogue").sum())
    if nh < 10 or na < 10:
        return dict(diff=np.nan, lo=np.nan, hi=np.nan, hom=np.nan, ana=np.nan, hom_pairs=nh, ana_pairs=na, queries=df["query"].nunique(), proteins=df["acc"].nunique())
    edges = np.unique(np.quantile(df.loc[df.kind == "homologue", "bits"], np.linspace(0, 1, 11)))
    edges[0], edges[-1] = -np.inf, np.inf
    dec = np.digitize(df["bits"].to_numpy(), edges) - 1
    y = df[col].to_numpy(float)
    w = df[wcol].to_numpy(float) if wcol else np.ones(len(df))
    hom = (df["kind"] == "homologue").to_numpy()
    K = len(edges) - 1

    def est(ix):
        diffs, wts, mh, ma = [], [], [], []
        for k in range(K):
            xh, xa = ix[(dec[ix] == k) & hom[ix]], ix[(dec[ix] == k) & ~hom[ix]]
            if len(xh) and len(xa) and w[xh].sum() > 0 and w[xa].sum() > 0:
                eh, ea = np.average(y[xh], weights=w[xh]), np.average(y[xa], weights=w[xa])
                diffs.append(eh - ea); wts.append(len(xh)); mh.append(eh); ma.append(ea)
        if not diffs:
            return np.nan, np.nan, np.nan
        return np.average(diffs, weights=wts), np.average(mh, weights=wts), np.average(ma, weights=wts)

    d0, h0, a0 = est(np.arange(len(df)))
    groups = [g.to_numpy() for _, g in df.groupby("acc").groups.items()]
    bs = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(groups), size=len(groups))
        bs.append(est(np.concatenate([groups[i] for i in pick]))[0])
    bs = np.array([b for b in bs if not np.isnan(b)])
    return dict(diff=d0, lo=np.quantile(bs, 0.025), hi=np.quantile(bs, 0.975), hom=h0, ana=a0, hom_pairs=nh, ana_pairs=na, queries=df["query"].nunique(),
                proteins=df["acc"].nunique())


rows = []
for sites, path in (("catalytic", OUT / "e1b_act/e1b_pairs.tsv"), ("catalytic_binding", OUT / "e1b/e1b_pairs.tsv")):
    pr = pd.read_csv(path, sep="\t")
    pr["d"] = pr["query"].map(dist)
    pr["t_acc"] = pr["target"].map(dom)
    log(f"{sites}: {len(pr):,} pairs, query distance missing for {int(pr['d'].isna().sum())}")
    # (a) site excess by distance band, ContrasTED additions and agreed controls
    for sset, lab in (("e1b_gain", "ContrasTED additions"), ("e1b_ctrl", "TED superfamily, agreed")):
        sub = pr[pr["set"] == sset]
        for lo_, hi_, blab in BANDS:
            b = sub[(sub["d"] > lo_) & (sub["d"] <= hi_)] if lo_ > 0 else sub[sub["d"] <= hi_]
            r = matched(b, "excess", "n_a")
            rows.append(dict(analysis="site_excess_by_band", sites=sites, query_set=lab, band=blab, **r))
        r = matched(sub, "excess", "n_a")
        rows.append(dict(analysis="site_excess_by_band", sites=sites, query_set=lab, band="all", **r))
    # (b) EC agreement on the same pairs, both proteins with an EC number
    if sites == "catalytic_binding":
        q_ec = pr["acc"].map(lambda a: ec.get(a, set()))
        t_ec = pr["t_acc"].map(lambda a: ec.get(a, set()))
        pr["ec3"] = [len(ec_level(a, 3) & ec_level(b, 3)) > 0 for a, b in zip(q_ec, t_ec)]
        pr["ec4"] = [len(ec_level(a, 4) & ec_level(b, 4)) > 0 for a, b in zip(q_ec, t_ec)]
        ok3 = np.array([bool(ec_level(a, 3)) and bool(ec_level(b, 3)) for a, b in zip(q_ec, t_ec)])
        ok4 = np.array([bool(ec_level(a, 4)) and bool(ec_level(b, 4)) for a, b in zip(q_ec, t_ec)])
        for lvl, ok in (("ec3", ok3), ("ec4", ok4)):
            ev = pr[ok]
            for sset, lab in (("e1b_gain", "ContrasTED additions"), ("e1b_ctrl", "TED superfamily, agreed")):
                sub = ev[ev["set"] == sset]
                rows.append(dict(analysis=f"{lvl}_agreement", sites="enzymes", query_set=lab, band="all", **matched(sub, lvl, None)))
                if sset == "e1b_gain":
                    for lo_, hi_, blab in BANDS:
                        b = sub[(sub["d"] > lo_) & (sub["d"] <= hi_)] if lo_ > 0 else sub[sub["d"] <= hi_]
                        rows.append(dict(analysis=f"{lvl}_agreement", sites="enzymes", query_set=lab, band=blab, **matched(b, lvl, None)))
res = pd.DataFrame(rows)
res.to_csv(outd / "e11_summary.tsv", sep="\t", index=False)
pd.set_option("display.width", 240)
print(res.round(4).to_string(index=False))
