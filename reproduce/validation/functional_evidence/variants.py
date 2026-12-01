#!/usr/bin/env python3
"""E5: do likely pathogenic missense positions of a human domain align to likely pathogenic positions of its superfamily relatives more often than benign positions do?

Pairs: exhaustive Foldseek AA+3Di alignments among human reviewed domains with >= 1 humsavar LP/P or LB/B position (pairs/hits_e5.m8). Per PRESPEC E5: <= 10 relatives per focal domain
and kind (homologue = same SF, other protein; analogue = same topology, different SF). Position-level response y = at least one aligned relative has LP/P at the aligned residue.
Mantel-Haenszel OR of y for LP/P versus LB/B positions, strata = focal domain (x burial tertile if pairs/burial.tsv exists); bootstrap over focal proteins.
usage: variants.py OUTDIR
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
sp = pd.read_csv(OUT / "sp_frame.tsv", sep="\t", usecols=["id", "sf_c"], dtype=str, keep_default_na=False).set_index("id")["sf_c"]
dom["sf_c"] = sp.reindex(dom.index).fillna("")
dv = pd.read_csv(D / "dom_vars.tsv", sep="\t")
var = {k: dict(zip(g["idx"], g["cat"], strict=True)) for k, g in dv.groupby("id")}
burial_p = D / "burial.tsv"
bur = None
if burial_p.exists():
    b = pd.read_csv(burial_p, sep="\t")
    bur = {k: dict(zip(g["idx"], g["cn"], strict=True)) for k, g in b.groupby("id")}
topo = lambda s: ".".join(s.split(".")[:3])
rng = np.random.default_rng(SEED)

h = pd.read_csv(D / "hits_e5.m8", sep="\t", header=None, dtype={0: str, 1: str},
                names="query target fident alnlen evalue bits qstart qend tstart tend qaln taln".split())
log(f"hits {len(h):,}")
h = h[h["query"] != h["target"]]
for c, side in (("q", "query"), ("t", "target")):
    h[f"{c}_acc"] = h[side].map(dom["acc"])
    h[f"{c}_sf"] = h[side].map(dom["sf"])
h = h[(h["q_acc"] != h["t_acc"]) & (h["q_sf"] != "") & (h["t_sf"] != "")]
h["kind"] = np.where(h["q_sf"] == h["t_sf"], "homologue", np.where(h["q_sf"].map(topo) == h["t_sf"].map(topo), "analogue", ""))
h = h[h["kind"] != ""]
rec = []
for (q, kind), g in h.groupby(["query", "kind"], sort=False):
    g = g.sample(n=min(10, len(g)), random_state=int(rng.integers(1 << 30)))
    qv = var.get(q, {})
    if not qv:
        continue
    pos = {}
    for r in g.itertuples():
        tv = var.get(r.target, {})
        for a, b in aligned_pairs(r.qstart, r.qaln, r.tstart, r.taln):
            if a in qv:
                e = pos.setdefault(a, [0, 0])
                e[0] += 1
                e[1] += int(tv.get(b) == "LP/P")
    for a, (n_rel, n_lpp) in pos.items():
        rec.append((q, dom.at[q, "acc"], kind, a, qv[a], n_rel, n_lpp, int(n_lpp > 0), int(dom.at[q, "bucket"]), int(dom.at[q, "hc"]), dom.at[q, "sf_c"] != "",
                    (bur or {}).get(q, {}).get(a, np.nan)))
pos = pd.DataFrame(rec, columns=["query", "acc", "kind", "idx", "cat", "n_rel", "n_lpp", "y", "bucket", "hc", "has_sf_c", "cn"])
if bur is not None:  # burial tertile within each focal domain
    pos["bt"] = pos.groupby("query")["cn"].transform(lambda s: pd.qcut(s.rank(method="first"), 3, labels=False, duplicates="drop") if s.notna().sum() >= 3 else 0).fillna(0).astype(int)
else:
    pos["bt"] = 0
pos.to_csv(outd / "e5_positions.tsv", sep="\t", index=False)
log(f"position records {len(pos):,}")


def contrib(df):
    """Per focal protein: (numerator, denominator) of the Mantel-Haenszel OR summed over its strata (domain x burial tertile)."""
    rows = []
    for (acc, _, _), sdf in df.groupby(["acc", "query", "bt"]):
        a = ((sdf.cat == "LP/P") & (sdf.y == 1)).sum()
        b = ((sdf.cat == "LB/B") & (sdf.y == 1)).sum()
        c = ((sdf.cat == "LP/P") & (sdf.y == 0)).sum()
        d = ((sdf.cat == "LB/B") & (sdf.y == 0)).sum()
        n = a + b + c + d
        rows.append((acc, a * d / n if n else 0.0, b * c / n if n else 0.0))
    t = pd.DataFrame(rows, columns=["acc", "num", "den"]).groupby("acc").sum()
    return t["num"].to_numpy(), t["den"].to_numpy()


def boot(df, n=2000):
    num, den = contrib(df)
    est = num.sum() / den.sum() if den.sum() > 0 else np.nan
    idx = rng.integers(0, len(num), size=(n, len(num)))
    bn, bd = num[idx].sum(1), den[idx].sum(1)
    ok = bd > 0
    r = bn[ok] / bd[ok]
    return est, (np.quantile(r, 0.025) if len(r) else np.nan), (np.quantile(r, 0.975) if len(r) else np.nan)


def summarise(posdf, tag, use_bt):
    posdf = posdf.copy()
    if not use_bt:
        posdf["bt"] = 0
    classes = {"known_v11H": posdf["bucket"] == 0, "gain": posdf["bucket"] == 1, "gain_co_only": (posdf["bucket"] == 1) & (posdf["hc"] == 3),
               "contrasted_called_any": posdf["has_sf_c"]}
    out = []
    for cname, m in classes.items():
        for kind in ("homologue", "analogue"):
            s = posdf[m & (posdf.kind == kind)]
            if s.empty:
                continue
            est, lo, hi = boot(s)
            out.append({"set": tag, "class": cname, "kind": kind, "domains": s["query"].nunique(), "proteins": s["acc"].nunique(), "positions": len(s), "LPP": int((s.cat == "LP/P").sum()),
                        "LBB": int((s.cat == "LB/B").sum()), "y_rate_LPP": s.loc[s.cat == "LP/P", "y"].mean(), "y_rate_LBB": s.loc[s.cat == "LB/B", "y"].mean(),
                        "OR_MH": est, "lo": lo, "hi": hi, "burial_stratified": use_bt})
    return pd.DataFrame(out)


res = summarise(pos, "all_domains", False)
if bur is not None:
    sub = pos[pos["cn"].notna()]
    res = pd.concat([res, summarise(sub, "burial_subset_domain_strata", False), summarise(sub, "burial_subset_domain_x_burial_tertile", True)])
res.to_csv(outd / "e5_summary.tsv", sep="\t", index=False)
pd.set_option("display.width", 260)
print(res.to_string(index=False))
