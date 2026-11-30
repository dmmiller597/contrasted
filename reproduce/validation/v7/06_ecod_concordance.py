#!/usr/bin/env python3
"""E1a analysis: concordance of ContrasTED superfamily calls with ECOD H-groups of the best ECOD F40 hit (PRESPEC E1a).

usage: 06_ecod_concordance.py FRAME.tsv HITS.m8 OUTDIR
Compatible: M[X][h*] >= theta (0.10 primary; 0.05, 0.25 sensitivity). Evaluable: has a best ECOD hit and X is mappable (>= 5 overlapping CATH domains).
Decoy: X replaced by a random mappable SF of the same CATH topology, different SF.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from stats7 import summarise
from v7lib import OUT, SEED, log

frame_p, hits_p, outdir = sys.argv[1:4]
outdir = Path(outdir)
outdir.mkdir(exist_ok=True)
fr = pd.read_csv(frame_p, sep="\t", dtype={"acc": str})
fr = fr[fr["sf_c"].notna() & (fr["sf_c"] != "")].copy()  # a ContrasTED call exists (all but some Foldseek-only rows)
hits = pd.read_csv(hits_p, sep="\t", header=None, names="query target fident alnlen evalue bits qlen tlen qcov tcov".split(), dtype={"target": str})
best = hits.sort_values(["query", "bits"], ascending=[True, False]).drop_duplicates("query")
ecod = pd.read_csv(OUT / "ecod/ecod_uid_h.tsv", sep="\t", dtype=str, keep_default_na=False)
uid2h = dict(zip(ecod["uid"], ecod["h_id"], strict=True))
uid2pdb = dict(zip(ecod["uid"], ecod["is_pdb"], strict=True))
best["uid"] = best["target"].str.split("_").str[0].astype(int).astype(str)
best["h_star"] = best["uid"].map(uid2h)
best["h_pdb"] = best["uid"].map(uid2pdb)
fr = fr.merge(best[["query", "h_star", "h_pdb", "evalue", "bits", "fident"]], left_on="id", right_on="query", how="left")
M = pd.read_csv(OUT / "ecod/cath_ecod_map.tsv", sep="\t", dtype={"sf": str, "ecod_h": str})
mappable = set(M.loc[M["mappable"], "sf"])
share = {(r.sf, r.ecod_h): r.share for r in M.itertuples()}
fr["has_hit"] = fr["h_star"].notna()
fr["mappable"] = fr["sf_c"].isin(mappable)
fr["eval"] = (fr["has_hit"] & fr["mappable"]).astype(int)
rng = np.random.default_rng(SEED)
topo = lambda s: ".".join(s.split(".")[:3])
by_topo = {}
for s in mappable:
    by_topo.setdefault(topo(s), []).append(s)


def decoy(sf):
    c = [s for s in by_topo.get(topo(sf), []) if s != sf]
    return c[rng.integers(len(c))] if c else None


fr["decoy_sf"] = [decoy(s) if m else None for s, m in zip(fr["sf_c"], fr["mappable"], strict=True)]
for th in (0.05, 0.10, 0.25):
    fr[f"comp{int(th * 100):02d}"] = [int(share.get((s, h), 0.0) >= th) if e else 0 for s, h, e in zip(fr["sf_c"], fr["h_star"], fr["eval"], strict=True)]
    fr[f"dec{int(th * 100):02d}"] = [int(share.get((s, h), 0.0) >= th) if (e and s is not None) else 0 for s, h, e in zip(fr["decoy_sf"], fr["h_star"], fr["eval"], strict=True)]
fr["dec_eval"] = (fr["eval"] == 1) & fr["decoy_sf"].notna()
fr["dec_eval"] = fr["dec_eval"].astype(int)
fr["kind"] = np.where(fr["sf_c"].str.startswith("1.20.5."), "single_helix", np.where(fr["glob"], "globular", "other"))
fr["hit_known"] = fr["has_hit"].astype(int)
fr["one"] = 1
fr.to_csv(outdir / "ecod_rows.tsv", sep="\t", index=False)

rows = []
for th in ("05", "10", "25"):
    for by in (["cls"], ["cls", "kind"], ["cls", "kind", "band"]):
        s = summarise(fr, by, f"comp{th}", "eval")
        s["theta"] = th
        s["what"] = "concordance"
        rows.append(s)
        s = summarise(fr[fr.dec_eval == 1], by, f"dec{th}", "dec_eval")
        s["theta"] = th
        s["what"] = "decoy"
        rows.append(s)
cov = []
for by in (["cls"], ["cls", "kind"], ["cls", "kind", "band"]):
    for what, num, den in (("hit_rate", "hit_known", "one"), ("evaluable_given_hit", "eval", "hit_known")):
        s = summarise(fr, by, num, den)
        s["what"] = what
        s["theta"] = ""
        cov.append(s)
res = pd.concat(rows + cov, ignore_index=True)
res.to_csv(outdir / "ecod_concordance.tsv", sep="\t", index=False)
log(f"rows {len(fr):,}; with hit {fr.has_hit.mean():.3f}; evaluable {fr['eval'].mean():.3f}")
pd.set_option("display.width", 200)
print(res[(res.theta == "10") & res.what.isin(["concordance", "decoy"]) & (res.columns.size > 0) & res["band"].isna() if "band" in res else res.head()].to_string(index=False))
