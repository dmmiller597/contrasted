#!/usr/bin/env python3
"""E7: recalibrated "no human relative" for NTD pathogen domains (PRESPEC E7 + addendum 1).

Relative (loose) = ContrasTED d <= 0.35 to a reviewed human domain, OR MMseqs2 E <= 1e-3, OR Foldseek AA+3Di E <= 0.01 (shorter-sequence coverage >= 0.3). Strict = d <= 0.25 only.
Foldseek prefiltered search returns nothing against a coordinate-free target, and exhaustive search of all 942k queries is too slow, so Foldseek is run (exhaustively) only on the domains the other
two methods leave without a relative; the union is unchanged by this restriction.
usage: 16_e7_analysis.py phaseA | phaseB
"""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from v7lib import FS, OUT, U, log

E = OUT / "e7"
nd = pd.read_csv(OUT / "ntd_domains.tsv", sep="\t", dtype={"id": str, "acc": str, "sf_h": str, "sf_c": str}, keep_default_na=False)
z = np.load(U / "natcomms_v6_2026-11-12/ntd_selectivity.npz")
assert np.array_equal(z["rows"], nd["row"].to_numpy()), "selectivity rows are not in ntd_domains order"
nd["d_human"] = z["d_human"].astype(float)
nd["species_idx"] = z["species_idx"]
mm = pd.read_csv(E / "hits_mm.m8", sep="\t", header=None, usecols=[0], names=["q"], dtype=str)
nd["mm_hit"] = nd["id"].isin(set(mm["q"]))
nd["ct_loose"] = nd["d_human"] <= 0.35
nd["ct_strict"] = nd["d_human"] <= 0.25

if sys.argv[1] == "phaseA":
    cand = nd[~nd["ct_loose"] & ~nd["mm_hit"]]["id"]
    log(f"NTD domains {len(nd):,}; ContrasTED loose {nd.ct_loose.sum():,}; MMseqs2 {nd.mm_hit.sum():,}; neither {len(cand):,}")
    want = set(cand)
    for m in ("aa", "3di"):
        with open(E / f"ntd_q_{m}.fasta") as fh, open(E / f"cand_{m}.fasta", "w") as out:
            keep = False
            for line in fh:
                if line[0] == ">":
                    keep = line[1:].strip() in want
                if keep:
                    out.write(line)
    subprocess.run(["bash", str(OUT / "code/mkdb.sh"), str(E / "cand_aa.fasta"), str(E / "cand_3di.fasta"), str(E / "cand")], check=True)
    tmp = E / "tmp_cand"
    subprocess.run(["rm", "-rf", str(tmp)])
    subprocess.run([str(FS), "search", str(E / "cand"), str(E / "human_ref"), str(E / "aln_cand"), str(tmp), "--exhaustive-search", "1", "-e", "0.01", "-c", "0.3", "--cov-mode", "5",
                    "--max-seqs", "100", "-a", "--threads", "160", "-v", "1"], check=True)
    subprocess.run([str(FS), "convertalis", str(E / "cand"), str(E / "human_ref"), str(E / "aln_cand"), str(E / "hits_fs_cand.m8"), "--format-output", "query,target,evalue,bits,qcov,tcov", "--threads", "32"], check=True)
    subprocess.run(["rm", "-rf", str(tmp)])
    log("phase A done")
    sys.exit()

# ---------------------------------------------------------------- phase B
fs = pd.read_csv(E / "hits_fs_cand.m8", sep="\t", header=None, usecols=[0], names=["q"], dtype=str) if (E / "hits_fs_cand.m8").stat().st_size else pd.DataFrame({"q": []})
nd["fs_hit"] = nd["id"].isin(set(fs["q"]))
nd["rel_loose"] = nd["ct_loose"] | nd["mm_hit"] | nd["fs_hit"]
nd["classified"] = nd["bucket"].isin((0, 1))
hum = pd.read_csv(OUT / "sp_frame.tsv", sep="\t", usecols=["tax", "sf_h", "sf_c", "bucket"], dtype={"sf_h": str, "sf_c": str}, keep_default_na=False)
hum = hum[hum["tax"] == 9606]
hum_sf = set(hum.loc[hum["bucket"] == 0, "sf_h"]) | set(hum.loc[hum["bucket"] == 1, "sf_c"])
nd["sf"] = np.where(nd["bucket"] == 0, nd["sf_h"], np.where(nd["bucket"] == 1, nd["sf_c"], ""))
nd["sf_in_human"] = nd["sf"].isin(hum_sf)
# species counts within 0.25 (other species)
spnames = list(z["seg_species"]); ms = z["maxsim"].astype(np.float32)
own = nd["species_idx"].to_numpy()
tot = (ms >= 0.75).sum(1) - (ms[np.arange(len(nd)), np.clip(own, 0, ms.shape[1] - 1)] >= 0.75)
nd["n_other_sp"] = tot
c = nd[nd["classified"]]
res = {"ntd_domains": len(nd), "classified": len(c),
       "classified_no_relative_by_superfamily": float((~c["sf_in_human"]).mean()),
       "classified_no_relative_strict_d025": float((~c["ct_strict"]).mean()),
       "classified_no_relative_loose": float((~c["rel_loose"]).mean()),
       "all_no_relative_strict": float((~nd["ct_strict"]).mean()), "all_no_relative_loose": float((~nd["rel_loose"]).mean()),
       "frac_loose_by_contrasted": float(nd["ct_loose"].mean()), "frac_loose_by_mmseqs": float(nd["mm_hit"].mean()), "frac_loose_by_foldseek_cand": float(nd["fs_hit"].mean())}
foc_strict = nd[(nd["n_other_sp"] >= 5) & ~nd["ct_strict"]]
foc_loose = nd[(nd["n_other_sp"] >= 5) & ~nd["rel_loose"]]
res.update({"focal_strict_domains": len(foc_strict), "focal_strict_unclassified_share": float((~foc_strict["classified"]).mean()),
            "focal_loose_domains": len(foc_loose), "focal_loose_unclassified_share": float((~foc_loose["classified"]).mean())})
pd.Series(res).to_csv(E / "e7_summary.tsv", sep="\t", header=False)
nd[["id", "acc", "species_idx", "bucket", "sf", "nsse", "nres", "d_human", "mm_hit", "fs_hit", "rel_loose", "n_other_sp"]].to_csv(E / "e7_domains.tsv", sep="\t", index=False)
for k, v in res.items():
    log(f"{k}: {v:.4f}" if isinstance(v, float) else f"{k}: {v:,}")

# negative control: domains of the 50 SFs with most reviewed human domains
top50 = hum.assign(sf=np.where(hum.bucket == 0, hum.sf_h, hum.sf_c)).query("sf != ''")["sf"].value_counts().head(50).index
neg = c[c["sf"].isin(top50)]
log(f"negative control: {len(neg):,} classified NTD domains in the 50 SFs with most human members; flagged as having a human relative (loose): {neg['rel_loose'].mean():.4f}; strict: {neg['ct_strict'].mean():.4f}")

# positive control: parasite-specific Pfam families (addendum 1)
PF = {"PF00913", "PF10659", "PF13206", "PF01457", "PF17471", "PF07344", "PF03037", "PF03238", "PF11727", "PF11024", "PF11038", "PF11040", "PF11052", "PF22925", "PF05887", "PF16731", "PF20054"}
sig = pd.read_csv(OUT / "interpro_sigs.tsv", sep="\t", header=None, names=["acc", "sig", "start", "end"], dtype={"acc": str})
sig = sig[sig["sig"].isin(PF)]
ch = pd.read_csv(OUT / "chopping.tsv", sep="\t", dtype={"id": str}).drop_duplicates("id").set_index("id")["chopping"].to_dict()
sys.path.insert(0, str(Path(__file__).parent))
from pos7 import parse_chopping
byacc = {a: list(zip(g["start"], g["end"], g["sig"], strict=True)) for a, g in sig.groupby("acc")}
pos = []
for r in nd.itertuples():
    iv = byacc.get(r.acc)
    if not iv:
        continue
    segs = parse_chopping(ch.get(r.id, ""))
    n = sum(b - a + 1 for a, b in segs) or 1
    covered = sum(max(0, min(b, e) - max(a, s) + 1) for a, b in segs for s, e, _ in iv)
    if covered / n >= 0.5:
        pos.append(r.id)
p = nd[nd["id"].isin(set(pos))]
log(f"positive control: {len(p):,} NTD domains with a listed parasite-specific Pfam family (>= 50% coverage); no human relative (loose): {(~p['rel_loose']).mean():.4f}; strict: {(~p['ct_strict']).mean():.4f}")
pd.Series({"neg_n": len(neg), "neg_flagged_loose": float(neg["rel_loose"].mean()), "neg_flagged_strict": float(neg["ct_strict"].mean()), "pos_n": len(p),
           "pos_no_relative_loose": float((~p["rel_loose"]).mean()), "pos_no_relative_strict": float((~p["ct_strict"]).mean())}).to_csv(E / "e7_controls.tsv", sep="\t", header=False)
foc_loose[["id", "acc", "species_idx", "bucket", "sf", "n_other_sp", "nres"]].to_csv(E / "focal_loose.tsv", sep="\t", index=False)
