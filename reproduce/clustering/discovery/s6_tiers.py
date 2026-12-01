"""Step 6 tier table (used by s6_annotate.py; also runnable on its own to re-aggregate a finished step 6 in seconds).

Structural precedent (purely structural): the novel domain is covered (>= fold_cov aligned, TM >= fold_tm normalised by it)
by a CATH class 4, ECOD F40 or PDB entry. Gene3D / Pfam dominance and the TED novel-fold set are reported, not used.
no_precedent = no structural precedent and not membrane-like (tm_like).
Writes WORK/s6_annotate/annot_tiers.tsv; with no step-6 rerun, rewrites it from clusters_annot / groups_annot.
Usage: s6_tiers.py CONFIG
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

PRECEDENT_DBS = ["cath4", "ecod", "pdb"]
SUMMARY = ["median_nres", "median_plddt", "median_sse", "n_genera", "n_superkingdoms", "in_uniprot", "pfam_frac", "g3d_frac"]


def tf(v: pd.Series) -> pd.Series:
    return v.astype("boolean").fillna(False).astype(bool)


def precedent(t: pd.DataFrame) -> pd.Series:
    cols = [f"{db}_covered" for db in PRECEDENT_DBS if f"{db}_covered" in t]
    return t[cols].apply(tf).any(axis=1) if cols else pd.Series(False, index=t.index)


def no_precedent(t: pd.DataFrame) -> pd.Series:
    return ~precedent(t) & ~tf(t.tm_like)


def tier_table(ga: pd.DataFrame, ca: pd.DataFrame, tiers: list[int]) -> pd.DataFrame:
    dbs = [c.removesuffix("_covered") for c in ga.columns if c.endswith("_covered")]
    sflags = [f"{db}_{k}" for db in dbs for k in ["match", "covered"]]
    flags = ["tm_like", "g3d_dominant", "pfam_dominant"] + sflags
    out = []
    for k in tiers:
        for what, t in [("novel_groups", ga[(ga.status == "novel") & (ga.s50 >= k)]), ("known_clusters", ca[(ca.status == "known") & (ca.s50 >= k)])]:
            r = {"min_s50": k, "set": what, "n": len(t)}
            for fl in flags:
                r[fl] = int(tf(t[fl]).sum()) if (what == "novel_groups" or fl not in sflags) else None
            r["tednf_member"] = int((t.tednf_members > 0).sum())
            if what == "novel_groups":
                p = precedent(t)
                r["structural_precedent"] = int(p.sum()); r["no_precedent"] = int((~p & ~tf(t.tm_like)).sum())
                r["membrane_only"] = int((~p & tf(t.tm_like)).sum())
                r["no_precedent_novel_fold"] = int((~p & ~tf(t.tm_like) & tf(t.novel_fold)).sum())
            for c in SUMMARY:
                r[c if c.startswith("median") else f"median_{c}"] = float(t[c].median()) if len(t) else None
            out.append(r)
    return pd.DataFrame(out)


def main() -> None:
    CFG = json.load(open(sys.argv[1])); PAR = CFG["params"]; O = Path(CFG["paths"]["work"]) / "s6_annotate"
    ga = pd.read_parquet(O / "groups_annot.parquet"); ca = pd.read_parquet(O / "clusters_annot.parquet")
    tab = tier_table(ga, ca, [PAR["report_min_s50"], *PAR["report_tiers"]])
    tab.to_csv(O / "annot_tiers.tsv", sep="\t", index=False); print(tab.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
