#!/usr/bin/env python3
"""E2 attribution: for ContrasTED gains, which evidence did structure search (deployed and exhaustive) and profile search (TEDLH) have for the assigned superfamily?

Reuses the seven alignment tiers of ws7_alignment_evidence (gate, relaxed_e, lower_rank, exhaustive_only, fails_structure, other_sf, no_hit) without its faithfulness exit
(the deployed-depth faithfulness check failed in the earlier run; it is recomputed and reported, not used to stop). Profile arm from profile.py.
usage: tiers.py ALIGN_DIR PROFILE.tsv OUTDIR
"""

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[3]))  # repository root
from reproduce.paths import SAN_PLM  # noqa: E402  (set in .env)
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import ws7_alignment_evidence as ev
from domain_data import SEED, U, log

align, prof_p, outd = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
outd.mkdir(exist_ok=True)
M = U / "natcomms_v2_2026-11-07/midnight"
sample = pd.read_csv(M / "sample.tsv", sep="\t", usecols=["domain", "accession", "class", "contrasted_h"])
labels = dict(line.split()[:2] for line in open(f"{SAN_PLM}/ted_v6/unassigned_protocol_v1/ted_label_audit_2026-10-27/cath-domain-sf-list-c123-v4_4.txt") if line.strip())
assigned = sample.set_index("domain")["contrasted_h"].to_dict()
a, best_a = ev.read_hits(align / "hits_deployed.m8", labels, assigned)
b, best_b = ev.read_hits(align / "hits_exhaustive.m8", labels, assigned)
rows = []
for dom, sf in assigned.items():
    dep, exh = a.get(dom, []), b.get(dom, [])
    first = dep[0] if dep else ev.Hit("", "", float("nan"), float("nan"), float("nan"))
    rows.append((dom, ev.classify(sf, dep, exh), first.target, first.sf, first.evalue, first.min_tm, first.min_cov))
fr = sample.merge(pd.DataFrame(rows, columns=["domain", "tier", "rank1_target", "rank1_sf", "rank1_evalue", "rank1_min_tm", "rank1_min_cov"]), on="domain")
props = pd.read_csv(align / "sample_nsse.tsv", sep="\t", na_values=["-"])
fr = fr.merge(props, on="domain", how="left")
fr["globular_like"] = (fr.nsse >= 6) & (fr.nres >= 50) & (fr.plddt >= 70)
fr["gate_tm58"] = (fr.tier == "gate") & (fr.rank1_min_tm >= 0.58)
chk = ev.faithfulness(fr)
(outd / "faithfulness_recomputed.json").write_text(json.dumps(chk, indent=2) + "\n")
log(f"faithfulness: {chk}")

prof = pd.read_csv(prof_p, sep="\t") if prof_p.exists() else pd.DataFrame(columns=["domain", "tier", "top_prob", "best_same_sf_prob"])
fr = fr.merge(prof[["domain", "tier", "top_prob", "best_same_sf_prob"]].rename(columns={"tier": "ptier"}), on="domain", how="left")
fr.to_csv(outd / "e2_tiers_by_domain.tsv", sep="\t", index=False)
rng = np.random.default_rng(SEED)


def share(df, mask, n_boot=1000):
    g = df.assign(x=mask.astype(float)).groupby("accession")["x"].agg(["sum", "size"])
    est = g["sum"].sum() / g["size"].sum()
    idx = rng.integers(0, len(g), size=(n_boot, len(g)))
    bs = g["sum"].to_numpy()[idx].sum(1) / g["size"].to_numpy()[idx].sum(1)
    return est, np.quantile(bs, 0.025), np.quantile(bs, 0.975)


out = []
STRUCT = ("gate", "relaxed_e", "lower_rank", "exhaustive_only")
for cls in ("co_tonly", "chft_tonly", "agreed"):
    for sub in ("globular_like", "all"):
        d = fr[(fr["class"] == cls) & ((fr.globular_like) if sub == "globular_like" else True)]
        if d.empty:
            continue
        for name, mask in [(t, d.tier == t) for t in ev.TIERS] + [("structural_same_sf", d.tier.isin(STRUCT)), ("any_same_sf_hit", ~d.tier.isin(("other_sf", "no_hit"))),
                                                                  ("gate_with_tm58", d.gate_tm58)]:
            e, lo, hi = share(d, mask)
            out.append({"class": cls, "subset": sub, "arm": "foldseek", "tier": name, "n": int(mask.sum()), "of": len(d), "share": e, "lo": lo, "hi": hi})
        dp = d[d["ptier"].notna()]
        if len(dp):
            for name, mask in [(t, dp.ptier == t) for t in sorted(prof.tier.unique())] + [("profile_gate_same_sf", dp.ptier == "gate_same_sf"), ("profile_any_same_sf", dp.ptier.isin(("gate_same_sf", "rank1_same_sf_sub", "same_sf_lower_rank")))]:
                e, lo, hi = share(dp, mask)
                out.append({"class": cls, "subset": sub, "arm": "profile", "tier": name, "n": int(mask.sum()), "of": len(dp), "share": e, "lo": lo, "hi": hi})
            s = dp.tier.isin(STRUCT)
            p = dp.ptier == "gate_same_sf"
            for name, mask in (("structure_only", s & ~p), ("profile_only", ~s & p), ("both", s & p), ("neither", ~s & ~p)):
                e, lo, hi = share(dp, mask)
                out.append({"class": cls, "subset": sub, "arm": "cross", "tier": name, "n": int(mask.sum()), "of": len(dp), "share": e, "lo": lo, "hi": hi})
res = pd.DataFrame(out)
res.to_csv(outd / "e2_summary.tsv", sep="\t", index=False)
pd.set_option("display.width", 220)
print(res[(res["class"] == "co_tonly") & (res.subset == "globular_like")].round(4).to_string(index=False))
