#!/usr/bin/env python3
"""E4 surrogate, step 1/2. usage: 21_e4_select.py entries   -> e4/entries_to_date.txt (CATH S100 entries starting 7/8/9 and ECOD F40 PDB entries starting 7/8/9)
                                 21_e4_select.py select    -> e4/new_uids.tsv, after e4/release_dates.tsv (RCSB initial release dates) exists
New = PDB-derived ECOD F40 domains of entries absent from CATH v4.4 S100 and released after the latest release date among CATH S100 entries."""
import sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
from v7lib import OUT, P, log

E = OUT / "e4"; E.mkdir(exist_ok=True)
sf = [l.split()[0] for l in open("/SAN/orengolab/cath_plm/contrasted/ted_v6/unassigned_protocol_v1/ted_label_audit_2026-10-27/cath-domain-sf-list-c123-v4_4.txt") if l.strip()]
cath = {s[:4].lower() for s in sf}
ec = pd.read_csv(P / "data/external_2026-10/ecod.latest.domains.txt", sep="\t", comment="#", header=0, dtype=str, keep_default_na=False)
ec["h_id"] = ec["f_id"].str.split(".").str[:2].str.join(".")
f40 = pd.read_csv(P / "data/external_2026-10/foldseek_dbs/ecod_f40/ecod_f40.lookup", sep="\t", header=None, dtype=str)
f40_uid = set(f40[1].str.split("_").str[0].astype(int).astype(str))
pdbd = ec[(ec["pdb"].str.len() == 4) & ec["uid"].isin(f40_uid)].copy()
pdbd["pdb"] = pdbd["pdb"].str.lower()
if sys.argv[1] == "entries":
    ents = sorted({p for p in cath if p[0] in "789"} | {p for p in pdbd["pdb"] if p[0] in "789"})
    (E / "entries_to_date.txt").write_text("\n".join(ents) + "\n")
    log(f"{len(ents):,} entries to date (CATH {sum(p[0] in '789' for p in cath):,}, ECOD F40 not in CATH {len({p for p in pdbd['pdb'] if p[0] in '789'} - cath):,})")
else:
    rd = pd.read_csv(E / "release_dates.tsv", sep="\t", dtype=str).set_index("pdb")["date"]
    cut = max(rd[p] for p in cath if p in rd.index)
    log(f"CATH v4.4 S100 latest release date among {sum(p in rd.index for p in cath):,} dated entries: {cut}")
    new = pdbd[~pdbd["pdb"].isin(cath) & pdbd["pdb"].map(rd).gt(cut)]
    new[["uid", "ecod_domain_id", "pdb", "h_id", "h_name", "t_name", "x_name"]].assign(release=new["pdb"].map(rd)).to_csv(E / "new_uids.tsv", sep="\t", index=False)
    (E / "new_names.txt").write_text("".join(f"ecod_structures/{int(u):09d}.pdb\n" for u in new["uid"]))
    log(f"new F40 PDB-derived domains: {len(new):,} in {new['pdb'].nunique():,} entries, {new['h_id'].nunique():,} H-groups")
