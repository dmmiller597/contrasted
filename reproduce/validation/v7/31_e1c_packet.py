#!/usr/bin/env python3
"""E1c curator packet, step 2 (Mac): superpose each query on its claimed reference (TM-align), write metrics, and render one blinded image per item.

Inputs: outputs/natcomms_v7/e1c/{items.tsv,key.tsv}, query PDBs in e1c/pdb_q (27_fetch_ted_pdb.py), reference PDBs in e1c/pdb_ref (scp from the SAN).
Outputs: e1c/packet/images/<item>.png, e1c/packet/curator_sheet.tsv (blinded; no distances, no class), e1c/key.tsv stays separate.
No verdicts are produced here: they need curators. 32_e1c_score.py scores a returned sheet.
"""
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd

R = Path(__file__).resolve().parents[2] / "outputs/natcomms_v7/e1c"
items = pd.read_csv(R / "items.tsv", sep="\t", dtype=str, keep_default_na=False)
(R / "packet/images").mkdir(parents=True, exist_ok=True); (R / "packet/work").mkdir(exist_ok=True)
rows = []
for r in items.itertuples():
    q, ref = R / "pdb_q" / f"{r.query_ted_domain}.pdb", R / "pdb_ref" / f"{r.reference_cath_domain}.pdb"
    if not q.exists() or not ref.exists():
        continue
    sup = R / "packet/work" / f"{r.item}_q.pdb"
    p = subprocess.run(["TMalign", str(q), str(ref), "-o", str(R / f"packet/work/{r.item}_sup")], capture_output=True, text=True)
    m = re.findall(r"TM-score= ([0-9.]+)", p.stdout); rm = re.search(r"RMSD=\s*([0-9.]+)", p.stdout); idn = re.search(r"Seq_ID=n_identical/n_aligned=\s*([0-9.]+)", p.stdout)
    al = re.search(r"Aligned length=\s*(\d+)", p.stdout)
    png = R / "packet/images" / f"{r.item}.png"
    sp = R / f"packet/work/{r.item}_sup.pdb"
    if sp.exists() and not png.exists():
        pml = R / f"packet/work/{r.item}.pml"
        pml.write_text(f"load {sp}, s\nbg_color white\nhide everything\nshow cartoon\ndss\nset cartoon_fancy_helices, 1\nset ray_opaque_background, 0\norient\n"
                       f"png {png}, width=900, height=700, dpi=150, ray=0\nquit\n")
        subprocess.run(["pymol", "-cq", str(pml)], capture_output=True)
    rows.append({"item": r.item, "tm_query_norm": m[0] if len(m) > 0 else "", "tm_ref_norm": m[1] if len(m) > 1 else "", "rmsd": rm.group(1) if rm else "",
                 "aligned_len": al.group(1) if al else "", "seq_identity": idn.group(1) if idn else ""})
met = pd.DataFrame(rows)
met.to_csv(R / "packet/metrics.tsv", sep="\t", index=False)
sheet = items.merge(met, on="item")[["item", "query_ted_domain", "reference_cath_domain", "claimed_cath_superfamily", "tm_query_norm", "tm_ref_norm", "rmsd", "aligned_len", "seq_identity", "verdict", "confidence", "notes"]]
sheet.to_csv(R / "packet/curator_sheet.tsv", sep="\t", index=False)
print(len(sheet), "items with structures of", len(items))
