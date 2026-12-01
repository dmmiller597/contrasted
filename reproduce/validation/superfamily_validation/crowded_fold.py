#!/usr/bin/env python3
"""E4 (v15): crowded-fold example from the S20 benchmark (held-out test queries).

Candidates: queries whose Foldseek top hit is in the correct topology but a different superfamily, while ContrasTED's
call (production S20 concat) is the correct superfamily. For each: download the query, the Foldseek hit (analogue) and
ContrasTED's nearest S95 domain (homologue) from the CATH v4.4 API; TM-align query against both (TM normalised by the
query and by the shorter chain, sequence identity); fetch UniProt ACT_SITE/BINDING features through PDBe SIFTS for each
domain's chain; record how many annotated site residues of each reference align to the query, and whether the query
residue is identical there. Output: outputs/analysis/superfamily_validation/ecod_homology/candidates.tsv.
"""
import json
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pandas as pd

O = Path("outputs/analysis/superfamily_validation/ecod_homology")
(O / "pdb").mkdir(parents=True, exist_ok=True)
c = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "outputs/analysis/superfamily_validation/ecod_candidates_raw.tsv", sep="\t")
OUTNAME = sys.argv[2] if len(sys.argv) > 2 else "candidates.tsv"


def get(dom):
    f = O / "pdb" / f"{dom}.pdb"
    if not f.exists() or f.stat().st_size == 0:
        for _ in range(4):
            try:
                f.write_bytes(urllib.request.urlopen(f"https://www.cathdb.info/version/v4_4_0/api/rest/id/{dom}.pdb", timeout=60).read())
                break
            except Exception:  # noqa: BLE001
                time.sleep(3)
    return f


def tmalign(a, b):
    out = subprocess.run(["TMalign", str(a), str(b)], capture_output=True, text=True).stdout
    tm = [float(x) for x in re.findall(r"TM-score= ([\d.]+)", out)]
    ident = float(re.search(r"n_identical/n_aligned= ([\d.]+)", out).group(1))
    lines = out.strip().splitlines()
    i = next(k for k, l in enumerate(lines) if l.startswith('(":"'))
    return tm, ident, lines[i + 1], lines[i + 3]


def resnums(pdb):
    out, seen = [], set()
    for line in open(pdb):
        if line.startswith("ATOM") and line[12:16].strip() == "CA":
            k = line[22:27]
            if k not in seen:
                seen.add(k)
                out.append(line[22:27].strip())
    return out


SIFTS = {}


def sites(dom):
    """UniProt ACT_SITE/BINDING residues of a CATH domain's chain, as PDB author residue numbers (strings)."""
    pdb, ch = dom[:4], dom[4]
    if pdb not in SIFTS:
        try:
            SIFTS[pdb] = json.load(urllib.request.urlopen(f"https://www.ebi.ac.uk/pdbe/api/mappings/uniprot/{pdb}", timeout=30)).get(pdb, {}).get("UniProt", {})
        except Exception:  # noqa: BLE001
            SIFTS[pdb] = {}
    out, accs = {}, []
    for acc, v in SIFTS[pdb].items():
        segs = [s for s in v["mappings"] if s["chain_id"] == ch]
        if not segs:
            continue
        accs.append(acc)
        try:
            u = json.load(urllib.request.urlopen(f"https://rest.uniprot.org/uniprotkb/{acc}.json?fields=ft_act_site,ft_binding", timeout=30))
        except Exception:  # noqa: BLE001
            continue
        for f in u.get("features", []):
            s, e = f["location"]["start"]["value"], f["location"]["end"]["value"]
            for p in range(s, e + 1):
                for sg in segs:
                    if sg["unp_start"] <= p <= sg["unp_end"]:
                        a0 = sg["start"].get("author_residue_number") or sg["start"]["residue_number"]
                        out[str(p - sg["unp_start"] + a0)] = f["type"] + (":" + f["ligand"]["name"] if "ligand" in f else "")
    return out, accs


rows = []
for r in c.itertuples():
    q, an, ho = get(r.query_id), get(r.fs_hit), get(r.ct_nn)
    rec = {"query": r.query_id, "true_sf": r.true_sf, "analogue": r.fs_hit, "analogue_sf": r.fs_sf, "homologue": r.ct_nn, "ct_d": r.ct_d}
    qn = resnums(q)
    sq, qacc = sites(r.query_id)
    sq = {k: v for k, v in sq.items() if k in set(qn)}
    rec["query_uniprot"], rec["query_sites"] = ",".join(qacc), len(sq)
    for lab, t in (("analogue", an), ("homologue", ho)):
        tm, ident, qa, ta = tmalign(q, t)
        tn = resnums(t)
        st, tacc = sites(t.stem)
        st = {k: v for k, v in st.items() if k in set(tn)}
        qi = ti = 0
        hit = same = qsite = 0
        for a, b in zip(qa, ta, strict=True):
            if a != "-" and b != "-":
                if tn[ti] in st:
                    hit += 1
                    same += a == b
                    qsite += qn[qi] in sq
            qi += a != "-"
            ti += b != "-"
        rec.update({f"{lab}_tm_q": tm[0], f"{lab}_tm_t": tm[1], f"{lab}_ident": ident, f"{lab}_uniprot": ",".join(tacc), f"{lab}_sites": len(st),
                    f"{lab}_sites_aligned": hit, f"{lab}_sites_identical": same, f"{lab}_sites_on_query_sites": qsite})
    rows.append(rec)
    print(rec["query"], round(rec["analogue_tm_q"], 2), round(rec["homologue_tm_q"], 2), rec["query_sites"], rec["analogue_sites"], rec["homologue_sites"], flush=True)
d = pd.DataFrame(rows)
d["tm_gap"] = d.analogue_tm_q - d.homologue_tm_q
d.to_csv(O / OUTNAME, sep="\t", index=False)
