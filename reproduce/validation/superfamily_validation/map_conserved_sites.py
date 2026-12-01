#!/usr/bin/env python3
"""E1: map a candidate group's conserved patch onto its best structural reference.

TM-align (anchor -> reference CATH domain); for each patch residue print the aligned reference residue, then fetch
UniProt ACT_SITE / BINDING / SITE features of the reference chain (PDBe SIFTS -> UniProt REST) and report which
patch residues align to annotated reference sites.  usage: map_conserved_sites.py ANCHOR.pdb REF.pdb PDBID CHAIN "RES1,RES2,..."
"""
import json
import re
import subprocess
import sys
import urllib.request


def tmalign(a, b):
    out = subprocess.run(["TMalign", a, b], capture_output=True, text=True).stdout
    tm = re.findall(r"TM-score= ([\d.]+)", out)
    lines = out.strip().splitlines()
    i = next(k for k, l in enumerate(lines) if l.startswith('(":"'))
    return lines[i + 1], lines[i + 3], tm


def resnums(pdb):
    seen, out = set(), []
    for line in open(pdb):
        if line.startswith("ATOM") and line[12:16].strip() == "CA":
            k = (line[21], line[22:27])
            if k not in seen:
                seen.add(k)
                out.append((int(line[22:26]), line[17:20]))
    return out


anchor, ref, pdbid, chain, patch = sys.argv[1:6]
patch = {int(re.sub(r"\D", "", p)) for p in patch.split(",")}
qa, ra, tm = tmalign(anchor, ref)
qn, rn = resnums(anchor), resnums(ref)
pairs, qi, ri = {}, 0, 0
for a, b in zip(qa, ra, strict=True):
    if a != "-" and b != "-":
        pairs[qn[qi][0]] = (rn[ri][0], b, a)
    qi += a != "-"
    ri += b != "-"
print(f"TM-score (anchor, ref): {tm}")
# SIFTS mapping PDB residue -> UniProt
sites = {}
try:
    m = json.load(urllib.request.urlopen(f"https://www.ebi.ac.uk/pdbe/api/mappings/uniprot/{pdbid}", timeout=30))[pdbid]["UniProt"]
    for acc, v in m.items():
        for seg in v["mappings"]:
            if seg["chain_id"] != chain:
                continue
            off = seg["unp_start"] - (seg["start"].get("author_residue_number") or seg["start"]["residue_number"])
            u = json.load(urllib.request.urlopen(f"https://rest.uniprot.org/uniprotkb/{acc}.json?fields=ft_act_site,ft_binding,ft_site,protein_name", timeout=30))
            print("reference UniProt", acc, u.get("proteinDescription", {}).get("recommendedName", u.get("proteinDescription", {}).get("submissionNames", [{}])[0] if u.get("proteinDescription", {}).get("submissionNames") else {}).get("fullName", {}).get("value"))
            for f in u.get("features", []):
                s, e = f["location"]["start"]["value"], f["location"]["end"]["value"]
                for p in range(s, e + 1):
                    sites[p - off] = f"{f['type']}:{f.get('ligand', {}).get('name', f.get('description', ''))}"
except Exception as ex:  # noqa: BLE001
    print("SIFTS/UniProt lookup failed:", ex)
print(f"reference annotated site residues: {len(sites)}")
hit = 0
for q in sorted(patch):
    if q in pairs:
        r, rres, qres = pairs[q]
        s = sites.get(r, "")
        hit += bool(s)
        print(f"  patch {qres}{q:<5} -> ref {rres}{r:<5} {s}")
    else:
        print(f"  patch {q:<6} unaligned")
print(f"patch residues aligned to an annotated reference site: {hit}/{len(patch)}")
inv = {v[0]: (k, v[2]) for k, v in pairs.items()}
print("reference sites and the anchor residue aligned to them:")
for r in sorted(sites):
    k = inv.get(r)
    print(f"  ref {r:<5} {sites[r]:<40} -> anchor {k[1] + str(k[0]) if k else '-'} {'(in patch)' if k and k[0] in patch else ''}")
