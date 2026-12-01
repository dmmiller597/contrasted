#!/usr/bin/env python3
"""Parse Swiss-Prot flat file: accessions, names, organism, PE level, ACT_SITE / BINDING residues.

Outputs (OUT/sprot/): entries.tsv (acc, name, taxid, organism, pe, evidence), sites.tsv (acc, kind, start, end, ligand).
BINDING ranges longer than 5 residues are written but flagged long=1 (excluded from E1b by the PRESPEC).
"""
import gzip
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from domain_data import OUT, P, log

SRC = P / "data/external_2026-10/uniprot_sprot.dat.gz"
D = OUT / "sprot"
D.mkdir(exist_ok=True)
POS = re.compile(r"^FT   (ACT_SITE|BINDING)\s+(<?\d+)(?:\.\.(>?\d+))?")
LIG = re.compile(r'/ligand="([^"]+)"')
n = 0
with gzip.open(SRC, "rt") as fh, open(D / "entries.tsv", "w") as ent, open(D / "sites.tsv", "w") as sit:
    ent.write("acc\tname\ttaxid\torganism\tpe\n")
    sit.write("acc\tkind\tstart\tend\tligand\tlong\n")
    acc = name = org = tax = pe = None
    pending = None
    for line in fh:
        if line.startswith("AC   ") and acc is None:
            acc = line[5:].split(";")[0].strip()
            name = org = tax = pe = None
        elif line.startswith("DE   ") and name is None and "Full=" in line:
            name = line.split("Full=", 1)[1].split("{")[0].strip().rstrip(";")
        elif line.startswith("OS   ") and org is None:
            org = line[5:].strip().rstrip(".")
        elif line.startswith("OX   NCBI_TaxID="):
            tax = line.split("=", 1)[1].split(";")[0].split(" ")[0]
        elif line.startswith("PE   "):
            pe = line[5:6]
        elif line.startswith("FT   "):
            m = POS.match(line)
            if m:
                if pending:
                    sit.write("\t".join(map(str, pending)) + "\n")
                s = int(m.group(2).lstrip("<"))
                e = int((m.group(3) or m.group(2)).lstrip(">"))
                pending = [acc, m.group(1), s, e, "", int(e - s + 1 > 5 and m.group(1) == "BINDING")]
            elif pending and "/ligand=" in line:
                pending[4] = LIG.search(line).group(1) if LIG.search(line) else ""
            elif pending and line[5:8] != "   " and not line.startswith("FT                   "):
                sit.write("\t".join(map(str, pending)) + "\n")
                pending = None
        elif line.startswith("//"):
            if pending:
                sit.write("\t".join(map(str, pending)) + "\n")
                pending = None
            ent.write(f"{acc}\t{name or ''}\t{tax or ''}\t{org or ''}\t{pe or ''}\n")
            acc = None
            n += 1
            if n % 100000 == 0:
                log(f"{n:,} entries")
log(f"done {n:,} entries")
