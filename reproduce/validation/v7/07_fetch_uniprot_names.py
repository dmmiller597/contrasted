#!/usr/bin/env python3
"""E6: UniProt protein names, annotation score and existence level for the NTD taxa (REST stream, sequential, Mac)."""
import sys, time, urllib.request, urllib.parse
from pathlib import Path
import pandas as pd

tax = pd.read_csv(sys.argv[1], sep="\t")
out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
for t in tax["taxid"].unique():
    f = out / f"{t}.tsv"
    if f.exists() and f.stat().st_size > 0:
        continue
    q = urllib.parse.urlencode({"query": f"taxonomy_id:{t}", "format": "tsv", "fields": "accession,reviewed,protein_name,annotation_score,protein_existence"})
    for attempt in range(4):
        try:
            data = urllib.request.urlopen(f"https://rest.uniprot.org/uniprotkb/stream?{q}", timeout=300).read()
            f.write_bytes(data); print(t, len(data), flush=True); break
        except Exception as e:
            print(t, "retry", e, flush=True); time.sleep(10 * (attempt + 1))
    time.sleep(1)
