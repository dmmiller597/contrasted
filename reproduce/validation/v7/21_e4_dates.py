#!/usr/bin/env python3
"""Mac: RCSB initial release dates for entries in a list (GraphQL, 200 per call).  usage: 21_e4_dates.py entries.txt out.tsv"""
import json, sys, time, urllib.request
ents = [l.strip().upper() for l in open(sys.argv[1]) if l.strip()]
rows = []
for a in range(0, len(ents), 200):
    chunk = ents[a:a + 200]
    q = {"query": "query($ids:[String!]!){entries(entry_ids:$ids){rcsb_id rcsb_accession_info{initial_release_date}}}", "variables": {"ids": chunk}}
    req = urllib.request.Request("https://data.rcsb.org/graphql", data=json.dumps(q).encode(), headers={"Content-Type": "application/json"})
    for attempt in range(4):
        try:
            d = json.load(urllib.request.urlopen(req, timeout=120)); break
        except Exception as e:
            print("retry", e); time.sleep(5 * (attempt + 1))
    for e in d["data"]["entries"] or []:
        if e:
            rows.append((e["rcsb_id"].lower(), e["rcsb_accession_info"]["initial_release_date"][:10]))
    time.sleep(0.5)
open(sys.argv[2], "w").write("pdb\tdate\n" + "".join(f"{a}\t{b}\n" for a, b in rows))
print(len(rows), "dated of", len(ents))
