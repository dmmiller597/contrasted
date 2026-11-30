#!/usr/bin/env python3
"""Polite sequential fetch of TED domain PDBs from the TED API (<= 2 requests/s, honours Retry-After).  usage: 27_fetch_ted_pdb.py ids.txt outdir"""
import sys, time, urllib.request, urllib.error
from pathlib import Path
out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
ids = [l.strip() for l in open(sys.argv[1]) if l.strip()]
n = 0
for i in ids:
    f = out / f"{i}.pdb"
    if f.exists() and f.stat().st_size > 0:
        continue
    for attempt in range(6):
        try:
            f.write_bytes(urllib.request.urlopen(f"https://ted.cathdb.info/api/v1/files/{i}.pdb", timeout=60).read()); n += 1; break
        except urllib.error.HTTPError as e:
            wait = int(e.headers.get("Retry-After", 5 * (attempt + 1))) if e.code in (429, 503) else 5 * (attempt + 1)
            time.sleep(wait)
        except Exception:
            time.sleep(5 * (attempt + 1))
    time.sleep(0.5)
    if n % 200 == 0 and n:
        print(n, flush=True)
print("done", n, flush=True)
