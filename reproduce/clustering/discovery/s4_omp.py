"""Step 4 profile searches with hhblits_omp over sharded query databases (the target database is loaded once per shard).

Modes:
  tedlh     every cluster HMM against all TEDLH HMMs (classes 1-3)                -> WORK/s4_homology/hits_tedlh.tsv.gz
  clusters  unassigned cluster HMMs (SHM/s4/unassigned.txt) against all cluster HMMs -> WORK/s4_homology/hits_clusters.tsv.gz
  known     known cluster HMMs (SHM/s4/known.txt) against all cluster HMMs (merge-purity check) -> WORK/s4_homology/hits_known.tsv.gz
HHblits: 1 iteration, summary table only (-B 0), hits with probability >= 90 (rule applied later: >= homology_probability).
Resumable: a shard whose output index already lists every query is skipped. Queries are dealt to shards by A3M size
(largest first, round-robin) so shards take similar time.
Usage: s4_omp.py CONFIG MODE
"""
from __future__ import annotations

import gzip
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

CFG = json.load(open(sys.argv[1])); MODE = sys.argv[2]
P, R = CFG["paths"], CFG["resources"]
H = Path(CFG["tools"]["hhsuite"]); S = Path(R["shm"]) / "s4"; CDB = S / "cdb"; TD = Path(P["tedlh_dir"])
O = Path(P["work"]) / "s4_homology"
TH = int(os.environ.get("NSF_THREADS", R["threads"])); CPS = int(os.environ.get("NSF_CPU_PER_SHARD", 8))
NPROC = max(1, TH // CPS); NSHARD = NPROC * 4
QLIST = {"clusters": ("unassigned.txt", "unassigned"), "known": ("known.txt", "known")}
OPTS = ["-n", "1", "-p", "90", "-E", "100", "-z", "1", "-Z", "10000", "-B", "0", "-b", "0", "-v", "0"]
t0 = time.time(); log = lambda m: print(f"[s4 {MODE} {time.time() - t0:7.0f}s] {m}", flush=True)
ROW = re.compile(r"^\s*\d+\s+(\S+).*?\s+(\d+\.?\d*)\s+(\S+)\s+\S+\s+(\S+)\s+\S+\s+(\d+)\s+(\d+)-(\d+)\s+(\d+)-(\d+)\s*\((\d+)\)\s*$")


def dbs() -> list[str]:
    if MODE == "tedlh":
        return sum((["-d", str(TD / f"tedlh_class{c}" / f"tedlh_class{c}")] for c in (1, 2, 3)), [])
    return ["-d", str(CDB / "self")]


def restore() -> None:
    """After a /dev/shm loss: restore the cluster HMM database and the unassigned list from WORK."""
    if not (CDB / "self_a3m.ffindex").exists():
        CDB.mkdir(parents=True, exist_ok=True)
        subprocess.run(f"cp {O}/cluster_hmm_db/self_* {CDB}/", shell=True, check=True); log("restored cluster HMM database from WORK")
    if MODE in QLIST and not (S / QLIST[MODE][0]).exists():
        import pandas as pd
        hc = pd.read_parquet(O / "clusters_s4c.parquet")
        open(S / QLIST[MODE][0], "w").write("".join(n + "\n" for n in hc.name[hc.status == QLIST[MODE][1]]))


def shards() -> list[Path]:
    W = S / f"omp_{MODE}"; W.mkdir(exist_ok=True)
    idx = [l.split("\t") for l in open(CDB / "self_a3m.ffindex")]
    if MODE in QLIST:
        keep = {l.strip() for l in open(S / QLIST[MODE][0])}
        idx = [r for r in idx if r[0].removesuffix(".a3m") in keep]
        assert len(idx) == len(keep), f"{len(keep) - len(idx)} {QLIST[MODE][1]} clusters have no HMM in the database"
    idx.sort(key=lambda r: -int(r[2]))
    parts = [[] for _ in range(min(NSHARD, len(idx)))]
    for i, r in enumerate(idx):
        parts[i % len(parts)].append("\t".join(r))
    out = []
    for k, ls in enumerate(parts):
        q = W / f"q{k:03d}_a3m"
        open(f"{q}.ffindex", "w").writelines(sorted(ls))
        if not os.path.exists(f"{q}.ffdata"):
            os.symlink(CDB / "self_a3m.ffdata", f"{q}.ffdata")
        out.append(q)
    log(f"{len(idx):,} queries in {len(parts)} shards; {NPROC} processes x {CPS} threads")
    return out


def run(q: Path) -> int:
    o = Path(str(q).replace("_a3m", "_hhr")); n = sum(1 for _ in open(f"{q}.ffindex"))
    if os.path.exists(f"{o}.ffindex") and sum(1 for _ in open(f"{o}.ffindex")) == n:
        return 0
    for ext in (".ffindex", ".ffdata"):
        if os.path.exists(f"{o}{ext}"):
            os.remove(f"{o}{ext}")
    r = subprocess.run([str(H / "hhblits_omp"), "-i", str(q), *dbs(), "-o", str(o), *OPTS, "-cpu", str(CPS)],
                       stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    if r.returncode != 0:
        log(f"shard {q.name} failed: {r.stderr[-500:]}")
    return r.returncode


def parse(o: Path) -> list[str]:
    rows = []
    data = open(f"{o}.ffdata", "rb").read()
    for l in open(f"{o}.ffindex"):
        _, off, ln = l.split("\t")
        text = data[int(off):int(off) + int(ln)].decode(errors="replace")
        q, qlen, on = None, None, False
        for line in text.split("\n"):
            if line.startswith("Query "):
                q = line.split()[1]
            elif line.startswith("Match_columns"):
                qlen = line.split()[1]
            elif line.startswith(" No Hit"):
                on = True
            elif on:
                if not line.strip():
                    break
                m = ROW.match(line)
                if m and m.group(1) != q:
                    t, p, e, s, c, qs, qe, ts, te, tl = m.groups()
                    rows.append(f"{q}\t{t}\t{p}\t{e}\t{s}\t{c}\t{qs}\t{qe}\t{qlen}\t{ts}\t{te}\t{tl}\n")
    return rows


def main() -> None:
    restore(); qs = shards()
    with ThreadPoolExecutor(NPROC) as ex:
        rc = list(ex.map(run, qs))
    assert not any(rc), f"{sum(1 for r in rc if r)} shards failed"
    outs = [Path(str(q).replace("_a3m", "_hhr")) for q in qs]
    nq = sum(sum(1 for _ in open(f"{q}.ffindex")) for q in qs); nr = sum(sum(1 for _ in open(f"{o}.ffindex")) for o in outs)
    assert nr == nq, f"{nq - nr} queries have no HHblits output"
    O.mkdir(parents=True, exist_ok=True); dst = O / f"hits_{MODE}.tsv.gz"; n = 0
    with gzip.open(str(dst) + ".tmp", "wt") as f:
        f.write("query\ttarget\tprob\tevalue\tscore\tcols\tqstart\tqend\tqlen\ttstart\ttend\ttlen\n")
        for o in outs:
            rows = parse(o); f.writelines(rows); n += len(rows)
    os.rename(str(dst) + ".tmp", dst)
    subprocess.run(["rm", "-rf", str(S / f"omp_{MODE}")])   # raw HHR shards; the parsed table is the record
    log(f"DONE {nq:,} queries, {n:,} hits (probability >= 90) -> {dst.name}")


if __name__ == "__main__":
    main()
