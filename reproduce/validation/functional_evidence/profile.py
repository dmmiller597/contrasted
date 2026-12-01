#!/usr/bin/env python3
"""E2 profile arm: hhblits (n=1) of single-sequence queries against the full TEDLH library (classes 1-3); hit names carry the CATH superfamily.

usage: profile.py N_PER_CLASS WORKERS OUT.tsv
Queries: random N_PER_CLASS globular-like domains from each of co_tonly and chft_tonly (midnight sample), seed 20261112.
Profile gate (HomCheck TEDLH): rank-1 hit by probability with Prob >= 90, E <= 1e-3, query and template coverage >= 0.70. Also records the best same-SF hit (prob, E) for any depth.
"""

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[3]))  # repository root
from reproduce.paths import SAN  # noqa: E402  (set in .env)
import re
import subprocess
import sys
import tempfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from domain_data import SEED, U, log

C = Path(f"{SAN}/.cache/tedlh")
HH = C / "hhsuite/hhblits"
DBS = [C / f"dbs/tedlh-full/tedlh_class{i}/tedlh_class{i}" for i in (1, 2, 3)]
M = U / "natcomms_v2_2026-11-07/midnight"


def run_one(args):
    qid, aa, sf = args
    with tempfile.TemporaryDirectory(dir="/dev/shm") as td:
        q = Path(td) / "q.fasta"
        q.write_text(f">{qid}\n{aa}\n")
        hits = []
        for k, db in enumerate(DBS):
            out = Path(td) / f"c{k}.hhr"
            subprocess.run([str(HH), "-i", str(q), "-d", str(db), "-o", str(out), "-n", "1", "-cpu", "1", "-v", "0"], check=False, capture_output=True)
            if not out.exists():
                continue
            qlen = None
            for line in open(out):
                if line.startswith("Match_columns"):
                    qlen = int(line.split()[1])
                m = re.match(r"^\s*\d+\s+(\S+)\s+(.*)$", line)
                if m and not line.startswith(" No Hit"):
                    t = line.rstrip().split()
                    try:
                        tlen = int(t[-1].strip("()")); tr = t[-2]; qr = t[-3]
                        prob, ev = float(t[-9]), float(t[-8])
                    except (ValueError, IndexError):
                        continue
                    a, b = map(int, qr.split("-")); c, d = map(int, tr.split("-"))
                    hits.append((prob, ev, m.group(1).split("|")[0], (b - a + 1) / qlen, (d - c + 1) / tlen))
        if not hits:
            return qid, sf, "no_hit", np.nan, np.nan, "", np.nan, np.nan
        hits.sort(key=lambda h: -h[0])
        top = hits[0]
        same = [h for h in hits if h[2] == sf]
        gate = top[0] >= 90 and top[1] <= 1e-3 and top[3] >= 0.7 and top[4] >= 0.7
        tier = ("gate_same_sf" if top[2] == sf else "gate_other_sf") if gate else ("rank1_same_sf_sub" if top[2] == sf else ("other_sf_top" if not same else "same_sf_lower_rank"))
        best = same[0] if same else (np.nan, np.nan, "", np.nan, np.nan)
        return qid, sf, tier, top[0], top[1], top[2], best[0], best[1]


if __name__ == "__main__":
    n, workers, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    s = pd.read_csv(M / "sample.tsv", sep="\t", usecols=["domain", "class", "contrasted_h"])
    nsse = pd.read_csv(U / "natcomms_v3_2026-11-08/ws7/alignment/sample_nsse.tsv", sep="\t", na_values=["-"])
    s = s.merge(nsse, on="domain")
    s = s[s["class"].isin(["co_tonly", "chft_tonly"]) & (s.nsse >= 6) & (s.nres >= 50) & (s.plddt >= 70)]
    rng = np.random.default_rng(SEED)
    pick = pd.concat([g.sample(n=min(n, len(g)), random_state=int(rng.integers(1 << 30))) for _, g in s.groupby("class")])
    want = set(pick["domain"])
    aa, cur, keep = {}, None, False
    for line in open(M / "ted_aa.fasta"):
        if line[0] == ">":
            cur = line[1:].strip(); keep = cur in want
        elif keep:
            aa[cur] = line.strip()
    jobs = [(r.domain, aa[r.domain], r.contrasted_h) for r in pick.itertuples() if r.domain in aa]
    log(f"{len(jobs)} queries, {workers} workers")
    with Pool(workers) as pool:
        res = pool.map(run_one, jobs, chunksize=4)
    df = pd.DataFrame(res, columns=["domain", "sf", "tier", "top_prob", "top_evalue", "top_sf", "best_same_sf_prob", "best_same_sf_evalue"]).merge(pick[["domain", "class"]], on="domain")
    df.to_csv(out, sep="\t", index=False)
    log(df.groupby("class")["tier"].value_counts(normalize=True).round(3).to_string())
