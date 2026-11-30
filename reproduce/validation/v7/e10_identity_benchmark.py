"""E10: S20 benchmark accuracy by the query's best sequence identity to its own superfamily in the reference (post hoc, exploratory).

For each of the 1,028 S20 test queries (one domain per superfamily), identity = the highest Smith-Waterman identity (BLOSUM62, -11/-1,
identities / shorter sequence, as Fig. 3b) between the query and any CATH training domain of its true superfamily, i.e. the best sequence
evidence the reference holds for that query. Per-query hits of the ten Table 1 models come from analysis/natcomms_v6/fig2a_quartiles.py.

    uv run --frozen --no-sync python analysis/natcomms_v7/e10_identity_benchmark.py
"""

from __future__ import annotations

import os
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "analysis/natcomms_v2"))
sys.path.insert(0, str(ROOT / "analysis/natcomms_v6"))

import fig2a_quartiles as Q  # noqa: E402
import midnight_lib as ml  # noqa: E402

OUT = ROOT / "outputs/natcomms_v7/e10"
EXTRA = (  # not in Fig. 2a: the CATH-only ContrasTED head (seed 40) and the sequence baseline
    ("ContrasTED (CATH only)", [Q.PREDS / "S20_cath_only/contrasted_results.tsv"], 7),
    ("MMseqs2", [Q.BASE / "mmseqs2_results.tsv"], 0),
)
EDGES = [-1, 15, 20, 25, 30, 101]
LABELS = ["<15", "15–20", "20–25", "25–30", ">30"]


def fasta(path: Path) -> dict[str, str]:
    out, name = {}, None
    for line in path.read_text().splitlines():
        if line.startswith(">"):
            name = line[1:].split()[0]
            out[name] = ""
        elif name:
            out[name] += line.strip()
    return out


def best(args):
    q, seq, refs = args
    return q, max((ml.aa_identity_over_shorter(seq, r) for r in refs), default=float("nan"))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    labels = dict(l.split()[:2] for l in (ROOT / "data/cath-domain-sf-list-c123-v4_4.txt").read_text().splitlines() if l.strip())
    seqs = fasta(ROOT / "data/cath-domain-seqs-S100-v4_4.fasta")
    train = (ROOT / "data/cath_s20_split/train_ids.txt").read_text().split()
    by_sf = defaultdict(list)
    for d in train:
        if d in labels and d in seqs:
            by_sf[labels[d]].append(seqs[d])
    queries = sorted(pd.read_csv(Q.PREDS / "S20_concat/contrasted_results.tsv", sep="\t", dtype=str)["query_id"])
    jobs = [(q, seqs[q], by_sf[labels[q]]) for q in queries]
    print(len(jobs), "queries,", sum(len(j[2]) for j in jobs), "alignments", flush=True)
    with Pool(max(os.cpu_count() - 1, 1)) as p:
        ident = dict(p.map(best, jobs, chunksize=8))
    hits = {}
    for label, files, _ in (*Q.MODELS, *EXTRA):
        hits[label] = np.mean([Q.hits(f, queries, labels) for f in files], axis=0)
    df = pd.DataFrame({"query_id": queries, "true_sf": [labels[q] for q in queries], "identity": [100 * ident[q] for q in queries], **hits})
    df.to_csv(OUT / "e10_per_query.tsv", sep="\t", index=False)
    print(df.identity.describe().round(1))
    summarise(df)


def summarise(df: pd.DataFrame) -> None:
    """Accuracy per identity bin with 95% query-bootstrap intervals, and ContrasTED minus each model (paired)."""
    rng = np.random.default_rng(20261113)
    models = [c for c in df.columns if c not in ("query_id", "true_sf", "identity")]
    df = df.assign(bin=pd.cut(df.identity, EDGES, labels=LABELS))
    rows = []
    for b in ["all", *LABELS]:
        g = df if b == "all" else df[df.bin == b]
        idx = rng.integers(0, len(g), (2000, len(g)))
        ref = g["ContrasTED"].to_numpy()
        for m in models:
            x = g[m].to_numpy()
            boot = x[idx].mean(1)
            diff = (ref[idx] - x[idx]).mean(1)
            rows.append({"bin": b, "n": len(g), "model": m, "acc": 100 * x.mean(), "lo": 100 * np.quantile(boot, 0.025), "hi": 100 * np.quantile(boot, 0.975),
                         "diff_vs_contrasted": 100 * (ref - x).mean(), "diff_lo": 100 * np.quantile(diff, 0.025), "diff_hi": 100 * np.quantile(diff, 0.975)})
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "e10_by_identity.tsv", sep="\t", index=False)
    print(out.pivot(index="model", columns="bin", values="acc").reindex(columns=["all", *LABELS]).round(1).to_string())
    print(out[out.bin.isin(["<15", "15–20"])].pivot(index="model", columns="bin", values="diff_vs_contrasted").round(1).to_string())


if __name__ == "__main__":
    main()
