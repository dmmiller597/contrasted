"""Conformal threshold, step 1: nearest-reference tables for the known S20 queries (production seeds 40-42, H50) and the H50-withheld queries.

Projects the AA||3Di CATH S100 store through each head (seed 40 is checked against the S95 reference index), then finds each query's nearest
reference by cosine distance. Writes outputs/analysis/model_evaluation/conformal/{known_<head>.tsv, withheld_h50.tsv, populations.json}.

    uv run --frozen --no-sync python reproduce/validation/conformal/nearest_references.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))

from contrasted.data import (  # noqa: E402
    load_domain_ids_from_fasta,
    load_domain_lengths_from_fasta,
    read_ids_txt,
)
from contrasted.projection import ProjectionHead, project  # noqa: E402
from contrasted.search import VectorIndex  # noqa: E402

OUT = ROOT / "outputs/analysis/model_evaluation/conformal"
STORE = ROOT / "data/embeddings/cath-s100-aa3di-concat-s20"
SPLIT = ROOT / "data/cath_s20_split"
LABELS = ROOT / "data/cath-domain-sf-list-c123-v4_4.txt"
S95_FASTA = ROOT / "data/cath-domain-seqs-S95.fa"
S100_FASTA = ROOT / "data/cath-domain-seqs-S100-v4_4.fasta"
S95_INDEX = ROOT / "checkpoints/cath_s95_index.pt"
H50 = ROOT / "checkpoints/held_out_superfamilies"
HEADS = {
    "prod_s40": ROOT / "checkpoints/production/aa3di_s20_seed40_head.pt",
    "prod_s41": ROOT / "checkpoints/production/aa3di_s20_seed41_head.pt",
    "prod_s42": ROOT / "checkpoints/production/aa3di_s20_seed42_head.pt",
    # The standalone head and the training checkpoint hold the same weights.
    "h50": next(p for p in (H50 / "aa3di_s20_seed40_head.pt", H50 / "aa3di_s20_seed40.ckpt") if p.exists()),
}


def read_labels() -> dict[str, str]:
    return dict(line.split()[:2] for line in open(LABELS) if line.strip() and not line.startswith("#"))


def case_collisions(domains: list[str]) -> set[str]:
    """Domain IDs that differ from another ID only by letter case."""
    seen: dict[str, list[str]] = {}
    for d in domains:
        seen.setdefault(d.lower(), []).append(d)
    return {d for group in seen.values() if len(group) > 1 for d in group}


def nearest(emb: np.ndarray, q: np.ndarray, r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    Q, R = torch.from_numpy(emb[q]), torch.from_numpy(emb[r])
    best_d, best_i = [], []
    for i in range(0, len(Q), 1024):
        s = Q[i : i + 1024] @ R.T
        v, j = s.max(dim=1)
        best_d.append((1 - v).numpy())
        best_i.append(j.numpy())
    return np.concatenate(best_i), np.concatenate(best_d)


def table(emb, row, queries, reference, labels, lengths, split=None) -> pd.DataFrame:
    i, d = nearest(emb, np.array([row[x] for x in queries]), np.array([row[x] for x in reference]))
    tgt = [reference[k] for k in i]
    f = pd.DataFrame({"query_id": queries, "true_sf": [labels[x] for x in queries], "nn": tgt, "nn_sf": [labels[t] for t in tgt], "d": d.astype(float)})
    f["ratio"] = [min(lengths[a], lengths[b]) / max(lengths[a], lengths[b]) for a, b in zip(queries, tgt)]
    if split is not None:
        f["split"] = [split[x] for x in queries]
    return f


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    labels = read_labels()
    lengths = load_domain_lengths_from_fasta(S100_FASTA)
    row = {did: i for i, did in enumerate(read_ids_txt(STORE / "ids.txt"))}
    usable = row.keys() & labels.keys() & lengths.keys()
    val = read_ids_txt(SPLIT / "val_ids.txt")
    test = read_ids_txt(SPLIT / "test_ids.txt")
    train = set(read_ids_txt(SPLIT / "train_ids.txt"))
    withheld_sf = set(read_ids_txt(SPLIT / "holdout_superfamilies.txt"))
    withheld = read_ids_txt(SPLIT / "holdout_ids.txt")
    s95 = load_domain_ids_from_fasta(S95_FASTA)
    split = {**{d: "val" for d in val}, **{d: "test" for d in test}}
    known = [d for d in val + test if d in usable]
    ref_prod = [d for d in s95 if d in train and d in usable]
    ref_h50 = [d for d in ref_prod if labels[d] not in withheld_sf]
    wq = [d for d in withheld if d in usable]
    collide = case_collisions(list(labels))
    pops = {
        "labels_file": str(LABELS.relative_to(ROOT)),
        "known_requested": len(val) + len(test), "known_used": len(known), "known_missing": sorted(set(val + test) - set(known)),
        "known_val": sum(split[d] == "val" for d in known), "known_test": sum(split[d] == "test" for d in known),
        "known_in_withheld_sf": sum(labels[d] in withheld_sf for d in known),
        "ref_prod": len(ref_prod), "ref_h50": len(ref_h50),
        "withheld_requested": len(withheld), "withheld_used": len(wq), "withheld_missing": sorted(set(withheld) - set(wq)),
        "withheld_superfamilies": len({labels[d] for d in wq}),
        "case_colliding_known": sorted(d for d in known if d in collide),
    }
    embeddings = np.load(STORE / "embeddings.npy", mmap_mode="r")
    for name, path in HEADS.items():
        head = ProjectionHead.load(path)
        emb = project(head, embeddings, desc=name).numpy()
        if name == "prod_s40":
            # The released S95 index holds these projections (float16) for its 71,806 domains.
            index = VectorIndex.load(S95_INDEX)
            rows = [row[d] for d in index.ids]
            cos = (emb[rows] * index.embeddings.float().numpy()).sum(1)
            pops[f"check_{name}_cos_min"] = float(cos.min())
            assert cos.min() > 0.999, (name, cos.min())
        rref = ref_h50 if name == "h50" else ref_prod
        table(emb, row, known, rref, labels, lengths, split).to_csv(OUT / f"known_{name}.tsv", sep="\t", index=False)
        if name == "h50":
            table(emb, row, wq, ref_h50, labels, lengths).to_csv(OUT / "withheld_h50.tsv", sep="\t", index=False)
        print(name, "done", flush=True)
    (OUT / "populations.json").write_text(json.dumps(pops, indent=2) + "\n")
    print(json.dumps({k: v for k, v in pops.items() if not isinstance(v, list) or len(v) < 10}, indent=1))


if __name__ == "__main__":
    main()
