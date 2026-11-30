"""Conformal threshold, step 1: nearest-reference tables for the known S20 queries (production seeds 40-42, H50) and the H50-withheld queries.

Projects the AA||3Di CATH S100 store through each head (seed 40 and H50 are checked against the stored projections), then finds each query's nearest
reference by cosine distance. Writes outputs/natcomms_v6/conformal/{known_<head>.tsv, withheld_h50.tsv, populations.json}.

    uv run --frozen --no-sync python analysis/natcomms_v6/conformal/c1_distances.py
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
sys.path.insert(0, str(ROOT / "analysis/natcomms_figures/ws_f_withheld_multifamily"))
import f2_rejection as f2  # noqa: E402

from contrasted.projection import ProjectionHead, project  # noqa: E402

ap_ = f2.ap_
OUT = ROOT / "outputs/natcomms_v6/conformal"
STORE = ROOT / "data/embeddings/cath-s100-aa3di-concat-s20"
SPLIT = ROOT / "data/cath_s20_split"
MERGE = ROOT / "analysis/novel_clusters/contrasted_merge"
HEADS = {
    "prod_s40": ROOT / "checkpoints/production/aa3di_s20_seed40_head.pt",
    "prod_s41": ROOT / "checkpoints/production/aa3di_s20_seed41_head.pt",
    "prod_s42": ROOT / "checkpoints/production/aa3di_s20_seed42_head.pt",
    "h50": ROOT / "checkpoints/held_out_superfamilies/aa3di_s20_seed40_head.pt",
}
CHECK = {"prod_s40": MERGE / "emb_prod.npy", "h50": MERGE / "emb_h50.npy"}


def ids(path: Path) -> list[str]:
    return [l.strip() for l in open(path) if l.strip()]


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
    labels = ap_.read_labels()
    lengths = f2.read_lengths(f2.S100_FASTA)
    store_ids = ids(STORE / "ids.txt")
    assert store_ids == ids(MERGE / "ids.txt"), "store and stored projections differ in row order"
    row = {d: k for k, d in enumerate(store_ids)}
    usable = {d for d in store_ids if d in labels and d in lengths}
    val, test, train = ids(SPLIT / "val_ids.txt"), ids(SPLIT / "test_ids.txt"), set(ids(SPLIT / "train_ids.txt"))
    withheld_sf = set(ids(SPLIT / "holdout_superfamilies.txt"))
    withheld = ids(SPLIT / "holdout_ids.txt")
    s95 = ap_.s95_ids()
    split = {**{d: "val" for d in val}, **{d: "test" for d in test}}
    known = [d for d in val + test if d in usable]
    ref_prod = [d for d in s95 if d in train and d in usable]
    ref_h50 = [d for d in ref_prod if labels[d] not in withheld_sf]
    wq = [d for d in withheld if d in usable]
    collide = ap_.case_collisions(list(labels))
    pops = {
        "labels_file": str(ap_.LABELS) if hasattr(ap_, "LABELS") else "default",
        "known_requested": len(val) + len(test), "known_used": len(known), "known_missing": sorted(set(val + test) - set(known)),
        "known_val": sum(split[d] == "val" for d in known), "known_test": sum(split[d] == "test" for d in known),
        "known_in_withheld_sf": sum(labels[d] in withheld_sf for d in known),
        "ref_prod": len(ref_prod), "ref_h50": len(ref_h50),
        "withheld_requested": len(withheld), "withheld_used": len(wq), "withheld_missing": sorted(set(withheld) - set(wq)),
        "withheld_superfamilies": len({labels[d] for d in wq}),
        "case_colliding_known": sorted(d for d in known if d in collide),
    }
    store = np.load(STORE / "embeddings.npy", mmap_mode="r")
    for name, path in HEADS.items():
        head = ProjectionHead.load(path)
        with torch.no_grad():
            emb = project(head, store, desc=name).numpy().astype(np.float32)
        if name in CHECK:
            ref = np.load(CHECK[name])
            cos = (emb * ref).sum(1)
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
