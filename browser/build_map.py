"""Fit the atlas coordinates from the production ContrasTED vectors."""

import argparse
import os
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PROJECTION = ROOT / "outputs/contrasted_browser"
CACHE = ROOT / "outputs/contrasted_browser/atlas.npz"
NEIGHBORS = 30
SEED = 42


def load_projection():
    ids = (PROJECTION / "ids.txt").read_text().split()
    vectors = np.load(PROJECTION / "emb_prod.npy", mmap_mode="r")
    if vectors.shape != (len(ids), 128) or len(set(ids)) != len(ids):
        raise ValueError("Expected unique domain IDs and one 128-D vector per domain")
    return ids, vectors


def cosine_index(vectors):
    import faiss

    bank = np.array(vectors, dtype=np.float32, order="C", copy=True)
    if not np.isfinite(bank).all() or not (np.linalg.norm(bank, axis=1) > 0).all():
        raise ValueError("The embedding bank contains invalid vectors")
    faiss.normalize_L2(bank)
    index = faiss.IndexFlatIP(bank.shape[1])
    index.add(bank)
    return index, bank


def build(output):
    import faiss
    import umap

    faiss.omp_set_num_threads(4)
    ids, vectors = load_projection()
    index, bank = cosine_index(vectors)
    n = len(ids)
    indices = np.empty((n, NEIGHBORS), dtype=np.int32)
    distances = np.empty((n, NEIGHBORS), dtype=np.float32)
    print(f"Finding exact cosine neighbors for {n:,} domains", flush=True)
    for start in range(0, n, 2048):
        end = min(n, start + 2048)
        scores, rows = index.search(bank[start:end], NEIGHBORS)
        # UMAP expects self in column zero. An exact tie can move it or omit it.
        expected = np.arange(start, end)
        for offset in np.flatnonzero(rows[:, 0] != expected):
            location = np.flatnonzero(rows[offset] == expected[offset])
            shift = int(location[0]) if location.size else NEIGHBORS - 1
            rows[offset, 1:shift + 1] = rows[offset, :shift]
            scores[offset, 1:shift + 1] = scores[offset, :shift]
            rows[offset, 0] = expected[offset]
        scores[:, 0] = 1
        indices[start:end] = rows
        distances[start:end] = np.clip(1 - scores, 0, 2)
        if end == n or end % 20480 == 0:
            print(f"  {end:,}/{n:,}", flush=True)

    print("Fitting 2-D UMAP with the exact cosine graph", flush=True)
    xy = umap.UMAP(
        n_neighbors=NEIGHBORS,
        min_dist=0.12,
        metric="cosine",
        n_epochs=250,
        random_state=SEED,
        n_jobs=1,
        precomputed_knn=(indices, distances, None),
    ).fit_transform(bank)
    if xy.shape != (n, 2) or not np.isfinite(xy).all():
        raise ValueError("UMAP produced invalid coordinates")

    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=output.parent, suffix=".npz", delete=False) as file:
        temporary = Path(file.name)
        try:
            np.savez_compressed(file, ids=np.asarray(ids), xy=xy)
            file.close()
            os.replace(temporary, output)
        finally:
            temporary.unlink(missing_ok=True)
    print(f"Saved {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=CACHE)
    build(parser.parse_args().output)
