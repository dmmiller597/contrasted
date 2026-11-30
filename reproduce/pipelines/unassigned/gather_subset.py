#!/usr/bin/env python3
"""Gather embeddings of the quality-passing, high-consensus ``neither`` domains.

Selection: not a HomCheck T-seed, TED consensus high, mean pLDDT >= 70 and the
TED-Q globularity flag (``pass_quality`` from ``quality_filter.py`` with consensus
fixed to high). Writes ``rows.npy`` (store rows), ``src_index.npy`` (positions in
the ``unassigned_hdbscan_v1`` row order, to join the step-1 arrays) and the fp16
embeddings into SHM_DIR.

    python gather_subset.py UNASSIGNED_DIR STEP1_DIR STORE_NPY OUT_DIR SHM_DIR
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gather import gather  # noqa: E402

HIGH = 3


def main() -> None:
    unassigned, step1, store, out_dir, shm_dir = (Path(a) for a in sys.argv[1:6])
    t0 = time.time()
    rows = np.load(unassigned / "rows.npy").astype(np.int64)
    is_tseed = np.load(unassigned / "is_tseed.npy")
    passed = np.load(step1 / "pass_quality.npy")
    consensus = np.load(step1 / "consensus.npy")
    src = np.nonzero(passed & (consensus == HIGH) & ~is_tseed)[0]
    positions = rows[src]
    assert np.all(np.diff(positions) > 0), "rows must be strictly ascending"
    out_dir.mkdir(parents=True, exist_ok=True)
    shm_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "rows.npy", positions.astype(np.int32))
    np.save(out_dir / "src_index.npy", src.astype(np.int64))
    print(json.dumps(dict(selected=len(src), secs=round(time.time() - t0, 1))), flush=True)

    copied = gather(store, positions, shm_dir / "emb_fp16.npy")
    assert copied == len(positions), (copied, len(positions))
    emb = np.load(shm_dir / "emb_fp16.npy", mmap_mode="r")
    store_map = np.load(store, mmap_mode="r")
    pick = np.random.default_rng(0).choice(len(positions), size=200, replace=False)
    same = all(np.array_equal(emb[i], store_map[positions[i]]) for i in pick)
    report = dict(n=len(positions), spot_check_200_rows_identical=bool(same), secs=round(time.time() - t0, 1))
    (out_dir / "gather_report.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report), flush=True)
    if not same:
        sys.exit("spot check failed")


if __name__ == "__main__":
    main()
