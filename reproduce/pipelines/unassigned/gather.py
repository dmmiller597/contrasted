#!/usr/bin/env python3
"""Gather the unassigned domains' 128-d embeddings from the full v6 store.

Reads the store once, sequentially, in parallel chunks, and writes the selected
rows (in store order) to a new fp16 .npy, normally on /dev/shm. Also writes a
boolean array marking which of them are HomCheck T-seeds.

    python gather.py STORE ROWS_TXT TSEED_ROWS_TXT OUT_DIR
"""

from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd


def read_rows(path: Path) -> np.ndarray:
    """One integer per line, as int64."""
    return pd.read_csv(path, header=None, dtype=np.int64).to_numpy().ravel()


def gather(
    store_path: Path,
    positions: np.ndarray,
    out_path: Path,
    chunk: int = 4_000_000,
    workers: int = 8,
) -> int:
    """Copy ``store[positions]`` (positions ascending) to ``out_path``."""
    store = np.load(store_path, mmap_mode="r")
    n_total, dim = store.shape
    out = np.lib.format.open_memmap(
        out_path, mode="w+", dtype=store.dtype, shape=(len(positions), dim)
    )

    def work(start: int) -> int:
        stop = min(start + chunk, n_total)
        lo, hi = np.searchsorted(positions, [start, stop])
        if hi > lo:
            block = np.asarray(store[start:stop])
            out[lo:hi] = block[positions[lo:hi] - start]
        return int(hi - lo)

    copied = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for done, count in enumerate(pool.map(work, range(0, n_total, chunk)), 1):
            copied += count
            if done % 10 == 0:
                print(json.dumps(dict(chunks=done, rows=copied)), flush=True)
    out.flush()
    return copied


def main() -> None:
    store, rows_txt, tseed_txt, out_dir = (Path(a) for a in sys.argv[1:5])
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    positions = read_rows(rows_txt)
    assert np.all(np.diff(positions) > 0), "rows must be strictly ascending"
    print(
        json.dumps(dict(n_rows=len(positions), read_s=round(time.time() - t0, 1))),
        flush=True,
    )
    np.save(out_dir / "rows.npy", positions.astype(np.int32))
    copied = gather(store, positions, out_dir / "emb_fp16.npy")
    assert copied == len(positions), (copied, len(positions))
    tseed = read_rows(tseed_txt)
    where = np.searchsorted(positions, tseed)
    assert np.array_equal(positions[where], tseed), "every T-seed must be unassigned"
    flag = np.zeros(len(positions), dtype=bool)
    flag[where] = True
    np.save(out_dir / "is_tseed.npy", flag)
    # spot check against the store
    emb = np.load(out_dir / "emb_fp16.npy", mmap_mode="r")
    store_map = np.load(store, mmap_mode="r")
    pick = np.random.default_rng(0).choice(len(positions), size=200, replace=False)
    same = all(np.array_equal(emb[i], store_map[positions[i]]) for i in pick)
    report = dict(
        n_unassigned=len(positions),
        n_tseed=int(flag.sum()),
        spot_check_200_rows_identical=bool(same),
        seconds=round(time.time() - t0, 1),
    )
    (out_dir / "gather_report.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
