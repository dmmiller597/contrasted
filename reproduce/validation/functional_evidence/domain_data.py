"""Shared paths and loaders for the natcomms v7 validation experiments (run on Robin)."""

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[3]))  # repository root
from reproduce.paths import SAN_PLM  # noqa: E402  (set in .env)
import os
import sys
import time
from pathlib import Path

import numpy as np

P = Path(SAN_PLM)
U = P / "ted_v6/unassigned_protocol_v1"
V3 = U / "natcomms_v3_2026-11-08"
A = V3 / "arrays"
AUD = U / "assignment_audit_2026-11-05/aligned_296M"
IDS = P / "ted_v6/projected_s20_seed40/ids.txt"
KEEP = P / "ted_v6/keep"
OUT = U / "natcomms_v7_2026-11-12"
OUT.mkdir(exist_ok=True)
FS = P / "tools/foldseek_463739e/bin/foldseek"
MM = P / "tools/mmseqs_2a3dafc/bin/mmseqs"
PY = os.environ.get("CONTRASTED_PYTHON", sys.executable)
SEED = 20261112
t0 = time.time()


def log(msg):
    print(f"[{time.time() - t0:7.0f}s] {msg}", flush=True)


def load_arrays():
    """Per-domain arrays in store order (memory-mapped)."""
    g = {}
    g["bucket"] = np.load(V3 / "partition_v11/domain_bucket.npy", mmap_mode="r")
    g["hc"] = np.load(AUD / "hc_bucket.npy", mmap_mode="r")
    g["d"] = np.load(A / "dist_contrasted.npy", mmap_mode="r")
    g["sf_c"] = np.load(A / "sf_contrasted.npy", mmap_mode="r")
    g["sf_h"] = np.load(A / "sf_ted_h.npy", mmap_mode="r")
    g["tax"] = np.load(A / "taxid.npy", mmap_mode="r")
    for k in ("nsse", "plddt", "nres"):
        g[k] = np.load(V3 / f"partition/props_{k}.npy", mmap_mode="r")
    g["codes"] = [line.strip() for line in open(A / "sf_codes.txt")]
    return g


def globular(nsse, nres, plddt):
    return (np.asarray(nsse) >= 6) & (np.asarray(nres) >= 50) & (np.asarray(plddt, dtype=np.float32) >= 70)


BANDS = [(0.0, 0.10), (0.10, 0.15), (0.15, 0.20), (0.20, 0.2500001)]


def band_index(d):
    d = np.asarray(d, dtype=np.float32)
    b = np.full(d.shape, 4, np.int8)  # 4 = > 0.25
    for i, (lo, hi) in enumerate(BANDS):
        b[(d >= lo) & (d < hi)] = i
    return b
