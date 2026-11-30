#!/usr/bin/env python3
"""Step 1: per-domain quality for the HomCheck-unassigned TED v6 domains.

Streams the 365M-row TED domain summary once (``pigz -dc``) and joins it, by
domain id, to the 119,253,072 unassigned domains of ``unassigned_hdbscan_v1``.
Every output array is aligned with ``rows.npy`` / ``labels.npy`` there.

Quality rule (proposed, frozen before looking at survivors): TED consensus
medium or high, mean pLDDT >= 70, and the TED-Q globularity flag
(packing density > 10.333 and normalised Rg < 0.356).

    python quality_filter.py UNASSIGNED_DIR IDS_TXT SUMMARY_GZ OUT_DIR
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from collections import deque
from itertools import compress, islice
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ID_WIDTH = 48
GENUS_WIDTH = 48
SK_WIDTH = 32
CONSENSUS = {b"low": 1, b"medium": 2, b"high": 3}
BLOCK_BYTES = 32 << 20

_SORTED: np.ndarray | None = None
_ORDER: np.ndarray | None = None


def log(message: str, **fields) -> None:
    print(json.dumps(dict(t=time.strftime("%H:%M:%S"), msg=message, **fields)), flush=True)


def _float(text: bytes) -> float:
    try:
        return float(text)
    except ValueError:
        return float("nan")


def load_ids(ids_path: Path, rows: np.ndarray) -> np.ndarray:
    """Ids of ``rows`` (ascending store rows) in rows order, as fixed-width bytes."""
    n_total = int(rows[-1]) + 1
    mask = np.zeros(n_total, dtype=bool)
    mask[rows] = True
    out = np.empty(len(rows), dtype=f"S{ID_WIDTH}")
    filled = start = 0
    max_len = 0
    chunk = 4_000_000
    with ids_path.open("rb") as handle:
        while start < n_total:
            lines = list(islice(handle, chunk))
            if not lines:
                break
            keep = list(compress(lines, mask[start : start + len(lines)].tolist()))
            if keep:
                keep = [line.rstrip(b"\n") for line in keep]
                max_len = max(max_len, max(map(len, keep)))
                out[filled : filled + len(keep)] = keep
                filled += len(keep)
            start += len(lines)
    if filled != len(rows):
        raise RuntimeError(f"read {filled} ids for {len(rows)} rows")
    if max_len >= ID_WIDTH:
        raise RuntimeError(f"id of length {max_len} does not fit S{ID_WIDTH}")
    return out


def parse_block(block: bytes):
    """Join one block of summary lines against the unassigned ids."""
    ids, lines = [], []
    for line in block.split(b"\n"):
        if line:
            fields = line.split(b"\t")
            ids.append(fields[0])
            lines.append(fields)
    if not ids:
        return None
    query = np.array(ids, dtype=f"S{ID_WIDTH}")
    pos = np.minimum(np.searchsorted(_SORTED, query), len(_SORTED) - 1)
    hits = np.nonzero(_SORTED[pos] == query)[0]
    n = len(hits)
    cons = np.zeros(n, dtype=np.uint8)
    nres = np.zeros(n, dtype=np.int32)
    plddt = np.empty(n, dtype=np.float32)
    pack = np.empty(n, dtype=np.float32)
    rg = np.empty(n, dtype=np.float32)
    genus, kingdom = [], []
    for k, i in enumerate(hits):
        f = lines[i]
        cons[k] = CONSENSUS.get(f[2], 0)
        nres[k] = int(f[4]) if f[4].isdigit() else 0
        plddt[k] = _float(f[6])
        pack[k] = _float(f[16]) if len(f) > 16 else np.nan
        rg[k] = _float(f[17]) if len(f) > 17 else np.nan
        parts = f[20].split(b",") if len(f) > 20 else []
        genus.append(parts[-1] if parts else b"")
        if not parts:
            kingdom.append(b"")
        elif parts[0] == b"cellular_organisms" and len(parts) > 1:
            kingdom.append(parts[1])
        else:
            kingdom.append(parts[0])
    return (
        _ORDER[pos[hits]],
        cons,
        nres,
        plddt,
        pack,
        rg,
        np.array(genus, dtype=f"S{GENUS_WIDTH}"),
        np.array(kingdom, dtype=f"S{SK_WIDTH}"),
    )


def stream_summary(summary: Path, n: int, workers: int) -> dict[str, np.ndarray]:
    out = dict(
        seen=np.zeros(n, dtype=np.uint8),
        cons=np.zeros(n, dtype=np.uint8),
        nres=np.zeros(n, dtype=np.int32),
        plddt=np.full(n, np.nan, dtype=np.float32),
        pack=np.full(n, np.nan, dtype=np.float32),
        rg=np.full(n, np.nan, dtype=np.float32),
        genus=np.zeros(n, dtype=f"S{GENUS_WIDTH}"),
        kingdom=np.zeros(n, dtype=f"S{SK_WIDTH}"),
    )
    n_lines = n_hits = n_blocks = 0

    def absorb(result) -> None:
        nonlocal n_hits
        if result is None:
            return
        j, cons, nres, plddt, pack, rg, genus, kingdom = result
        out["seen"][j] += 1
        out["cons"][j], out["nres"][j] = cons, nres
        out["plddt"][j], out["pack"][j], out["rg"][j] = plddt, pack, rg
        out["genus"][j], out["kingdom"][j] = genus, kingdom
        n_hits += len(j)

    proc = subprocess.Popen(
        ["pigz", "-dc", "-p", "4", str(summary)], stdout=subprocess.PIPE, bufsize=1 << 26
    )
    pending: deque = deque()
    tail = b""
    t0 = time.time()
    with Pool(workers) as pool:
        while True:
            buf = proc.stdout.read(BLOCK_BYTES)
            if not buf:
                break
            buf = tail + buf
            cut = buf.rfind(b"\n") + 1
            block, tail = buf[:cut], buf[cut:]
            n_lines += block.count(b"\n")
            pending.append(pool.apply_async(parse_block, (block,)))
            n_blocks += 1
            while len(pending) > 3 * workers:
                absorb(pending.popleft().get())
            if n_blocks % 100 == 0:
                log("progress", lines=n_lines, hits=n_hits, secs=round(time.time() - t0))
        if tail:
            pending.append(pool.apply_async(parse_block, (tail + b"\n",)))
        while pending:
            absorb(pending.popleft().get())
    if proc.wait() != 0:
        raise RuntimeError("pigz failed")
    log("summary streamed", lines=n_lines, hits=n_hits, secs=round(time.time() - t0))
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("unassigned_dir", type=Path)
    parser.add_argument("ids_txt", type=Path)
    parser.add_argument("summary_gz", type=Path)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--plddt-min", type=float, default=70.0)
    parser.add_argument("--packing-min", type=float, default=10.333)
    parser.add_argument("--rg-max", type=float, default=0.356)
    parser.add_argument("--consensus-min", choices=["low", "medium", "high"], default="medium")
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    global _SORTED, _ORDER
    rows = np.load(args.unassigned_dir / "rows.npy", mmap_mode="r")
    labels = np.load(args.unassigned_dir / "labels.npy")
    is_tseed = np.load(args.unassigned_dir / "is_tseed.npy")
    rows = np.asarray(rows).astype(np.int64)
    n = len(rows)
    log("loading ids", n=n)
    ids = load_ids(args.ids_txt, rows)
    log("sorting ids")
    _ORDER = np.argsort(ids, kind="stable")
    _SORTED = ids[_ORDER]
    del ids
    log("streaming summary")
    out = stream_summary(args.summary_gz, n, args.workers)

    seen = out["seen"]
    log("join", found=int((seen > 0).sum()), duplicated=int((seen > 1).sum()), missing=int((seen == 0).sum()))

    cons_min = CONSENSUS[args.consensus_min.encode()]
    ok_cons = out["cons"] >= cons_min
    ok_plddt = out["plddt"] >= args.plddt_min
    ok_glob = (out["pack"] > args.packing_min) & (out["rg"] < args.rg_max)
    passed = (seen > 0) & ok_cons & ok_plddt & ok_glob

    genus_names, genus_code = np.unique(out["genus"], return_inverse=True)
    genus_code = genus_code.astype(np.int32)
    empty = np.nonzero(genus_names == b"")[0]
    if len(empty):
        genus_code[genus_code == empty[0]] = -1
    kingdom_names, kingdom_code = np.unique(out["kingdom"], return_inverse=True)

    np.save(args.out_dir / "pass_quality.npy", passed)
    np.save(args.out_dir / "found.npy", seen > 0)
    np.save(args.out_dir / "consensus.npy", out["cons"])
    np.save(args.out_dir / "plddt.npy", out["plddt"])
    np.save(args.out_dir / "nres.npy", out["nres"])
    np.save(args.out_dir / "packing_density.npy", out["pack"])
    np.save(args.out_dir / "norm_rg.npy", out["rg"])
    np.save(args.out_dir / "genus_code.npy", genus_code)
    np.save(args.out_dir / "kingdom_code.npy", kingdom_code.astype(np.uint8))
    (args.out_dir / "genus_names.txt").write_bytes(b"\n".join(genus_names) + b"\n")
    (args.out_dir / "kingdom_names.txt").write_bytes(b"\n".join(kingdom_names) + b"\n")

    clustered = labels >= 0
    neither = ~is_tseed
    seq = [
        ("neither", neither),
        ("found in summary", neither & (seen > 0)),
        (f"consensus >= {args.consensus_min}", neither & (seen > 0) & ok_cons),
        (f"pLDDT >= {args.plddt_min:g}", neither & (seen > 0) & ok_cons & ok_plddt),
        ("globular (TED-Q flag)", neither & passed),
    ]
    summary = dict(
        thresholds=dict(
            consensus_min=args.consensus_min,
            plddt_min=args.plddt_min,
            packing_density_gt=args.packing_min,
            norm_rg_lt=args.rg_max,
        ),
        n_unassigned=n,
        n_tseed=int(is_tseed.sum()),
        join=dict(found=int((seen > 0).sum()), missing=int((seen == 0).sum()), duplicated=int((seen > 1).sum())),
        cumulative={name: dict(all=int(m.sum()), clustered=int((m & clustered).sum())) for name, m in seq},
        marginal_fail_neither=dict(
            consensus=int((neither & ~ok_cons).sum()),
            plddt=int((neither & ~ok_plddt).sum()),
            globular=int((neither & ~ok_glob).sum()),
            packing=int((neither & ~(out["pack"] > args.packing_min)).sum()),
            rg=int((neither & ~(out["rg"] < args.rg_max)).sum()),
        ),
        pass_by_kingdom={
            kingdom_names[k].decode() or "?": int((neither & passed & (kingdom_code == k)).sum())
            for k in range(len(kingdom_names))
        },
        quantiles_neither=dict(
            plddt=[float(x) for x in np.nanpercentile(out["plddt"][neither][:20_000_000], [5, 25, 50, 75, 95])],
            nres=[float(x) for x in np.percentile(out["nres"][neither][:20_000_000], [5, 25, 50, 75, 95])],
        ),
        n_genera=int(len(genus_names)),
    )
    (args.out_dir / "quality_summary.json").write_text(json.dumps(summary, indent=1))
    log("done", **{k: summary[k] for k in ("join", "cumulative")})


if __name__ == "__main__":
    sys.exit(main())
