"""Low-memory (<200 MB) Option A census & full quality-filter UpSet breakdown via mmap."""

from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[3]))  # repository root
from reproduce.paths import SAN_PLM  # noqa: E402  (set in .env)

import json
from pathlib import Path

import numpy as np

TED = f"{SAN_PLM}/ted_v6/"
UP = TED + "unassigned_protocol_v1/"
V3 = UP + "natcomms_v3_2026-11-08/"
A = UP + "assignment_audit_2026-11-05/aligned_296M/"
W = Path(UP + "nsf_pipeline_2026-11-19")
O = W / "paper"

prow = np.load(O / "pool_store_rows.npy")
b = np.load(V3 + "partition_v11/domain_bucket.npy", mmap_mode="r")
v11 = np.load(A + "v11_state.npy", mmap_mode="r")
nsse = np.load(V3 + "partition/props_nsse.npy", mmap_mode="r")
N = len(b)

hr = np.load(TED + "unassigned_hdbscan_v1/rows.npy", mmap_mode="r")
is_t_hr = np.load(TED + "unassigned_hdbscan_v1/is_tseed.npy", mmap_mode="r")
q_cons = np.load(UP + "step1/consensus.npy", mmap_mode="r")
q_plddt = np.load(UP + "step1/plddt.npy", mmap_mode="r")
q_pack = np.load(UP + "step1/packing_density.npy", mmap_mode="r")
q_rg = np.load(UP + "step1/norm_rg.npy", mmap_mode="r")

# Verify pool consensus code on sample (known to be [3] from fail_breakdown.json)
cons_pool = np.array([3], dtype=q_cons.dtype)
assert np.all(q_cons[np.searchsorted(hr, prow[:1000])] == 3)

# Outcome codes (uint8): 1=ContrasTED, 2=Foldseek, 3=Pool, 4=Failed quality, 5=Fold label only, 6=other
# Compute in chunks over N using sorted prow & hr cursors -> < 200 MB RAM total!
src_names = ["No label", "Foldseek topology", "Foldclass topology"]
out_names = {1: "ContrasTED superfamily", 2: "Foldseek superfamily", 3: "Discovery pool", 4: "Failed quality filters", 5: "Fold label only", 6: "other"}
counts = np.zeros((3, 8), dtype=np.int64)
combo_bc = np.zeros(8, dtype=np.int64)
failed_lt6 = 0
failed_ge6 = 0
fold_lt6 = 0
fold_ge6 = 0
fail_lt6_c = fail_lt6_p = fail_lt6_g = 0
fail_ge6_c = fail_ge6_p = fail_ge6_g = 0

prow_sorted = np.sort(prow)
CHUNK = 20_000_000
p_lo = 0
h_lo = 0
M_p = len(prow_sorted)
M_h = len(hr)

for start in range(0, N, CHUNK):
    end = min(N, start + CHUNK)
    bc_arr = np.asarray(b[start:end])
    v11_arr = np.asarray(v11[start:end])
    ns_arr = np.asarray(nsse[start:end])

    out = np.zeros(end - start, dtype=np.uint8)
    out[bc_arr == 1] = 1
    out[bc_arr == 2] = 2

    # Pool rows in [start, end)
    p_hi = int(np.searchsorted(prow_sorted, end, side="left"))
    if p_hi > p_lo:
        rel_p = prow_sorted[p_lo:p_hi] - start
        out[rel_p[out[rel_p] == 0]] = 3
    p_lo = p_hi

    uni = bc_arr != 0

    # hr rows in [start, end)
    h_hi = int(np.searchsorted(hr, end, side="left"))
    if h_hi > h_lo:
        rel_h = np.asarray(hr[h_lo:h_hi], dtype=np.int64) - start
        open_h = (out[rel_h] == 0) & uni[rel_h]
        if open_h.any():
            cb = ~np.isin(np.asarray(q_cons[h_lo:h_hi]), cons_pool)
            pb = ~(np.asarray(q_plddt[h_lo:h_hi]) > 70)
            gb = ~((np.asarray(q_pack[h_lo:h_hi]) > 10.333) & (np.asarray(q_rg[h_lo:h_hi]) < 0.356))
            ab = cb | pb | gb

            hf = open_h & ab
            if hf.any():
                out[rel_h[hf]] = 4
                c_, p_, g_ = cb[hf], pb[hf], gb[hf]
                bits = c_.astype(np.uint8) * 4 + p_.astype(np.uint8) * 2 + g_.astype(np.uint8)
                combo_bc += np.bincount(bits, minlength=8)
                ns_f = ns_arr[rel_h[hf]]
                lt6 = (ns_f >= 0) & (ns_f < 6)
                ge6 = ~lt6
                failed_lt6 += int(lt6.sum())
                failed_ge6 += int(ge6.sum())
                fail_lt6_c += int(c_[lt6].sum())
                fail_lt6_p += int(p_[lt6].sum())
                fail_lt6_g += int(g_[lt6].sum())
                fail_ge6_c += int(c_[ge6].sum())
                fail_ge6_p += int(p_[ge6].sum())
                fail_ge6_g += int(g_[ge6].sum())

            ht = open_h & ~ab & np.asarray(is_t_hr[h_lo:h_hi], dtype=bool)
            if ht.any():
                out[rel_h[ht]] = 5
    h_lo = h_hi

    m_fold_b = (out == 0) & uni & np.isin(bc_arr, [3, 4, 5])
    out[m_fold_b] = 5
    out[(out == 0) & uni] = 6

    m_fold = (out == 5) & uni
    if m_fold.any():
        ns_fo = ns_arr[m_fold]
        lt6_fo = (ns_fo >= 0) & (ns_fo < 6)
        fold_lt6 += int(lt6_fo.sum())
        fold_ge6 += int((~lt6_fo).sum())

    src_code = np.zeros(end - start, dtype=np.uint8)
    src_code[v11_arr == 2] = 1
    src_code[v11_arr == 3] = 2
    u_idx = np.flatnonzero(uni)
    counts += np.bincount(src_code[u_idx].astype(np.int32) * 8 + out[u_idx].astype(np.int32), minlength=24).reshape(3, 8)

crosstab = {oname: {sname: int(counts[si, oi]) for si, sname in enumerate(src_names)} for oi, oname in out_names.items()}
combos = {f"consensus{(k >> 2) & 1}_plddt{(k >> 1) & 1}_globular{k & 1}": int(combo_bc[k]) for k in range(1, 8)}
failed_tot = int(combo_bc[1:].sum())

res = {
    "universe": int(counts.sum()),
    "other": int(counts[:, 6].sum()),
    "failed_total": failed_tot,
    "failed_lt6_sse": failed_lt6,
    "failed_ge6_sse": failed_ge6,
    "fold_only_total": fold_lt6 + fold_ge6,
    "fold_only_lt6_sse": fold_lt6,
    "fold_only_ge6_sse": fold_ge6,
    "fail_consensus": int(sum(combo_bc[k] for k in range(1, 8) if (k >> 2) & 1)),
    "fail_plddt": int(sum(combo_bc[k] for k in range(1, 8) if (k >> 1) & 1)),
    "fail_globularity": int(sum(combo_bc[k] for k in range(1, 8) if k & 1)),
    "fail_lt6_consensus": fail_lt6_c,
    "fail_lt6_plddt": fail_lt6_p,
    "fail_lt6_globularity": fail_lt6_g,
    "fail_ge6_consensus": fail_ge6_c,
    "fail_ge6_plddt": fail_ge6_p,
    "fail_ge6_globularity": fail_ge6_g,
    "combos": combos,
    "cons_pool_codes": cons_pool.tolist(),
    "crosstab": crosstab,
}
print("JSON_START")
print(json.dumps(res, indent=2))
print("JSON_END")
