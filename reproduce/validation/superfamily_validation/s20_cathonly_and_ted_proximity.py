#!/usr/bin/env python3
"""Verify Check 2 (v15): S20 CATH-only within-fold AUC (incl. ECOD diff-X) and TED-Gold proximity/parity audit.

Runs on Robin using existing checkpoints and embedding stores (zero retraining):
1. Projects CATH S20 queries + S95 references through ContrasTED-AA||3Di (CATH only, seed 40).
2. Computes stratified within-fold homologue-vs-analogue AUC across TM bands (0.40-0.50 through >=0.70)
   and across ECOD relation strata (all, same_H, diff_H_same_X, diff_X, diff_H) + robustness controls
   (aligned-only bits>0, cov_min>=0.6, min_tm>=0.5) + logistic regression increment.
3. Audits TED Gold S40 training counts per CATH training-size quartile and computes nearest-same-SF
   frozen-ProstT5 3Di cosine similarity of every S20 test query to TED Gold vs CATH training domains,
   stratifying the CATH-only (87.8%) -> CATH+TED (92.9%) gain by structural proximity to TED Gold.
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[3]))  # repository root
from reproduce.paths import SAN, SAN_PLM  # noqa: E402  (set in .env)

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats as sp_stats
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

REPO = Path(SAN)
sys.path.insert(0, str(REPO / "src"))
from contrasted.projection import ProjectionHead  # noqa: E402


def auc_terms(frame: pd.DataFrame, score: np.ndarray):
    scores = np.asarray(score, float)
    labels = frame["homologous"].to_numpy().astype(bool)
    strata = frame["query"].to_numpy()
    ids, inverse = np.unique(strata, return_inverse=True)
    u = np.zeros(len(ids))
    w = np.zeros(len(ids))
    for s in range(len(ids)):
        mask = inverse == s
        m = int(labels[mask].sum())
        k = int(mask.sum()) - m
        if m == 0 or k == 0:
            continue
        ranks = sp_stats.rankdata(scores[mask])
        u[s] = ranks[labels[mask]].sum() - m * (m + 1) / 2
        w[s] = m * k
    return ids, u, w


def topology_bootstrap(frame: pd.DataFrame, terms, statistic, n: int = 2000, seed: int = 0):
    topo_of = frame.drop_duplicates("query").set_index("query")["topology"]
    ids = terms[0]
    topo = topo_of.loc[ids].to_numpy()
    unique = np.unique(topo)
    members = {t: np.flatnonzero(topo == t) for t in unique}
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n):
        pick = np.concatenate([members[t] for t in rng.choice(unique, len(unique))])
        values.append(statistic(pick))
    return np.percentile(values, [2.5, 97.5])


def fit_score(train: pd.DataFrame, test: pd.DataFrame, features: list[str]):
    w = 1.0 / train.groupby("query")["query"].transform("size").to_numpy()
    scaler = StandardScaler().fit(train[features])
    model = LogisticRegression(max_iter=1000)
    model.fit(scaler.transform(train[features]), train["homologous"], sample_weight=w)
    return model.decision_function(scaler.transform(test[features])), model

OUT = Path(sys.argv[1])
PAIRS_PATH = Path(sys.argv[2])
ECOD_PATH = Path(sys.argv[3])
OUT.mkdir(parents=True, exist_ok=True)

STORE = REPO / "data/embeddings/cath-ted-s20-remote-v2-concat"
CATH_ONLY_HEAD = Path(f"{SAN_PLM}/outputs/cath_s20_remote_v2/cath_only/seed_40/checkpoints/projection_head.pt")
FULL_HEAD = REPO / "checkpoints/production/aa3di_s20_seed40_head.pt"
S20_DIR = Path(f"{SAN_PLM}/outputs/cath_s20_remote_v2/table1_preds")

print("Loading embedding store index...", flush=True)
ids = [line.strip().split()[0] for line in open(STORE / "ids.txt")]
id2row = {d: i for i, d in enumerate(ids)}
emb_mmap = np.load(STORE / "embeddings.npy", mmap_mode="r")
labels_arr = np.load(STORE / "labels.npy", mmap_mode="r")
meta = json.load(open(STORE / "metadata.json"))
idx_to_label = {int(k): v for k, v in meta["idx_to_label"].items()}
label_to_idx = {v: k for k, v in idx_to_label.items()}
print(f"Store: {len(ids):,} rows, shape={emb_mmap.shape}, dtype={emb_mmap.dtype}", flush=True)

# ================= PART A: CATH-ONLY WITHIN-FOLD AUC =================
print("\n=== PART A: CATH-only within-fold homologue vs analogue AUC ===", flush=True)
p = pd.read_csv(PAIRS_PATH, sep="\t")
doms = sorted(set(p["query"]) | set(p["reference"]))
missing = [d for d in doms if d not in id2row]
print(f"Unique CATH domains in a1_pairs: {len(doms):,} (missing from store: {len(missing)})", flush=True)
dom_present = [d for d in doms if d in id2row]
rows_idx = np.array([id2row[d] for d in dom_present], dtype=np.int64)
X_raw = np.asarray(emb_mmap[rows_idx], dtype=np.float32)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
def project(head_path: Path, X: np.ndarray, bs: int = 4096) -> np.ndarray:
    head = ProjectionHead.load(head_path, map_location=device).to(device)
    head.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            t = torch.from_numpy(X[i:i+bs]).to(device)
            outs.append(head(t).cpu().numpy())
    return np.concatenate(outs, axis=0)

Z_co = project(CATH_ONLY_HEAD, X_raw)
Z_full = project(FULL_HEAD, X_raw)
dom2i = {d: i for i, d in enumerate(dom_present)}

p = p[p["query"].isin(dom2i) & p["reference"].isin(dom2i)].copy()
qi = p["query"].map(dom2i).to_numpy()
ri = p["reference"].map(dom2i).to_numpy()
p["d_cath_only"] = 1.0 - np.einsum("ij,ij->i", Z_co[qi], Z_co[ri])
p["d_full_check"] = 1.0 - np.einsum("ij,ij->i", Z_full[qi], Z_full[ri])
max_diff = float(np.abs(p["d_full_check"] - p["d_trained"]).max())
print(f"Sanity check |d_full_check - d_trained| max = {max_diff:.6f}", flush=True)
p["min_tm"] = np.minimum(p["qtm"], p["ttm"])
p["cov_min"] = np.minimum(p["qcov"], p["tcov"])

# Map ECOD
e = pd.read_csv(ECOD_PATH, sep="\t", header=None, names=["dom", "sf", "uid", "h", "cover"])
e = e.sort_values("cover", ascending=False).drop_duplicates("dom")
H_map = dict(zip(e.dom, e.h.astype(str)))
qh, rh = p["query"].map(H_map), p["reference"].map(H_map)
X_grp = lambda s: s.str.split(".").str[0]
p["ecod"] = np.select([qh.isna() | rh.isna(), qh == rh, X_grp(qh) == X_grp(rh)], ["unmapped", "same_H", "diff_H_same_X"], "diff_X")

def eval_auc(df: pd.DataFrame, label: str) -> dict:
    both = df.groupby("query")["homologous"].agg(lambda h: 0 < h.sum() < len(h))
    t = df[df["query"].map(both)]
    if len(t) == 0:
        return {"subset": label, "queries": 0}
    out = {
        "subset": label,
        "queries": int(t["query"].nunique()),
        "homologue_pairs": int(t.homologous.sum()),
        "analogue_pairs": int((t.homologous == 0).sum()),
        "zero_bits_frac": round(float((t.bits <= 0).mean()), 4),
    }
    for name, score in (
        ("contrasted_full", -t.d_trained.to_numpy()),
        ("contrasted_cath_only", -t.d_cath_only.to_numpy()),
        ("foldseek_bits", t.log_bits.fillna(-1).to_numpy()),
        ("prostt5_frozen", -t.d_frozen.to_numpy()),
        ("max_tm", t.max_tm.to_numpy()),
    ):
        terms = auc_terms(t, score)
        v = float(terms[1].sum() / terms[2].sum())
        lo, hi = topology_bootstrap(t, terms, lambda k, terms=terms: terms[1][k].sum() / terms[2][k].sum())
        out[name] = round(v, 3)
        out[name + "_ci"] = f"[{lo:.3f}, {hi:.3f}]"
    return out

test = p[p.split == "test"].copy()
val = p[p.split == "val"].copy()

# 1) TM bands (including 0.40-0.50!)
band_rows = []
for lo, hi, lbl in [
    (0.40, 0.50, "TM 0.40-0.50"),
    (0.50, 0.55, "TM 0.50-0.55"),
    (0.55, 0.60, "TM 0.55-0.60"),
    (0.50, 0.60, "TM 0.50-0.60 (headline)"),
    (0.60, 0.65, "TM 0.60-0.65"),
    (0.65, 0.70, "TM 0.65-0.70"),
    (0.70, 1.01, "TM >=0.70"),
    (0.50, 1.01, "TM >=0.50 (all)"),
]:
    band_rows.append(eval_auc(test[(test.max_tm >= lo) & (test.max_tm < hi)], lbl))
df_bands = pd.DataFrame(band_rows)
print("\n--- Within-fold AUC by TM band ---", flush=True)
print(df_bands[["subset", "queries", "homologue_pairs", "analogue_pairs", "contrasted_full", "contrasted_cath_only", "foldseek_bits", "prostt5_frozen", "max_tm", "zero_bits_frac"]].to_string(index=False), flush=True)
df_bands.to_csv(OUT / "auc_tm_bands_with_cathonly.tsv", sep="\t", index=False)

# 2) ECOD strata + robustness controls on TM 0.50-0.60
p56 = test[(test.max_tm >= 0.50) & (test.max_tm < 0.60)].copy()
hom56 = p56[p56.homologous == 1]
ecod_rows = [eval_auc(p56, "TM 0.5-0.6: all")]
for s in ("same_H", "diff_H_same_X", "diff_X"):
    ecod_rows.append(eval_auc(pd.concat([hom56, p56[(p56.homologous == 0) & (p56.ecod == s)]]), f"TM 0.5-0.6: analogues {s}"))
ecod_rows.append(eval_auc(pd.concat([hom56, p56[(p56.homologous == 0) & (p56.ecod.isin(["diff_H_same_X", "diff_X"]))]]), "TM 0.5-0.6: analogues diff_H"))
# Robustness filters on TM 0.5-0.6 (all and diff_X)
ecod_rows.append(eval_auc(p56[p56.bits > 0], "TM 0.5-0.6: aligned only (bits>0)"))
ecod_rows.append(eval_auc(p56[p56.cov_min >= 0.6], "TM 0.5-0.6: cov_min>=0.6"))
ecod_rows.append(eval_auc(test[test.min_tm >= 0.5], "min(qTM,tTM)>=0.5 (all)"))
p56_dx = pd.concat([hom56, p56[(p56.homologous == 0) & (p56.ecod == "diff_X")]])
ecod_rows.append(eval_auc(p56_dx[p56_dx.bits > 0], "TM 0.5-0.6 diff_X: aligned only"))
ecod_rows.append(eval_auc(p56_dx[p56_dx.cov_min >= 0.6], "TM 0.5-0.6 diff_X: cov_min>=0.6"))

df_ecod = pd.DataFrame(ecod_rows)
print("\n--- Within-fold AUC by ECOD strata & controls ---", flush=True)
print(df_ecod[["subset", "queries", "contrasted_full", "contrasted_full_ci", "contrasted_cath_only", "contrasted_cath_only_ci", "foldseek_bits", "prostt5_frozen", "max_tm"]].to_string(index=False), flush=True)
df_ecod.to_csv(OUT / "auc_ecod_and_controls_with_cathonly.tsv", sep="\t", index=False)

# 3) Logistic regression increment (val -> test)
STRUCT = ["qtm", "ttm", "cov_min", "log_bits"]
logit_res = {}
for name, feats in [
    ("structure", STRUCT),
    ("structure + frozen", [*STRUCT, "d_frozen"]),
    ("structure + cath_only", [*STRUCT, "d_cath_only"]),
    ("structure + full", [*STRUCT, "d_trained"]),
]:
    sc, _ = fit_score(val, test, feats)
    terms = auc_terms(test, sc)
    v = float(terms[1].sum() / terms[2].sum())
    lo, hi = topology_bootstrap(test, terms, lambda k, terms=terms: terms[1][k].sum() / terms[2][k].sum())
    logit_res[name] = {"auc": round(v, 4), "ci": [round(float(lo), 4), round(float(hi), 4)]}
print("\n--- Logistic regression (val->test) ---", flush=True)
print(json.dumps(logit_res, indent=1), flush=True)

# ================= PART B: TED GOLD QUARTILE PARITY & STRUCTURAL PROXIMITY AUDIT =================
print("\n=== PART B: S20 TED-Gold training counts & frozen-3Di structural proximity ===", flush=True)
# Identify CATH vs TED rows in training store
is_ted = np.array([d.startswith("AF-") for d in ids], dtype=bool)
print(f"Store breakdown: TED={int(is_ted.sum()):,}, CATH={int((~is_ted).sum()):,}", flush=True)

# Load S20 test predictions (CATH+TED seed 40, CATH-only seed 40, Foldseek sensitive, CATHe2)
def load_pred(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t")
    if "query_id" in df.columns:
        df = df.rename(columns={"query_id": "query"})
    return df

p_full = load_pred(S20_DIR / "S20_concat/contrasted_results.tsv")
p_full41 = load_pred(S20_DIR / "S20_concat_seed41/contrasted_results.tsv")
p_full42 = load_pred(S20_DIR / "S20_concat_seed42/contrasted_results.tsv")
p_co = load_pred(S20_DIR / "S20_cath_only/contrasted_results.tsv")
p_cathe = load_pred(S20_DIR / "S20_cathe2_concat/contrasted_results.tsv")
p_froz = load_pred(S20_DIR / "S20_frozen_concat/contrasted_results.tsv")

test_df = p_full[["query", "true_sf", "predicted_sf", "distance"]].rename(columns={"predicted_sf": "pred_full", "distance": "d_full"})
test_df = test_df.merge(p_co[["query", "predicted_sf", "distance"]].rename(columns={"predicted_sf": "pred_co", "distance": "d_co"}), on="query")
test_df = test_df.merge(p_cathe[["query", "predicted_sf"]].rename(columns={"predicted_sf": "pred_cathe"}), on="query")
test_df = test_df.merge(p_froz[["query", "predicted_sf"]].rename(columns={"predicted_sf": "pred_froz"}), on="query")
test_df["ok_full40"] = test_df.pred_full == test_df.true_sf
test_df["ok_full41"] = p_full41.set_index("query").loc[test_df["query"], "predicted_sf"].values == test_df.true_sf.values
test_df["ok_full42"] = p_full42.set_index("query").loc[test_df["query"], "predicted_sf"].values == test_df.true_sf.values
test_df["ok_full"] = (test_df["ok_full40"].astype(float) + test_df["ok_full41"].astype(float) + test_df["ok_full42"].astype(float)) / 3.0
test_df["ok_co"] = (test_df.pred_co == test_df.true_sf).astype(float)
test_df["ok_cathe"] = (test_df.pred_cathe == test_df.true_sf).astype(float)
test_df["ok_froz"] = (test_df.pred_froz == test_df.true_sf).astype(float)

# Exclude val/test IDs from store when counting training domains
val_co = load_pred(S20_DIR / "S20_cath_only/val_contrasted_results.tsv")
held_ids = set(test_df["query"]) | set(val_co["query"])
is_held = np.array([d in held_ids for d in ids], dtype=bool)
is_train_cath = (~is_ted) & (~is_held)
is_train_ted = is_ted & (~is_held)

# Count training CATH and TED domains per superfamily label index
n_labels = max(idx_to_label) + 1
cath_counts = np.bincount(labels_arr[is_train_cath], minlength=n_labels)
ted_counts = np.bincount(labels_arr[is_train_ted], minlength=n_labels)

test_df["label_idx"] = test_df["true_sf"].map(label_to_idx)
test_df["n_cath_train"] = test_df["label_idx"].map(lambda i: int(cath_counts[i]))
test_df["n_ted_train"] = test_df["label_idx"].map(lambda i: int(ted_counts[i]))

# CATH training size quartiles (exact manuscript boundaries: 1-6, 7-15, 16-42, 43-2874)
test_df["cath_quartile"] = pd.cut(test_df["n_cath_train"], [0, 6, 15, 42, 100000], labels=["1-6", "7-15", "16-42", "43-2874"])
q_tab = test_df.groupby("cath_quartile", observed=True).agg(
    n=("query", "size"),
    acc_frozen=("ok_froz", "mean"),
    acc_cathe2=("ok_cathe", "mean"),
    acc_cath_only=("ok_co", "mean"),
    acc_full=("ok_full", "mean"),
    ted_zero_frac=("n_ted_train", lambda s: (s == 0).mean()),
    ted_median=("n_ted_train", "median"),
    ted_p25=("n_ted_train", lambda s: np.percentile(s, 25)),
    ted_p75=("n_ted_train", lambda s: np.percentile(s, 75)),
    ted_mean=("n_ted_train", "mean"),
)
print("\n--- S20 Accuracy and TED Gold training counts by CATH training-size quartile ---", flush=True)
print(q_tab.round(3).to_string(), flush=True)
q_tab.to_csv(OUT / "s20_quartile_ted_counts.tsv", sep="\t")

# Stratify by TED training count bins
test_df["ted_bin"] = pd.cut(test_df["n_ted_train"], [-1, 0, 10, 100, 1000, 10**9], labels=["0", "1-10", "11-100", "101-1000", ">1000"])
t_tab = test_df.groupby("ted_bin", observed=True).agg(
    n=("query", "size"),
    acc_cath_only=("ok_co", "mean"),
    acc_full=("ok_full", "mean"),
    gain_pp=("ok_full", lambda s: 0.0),
    med_cath=("n_cath_train", "median"),
)
t_tab["gain_pp"] = 100 * (t_tab["acc_full"] - t_tab["acc_cath_only"])
print("\n--- S20 Accuracy by TED Gold training count bin ---", flush=True)
print(t_tab.round(3).to_string(), flush=True)
t_tab.to_csv(OUT / "s20_by_ted_count_bin.tsv", sep="\t")

# Compute exact nearest same-superfamily frozen ProstT5-3Di (and AA) cosine similarity in CATH train vs TED Gold train
# Done in ONE sequential pass over emb_mmap (batched by label_idx) to avoid repeated SAN random reads.
print("Computing exact max frozen-3Di and frozen-AA cosine similarity to same-SF CATH & TED Gold training domains...", flush=True)
n_q = len(test_df)
q_rows = np.array([id2row[q] for q in test_df["query"]], dtype=np.int64)
q_emb = np.asarray(emb_mmap[q_rows], dtype=np.float32)
q_aa = q_emb[:, :1024]
q_aa = q_aa / (np.linalg.norm(q_aa, axis=1, keepdims=True) + 1e-12)
q_3di = q_emb[:, 1024:]
q_3di = q_3di / (np.linalg.norm(q_3di, axis=1, keepdims=True) + 1e-12)
q_labs = test_df["label_idx"].to_numpy(dtype=np.int64)

lab_to_qidx: dict[int, np.ndarray] = {}
for lab in np.unique(q_labs):
    lab_to_qidx[int(lab)] = np.flatnonzero(q_labs == lab)
test_label_set = set(lab_to_qidx.keys())
in_test_sf = np.isin(labels_arr, list(test_label_set))
print(f"Unique test SFs: {len(test_label_set)}, matching train rows: CATH={int((in_test_sf & is_train_cath).sum()):,}, TED={int((in_test_sf & is_train_ted).sum()):,}", flush=True)

max_3di_cath = np.full(n_q, np.nan, dtype=np.float32)
max_3di_ted = np.full(n_q, np.nan, dtype=np.float32)
max_aa_cath = np.full(n_q, np.nan, dtype=np.float32)
max_aa_ted = np.full(n_q, np.nan, dtype=np.float32)

def update_max(arr: np.ndarray, qidx: np.ndarray, vals: np.ndarray):
    cur = arr[qidx]
    arr[qidx] = np.where(np.isnan(cur), vals, np.maximum(cur, vals))

# Stream sequentially in large contiguous chunks over the store (pure sequential I/O!)
CHUNK = 131072
N_store = len(labels_arr)
for start in range(0, N_store, CHUNK):
    end = min(start + CHUNK, N_store)
    mask = in_test_sf[start:end] & (~is_held[start:end])
    rel = np.flatnonzero(mask)
    if len(rel) == 0:
        continue
    # Load contiguous block or only needed rows (contiguous slice if dense enough)
    if len(rel) > 0.15 * (end - start):
        blk = np.asarray(emb_mmap[start:end], dtype=np.float32)[rel]
    else:
        blk = np.asarray(emb_mmap[start + rel], dtype=np.float32)
    labs_blk = labels_arr[start + rel]
    ted_blk = is_ted[start + rel]
    aa_blk = blk[:, :1024]
    aa_blk /= (np.linalg.norm(aa_blk, axis=1, keepdims=True) + 1e-12)
    di_blk = blk[:, 1024:]
    di_blk /= (np.linalg.norm(di_blk, axis=1, keepdims=True) + 1e-12)
    for lab in np.unique(labs_blk):
        qidx = lab_to_qidx[int(lab)]
        lm = labs_blk == lab
        c_m = lm & (~ted_blk)
        if np.any(c_m):
            update_max(max_aa_cath, qidx, (aa_blk[c_m] @ q_aa[qidx].T).max(axis=0))
            update_max(max_3di_cath, qidx, (di_blk[c_m] @ q_3di[qidx].T).max(axis=0))
        t_m = lm & ted_blk
        if np.any(t_m):
            update_max(max_aa_ted, qidx, (aa_blk[t_m] @ q_aa[qidx].T).max(axis=0))
            update_max(max_3di_ted, qidx, (di_blk[t_m] @ q_3di[qidx].T).max(axis=0))
    if (start // CHUNK) % 20 == 0 or end == N_store:
        print(f"  prox stream {end:,}/{N_store:,} ({100*end/N_store:.1f}%)", flush=True)

test_df["max_3di_cath"] = max_3di_cath
test_df["max_3di_ted"] = max_3di_ted
test_df["max_aa_cath"] = max_aa_cath
test_df["max_aa_ted"] = max_aa_ted
test_df["ted_closer_3di"] = test_df["max_3di_ted"] > test_df["max_3di_cath"]
test_df["ted_3di_excess"] = test_df["max_3di_ted"] - test_df["max_3di_cath"]
test_df.to_csv(OUT / "s20_per_query_ted_proximity.tsv", sep="\t", index=False)

# Stratify accuracy by whether TED Gold has a closer frozen-3Di neighbor than CATH, and by max_3di_ted bins
prox_groups = []
for lbl, sub in [
    ("All S20 test (n=1,028)", test_df),
    ("No TED Gold in SF (n_ted=0)", test_df[test_df.n_ted_train == 0]),
    ("TED Gold present, NOT closer in 3Di than CATH", test_df[(test_df.n_ted_train > 0) & (~test_df.ted_closer_3di)]),
    ("TED Gold closer in 3Di than CATH (all)", test_df[(test_df.n_ted_train > 0) & (test_df.ted_closer_3di)]),
    ("max_3di_ted < 0.85 (or no TED)", test_df[(test_df.n_ted_train == 0) | (test_df.max_3di_ted < 0.85)]),
    ("max_3di_ted 0.85-0.92", test_df[(test_df.max_3di_ted >= 0.85) & (test_df.max_3di_ted < 0.92)]),
    ("max_3di_ted >= 0.92 (very close 3Di neighbor)", test_df[test_df.max_3di_ted >= 0.92]),
    ("Fixed by TED (seed40: co wrong -> full right)", test_df[(test_df.ok_co == 0) & (test_df.ok_full40)]),
    ("Broken by TED (seed40: co right -> full wrong)", test_df[(test_df.ok_co == 1) & (~test_df.ok_full40)]),
]:
    prox_groups.append({
        "stratum": lbl,
        "n": int(len(sub)),
        "acc_cath_only": round(float(sub.ok_co.mean()), 4) if len(sub) else np.nan,
        "acc_full": round(float(sub.ok_full.mean()), 4) if len(sub) else np.nan,
        "gain_pp": round(float(100 * (sub.ok_full.mean() - sub.ok_co.mean())), 2) if len(sub) else np.nan,
        "med_3di_cath": round(float(sub.max_3di_cath.median()), 4) if len(sub) else np.nan,
        "med_3di_ted": round(float(sub.max_3di_ted.median()), 4) if sub.max_3di_ted.notna().any() else np.nan,
        "med_aa_ted": round(float(sub.max_aa_ted.median()), 4) if sub.max_aa_ted.notna().any() else np.nan,
    })
df_prox = pd.DataFrame(prox_groups)
print("\n--- S20 Accuracy stratified by frozen-3Di proximity to TED Gold training ---", flush=True)
print(df_prox.to_string(index=False), flush=True)
df_prox.to_csv(OUT / "s20_ted_proximity_strata.tsv", sep="\t", index=False)

summary = {
    "max_d_full_diff": max_diff,
    "logit_val_to_test": logit_res,
    "auc_bands": band_rows,
    "auc_ecod_controls": ecod_rows,
    "quartile_ted_counts": q_tab.round(4).to_dict(orient="index"),
    "ted_count_bins": t_tab.round(4).to_dict(orient="index"),
    "ted_proximity_strata": prox_groups,
}
json.dump(summary, open(OUT / "summary.json", "w"), indent=1, default=float)
print("\nSaved summary.json", flush=True)
