"""v11 section 5 (PRESPEC_novel_utility.md, Amendment 1): conservation, 3D clustering and candidate sites for each task of conservation_prep.py.

Per task: star alignment of the group's (or cluster's) S50 representatives on the anchor with step3_star_msa.align_domain (Foldseek 3Di+AA,
exhaustive, unchanged), hits with E <= 1e-6 and query coverage >= 0.5, ScoreCons (valdar01) and DOPS, gates (>= 20 aligned, mean gap <= 0.5,
DOPS > 70, anchor mean pLDDT >= 70; testable: >= 10 residues with ScoreCons >= 0.7), the burial-quintile permutation test of 3D clustering
(10,000 draws, separation >= 5; functions copied verbatim from ws_c_novelty_audit/c7_novel_conservation_3d.py), and the candidate site:
the largest connected patch of conserved residues (Calpha-Calpha <= 8 A) with >= 3 residues in the two least-buried quintiles
(the BH significance requirement is applied afterwards, over testable tasks, in conservation_summary.py).
Validation tasks also get the per-domain AUROC of ScoreCons for annotated site residues, whether the patch holds a site residue, and the
probability that a burial-matched random residue set of the patch's size holds one (10,000 draws).
Writes WORK/v11/conservation/results/<task>.json and scores/<task>.npy. Resumable. Usage: conservation_run.py CONFIG [NPROC]
"""
import argparse
import json
import os
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "v11_lib"))
import scorecons  # noqa: E402  (analysis/novel_clusters/disease_sites/scorecons.py, unchanged)
import step3_star_msa as s3  # noqa: E402  (unchanged)

CFG = json.load(open(sys.argv[1])); P, T = CFG["paths"], CFG["tools"]
NPROC = int(sys.argv[2]) if len(sys.argv) > 2 else 48
O = Path(P["work"]) / "v11" / "conservation"; (O / "results").mkdir(exist_ok=True); (O / "scores").mkdir(exist_ok=True)
os.environ["PATH"] = f"{Path(T['foldseek']).parent}:{Path(T['mmseqs']).parent}:" + os.environ["PATH"]
E_CUTOFF, MIN_QCOV, MIN_ALIGNED, MAX_GAP, CONSERVED = 1e-6, 0.5, 20, 0.5, 0.7
MIN_CONSERVED_TESTABLE, MIN_CONSERVED_3D, MIN_SEPARATION, BURIAL_RADIUS = 10, 5, 5, 10.0
PERMUTATIONS, SEED, PATCH_DIST, PATCH_MIN_SURFACE, MIN_PLDDT = 10_000, 20261029, 8.0, 3, 70.0


# ---- verbatim from analysis/natcomms_figures/ws_c_novelty_audit/c7_novel_conservation_3d.py
def burial_quintiles(coords: np.ndarray, radius: float = BURIAL_RADIUS) -> np.ndarray:
    diff = coords[:, None, :] - coords[None, :, :]
    dist = np.linalg.norm(diff, axis=-1)
    np.fill_diagonal(dist, np.inf)
    counts = (dist <= radius).sum(axis=1).astype(float)
    edges = np.quantile(counts, [0.2, 0.4, 0.6, 0.8])
    return np.digitize(counts, edges, right=True)


def nearest_mean(dist, idx, allowed):
    sub = dist[np.ix_(idx, idx)].copy()
    sub[~allowed[np.ix_(idx, idx)]] = np.inf
    nearest = sub.min(axis=1)
    finite = np.isfinite(nearest)
    return float(nearest[finite].mean()) if finite.any() else float("nan")


def spatial_z(coords, scores, separation, seed=SEED):
    flag = scores >= CONSERVED
    if int(flag.sum()) < MIN_CONSERVED_3D:
        return None
    n_res = len(scores)
    pos = np.arange(n_res)
    bins = burial_quintiles(coords)
    dist = np.linalg.norm(coords[:, None, :] - coords[None, :, :], axis=-1)
    allowed = np.abs(pos[:, None] - pos[None, :]) >= separation
    np.fill_diagonal(allowed, False)
    observed = nearest_mean(dist, np.flatnonzero(flag), allowed)
    if not np.isfinite(observed):
        return None
    pools = [(np.flatnonzero(bins == b), int((flag & (bins == b)).sum())) for b in np.unique(bins)]
    rng = np.random.default_rng(seed)
    null = np.empty(PERMUTATIONS)
    for i in range(PERMUTATIONS):
        idx = np.concatenate([rng.choice(pool, k, replace=False) for pool, k in pools if k])
        null[i] = nearest_mean(dist, idx, allowed)
    null = null[np.isfinite(null)]
    if len(null) < PERMUTATIONS // 2 or null.std() == 0:
        return None
    return {"n_conserved": int(flag.sum()), "observed": float(observed), "null_mean": float(null.mean()),
            "z": float((observed - null.mean()) / null.std()), "p_clustered": float((1 + (null <= observed).sum()) / (1 + len(null)))}
# ---- end verbatim


def ca_from_pdb(path):
    xyz, seen = [], set()
    for l in open(path):
        if l.startswith("ATOM") and l[12:16].strip() == "CA":
            k = (l[21], l[22:27])
            if k not in seen:
                seen.add(k); xyz.append([float(l[30:38]), float(l[38:46]), float(l[46:54])])
    return np.array(xyz, np.float32)


def largest_patch(coords, flag):
    idx = np.flatnonzero(flag)
    if not len(idx):
        return np.array([], int)
    d = np.linalg.norm(coords[idx][:, None] - coords[idx][None], axis=-1) <= PATCH_DIST
    lab, comp = -np.ones(len(idx), int), 0
    for s in range(len(idx)):
        if lab[s] >= 0:
            continue
        stack = [s]; lab[s] = comp
        while stack:
            v = stack.pop()
            for w in np.flatnonzero(d[v] & (lab < 0)):
                lab[w] = comp; stack.append(w)
        comp += 1
    best = np.bincount(lab).argmax()
    return idx[lab == best]


def auroc(pos, neg):
    if not len(pos) or not len(neg):
        return float("nan")
    allv = np.concatenate([pos, neg]); r = pd.Series(allv).rank().to_numpy()
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def read_fa(path):
    ids, seqs = [], []
    for l in open(path):
        l = l.rstrip("\n")
        if l.startswith(">"):
            ids.append(l[1:]); seqs.append("")
        elif ids:
            seqs[-1] += l
    return ids, seqs


def one(t: dict) -> None:
    out = O / "results" / f"{t['task']}.json"
    if out.exists():
        return
    res = {k: t[k] for k in ("task", "set", "group", "cluster", "anchor")}
    try:
        ia, sa = read_fa(O / "seqs" / f"{t['task']}.aa.fasta"); idd, sd = read_fa(O / "seqs" / f"{t['task']}.3di.fasta")
        assert ia[0] == t["anchor"] and idd[0] == t["anchor"]
        aa, di = dict(zip(ia, sa)), dict(zip(idd, sd))
        anchor_aa = aa[t["anchor"]]
        if t["set"] == "novel":
            f = O / "anchors_ca" / f"{t['task']}.npy"; coords = np.load(f) if f.exists() else None
        else:
            f = O / "val_pdb" / f"{t['anchor']}.pdb"
            if not f.exists():
                return                      # structure not fetched yet (TED API / AFDB off robin); retried on the next launch
            coords = ca_from_pdb(f)
        if coords is None or len(coords) != len(anchor_aa):
            res["status"] = "no_structure"; json.dump(res, open(out, "w")); return
        reps = [k for k in ia[1:] if k in di]
        with tempfile.TemporaryDirectory(dir=os.environ.get("V11_TMP")) as tmp:
            args = argparse.Namespace(max_reps=1500, min_qcov=MIN_QCOV, evalue="1e6", threads="1", seed=0)
            _, rows_all, best = s3.align_domain(t["anchor"], anchor_aa, di[t["anchor"]], {k: aa[k] for k in reps}, {k: di[k] for k in reps},
                                                Path(tmp), args)
        keep = {k for k, h in best.items() if float(h["evalue"]) <= E_CUTOFF}
        rows = {k: v for k, v in rows_all.items() if k in keep}
        res.update(n_members=len(reps), n_aligned=len(rows))
        if not rows:
            res.update(status="no_alignment", eligible=False, testable=False); json.dump(res, open(out, "w")); return
        msa = [anchor_aa, *[rows[k] for k in sorted(rows)]]
        arr = np.array([list(s) for s in msa[1:]]); mean_gap = float((arr == "-").mean())
        try:
            scores, dops = scorecons.score_alignment(msa)
        except ValueError:
            scores, dops = np.array([]), float("nan")
        scores = np.asarray(scores, float); n_cons = int((scores >= CONSERVED).sum()) if len(scores) else 0
        elig = len(rows) >= MIN_ALIGNED and mean_gap <= MAX_GAP and dops > 70.0 and float(t["anchor_plddt"]) >= MIN_PLDDT
        res.update(mean_gap=round(mean_gap, 4), dops=float(dops), n_conserved=n_cons, length=len(anchor_aa), eligible=bool(elig),
                   testable=bool(elig and n_cons >= MIN_CONSERVED_TESTABLE), status="ok")
        if len(scores):
            np.save(O / "scores" / f"{t['task']}.npy", scores.astype(np.float32))
        bins = burial_quintiles(coords)
        if res["testable"]:
            sz = spatial_z(coords, scores, MIN_SEPARATION)
            res.update(sz or {})
            patch = largest_patch(coords, scores >= CONSERVED)
            surf = int((bins[patch] <= 1).sum())
            res.update(patch_size=int(len(patch)), patch_surface=surf, patch_ok=bool(surf >= PATCH_MIN_SURFACE), patch=patch.tolist())
        if t["set"] == "validation" and len(scores):
            site = np.array(sorted(set(int(i) for i in t["site_idx"] if 0 <= int(i) < len(scores))), int)
            mask = np.zeros(len(scores), bool); mask[site] = True
            res.update(n_sites=int(mask.sum()), auroc=auroc(scores[mask], scores[~mask]))
            if res.get("testable") and len(site):
                patch = np.array(res["patch"], int)
                res["patch_hit"] = bool(mask[patch].any()) if len(patch) else False
                if len(patch):
                    rng = np.random.default_rng(SEED); comp = np.bincount(bins[patch], minlength=5); hits = 0
                    pools = [np.flatnonzero(bins == b) for b in range(5)]
                    for _ in range(PERMUTATIONS):
                        idx = np.concatenate([rng.choice(pools[b], min(comp[b], len(pools[b])), replace=False) for b in range(5) if comp[b]])
                        hits += bool(mask[idx].any())
                    res["random_patch_hit_p"] = hits / PERMUTATIONS
    except Exception as e:  # recorded, not fatal: the hourly check reviews failures
        res.update(status="error", error=f"{type(e).__name__}: {e}"[:500])
    json.dump(res, open(out, "w"))


if __name__ == "__main__":
    tb = pd.read_parquet(O / "tasks.parquet")
    order = tb.sort_values("set", ascending=False)        # validation first
    todo = [r._asdict() for r in order.itertuples(index=False) if not (O / "results" / f"{r.task}.json").exists()]
    if os.environ.get("V11_LIMIT"):                       # smoke test: first N validation + first N novel tasks
        n = int(os.environ["V11_LIMIT"]); todo = [x for x in todo if x["set"] == "validation"][:n] + [x for x in todo if x["set"] == "novel"][:n]
    print(f"[v11cr] {len(todo):,} tasks to run on {NPROC} processes", flush=True)
    with ProcessPoolExecutor(NPROC) as ex:
        for i, _ in enumerate(ex.map(one, todo, chunksize=4)):
            if i % 1000 == 0:
                print(f"[v11cr] {i:,} of {len(todo):,}", flush=True)
    print("[v11cr] DONE", flush=True)
