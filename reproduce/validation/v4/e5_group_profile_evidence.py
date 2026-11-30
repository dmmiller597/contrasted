"""E5: independent sequence-profile (HH-suite) evidence for ContrasTED groups of novel-fold units.

Stages (all idempotent, cached in --work):
  profiles : one MSA/a3m per unit from its S50 member sequences (MAFFT, representative first),
             plus the split-half profiles for the positive control
  pairs    : define pair classes (within, control_near, control_random, fresh nulls, pseudo-group
             null, split-half sanity pairs)
  tmalign  : exact structural alignment of the fresh null pairs
  hhalign  : hhalign both directions for every unique pair, keep the higher probability
  mmseqs   : iterative profile search (representative vs all S50 sequences), optional cross-check
  stats    : tables, bootstrap CIs, group-level support, RESULTS inputs

Run from the repo root: uv run --frozen --no-sync python -m analysis.natcomms_v4.e5_group_profile_evidence all --primary-only --work WORKDIR
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import re
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/natcomms_v4/e5_group_profile_evidence"
V2 = ROOT / "outputs/natcomms_v2"
GROUPS = V2 / "novel_groups/groups_tau0.25.tsv"
PAIRS = V2 / "novel_groups/group_pairs.tsv"
S50_FA = V2 / "fig5/conservation/s50_aa.fasta"
S50_MAP = V2 / "fig5/annotation/s50_targets.tsv"
REPS_FA = V2 / "novel_groups/reps/aa.fa"
REPS_PDB = REPS_FA.parent / "pdb"

SEED = 0
N_NULL = 2000
N_SANITY = 100
N_PSEUDO_REPS = 50
SANITY_DEPTHS = (1, 2, 4)
BOOT = 10000
THREADS = os.cpu_count() or 8
HHALIGN_ARGS = ["-ssm", "0", "-p", "0", "-E", "1e9", "-v", "1"]
ENV = {**os.environ, "OMP_NUM_THREADS": "1"}


# ---------------------------------------------------------------- io helpers
def read_fasta(path: Path) -> dict[str, str]:
    seqs: dict[str, list[str]] = {}
    name = None
    for line in open(path):
        line = line.strip()
        if line.startswith(">"):
            name = line[1:].split()[0]
            seqs[name] = []
        elif name is not None:
            seqs[name].append(line)
    return {k: "".join(v) for k, v in seqs.items()}


def depth_bin(n: int) -> str:
    return "1" if n == 1 else "2-4" if n <= 4 else "5-19" if n <= 19 else "20+"


def run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, env=ENV, **kw)


def pmap(fn, items, threads=THREADS):
    with ThreadPoolExecutor(threads) as ex:
        return list(ex.map(fn, items))


class Data:
    def __init__(self, work: Path):
        self.work = work
        self.groups = pd.read_csv(GROUPS, sep="\t")
        self.s50map = pd.read_csv(S50_MAP, sep="\t")
        self.unit_seqs = self.s50map.groupby("unit")["s50_rep"].apply(list).to_dict()
        self.depth = {u: len(v) for u, v in self.unit_seqs.items()}
        self.group_of = dict(zip(self.groups.unit, self.groups.group))
        gsz = self.groups.groupby("group").size()
        self.multi_groups = sorted(gsz[gsz >= 2].index)
        self.units = list(self.groups.unit)
        self._seqs = None

    @property
    def seqs(self):
        if self._seqs is None:
            self._seqs = read_fasta(S50_FA)
        return self._seqs


# ---------------------------------------------------------------- profiles
def build_profile(args) -> dict:
    """seq_ids: list of sequence ids (first = centre), pid: profile id."""
    pid, seq_ids, seqs, pdir = args
    fa, aln, a3m = pdir / f"{pid}.fa", pdir / f"{pid}.aln", pdir / f"{pid}.a3m"
    if not a3m.exists():
        if len(seq_ids) == 1:
            a3m.write_text(f">{seq_ids[0]}\n{seqs[seq_ids[0]]}\n")
        else:
            with open(fa, "w") as f:
                for s in seq_ids:
                    f.write(f">{s}\n{seqs[s]}\n")
            r = run(["mafft", "--auto", "--thread", "1", "--quiet", str(fa)])
            if r.returncode != 0 or not r.stdout.startswith(">"):
                raise RuntimeError(f"mafft failed for {pid}: {r.stderr[:300]}")
            aln.write_text(r.stdout)
            r = run(["reformat.pl", "fas", "a3m", str(aln), str(a3m), "-M", "first"])
            if not a3m.exists():
                raise RuntimeError(f"reformat failed for {pid}: {r.stderr[:300]}")
            fa.unlink()
    hhm = pdir / f"{pid}.hhm"
    if not hhm.exists():
        run(["hhmake", "-i", str(a3m), "-o", str(hhm), "-v", "0"])
    neff = nseq = None
    ncols = None
    for line in open(hhm):
        if line.startswith("NEFF"):
            neff = float(line.split()[1])
        elif line.startswith("LENG"):
            ncols = int(line.split()[1])
        elif line.startswith("HMM "):
            break
    return {"profile": pid, "n_seq": len(seq_ids), "centre": seq_ids[0], "match_cols": ncols, "neff": neff}


def sanity_profiles(d: Data):
    """Split S50 of N_SANITY large units into two random halves; plus depth-limited subsamples."""
    rng = np.random.default_rng(SEED)
    big = sorted(u for u, n in d.depth.items() if n >= 20)
    chosen = sorted(rng.choice(big, size=N_SANITY, replace=False))
    spec = {}
    pairs = []
    for u in chosen:
        members = list(d.unit_seqs[u])
        order = rng.permutation(len(members))
        members = [members[i] for i in order]
        half = len(members) // 2
        A, B = members[:half], members[half:]
        spec[f"{u}~A"] = A
        spec[f"{u}~B"] = B
        pairs.append(("sanity_half", f"{u}~A", f"{u}~B", u))
        for m in SANITY_DEPTHS:
            spec[f"{u}~A{m}"] = A[:m]
            spec[f"{u}~B{m}"] = B[:m]
            pairs.append((f"sanity_d{m}", f"{u}~A{m}", f"{u}~B{m}", u))
    return spec, pairs


def stage_profiles(d: Data, pdir: Path, threads: int):
    pdir.mkdir(parents=True, exist_ok=True)
    seqs = d.seqs
    jobs = []
    for u in d.units:
        ids = [u] + [s for s in d.unit_seqs[u] if s != u]
        jobs.append((u, ids, seqs, pdir))
    spec, _ = sanity_profiles(d)
    for pid, ids in spec.items():
        jobs.append((pid, ids, seqs, pdir))
    # big first so the long jobs start early
    jobs.sort(key=lambda j: -len(j[1]))
    rows = pmap(build_profile, jobs, threads)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "profiles.tsv", sep="\t", index=False)
    print(f"profiles: {len(df)} built", file=sys.stderr)


# ---------------------------------------------------------------- pairs
def key(a: str, b: str) -> tuple[str, str]:
    return (a, b) if a < b else (b, a)


def stage_pairs(d: Data, primary_only: bool = False) -> pd.DataFrame:
    """Return the class table (class, a, b, group, + covariates). Pairs may repeat across classes."""
    gp = pd.read_csv(PAIRS, sep="\t")
    rows = []
    for r in gp.itertuples():
        rows.append(
            dict(
                cls=r.kind,
                a=r.a,
                b=r.b,
                group=int(r.group),
                cos_dist=r.cos_dist,
                max_tm=r.max_tm,
                min_tm=r.min_tm,
                aa_identity=r.aa_identity,
            )
        )
    rng = np.random.default_rng(SEED)
    used = {key(r["a"], r["b"]) for r in rows}
    within = [r for r in rows if r["cls"] == "within"]
    units = np.array(d.units)
    pools = {}
    for u in d.units:
        pools.setdefault(depth_bin(d.depth[u]), []).append(u)
    pools = {k: np.array(v) for k, v in pools.items()}

    def ok(c, e, seen):
        return c != e and d.group_of[c] != d.group_of[e] and key(c, e) not in seen and key(c, e) not in used

    # fresh null, depth-matched to the within pairs (bin of each unit), seed 0
    order = rng.permutation(len(within))
    seen = set()
    k = 0
    while len([r for r in rows if r["cls"] == "null_matched"]) < N_NULL:
        w = within[order[k % len(within)]]
        k += 1
        ba, bb = depth_bin(d.depth[w["a"]]), depth_bin(d.depth[w["b"]])
        for _ in range(1000):
            c, e = rng.choice(pools[ba]), rng.choice(pools[bb])
            if ok(c, e, seen):
                seen.add(key(c, e))
                rows.append(dict(cls="null_matched", a=c, b=e, group=-1, match_to=f"{w['a']}|{w['b']}"))
                break
        else:
            raise RuntimeError("could not sample matched null pair")
    if not primary_only:
        # fresh null, unmatched
        seen_u = set()
        while len([r for r in rows if r["cls"] == "null_unmatched"]) < N_NULL:
            c, e = rng.choice(units, size=2, replace=False)
            if ok(c, e, seen_u):
                seen_u.add(key(c, e))
                rows.append(dict(cls="null_unmatched", a=c, b=e, group=-1))
        # pseudo-group null: random groups with the real group sizes and per-slot depth bins
        for rep in range(N_PSEUDO_REPS):
            for g in d.multi_groups:
                gu = list(d.groups.loc[d.groups.group == g, "unit"])
                bins = [depth_bin(d.depth[u]) for u in gu]
                for _ in range(1000):
                    pick = [rng.choice(pools[b]) for b in bins]
                    if len({d.group_of[p] for p in pick}) == len(pick):
                        break
                else:
                    raise RuntimeError("pseudo group failed")
                for x, y in itertools.combinations(pick, 2):
                    rows.append(dict(cls="pseudo", a=x, b=y, group=g, rep=rep))
    # split-half sanity
    _, sp = sanity_profiles(d)
    for cls, a, b, u in sp:
        if not primary_only or cls == "sanity_half":
            rows.append(dict(cls=cls, a=a, b=b, group=-1, sanity_unit=u))
    df = pd.DataFrame(rows)
    df["pair_id"] = [
        hashlib.md5("|".join(key(a, b)).encode()).hexdigest()[:12] for a, b in zip(df.a, df.b)
    ]
    return df


def null_tm_scores(classes: pd.DataFrame, threads: int) -> pd.DataFrame:
    """Score fresh null pairs with the same two TM normalizations as the archived pairs."""
    from analysis.natcomms_v2.midnight_lib import parse_tmalign

    null = classes.loc[classes.cls.isin(["null_matched", "null_unmatched"])].drop_duplicates("pair_id")

    def align(pair):
        a, b = pair
        result = run(["TMalign", str(REPS_PDB / f"{a}.pdb"), str(REPS_PDB / f"{b}.pdb")], check=True)
        tm = parse_tmalign(result.stdout)
        return max(tm.tm1, tm.tm2), min(tm.tm1, tm.tm2)

    scores = pmap(align, null[["a", "b"]].itertuples(index=False, name=None), threads)
    return pd.DataFrame(scores, columns=["null_max_tm", "null_min_tm"], index=null.pair_id)


# ---------------------------------------------------------------- hhalign
HIT = re.compile(
    r"Probab=([\d.]+)\s+E-value=(\S+)\s+Score=(\S+)\s+Aligned_cols=(\d+)\s+Identities=(\d+)%\s+Similarity=(\S+)\s+Sum_probs=(\S+)\s+Template_Neff=(\S+)"
)


def parse_hhr(path: Path) -> dict:
    if not path.exists():
        return {}
    qneff = None
    for line in open(path):
        if line.startswith("Neff"):
            qneff = float(line.split()[1])
        m = HIT.search(line)
        if m:
            return dict(
                prob=float(m.group(1)),
                evalue=float(m.group(2)),
                score=float(m.group(3)),
                cols=int(m.group(4)),
                ident=int(m.group(5)),
                q_neff=qneff,
                t_neff=float(m.group(8)),
            )
    return {"prob": 0.0, "evalue": float("nan"), "score": float("nan"), "cols": 0, "ident": 0, "q_neff": qneff, "t_neff": float("nan")}


def hh_job(args) -> dict:
    pid, a, b, pdir, hdir = args
    res = {"pair_id": pid}
    for tag, q, t in (("ab", a, b), ("ba", b, a)):
        hhr = hdir / f"{pid}_{tag}.hhr"
        if not hhr.exists():
            r = run(["hhalign", "-i", str(pdir / f"{q}.a3m"), "-t", str(pdir / f"{t}.a3m"), "-o", str(hhr), *HHALIGN_ARGS])
            if not hhr.exists():
                res[f"err_{tag}"] = r.stderr[:200]
        out = parse_hhr(hhr)
        for k, v in out.items():
            res[f"{k}_{tag}"] = v
    return res


def stage_hhalign(classes: pd.DataFrame, pdir: Path, hdir: Path, threads: int) -> pd.DataFrame:
    hdir.mkdir(parents=True, exist_ok=True)
    uniq = classes.drop_duplicates("pair_id")
    # normalise so (a,b) is the sorted order, and put pairs with big profiles first
    jobs = []
    prof = pd.read_csv(OUT / "profiles.tsv", sep="\t").set_index("profile")
    for r in uniq.itertuples():
        a, b = key(r.a, r.b)
        jobs.append((prof.loc[a, "n_seq"] * prof.loc[b, "n_seq"], (r.pair_id, a, b, pdir, hdir)))
    jobs.sort(key=lambda x: -x[0])
    res = pmap(hh_job, [j for _, j in jobs], threads)
    out = pd.DataFrame(res)
    out["prob"] = out[["prob_ab", "prob_ba"]].max(axis=1)
    out["evalue"] = out[["evalue_ab", "evalue_ba"]].min(axis=1)
    best_ab = out.prob_ab >= out.prob_ba
    out["cols"] = np.where(best_ab, out.cols_ab, out.cols_ba)
    out["ident_aln"] = np.where(best_ab, out.ident_ab, out.ident_ba)
    out["score"] = np.where(best_ab, out.score_ab, out.score_ba)
    return out


# ---------------------------------------------------------------- mmseqs cross-check
def stage_mmseqs(d: Data, mdir: Path, threads: int) -> pd.DataFrame:
    mdir.mkdir(parents=True, exist_ok=True)
    res_tsv = mdir / "hits.tsv"
    if not res_tsv.exists():
        qdb, tdb, rdb, tmp = mdir / "qDB", mdir / "tDB", mdir / "resDB", mdir / "tmp"
        for cmd in (
            ["mmseqs", "createdb", str(REPS_FA), str(qdb), "-v", "1"],
            ["mmseqs", "createdb", str(S50_FA), str(tdb), "-v", "1"],
            [
                "mmseqs", "search", str(qdb), str(tdb), str(rdb), str(tmp),
                "--num-iterations", "3", "-e", "1e-3", "--e-profile", "1e-3", "-s", "7.5",
                "--max-seqs", "10000", "--threads", str(threads), "-v", "1",
            ],
            [
                "mmseqs", "convertalis", str(qdb), str(tdb), str(rdb), str(res_tsv),
                "--format-output", "query,target,evalue,bits,pident,alnlen", "--threads", str(threads), "-v", "1",
            ],
        ):
            r = run(cmd)
            if r.returncode != 0:
                print("mmseqs failed:", " ".join(cmd), r.stderr[-500:], file=sys.stderr)
                raise RuntimeError("mmseqs")
    hits = pd.read_csv(res_tsv, sep="\t", header=None, names=["q", "t", "evalue", "bits", "pident", "alnlen"])
    t2u = dict(zip(d.s50map.s50_rep, d.s50map.unit))
    hits["tu"] = hits.t.map(t2u)
    hits = hits[hits.q != hits.tu]
    agg = hits.groupby(["q", "tu"]).agg(best_e=("evalue", "min"), n_hits=("t", "size")).reset_index()
    return agg


# ---------------------------------------------------------------- stats
def boot_all(p, cl, rng, B=BOOT):
    """Percentile bootstrap CIs (resampling whole clusters) for share>=50/90/95 and the median."""
    p = np.asarray(p, float)
    ucl, inv = np.unique(cl, return_inverse=True)
    C = len(ucl)
    cnt = np.bincount(inv, minlength=C).astype(float)
    ks = {t: np.bincount(inv, weights=(p >= t).astype(float), minlength=C) for t in (50, 90, 95)}
    members = None if C == len(p) else [p[inv == i] for i in range(C)]
    shares = {t: [] for t in ks}
    med = []
    chunk = 1000
    for s0 in range(0, B, chunk):
        idx = rng.integers(0, C, (min(chunk, B - s0), C))
        nn = cnt[idx].sum(1)
        for t in ks:
            shares[t].append(ks[t][idx].sum(1) / nn)
        if members is None:
            med.append(np.median(p[idx], axis=1))
        else:
            med.append(np.array([np.median(np.concatenate([members[i] for i in row])) for row in idx]))
    out = {t: np.percentile(np.concatenate(v), [2.5, 97.5]) for t, v in shares.items()}
    out["med"] = np.percentile(np.concatenate(med), [2.5, 97.5])
    return out


def summarise(df: pd.DataFrame, label: dict, rng) -> dict:
    row = {**{k: v for k, v in label.items() if k != "cluster"}, "n": len(df)}
    if len(df) == 0:
        return row
    p = df["prob"].to_numpy(float)
    cl = df["group"].to_numpy() if label["cluster"] == "group" else np.arange(len(df))
    ci = boot_all(p, cl, rng)
    row["n_clusters"] = len(np.unique(cl))
    for t in (50, 90, 95):
        row[f"share_ge{t}"] = float(np.mean(p >= t))
        row[f"ci{t}_lo"], row[f"ci{t}_hi"] = ci[t]
        row[f"k_ge{t}"] = int(np.sum(p >= t))
    row["median_prob"] = float(np.median(p))
    row["med_lo"], row["med_hi"] = ci["med"]
    return row


def diff_ci(w: pd.DataFrame, n: pd.DataFrame, thr: float, rng, B=BOOT):
    """Share>=thr within (bootstrap over groups) minus null (bootstrap over pairs)."""
    if len(w) == 0 or len(n) == 0:
        return np.nan, np.nan, np.nan
    pw, pn = w["prob"].to_numpy(float) >= thr, n["prob"].to_numpy(float) >= thr
    ucl, inv = np.unique(w["group"].to_numpy(), return_inverse=True)
    C = len(ucl)
    cnt = np.bincount(inv, minlength=C).astype(float)
    k = np.bincount(inv, weights=pw.astype(float), minlength=C)
    out = []
    for s0 in range(0, B, 1000):
        m = min(1000, B - s0)
        idx = rng.integers(0, C, (m, C))
        sw = k[idx].sum(1) / cnt[idx].sum(1)
        sn = pn[rng.integers(0, len(pn), (m, len(pn)))].mean(1)
        out.append(sw - sn)
    lo, hi = np.percentile(np.concatenate(out), [2.5, 97.5])
    return pw.mean() - pn.mean(), lo, hi


def complexity(seq: str, win=12, thr=2.2) -> float:
    """Fraction of residues inside low-complexity windows (Shannon entropy < thr bits)."""
    if len(seq) < win:
        return 0.0
    low = np.zeros(len(seq), bool)
    for i in range(len(seq) - win + 1):
        w = seq[i : i + win]
        _, c = np.unique(list(w), return_counts=True)
        pr = c / win
        if -(pr * np.log2(pr)).sum() < thr:
            low[i : i + win] = True
    return float(low.mean())


def group_support(pairs: pd.DataFrame, units_by_group: dict, thr: float):
    """pairs: rows of one group-set with columns a,b,prob. Return dict group -> status."""
    out = {}
    for g, us in units_by_group.items():
        sub = pairs[pairs.group == g]
        adj = {u: set() for u in us}
        k = 0
        for r in sub.itertuples():
            if r.prob >= thr:
                adj[r.a].add(r.b)
                adj[r.b].add(r.a)
                k += 1
        seen = set()
        stack = [us[0]]
        while stack:
            x = stack.pop()
            if x in seen:
                continue
            seen.add(x)
            stack.extend(adj[x] - seen)
        out[g] = dict(n_supported_pairs=k, connected=len(seen) == len(us), n_units_with_support=sum(1 for u in us if adj[u]))
    return out


def stage_stats(d: Data, work: Path):
    rng = np.random.default_rng(SEED)
    cls = pd.read_csv(work / "pair_classes.tsv", sep="\t")
    hh = pd.read_csv(work / "hh_unique.tsv", sep="\t")
    prof = pd.read_csv(OUT / "profiles.tsv", sep="\t").set_index("profile")
    mm = pd.read_csv(work / "mmseqs_unit_links.tsv", sep="\t") if (work / "mmseqs_unit_links.tsv").exists() else None

    # ---- per-pair table
    df = cls.merge(hh[["pair_id", "prob", "evalue", "score", "cols", "ident_aln", "prob_ab", "prob_ba", "evalue_ab", "evalue_ba", "q_neff_ab", "t_neff_ab"]], on="pair_id", how="left")
    tm = pd.read_csv(work / "null_tm.tsv", sep="\t").set_index("pair_id")
    df["max_tm"] = df.max_tm.fillna(df.pair_id.map(tm.null_max_tm))
    df["min_tm"] = df.min_tm.fillna(df.pair_id.map(tm.null_min_tm))
    null_rows = df.cls.isin(["null_matched", "null_unmatched"])
    if df.loc[null_rows, ["max_tm", "min_tm"]].isna().any().any():
        raise RuntimeError("Missing exact TM-scores for fresh null pairs")
    df = df.rename(columns={"prob_ab": "prob_dir1", "prob_ba": "prob_dir2", "evalue_ab": "evalue_dir1", "evalue_ba": "evalue_dir2", "q_neff_ab": "neff_dir1_query", "t_neff_ab": "neff_dir1_template"})
    for side in ("a", "b"):
        df[f"n_seq_{side}"] = df[side].map(prof.n_seq)
        df[f"neff_{side}"] = df[side].map(prof.neff)
    df["min_depth"] = df[["n_seq_a", "n_seq_b"]].min(axis=1)
    df["depth_stratum"] = pd.cut(df.min_depth, [0, 1, 4, 10**9], labels=["1", "2-4", ">=5"])
    uacc = lambda u: u.split("-F1")[0]
    df["same_protein"] = [uacc(a.split("~")[0]) == uacc(b.split("~")[0]) for a, b in zip(df.a, df.b)]
    reps = read_fasta(REPS_FA)
    need = set(df.a) | set(df.b)
    lc = {u: complexity(reps[u]) for u in need if u in reps}
    df["lowcomp_max"] = [max(lc.get(a, np.nan), lc.get(b, np.nan)) for a, b in zip(df.a, df.b)]
    if mm is not None:
        link = {(r.q, r.tu): r.best_e for r in mm.itertuples()}
        df["mm_e_a2b"] = [link.get((a, b), np.nan) for a, b in zip(df.a, df.b)]
        df["mm_e_b2a"] = [link.get((b, a), np.nan) for a, b in zip(df.a, df.b)]
        df["mm_linked"] = df.mm_e_a2b.notna() | df.mm_e_b2a.notna()
        df["mm_mutual"] = df.mm_e_a2b.notna() & df.mm_e_b2a.notna()
    df["group_key"] = df.group
    if "rep" in df.columns:
        pseudo_rows = df.cls == "pseudo"
        df.loc[pseudo_rows, "group_key"] += df.loc[pseudo_rows, "rep"].astype(int) * 1000
    df.to_csv(OUT / "pairs_hhalign.tsv", sep="\t", index=False, float_format="%.6g")
    n_missing = int(df.prob.isna().sum())
    print("pairs with missing prob:", n_missing, file=sys.stderr)
    if n_missing or hh[["prob_ab", "prob_ba"]].isna().any().any():
        raise RuntimeError("Missing HHalign results in one or both directions")

    # ---- class summaries
    rows = []
    W = df[df.cls == "within"].copy()
    W["tm_cls"] = np.where(W.max_tm < 0.5, "max_tm<0.5", "max_tm>=0.5")
    W["id_cls"] = np.where(W.aa_identity < 0.20, "id<20%", "id>=20%")
    for c in ("within", "control_near", "control_random", "null_matched", "null_unmatched"):
        sub = df[df.cls == c]
        rows.append(summarise(sub, dict(table="class", cls=c, stratum="all", cluster="group" if c == "within" else "pair"), rng))
    for c in ("control_near", "control_random", "null_matched", "null_unmatched"):
        for name, mask in (("max_tm<0.5", df.max_tm < 0.5), ("max_tm>=0.5", df.max_tm >= 0.5)):
            sub = df[(df.cls == c) & mask]
            rows.append(summarise(sub, dict(table="tm_stratum", cls=c, stratum=name, cluster="pair"), rng))
    for c in ("sanity_half", "sanity_d1", "sanity_d2", "sanity_d4"):
        sub = df[df.cls == c]
        rows.append(summarise(sub, dict(table="class", cls=c, stratum="all", cluster="pair"), rng))
    pseudo = df[df.cls == "pseudo"].copy()
    pseudo["group"] = pseudo.group_key
    rows.append(summarise(pseudo, dict(table="class", cls="pseudo_group_pairs", stratum="all", cluster="group"), rng))
    # stratified within, with matched null
    N = df[df.cls == "null_matched"].copy()
    W["pkey"] = W.a + "|" + W.b
    strata = {
        "max_tm<0.5": W.tm_cls == "max_tm<0.5",
        "max_tm>=0.5": W.tm_cls == "max_tm>=0.5",
        "id<20%": W.id_cls == "id<20%",
        "id>=20%": W.id_cls == "id>=20%",
        "min_depth=1": W.depth_stratum == "1",
        "min_depth=2-4": W.depth_stratum == "2-4",
        "min_depth>=5": W.depth_stratum == ">=5",
        "divergent: max_tm<0.5 & id<20%": (W.tm_cls == "max_tm<0.5") & (W.id_cls == "id<20%"),
        "divergent & min_depth>=5": (W.tm_cls == "max_tm<0.5") & (W.id_cls == "id<20%") & (W.depth_stratum == ">=5"),
        "divergent & min_depth 2-4": (W.tm_cls == "max_tm<0.5") & (W.id_cls == "id<20%") & (W.depth_stratum == "2-4"),
        "divergent & min_depth=1": (W.tm_cls == "max_tm<0.5") & (W.id_cls == "id<20%") & (W.depth_stratum == "1"),
        "not low-complexity (<20% LC)": W.lowcomp_max < 0.2,
        "different protein": ~W.same_protein,
    }
    diffs = []
    for name, m in strata.items():
        sub = W[m]
        rows.append(summarise(sub, dict(table="within_stratum", cls="within", stratum=name, cluster="group"), rng))
        nm = N[N.match_to.isin(set(sub.pkey))]
        if name == "max_tm<0.5" or name.startswith("divergent"):
            nm = nm[nm.max_tm.lt(0.5)]
        elif name == "max_tm>=0.5":
            nm = nm[nm.max_tm.ge(0.5)]
        rows.append(summarise(nm, dict(table="within_stratum", cls="null_matched_to_stratum", stratum=name, cluster="pair"), rng))
        for thr in (90, 95):
            dlt, lo, hi = diff_ci(sub, nm, thr, rng)
            diffs.append(dict(stratum=name, thr=thr, n_within=len(sub), n_null=len(nm), within_share=float(np.mean(sub.prob >= thr)) if len(sub) else np.nan, null_share=float(np.mean(nm.prob >= thr)) if len(nm) else np.nan, diff=dlt, diff_lo=lo, diff_hi=hi))
    # matched-null depth strata (by depth of pair), for context, plus control classes by depth
    for c in ("control_near", "control_random", "null_matched", "null_unmatched"):
        for ds in ("1", "2-4", ">=5"):
            sub = df[(df.cls == c) & (df.depth_stratum == ds)]
            rows.append(summarise(sub, dict(table="depth_stratum", cls=c, stratum=f"min_depth={ds}", cluster="pair"), rng))
    for ds in ("1", "2-4", ">=5"):
        rows.append(summarise(W[W.depth_stratum == ds], dict(table="depth_stratum", cls="within", stratum=f"min_depth={ds}", cluster="group"), rng))
    for c in ("sanity_half",):
        sub = df[df.cls == c].copy()
        sub["half_min"] = sub[["n_seq_a", "n_seq_b"]].min(axis=1)
        for lab, m in (("half<20", sub.half_min < 20), ("half>=20", sub.half_min >= 20)):
            rows.append(summarise(sub[m], dict(table="sanity_split", cls=c, stratum=lab, cluster="pair"), rng))
    summ = pd.DataFrame(rows)
    summ.to_csv(OUT / "summary_by_class.tsv", sep="\t", index=False, float_format="%.5g")
    pd.DataFrame(diffs).to_csv(OUT / "within_vs_matched_null.tsv", sep="\t", index=False, float_format="%.5g")

    # group-weighted share (each group counts once)
    gw = W.groupby("group").apply(lambda x: pd.Series(dict(any90=(x.prob >= 90).any(), any95=(x.prob >= 95).any(), share90=(x.prob >= 90).mean(), share95=(x.prob >= 95).mean())))

    # ---- group-level support
    gtab = d.groups[d.groups.group.isin(d.multi_groups)]
    ubg = {g: list(x.unit) for g, x in gtab.groupby("group")}
    grow = []
    gs = {thr: group_support(W, ubg, thr) for thr in (90, 95, 50)}
    for g, us in ubg.items():
        sub = W[W.group == g]
        r = dict(group=g, n_units=len(us), n_domains=int(gtab.loc[gtab.group == g, "domains"].sum()), n_pairs=len(sub), units=";".join(us),
                 min_unit_depth=int(min(d.depth[u] for u in us)), max_unit_depth=int(max(d.depth[u] for u in us)),
                 max_prob=sub.prob.max(), median_prob=sub.prob.median(), median_max_tm=sub.max_tm.median(), median_aa_identity=sub.aa_identity.median())
        for thr in (90, 95, 50):
            x = gs[thr][g]
            r[f"n_pairs_ge{thr}"] = x["n_supported_pairs"]
            r[f"connected_ge{thr}"] = x["connected"]
            r[f"units_with_support_ge{thr}"] = x["n_units_with_support"]
        r["status_ge90"] = "connected" if r["connected_ge90"] else ("partial" if r["n_pairs_ge90"] > 0 else "none")
        r["status_ge95"] = "connected" if r["connected_ge95"] else ("partial" if r["n_pairs_ge95"] > 0 else "none")
        grow.append(r)
    gdf = pd.DataFrame(grow).sort_values(["status_ge90", "max_prob"], ascending=[True, False])
    gdf.to_csv(OUT / "groups_support.tsv", sep="\t", index=False, float_format="%.5g")

    if len(pseudo):
        # ---- pseudo-group null at the group level
        pg = pseudo.copy()
        ubg_p = {}
        for gk, x in pg.groupby("group_key"):
            ubg_p[gk] = sorted(set(x.a) | set(x.b))
        prow = []
        for thr in (90, 95):
            st = group_support(pg.assign(group=pg.group_key), ubg_p, thr)
            for rep in range(N_PSEUDO_REPS):
                keys = [gk for gk in st if gk // 1000 == rep]
                n_conn = sum(st[k]["connected"] for k in keys)
                n_any = sum(st[k]["n_supported_pairs"] > 0 for k in keys)
                prow.append(dict(thr=thr, rep=rep, n_groups=len(keys), n_connected=n_conn, n_any=n_any, n_none=len(keys) - n_any))
        pn = pd.DataFrame(prow)
        pn.to_csv(OUT / "groups_null_pseudo.tsv", sep="\t", index=False)
        obs = []
        for thr in (90, 95):
            o = gdf
            oc = int(o[f"connected_ge{thr}"].sum())
            oa = int((o[f"n_pairs_ge{thr}"] > 0).sum())
            q = pn[pn.thr == thr]
            obs.append(dict(thr=thr, observed_connected=oc, observed_any=oa, observed_none=len(o) - oa,
                            null_connected_mean=q.n_connected.mean(), null_connected_min=q.n_connected.min(), null_connected_max=q.n_connected.max(),
                            null_any_mean=q.n_any.mean(), null_any_min=q.n_any.min(), null_any_max=q.n_any.max(),
                            p_connected=(1 + (q.n_connected >= oc).sum()) / (1 + len(q)), p_any=(1 + (q.n_any >= oa).sum()) / (1 + len(q)), reps=len(q)))
        pd.DataFrame(obs).to_csv(OUT / "groups_vs_null_summary.tsv", sep="\t", index=False, float_format="%.5g")

    # ---- mmseqs cross-check
    if mm is not None:
        mrows = []
        for c in ("within", "control_near", "control_random", "null_matched", "null_unmatched"):
            sub = df[df.cls == c]
            cl = sub.group.to_numpy() if c == "within" else np.arange(len(sub))
            for lab in ("mm_linked", "mm_mutual"):
                v = sub[lab].astype(float).to_numpy()
                ci = boot_all(v * 100, cl, rng)
                # values are 0/100, so share>=50 is the share of linked pairs
                mrows.append(dict(cls=c, metric=lab, n=len(sub), k=int(v.sum()), share=v.mean(), ci_lo=ci[50][0], ci_hi=ci[50][1]))
        both = []
        for c in ("within", "control_near", "control_random", "null_matched", "null_unmatched"):
            sub = df[df.cls == c]
            both.append(dict(cls=c, n=len(sub), hh90_only=int(((sub.prob >= 90) & ~sub.mm_linked).sum()), mm_only=int(((sub.prob < 90) & sub.mm_linked).sum()),
                             both=int(((sub.prob >= 90) & sub.mm_linked).sum()), neither=int(((sub.prob < 90) & ~sub.mm_linked).sum())))
        pd.DataFrame(mrows).to_csv(OUT / "mmseqs_crosscheck.tsv", sep="\t", index=False, float_format="%.5g")
        pd.DataFrame(both).to_csv(OUT / "mmseqs_vs_hhalign.tsv", sep="\t", index=False)
        # within-group strata for mmseqs
        srows = []
        for name, m in strata.items():
            sub = W[m]
            if "mm_linked" in sub:
                nm = N[N.match_to.isin(set(sub.pkey))]
                srows.append(dict(stratum=name, n_within=len(sub), mm_within=float(sub.mm_linked.mean()) if len(sub) else np.nan, n_null=len(nm), mm_null=float(nm.mm_linked.mean()) if len(nm) else np.nan))
        pd.DataFrame(srows).to_csv(OUT / "mmseqs_within_strata.tsv", sep="\t", index=False, float_format="%.5g")

    # ---- top null pairs (composition / repeat check)
    top = df[df.cls.isin(["null_matched", "null_unmatched"])].sort_values("prob", ascending=False).drop_duplicates("pair_id").head(30)
    top[["cls", "a", "b", "prob", "evalue", "cols", "ident_aln", "n_seq_a", "n_seq_b", "lowcomp_max", "same_protein"]].to_csv(OUT / "top_null_pairs.tsv", sep="\t", index=False, float_format="%.5g")
    with open(OUT / "top_null_alignments.txt", "w") as f:
        for r in top.head(12).itertuples():
            ka, kb = key(r.a, r.b)
            tag = "ab" if hh.set_index("pair_id").loc[r.pair_id, "prob_ab"] >= hh.set_index("pair_id").loc[r.pair_id, "prob_ba"] else "ba"
            f.write(f"##### {r.cls} {r.a} vs {r.b} prob={r.prob} lowcomp_max={r.lowcomp_max:.2f}\n")
            f.write((work / "hhr" / f"{r.pair_id}_{tag}.hhr").read_text().split("\n", 8)[-1] + "\n\n")
    print("stats done", file=sys.stderr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["profiles", "pairs", "tmalign", "hhalign", "mmseqs", "stats", "all"])
    ap.add_argument("--work", required=True, help="directory for profiles, alignments and intermediate tables")
    ap.add_argument("--threads", type=int, default=THREADS)
    ap.add_argument("--primary-only", action="store_true",
                    help="use the primary depth-matched null and split-half control only")
    a = ap.parse_args()
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    d = Data(work)
    st = a.stage
    if st in ("profiles", "all"):
        stage_profiles(d, work / "profiles", a.threads)
    if st in ("pairs", "all"):
        cls = stage_pairs(d, primary_only=a.primary_only)
        cls.to_csv(work / "pair_classes.tsv", sep="\t", index=False)
        print(cls.cls.value_counts(), file=sys.stderr)
        print("unique pairs", cls.pair_id.nunique(), file=sys.stderr)
    if st in ("tmalign", "all"):
        cls = pd.read_csv(work / "pair_classes.tsv", sep="\t")
        null_tm_scores(cls, a.threads).to_csv(work / "null_tm.tsv", sep="\t")
    if st in ("hhalign", "all"):
        cls = pd.read_csv(work / "pair_classes.tsv", sep="\t")
        hh = stage_hhalign(cls, work / "profiles", work / "hhr", a.threads)
        hh.to_csv(work / "hh_unique.tsv", sep="\t", index=False)
    if st == "mmseqs" or (st == "all" and not a.primary_only):
        agg = stage_mmseqs(d, work / "mmseqs", a.threads)
        agg.to_csv(work / "mmseqs_unit_links.tsv", sep="\t", index=False)
    if st in ("stats", "all"):
        stage_stats(d, work)


if __name__ == "__main__":
    main()
