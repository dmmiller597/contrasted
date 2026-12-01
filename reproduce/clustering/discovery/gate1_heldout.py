"""Gate 1: known / related / unassigned classification on the TED benchmark, against real CATH S95 and real TEDLH, with the
50 held-out superfamilies masked (their CATH domains and TEDLH HMMs are removed by dropping every hit to them).
Same rules as the pipeline (s3_cathfold.py, s4c_classify.py):
  fold match   (qcov >= 0.7 and qTM >= 0.5) or (tcov >= 0.7 and tTM >= 0.5), 3 diverse representative domains per cluster
  profile hit  HHblits probability >= 95 over >= 70% of either HMM (cluster HMM vs all TEDLH, 1 iteration)
  known = profile hit + fold match to the same SF (best probability assigns); related = profile hit, no such fold match
Benchmark clusters: TED v3 clusters with >= 2 S50 clusters (v3_clusters.tsv, HMMs in v3clu_hmm/), labelled by majority SF.
  held-out clusters (majority SF held out): every known/related call is a false known
  background clusters: known with the majority SF = correct assignment
Usage: gate1_heldout.py OUT_DIR THREADS
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[3]))  # repository root
from reproduce.paths import SAN_PLM, SHM  # noqa: E402  (set in .env)

import json
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

B = Path(f"{SAN_PLM}/ted_v6/unassigned_protocol_v1"); TT = B / "ted_transfer_2026-11-18"
CFG = json.load(open(B / "nsf_pipeline_2026-11-19/code/config.json")); P, T = CFG["paths"], CFG["tools"]
H = Path(T["hhsuite"]); FS = T["foldseek"]; TD = Path(P["tedlh_dir"])
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True); TH = int(sys.argv[2])
SHM = Path(f"{SHM}/contrasted-nsf-gate1"); SHM.mkdir(parents=True, exist_ok=True)
H50 = set(json.load(open(B / "cath_bench_2026-11-18/inputs.json"))["h50_sfs"])
sh = lambda *a: subprocess.run([str(x) for x in a], check=True)
ROW = re.compile(r"^\s*\d+\s+(\S+).*?\s+(\d+\.?\d*)\s+(\S+)\s+\S+\s+(\S+)\s+\S+\s+(\d+)\s+(\d+)-(\d+)\s+(\d+)-(\d+)\s*\((\d+)\)\s*$")
sf_list = dict(l.split()[:2] for l in open(P["cath_sf_list"]) if l.strip() and not l.startswith("#"))


def clusters() -> pd.DataFrame:
    lab = pd.read_csv(TT / "labels.tsv", sep="\t")
    dom_u = np.load(TT / "v3_dom_u.npy"); lab_u = np.load(TT / "v3_labels_thr0.35.npy"); lab["c"] = lab_u[dom_u]
    m = pd.read_csv(TT / "v3_clusters.tsv", sep="\t")
    n = lab.groupby(["c", "sf"]).size().rename("n").reset_index().sort_values("n", ascending=False)
    maj = n.drop_duplicates("c").set_index("c")
    m["maj_sf"] = m.cluster.map(maj.sf); m["purity"] = m.cluster.map(maj.n) / m.cluster.map(lab.groupby("c").size())
    m["heldout"] = m.maj_sf.isin(H50)
    return m, lab


def step3(m: pd.DataFrame, lab: pd.DataFrame) -> pd.DataFrame:
    ids = [l.strip() for l in open(TT / "emb_ids.txt")]; emb = np.load(TT / "emb_h50.npy", mmap_mode="r"); ei = {d: i for i, d in enumerate(ids)}
    key = {}
    for l in open(str(TT / "dom") + ".lookup"):
        k, nm, _ = l.split("\t", 2); key[nm.removesuffix(".pdb").removesuffix(".cif")] = k
    reps = []
    for c in m.cluster:
        doms = [d for d in lab.dom[lab.c == c] if d in ei and d in key]
        if not doms:
            continue
        x = np.asarray(emb[[ei[d] for d in doms]], dtype=np.float32); x /= np.linalg.norm(x, axis=1, keepdims=True) + 1e-12
        cen = x.sum(0); first = int(np.argmax(x @ cen)); pick = [first]; dmin = 1 - x @ x[first]
        while len(pick) < min(3, len(doms)):
            j = int(np.argmax(dmin)); pick.append(j); dmin = np.minimum(dmin, 1 - x @ x[j])
        reps += [(c, doms[j]) for j in pick]
    rp = pd.DataFrame(reps, columns=["cluster", "dom"])
    S = SHM / "s3"; subprocess.run(["rm", "-rf", str(S)]); S.mkdir()
    open(S / "keys.txt", "w").write("\n".join(sorted({key[d] for d in rp.dom}, key=int)) + "\n")
    for suf in ["", "_ss", "_ca", "_h"]:
        sh(FS, "createsubdb", S / "keys.txt", str(TT / "dom") + suf, S / f"q{suf}", "--subdb-mode", "1", "-v", "1")
    sh(FS, "search", S / "q", P["cath_structdb"], S / "aln", S / "tmp", "-s", "9.5", "-e", "10", "--max-seqs", "2000", "-a", "--threads", TH, "-v", "1")
    sh(FS, "convertalis", S / "q", P["cath_structdb"], S / "aln", S / "aln.m8", "--format-output",
       "query,target,qtmscore,ttmscore,qstart,qend,qlen,tstart,tend,tlen,evalue,alnlen", "--threads", TH, "-v", "1")
    x = pd.read_csv(S / "aln.m8", sep="\t", header=None, names=["q", "t", "qtm", "ttm", "qs", "qe", "ql", "ts", "te", "tl", "evalue", "alnlen"])
    x["qcov"] = (x.qe - x.qs + 1) / x.ql; x["tcov"] = (x.te - x.ts + 1) / x.tl
    x = x[((x.qcov >= 0.7) & (x.qtm >= 0.5)) | ((x.tcov >= 0.7) & (x.ttm >= 0.5))].copy()
    strip = lambda s: s.str.replace(r"\.(pdb|cif)$", "", regex=True)
    x["sf"] = strip(x.t).map(sf_list); x["q"] = strip(x.q)
    assert x.sf.notna().mean() > 0.99
    x = x[~x.sf.isin(H50)]                                   # mask held-out superfamilies
    cl_of = rp.groupby("dom").cluster.first(); x["cluster"] = x.q.map(cl_of)
    x["symmetric"] = (np.maximum(x.qtm, x.ttm) >= 0.5) & (np.minimum(x.qcov, x.tcov) >= 0.7)
    x.to_parquet(OUT / "s3_hits.parquet"); rp.to_parquet(OUT / "s3_reps.parquet")
    return x


def step4(m: pd.DataFrame) -> pd.DataFrame:
    S = SHM / "s4"; subprocess.run(["rm", "-rf", str(S)]); S.mkdir()
    idx = [l.split("\t") for l in open(TT / "v3clu_hmm" / "self_a3m.ffindex")]
    keep = set(m.name); idx = [r for r in idx if r[0].removesuffix(".a3m") in keep]; idx.sort(key=lambda r: -int(r[2]))
    cps = 8; nproc = max(1, TH // cps); parts = [[] for _ in range(nproc * 3)]
    for i, r in enumerate(idx):
        parts[i % len(parts)].append("\t".join(r))
    qs = []
    for k, ls in enumerate(parts):
        q = S / f"q{k:03d}_a3m"; open(f"{q}.ffindex", "w").writelines(sorted(ls)); os.symlink(TT / "v3clu_hmm" / "self_a3m.ffdata", f"{q}.ffdata"); qs.append(q)
    dbs = sum((["-d", str(TD / f"tedlh_class{c}" / f"tedlh_class{c}")] for c in (1, 2, 3)), [])

    def run(q):
        o = str(q).replace("_a3m", "_hhr")
        return subprocess.run([str(H / "hhblits_omp"), "-i", str(q), *dbs, "-o", o, "-n", "1", "-p", "90", "-E", "100", "-z", "1", "-Z", "10000",
                               "-B", "0", "-b", "0", "-v", "0", "-cpu", str(cps)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode
    with ThreadPoolExecutor(nproc) as ex:
        assert not any(ex.map(run, qs))
    rows = []
    for q in qs:
        o = str(q).replace("_a3m", "_hhr"); data = open(o + ".ffdata", "rb").read()
        for l in open(o + ".ffindex"):
            _, off, ln = l.split("\t"); text = data[int(off):int(off) + int(ln)].decode(errors="replace"); qn = qlen = None; on = False
            for line in text.split("\n"):
                if line.startswith("Query "): qn = line.split()[1]
                elif line.startswith("Match_columns"): qlen = int(line.split()[1])
                elif line.startswith(" No Hit"): on = True
                elif on:
                    if not line.strip(): break
                    mm = ROW.match(line)
                    if mm:
                        t, p, e, s, c, a, b, ts, te, tl = mm.groups()
                        rows.append((qn, t, float(p), float(e), int(c), int(a), int(b), qlen, int(ts), int(te), int(tl)))
    y = pd.DataFrame(rows, columns=["query", "target", "prob", "evalue", "cols", "qstart", "qend", "qlen", "tstart", "tend", "tlen"])
    y["qc"] = (y.qend - y.qstart + 1) / y.qlen; y["tc"] = (y.tend - y.tstart + 1) / y.tlen
    first = y.target.str.split("|").str[0]
    y["sf"] = first.where(first.str.fullmatch(r"\d+\.\d+\.\d+\.\d+"), y.target.str.split("_").str[0].map(sf_list))
    assert y.sf.notna().mean() > 0.99
    y.to_parquet(OUT / "s4_hits_all.parquet")
    y = y[(y.prob >= 95) & (np.maximum(y.qc, y.tc) >= 0.7) & ~y.sf.isin(H50)].copy()   # rule + mask
    y["symmetric"] = np.minimum(y.qc, y.tc) >= 0.7
    return y


def wilson(k, n, z=1.96):
    if n == 0: return [None, None]
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 4), round(c + h, 4)]


def main() -> None:
    m, lab = clusters()
    x = step3(m, lab) if not (OUT / "s3_hits.parquet").exists() else pd.read_parquet(OUT / "s3_hits.parquet")
    if (OUT / "s4_hits_all.parquet").exists():   # reuse the saved search; apply rule + mask
        y = pd.read_parquet(OUT / "s4_hits_all.parquet")
        y = y[(y.prob >= 95) & (np.maximum(y.qc, y.tc) >= 0.7) & ~y.sf.isin(H50)].copy(); y["symmetric"] = np.minimum(y.qc, y.tc) >= 0.7
    else:
        y = step4(m)
    fset = set(zip(x.cluster, x.sf)); c_of = dict(zip(m.name, m.cluster))
    y["cluster"] = y["query"].map(c_of); y["fold"] = [(c, s) in fset for c, s in zip(y.cluster, y.sf)]
    y = y.sort_values(["prob", "evalue", "cols", "symmetric"], ascending=[False, True, False, False], kind="mergesort")  # prob saturates at 100
    kn = y[y.fold].drop_duplicates("query").set_index("query"); rel = y[~y["query"].isin(kn.index)].drop_duplicates("query").set_index("query")
    m = m.set_index("name"); m["status"] = "unassigned"; m.loc[m.index.isin(rel.index), "status"] = "related"; m.loc[m.index.isin(kn.index), "status"] = "known"
    best = pd.concat([kn, rel]); m["sf"] = best.sf.reindex(m.index); m["prob"] = best.prob.reindex(m.index); m["symmetric"] = best.symmetric.reindex(m.index)
    m["fold_match_any"] = m.cluster.isin(set(x.cluster)); m = m.reset_index(); m.to_parquet(OUT / "gate1_clusters.parquet")
    ho, bg = m[m.heldout], m[~m.heldout]
    fk = int(ho.status.isin(["known", "related"]).sum())
    corr = int(((bg.status == "known") & (bg.sf == bg.maj_sf)).sum())
    res = {"heldout_clusters": len(ho), "heldout_sfs": int(ho.maj_sf.nunique()),
           "false_known": {"n": fk, "rate": round(fk / max(len(ho), 1), 4), "CI95": wilson(fk, len(ho)),
                           "known": int((ho.status == "known").sum()), "related": int((ho.status == "related").sum())},
           "heldout_novel_fold": int((~ho.fold_match_any).sum()),
           "background_clusters": len(bg),
           "background": {"known_correct": corr, "known_correct_rate": round(corr / max(len(bg), 1), 4), "CI95": wilson(corr, len(bg)),
                          "known_wrong_sf": int(((bg.status == "known") & (bg.sf != bg.maj_sf)).sum()),
                          "related": int((bg.status == "related").sum()), "unassigned": int((bg.status == "unassigned").sum())},
           "containment_only_deciding_hits": int((m.status.isin(["known", "related"]) & (m.symmetric == False)).sum())}
    json.dump(res, open(OUT / "gate1.json", "w"), indent=1); print(json.dumps(res, indent=1))
    cols = ["name", "maj_sf", "purity", "n", "status", "sf", "prob", "symmetric"]
    print("\nheld-out clusters called known/related:"); print(ho[ho.status != "unassigned"][cols].to_string(index=False))
    print("\nbackground clusters known to a different SF:"); print(bg[(bg.status == "known") & (bg.sf != bg.maj_sf)][cols].head(30).to_string(index=False))
    dec = y.drop_duplicates("query").assign(mincov=lambda d: np.minimum(d.qc, d.tc), alnres=lambda d: d.qend - d.qstart + 1)
    print("\nweakest deciding hits (lowest min coverage):"); print(dec.sort_values("mincov").head(20)[["query", "sf", "prob", "qc", "tc", "alnres", "qlen", "tlen"]].to_string(index=False))
    subprocess.run(["rm", "-rf", str(SHM)])


if __name__ == "__main__":
    main()
