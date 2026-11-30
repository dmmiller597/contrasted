"""Read-only preview of step 3 output and partial step-4 TEDLH results (does not touch the running pipeline)."""
import glob, re, json, numpy as np, pandas as pd
W = "/SAN/orengolab/cath_plm/contrasted/ted_v6/unassigned_protocol_v1/nsf_pipeline_2026-11-19/"; S = "/dev/shm/dmiller-nsf/s4/omp_tedlh/"
pd.set_option("display.width", 200)
# ---------- step 3
c3 = pd.read_parquet(W + "s3_cathfold/clusters_s3.parquet"); fold = pd.read_parquet(W + "s3_cathfold/cath_fold.parquet")
cl = pd.read_parquet(W + "s2_merge/clusters_t0.35.parquet").set_index("cluster")
c3 = c3.join(cl[["domains", "s50", "units"]], on="cluster")
print("== STEP 3: fold-matched SFs per cluster (containment)"); print(c3.n_fold_sfs.describe(percentiles=[.5, .9, .99]).round(1).to_dict())
print("clusters matching >= 20 SFs:", int((c3.n_fold_sfs >= 20).sum()), "| >= 50:", int((c3.n_fold_sfs >= 50).sum()))
print("novel-fold rate by size tier:", {k: f"{c3.novel_fold[c3.s50 >= k].mean():.1%} of {(c3.s50 >= k).sum():,}" for k in [2, 5, 10, 20, 100]})
h = pd.read_parquet(W + "s3_cathfold/hits.parquet", columns=["cluster", "sf", "qtm", "ttm", "qcov", "tcov", "alnlen", "symmetric"])
best = h.sort_values("alnlen", ascending=False).drop_duplicates(["cluster", "sf"])
print("fold-match pairs by type: symmetric", f"{best.symmetric.mean():.1%}",
      "| cluster inside CATH domain", f"{((~best.symmetric) & (best.qcov >= .7)).mean():.1%}",
      "| CATH domain inside cluster", f"{((~best.symmetric) & (best.qcov < .7)).mean():.1%}")
print("containment-only pairs with aligned length < 40:", f"{((~best.symmetric) & (best.alnlen < 40)).mean():.1%}")
top = fold.sf.value_counts().head(8); print("SFs fold-matched by most clusters:", top.to_dict())
# ---------- partial step 4 (TEDLH)
ROW = re.compile(r"^\s*\d+\s+(\S+).*?\s+(\d+\.?\d*)\s+(\S+)\s+\S+\s+(\S+)\s+\S+\s+(\d+)\s+(\d+)-(\d+)\s+(\d+)-(\d+)\s*\((\d+)\)\s*$")
rows, nq = [], 0
for idx in glob.glob(S + "*_hhr.ffindex"):
    data = open(idx.replace(".ffindex", ".ffdata"), "rb").read()
    for l in open(idx):
        p = l.rstrip("\n").split("\t")
        if len(p) != 3: continue
        off, ln = int(p[1]), int(p[2])
        if off + ln > len(data): continue
        nq += 1; q = qlen = None; on = False
        for line in data[off:off + ln].decode(errors="replace").split("\n"):
            if line.startswith("Query "): q = line.split()[1]
            elif line.startswith("Match_columns"): qlen = int(line.split()[1])
            elif line.startswith(" No Hit"): on = True
            elif on:
                if not line.strip(): break
                m = ROW.match(line)
                if m:
                    t, pr, e, sc, c, a, b, ts, te, tl = m.groups()
                    rows.append((q, t, float(pr), float(e), float(sc), int(c), int(a), int(b), qlen, int(ts), int(te), int(tl)))
y = pd.DataFrame(rows, columns=["query", "target", "prob", "evalue", "score", "cols", "qs", "qe", "qlen", "ts", "te", "tl"])
y["qc"] = (y.qe - y.qs + 1) / y.qlen; y["tc"] = (y.te - y.ts + 1) / y.tl; y["sf"] = y.target.str.split("|").str[0]
print(f"\n== STEP 4 preview: {nq:,} clusters searched so far, {len(y):,} hits (prob >= 90)")
hc = pd.read_csv(W + "s4_homology/hmm_clusters.tsv", sep="\t").set_index("name")
qs = pd.Index(sorted(set(hc.index) & set(pd.read_csv(io := __import__("io").StringIO("".join(open(i).read() for i in glob.glob(S + "*_hhr.ffindex"))), sep="\t", header=None)[0].str.removesuffix(".a3m"))))
z = y[(y.prob >= 95) & (np.maximum(y.qc, y.tc) >= .7)].copy(); z["cluster"] = z["query"].map(hc.cluster)
fs = set(zip(fold.cluster, fold.sf)); z["fold"] = [(c, s) in fs for c, s in zip(z.cluster, z.sf)]
kn = set(z["query"][z.fold]); rel = set(z["query"]) - kn
sub = hc.loc[qs]; st = pd.Series("unassigned", index=qs); st[st.index.isin(rel)] = "related"; st[st.index.isin(kn)] = "known"
sub = sub.assign(status=st, novel_fold=sub.cluster.map(c3.set_index("cluster").novel_fold))
print("status (sample):", st.value_counts(normalize=True).round(3).to_dict(), "| n =", len(st))
for k in [5, 10, 20]:
    s = sub[sub.s50 >= k]; print(f"  >= {k} S50: n={len(s):,}", s.status.value_counts(normalize=True).round(3).to_dict())
print("related among candidate novel folds:", f"{(sub.status[sub.novel_fold] == 'related').mean():.1%}", "| known among fold-matched:", f"{(sub.status[~sub.novel_fold] == 'known').mean():.1%}")
hub = z.groupby("target")["query"].nunique().sort_values(ascending=False)
print("TEDLH HMMs hit by most clusters (p>=95, containment):"); print(hub.head(10).to_string())
print("share of related calls decided by the top-10 hub HMMs:",
      f"{z[z['query'].isin(rel)].sort_values('prob', ascending=False).drop_duplicates('query').target.isin(hub.index[:10]).mean():.1%}")
zr = z[z["query"].isin(rel)].sort_values(["prob", "evalue"], ascending=[False, True]).drop_duplicates("query")
print("related deciding hits: median prob", zr.prob.median(), "| median aligned cols", (zr.qe - zr.qs + 1).median(),
      "| aligned < 40:", f"{((zr.qe - zr.qs + 1) < 40).mean():.1%}", "| cluster coverage < 0.5:", f"{(zr.qc < .5).mean():.1%}")
