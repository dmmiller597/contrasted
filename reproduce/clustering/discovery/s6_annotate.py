"""Step 6 annotations (pipeline file s6). Annotations only: nothing here changes a status or a count.

Scope: every cluster with >= hmm_min_s50 S50 clusters (known and related clusters give the baseline) and every final group.
Per S50-representative domain (diversity-weighted: one domain per S50 cluster), cached in domains.parquet:
  quality      nres, pLDDT, number of helices + strands (TED summary), chopping (domain boundaries)
  membrane     Kyte-Doolittle hydropathy: segments where the 19-residue window mean is >= 1.6 (TM-helix-like)
  Pfam/Gene3D  InterPro matches (protein2ipr) counted for a domain only if >= 50% of the match lies inside its chopping;
               denominators are the domains whose protein is still in UniProtKB (idmapping)
Per domain over ALL member domains: taxonomy (NCBI superkingdom / phylum / genus).
Structural matches (containment rule, as for CATH in step 3) of the step-3 representatives of clusters in novel groups:
  tednf  TED published novel folds        cath4  CATH class 4 (SSG5 representatives)      [cheap, default]
  ecod   ECOD F40                          pdb    PDB                                      [expensive, on request]
plus exact membership: a novel group containing a domain of the TED novel-fold set. `<db>_match` = containment either way;
`<db>_covered` = >= 70% of the novel domain aligned with TM >= 0.5 normalised by it. Structural precedent (s6_tiers.py) = covered
by a class-4 / ECOD / PDB entry; small reference domains inside a larger novel domain do not count. Gene3D is reported only.
Outputs (WORK/s6_annotate): domains.parquet, struct_<db>.parquet, clusters_annot.parquet, groups_annot.parquet,
annot_tiers.tsv (novel groups and, as a baseline, known clusters, per S50 tier), annot_stats.json.
Usage: s6_annotate.py CONFIG [--struct tednf,cath4[,ecod,pdb]] [--struct-min-s50 K]
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from s6_tiers import tier_table  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("config"); ap.add_argument("--struct", default="tednf,cath4"); ap.add_argument("--struct-min-s50", type=int)
args = ap.parse_args()
CFG = json.load(open(args.config))
P, PAR, T, R, AN = CFG["paths"], CFG["params"], CFG["tools"], CFG["resources"], CFG["annotation"]
W = Path(P["work"]); O = W / "s6_annotate"; O.mkdir(parents=True, exist_ok=True); SH = Path(R["shm"]) / "s6"
FS = T["foldseek"]; TH = os.environ.get("NSF_THREADS", str(R["threads"])); TM, COV = PAR["fold_tm"], PAR["fold_cov"]
TIERS = [PAR["report_min_s50"], *PAR["report_tiers"]]; DOM = AN["dominant_share"]
t0 = time.time(); log = lambda m: print(f"[s6 {time.time() - t0:7.0f}s] {m}", flush=True)
sh = lambda *a: subprocess.run([str(x) for x in a], check=True)
COLS = "query,target,qtmscore,ttmscore,qstart,qend,qlen,tstart,tend,tlen,evalue,alnlen"
KD = dict(A=1.8, R=-4.5, N=-3.5, D=-3.5, C=2.5, Q=-3.5, E=-3.5, G=-0.4, H=-3.2, I=4.5, L=3.8, K=-3.9, M=1.9, F=2.8, P=-1.6,
          S=-0.8, T=-0.7, W=-0.9, Y=-1.3, V=4.2)
KD_TAB = np.zeros(256, np.float32)
for a, v in KD.items():
    KD_TAB[ord(a)] = v


def pool_map():
    t = PAR["merge_threshold"]
    lab = np.load(W / f"s2_merge/labels_t{t}.npy"); unit_pos = np.load(P["unit_rep_pos"])
    clus = lab[np.searchsorted(np.unique(unit_pos), unit_pos)]               # cluster of every pool domain
    return clus, np.load(P["s50_rep_pos"]), np.load(P["store_rowmap"])


def tm_segments(seq: str) -> tuple[int, float]:
    """Number of TM-helix-like segments (runs of 19-residue windows with mean KD >= threshold) and the max window mean."""
    w = AN["tm_window"]
    if len(seq) < w:
        return 0, float("nan")
    v = KD_TAB[np.frombuffer(seq.encode(), np.uint8)]
    c = np.concatenate([[0.0], np.cumsum(v, dtype=np.float64)]); m = (c[w:] - c[:-w]) / w
    ok = m >= AN["tm_kd_min"]
    return int(ok[0] + np.count_nonzero(ok[1:] & ~ok[:-1])), float(m.max())


def scan(src: str, keys: Path, out: Path, prog: str) -> subprocess.Popen:
    """Stream a large gzipped table through awk, keeping lines whose first field is in `keys` (one key per line)."""
    cmd = f"pigz -dc -p 4 {src} | awk -F'\\t' -v OFS='\\t' 'NR==FNR{{w[$1];next}} ($1 in w){{{prog}}}' {keys} - > {out}.tmp && mv {out}.tmp {out}"
    return subprocess.Popen(["bash", "-o", "pipefail", "-c", cmd])


def domain_table(hc: pd.DataFrame, clus, s50_pos, rows) -> pd.DataFrame:
    f = O / "domains.parquet"
    if f.exists():
        d = pd.read_parquet(f)
        if set(d.cluster.unique()) >= set(hc.cluster):
            return d
    pos = np.flatnonzero(np.isin(clus, hc.cluster.values)); pos = pos[s50_pos[pos] == pos]
    want = {int(r): i for i, r in enumerate(rows[pos])}
    ids, seqs, r = [None] * len(pos), [""] * len(pos), -1
    log(f"{len(pos):,} S50-representative domains; reading sequences")
    with open(P["aa_fasta"]) as fh:
        i = None
        for line in fh:
            if line[0] == ">":
                r += 1; i = want.get(r)
                if i is not None:
                    ids[i] = line[1:].split()[0]
            elif i is not None:
                seqs[i] += line.strip()
    miss = sum(x is None for x in ids)
    assert miss <= 0.001 * len(pos), f"{miss:,} domains not found in the sequence store"
    d = pd.DataFrame({"pos": pos, "row": rows[pos], "cluster": clus[pos], "id": ids})
    d["acc"] = d.id.str.split("-").str[1]
    tm = [tm_segments(s) for s in seqs]; d["seq_len"] = [len(s) for s in seqs]
    d["n_tm"] = [a for a, _ in tm]; d["max_kd"] = [b for _, b in tm]; del seqs
    log("hydropathy done; scanning the TED summary, InterPro and UniProt id mapping")
    SH.mkdir(parents=True, exist_ok=True)
    d.id.to_csv(SH / "ids.txt", index=False, header=False); pd.Series(d.acc.unique()).to_csv(SH / "acc.txt", index=False, header=False)
    jobs = [scan(AN["ted_summary"], SH / "ids.txt", SH / "ted.tsv", "print $1,$4,$5,$7,$11"),
            scan(AN["protein2ipr"], SH / "acc.txt", SH / "ipr.tsv", "if ($4 ~ /^(PF|G3DSA:)/) print $1,$4,$5,$6"),
            scan(AN["idmapping"], SH / "acc.txt", SH / "idm.txt", "print $1")]
    for j in jobs:
        assert j.wait() == 0, "a table scan failed"
    ted = pd.read_csv(SH / "ted.tsv", sep="\t", header=None, names=["id", "chopping", "nres", "plddt", "sse"]).drop_duplicates("id")
    assert len(ted) >= 0.999 * len(d), f"only {len(ted):,} of {len(d):,} domains found in the TED summary"
    d = d.merge(ted, on="id", how="left")
    d["in_uniprot"] = d.acc.isin(set(pd.read_csv(SH / "idm.txt", header=None)[0]))
    ipr = pd.read_csv(SH / "ipr.tsv", sep="\t", header=None, names=["acc", "sig", "s", "e"])
    seg = d[["id", "acc", "chopping"]].dropna().assign(chopping=lambda x: x.chopping.str.split("_")).explode("chopping")
    se = seg.chopping.str.extract(r"^(\d+)-(\d+)$"); seg["ss"], seg["se"] = pd.to_numeric(se[0]), pd.to_numeric(se[1])
    seg = seg.dropna(subset=["ss", "se"]).astype({"ss": np.int64, "se": np.int64})
    m = ipr.merge(seg[["id", "acc", "ss", "se"]], on="acc")
    m["inside"] = (np.minimum(m.e, m.se) - np.maximum(m.s, m.ss) + 1).clip(lower=0)
    m = m.groupby(["id", "sig", "s", "e"], as_index=False).inside.sum()
    m = m[m.inside >= AN["ipr_domain_overlap"] * (m.e - m.s + 1)]
    m["db"] = np.where(m.sig.str.startswith("PF"), "pfam", "g3d"); m["sig"] = m.sig.str.removeprefix("G3DSA:")
    sigs = m.drop_duplicates(["id", "sig"]).sort_values(["id", "db", "sig"]).groupby(["id", "db"]).sig.agg(" ".join).unstack()
    d = d.merge(sigs.reindex(columns=["pfam", "g3d"]), left_on="id", right_index=True, how="left")
    d[["pfam", "g3d"]] = d[["pfam", "g3d"]].fillna("")
    d.to_parquet(f); subprocess.run(["rm", "-rf", str(SH)])
    log(f"domain table: {len(d):,} domains; in UniProtKB {d.in_uniprot.mean():.1%}; TED summary {d.nres.notna().mean():.1%}")
    return d


def summarise(d: pd.DataFrame, key: str) -> pd.DataFrame:
    """Per-key summary of S50-representative domains."""
    g = d.groupby(key)
    tm1, tm2 = (d.n_tm >= 1).groupby(d[key]).mean(), (d.n_tm >= 2).groupby(d[key]).mean()
    s = pd.DataFrame({"s50_reps": g.size(), "median_nres": g.nres.median(), "median_plddt": g.plddt.median(),
                      "median_sse": g.sse.median(), "tm_frac": tm1, "tm2_frac": tm2, "in_uniprot": g.in_uniprot.sum()})
    u = d[d.in_uniprot]
    for db in ["pfam", "g3d"]:
        has = u[u[db] != ""]; s[f"{db}_frac"] = (has.groupby(key).size() / s.in_uniprot).fillna(0)
        e = has[[key, db]].assign(**{db: has[db].str.split()}).explode(db)
        top = e.groupby([key, db]).size().rename("n").reset_index().sort_values([key, "n", db], ascending=[True, False, True])
        top = top.drop_duplicates(key).set_index(key)
        s[f"top_{db}"] = top[db]; s[f"top_{db}_share"] = (top.n / s.in_uniprot).fillna(0)
        s[f"{db}_dominant"] = (s.in_uniprot >= 2) & (s[f"top_{db}_share"] >= DOM)
    s["top_pfam"] = s.top_pfam.fillna(""); s["top_g3d"] = s.top_g3d.fillna("")
    s["tm_like"] = s.tm_frac >= DOM
    return s


def taxonomy(clus, rows, keymap: pd.Series, name: str) -> pd.DataFrame:
    """Taxonomic spread over all member domains; keymap: cluster -> key."""
    pos = np.flatnonzero(np.isin(clus, keymap.index.values))
    tax = np.load(AN["taxid_store"], mmap_mode="r")[rows[pos]]
    lin = pd.read_csv(AN["taxid_lineage"], sep="\t", usecols=["taxid", "superkingdom", "phylum", "genus"]).drop_duplicates("taxid")
    lin = lin.set_index("taxid").astype("category")
    t = pd.DataFrame({name: keymap.reindex(clus[pos]).values, "taxid": tax})
    t = t.join(lin, on="taxid")
    g = t.groupby(name, observed=True)
    sk = t[[name, "superkingdom"]].dropna().drop_duplicates().sort_values([name, "superkingdom"])
    return pd.DataFrame({"n_superkingdoms": g.superkingdom.nunique(), "n_phyla": g.phylum.nunique(), "n_genera": g.genus.nunique(),
                         "superkingdoms": sk.groupby(name).superkingdom.agg(lambda s: ",".join(map(str, s)))})


def struct_search(db: str, units: np.ndarray, rp: pd.DataFrame) -> pd.DataFrame:
    """Containment-rule hits of the given representative units against one reference database (cached, resumable)."""
    cfg = AN["dbs"][db]; f, fu = O / f"struct_{db}.parquet", O / f"struct_{db}_units.npy"
    old = pd.read_parquet(f) if f.exists() else None; done = np.load(fu) if fu.exists() else np.array([], np.int64)
    todo = np.setdiff1d(units, done)
    if not len(todo):
        return old
    names = [l.rstrip("\n") for l in open(P["unit_reps"])]
    key = {}
    for l in open(P["unit_structdb"] + ".lookup"):
        k, nm, _ = l.split("\t", 2); key[nm.removesuffix(".pdb").removesuffix(".cif")] = k
    unit_of = {names[u]: int(u) for u in todo}; clus_of = dict(zip(rp.unit, rp.cluster))
    subprocess.run(["rm", "-rf", str(SH)]); SH.mkdir(parents=True)
    tdb = cfg["db"]
    if cfg.get("subset_prefix"):                     # e.g. CATH class 4 from the SSG5 library
        ks = [l.split("\t")[0] for l in open(tdb + ".lookup") if l.split("\t")[1].startswith(cfg["subset_prefix"])]
        open(SH / "tkeys.txt", "w").write("\n".join(ks) + "\n")
        for suf in ["", "_ss", "_ca", "_h"]:
            sh(FS, "createsubdb", SH / "tkeys.txt", tdb + suf, SH / f"t{suf}", "--subdb-mode", "1", "-v", "1")
        tdb = str(SH / "t")
    log(f"{db}: {len(todo):,} queries against {sum(1 for _ in open(tdb + '.index')):,} targets")
    parts = []
    qk = sorted({key[names[u]] for u in todo}, key=int)
    for k0 in range(0, len(qk), 300_000):
        for p in SH.glob("q*"):
            subprocess.run(["rm", "-rf", str(p)])
        open(SH / "qkeys.txt", "w").write("\n".join(qk[k0:k0 + 300_000]) + "\n")
        for suf in ["", "_ss", "_ca", "_h"]:
            sh(FS, "createsubdb", SH / "qkeys.txt", P["unit_structdb"] + suf, SH / f"q{suf}", "--subdb-mode", "1", "-v", "1")
        sh(FS, "search", SH / "q", tdb, SH / "qaln", SH / "qtmp", "-s", cfg["sensitivity"], "-e", "10", "--max-seqs", "1000", "-a",
           "--threads", TH, "-v", "1")
        sh(FS, "convertalis", SH / "q", tdb, SH / "qaln", SH / "qaln.m8", "--format-output", COLS, "--threads", TH, "-v", "1")
        sh("bash", "-c", f"awk -F'\\t' 'BEGIN{{OFS=\"\\t\"}} {{qc=($6-$5+1)/$7; tc=($9-$8+1)/$10; "
                         f"if ((qc>={COV} && $3>={TM}) || (tc>={COV} && $4>={TM})) print $1,$2,$3,$4,qc,tc,$11,$12}}' "
                         f"{SH}/qaln.m8 > {SH}/qpass.tsv")
        x = pd.read_csv(SH / "qpass.tsv", sep="\t", header=None, names=["q", "target", "qtm", "ttm", "qcov", "tcov", "evalue", "alnlen"],
                        dtype={"q": str, "target": str})
        parts.append(x); log(f"{db} chunk {k0 // 300_000}: {len(x):,} passing hits")
    x = pd.concat(parts, ignore_index=True)
    strip = lambda s: s.str.replace(r"\.(pdb|cif|gz)$", "", regex=True)
    x["unit"] = strip(x.q).map(unit_of); x["target"] = strip(x.target)
    assert x.unit.notna().all(), "query names not mapping to units"
    x = x.drop(columns="q").assign(unit=lambda y: y.unit.astype(np.int64)); x["cluster"] = x.unit.map(clus_of)
    x["symmetric"] = (np.maximum(x.qtm, x.ttm) >= TM) & (np.minimum(x.qcov, x.tcov) >= COV)
    x["best_tm"] = np.maximum(np.where(x.qcov >= COV, x.qtm, 0), np.where(x.tcov >= COV, x.ttm, 0))
    x = pd.concat([old, x], ignore_index=True) if old is not None else x
    x.to_parquet(str(f) + ".tmp"); os.rename(str(f) + ".tmp", f)
    np.save(str(fu) + ".tmp.npy", np.union1d(done, todo)); os.rename(str(fu) + ".tmp.npy", fu)
    subprocess.run(["rm", "-rf", str(SH)])
    return x


def label_targets(db: str, x: pd.DataFrame) -> pd.Series:
    if db == "cath4":
        return x.target.str.split("__").str[0]
    if db == "pdb":
        return x.target.str[:4]
    if db == "ecod":
        e = pd.read_csv(AN["ecod_domains"], sep="\t", comment="#", header=None, usecols=[0, 3, 10], names=["uid", "f_id", "h_name"],
                        dtype=str)
        e = e[e.uid.str.isdigit()]; lab = dict(zip(e.uid.astype(int), e.f_id + ":" + e.h_name.fillna("")))
        out = x.target.str.extract(r"(\d+)")[0].astype(float).map(lambda v: lab.get(int(v)) if v == v else None)
        assert out.notna().mean() > 0.99 or not len(x), f"ECOD targets not mapping ({out.notna().mean():.1%})"
        return out
    return x.target


def main() -> None:
    hc = pd.read_parquet(W / "s4_homology/clusters_step4.parquet"); g = pd.read_parquet(W / "s4_homology/final_groups.parquet")
    clus, s50_pos, rows = pool_map()
    d = domain_table(hc, clus, s50_pos, rows)
    # cluster level (all clusters) and group level (final groups: unassigned clusters merged)
    ca = summarise(d, "cluster").join(taxonomy(clus, rows, pd.Series(hc.cluster.values, index=hc.cluster.values), "cluster"))
    un = hc[hc.status == "unassigned"]; gkey = pd.Series(un.group.astype(int).values, index=un.cluster.values)
    d["group"] = d.cluster.map(gkey)
    ga = summarise(d[d.group.notna()].assign(group=lambda y: y.group.astype(int)), "group").join(taxonomy(clus, rows, gkey, "group"))
    # one pass over the store ids: the sequence store and the id list (taxid order) must agree; TED novel-fold set members
    nf = set(pd.read_csv(AN["ted_novel_folds_ids"], sep="\t", header=None, usecols=[0])[0])
    chk = dict(zip(d.row.values[:: max(1, len(d) // 20000)], d.id.values[:: max(1, len(d) // 20000)])); bad, nf_rows = 0, []
    for i, l in enumerate(open(AN["store_ids"])):
        l = l.rstrip("\n")
        if l in nf:
            nf_rows.append(i)
        if i in chk and chk[i] != l:
            bad += 1
    assert bad == 0, f"sequence store and store ids disagree at {bad} of {len(chk)} checked rows"
    nf_rows = np.array(nf_rows, np.int64); p = np.searchsorted(rows, nf_rows); ok = p < len(rows)
    ok[ok] = rows[p[ok]] == nf_rows[ok]; p = p[ok]                           # pool positions of TED novel-fold domains
    nf_c = pd.Series(clus[p]).value_counts()
    ca["tednf_members"] = nf_c.reindex(ca.index).fillna(0).astype(int)
    nf_g = nf_c[nf_c.index.isin(gkey.index)]; nf_g.index = gkey.reindex(nf_g.index).values
    ga["tednf_members"] = nf_g.groupby(level=0).sum().reindex(ga.index).fillna(0).astype(int)
    # structural matches of the representatives of clusters in novel groups
    rp = pd.read_parquet(W / "s3_cathfold/reps.parquet")
    nov = g[g.status == "novel"]; kmin = args.struct_min_s50 or PAR["report_min_s50"]
    qcl = set(un.cluster[un.group.isin(set(nov.group[nov.s50 >= kmin]))]); units = np.unique(rp.unit[rp.cluster.isin(qcl)].values)
    struct = {}
    for db in [s for s in args.struct.split(",") if s]:
        x = struct_search(db, units, rp); x = x[x.cluster.isin(qcl)].copy(); x["label"] = label_targets(db, x)
        best = x.sort_values(["cluster", "best_tm"], ascending=[True, False]).drop_duplicates("cluster").set_index("cluster")
        ca[f"{db}_match"] = ca.index.isin(best.index); ca[f"{db}_best"] = best.label.reindex(ca.index); ca[f"{db}_tm"] = best.best_tm.reindex(ca.index)
        bg = best.assign(group=best.index.map(gkey)).sort_values("best_tm", ascending=False).drop_duplicates("group").set_index("group")
        ga[f"{db}_match"] = ga.index.isin(bg.index); ga[f"{db}_best"] = bg.label.reindex(ga.index); ga[f"{db}_tm"] = bg.best_tm.reindex(ga.index)
        # covered: >= fold_cov of the novel domain aligned with TM >= fold_tm normalised by it (the domain itself is in the
        # reference); `match` (containment either way) also counts a small reference domain lying inside the novel domain
        cov_cl = set(x.cluster[(x.qcov >= COV) & (x.qtm >= TM)])
        ca[f"{db}_covered"] = ca.index.isin(cov_cl); ga[f"{db}_covered"] = ga.index.isin({gkey[c] for c in cov_cl})
        searched = ga.index.isin(set(nov.group[nov.s50 >= kmin]))
        for col in [f"{db}_match", f"{db}_covered"]:
            ga[col] = ga[col].astype("boolean"); ga.loc[~searched, col] = pd.NA      # not searched
        struct[db] = int(len(units))
    ca = hc[["name", "cluster", "status", "s50", "domains", "sf", "group"]].join(ca, on="cluster")
    ga = g[["group", "status", "clusters", "s50", "domains", "novel_fold", "known_link_to"]].join(ga, on="group")
    ca.to_parquet(O / "clusters_annot.parquet"); ga.to_parquet(O / "groups_annot.parquet")
    # tier table: novel groups, with known clusters as a baseline (precedent definition in s6_tiers.py)
    tab = tier_table(ga, ca, TIERS); tab.to_csv(O / "annot_tiers.tsv", sep="\t", index=False)
    stats = {"s50_rep_domains": len(d), "in_uniprot": float(d.in_uniprot.mean()), "ted_summary_found": float(d.nres.notna().mean()),
             "struct_queries": struct, "struct_min_s50": kmin, "tednf_member_domains_in_pool": int(len(p))}
    json.dump(stats, open(O / "annot_stats.json", "w"), indent=1)
    print(tab.to_string(index=False), flush=True); log(f"DONE {stats}")


if __name__ == "__main__":
    main()
