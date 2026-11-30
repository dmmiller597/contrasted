import json, numpy as np, pandas as pd
G = "/SAN/orengolab/cath_plm/contrasted/ted_v6/unassigned_protocol_v1/nsf_pipeline_2026-11-19/gate1/"
H50 = set(json.load(open("/SAN/orengolab/cath_plm/contrasted/ted_v6/unassigned_protocol_v1/cath_bench_2026-11-18/inputs.json"))["h50_sfs"])
m = pd.read_parquet(G + "gate1_clusters.parquet"); x = pd.read_parquet(G + "s3_hits.parquet"); y = pd.read_parquet(G + "s4_hits_all.parquet")
y = y[(y.prob >= 95) & (np.maximum(y.qc, y.tc) >= .7) & ~y.sf.isin(H50)].copy(); y["cluster"] = y["query"].map(dict(zip(m.name, m.cluster)))
fset = set(zip(x.cluster, x.sf)); y["fold"] = [(c, s) in fset for c, s in zip(y.cluster, y.sf)]
f = y[y.fold]; top = f.groupby("query").prob.transform("max")
t = f[f.prob == top].groupby("query").sf.nunique()
print("known-candidate clusters:", f["query"].nunique(), "| with >1 SF tied at the top probability:", int((t > 1).sum()))
def classify(order, asc):
    z = y.sort_values(order, ascending=asc, kind="mergesort")
    kn = z[z.fold].drop_duplicates("query").set_index("query"); rel = z[~z["query"].isin(kn.index)].drop_duplicates("query").set_index("query")
    st = pd.Series("unassigned", index=m.name); st[st.index.isin(rel.index)] = "related"; st[st.index.isin(kn.index)] = "known"
    sf = pd.concat([kn.sf, rel.sf]).reindex(m.name).values; bg = ~m.heldout.values; s = st.values
    return ((s[bg] == "known") & (sf[bg] == m.maj_sf.values[bg])).mean(), ((s[bg] == "known") & (sf[bg] != m.maj_sf.values[bg])).sum(), np.isin(s[~bg], ["known", "related"]).sum()
for name, o, a in [("prob only (as run)", ["prob"], [False]), ("prob, then E-value, then cols", ["prob", "evalue", "cols"], [False, True, False])]:
    c, w, fk = classify(o, a); print(f"{name:32s} background correct {c:.2%}  wrong-SF known {w}  held-out false known {fk}")
