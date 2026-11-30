import json, numpy as np, pandas as pd
G = "/SAN/orengolab/cath_plm/contrasted/ted_v6/unassigned_protocol_v1/nsf_pipeline_2026-11-19/gate1/"
m = pd.read_parquet(G + "gate1_clusters.parquet"); ho = m[m.heldout]
lost = ho.groupby("maj_sf").status.apply(lambda s: (s != "unassigned").all())
print(f"held-out SFs: {len(lost)}; completely lost (every cluster known/related): {int(lost.sum())}")
y = pd.read_parquet(G + "s4_hits_all.parquet")
H50 = set(json.load(open("/SAN/orengolab/cath_plm/contrasted/ted_v6/unassigned_protocol_v1/cath_bench_2026-11-18/inputs.json"))["h50_sfs"])
y = y[(y.prob >= 95) & (np.maximum(y.qc, y.tc) >= .7) & ~y.sf.isin(H50)]
fk = ho[ho.status != "unassigned"]
d = y[y["query"].isin(fk.name)].sort_values(["prob", "evalue"], ascending=[False, True]).drop_duplicates("query").set_index("query")
d = d.reindex(fk.name)
d["maj_sf"] = fk.set_index("name").maj_sf; d["same_topology"] = [a.rsplit(".", 1)[0] == b.rsplit(".", 1)[0] for a, b in zip(d.maj_sf, d.sf)]
d["alnres"] = d.qend - d.qstart + 1
print(d[["maj_sf", "sf", "prob", "evalue", "qc", "tc", "alnres", "qlen", "tlen", "same_topology"]].to_string())
print("E-value range:", d.evalue.min(), d.evalue.max(), "| min aligned columns:", d.alnres.min(), "| same topology:", int(d.same_topology.sum()), "of", len(d))
print("lost SFs:", sorted(lost.index[lost]))
