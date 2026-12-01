"""Re-classify the Gate-1 benchmark under coverage-rule variants (no new searches)."""

import sys as _sys
from pathlib import Path as _Path

_sys.path.insert(0, str(_Path(__file__).resolve().parents[3]))  # repository root
from reproduce.paths import SAN_PLM  # noqa: E402  (set in .env)
import json, numpy as np, pandas as pd
G = f"{SAN_PLM}/ted_v6/unassigned_protocol_v1/nsf_pipeline_2026-11-19/gate1/"
H50 = set(json.load(open(f"{SAN_PLM}/ted_v6/unassigned_protocol_v1/cath_bench_2026-11-18/inputs.json"))["h50_sfs"])
m = pd.read_parquet(G + "gate1_clusters.parquet")[["name", "cluster", "maj_sf", "heldout", "n"]]
x = pd.read_parquet(G + "s3_hits.parquet"); y = pd.read_parquet(G + "s4_hits_all.parquet")
y = y[(y.prob >= 95) & ~y.sf.isin(H50)].copy(); y["cluster"] = y["query"].map(dict(zip(m.name, m.cluster)))
fold_rules = {"either": ((x.qcov >= .7) & (x.qtm >= .5)) | ((x.tcov >= .7) & (x.ttm >= .5)),
              "both": (np.maximum(x.qtm, x.ttm) >= .5) & (np.minimum(x.qcov, x.tcov) >= .7),
              "cluster": (x.qcov >= .7) & (x.qtm >= .5)}
prof_rules = {"either": np.maximum(y.qc, y.tc) >= .7, "both": np.minimum(y.qc, y.tc) >= .7, "cluster": y.qc >= .7}
rows = []
for fr, fm in fold_rules.items():
    fset = set(zip(x.cluster[fm], x.sf[fm]))
    for pr, pm in prof_rules.items():
        z = y[pm].copy(); z["fold"] = [(c, s) in fset for c, s in zip(z.cluster, z.sf)]; z = z.sort_values("prob", ascending=False)
        kn = z[z.fold].drop_duplicates("query").set_index("query"); rel = z[~z["query"].isin(kn.index)].drop_duplicates("query").set_index("query")
        st = pd.Series("unassigned", index=m.name); st[st.index.isin(rel.index)] = "related"; st[st.index.isin(kn.index)] = "known"
        sf = pd.concat([kn.sf, rel.sf]).reindex(m.name).values
        ho = m.heldout.values; s = st.values
        fk = int(np.isin(s[ho], ["known", "related"]).sum()); bg = ~ho
        rows.append({"fold": fr, "profile": pr, "heldout_false_known": f"{fk}/{ho.sum()} ({fk / ho.sum():.1%})",
                     "  of which same topology": int(sum(1 for a, b, k in zip(m.maj_sf[ho], sf[ho], s[ho]) if k != "unassigned" and isinstance(b, str) and a.rsplit(".", 1)[0] == b.rsplit(".", 1)[0])),
                     "bg_known_correct": f"{((s[bg] == 'known') & (sf[bg] == m.maj_sf.values[bg])).mean():.1%}",
                     "bg_leak_to_unassigned": f"{(s[bg] == 'unassigned').mean():.1%}",
                     "novel_fold_heldout": int(sum(1 for c in m.cluster[ho] if c not in set(x.cluster[fm])))})
print(pd.DataFrame(rows).to_string(index=False))
