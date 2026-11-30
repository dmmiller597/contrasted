import pandas as pd, numpy as np
O="s6_chopping_audit/"
c=pd.read_parquet(O+"cluster_chopping.parquet"); ng=pd.read_parquet(O+"novel_group_chopping.parquet")
np20=ng[ng.no_precedent&(ng.s50>=20)]
cu=c[c.status=="unassigned"].copy(); cu["group"]=cu.group.astype(int)
x=cu[cu.group.isin(np20.group)]
print("no_prec>=20 clusters by flag:", x.chop_flag.value_counts().to_dict())
print("fold_direction:", x.fold_direction.value_counts().to_dict())
print("ecod_symmetric among fold_asym:", x[x.chop_flag=="fold_only_asymmetric"].ecod_symmetric.value_counts(dropna=False).to_dict())
g=np20.assign(clean=~np20.any_straddling & ~np20.any_near_miss)
print("no_prec>=20: clean of straddle+near-miss", int(g.clean.sum()), "| also no fold-asym", int((g.clean&~g.any_fold_asym).sum()))
print("frac_domains_flagged>=0.5:", int((np20.frac_domains_flagged>=0.5).sum()))
# fold-asym groups vs novel_fold
print(pd.crosstab(np20.novel_fold, np20.any_fold_asym))
for n in ["C3","C34"]:
    print(c[c.name==n][["name","status","chop_flag","n_tiles","top_tile_sf","top_tile_qcov","top_tile_tcov","borderline_near_miss","near_miss_sf","near_miss_prob","near_miss_qcov","near_miss_tcov","fold_direction","ecod_symmetric","rep_domain"]].to_string())
t=pd.read_csv(O+"top_chopping_sfs.tsv",sep="\t")
for m,d in t.groupby("mode"): print(m); print(d.head(5)[["sf","clusters","domains","median_qcov","median_tcov","dominant_tpos","example_cluster","example_domain"]].to_string(index=False))
print("rep_domain missing:", c.rep_domain.isna().mean())
near=x[x.borderline_near_miss].near_miss_sf.value_counts().head(8); print("near-miss SFs in no_prec>=20:", near.to_dict())
