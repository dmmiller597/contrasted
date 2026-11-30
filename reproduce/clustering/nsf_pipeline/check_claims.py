import json, pandas as pd, numpy as np
g=pd.read_parquet("s6_annotate/groups_annot.parquet"); n=g[g.status=="novel"]
for k in [5,20]:
    s=n[n.s50>=k]
    st=s.ecod_covered|s.pdb_covered|s.cath4_covered
    nop_g3d=(~(st|s.g3d_dominant|s.tm_like)).sum(); nop=(~(st|s.tm_like))
    nf=s[s.novel_fold]; nfst=nf.ecod_covered|nf.pdb_covered
    print(f">={k}: novel {len(s)} no_prec(with g3d) {nop_g3d} no_prec(no g3d) {nop.sum()} | no_prec&novel_fold {(nop&s.novel_fold).sum()}"
          f" | novel_fold {len(nf)} ecod|pdb {nfst.mean():.3f} domains share {nf.domains[nfst].sum()/nf.domains.sum():.3f}")
top=n.sort_values("s50",ascending=False).head(10); print("top10 novel_fold:",top.novel_fold.sum(),"ecod|pdb:",(top.ecod_covered|top.pdb_covered).sum())
p=json.load(open("qc_purity/purity.json"))
for r in ["reciprocal","oneway"]: print(r,{k:round(v["purity_clusters"],3) for k,v in p[r]["purity"].items()},p[r]["largest_group_clusters"],p[r]["splitting_after_merge"])
q=pd.read_parquet("qc_purity/groups.parquet"); gs=q.groupby("group_reciprocal").s50.sum()
print("groups recip",q.group_reciprocal.nunique(),"oneway",q.group_oneway.nunique())
for k in [5,20]:
    sub=q[q.group_reciprocal.map(gs)>=k]; per=sub.groupby("sf").group_reciprocal.nunique()
    print(f">={k} groups/SF mean {per.mean():.2f} median {per.median():.1f} n_sf {len(per)}  quantiles",per.quantile([.25,.5,.75,.9,.99]).round(1).tolist())
    # SF size (total s50) vs splitting
    sz=sub.groupby("sf").s50.sum(); d=pd.DataFrame({"per":per,"sz":sz}); d["bin"]=pd.qcut(d.sz,4)
    print(d.groupby("bin",observed=True).per.agg(["mean","median","size"]).round(2))
    # size-matched: weight known SF groups by s50-size distribution of no_prec groups -> mean group s50 per SF
