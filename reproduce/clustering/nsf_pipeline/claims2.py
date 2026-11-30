import pandas as pd, numpy as np, sys
sys.path.insert(0,"code"); from s6_tiers import no_precedent, tf
ga=pd.read_parquet("s6_annotate/groups_annot.parquet"); n=ga[ga.status=="novel"].copy(); n["np_"]=no_precedent(n)
ch=pd.read_parquet("s6_chopping_audit/novel_group_chopping.parquet").set_index("group")
for k in [5,20]:
    s=n[(n.s50>=k)&n.np_]
    print(f">={k} no_prec n={len(s)} median nres {s.median_nres.median()} plddt {s.median_plddt.median():.1f} sse {s.median_sse.median()} genera {s.n_genera.median()} superkingdoms {s.n_superkingdoms.median()}"
          f" | >=2 kingdoms {(s.n_superkingdoms>=2).mean():.2f} all3 {(s.n_superkingdoms>=3).mean():.2f} | multi-cluster {(s.clusters>=2).mean():.2f} | median clusters {s.clusters.median()}")
    a=n[n.s50>=k]; print(f"   all novel >= {k}: sk>=2 {(a.n_superkingdoms>=2).mean():.2f}, ecod|pdb|cath4 {(~no_precedent(a) & ~tf(a.tm_like)).mean():.3f}, precedent share {1-a.np_.mean()-tf(a.tm_like&~(a.np_)).mean():.3f}")
# candidate exemplars: no_prec >=20, novel fold, multi-cluster, >=2 superkingdoms, clean boundary, high plddt
s=n[(n.s50>=20)&n.np_].join(ch[["any_straddling","any_near_miss","any_fold_asym"]],on="group")
s["clean"]=~s.any_straddling&~s.any_near_miss&~s.any_fold_asym
c=s[s.clean&s.novel_fold&(s.clusters>=2)&(s.n_superkingdoms>=2)&(s.median_plddt>=85)].sort_values("s50",ascending=False)
print("exemplar pool:",len(c)); print(c.head(15)[["group","clusters","s50","domains","median_nres","median_plddt","median_sse","superkingdoms","n_phyla","top_pfam","top_pfam_share","pfam_frac","tednf_best","tednf_members","ecod_tm","pdb_tm","in_uniprot"]].to_string(index=False))
for g in [23,76,190,117,319,442]:
    r=n[n.group==g]
    if len(r): r=r.iloc[0]; print(g, r.clusters, r.s50, r.superkingdoms, r.top_pfam, round(r.top_pfam_share,2), "tednf", r.tednf_best, r.tednf_members, "np", r.np_)
