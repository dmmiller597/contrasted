import json, os, sys
E = "/SAN/orengolab/cath_plm/contrasted/data/external_2026-10"; U = "/SAN/orengolab/cath_plm/contrasted/ted_v6"
AN = {"ted_summary": "/SAN/orengolab/cath_plm/contrasted/novel_sf_v4/00_inputs/ted_365m.domain_summary.cath.globularity.taxid.tsv.gz",
      "protein2ipr": f"{E}/protein2ipr.dat.gz", "idmapping": f"{E}/idmapping_selected.tab.gz",
      "taxid_store": f"{U}/unassigned_protocol_v1/natcomms_v3_2026-11-08/arrays/taxid.npy",
      "taxid_lineage": f"{U}/unassigned_protocol_v1/natcomms_v3_2026-11-08/arrays/taxid_lineage.tsv",
      "store_ids": f"{U}/projected_s20_seed40/ids.txt",
      "ted_novel_folds_ids": f"{E}/ted_novel_folds_set.domain_summary.tsv.gz", "ecod_domains": f"{E}/ecod.latest.domains.txt",
      "dbs": {"tednf": {"db": f"{E}/foldseek_dbs/ted_novel_folds/db/ted_novel", "sensitivity": 9.5},
              "cath4": {"db": f"{E}/foldseek_dbs/cath_ssg5/cath_ssg5_fs_db", "subset_prefix": "4.", "sensitivity": 9.5},
              "ecod": {"db": f"{E}/foldseek_dbs/ecod_f40/ecod_f40", "sensitivity": 7.5},
              "pdb": {"db": f"{E}/foldseek_dbs/pdb/pdb_fs_db", "sensitivity": 7.5}},
      "tm_window": 19, "tm_kd_min": 1.6, "dominant_share": 0.5, "ipr_domain_overlap": 0.5}
for f in sys.argv[1:]:
    c = json.load(open(f)); c["annotation"] = AN
    s = json.dumps(c, indent=1); json.loads(s)
    open(f + ".new", "w").write(s + "\n"); os.replace(f + ".new", f); print("updated", f)
