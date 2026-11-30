#!/bin/bash
# Smoke test of the pipeline on the 5 finished search chunks: steps 1-2 on everything, steps 3-5 on the 2,000 largest
# putative superfamilies (NSF_LIMIT). Separate work directory; the real run is untouched.
set -euo pipefail
trap 'echo "[smoke] FAILED at line $LINENO: $BASH_COMMAND (exit $?)" >&2' ERR
P=/SAN/orengolab/cath_plm/contrasted/ted_v6/unassigned_protocol_v1/nsf_pipeline_2026-11-19; C=$P/code; SM=$P/smoke
until grep -q "DONE\|chunks converted" $P/logs/s1_convert.log; do sleep 30; done
mkdir -p $SM/edges $SM/s1_pairs
for k in 0 1 2 3 4; do ln -sf /SAN/orengolab/cath_plm/contrasted/ted_v6/unassigned_protocol_v1/pool_graph_2026-11-18/edges/chunk_$k.tsv.gz $SM/edges/; ln -sf $P/s1_pairs/chunk_$k.npz $SM/s1_pairs/; done
python3 - <<PYEOF
import json; c = json.load(open("$C/config.json"))
c["paths"]["work"] = "$SM"; c["paths"]["fold_pairs_dir"] = "$SM/edges"; c["resources"]["shm"] = "/dev/shm/dmiller-nsf-smoke"
c["resources"]["threads"] = 64
json.dump(c, open("$SM/config_smoke.json", "w"), indent=1)
PYEOF
PY=/SAN/orengolab/functional-families/contrasted/.venv/bin/python; CF=$SM/config_smoke.json
t() { echo "[smoke $(date +%T)] $*"; }
t s1; CUDA_VISIBLE_DEVICES=6 $PY $C/s1_pairs.py $CF
t s2; $PY $C/s2_merge.py $CF
t s3; NSF_LIMIT=2000 $PY $C/s3_cathfold.py $CF
t s4; NSF_LIMIT=2000 bash $C/s4_homology.sh $CF
t s5; $PY $C/s5_report.py $CF
t "SMOKE DONE"
