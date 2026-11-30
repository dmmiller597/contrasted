#!/bin/bash
# Smoke rerun of steps 4-6 on the 2,000 largest putative superfamilies of the smoke work directory (steps 1-3 done).
set -euo pipefail
trap 'echo "[smoke2] FAILED at line $LINENO: $BASH_COMMAND (exit $?)" >&2' ERR
P=/SAN/orengolab/cath_plm/contrasted/ted_v6/unassigned_protocol_v1/nsf_pipeline_2026-11-19; C=$P/code; CF=$P/smoke/config_smoke.json
PY=/SAN/orengolab/functional-families/contrasted/.venv/bin/python
export NSF_LIMIT=2000 NSF_THREADS=${NSF_THREADS:-32}
t() { echo "[smoke2 $(date +%T)] $*"; }
t build;    bash $C/s4_build.sh $CF
t tedlh;    $PY $C/s4_omp.py $CF tedlh
t classify; $PY $C/s4c_classify.py $CF
t clusters; $PY $C/s4_omp.py $CF clusters
t merge;    $PY $C/s4d_merge.py $CF
t report;   $PY $C/s5_report.py $CF
t "SMOKE2 DONE"
