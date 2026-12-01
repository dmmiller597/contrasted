#!/bin/bash
# Quality checks after the main run, in order (each resumable; finished parts are skipped):
#   qc_known_search  known cluster HMMs vs all cluster HMMs (hhblits_omp)       -> s4_homology/hits_known.tsv.gz
#   qc_purity        merge rule applied among known clusters; superfamily purity -> qc_purity/purity.json
#   sensitivity      control at 0.35 and reruns at 0.30 / 0.40, all at >= 5 S50 -> sensitivity/compare.tsv
# Usage: run_qc.sh CONFIG
set -euo pipefail
CFG=$(readlink -f $1); C=$(dirname $(readlink -f $0))
j() { python3 -c "import json,sys; c=json.load(open('$CFG')); print(eval(sys.argv[1]))" "$1"; }
W=$(j 'c["paths"]["work"]'); PY=$(j 'c["tools"]["python"]'); cd $W
step() {
  local name=$1; shift
  if [ -f done/$name ]; then echo "[qc] $name already done"; return; fi
  echo "[qc $(date +%F' '%T)] $name start"
  if ! "$@" > logs/$name.log 2>&1; then echo "[qc $(date +%F' '%T)] $name FAILED"; tail -20 logs/$name.log; exit 1; fi
  touch done/$name; echo "[qc $(date +%F' '%T)] $name done"
}
step qc_known_search $PY $C/s4_omp.py $CFG known
step qc_purity       $PY $C/qc_purity.py $CFG
step sens_setup      $PY $C/sens_setup.py $CFG
for t in $(j '" ".join(str(x) for x in [c["params"]["merge_threshold"], *c["params"]["sensitivity_thresholds"]])'); do
  echo "[qc $(date +%F' '%T)] sensitivity t=$t"
  bash $C/run_pipeline.sh $W/sensitivity/t${t}_s5/config.json
  rm -rf $(j 'c["resources"]["shm"]')-t${t//./}s5   # this run's /dev/shm folder
done
step sens_compare    $PY $C/sens_compare.py $CFG
echo "[qc $(date +%F' '%T)] ALL DONE"
