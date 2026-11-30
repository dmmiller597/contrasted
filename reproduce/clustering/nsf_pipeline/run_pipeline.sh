#!/bin/bash
# Novel-superfamily protocol, end to end. Every step writes a done-marker in WORK/done; rerunning skips finished steps.
# Delete WORK/done/<step> (and the step's outputs) to redo a step. All parameters and paths are in config.json.
#   s1_search  one Foldseek search of unit representatives against each other (fold-matched pairs; CPU)
#   s1_pairs   fold-matched pairs -> unit indices + ContrasTED distances (GPU)
#   s2_merge   average linkage at the merge threshold and the sensitivity thresholds (C++, in parallel)
#   s3_fold      structural match to CATH S95, containment rule (Foldseek)
#   s4_build     one TEDLH-style HMM per putative superfamily; cluster HMM database
#   s4_tedlh     all cluster HMMs vs all TEDLH HMMs (hhblits_omp)
#   s4_classify  known / related / unassigned (containment against CATH)
#   s4_clusters  unassigned cluster HMMs vs all cluster HMMs (hhblits_omp)
#   s4_merge     reciprocal merges of unassigned clusters; links to known/related clusters
#   s5_report    tiers and tables
#   s6_annotate annotations of novel groups (quality, membrane, Pfam/Gene3D, taxa, TED novel folds, CATH class 4, ECOD F40, PDB); no status changes
# Usage: run_pipeline.sh CONFIG [first_step]
set -euo pipefail
CFG=$(readlink -f $1); C=$(dirname $(readlink -f $0))   # helper scripts live next to this script
j() { python3 -c "import json,sys; c=json.load(open('$CFG')); print(eval(sys.argv[1]))" "$1"; }
W=$(j 'c["paths"]["work"]'); PY=$(j 'c["tools"]["python"]'); GPU=$(j 'c["resources"]["gpus"][0]'); TH=$(j 'c["resources"]["threads"]')
mkdir -p $W/done $W/logs
step() {
  local name=$1; shift
  if [ -f $W/done/$name ]; then echo "[pipeline] $name already done"; return; fi
  echo "[pipeline $(date +%F' '%T)] $name start"
  if ! "$@" > $W/logs/$name.log 2>&1; then
    echo "[pipeline $(date +%F' '%T)] $name FAILED; last lines of $W/logs/$name.log:"; tail -20 $W/logs/$name.log; exit 1
  fi
  touch $W/done/$name; echo "[pipeline $(date +%F' '%T)] $name done"
}
FOLD=$(j 'c["paths"]["fold_pairs_dir"]')
if pgrep -f "s1_search.sh|pool_search.sh" >/dev/null; then echo "[pipeline] a Foldseek search is already running on this machine; wait for it to finish"; exit 1; fi
if pgrep -f "convert_watch.sh" >/dev/null; then echo "[pipeline] chunk-conversion watcher still running; wait for it to finish"; exit 1; fi
step s1_search bash -c "cd $(dirname $FOLD) && TH=$TH bash $C/s1_search.sh ."
step s1_pairs  env CUDA_VISIBLE_DEVICES=$GPU $PY $C/s1_pairs.py $CFG
step s2_merge  $PY $C/s2_merge.py $CFG
step s3_fold     $PY $C/s3_cathfold.py $CFG
step s4_build    bash $C/s4_build.sh $CFG
step s4_tedlh    $PY $C/s4_omp.py $CFG tedlh
step s4_classify $PY $C/s4c_classify.py $CFG
step s4_clusters $PY $C/s4_omp.py $CFG clusters
step s4_merge    $PY $C/s4d_merge.py $CFG
step s5_report   $PY $C/s5_report.py $CFG
step s6_annotate $PY $C/s6_annotate.py $CFG --struct tednf,cath4,ecod,pdb
echo "[pipeline $(date +%F' '%T)] ALL DONE"
