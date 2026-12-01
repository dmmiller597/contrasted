#!/bin/bash
# Post-processing after the purity / sensitivity checks: structural-only precedent, superfamily-equivalents, chopping audit.
set -euo pipefail
_env="$(dirname "${BASH_SOURCE[0]}")/../../env.sh"; [[ -f $_env ]] && . "$_env"  # .env locations
R=${CONTRASTED_SAN_PLM:?}/ted_v6/unassigned_protocol_v1/nsf_pipeline_2026-11-19; cd $R
PY=$(python3 -c "import json;print(json.load(open('code/config.json'))['tools']['python'])")
for d in . sensitivity/t0.35_s5 sensitivity/t0.3_s5; do
  [ -f $d/s6_annotate/annot_tiers_with_g3d.tsv ] || cp $d/s6_annotate/annot_tiers.tsv $d/s6_annotate/annot_tiers_with_g3d.tsv
  cfg=$([ $d = . ] && echo code/config.json || echo $d/config.json)
  echo "== tiers $d"; $PY code/s6_tiers.py $cfg
done
echo "== compare"; $PY code/sens_compare.py code/config.json
echo "== sf_equivalents"; $PY code/sf_equivalents.py code/config.json
echo "== chopping audit"; $PY code/s6_chopping_audit.py code/config.json
echo "== fig data"; $PY code/fig_data.py code/config.json s6_annotate/fig_data.json
echo "POST DONE"
