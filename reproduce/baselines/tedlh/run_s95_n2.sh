#!/usr/bin/env bash
# Finish n=1 vs n=2 compare: time S20 val at n=1 (180 workers), then S95 LOO n=2.
set -euo pipefail

HH="/SAN/orengolab/functional-families/contrasted/.cache/tedlh/hhsuite/hhblits"
LABELS="/SAN/orengolab/cath_plm/contrasted/outputs/tedlh_gated/cath-domain-sf-list-c123-v4_4.txt"
TRAINONLY="/SAN/orengolab/functional-families/contrasted/.cache/tedlh/dbs/tedlh-trainonly-s20-75b8843e-20260901"
FULL="/SAN/orengolab/functional-families/contrasted/.cache/tedlh/dbs/tedlh-full"
FF="/SAN/orengolab/functional-families/contrasted"
OUT="/scratch0/dmiller/contrasted/outputs/tedlh_gated"
N2="$OUT/n2"
WORKERS="${WORKERS:-180}"
export OMP_NUM_THREADS=1
export PATH="$(dirname "$HH"):$PATH"
mkdir -p "$N2"

resolve_db() {
  local root="$1" prefix="$2"
  if [[ -s "$root/${prefix}_hhm.ffindex" ]]; then
    echo "$root/$prefix"
  else
    echo "$root/$prefix/$prefix"
  fi
}

run_one() {
  local fa="$1" gallery="$2" hhr_dir="$3" n="$4"
  local qid prefix db1 db2 db3 db tag out tmp
  qid="$(basename "$fa" .fasta)"
  prefix="$hhr_dir/${qid}"
  db1="$(resolve_db "$gallery" tedlh_class1)"
  db2="$(resolve_db "$gallery" tedlh_class2)"
  db3="$(resolve_db "$gallery" tedlh_class3)"
  mkdir -p "$hhr_dir"
  for tag in c1 c2 c3; do
    case "$tag" in
      c1) db="$db1" ;;
      c2) db="$db2" ;;
      c3) db="$db3" ;;
    esac
    out="${prefix}.${tag}.hhr"
    if [[ -s "$out" ]]; then
      continue
    fi
    tmp="${out}.partial"
    rm -f "$tmp"
    hhblits -i "$fa" -d "$db" -o "$tmp" -n "$n" -cpu 1 -v 0
    mv "$tmp" "$out"
  done
}
export -f run_one resolve_db

search_split() {
  local name="$1" qdir="$2" gallery="$3" n="$4"
  local hhr list nq t0 t1
  hhr="$N2/${name}_n${n}/hhr"
  mkdir -p "$hhr"
  list="$N2/${name}_n${n}/query_list.txt"
  find "$qdir" -maxdepth 1 -name '*.fasta' -print | sort > "$list"
  nq="$(wc -l < "$list" | tr -d ' ')"
  echo "[$name n=$n] $nq queries workers=$WORKERS start $(date -Is)" | tee -a "$N2/wall.log"
  t0="$(date +%s)"
  xargs -a "$list" -P "$WORKERS" -I{} bash -c 'run_one "$1" "$2" "$3" "$4"' _ {} "$gallery" "$hhr" "$n"
  t1="$(date +%s)"
  echo "[$name n=$n] done $(date -Is) wall_s=$((t1 - t0)) c1=$(find "$hhr" -maxdepth 1 -name '*.c1.hhr' | wc -l | tr -d ' ')" | tee -a "$N2/wall.log"
}

echo "==== S20 val n=1 wall at $WORKERS workers ====" | tee -a "$N2/wall.log"
search_split s20_val \
  /scratch0/dmiller/contrasted/outputs/classification_accuracy/tedlh_runs/S20_trainonly_75b8843e_val/queries \
  "$TRAINONLY" 1

echo "==== S20 test n=1 wall at $WORKERS workers ====" | tee -a "$N2/wall.log"
search_split s20_test \
  /scratch0/dmiller/contrasted/outputs/classification_accuracy/tedlh_runs/S20_trainonly_75b8843e_test/queries \
  "$TRAINONLY" 1

echo "==== S95 LOO n=2 ====" | tee -a "$N2/wall.log"
search_split s95_loo \
  /scratch0/dmiller/contrasted/outputs/cath_s95_loo_tedlh_full_selfexcl/queries \
  "$FULL" 2

echo "[score s95_loo n=2] start $(date -Is)" | tee -a "$N2/wall.log"
python3 -u "$OUT/gated_assign.py" parse-hhr \
  --hhr-dir "$N2/s95_loo_n2/hhr" \
  --ids "$FF/outputs/cath_s95_loo_c123_assignment_v1/roster.tsv" \
  --labels "$LABELS" \
  --out-tsv "$N2/s95_loo_n2.tsv" \
  --workers 32
python3 -u "$OUT/gated_assign.py" metrics \
  --pred-tsv "$N2/s95_loo_n2.tsv" \
  --out-json "$N2/s95_loo_n2_metrics.json" \
  --split s95_loo_n2
cp "$N2/s95_loo_n2.tsv" "$N2/s95_loo_n2_metrics.json" "$N2/wall.log" "$OUT/" || true
echo ALL_DONE "$(date -Is)" | tee -a "$N2/wall.log"
