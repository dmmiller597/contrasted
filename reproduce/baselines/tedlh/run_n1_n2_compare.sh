#!/usr/bin/env bash
# Time hhblits -n 1 vs -n 2, then search S20 val/test and S95 LOO at -n 2.
set -euo pipefail

HH="/SAN/orengolab/functional-families/contrasted/.cache/tedlh/hhsuite/hhblits"
GA="/SAN/orengolab/cath_plm/contrasted/outputs/tedlh_gated/gated_assign.py"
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
cp "$GA" "$OUT/gated_assign.py"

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
  local qid prefix db1 db2 db3
  qid="$(basename "$fa" .fasta)"
  prefix="$hhr_dir/${qid}"
  db1="$(resolve_db "$gallery" tedlh_class1)"
  db2="$(resolve_db "$gallery" tedlh_class2)"
  db3="$(resolve_db "$gallery" tedlh_class3)"
  mkdir -p "$hhr_dir"
  local db tag out tmp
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
export HH

search_split() {
  local name="$1" qdir="$2" gallery="$3" n="$4"
  local hhr list
  hhr="$N2/${name}_n${n}/hhr"
  mkdir -p "$hhr"
  list="$N2/${name}_n${n}/query_list.txt"
  find "$qdir" -maxdepth 1 -name '*.fasta' -print | sort > "$list"
  local nq
  nq="$(wc -l < "$list" | tr -d ' ')"
  echo "[$name n=$n] $nq queries workers=$WORKERS start $(date -Is)" | tee -a "$N2/wall.log"
  local t0 t1
  t0="$(date +%s)"
  xargs -a "$list" -P "$WORKERS" -I{} bash -c 'run_one "$1" "$2" "$3" "$4"' _ {} "$gallery" "$hhr" "$n"
  t1="$(date +%s)"
  echo "[$name n=$n] done $(date -Is) wall_s=$((t1 - t0)) c1=$(find "$hhr" -name '*.c1.hhr' | wc -l | tr -d ' ')" | tee -a "$N2/wall.log"
}

score_split() {
  local name="$1" n="$2" ids="$3"
  local hhr tsv json
  hhr="$N2/${name}_n${n}/hhr"
  tsv="$N2/${name}_n${n}.tsv"
  json="$N2/${name}_n${n}_metrics.json"
  echo "[score $name n=$n] start $(date -Is)" | tee -a "$N2/wall.log"
  python3 -u "$OUT/gated_assign.py" parse-hhr \
    --hhr-dir "$hhr" \
    --ids "$ids" \
    --labels "$LABELS" \
    --out-tsv "$tsv" \
    --workers 32
  python3 -u "$OUT/gated_assign.py" metrics \
    --pred-tsv "$tsv" \
    --out-json "$json" \
    --split "${name}_n${n}"
  cp "$tsv" "$json" "$OUT/" || true
}

echo "==== timing sample (24 assigned + 24 unassigned S20 val, all 3 classes) ====" | tee -a "$N2/wall.log"
python3 - <<'PY'
import csv
from pathlib import Path
src = Path("/SAN/orengolab/cath_plm/contrasted/outputs/tedlh_gated/s20_val.tsv")
qdir = Path("/scratch0/dmiller/contrasted/outputs/classification_accuracy/tedlh_runs/S20_trainonly_75b8843e_val/queries")
out = Path("/scratch0/dmiller/contrasted/outputs/tedlh_gated/n2/timing_queries.txt")
rows = list(csv.DictReader(src.open(), delimiter="\t"))
assigned = [r["query_id"] for r in rows if r["assigned"] == "1"][:24]
unassigned = [r["query_id"] for r in rows if r["assigned"] == "0"][:24]
paths = []
for qid in assigned + unassigned:
    fa = qdir / f"{qid}.fasta"
    if fa.is_file():
        paths.append(str(fa))
out.write_text("\n".join(paths) + "\n")
print(f"timing queries {len(paths)} assigned={len(assigned)} unassigned={len(unassigned)}")
PY

for n in 1 2; do
  hhr="$N2/timing_n${n}/hhr"
  mkdir -p "$hhr"
  echo "[timing n=$n] start $(date -Is)" | tee -a "$N2/wall.log"
  t0="$(date +%s)"
  xargs -a "$N2/timing_queries.txt" -P 8 -I{} bash -c 'run_one "$1" "$2" "$3" "$4"' _ {} "$TRAINONLY" "$hhr" "$n"
  t1="$(date +%s)"
  echo "[timing n=$n] done $(date -Is) wall_s=$((t1 - t0))" | tee -a "$N2/wall.log"
done

echo "==== S20 val/test n=2 ====" | tee -a "$N2/wall.log"
search_split s20_val \
  /scratch0/dmiller/contrasted/outputs/classification_accuracy/tedlh_runs/S20_trainonly_75b8843e_val/queries \
  "$TRAINONLY" 2
search_split s20_test \
  /scratch0/dmiller/contrasted/outputs/classification_accuracy/tedlh_runs/S20_trainonly_75b8843e_test/queries \
  "$TRAINONLY" 2

score_split s20_val 2 "$FF/data/cath_s20_split/val_ids.txt"
score_split s20_test 2 "$FF/data/cath_s20_split/test_ids.txt"

echo "==== S95 LOO n=2 ====" | tee -a "$N2/wall.log"
search_split s95_loo \
  /scratch0/dmiller/contrasted/outputs/cath_s95_loo_tedlh_full_selfexcl/queries \
  "$FULL" 2
score_split s95_loo 2 "$FF/outputs/cath_s95_loo_c123_assignment_v1/roster.tsv"

cp "$N2/wall.log" "$OUT/n2_wall.log"
echo ALL_DONE "$(date -Is)" | tee -a "$N2/wall.log"
