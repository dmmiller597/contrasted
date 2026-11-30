#!/usr/bin/env bash
# Parallel full-TEDLH search (class1+2+3) over one split's test roster.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "$SCRIPT_DIR/env.sh"

SPLIT="${1:?usage: run_parallel_full_robin.sh S20|S40 [workers] [test|val]}"
WORKERS="${2:-32}"
PARTITION="${3:-test}"
[[ "$PARTITION" == "test" || "$PARTITION" == "val" ]] || {
  echo "partition must be test or val, got: $PARTITION" >&2
  exit 2
}
SPLIT_LOWER="$(echo "$SPLIT" | tr '[:upper:]' '[:lower:]')"
SPLIT_DIR="$ROOT/data/cath_${SPLIT_LOWER}_split"
# RUN_TAG keeps galleries from colliding: the resume guard trusts any existing
# .hhr, so a train-only run must not land in the leaky run's directory.
RUN_TAG="${RUN_TAG:-full}"
partition_suffix=""
[[ "$PARTITION" == "val" ]] && partition_suffix="_val"
RUN_DIR="$OUT_ROOT/tedlh_runs/${SPLIT}_${RUN_TAG}${partition_suffix}"
QUERY_DIR="$RUN_DIR/queries"
HHR_DIR="$RUN_DIR/hhr"
PYTHON="${PYTHON:-$ROOT/.venv/bin/python}"
[[ -x "$PYTHON" ]] || PYTHON="$(command -v python3)"

export PATH="$HHSUITE_BIN:$PATH"
mkdir -p "$QUERY_DIR" "$HHR_DIR" "$LOG_DIR"

command -v hhblits >/dev/null || {
  echo "hhblits missing; run stage_on_cs.sh first" >&2
  exit 1
}

echo "[tedlh-full] split=$SPLIT partition=$PARTITION workers=$WORKERS"
"$PYTHON" "$SCRIPT_DIR/split_queries.py" \
  --fasta "$SPLIT_DIR/${PARTITION}.fasta" \
  --ids "$SPLIT_DIR/${PARTITION}_ids.txt" \
  --out-dir "$QUERY_DIR"

list="$RUN_DIR/query_list.txt"
ls "$QUERY_DIR"/*.fasta | sort > "$list"
n="$(wc -l < "$list" | tr -d ' ')"
echo "[tedlh-full] $n query FASTAs → $HHR_DIR (c1/c2/c3 per query)"

run_one() {
  local fa="$1"
  local qid prefix
  qid="$(basename "$fa" .fasta)"
  prefix="$HHR_DIR/${qid}"
  bash "$SCRIPT_DIR/run_one_query_full.sh" "$fa" "$prefix"
}
export -f run_one
export SCRIPT_DIR HHR_DIR HHSUITE_BIN TEDLH_CACHE HHBLITS_N HHBLITS_CPU PATH FULL_DIR

if command -v parallel >/dev/null 2>&1; then
  parallel -j "$WORKERS" --halt soon,fail=1 run_one :::: "$list"
else
  xargs -a "$list" -P "$WORKERS" -I{} bash -c 'run_one "$@"' _ {}
fi

done_n="$(find "$HHR_DIR" -name '*.c1.hhr' -type f | wc -l | tr -d ' ')"
echo "[tedlh-full] DONE $SPLIT: $done_n/$n queries with c1.hhr in $HHR_DIR"
