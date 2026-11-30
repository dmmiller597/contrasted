#!/usr/bin/env bash
# Parallel TEDLH-lite search over one split's full test roster (robin CPU).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "$SCRIPT_DIR/env.sh"

SPLIT="${1:?usage: run_parallel_robin.sh S20|S40 [workers]}"
WORKERS="${2:-64}"
SPLIT_LOWER="$(echo "$SPLIT" | tr '[:upper:]' '[:lower:]')"
SPLIT_DIR="$ROOT/data/cath_${SPLIT_LOWER}_split"
RUN_DIR="$OUT_ROOT/tedlh_runs/$SPLIT"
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
[[ -s "${TEDLH_DB}_hhm.ffindex" ]] || {
  echo "TEDLH DB missing at $TEDLH_DB" >&2
  exit 1
}

echo "[tedlh] split=$SPLIT workers=$WORKERS"
"$PYTHON" "$SCRIPT_DIR/split_queries.py" \
  --fasta "$SPLIT_DIR/test.fasta" \
  --ids "$SPLIT_DIR/test_ids.txt" \
  --out-dir "$QUERY_DIR"

list="$RUN_DIR/query_list.txt"
ls "$QUERY_DIR"/*.fasta | sort > "$list"
n="$(wc -l < "$list" | tr -d ' ')"
echo "[tedlh] $n query FASTAs → $HHR_DIR"

run_one() {
  local fa="$1"
  local qid out
  qid="$(basename "$fa" .fasta)"
  out="$HHR_DIR/${qid}.hhr"
  bash "$SCRIPT_DIR/run_one_query.sh" "$fa" "$out"
}
export -f run_one
export SCRIPT_DIR HHR_DIR HHSUITE_BIN TEDLH_DB HHBLITS_N HHBLITS_CPU PATH

# Prefer GNU parallel if present; else xargs -P.
if command -v parallel >/dev/null 2>&1; then
  parallel -j "$WORKERS" --halt soon,fail=1 run_one :::: "$list"
else
  xargs -a "$list" -P "$WORKERS" -I{} bash -c 'run_one "$@"' _ {}
fi

done_n="$(find "$HHR_DIR" -name '*.hhr' -type f | wc -l | tr -d ' ')"
echo "[tedlh] DONE $SPLIT: $done_n/$n .hhr files in $HHR_DIR"
