#!/usr/bin/env bash
# Smoke N queries for a split; print per-query wall time and a sample hit line.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "$SCRIPT_DIR/env.sh"

SPLIT="${1:?usage: smoke_one.sh S20|S40 [n_queries]}"
N="${2:-5}"
SPLIT_LOWER="$(echo "$SPLIT" | tr '[:upper:]' '[:lower:]')"
SPLIT_DIR="$ROOT/data/cath_${SPLIT_LOWER}_split"
RUN_DIR="$OUT_ROOT/tedlh_runs/${SPLIT}_smoke"
QUERY_DIR="$RUN_DIR/queries"
HHR_DIR="$RUN_DIR/hhr"
PYTHON="${PYTHON:-$ROOT/.venv/bin/python}"
[[ -x "$PYTHON" ]] || PYTHON="$(command -v python3)"

export PATH="$HHSUITE_BIN:$PATH"
mkdir -p "$QUERY_DIR" "$HHR_DIR" "$LOG_DIR"

echo "[smoke] split=$SPLIT n=$N db=$TEDLH_DB"
"$PYTHON" "$SCRIPT_DIR/split_queries.py" \
  --fasta "$SPLIT_DIR/test.fasta" \
  --ids "$SPLIT_DIR/test_ids.txt" \
  --limit "$N" \
  --out-dir "$QUERY_DIR"

mapfile -t QUERIES < <(ls "$QUERY_DIR"/*.fasta | sort)
times=()
for fa in "${QUERIES[@]}"; do
  qid="$(basename "$fa" .fasta)"
  out="$HHR_DIR/${qid}.hhr"
  rm -f "$out"
  echo "[smoke] start $qid"
  t0="$(date +%s)"
  bash "$SCRIPT_DIR/run_one_query.sh" "$fa" "$out"
  t1="$(date +%s)"
  dt=$((t1 - t0))
  times+=("$dt")
  echo "[smoke] done $qid ${dt}s"
  # Show first hit summary line if present
  awk 'BEGIN{p=0} /^No Hit/{p=1; next} p && NF{print; exit}' "$out" || true
done

"$PYTHON" - <<PY
times = list(map(int, "${times[*]}".split()))
n = len(times)
mean = sum(times) / n if n else 0
print(f"[smoke] n={n} mean={mean:.1f}s/query min={min(times) if times else 0} max={max(times) if times else 0}")
for total in (712, 769, 712 + 769):
    for workers in (32, 64, 96):
        est = mean * total / workers / 3600
        print(f"[smoke] est {total} queries @ {workers} workers ≈ {est:.2f} h")
PY
