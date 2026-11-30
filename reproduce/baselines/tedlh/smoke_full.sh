#!/usr/bin/env bash
# Smoke N queries against full TEDLH (3 class DBs).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "$SCRIPT_DIR/env.sh"

SPLIT="${1:?usage: smoke_full.sh S20|S40 [n_queries]}"
N="${2:-3}"
SPLIT_LOWER="$(echo "$SPLIT" | tr '[:upper:]' '[:lower:]')"
SPLIT_DIR="$ROOT/data/cath_${SPLIT_LOWER}_split"
RUN_DIR="$OUT_ROOT/tedlh_runs/${SPLIT}_full_smoke"
QUERY_DIR="$RUN_DIR/queries"
HHR_DIR="$RUN_DIR/hhr"
PYTHON="${PYTHON:-$ROOT/.venv/bin/python}"
[[ -x "$PYTHON" ]] || PYTHON="$(command -v python3)"

export PATH="$HHSUITE_BIN:$PATH"
mkdir -p "$QUERY_DIR" "$HHR_DIR" "$LOG_DIR"

echo "[smoke-full] split=$SPLIT n=$N"
"$PYTHON" "$SCRIPT_DIR/split_queries.py" \
  --fasta "$SPLIT_DIR/test.fasta" \
  --ids "$SPLIT_DIR/test_ids.txt" \
  --limit "$N" \
  --out-dir "$QUERY_DIR"

mapfile -t QUERIES < <(ls "$QUERY_DIR"/*.fasta | sort)
times=()
for fa in "${QUERIES[@]}"; do
  qid="$(basename "$fa" .fasta)"
  prefix="$HHR_DIR/${qid}"
  rm -f "${prefix}".c{1,2,3}.hhr "${prefix}".c{1,2,3}.hhr.partial
  echo "[smoke-full] start $qid"
  t0="$(date +%s)"
  bash "$SCRIPT_DIR/run_one_query_full.sh" "$fa" "$prefix"
  t1="$(date +%s)"
  dt=$((t1 - t0))
  times+=("$dt")
  echo "[smoke-full] done $qid ${dt}s"
  for tag in c1 c2 c3; do
    line="$(awk 'BEGIN{p=0} /^ *No Hit/{p=1; next} p && NF{print; exit}' "${prefix}.${tag}.hhr" || true)"
    echo "  ${tag}: ${line:-<no hit line>}"
  done
done

"$PYTHON" - <<PY
times = list(map(int, "${times[*]}".split()))
n = len(times)
mean = sum(times) / n if n else 0
print(f"[smoke-full] n={n} mean={mean:.1f}s/query (all 3 classes) min={min(times) if times else 0} max={max(times) if times else 0}")
for total in (712, 769, 712 + 769):
    for workers in (16, 32, 48):
        est = mean * total / workers / 3600
        print(f"[smoke-full] est {total} queries @ {workers} workers ≈ {est:.2f} h")
PY
