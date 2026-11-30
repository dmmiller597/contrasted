#!/usr/bin/env bash
# hhblits one query against TEDLH class1+2+3; write per-class .hhr (resume-safe).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "$SCRIPT_DIR/env.sh"

QUERY_FASTA="${1:?usage: run_one_query_full.sh query.fasta out_prefix}"
OUT_PREFIX="${2:?usage: run_one_query_full.sh query.fasta out_prefix}"

export PATH="$HHSUITE_BIN:$PATH"
command -v hhblits >/dev/null || {
  echo "hhblits not found on PATH ($HHSUITE_BIN)" >&2
  exit 1
}

FULL_DIR="${FULL_DIR:-$TEDLH_CACHE/dbs/tedlh-full}"

resolve_db() {
  local prefix="$1"
  if [[ -s "$FULL_DIR/${prefix}_hhm.ffindex" ]]; then
    echo "$FULL_DIR/$prefix"
  elif [[ -s "$FULL_DIR/$prefix/${prefix}_hhm.ffindex" ]]; then
    echo "$FULL_DIR/$prefix/$prefix"
  else
    echo ""
  fi
}

DB1="$(resolve_db tedlh_class1)"
DB2="$(resolve_db tedlh_class2)"
DB3="$(resolve_db tedlh_class3)"
[[ -n "$DB1" && -n "$DB2" && -n "$DB3" ]] || {
  echo "Full TEDLH DBs missing under $FULL_DIR (need class1/2/3). Run stage_full_on_cs.sh" >&2
  exit 1
}

mkdir -p "$(dirname "$OUT_PREFIX")"

run_class() {
  local db="$1"
  local tag="$2"
  local out="${OUT_PREFIX}.${tag}.hhr"
  if [[ -s "$out" ]]; then
    return 0
  fi
  local tmp="${out}.partial"
  rm -f "$tmp"
  hhblits \
    -i "$QUERY_FASTA" \
    -d "$db" \
    -o "$tmp" \
    -n "$HHBLITS_N" \
    -cpu "$HHBLITS_CPU" \
    -v 0
  mv "$tmp" "$out"
}

run_class "$DB1" c1
run_class "$DB2" c2
run_class "$DB3" c3
