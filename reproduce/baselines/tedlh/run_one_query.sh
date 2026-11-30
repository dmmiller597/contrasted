#!/usr/bin/env bash
# Run hhblits of one domain FASTA against TEDLH-lite. Resume-safe.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "$SCRIPT_DIR/env.sh"

QUERY_FASTA="${1:?usage: run_one_query.sh query.fasta out.hhr}"
OUT_HHR="${2:?usage: run_one_query.sh query.fasta out.hhr}"

export PATH="$HHSUITE_BIN:$PATH"
command -v hhblits >/dev/null || {
  echo "hhblits not found on PATH ($HHSUITE_BIN)" >&2
  exit 1
}
[[ -s "${TEDLH_DB}_hhm.ffindex" ]] || {
  echo "TEDLH DB missing at $TEDLH_DB" >&2
  exit 1
}

if [[ -s "$OUT_HHR" ]]; then
  exit 0
fi

mkdir -p "$(dirname "$OUT_HHR")"
tmp_hhr="${OUT_HHR}.partial"
rm -f "$tmp_hhr"

hhblits \
  -i "$QUERY_FASTA" \
  -d "$TEDLH_DB" \
  -o "$tmp_hhr" \
  -n "$HHBLITS_N" \
  -cpu "$HHBLITS_CPU" \
  -v 0

mv "$tmp_hhr" "$OUT_HHR"
