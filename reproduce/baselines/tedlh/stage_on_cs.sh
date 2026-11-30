#!/usr/bin/env bash
# Download HH-suite3 + TEDLH-lite onto SAN cache. Run on cs (has internet).
# /scratch0 is node-local and NOT shared with robin — do not stage there from cs.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "$SCRIPT_DIR/env.sh"

HHSUITE_URL="${HHSUITE_URL:-https://github.com/soedinglab/hh-suite/releases/download/v3.3.0/hhsuite-3.3.0-AVX2-Linux.tar.gz}"

# Figshare v4 TEDLH-lite HH-suite files (folder tedlh-lite_hhsuite).
declare -a TEDLH_FILES=(
  "67286357:tedlh_lite_a3m.ffindex"
  "67286384:tedlh_lite_a3m.ffdata"
  "67286372:tedlh_lite_hhm.ffindex"
  "67286387:tedlh_lite_hhm.ffdata"
  "67286360:tedlh_lite_cs219.ffindex"
  "67286369:tedlh_lite_cs219.ffdata"
)

mkdir -p "$HHSUITE_ROOT" "$TEDLH_DIR" "$TEDLH_CACHE/tmp"
cd "$TEDLH_CACHE/tmp"

if [[ ! -x "$HHSUITE_BIN/hhblits" ]]; then
  echo "[stage] downloading HH-suite3 AVX2 → $HHSUITE_ROOT"
  curl -fL --retry 5 --retry-delay 5 -o hhsuite.tar.gz "$HHSUITE_URL"
  rm -rf "$HHSUITE_ROOT"
  mkdir -p "$HHSUITE_ROOT"
  # Tarball layout is hhsuite/<binaries flat>; strip the top folder.
  tar -xzf hhsuite.tar.gz -C "$HHSUITE_ROOT" --strip-components=1
  rm -f hhsuite.tar.gz
else
  echo "[stage] HH-suite already present: $HHSUITE_BIN/hhblits"
fi

[[ -x "$HHSUITE_BIN/hhblits" ]] || {
  echo "[stage] hhblits missing after extract at $HHSUITE_BIN" >&2
  exit 1
}
echo "[stage] hhblits binary: $HHSUITE_BIN/hhblits"

need_download=0
for entry in "${TEDLH_FILES[@]}"; do
  name="${entry#*:}"
  if [[ ! -s "$TEDLH_DIR/$name" ]]; then
    need_download=1
    break
  fi
done

if [[ "$need_download" -eq 1 ]]; then
  echo "[stage] downloading TEDLH-lite HH-suite files → $TEDLH_DIR"
  mkdir -p "$TEDLH_DIR"
  for entry in "${TEDLH_FILES[@]}"; do
    fid="${entry%%:*}"
    name="${entry#*:}"
    dest="$TEDLH_DIR/$name"
    if [[ -s "$dest" ]]; then
      echo "[stage] skip existing $name"
      continue
    fi
    echo "[stage] fetch $name (figshare file $fid)"
    curl -fL --retry 5 --retry-delay 5 \
      -o "$dest.partial" \
      "https://ndownloader.figshare.com/files/${fid}"
    mv "$dest.partial" "$dest"
  done
else
  echo "[stage] TEDLH-lite files already present in $TEDLH_DIR"
fi

for stem in a3m hhm cs219; do
  idx="$TEDLH_DIR/tedlh_lite_${stem}.ffindex"
  dat="$TEDLH_DIR/tedlh_lite_${stem}.ffdata"
  [[ -s "$idx" && -s "$dat" ]] || {
    echo "[stage] missing $stem ffindex/ffdata" >&2
    exit 1
  }
  n="$(wc -l < "$idx" | tr -d ' ')"
  echo "[stage] tedlh_lite_${stem}: $n entries ($(du -h "$dat" | awk '{print $1}'))"
done

echo "[stage] DB prefix: $TEDLH_DB"
echo "[stage] DONE (SAN cache — visible on robin)"
