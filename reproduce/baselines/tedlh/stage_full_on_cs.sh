#!/usr/bin/env bash
# Download + unpack full TEDLH class1/2/3 HH-suite DBs onto SAN.
# Run on cs (internet). Deletes .tar.gz after extract to save the tight SAN quota.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=env.sh
source "$SCRIPT_DIR/env.sh"

FULL_DIR="${FULL_DIR:-$TEDLH_CACHE/dbs/tedlh-full}"
mkdir -p "$FULL_DIR" "$TEDLH_CACHE/tmp"
cd "$TEDLH_CACHE/tmp"

# Figshare v4 class tarballs.
declare -a CLASS_TARS=(
  "65287074:tedlh_class1.tar.gz:tedlh_class1"
  "65287080:tedlh_class2.tar.gz:tedlh_class2"
  "65287095:tedlh_class3.tar.gz:tedlh_class3"
)

[[ -x "$HHSUITE_BIN/hhblits" ]] || {
  echo "[stage-full] hhblits missing; run stage_on_cs.sh first" >&2
  exit 1
}

for entry in "${CLASS_TARS[@]}"; do
  IFS=':' read -r fid tar_name prefix <<<"$entry"
  dest_dir="$FULL_DIR"
  # Accept either prefix_hhm.ffindex at dest_dir or nested folder.
  if [[ -s "$dest_dir/${prefix}_hhm.ffindex" ]] || [[ -s "$dest_dir/$prefix/${prefix}_hhm.ffindex" ]]; then
    echo "[stage-full] skip existing $prefix"
    continue
  fi

  echo "[stage-full] fetch $tar_name (figshare $fid)"
  curl -fL --retry 5 --retry-delay 5 \
    -o "$tar_name.partial" \
    "https://ndownloader.figshare.com/files/${fid}"
  mv "$tar_name.partial" "$tar_name"

  echo "[stage-full] extract $tar_name → $dest_dir"
  mkdir -p "$dest_dir"
  tar -xzf "$tar_name" -C "$dest_dir"
  rm -f "$tar_name"

  # Normalize: if tarball made a nested dir with ff files, leave it;
  # if files landed flat with unexpected names, report.
  if [[ -s "$dest_dir/${prefix}_hhm.ffindex" ]]; then
    echo "[stage-full] $prefix flat under $dest_dir"
  elif [[ -s "$dest_dir/$prefix/${prefix}_hhm.ffindex" ]]; then
    echo "[stage-full] $prefix nested under $dest_dir/$prefix"
  else
    echo "[stage-full] WARNING: could not find ${prefix}_hhm.ffindex after extract" >&2
    find "$dest_dir" -maxdepth 3 -name '*hhm.ffindex' | head -20
  fi
done

echo "[stage-full] inventory:"
find "$FULL_DIR" -name '*hhm.ffindex' | sort
for idx in $(find "$FULL_DIR" -name '*hhm.ffindex' | sort); do
  n="$(wc -l < "$idx" | tr -d ' ')"
  echo "  $(basename "$idx"): $n entries ($(du -h "${idx%.ffindex}.ffdata" 2>/dev/null | awk '{print $1}'))"
done

echo "[stage-full] DONE"
df -h /SAN/orengolab/functional-families | tail -1
