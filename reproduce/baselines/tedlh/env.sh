#!/usr/bin/env bash
# Shared path defaults for TEDLH-lite runs on robin/cs.
#
# IMPORTANT: robin scratch is NOT shared between cs and robin. Stage downloads on
# SAN (.cache/tedlh); optionally mirror the DB to robin scratch for I/O.
# shellcheck disable=SC2034
_env="$(dirname "${BASH_SOURCE[0]}")/../../env.sh"; [[ -f $_env ]] && . "$_env"  # .env locations

ROOT="${ROOT:-${CONTRASTED_SAN:?}}"
# SAN-staged tools + DB (visible on both cs and robin)
TEDLH_CACHE="${TEDLH_CACHE:-$ROOT/.cache/tedlh}"
HHSUITE_ROOT="${HHSUITE_ROOT:-$TEDLH_CACHE/hhsuite}"
# Official Linux tarball ships binaries flat (no bin/ subdir).
HHSUITE_BIN="${HHSUITE_BIN:-$HHSUITE_ROOT}"
TEDLH_DIR="${TEDLH_DIR:-$TEDLH_CACHE/dbs/tedlh-lite}"
TEDLH_DB="${TEDLH_DB:-$TEDLH_DIR/tedlh_lite}"
# Class1/2/3 gallery searched by the -full runs. Point at
# dbs/tedlh-trainonly-{s20,s40} for the Table 1 (train-only) variant.
FULL_DIR="${FULL_DIR:-$TEDLH_CACHE/dbs/tedlh-full}"

# Robin-local outputs (fall back to SAN if scratch missing)
if [[ -n ${CONTRASTED_SCRATCH:-} && -d $CONTRASTED_SCRATCH ]]; then
  SCRATCH="${SCRATCH:-$CONTRASTED_SCRATCH}"
else
  SCRATCH="${SCRATCH:-$ROOT/outputs/tedlh_scratch}"
fi
OUT_ROOT="${OUT_ROOT:-$SCRATCH/outputs/classification_accuracy}"
LOG_DIR="${LOG_DIR:-$SCRATCH/logs}"
LABEL_MAP="${LABEL_MAP:-$ROOT/data/cath-domain-sf-list-c123.txt}"
MIN_PROB="${MIN_PROB:-50}"
HHBLITS_N="${HHBLITS_N:-1}"
HHBLITS_CPU="${HHBLITS_CPU:-1}"
