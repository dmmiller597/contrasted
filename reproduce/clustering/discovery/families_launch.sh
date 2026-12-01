#!/bin/bash
# Detached launch on robin: families_launch.sh LOGNAME CMD... (run from the pipeline work dir; output to logs/LOGNAME.log)
_env="$(dirname "${BASH_SOURCE[0]}")/../../env.sh"; [[ -f $_env ]] && . "$_env"  # .env locations
cd ${CONTRASTED_SAN_PLM:?}/ted_v6/unassigned_protocol_v1/nsf_pipeline_2026-11-19
log=logs/$1.log; shift
setsid nohup "$@" > "$log" 2>&1 < /dev/null &
echo "launched pid $! -> $log"
