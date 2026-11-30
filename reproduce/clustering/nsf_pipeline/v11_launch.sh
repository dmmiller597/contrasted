#!/bin/bash
# Detached launch on robin: v11_launch.sh LOGNAME CMD... (run from the pipeline work dir; output to logs/LOGNAME.log)
cd /SAN/orengolab/cath_plm/contrasted/ted_v6/unassigned_protocol_v1/nsf_pipeline_2026-11-19
log=logs/$1.log; shift
setsid nohup "$@" > "$log" 2>&1 < /dev/null &
echo "launched pid $! -> $log"
