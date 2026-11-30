#!/bin/bash
# Waits for the running driver to finish, then reruns it: finished steps are skipped and the annotation step (s6_annotate)
# runs. Exits without launching if the driver stopped before s5_report was done.
cd /SAN/orengolab/cath_plm/contrasted/ted_v6/unassigned_protocol_v1/nsf_pipeline_2026-11-19
running() { pgrep -f "bash code/run_pipeline.sh code/config.json" >/dev/null; }
while running; do sleep 60; done
sleep 5
if [ ! -f done/s5_report ]; then echo "[launcher $(date +%T)] driver stopped before s5_report; not launching"; exit 1; fi
echo "[launcher $(date +%T)] s5_report done; starting driver for s6_annotate"
exec bash code/run_pipeline.sh code/config.json
