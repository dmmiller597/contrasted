#!/bin/bash
# Convert each new search chunk to unit-index pairs as soon as the search writes it (s1_pairs --convert-only skips done chunks).
_env="$(dirname "${BASH_SOURCE[0]}")/../../env.sh"; [[ -f $_env ]] && . "$_env"  # .env locations
P=${CONTRASTED_SAN_PLM:?}/ted_v6/unassigned_protocol_v1/nsf_pipeline_2026-11-19; G=${CONTRASTED_SAN_PLM:?}/ted_v6/unassigned_protocol_v1/pool_graph_2026-11-18; PY=${CONTRASTED_SAN:?}/.venv/bin/python
while true; do
  n_tsv=$(ls $G/edges/chunk_*.tsv.gz 2>/dev/null | wc -l); n_npz=$(ls $P/s1_pairs/chunk_*.npz 2>/dev/null | wc -l)
  if [ $n_tsv -gt $n_npz ]; then echo "[watch $(date +%T)] converting ($n_tsv chunks, $n_npz converted)"; $PY $P/code/s1_pairs.py $P/code/config.json --convert-only; fi
  if grep -q "POOL SEARCH DONE" $G/run.log && [ $(ls $P/s1_pairs/chunk_*.npz | wc -l) -ge 8 ]; then echo "[watch $(date +%T)] all 8 chunks converted"; break; fi
  sleep 300
done
