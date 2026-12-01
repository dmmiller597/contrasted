#!/bin/bash
# Step 1 (search): ONE Foldseek search of the 7.02M pool unit representatives (BH = Foldseek clusters of
# S50 reps) against each other. Candidate edge = same fold: Foldseek TM >= 0.5 (max of query/target-normalised TM) and
# alignment coverage >= 0.7 of both domains. Queries run in chunks so the alignment DB in /dev/shm stays bounded;
# each chunk is converted, filtered and gzipped to edges/chunk_K.tsv.gz (q, t, evalue, bits, qtm, ttm, qcov, tcov).
set -euo pipefail
_env="$(dirname "${BASH_SOURCE[0]}")/../../env.sh"; [[ -f $_env ]] && . "$_env"  # .env locations
trap 'echo "[s1_search] FAILED at line $LINENO: $BASH_COMMAND (exit $?)" >&2' ERR
G=$(readlink -f $1); cd $G
FS=${CONTRASTED_SAN_PLM:?}/tools/foldseek_463739e/bin/foldseek
TH=${TH:-96}; NCH=${NCH:-8}; S=${CONTRASTED_SHM}/contrasted-pg; mkdir -p $S edges
log() { echo "[$(date)] $*"; }
N=$(wc -l < units.lookup); log "units $N, chunks $NCH, threads $TH"
for k in $(seq 0 $((NCH - 1))); do
  [ -s edges/chunk_$k.tsv.gz ] && continue
  rm -rf $S/q* $S/aln* $S/tmp; mkdir -p $S/tmp
  awk -v k=$k -v n=$NCH '(NR - 1) % n == k {print $1}' units.lookup > $S/keys.txt
  for suf in "" _ss _ca _h; do $FS createsubdb $S/keys.txt units$suf $S/q$suf --subdb-mode 1 -v 1; done
  $FS search $S/q units $S/aln $S/tmp -s 7.5 -e 10 -c 0.7 --cov-mode 0 --max-seqs 1000 -a --threads $TH -v 1
  $FS convertalis $S/q units $S/aln $S/aln.m8 --format-output query,target,evalue,bits,qtmscore,ttmscore,qstart,qend,qlen,tstart,tend,tlen --threads $TH -v 1
  awk -F'\t' 'BEGIN {OFS="\t"} $1 != $2 { qc = ($8 - $7 + 1) / $9; tc = ($11 - $10 + 1) / $12; tm = ($5 > $6 ? $5 : $6);
       if (tm >= 0.5 && qc >= 0.7 && tc >= 0.7) print $1, $2, $3, $4, $5, $6, qc, tc }' $S/aln.m8 | gzip -1 > edges/chunk_$k.tmp.gz
  mv edges/chunk_$k.tmp.gz edges/chunk_$k.tsv.gz
  log "chunk $k: $(wc -l < $S/keys.txt) queries, $(wc -l < $S/aln.m8) alignments, $(zcat edges/chunk_$k.tsv.gz | wc -l) candidate edges"
done
rm -rf $S
log "POOL SEARCH DONE"
