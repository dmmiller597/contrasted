#!/bin/bash
# v11 section 2 (PRESPEC_novel_utility.md): Pfam-A (gathering thresholds) on the S50 representatives from families_pfam_seqs.py.
# hmmsearch --cut_ga, one job per sequence chunk (NJOB parallel jobs x 2 CPUs); per-domain table kept. Resumable per chunk.
# Usage: families_pfam.sh CONFIG
set -euo pipefail
_env="$(dirname "${BASH_SOURCE[0]}")/../../env.sh"; [[ -f $_env ]] && . "$_env"  # .env locations
CFG=$(readlink -f $1); C=$(dirname $(readlink -f $0))
j() { python3 -c "import json,sys; c=json.load(open('$CFG')); print(eval(sys.argv[1]))" "$1"; }
W=$(j 'c["paths"]["work"]'); PY=$(j 'c["tools"]["python"]'); O=$W/v11/pfam; S=$(j 'c["resources"]["shm"]')/v11_pfam
HM=${CONTRASTED_TOOLS:?}/hmmer/bin; PF=${CONTRASTED_SAN_PLM:?}/data/external_2026-10/Pfam-A.hmm.gz
NJOB=${NJOB:-40}; NCH=${NCH:-400}
mkdir -p $O/domtbl $S
[ -s $O/seqs.fasta ] || $PY $C/families_pfam_seqs.py $CFG
[ -s $S/Pfam-A.hmm ] || { gzip -dc $PF > $S/Pfam-A.hmm.tmp && mv $S/Pfam-A.hmm.tmp $S/Pfam-A.hmm; }
if [ ! -s $S/chunks.done ]; then
  rm -rf $S/chunks; mkdir -p $S/chunks
  awk -v n=$NCH -v d=$S/chunks '/^>/{k=(c++)%n} {print > sprintf("%s/c%03d.fa", d, k)}' $O/seqs.fasta
  touch $S/chunks.done
fi
echo "[v11_pfam $(date +%T)] $(grep -c '>' $O/seqs.fasta) sequences in $NCH chunks; $NJOB jobs x 2 CPUs"
ls $S/chunks/*.fa | while read f; do b=$(basename $f .fa); [ -s $O/domtbl/$b.done ] || echo $b; done | \
  xargs -r -P $NJOB -I{} bash -c "$HM/hmmsearch --cut_ga --cpu 2 --noali -o /dev/null --domtblout $O/domtbl/{}.domtbl.tmp $S/Pfam-A.hmm $S/chunks/{}.fa && mv $O/domtbl/{}.domtbl.tmp $O/domtbl/{}.domtbl && touch $O/domtbl/{}.done"
n=$(ls $O/domtbl/*.done | wc -l); [ "$n" -eq "$NCH" ] || { echo "only $n of $NCH chunks done"; exit 1; }
grep -hv '^#' $O/domtbl/*.domtbl | awk 'BEGIN{OFS="\t"; print "id","qlen","pfam_acc","pfam_name","ievalue","score","hmm_from","hmm_to","env_from","env_to"} {print $1,$3,$5,$4,$13,$14,$16,$17,$20,$21}' | gzip > $O/pfam_hits.tsv.gz
rm -rf $S
echo "[v11_pfam $(date +%T)] DONE $(zcat $O/pfam_hits.tsv.gz | tail -n +2 | wc -l) domain hits"
