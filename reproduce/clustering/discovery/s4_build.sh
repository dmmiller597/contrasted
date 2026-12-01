#!/bin/bash
# Step 4a: one TEDLH-style profile HMM per putative superfamily (>= hmm_min_s50 S50 clusters) and the cluster HMM database.
#   members (s4a_members.py) -> MAFFT / 70% identity reduction to <= 300 / hhmake (s4_msa_hmm_one.sh, one core each)
#   -> SHM/s4/cdb/self_{a3m,hhm,cs219} (cs219 built in parallel shards). Stops if > 1% of MSAs fail.
#   The per-cluster files are deleted once the database is complete; the database is copied to WORK/s4_homology/cluster_hmm_db.
# Usage: s4_build.sh CONFIG
set -euo pipefail
trap 'echo "[s4_build] FAILED at line $LINENO: $BASH_COMMAND (exit $?)" >&2' ERR
CFG=$(readlink -f $1); C=$(dirname $(readlink -f $0))
j() { python3 -c "import json,sys; c=json.load(open('$CFG')); print(eval(sys.argv[1]))" "$1"; }
W=$(j 'c["paths"]["work"]'); H=$(j 'c["tools"]["hhsuite"]'); PY=$(j 'c["tools"]["python"]')
TH=${NSF_THREADS:-$(j 'c["resources"]["threads"]')}; S=$(j 'c["resources"]["shm"]')/s4
O=$W/s4_homology; mkdir -p $O $S/a3m $S/hhm $S/work $S/cdb
log() { echo "[s4_build $(date +%T)] $*"; }
count() { (ls "$1" 2>/dev/null || true) | wc -l; }
# members (regenerated if /dev/shm was cleared, e.g. after a reboot)
NH=$( [ -s $O/hmm_clusters.tsv ] && tail -n +2 $O/hmm_clusters.tsv | wc -l || echo 0 )
if [ "$NH" -eq 0 ] || [ "$(count $S/hits)" -ne "$NH" ]; then rm -rf $S/hits; $PY $C/s4a_members.py $CFG; fi
NH=$(tail -n +2 $O/hmm_clusters.tsv | wc -l); [ "$(count $S/hits)" -eq "$NH" ] || { echo "member FASTAs missing"; exit 1; }
log "$NH clusters; building HMMs on $TH threads"
# MSAs and HMMs (resumable: clusters with an HMM already are skipped)
comm -23 <(ls $S/hits | sort) <(ls $S/hhm | sed 's/\.hhm$//' | sort) | xargs -r -P $TH -I{} bash $C/s4_msa_hmm_one.sh {} $S
NM=$(count $S/hhm); NFAIL=$( (cat $S/failed.txt 2>/dev/null || true) | wc -l)
log "HMMs $NM of $NH; failed $NFAIL"
[ $((NFAIL * 100)) -le "$NH" ] || { echo "more than 1% of MSAs failed ($NFAIL of $NH)"; exit 1; }
# cluster HMM database; cs219 in parallel shards, then merged and sorted
cd $S/cdb; rm -rf self_* part_*; mkdir parts
$H/ffindex_build -s self_a3m.ffdata self_a3m.ffindex $S/a3m/ >/dev/null
$H/ffindex_build -s self_hhm.ffdata self_hhm.ffindex $S/hhm/ >/dev/null
NP=$(( TH < 64 ? TH : 64 ))
split -n l/$NP -d -a 3 self_a3m.ffindex parts/p_
for f in parts/p_*; do mv $f ${f}_a3m.ffindex; ln -s $S/cdb/self_a3m.ffdata ${f}_a3m.ffdata; done
ls parts/*_a3m.ffindex | sed 's/_a3m\.ffindex$//' | OMP_NUM_THREADS=1 xargs -P $NP -I{} $H/cstranslate -f -x 0.3 -c 4 -I a3m -i {}_a3m -o {}_cs219 -A $H/cs219.lib -D $H/context_data.crf -b >/dev/null
for p in parts/*_cs219.ffindex; do b=${p%.ffindex}; $H/ffindex_build -a -d $b.ffdata -i $b.ffindex self_cs219.ffdata self_cs219.ffindex >/dev/null; done
$H/ffindex_build -as self_cs219.ffdata self_cs219.ffindex >/dev/null
rm -rf parts
for k in a3m hhm cs219; do n=$(wc -l < self_$k.ffindex); [ "$n" -eq "$NM" ] || { echo "self_$k has $n entries, expected $NM"; exit 1; }; done
log "cluster HMM database: $NM entries"
cp $S/failed.txt $O/ 2>/dev/null || true
rm -rf $S/hits $S/a3m $S/hhm $S/work
mkdir -p $O/cluster_hmm_db; cp $S/cdb/self_* $O/cluster_hmm_db/
log "DONE"
