#!/bin/bash
# Row positions (in the v6 store) of the unassigned domains and of the T-seeds.
# unassigned = every domain in neither agreed_h nor held. ids.txt is two C-sorted
# blocks (ted100-covered, then ted_redundant-only), so the anti-join runs per block.
set -euo pipefail
_env="$(dirname "${BASH_SOURCE[0]}")/../../env.sh"; [[ -f $_env ]] && . "$_env"  # .env locations
export LC_ALL=C
TAB=$'\t'
T=${CONTRASTED_SAN_PLM:?}/ted_v6
D=${CONTRASTED_SCRATCH:?}/unassigned
S=${CONTRASTED_SHM}/contrasted-unassigned
IDS=$T/projected_s20_seed40/ids.txt
H=$T/assignments/homcheck_c_fs
BOUNDARY=268996785
TOTAL=296093143
echo "A start $(date -Is)" > $D/stepA.log
sort -m <(pigz -dc $H/agreed_h.tsv.gz | tail -n +2 | cut -f1) \
        <(pigz -dc $H/held.tsv.gz | tail -n +2 | cut -f1) > $S/assigned_ids.txt
echo "assigned ids: $(wc -l < $S/assigned_ids.txt) $(date -Is)" >> $D/stepA.log
block() {  # print "id<TAB>row" for rows in [$1,$2)
  awk -v lo="$1" -v hi="$2" 'NR>lo && NR<=hi {printf "%s\t%d\n",$0,NR-1}' $IDS
}
: > $S/unassigned_rows.txt
: > $S/tseed_rows.txt
for range in "0 $BOUNDARY" "$BOUNDARY $TOTAL"; do
  set -- $range
  join -t "$TAB" -v1 <(block "$1" "$2") $S/assigned_ids.txt | cut -f2 >> $S/unassigned_rows.txt
  join -t "$TAB" <(block "$1" "$2") \
       <(pigz -dc $H/t_seeds.tsv.gz | tail -n +2 | cut -f1) | cut -f2 >> $S/tseed_rows.txt
  echo "block $1-$2 done $(date -Is)" >> $D/stepA.log
done
echo "unassigned rows: $(wc -l < $S/unassigned_rows.txt)  tseed rows: $(wc -l < $S/tseed_rows.txt)" >> $D/stepA.log
echo DONE >> $D/stepA.log
touch $D/stepA.done
