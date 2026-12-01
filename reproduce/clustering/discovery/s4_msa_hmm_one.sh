#!/bin/bash
# One query: members FASTA (query first) -> MAFFT (TEDLH reduction when > 300 members; the reduction-only pre-alignment uses FFT-NS-1) -> query-anchored A3M -> hhmake.
_env="$(dirname "${BASH_SOURCE[0]}")/../../env.sh"; [[ -f $_env ]] && . "$_env"  # .env locations
q=$1; S=$2
H=${CONTRASTED_SAN:?}/.cache/tedlh/hhsuite
MAF=${CONTRASTED_TOOLS:?}/mafft/mafftdir/bin/mafft; export MAFFT_BINARIES=${CONTRASTED_TOOLS:?}/mafft/mafftdir/libexec
f=$S/hits/$q; d=$S/work/$q; mkdir -p $d
fail() { echo "$q $1" >> $S/failed.txt; rm -rf $d; exit 0; }
n=$(grep -c '>' $f)
if [ $n -le 1 ]; then
  cp $f $d/aln.fas
else
  if [ $n -gt 300 ]; then
    $MAF --retree 1 --maxiterate 0 --thread 1 --quiet $f > $d/a1.fas 2>/dev/null || fail mafft1
    $H/hhfilter -i $d/a1.fas -o $d/r.a3m -M first -id 70 -v 0 || fail hhfilter70
    # degap the reduced set and keep the first 300 (query first, then MMseqs E-value order)
    awk '/^>/ {n++; if (n > 300) exit; print; next} {gsub(/[-.]/, ""); print toupper($0)}' $d/r.a3m > $d/red.fas
    f=$d/red.fas
  fi
  $MAF --auto --thread 1 --quiet $f > $d/aln.fas 2>/dev/null || fail mafft2
fi
$H/hhfilter -i $d/aln.fas -o $d/q.a3m -M first -id 100 -v 0 || fail a3m
$H/hhmake -i $d/q.a3m -o $d/q.hhm -v 0 || fail hhmake
mv $d/q.a3m $S/a3m/$q.a3m; mv $d/q.hhm $S/hhm/$q.hhm; rm -rf $d
