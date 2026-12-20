#!/bin/bash
# Frontend variants against the reference: each "ENV=.. ENV=.." set over the sensitive clips.
. "$(dirname "$0")/clips.sh"
M=${M:-cohere-transcribe-03-2026-Q8_0}
CL=${CL:-"c4_aepyx_20_10 c2_TS3003a_600_22 c3_EN2002b_400_30 c6_clfcg_100_25 long30 long35 hello16k"}
for v in "$@"; do
  s=""; same=0
  for n in $CL; do
    f=$(echo $CLIPS | tr ' ' '\n' | grep "/$n.wav")
    a=$(env $v flock -s -o $LOCK nice $ROOT/target/release/voxasr --device cpu $MD/$M.gguf $f 2>/dev/null); sleep 2
    if [ "$a" == "$(cat $ROOT/bench/cohere/ref/ref-cpu.$M.$n.txt)" ]; then same=$((same+1)); s="$s $n:same"; else s="$s $n:DIFF"; fi
  done
  echo "[$v]: $same $s"
done
