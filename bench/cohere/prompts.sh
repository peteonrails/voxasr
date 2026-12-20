#!/bin/bash
# Which decoder prompt reproduces the reference? Each prompt over a few clips (CPU).
. "$(dirname "$0")/clips.sh"
M=${M:-cohere-transcribe-03-2026-Q8_0}
CL=${CL:-"c4_aepyx_20_10 c2_TS3003a_600_22 c3_EN2002b_400_30 c1_IS1009a_300_14 hello16k"}
for pr in "$@"; do
  s=""; same=0
  for n in $CL; do
    f=$(echo $CLIPS | tr ' ' '\n' | grep "/$n.wav")
    a=$(VOXASR_COHERE_PROMPT=$pr flock -s -o $LOCK nice $ROOT/target/release/voxasr --device cpu $MD/$M.gguf $f 2>/dev/null); sleep 2
    if [ "$a" == "$(cat $ROOT/bench/cohere/ref/ref-cpu.$M.$n.txt)" ]; then same=$((same+1)); s="$s $n:same"; else s="$s $n:DIFF"; fi
  done
  echo "prompt $pr: $same $s"
done
