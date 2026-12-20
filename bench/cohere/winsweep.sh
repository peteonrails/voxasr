#!/bin/bash
# Which local-attention window makes the long clips match the reference?
#   bench/cohere/winsweep.sh MODEL "W1 W2 ..." [dev]
. "$(dirname "$0")/clips.sh"
M=$1; WINS=$2; DEV=${3:-cpu}
REFD=$ROOT/bench/cohere/ref
R=$([ "$DEV" = cpu ] && echo ref-cpu || echo ref-vulkan)
for w in $WINS; do
  same=0; tot=0; s=""
  for n in long30 long35 c2_TS3003a_600_22 c3_EN2002b_400_30 c6_clfcg_100_25; do
    f=$(echo $CLIPS | tr ' ' '\n' | grep "/$n.wav")
    a=$(VOXASR_ATT_WINDOW=$w flock -s -o $LOCK nice $ROOT/target/release/voxasr --device $DEV $MD/$M.gguf $f 2>/dev/null); sleep 2
    tot=$((tot+1)); if [ "$a" == "$(cat $REFD/$R.$M.$n.txt)" ]; then same=$((same+1)); s="$s $n:same"; else s="$s $n:DIFF"; fi
  done
  echo "window $w: $same/$tot $s"
done
