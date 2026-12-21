#!/bin/bash
# Margins at the first differing token, engine vs whisper-rs with flash attention on.
cd "$(dirname "$0")/../.."
. bench/whisper/clips.sh
export VOXASR_WHISPER_CPP_NOSPEECH=1 NAT=$PWD/bench/whisper/parity/c-fa/voxasr
for m in tiny.en base.en small.en large-v3-turbo; do for b in cpu vulkan; do
  for c in $(python3 bench/whisper/xcmp.py bench/whisper/parity/c-fa/ref.$b.$m.txt bench/whisper/parity/c-fa/nat.$b.$m.txt | sed 's/.*differ: //; s/,//g'); do
    f=$(echo $CLIPS | tr ' ' '\n' | grep "/$c\$" | head -1)
    yield_lock; python3 -I bench/whisper/margins.py $m $b $f --flash-attn
    sleep 2
  done
done; done
echo MDONE
