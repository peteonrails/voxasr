#!/bin/bash
# voxtype's own CLI, legacy (whisper-rs) against native, in isolated XDG
# dirs: same text? wall time of the whole process (load + one call).
#   bench/whisper/voxtype-e2e.sh VOXTYPE_BINARY DEVICE(cpu|vulkan) "MODELS" CLIP...
B=$1; DEV=$2; MODELS=$3; shift 3
S=$(mktemp -d); mkdir -p $S/cfg/voxtype $S/run $S/data $S/state $S/cache; chmod 700 $S/run
[ "$DEV" = cpu ] && printf '[inference]\ndevice = "cpu"\n' > $S/cfg/voxtype/config.toml
MD=$HOME/.local/share/voxtype/models; LOCK=/home/pete/Work/rattle-src/bench.lock
for m in $MODELS; do for f in "$@"; do
  for rt in legacy native; do
    t0=$(date +%s%N)
    while grep -q -- '-> FLOCK  ADVISORY  WRITE .*:44742734 ' /proc/locks; do sleep 5; done
    out=$(env XDG_CONFIG_HOME=$S/cfg XDG_RUNTIME_DIR=$S/run XDG_DATA_HOME=$S/data XDG_STATE_HOME=$S/state XDG_CACHE_HOME=$S/cache VOXTYPE_RUNTIME=$rt flock -s -o $LOCK "$B" --engine whisper --model $MD/ggml-$m.bin transcribe "$f" 2>/dev/null | tail -n 1)
    t1=$(date +%s%N)
    eval "t_$rt=$(( (t1 - t0) / 1000000 ))"; eval "o_$rt=\$out"
    sleep 1
  done
  same=NO; [ "$o_legacy" = "$o_native" ] && same=yes
  echo "$m $DEV $(basename $f): legacy ${t_legacy} ms, native ${t_native} ms, same text: $same | $o_native"
done; done
rm -rf $S
