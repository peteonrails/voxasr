#!/bin/bash
# voxtype's Cohere paths, worker (legacy) against native, through
# examples/cohere_bench (load, prepare, REPS transcriptions in one process).
# Each process runs under the exclusive bench lock; order alternates.
. "$(dirname "$0")/clips.sh"
VT=$HOME/Work/voxtype/.worktrees/native-cohere/target/release/examples/cohere_bench
S=$1; REPS=${REPS:-6}
export PATH=$(echo "$PATH" | tr : "\n" | grep -v mise | paste -sd:)
export XDG_CONFIG_HOME=$S/cfg XDG_RUNTIME_DIR=$S/rt XDG_STATE_HOME=$S/state XDG_CACHE_HOME=$S/cache
export VOXTYPE_GGUF_WORKER=$HOME/.local/share/voxtype/dev/test-native-cloud/bin/voxtype-gguf-worker
for be in vulkan cpu; do
 for q in Q8_0 Q4_K_M; do
  for n in hello16k c1_IS1009a_300_14 c3_EN2002b_400_30 long30; do
   f=$(echo $CLIPS | tr ' ' '\n' | grep "/$n.wav")
   for round in 1 2; do
    order="legacy native"; [ $round = 2 ] && order="native legacy"
    for rtm in $order; do
      ld=$(cut -d' ' -f1-3 /proc/loadavg); vr=$(awk '{ s += $1 } END { printf "%d", s / 1048576 }' /sys/class/drm/card*/device/mem_info_vram_used)
      j=$(flock -x -o $LOCK nice $VT $rtm $MD/cohere-transcribe-03-2026-$q.gguf $f $REPS $be 8 2>/dev/null | tail -1)
      echo "$be $q $n r$round $rtm | load $ld | vram $vr MiB | $(echo "$j" | /usr/bin/python3 -I -c 'import json,sys
d=json.loads(sys.stdin.read() or "{}")
print("load_ms %.0f first_ms %.0f steady_ms %.1f backend %s | %s" % (d.get("load_ms",0), d.get("first_ms",0), d.get("steady_median_ms",0), d.get("backend"), (d.get("text") or "")[:60]))' 2>&1)"
      sleep 2
    done
   done
  done
 done
done
echo ALLDONE
