#!/bin/bash
# gpu_device = N on both runtimes: which physical device each one uses,
# for every index, with and without GGML_VK_VISIBLE_DEVICES.
cd "$(dirname "$0")/../.."
. bench/whisper/clips.sh
B=${1:-$HOME/Work/voxtype/.worktrees/native-whisper/target-vk/release/voxtype}
S=$(mktemp -d); mkdir -p $S/cfg/voxtype $S/run $S/data $S/state $S/cache; chmod 700 $S/run
run() { # rt n env -> log
  printf '[whisper]\ngpu_device = %s\n' "$2" > $S/cfg/voxtype/config.toml
  yield_lock
  if [ "$3" = unset ]; then E="-u GGML_VK_VISIBLE_DEVICES"; else E="GGML_VK_VISIBLE_DEVICES=$3"; fi
  env $E XDG_CONFIG_HOME=$S/cfg XDG_RUNTIME_DIR=$S/run XDG_DATA_HOME=$S/data XDG_STATE_HOME=$S/state XDG_CACHE_HOME=$S/cache VOXTYPE_RUNTIME=$1 NO_COLOR=1 \
    flock -s -o $LOCK $B -v --engine whisper --model $MD/ggml-base.en.bin transcribe $FIX/speech_hello.wav 2>&1 | sed 's/\x1b\[[0-9;]*m//g'
  sleep 1
}
for env in unset "1,0" "1" "0" "0,1" "" "5" "1,5"; do
  for n in 0 1 2; do
    L=$(run legacy $n "$env")
    k=$(echo "$L" | grep -oP 'using Vulkan\K[0-9]+' | head -1)
    if [ -n "$k" ]; then lname=$(echo "$L" | grep -oP "ggml_vulkan: $k = \K[^|]*" | sed 's/ (radv) *$//; s/ *$//'); 
    elif echo "$L" | grep -q 'no GPU found'; then lname=CPU; else lname="FAILED: $(echo "$L" | grep -iE 'error|invalid|panick|abort' | head -1 | cut -c1-90)"; fi
    N=$(run native $n "$env")
    if echo "$N" | grep -q 'stays on whisper.cpp'; then nname="stays on whisper.cpp: $(echo "$N" | grep -oP 'stays on whisper.cpp: \K.*' | cut -c1-120)";
    else nname=$(echo "$N" | grep -oP 'model loaded on \K.*(?= in [0-9.]+s)' | sed 's/^vulkan:[0-9]* (//; s/)$//; s/^cpu.*/CPU/'); fi
    same=NO; [ "$lname" = "$nname" ] && same=yes
    echo "GGML_VK_VISIBLE_DEVICES=${env} gpu_device=$n: legacy [$lname] native [$nname] same: $same"
  done
done
rm -rf $S
echo GDDONE
