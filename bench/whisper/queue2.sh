#!/bin/bash
# After queue.sh: voxtype release builds at the pinned engine, then
# voxtype's own CLI, legacy against native, on both backends.
cd "$(dirname "$0")/../.."
W=$PWD; LOCK=/home/pete/Work/rattle-src/bench.lock
. bench/whisper/clips.sh
yield_lock; (cd ~/Work/voxtype/.worktrees/native-whisper && flock -s -o $LOCK nice cargo build --release --features native-engine --target-dir target-cpu > $W/bench/whisper/logs/vt2-build-cpu.log 2>&1; echo "EXIT $?" >> $W/bench/whisper/logs/vt2-build-cpu.log)
sleep 2
yield_lock; (cd ~/Work/voxtype/.worktrees/native-whisper && PATH=$W/bench/whisper/glslc-wrap:$PATH flock -s -o $LOCK nice cargo build --release --features gpu-vulkan,native-engine --target-dir target-vk > $W/bench/whisper/logs/vt2-build-vk.log 2>&1; echo "EXIT $?" >> $W/bench/whisper/logs/vt2-build-vk.log)
. bench/whisper/clips.sh
C="$FIX/speech_long.wav $HOME/Work/rattle-src/fixtures/hello16k.wav $AUD/corpus/c1_IS1009a_300_14.wav $AUD/long30.wav $AUD/ml/fr_a.wav"
bench/whisper/voxtype-e2e.sh ~/Work/voxtype/.worktrees/native-whisper/target-cpu/release/voxtype cpu "base.en small.en" $C > bench/whisper/logs/vt2-e2e-cpu.txt 2>&1
bench/whisper/voxtype-e2e.sh ~/Work/voxtype/.worktrees/native-whisper/target-vk/release/voxtype vulkan "base.en small.en large-v3-turbo large-v3" $C > bench/whisper/logs/vt2-e2e-vk.txt 2>&1
# large-v3 on the CPU, a subset (whisper-rs takes ~20 s a clip).
export NAT=$W/bench/whisper/voxasr-final
CLIPS_V3="$FIX/speech_long.wav $HOME/Work/rattle-src/fixtures/hello16k.wav $AUD/corpus/c1_IS1009a_300_14.wav $AUD/corpus/c4_aepyx_20_10.wav $AUD/ml/fr_a.wav $AUD/ml/de_b.wav $AUD/ml/ja_a.wav"
mkdir -p bench/whisper/parity/cpu-v3
for args in "" "--lang auto"; do
  tag=$( [ -z "$args" ] && echo en || echo auto )
  yield_lock; flock -s -o /home/pete/Work/rattle-src/bench.lock nice $REFCPU -t 4 $args $MD/ggml-large-v3.bin $CLIPS_V3 > bench/whisper/parity/cpu-v3/ref.cpu-$tag.large-v3.txt 2>/dev/null
  sleep 2
  yield_lock; flock -s -o /home/pete/Work/rattle-src/bench.lock nice $NAT whisper --device cpu -t 4 $args $MD/ggml-large-v3.bin $CLIPS_V3 > bench/whisper/parity/cpu-v3/nat.cpu-$tag.large-v3.txt 2>/dev/null
  sleep 2
done
python3 -I bench/whisper/cmp.py bench/whisper/parity/cpu-v3
echo ALLDONE
