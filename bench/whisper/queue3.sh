#!/bin/bash
# The runs after c73fbff (no-speech from logits row 0), one shared job at
# a time, yielding to queued exclusive waiters; then speed; then voxtype.
cd "$(dirname "$0")/../.."
. bench/whisper/clips.sh
P=bench/whisper/parity.sh
export NAT=$PWD/bench/whisper/voxasr-final
yield_lock; (cd tools/whisperref && PATH=$ROOT/bench/whisper/glslc-wrap:$PATH flock -s -o $LOCK nice cargo build --release --features vulkan --target-dir target-vk > $ROOT/bench/whisper/logs/build-ref-vk2.log 2>&1); sleep 2
# Steps 1-2 on the CPU.
$P bench/whisper/parity/c-en "tiny.en base.en small.en small large-v3-turbo" "cpu"
CLIPSET=ml $P bench/whisper/parity/c-ml-auto "small large-v3-turbo" "cpu" --lang auto
CLIPSET=ml $P bench/whisper/parity/c-ml-translate "small" "cpu" --lang auto --translate
CLIPSET=ml $P bench/whisper/parity/c-ml-detect "small" "cpu" --detect en,fr,de,es,it,ja,zh,pt
# Step 3, both backends.
M="tiny.en base.en small.en small"
$P bench/whisper/parity/c-prompt "$M" "cpu vulkan" --prompt "Voxtype on Hyprland and Wayland, with PipeWire. Dictating Rust code: cargo, clippy, rustfmt."
$P bench/whisper/parity/c-timed "$M" "cpu vulkan" --timed
$P bench/whisper/parity/c-ctxopt "$M" "cpu vulkan" --ctx-opt
$P bench/whisper/parity/c-beam "$M" "cpu vulkan" --beam
CLIPSET=degen $P bench/whisper/parity/c-beam-runs "$M" "cpu vulkan" --beam --runs 3
CLIPSET=degen $P bench/whisper/parity/c-temp-runs "$M" "cpu vulkan" --temperature 0.4 --runs 3
# Vulkan, steps 1-2.
$P bench/whisper/parity/v-en "tiny.en base.en small.en small large-v3-turbo large-v3" "vulkan"
CLIPSET=ml $P bench/whisper/parity/v-ml-auto "small large-v3-turbo large-v3" "vulkan" --lang auto
CLIPSET=ml $P bench/whisper/parity/v-ml-translate "small large-v3" "vulkan" --lang auto --translate
CLIPSET=ml $P bench/whisper/parity/v-ml-detect "small large-v3-turbo" "vulkan" --detect en,fr,de,es,it,ja,zh,pt
echo PARITYDONE
bench/whisper/speed-all.sh bench/whisper/speed/final "tiny.en base.en small.en large-v3-turbo" "vulkan cpu" 3 4
bench/whisper/speed-all.sh bench/whisper/speed/final "large-v3" "vulkan" 3 4
echo SPEEDDONE
bench/whisper/queue2.sh
echo ALLDONE
