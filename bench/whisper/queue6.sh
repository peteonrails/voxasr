#!/bin/bash
# flash_attention parity: whisper-rs with flash attention on (CPU and
# Vulkan) against the engine, and whisper-rs FA on vs off for scale.
cd "$(dirname "$0")/../.."
ROOT=$PWD; . bench/whisper/clips.sh
yield_lock; (cd tools/whisperref && flock -s -o $LOCK nice cargo build --release --target-dir target-cpu > $ROOT/bench/whisper/logs/build-ref-cpu-fa.log 2>&1; echo "EXIT $?" >> $ROOT/bench/whisper/logs/build-ref-cpu-fa.log); sleep 2
yield_lock; (cd tools/whisperref && PATH=$ROOT/bench/whisper/glslc-wrap:$PATH flock -s -o $LOCK nice cargo build --release --features vulkan --target-dir target-vk > $ROOT/bench/whisper/logs/build-ref-vk-fa.log 2>&1; echo "EXIT $?" >> $ROOT/bench/whisper/logs/build-ref-vk-fa.log); sleep 2
yield_lock; flock -s -o $LOCK nice cargo build --release --target-dir target-dev > bench/whisper/logs/build-dev-fa.log 2>&1; sleep 2
export NAT=$ROOT/target-dev/release/voxasr
bench/whisper/parity.sh bench/whisper/parity/c-fa "tiny.en base.en small.en large-v3-turbo" "cpu vulkan" --flash-attn
echo FADONE
