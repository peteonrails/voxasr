#!/bin/bash
# Step 3 parity: voxtype's other Whisper settings, against whisper-rs.
cd "$(dirname "$0")/../.."
P=bench/whisper/parity.sh
M="tiny.en base.en small.en small"
$P bench/whisper/parity/s3-beam "$M" "cpu vulkan" --beam
$P bench/whisper/parity/s3-timed "$M" "cpu vulkan" --timed
$P bench/whisper/parity/s3-prompt "$M" "cpu vulkan" --prompt "Voxtype on Hyprland and Wayland, with PipeWire. Dictating Rust code: cargo, clippy, rustfmt."
$P bench/whisper/parity/s3-ctxopt "$M" "cpu vulkan" --ctx-opt
CLIPSET=degen $P bench/whisper/parity/s3-beam-runs "$M" "cpu vulkan" --beam --runs 3
CLIPSET=degen $P bench/whisper/parity/s3-temp-runs "$M" "cpu vulkan" --temperature 0.4 --runs 3
echo ALLDONE
