#!/bin/bash
# Step 2 parity: multilingual models, auto-detect, translation, constrained
# detection, and English at voxtype's defaults.
cd "$(dirname "$0")/../.."
P=bench/whisper/parity.sh
CLIPSET=ml $P bench/whisper/parity/ml-auto "small large-v3-turbo" "cpu vulkan" --lang auto
CLIPSET=ml $P bench/whisper/parity/ml-translate "small large-v3-turbo" "cpu vulkan" --lang auto --translate
CLIPSET=ml $P bench/whisper/parity/ml-detect "small large-v3-turbo" "cpu vulkan" --detect en,fr,de,es,it,ja,zh,pt
$P bench/whisper/parity/en-multi "small large-v3-turbo" "cpu vulkan"
CLIPSET=ml $P bench/whisper/parity/ml-auto-v3 "large-v3" "vulkan" --lang auto
$P bench/whisper/parity/en-v3 "large-v3" "vulkan"
echo ALLDONE
