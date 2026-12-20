#!/bin/bash
# Parity (Vulkan) then the official Vulkan and CPU tables, one after another.
cd "$(dirname "$0")/../.."
DEVS=vulkan bench/cohere/parity.sh bench/cohere/ref bench/cohere/par-r2 cohere-transcribe-03-2026-Q8_0 cohere-transcribe-03-2026-Q4_K_M parakeet-tdt-0.6b-v3-Q8_0 > bench/cohere/par-r2.log 2>&1
F=$HOME/Work/voxtype/.worktrees/rattle-poc/tests/fixtures/vad
CL="$F/speech_hello.wav
$F/speech_long.wav
$HOME/Work/rattle-src/fixtures/hello16k.wav
$HOME/Work/rattle-src/transcribe-rt/fixtures/long30.wav
$PWD/bench/corpus/c3_EN2002b_400_30.wav
$PWD/bench/corpus/c1_IS1009a_300_14.wav"
env REF=$HOME/Work/voxasr-engine/tools/reftool/target/release/reftool MODEL=cohere-transcribe-03-2026 PRECS="Q8_0 Q4_K_M" ROUNDS=3 N=5 E=3 CLIPS="$CL" bench/official.sh vulkan > bench/results/cohere-official-vulkan-2.txt 2>&1
CL="$F/speech_long.wav
$HOME/Work/rattle-src/fixtures/hello16k.wav
$PWD/bench/corpus/c1_IS1009a_300_14.wav
$PWD/bench/corpus/c3_EN2002b_400_30.wav"
env MODEL=cohere-transcribe-03-2026 PRECS="Q8_0 Q4_K_M" THREADS=8 ROUNDS=3 N=3 E=3 CLIPS="$CL" bench/official.sh cpu > bench/results/cohere-official-cpu.txt 2>&1
echo ALLDONE > bench/cohere/round2.done
