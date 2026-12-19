#!/bin/bash
# Benchmark voxasr (Rattle verdict build) against transcribe.cpp 0.5.2 on Vulkan.
#   bench/run.sh [steady_runs] [e2e_runs]
# Steady state: model loaded once, one warmup, median of N transcriptions.
# End to end: a fresh process per clip (load + device init + one run), median of M.
# Every timed part runs under an exclusive lock on bench.lock, after the
# 1-minute load average drops below 3.
set -e
cd "$(dirname "$0")/.."
N=${1:-7}
E=${2:-5}
MODEL=$HOME/.local/share/voxtype/models/parakeet-tdt-0.6b-v3-F16.gguf
CLIPS="$HOME/Work/voxtype/.worktrees/rattle-poc/tests/fixtures/vad/speech_hello.wav
$HOME/Work/voxtype/.worktrees/rattle-poc/tests/fixtures/vad/speech_long.wav
$HOME/Work/rattle-src/fixtures/hello16k.wav
$PWD/bench/long35.wav"
VOX=${VOX:-$PWD/bazel-bin/cli/voxasr_cli}
REF=$PWD/reftool/target/release/reftool
LOCK=/home/pete/Work/rattle-src/bench.lock

wait_quiet() {
  for i in $(seq 1 360); do
    l=$(cut -d' ' -f1 /proc/loadavg)
    if awk -v l="$l" 'BEGIN{exit !(l < 3)}'; then return 0; fi
    sleep 10
  done
  echo "load never dropped below 3" >&2; exit 1
}

ns() { date +%s%N; }

for clip in $CLIPS; do
  wait_quiet
  echo "# load $(cut -d' ' -f1-3 /proc/loadavg)"
  flock -x -o $LOCK bash -c "
    $REF vulkan 8 $N $MODEL $clip 2>/dev/null
    $VOX --device vulkan:0 --threads 8 --runs $N $MODEL $clip 2>/dev/null
    $REF vulkan 8 $N $MODEL $clip 2>/dev/null
    $VOX --device vulkan:0 --threads 8 --runs $N $MODEL $clip 2>/dev/null
  "
done

for clip in $CLIPS; do
  wait_quiet
  name=$(basename $clip)
  flock -x -o $LOCK bash -c "
    r=(); v=()
    for i in \$(seq 1 $E); do
      t0=\$(date +%s%N); $REF vulkan 8 0 $MODEL $clip >/dev/null 2>&1; t1=\$(date +%s%N); r+=(\$(( (t1 - t0) / 1000000 )))
      t0=\$(date +%s%N); $VOX --device vulkan:0 --threads 8 $MODEL $clip >/dev/null 2>&1; t1=\$(date +%s%N); v+=(\$(( (t1 - t0) / 1000000 )))
    done
    echo e2e ref $name \$(printf '%s\n' \"\${r[@]}\" | sort -n | sed -n \"\$(( ($E + 1) / 2 ))p\") ms
    echo e2e voxasr $name \$(printf '%s\n' \"\${v[@]}\" | sort -n | sed -n \"\$(( ($E + 1) / 2 ))p\") ms
  "
done
