#!/bin/bash
# CPU speed: voxasr against native AVX-512 transcribe.cpp 0.5.2 (ref-native),
# per clip and thread count, interleaved.
#   steady: median of 7 transcriptions in one process after a warmup
#           (the reference runs 8 and its first, cold, run is dropped)
#   e2e:    median wall time of 7 fresh processes (load + one transcription)
# Every timed command holds the exclusive bench lock (flock -o, so children
# don't keep it) and starts only when the 1-minute load is under 8. Each row
# prints the load; the reference's zmm count is checked first.
#   bench/cpu.sh [model] [threads...]
set -u
cd "$(dirname "$0")/.."
M=${1:-$HOME/.local/share/voxtype/models/parakeet-tdt-0.6b-v3-F16.gguf}
shift || true
THREADS=${*:-1 8}
VOX=${VOX:-$PWD/target/release/voxasr}
REF=${REF:-$HOME/Work/rattle-src/ref-native/target/release/transcribe-ref}
LOCK=/home/pete/Work/rattle-src/bench.lock
CLIPS=${CLIPS:-"$HOME/Work/voxtype/.worktrees/rattle-poc/tests/fixtures/vad/speech_hello.wav
$HOME/Work/voxtype/.worktrees/rattle-poc/tests/fixtures/vad/speech_long.wav
$HOME/Work/rattle-src/fixtures/hello16k.wav
$HOME/Work/rattle-src/transcribe-rt/fixtures/long30.wav"}
REPS=7
ZMM=$(objdump -d "$REF" | grep -c zmm)
echo "# ref $REF: $ZMM zmm instructions; model $(basename "$M"); kernels $($VOX --list-devices | grep 'kernel sets')"
if [ "$ZMM" -lt 10000 ]; then echo "reference is not the native AVX-512 build" >&2; exit 1; fi
quiet() {
  while :; do
    l=$(cut -d' ' -f1 /proc/loadavg)
    awk -v l="$l" 'BEGIN { exit !(l < 8) }' && return 0
    sleep 10
  done
}
locked() { flock -x -o "$LOCK" "$@"; }
# Wall time in ms of one run, measured inside the lock.
wall() { flock -x -o "$LOCK" bash -c 't0=$(date +%s%N); nice "$@" >/dev/null 2>&1; t1=$(date +%s%N); echo $(( (t1 - t0) / 1000000 ))' _ "$@"; }
median() { sort -n | awk '{ a[NR] = $1 } END { print a[int((NR + 1) / 2)] }'; }
printf '%-13s %3s | %9s %9s | %9s %9s | %s\n' clip thr "ref st" "vox st" "ref e2e" "vox e2e" "load at start"
for f in $CLIPS; do
  for th in $THREADS; do
    quiet
    ld=$(cut -d' ' -f1-3 /proc/loadavg)
    rs=$(locked nice "$REF" "$M" "$f" "$th" $((REPS + 1)) 2>&1 >/dev/null | grep '^ref-runs-ms' | cut -d' ' -f3- | tr ' ' '\n' | median)
    quiet
    vs=$(locked nice "$VOX" --device cpu --threads "$th" --runs $REPS "$M" "$f" 2>/dev/null | cut -f4)
    re=""; ve=""
    for i in $(seq 1 $REPS); do
      quiet
      re="$re $(wall "$REF" "$M" "$f" "$th" 1)"
      ve="$ve $(wall "$VOX" --device cpu --threads "$th" "$M" "$f")"
    done
    printf '%-13s %3s | %6s ms %6s ms | %6s ms %6s ms | %s\n' "$(basename "$f" .wav)" "$th" "$rs" "$vs" \
      "$(echo $re | tr ' ' '\n' | median)" "$(echo $ve | tr ' ' '\n' | median)" "$ld"
  done
done
