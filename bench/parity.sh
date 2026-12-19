#!/bin/bash
# Transcript parity: voxasr on every CPU kernel set and on Vulkan against
# transcribe-cpp 0.5.2 (ref-native on the CPU, the reftool on Vulkan), for
# the F16 and Q8_0 Parakeet TDT v3 models, on every fixture.
#   bench/parity.sh [out_dir]
# Writes one transcript per (engine, model, fixture) and prints a table.
set -u
cd "$(dirname "$0")/.."
OUT=${1:-bench/parity}
mkdir -p "$OUT"
MD=$HOME/.local/share/voxtype/models
FIX=$HOME/Work/voxtype/.worktrees/rattle-poc/tests/fixtures/vad
CLIPS="$FIX/speech_hello.wav $FIX/speech_long.wav $FIX/speech_quiet.wav $FIX/speech_padded.wav
$HOME/Work/rattle-src/fixtures/hello16k.wav $HOME/Work/rattle-src/transcribe-rt/fixtures/long30.wav $PWD/bench/long35.wav"
VOX=${VOX:-$PWD/target/release/voxasr}
REFCPU=${REFCPU:-$HOME/Work/rattle-src/ref-native/target/release/transcribe-ref}
REFVK=${REFVK:-$PWD/tools/reftool/target/release/reftool}
echo "ref-native zmm: $(objdump -d "$REFCPU" | grep -c zmm)"
for q in F16 Q8_0; do
  M=$MD/parakeet-tdt-0.6b-v3-$q.gguf
  for f in $CLIPS; do
    n=$(basename "$f" .wav)
    nice "$REFCPU" "$M" "$f" 8 1 2>/dev/null > "$OUT/ref-cpu.$q.$n.txt"
    nice "$REFVK" vulkan 8 0 "$M" "$f" 2>/dev/null | cut -f7- > "$OUT/ref-vulkan.$q.$n.txt"
    for k in portable avx2 avx512; do
      nice "$VOX" --device cpu --kernels "$k" "$M" "$f" 2>/dev/null > "$OUT/vox-$k.$q.$n.txt"
    done
    nice "$VOX" --device vulkan "$M" "$f" 2>/dev/null > "$OUT/vox-vulkan.$q.$n.txt"
  done
done
printf '%-6s %-14s | %-9s %-9s %-9s | %-9s\n' model fixture portable avx2 avx512 vulkan
fail=0
for q in F16 Q8_0; do
  for f in $CLIPS; do
    n=$(basename "$f" .wav)
    row=""
    for k in portable avx2 avx512; do
      if cmp -s "$OUT/vox-$k.$q.$n.txt" "$OUT/ref-cpu.$q.$n.txt"; then row="$row same     "; else row="$row DIFFERS  "; fail=1; fi
    done
    if cmp -s "$OUT/vox-vulkan.$q.$n.txt" "$OUT/ref-vulkan.$q.$n.txt"; then v="same"; else v="DIFFERS"; fail=1; fi
    printf '%-6s %-14s |%s | %s\n' "$q" "$n" "$row" "$v"
  done
done
exit $fail
