#!/bin/bash
# AArch64 transcript parity: the aarch64 build under qemu-aarch64 user-mode
# emulation, on each AArch64 kernel set, against the x86-64 build's CPU path
# (avx512, avx2, portable) on the same clips. Emulated times mean nothing;
# only transcripts are compared.
#   bench/arm_parity.sh [out_dir]
# Env: ARM_BIN (aarch64 voxasr), X86_BIN, QEMU_LD_PREFIX (aarch64 sysroot),
#      QEMU_CPU (default max,sve=off: has dotprod and i8mm), THREADS (8),
#      MODELS, CLIPS, ARM_SETS, X86_SETS to narrow a run.
set -u
cd "$(dirname "$0")/.."
OUT=${1:-bench/arm-parity}
mkdir -p "$OUT"
MD=$HOME/.local/share/voxtype/models
FIX=$HOME/Work/voxtype/tests/fixtures/vad
ARM_BIN=${ARM_BIN:-$PWD/target/aarch64-unknown-linux-gnu/release/voxasr}
X86_BIN=${X86_BIN:-$PWD/target/release/voxasr}
QEMU_CPU=${QEMU_CPU:-max,sve=off}
THREADS=${THREADS:-8}
MODELS=${MODELS:-"parakeet-tdt-0.6b-v3-F16 parakeet-tdt-0.6b-v3-Q8_0 parakeet-ultra-Q8_0 cohere-transcribe-03-2026-Q8_0"}
CLIPS=${CLIPS:-"$FIX/speech_hello.wav $FIX/speech_long.wav $FIX/speech_quiet.wav $FIX/speech_padded.wav $HOME/Work/rattle-src/fixtures/hello16k.wav"}
ARM_SETS=${ARM_SETS:-"neon-i8mm neon-dotprod neon"}
X86_SETS=${X86_SETS:-"avx512 avx2 portable"}
for m in $MODELS; do
  M=$MD/$m.gguf
  for f in $CLIPS; do
    n=$(basename "$f" .wav)
    for k in $X86_SETS; do
      "$X86_BIN" --device cpu --threads "$THREADS" --kernels "$k" "$M" "$f" 2>/dev/null > "$OUT/x86-$k.$m.$n.txt"
    done
    for k in $ARM_SETS; do
      qemu-aarch64 -cpu "$QEMU_CPU" -L "$QEMU_LD_PREFIX" "$ARM_BIN" --device cpu --threads "$THREADS" --kernels "$k" "$M" "$f" 2>"$OUT/arm-$k.$m.$n.err" > "$OUT/arm-$k.$m.$n.txt"
    done
  done
done
# One row per (model, clip): each set's transcript against x86 avx512.
printf '%-32s %-14s |' model clip
for k in $X86_SETS $ARM_SETS; do printf ' %-12s' "$k"; done
echo
fail=0
for m in $MODELS; do
  for f in $CLIPS; do
    n=$(basename "$f" .wav)
    base=$OUT/x86-avx512.$m.$n.txt
    printf '%-32s %-14s |' "$m" "$n"
    for k in $X86_SETS; do
      if cmp -s "$OUT/x86-$k.$m.$n.txt" "$base"; then printf ' %-12s' same; else printf ' %-12s' DIFFERS; fail=1; fi
    done
    for k in $ARM_SETS; do
      if [ ! -s "$OUT/arm-$k.$m.$n.txt" ]; then printf ' %-12s' EMPTY; fail=1
      elif cmp -s "$OUT/arm-$k.$m.$n.txt" "$base"; then printf ' %-12s' same; else printf ' %-12s' DIFFERS; fail=1; fi
    done
    echo
  done
done
exit $fail
