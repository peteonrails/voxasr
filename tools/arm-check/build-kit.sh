#!/bin/bash
# Build the Snapdragon check kit on the x86-64 dev machine:
#   1. cross-build bin/voxasr for aarch64 (generic ARMv8-A; the kernel set
#      is chosen at run time), with the user-space toolchain in
#      ~/.local/share/voxasr-arm (see PROGRESS.md, "Toolchain");
#   2. copy the clips into clips/;
#   3. with GOLDEN=1, regenerate golden/ from this machine's x86-64 build:
#      CPU (best kernel set), Vulkan with the int8 GEMMs (the RX 7800 XT's
#      default) and Vulkan with f32 GEMMs (VOXVK_INT_DOT=0, Adreno's default);
#   4. pack target/arm-check-kit-<commit>.tar.gz to copy to the laptop.
# Run under the bench lock's shared mode on the shared machine.
set -eu
KIT=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$KIT/../.." && pwd)
MD=${MODELS_DIR:-$HOME/.local/share/voxtype/models}
MODELS="parakeet-tdt-0.6b-v3-Q8_0 parakeet-tdt-0.6b-v3-F16 parakeet-ultra-Q8_0 cohere-transcribe-03-2026-Q8_0"
CLIPS="speech_hello speech_long speech_quiet speech_padded hello16k long30"
declare -A SRC=(
  [speech_hello]=$HOME/Work/voxtype/tests/fixtures/vad/speech_hello.wav
  [speech_long]=$HOME/Work/voxtype/tests/fixtures/vad/speech_long.wav
  [speech_quiet]=$HOME/Work/voxtype/tests/fixtures/vad/speech_quiet.wav
  [speech_padded]=$HOME/Work/voxtype/tests/fixtures/vad/speech_padded.wav
  [hello16k]=$HOME/Work/rattle-src/fixtures/hello16k.wav
  [long30]=$HOME/Work/rattle-src/transcribe-rt/fixtures/long30.wav
)
REV=$(git -C "$ROOT" rev-parse --short HEAD)
DIRTY=$(git -C "$ROOT" status --porcelain --untracked-files=no -- crates tools/cli | grep -q . && echo "-dirty" || true)

# 1. aarch64 binary
. "$HOME/.local/share/voxasr-arm/env.sh"
(cd "$ROOT" && $XCARGO build -j8 --release --target aarch64-unknown-linux-gnu -p voxasr-cli)
mkdir -p "$KIT/bin" "$KIT/clips"
llvm-strip --strip-debug -o "$KIT/bin/voxasr" "$ROOT/target/aarch64-unknown-linux-gnu/release/voxasr"

# 2. clips
for c in $CLIPS; do cp "${SRC[$c]}" "$KIT/clips/$c.wav"; done

# 3. golden transcripts, invoked exactly as run.sh invokes the kit binary
if [ "${GOLDEN:-0}" = 1 ]; then
  (cd "$ROOT" && cargo build -j8 --release -p voxasr-cli)
  X86=$ROOT/target/release/voxasr
  ALL=""; for c in $CLIPS; do ALL="$ALL $KIT/clips/$c.wav"; done
  for g in cpu vulkan-int8 vulkan-f32; do
    mkdir -p "$KIT/golden/$g"
    for m in $MODELS; do
      case $g in
        cpu) out=$("$X86" --threads 8 --device cpu "$MD/$m.gguf" $ALL 2>/dev/null);;
        vulkan-int8) out=$(VOXVK_INT_DOT=1 "$X86" --threads 8 --device vulkan:0 "$MD/$m.gguf" $ALL 2>/dev/null);;
        vulkan-f32) out=$(VOXVK_INT_DOT=0 "$X86" --threads 8 --device vulkan:0 "$MD/$m.gguf" $ALL 2>/dev/null);;
      esac
      for c in $CLIPS; do
        printf '%s\n' "$out" | grep -F "$KIT/clips/$c.wav	" | cut -f2- > "$KIT/golden/$g/$m.$c.txt"
        [ -s "$KIT/golden/$g/$m.$c.txt" ] || { echo "empty golden $g $m $c"; exit 1; }
      done
    done
  done
  {
    echo "engine $REV$DIRTY, generated $(date -Is)"
    echo "cpu: x86-64 $("$X86" --list-devices | sed -n 's/^cpu kernel sets: .*(using \(.*\))/\1/p') kernels, 8 threads, $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2)"
    echo "vulkan: $("$X86" --list-devices | grep '^vulkan:0' | cut -d'[' -f1)"
    echo "models: sha256 as in models.txt"
  } > "$KIT/golden/SOURCE.txt"
  python3 - "$KIT/golden" <<'PY'
import json, os, sys
g = sys.argv[1]
out = {}
for kind in sorted(d for d in os.listdir(g) if os.path.isdir(os.path.join(g, d))):
    for f in sorted(os.listdir(os.path.join(g, kind))):
        model, clip, _ = f.rsplit('.', 2)
        text = open(os.path.join(g, kind, f), encoding='utf-8').read().rstrip('\n')
        out.setdefault(kind, {}).setdefault(model, {})[clip] = text
json.dump({"source": open(os.path.join(g, 'SOURCE.txt')).read().splitlines(), "golden": out}, open(os.path.join(g, 'golden.json'), 'w'), indent=1, ensure_ascii=False)
PY
fi

# 4. pack
echo "voxasr arm-check kit, engine $REV$DIRTY, built $(date -Is)" > "$KIT/VERSION"
file "$KIT/bin/voxasr" | cut -d, -f1-2 >> "$KIT/VERSION"
tar -C "$KIT/.." -czf "$ROOT/target/arm-check-kit-$REV.tar.gz" \
  --exclude='arm-check/arm-check-results-*' arm-check
ls -la "$ROOT/target/arm-check-kit-$REV.tar.gz"
