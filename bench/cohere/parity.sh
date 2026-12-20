#!/bin/bash
# Transcript parity against bench/cohere/ref.sh's reference transcripts:
# voxasr on each CPU kernel set (vs ref-native) and on Vulkan (vs reftool).
#   bench/cohere/parity.sh REFDIR OUT MODEL...      (KERNELS="portable avx2 avx512")
# Each run is one process under the shared bench lock, ~2 s apart.
set -u
. "$(dirname "$0")/clips.sh"
REFD=$1; OUT=$2; shift 2
VOX=${VOX:-$ROOT/target/release/voxasr}
KERNELS=${KERNELS:-"portable avx2 avx512"}
DEVS=${DEVS:-"cpu vulkan"}
mkdir -p "$OUT"
for m in "$@"; do
  for f in $CLIPS; do
    n=$(basename "$f" .wav)
    if [[ " $DEVS " == *" cpu "* ]]; then
      for k in $KERNELS; do
        flock -s -o $LOCK nice "$VOX" --device cpu --kernels "$k" "$MD/$m.gguf" "$f" 2>"$OUT/vox-$k.$m.$n.err" > "$OUT/vox-$k.$m.$n.txt"; sleep 2
      done
    fi
    if [[ " $DEVS " == *" vulkan "* ]]; then
      flock -s -o $LOCK nice "$VOX" --device vulkan "$MD/$m.gguf" "$f" 2>"$OUT/vox-vulkan.$m.$n.err" > "$OUT/vox-vulkan.$m.$n.txt"; sleep 2
    fi
  done
done
norm() { tr -s ' \n' ' ' < "$1" | sed -e 's/^ //' -e 's/ $//'; }
for m in "$@"; do
  echo "## $m"
  same=0; total=0
  for f in $CLIPS; do
    n=$(basename "$f" .wav); row=""
    if [[ " $DEVS " == *" cpu "* ]]; then
      for k in $KERNELS; do
        total=$((total+1))
        if [ "$(norm $OUT/vox-$k.$m.$n.txt)" == "$(norm $REFD/ref-cpu.$m.$n.txt)" ]; then row="$row $k:same"; same=$((same+1)); else row="$row $k:DIFF"; fi
      done
    fi
    if [[ " $DEVS " == *" vulkan "* ]]; then
      total=$((total+1))
      if [ "$(norm $OUT/vox-vulkan.$m.$n.txt)" == "$(norm $REFD/ref-vulkan.$m.$n.txt)" ]; then row="$row vulkan:same"; same=$((same+1)); else row="$row vulkan:DIFF"; fi
    fi
    printf '%-22s%s\n' "$n" "$row"
  done
  echo "identical: $same / $total"
done
