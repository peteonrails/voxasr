#!/bin/bash
# voxasr vs the reference (ref.sh output) on each kernel set and Vulkan.
#   bench/ultra/parity.sh REFDIR OUT "CLIPS" MODEL...   (KERNELS="avx512 avx2", DEVS="cpu vulkan")
set -u
. "$(dirname "$0")/clips.sh"
REFD=$1; OUT=$2; LIST=$3; shift 3
VOX=${VOX:-$ROOT/target/release/voxasr}
KERNELS=${KERNELS:-"avx512 avx2"}
DEVS=${DEVS:-"cpu vulkan"}
mkdir -p "$OUT"
if [ -z "${SKIP_RUN:-}" ]; then
for m in "$@"; do
  for f in $LIST; do
    n=$(basename "$f" .wav)
    if [[ " $DEVS " == *" cpu "* ]]; then
      for k in $KERNELS; do
        flock -s -o $LOCK nice "$VOX" --device cpu --kernels "$k" --words "$MD/$m.gguf" "$f" 2>"$OUT/vox-$k.$m.$n.err" \
          | awk -F'\t' 'BEGIN{OFS="\t"} $1!="word"{print "text", $0; next} {print}' > "$OUT/vox-$k.$m.$n.w"; sleep 2
      done
    fi
    if [[ " $DEVS " == *" vulkan "* ]]; then
      flock -s -o $LOCK nice "$VOX" --device vulkan --words "$MD/$m.gguf" "$f" 2>"$OUT/vox-vulkan.$m.$n.err" \
        | awk -F'\t' 'BEGIN{OFS="\t"} $1!="word"{print "text", $0; next} {print}' > "$OUT/vox-vulkan.$m.$n.w"; sleep 2
    fi
  done
done
fi
python3 -I "$(dirname "$0")/table.py" "$REFD" "$OUT" "$KERNELS" "$DEVS" "$LIST" "$@"
