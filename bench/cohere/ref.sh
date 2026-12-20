#!/bin/bash
# Reference transcripts (transcribe-cpp 0.5.2, black box) for each model on
# CPU (ref-native) and Vulkan (reftool), under the shared bench lock.
#   bench/cohere/ref.sh OUT MODEL...
set -u
. "$(dirname "$0")/clips.sh"
OUT=$1; shift
mkdir -p "$OUT"
echo "ref-native zmm: $(objdump -d "$REFCPU" | grep -c zmm)"
for m in "$@"; do
  q=$(basename "$m" .gguf)
  for f in $CLIPS; do
    n=$(basename "$f" .wav)
    flock -s -o $LOCK nice "$REFCPU" "$MD/$m.gguf" "$f" 8 1 2>"$OUT/ref-cpu.$q.$n.err" > "$OUT/ref-cpu.$q.$n.txt"
    sleep 2
    flock -s -o $LOCK nice "$REFVK" vulkan 8 0 "$MD/$m.gguf" "$f" 2>"$OUT/ref-vulkan.$q.$n.err" | cut -f7- > "$OUT/ref-vulkan.$q.$n.txt"
    sleep 2
    echo "$q $n cpu: $(cat $OUT/ref-cpu.$q.$n.txt)"
    echo "$q $n vk:  $(cat $OUT/ref-vulkan.$q.$n.txt)"
  done
done
echo DONE
