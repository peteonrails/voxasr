#!/bin/bash
# Reference transcripts with word timestamps (transcribe-cpp 0.5.2 through
# the reftool, black box) on CPU and Vulkan, one process per clip under the
# shared bench lock.   bench/ultra/ref.sh OUT "CLIPS" MODEL...
set -u
. "$(dirname "$0")/clips.sh"
OUT=$1; LIST=$2; shift 2
mkdir -p "$OUT"
for m in "$@"; do
  for f in $LIST; do
    n=$(basename "$f" .wav)
    for d in cpu vulkan; do
      REFTOOL_WORDS=1 flock -s -o $LOCK nice "$REF" $d 8 0 "$MD/$m.gguf" "$f" 2>/dev/null \
        | awk -F'\t' 'BEGIN{OFS="\t"} $1=="ref"{print "text", $7; next} {print}' > "$OUT/ref-$d.$m.$n.w"
      sleep 2
    done
  done
done
echo DONE
