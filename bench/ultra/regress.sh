#!/bin/bash
# Two voxasr builds on the same clips: byte-identical transcripts and word times?
#   bench/ultra/regress.sh OLD_VOX NEW_VOX OUT "CLIPS" MODEL...   (DEVS="avx512 vulkan")
set -u
. "$(dirname "$0")/clips.sh"
OLD=$1; NEW=$2; OUT=$3; LIST=$4; shift 4
DEVS=${DEVS:-"avx512 vulkan"}
mkdir -p "$OUT"
for m in "$@"; do
  for f in $LIST; do
    n=$(basename "$f" .wav)
    for d in $DEVS; do
      if [ $d = vulkan ]; then a="--device vulkan"; else a="--device cpu --kernels $d"; fi
      for b in old new; do
        v=$OLD; [ $b = new ] && v=$NEW
        flock -s -o $LOCK nice "$v" $a --words "$MD/$m.gguf" "$f" > "$OUT/$b.$d.$m.$n.w" 2>/dev/null; sleep 2
      done
    done
  done
done
for m in "$@"; do
  same=0; tot=0; diff=""
  for f in $LIST; do n=$(basename "$f" .wav); for d in $DEVS; do
    tot=$((tot+1)); if cmp -s "$OUT/old.$d.$m.$n.w" "$OUT/new.$d.$m.$n.w"; then same=$((same+1)); else diff="$diff $d:$n"; fi
  done; done
  echo "$m: old == new (text and word times) on $same/$tot;$diff"
done
