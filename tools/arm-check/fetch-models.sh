#!/bin/bash
# Download the check's four models (5.1 GB) into the voxtype models directory,
# verifying size and sha256. Skips files that are already there and correct.
# The only step of the kit that uses the network.
#   ./fetch-models.sh            all four
#   ./fetch-models.sh parakeet-tdt-0.6b-v3-Q8_0.gguf ...   some of them
set -u
KIT=$(cd "$(dirname "$0")" && pwd)
MODELS_DIR=${MODELS_DIR:-$HOME/.local/share/voxtype/models}
mkdir -p "$MODELS_DIR"
fail=0
grep -v '^#' "$KIT/models.txt" | while read -r name size sha url; do
  [ -n "$name" ] || continue
  if [ $# -gt 0 ] && ! printf '%s\n' "$@" | grep -qx "$name"; then continue; fi
  f=$MODELS_DIR/$name
  if [ -r "$f" ] && [ "$(stat -c %s "$f")" = "$size" ]; then
    if [ "$(sha256sum "$f" | cut -d' ' -f1)" = "$sha" ]; then echo "have $name"; continue; fi
    echo "$name: sha256 differs, downloading again"
  fi
  echo "downloading $name ($((size / 1048576)) MiB)"
  curl -fL --retry 5 -C - -o "$f.part" "$url" || { echo "download failed: $url"; exit 1; }
  if [ "$(stat -c %s "$f.part")" != "$size" ] || [ "$(sha256sum "$f.part" | cut -d' ' -f1)" != "$sha" ]; then
    echo "$name: size or sha256 mismatch; left as $f.part"; exit 1
  fi
  mv "$f.part" "$f"
  echo "ok $name"
done || fail=1
exit $fail
