#!/bin/bash
# Fault injection on Vulkan: each fault, with and without --fallback.
# Prints voxasr's exit status, its stderr's last line and the transcript.
set -u
cd "$(dirname "$0")/.."
M=${MODEL:-$HOME/.local/share/voxtype/models/parakeet-tdt-0.6b-v3-F16.gguf}
F=$HOME/Work/voxtype/.worktrees/rattle-poc/tests/fixtures/vad/speech_long.wav
V=${VOX:-$PWD/target/release/voxasr}
ERR=$(mktemp); trap "rm -f $ERR" EXIT
for fault in device_lost@1 device_lost@3 fence_timeout@1 fence_timeout@4; do
  for fb in "" --fallback; do
    out=$(VOXASR_FAULT=$fault nice "$V" --device vulkan $fb "$M" "$F" 2>"$ERR"); st=$?
    printf '%-16s %-10s exit %d | %s | %s\n' "$fault" "${fb:-none}" "$st" "$(grep -v 'model loaded' "$ERR" | tail -1 | sed 's|/home/[^ ]*/||g')" "$out"
  done
done
