#!/bin/bash
# The no-speech rule: the engine's default (OpenAI's start-of-transcript
# row) against whisper.cpp's stale row 0 (VOXASR_WHISPER_CPP_NOSPEECH=1),
# both traced, on the CPU, for the sets whose prompt is longer than one
# token. Compare with bench/whisper/ns.py against parity/c-<set>/ref.*.
#   bench/whisper/ns.sh BINARY
set -u
B=$1
cd "$(dirname "$0")/../.."
OUTROOT=bench/whisper/parity/ns; mkdir -p $OUTROOT
cp "$B" $OUTROOT/voxasr; B=$OUTROOT/voxasr
P="Voxtype on Hyprland and Wayland, with PipeWire. Dictating Rust code: cargo, clippy, rustfmt."
run() { # set models clipset args...
  local set=$1 models=$2 cs=$3; shift 3
  CLIPSET=$cs . bench/whisper/clips.sh
  mkdir -p $OUTROOT/$set
  for m in $models; do
    for mode in def cpp; do
      E=VOXASR_WHISPER_CPP_NOSPEECH=0; [ $mode = cpp ] && E=VOXASR_WHISPER_CPP_NOSPEECH=1
      yield_lock; env $E flock -s -o $LOCK nice $B whisper --device cpu -t 4 --trace "$@" $MD/ggml-$m.bin $CLIPS 2>/dev/null | grep -v '^step ' > $OUTROOT/$set/$mode.cpu.$m.txt
      sleep 2
    done
    echo "$set $m done"
  done
}
run c-prompt "tiny.en base.en small.en small" en --prompt "$P"
run c-timed "tiny.en base.en small.en small" en --timed
run c-en "tiny.en base.en small.en small large-v3-turbo" en
run c-ctxopt "tiny.en base.en small.en small" en --ctx-opt
run c-ml-auto "small large-v3-turbo" ml --lang auto
run c-ml-translate "small" ml --lang auto --translate
run c-ml-detect "small" ml --detect en,fr,de,es,it,ja,zh,pt
echo NSDONE
