#!/bin/bash
# Whisper parity: the engine against whisper-rs (tools/whisperref) at the
# same parameters, on each backend, over the corpus in clips.sh.
#   bench/whisper/parity.sh OUT "MODELS" "BACKENDS" [extra args for both tools]
# BACKENDS: cpu, vulkan. Each (model, backend) is one process per tool
# under the shared bench lock. Then bench/whisper/cmp.py OUT.
set -u
. "$(dirname "$0")/clips.sh"
OUT=$1; MODELS=$2; BACKENDS=$3; shift 3
mkdir -p "$OUT"
echo "args: $*" > "$OUT/args.txt"
# Like for like with whisper.cpp: its stale row-0 no-speech rule
# (the engine's default is OpenAI's start-of-transcript rule).
export VOXASR_WHISPER_CPP_NOSPEECH=${VOXASR_WHISPER_CPP_NOSPEECH:-1}
echo "VOXASR_WHISPER_CPP_NOSPEECH=$VOXASR_WHISPER_CPP_NOSPEECH" >> "$OUT/args.txt"
# Snapshot the binary so rebuilding during the sweep changes nothing.
cp "$NAT" "$OUT/voxasr" && NAT=$OUT/voxasr
echo "engine: $(git -C "$ROOT" rev-parse --short HEAD) $(git -C "$ROOT" status --short | grep -c .) changed files" >> "$OUT/args.txt"
for m in $MODELS; do
  for b in $BACKENDS; do
    tag="$b.$m"
    if [ "$b" = cpu ]; then
      yield_lock; flock -s -o $LOCK nice "$REFCPU" -t 4 "$@" "$MD/ggml-$m.bin" $CLIPS > "$OUT/ref.$tag.txt" 2> "$OUT/ref.$tag.err"
      sleep 2
      yield_lock; flock -s -o $LOCK nice "$NAT" whisper --device cpu -t 4 "$@" "$MD/ggml-$m.bin" $CLIPS > "$OUT/nat.$tag.txt" 2> "$OUT/nat.$tag.err"
    else
      yield_lock; flock -s -o $LOCK nice "$REFVK" --gpu -t 4 "$@" "$MD/ggml-$m.bin" $CLIPS > "$OUT/ref.$tag.txt" 2> "$OUT/ref.$tag.err"
      sleep 2
      yield_lock; flock -s -o $LOCK nice "$NAT" whisper --device vulkan -t 4 "$@" "$MD/ggml-$m.bin" $CLIPS > "$OUT/nat.$tag.txt" 2> "$OUT/nat.$tag.err"
    fi
    sleep 2
    python3 -I "$(dirname "$0")/cmp.py" "$OUT" "$tag"
  done
done
echo DONE
