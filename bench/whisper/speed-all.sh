#!/bin/bash
# Speed tables for several models and backends, one after another.
#   bench/whisper/speed-all.sh OUT "MODELS" "BACKENDS" [ROUNDS] [RUNS]
OUT=$1; MODELS=$2; BACKENDS=$3; R=${4:-3}; N=${5:-4}
for m in $MODELS; do for b in $BACKENDS; do
  python3 -I "$(dirname "$0")/speed.py" "$OUT" "$m" "$b" "$R" "$N"
  sleep 2
done; done
echo DONE
