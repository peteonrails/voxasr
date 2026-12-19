#!/bin/bash
# Diarization speed: voxasr's native Sortformer against transcribe-cpp 0.5.2's
# DIARIZE role (diar-eval), steady state (model loaded, one warmup, median of
# N whole-file runs), interleaved ref/voxasr/ref/voxasr under an exclusive
# lock on bench.lock. The load average is recorded, not waited for.
#   bench/diar.sh [N] [wav...]      (DEVICES="cpu vulkan" by default)
set -e
cd "$(dirname "$0")/.."
N=${1:-3}; shift || true
WAVS=${*:-$HOME/Work/voxasr-research/data/ami/TS3003a.wav}
MODEL=${MODEL:-$HOME/Work/voxasr-research/models/diar_streaming_sortformer_4spk-v2.1-Q8_0.gguf}
REF=${REF:-$HOME/Work/voxasr-research/diar-eval/target/release/diar-eval}
VOX=${VOX:-$PWD/target/release/voxasr}
LOCK=/home/pete/Work/rattle-src/bench.lock
THREADS=${THREADS:-8}
echo "# reftool zmm: $(objdump -d $REF | grep -c zmm); voxasr $(git rev-parse --short HEAD); model $(basename $MODEL)"
for wav in $WAVS; do
  for dev in ${DEVICES:-cpu vulkan}; do
    flock -x -o $LOCK bash -c "
      for round in 1 2; do
        echo \"# $(basename $wav) $dev round \$round, load \$(cut -d' ' -f1-3 /proc/loadavg)\"
        nice $REF $dev $THREADS $MODEL $wav /dev/null --repeat $N | sed 's/^/ref /'
        nice $VOX diarize --device $dev --threads $THREADS --mode B --feed-ms 0 --runs $N --rttm /dev/null $MODEL $wav 2>&1 | sed 's/^/vox /'
      done
    "
  done
done
