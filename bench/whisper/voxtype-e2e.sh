#!/bin/bash
# voxtype's own CLI, legacy (whisper-rs) against native, in isolated XDG
# dirs: same text? wall time of the whole process (load + one call),
# timed inside the lock, median of ROUNDS (default 3) after one warm-up
# per runtime and model (its time is printed as "cold": the first run of
# a fresh XDG_CACHE_HOME builds the driver's shader cache).
#   bench/whisper/voxtype-e2e.sh VOXTYPE_BINARY DEVICE(cpu|vulkan) "MODELS" CLIP...
B=$1; DEV=$2; MODELS=$3; shift 3
ROUNDS=${ROUNDS:-3}
S=$(mktemp -d); mkdir -p $S/cfg/voxtype $S/run $S/data $S/state $S/cache; chmod 700 $S/run
[ "$DEV" = cpu ] && printf '[inference]\ndevice = "cpu"\n' > $S/cfg/voxtype/config.toml
MD=$HOME/.local/share/voxtype/models; LOCK=/home/pete/Work/rattle-src/bench.lock
one() { # rt model clip -> "ms<TAB>text"
  while grep -q -- '-> FLOCK  ADVISORY  WRITE .*:44742734 ' /proc/locks; do sleep 5; done
  env XDG_CONFIG_HOME=$S/cfg XDG_RUNTIME_DIR=$S/run XDG_DATA_HOME=$S/data XDG_STATE_HOME=$S/state XDG_CACHE_HOME=$S/cache VOXTYPE_RUNTIME=$1 \
    flock -s -o $LOCK bash -c 's=$(date +%s%N); out=$("$@" 2>/dev/null | tail -n 1); e=$(date +%s%N); printf "%d\t%s\n" $(( (e - s) / 1000000 )) "$out"' _ \
    "$B" --engine whisper --model $MD/ggml-$2.bin transcribe "$3"
  sleep 1
}
med() { printf '%s\n' "$@" | sort -n | awk '{a[NR]=$1} END {print a[int((NR+1)/2)]}'; }
for m in $MODELS; do
  for rt in legacy native; do r=$(one $rt $m "$1"); eval "cold_$rt=${r%%	*}"; done
  for f in "$@"; do
    tl=(); tn=()
    for i in $(seq $ROUNDS); do
      r=$(one legacy $m "$f"); tl+=(${r%%	*}); o_legacy=${r#*	}
      r=$(one native $m "$f"); tn+=(${r%%	*}); o_native=${r#*	}
    done
    same=NO; [ "$o_legacy" = "$o_native" ] && same=yes
    echo "$m $DEV $(basename $f): legacy $(med "${tl[@]}") ms, native $(med "${tn[@]}") ms (all: ${tl[*]} / ${tn[*]}), same text: $same | $o_native"
  done
  echo "$m $DEV cold first run (fresh shader cache): legacy $cold_legacy ms, native $cold_native ms; load $(cut -d' ' -f1 /proc/loadavg)"
done
rm -rf $S
