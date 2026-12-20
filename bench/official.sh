#!/bin/bash
# Official speed tables: voxasr against transcribe.cpp 0.5.2.
#   bench/official.sh cpu|vulkan
# Env: PRECS (default "F16 Q8_0"), THREADS (cpu default "1 8", vulkan "8"),
#      MODEL (file name before -<prec>.gguf, default parakeet-tdt-0.6b-v3),
#      CLIPS (newline-separated paths), ROUNDS (3), N (7), E (5).
#
# A row is one backend x precision x clip x thread count. Each row checks the
# reference's zmm count, records the load, then runs ROUNDS rounds of:
#   steady: reference and voxasr back to back under one exclusive lock, each
#           a single process that warms up once and reports the median of N
#   e2e:    E pairs of fresh processes (load + one transcription), each pair
#           under the lock, wall time measured inside it
# The order inside a pair alternates (ref first, then voxasr first), so
# neither engine always runs into the other's cache or clock state. The row
# reports the median over rounds of each round's median, the voxasr/ref ratio
# of each round, and whether the transcripts matched in every round.
# The machine is shared: the load is not waited out. A/B interleaving is
# what makes the comparison valid; absolute times move with the load.
set -u
cd "$(dirname "$0")/.."
BACKEND=${1:?cpu or vulkan}
PRECS=${PRECS:-"F16 Q8_0"}
ROUNDS=${ROUNDS:-3}
N=${N:-7}
E=${E:-5}
MDIR=$HOME/.local/share/voxtype/models
VOX=${VOX:-$PWD/target/release/voxasr}
LOCK=/home/pete/Work/rattle-src/bench.lock
CLIPS=${CLIPS:-"$HOME/Work/voxtype/.worktrees/rattle-poc/tests/fixtures/vad/speech_hello.wav
$HOME/Work/voxtype/.worktrees/rattle-poc/tests/fixtures/vad/speech_long.wav
$HOME/Work/rattle-src/fixtures/hello16k.wav
$HOME/Work/rattle-src/transcribe-rt/fixtures/long30.wav
$PWD/bench/long35.wav"}
if [ "$BACKEND" = cpu ]; then
  REF=${REF:-$HOME/Work/rattle-src/ref-native/target/release/transcribe-ref}
  THREADS=${THREADS:-"1 8"}
  DEV=cpu
else
  REF=${REF:-$PWD/tools/reftool/target/release/reftool}
  THREADS=${THREADS:-8}
  DEV=vulkan:0
fi
ZMM_WANT=17336

median() { sort -n | awk '{ a[NR] = $1 } END { print a[int((NR + 1) / 2)] }'; }
now() { date +%s%N; }
trim() { sed -e 's/^[[:space:]]*//' -e 's/[[:space:]]*$//'; }

# Steady runs. Each prints "<median ms>\t<transcript>". fd 9 (the lock) is
# closed for the child so nothing it spawns can hold the lock.
ref_steady() {
  if [ "$BACKEND" = cpu ]; then
    local err; err=$(mktemp)
    local text; text=$(nice "$REF" "$M" "$f" "$th" $((N + 1)) 2>"$err" 9>&-)
    # The reference has no warmup: drop its first (cold) run.
    printf '%s\t%s\n' "$(grep '^ref-runs-ms' "$err" | cut -d' ' -f3- | tr ' ' '\n' | median)" "$(echo "$text" | trim)"
    rm -f "$err"
  else
    nice "$REF" vulkan "$th" "$N" "$M" "$f" 2>/dev/null 9>&- | awk -F'\t' '{ print $4 "\t" $7 }'
  fi
}
vox_steady() {
  nice "$VOX" --device "$DEV" --threads "$th" --runs "$N" "$M" "$f" 2>/dev/null 9>&- | awk -F'\t' '{ print $4 "\t" $7 }'
}
ref_once() {
  if [ "$BACKEND" = cpu ]; then nice "$REF" "$M" "$f" "$th" 1 >/dev/null 2>&1 9>&-
  else nice "$REF" vulkan "$th" 0 "$M" "$f" >/dev/null 2>&1 9>&-; fi
}
vox_once() { nice "$VOX" --device "$DEV" --threads "$th" "$M" "$f" >/dev/null 2>&1 9>&-; }
wall() { local t0; t0=$(now); "$@"; echo $(( ($(now) - t0) / 1000000 )); }

echo "# $(date -Is) backend $BACKEND; voxasr $(git rev-parse --short HEAD)$(git diff --quiet HEAD -- crates tools || echo +dirty); ref $REF"
echo "# $($VOX --list-devices | grep -E 'kernel sets|^vulkan:0' | tr '\n' ';')"
printf '%-5s %-13s %3s | %9s %9s %6s | %9s %9s %6s | %-4s | %s\n' prec clip thr "ref st" "vox st" "ratio" "ref e2e" "vox e2e" "ratio" text "zmm, load at start (1/5/15 min)$([ "$BACKEND" = vulkan ] && echo ', gpu busy %')"
for prec in $PRECS; do
  M=$MDIR/${MODEL:-parakeet-tdt-0.6b-v3}-$prec.gguf
  for f in $CLIPS; do
    for th in $THREADS; do
      zmm=$(objdump -d "$REF" | grep -c zmm)
      if [ "$zmm" -ne "$ZMM_WANT" ]; then echo "reference has $zmm zmm instructions, want $ZMM_WANT" >&2; exit 1; fi
      ld=$(cut -d' ' -f1-3 /proc/loadavg)
      [ "$BACKEND" = vulkan ] && ld="$ld, gpu $(cat /sys/class/drm/card*/device/gpu_busy_percent 2>/dev/null | tr '\n' ' ' | trim)%, vram used $(awk '{ s += $1 } END { printf "%d", s / 1048576 }' /sys/class/drm/card*/device/mem_info_vram_used 2>/dev/null) MiB"
      rs_all=""; vs_all=""; re_all=""; ve_all=""; rst=""; ret=""; same=yes
      for r in $(seq 1 "$ROUNDS"); do
        {
          flock -x 9
          if [ $((r % 2)) = 1 ]; then rl=$(ref_steady); vl=$(vox_steady)
          else vl=$(vox_steady); rl=$(ref_steady); fi
        } 9>"$LOCK"
        rs=$(echo "$rl" | cut -f1); vs=$(echo "$vl" | cut -f1)
        [ "$(echo "$rl" | cut -f2- | trim)" = "$(echo "$vl" | cut -f2- | trim)" ] || same=NO
        re=""; ve=""
        for i in $(seq 1 "$E"); do
          {
            flock -x 9
            if [ $(((r + i) % 2)) = 0 ]; then a=$(wall ref_once); b=$(wall vox_once)
            else b=$(wall vox_once); a=$(wall ref_once); fi
          } 9>"$LOCK"
          re="$re $a"; ve="$ve $b"
        done
        rem=$(echo $re | tr ' ' '\n' | median); vem=$(echo $ve | tr ' ' '\n' | median)
        echo "#   $prec $(basename "$f" .wav) t$th round $r: steady ref $rs vox $vs | e2e ref [$re ] vox [$ve ] -> $rem / $vem"
        rs_all="$rs_all $rs"; vs_all="$vs_all $vs"; re_all="$re_all $rem"; ve_all="$ve_all $vem"
        rst="$rst $(awk -v a="$vs" -v b="$rs" 'BEGIN { printf "%.2f", a / b }')"
        ret="$ret $(awk -v a="$vem" -v b="$rem" 'BEGIN { printf "%.2f", a / b }')"
      done
      R=$(echo $rs_all | tr ' ' '\n' | median); V=$(echo $vs_all | tr ' ' '\n' | median)
      RE=$(echo $re_all | tr ' ' '\n' | median); VE=$(echo $ve_all | tr ' ' '\n' | median)
      printf '%-5s %-13s %3s | %6.1f ms %6.1f ms %6.2f | %6s ms %6s ms %6.2f | %-4s | %s, %s; ratios st [%s ] e2e [%s ]\n' \
        "$prec" "$(basename "$f" .wav)" "$th" "$R" "$V" "$(awk -v a="$V" -v b="$R" 'BEGIN { print a / b }')" \
        "$RE" "$VE" "$(awk -v a="$VE" -v b="$RE" 'BEGIN { print a / b }')" "$same" "$zmm" "$ld" "$rst" "$ret"
    done
  done
done
echo "# done $(date -Is)"
