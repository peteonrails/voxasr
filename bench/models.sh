#!/bin/bash
# Speed tables for any model: voxasr against transcribe.cpp 0.5.2 (the
# reftool, the library voxtype's GGUF worker runs) on the same GGUF.
#   MODEL=<file.gguf> CLIPS="<wav> ..." bench/models.sh cpu|vulkan
# Env: THREADS (cpu default "8", vulkan "8"), ROUNDS (3), N (7), E (5),
#      LANG_ARG (passed to voxasr as --language and to the reftool as
#      REFTOOL_LANG).
#
# The method is bench/official.sh's: per row (clip x thread count), ROUNDS
# rounds of
#   steady: reference and voxasr back to back under one exclusive lock, each
#           a single process that warms up once and reports the median of N
#   e2e:    E pairs of fresh processes (load + one transcription), each pair
#           under the lock, wall time measured inside it
# with the order inside a pair alternating. The lock covers one short
# measurement at a time; its fd is closed for the children. The machine is
# shared, so the load (and on Vulkan the GPU's busy percent and VRAM in use)
# is recorded with each row instead of waited out.
set -u
cd "$(dirname "$0")/.."
BACKEND=${1:?cpu or vulkan}
M=${MODEL:?MODEL=<file.gguf>}
CLIPS=${CLIPS:?CLIPS=<wav ...>}
ROUNDS=${ROUNDS:-3}
N=${N:-7}
E=${E:-5}
THREADS=${THREADS:-8}
VOX=${VOX:-$PWD/target/release/voxasr}
REF=${REF:-$PWD/tools/reftool/target/release/reftool}
LOCK=/home/pete/Work/rattle-src/bench.lock
LANG_ARG=${LANG_ARG:-}
if [ "$BACKEND" = cpu ]; then DEV=cpu; RB=cpu; else DEV=vulkan:0; RB=vulkan; fi
VOXL=(); [ -n "$LANG_ARG" ] && VOXL=(--language "$LANG_ARG")

median() { sort -n | awk '{ a[NR] = $1 } END { print a[int((NR + 1) / 2)] }'; }
now() { date +%s%N; }
trim() { sed -e 's/^[[:space:]]*//' -e 's/[[:space:]]*$//'; }
# VRAM in use on the card with the most VRAM (the discrete GPU).
vram() {
  local best=0 used=0 d t
  for d in /sys/class/drm/card[0-9]*/device; do
    [ -f "$d/mem_info_vram_total" ] || continue
    t=$(cat "$d/mem_info_vram_total")
    if [ "$t" -gt "$best" ]; then best=$t; used=$(cat "$d/mem_info_vram_used"); fi
  done
  [ "$best" -gt 0 ] && echo "vram $((used >> 20))/$((best >> 20)) MiB"
}

ref_steady() { REFTOOL_LANG=$LANG_ARG nice "$REF" "$RB" "$th" "$N" "$M" "$f" 2>/dev/null 9>&- | awk -F'\t' '{ print $4 "\t" $7 }'; }
vox_steady() { nice "$VOX" --device "$DEV" --threads "$th" "${VOXL[@]}" --runs "$N" "$M" "$f" 2>/dev/null 9>&- | awk -F'\t' '{ print $4 "\t" $7 }'; }
ref_once() { REFTOOL_LANG=$LANG_ARG nice "$REF" "$RB" "$th" 0 "$M" "$f" >/dev/null 2>&1 9>&-; }
vox_once() { nice "$VOX" --device "$DEV" --threads "$th" "${VOXL[@]}" "$M" "$f" >/dev/null 2>&1 9>&-; }
wall() { local t0; t0=$(now); "$@"; echo $(( ($(now) - t0) / 1000000 )); }

echo "# $(date -Is) backend $BACKEND; model $(basename "$M"); voxasr $(git rev-parse --short HEAD)$(git diff --quiet HEAD -- crates tools || echo +dirty); ref $REF (zmm $(objdump -d "$REF" | grep -c zmm))"
printf '%-16s %3s | %9s %9s %6s | %9s %9s %6s | %-4s | %s\n' clip thr "ref st" "vox st" "ratio" "ref e2e" "vox e2e" "ratio" text "load (1/5/15 min)$([ "$BACKEND" = vulkan ] && echo ', gpu busy %, vram used')"
for f in $CLIPS; do
  for th in $THREADS; do
    ld=$(cut -d' ' -f1-3 /proc/loadavg)
    [ "$BACKEND" = vulkan ] && ld="$ld, gpu $(cat /sys/class/drm/card*/device/gpu_busy_percent 2>/dev/null | tr '\n' ' ' | trim), $(vram)"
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
        sleep 1
      done
      rem=$(echo $re | tr ' ' '\n' | median); vem=$(echo $ve | tr ' ' '\n' | median)
      echo "#   $(basename "$f" .wav) t$th round $r: steady ref $rs vox $vs | e2e ref [$re ] vox [$ve ] -> $rem / $vem"
      rs_all="$rs_all $rs"; vs_all="$vs_all $vs"; re_all="$re_all $rem"; ve_all="$ve_all $vem"
      rst="$rst $(awk -v a="$vs" -v b="$rs" 'BEGIN { printf "%.2f", a / b }')"
      ret="$ret $(awk -v a="$vem" -v b="$rem" 'BEGIN { printf "%.2f", a / b }')"
      sleep 2
    done
    R=$(echo $rs_all | tr ' ' '\n' | median); V=$(echo $vs_all | tr ' ' '\n' | median)
    RE=$(echo $re_all | tr ' ' '\n' | median); VE=$(echo $ve_all | tr ' ' '\n' | median)
    printf '%-16s %3s | %6.1f ms %6.1f ms %6.2f | %6s ms %6s ms %6.2f | %-4s | %s; ratios st [%s ] e2e [%s ]\n' \
      "$(basename "$f" .wav)" "$th" "$R" "$V" "$(awk -v a="$V" -v b="$R" 'BEGIN { print a / b }')" \
      "$RE" "$VE" "$(awk -v a="$VE" -v b="$RE" 'BEGIN { print a / b }')" "$same" "$ld" "$rst" "$ret"
  done
done
echo "# done $(date -Is)"
