#!/bin/bash
# voxasr hardware check for Snapdragon (AArch64) laptops. One command:
#
#   ./run.sh            full run (about 30-60 minutes; plug in the charger)
#   QUICK=1 ./run.sh    fewer timed runs, no fresh-process table (about 10)
#
# Reads only. Needs no root, installs nothing, uses no network. Writes one
# directory, arm-check-results-<host>-<time>/, and a .tar.gz of it next to
# this script: copy that file back.
#
# Env: MODELS_DIR (default ~/.local/share/voxtype/models), QUICK=1,
#      SKIP_SPEED=1, SKIP_PARITY=1.
set -u
KIT=$(cd "$(dirname "$0")" && pwd)
BIN=$KIT/bin/voxasr
MODELS_DIR=${MODELS_DIR:-$HOME/.local/share/voxtype/models}
QUICK=${QUICK:-0}
STAMP=$(date +%Y%m%d-%H%M%S)
RES=$KIT/arm-check-results-$(hostname 2>/dev/null || echo host)-$STAMP
mkdir -p "$RES"/{sys,selftest,parity,speed}
LOG=$RES/run.log
exec > >(tee -a "$LOG") 2>&1

MODELS="parakeet-tdt-0.6b-v3-Q8_0 parakeet-tdt-0.6b-v3-F16 parakeet-ultra-Q8_0 cohere-transcribe-03-2026-Q8_0"
CLIPS="speech_hello speech_long speech_quiet speech_padded hello16k long30"
SPEED_CLIPS="hello16k long30"
# Kernels a device may drop when they do not fit; denying them all runs
# every fallback path.
OPTIONAL_KERNELS=gemm_big4,gemm_big8,gemm_big4_q8,gemm_big4_q4k,gemm_big4_q6k,attention_flash,attention_flash64,attention_flash160,attention_plain_flash,quant_q8i,gemm_big4_q8i,gemm_big4_q4ki

say() { printf '\n== %s\n' "$*"; }
now_ms() { echo $(( $(date +%s%N) / 1000000 )); }
load1() { cut -d' ' -f1 /proc/loadavg; }
on_ac() {
  local v=unknown
  for p in /sys/class/power_supply/*; do
    [ -r "$p/type" ] || continue
    case "$(cat "$p/type")" in Mains|USB) [ -r "$p/online" ] && [ "$(cat "$p/online")" = 1 ] && v=ac && break; v=battery;; esac
  done
  echo $v
}
copy_if() { [ -r "$1" ] && cat "$1" > "$RES/sys/$2" 2>/dev/null; }

say "voxasr arm-check $(cat "$KIT/VERSION" 2>/dev/null | head -1)"
echo "results: $RES"
if [ ! -x "$BIN" ]; then echo "no $BIN: unpack the kit tarball, which carries the prebuilt binary"; exit 1; fi
if ! "$BIN" --list-devices > "$RES/sys/list-devices.txt" 2>&1; then
  echo "the binary does not run here:"; cat "$RES/sys/list-devices.txt"; exit 1
fi

# ------------------------------------------------------------------ system
say "1/5 system"
cp "$KIT/VERSION" "$RES/kit-version.txt" 2>/dev/null
uname -a > "$RES/sys/uname.txt"
copy_if /proc/cpuinfo cpuinfo.txt
copy_if /proc/meminfo meminfo.txt
copy_if /etc/os-release os-release.txt
copy_if /proc/cmdline cmdline.txt
copy_if /proc/device-tree/model dt-model.txt
[ -r /proc/device-tree/compatible ] && tr '\0' '\n' < /proc/device-tree/compatible > "$RES/sys/dt-compatible.txt"
for f in sys_vendor product_name product_version product_family product_sku board_name bios_version bios_date; do
  [ -r /sys/class/dmi/id/$f ] && echo "$f: $(cat /sys/class/dmi/id/$f 2>/dev/null)"
done > "$RES/sys/dmi.txt"
for f in machine family soc_id revision serial_number; do
  [ "$f" = serial_number ] && continue
  [ -r /sys/devices/soc0/$f ] && echo "$f: $(cat /sys/devices/soc0/$f 2>/dev/null)"
done > "$RES/sys/soc0.txt"
command -v lscpu >/dev/null && lscpu > "$RES/sys/lscpu.txt" 2>&1
nproc > "$RES/sys/nproc.txt"
for c in /sys/devices/system/cpu/cpu[0-9]*; do
  echo "$(basename $c) max_khz=$(cat $c/cpufreq/cpuinfo_max_freq 2>/dev/null) governor=$(cat $c/cpufreq/scaling_governor 2>/dev/null)"
done > "$RES/sys/cpufreq.txt"
for z in /sys/class/thermal/thermal_zone*; do echo "$(cat $z/type 2>/dev/null) $(cat $z/temp 2>/dev/null)"; done > "$RES/sys/thermal-start.txt"
echo "power: $(on_ac)" > "$RES/sys/power.txt"
cat /proc/loadavg > "$RES/sys/loadavg-start.txt"
if command -v pacman >/dev/null; then
  pacman -Q 2>/dev/null | grep -E '^(linux|linux-[a-z0-9-]+|mesa|vulkan-[a-z0-9-]+|vulkan-icd-loader|libdrm|linux-firmware[a-z0-9-]*|glibc) ' > "$RES/sys/packages.txt"
fi
ls -l /usr/share/vulkan/icd.d/ /etc/vulkan/icd.d/ > "$RES/sys/vulkan-icds.txt" 2>&1
ls -l /dev/dri/ > "$RES/sys/dev-dri.txt" 2>&1
dmesg 2>/dev/null | grep -iE 'adreno|msm|a7xx|gpu|zap|firmware' | tail -50 > "$RES/sys/dmesg-gpu.txt"
if command -v vulkaninfo >/dev/null; then
  vulkaninfo --summary > "$RES/sys/vulkaninfo-summary.txt" 2>&1
  (cd "$RES/sys" && vulkaninfo --json > vulkaninfo-json.log 2>&1)
  vulkaninfo > "$RES/sys/vulkaninfo-full.txt" 2>&1
else
  echo "vulkaninfo not installed (vulkan-tools); --vk-caps below has what voxasr needs" > "$RES/sys/vulkaninfo-summary.txt"
fi
"$BIN" --vk-caps > "$RES/sys/vk-caps.json" 2>&1
# Which machine this is.
{
  echo "dmi product: $(cat /sys/class/dmi/id/product_name 2>/dev/null)"
  echo "dt model:    $(tr -d '\0' < /proc/device-tree/model 2>/dev/null)"
  echo "soc0:        $(tr '\n' ' ' < "$RES/sys/soc0.txt")"
  echo "cores:       $(nproc); cpu parts: $(grep -i 'CPU part' /proc/cpuinfo | sort | uniq -c | tr -s ' ' | tr '\n' ';')"
  echo "features:    $(grep -m1 -i '^Features' /proc/cpuinfo | cut -d: -f2)"
  echo "kernel sets: $(grep 'cpu kernel sets' "$RES/sys/list-devices.txt")"
  echo "vulkan:      $(grep -E '^vulkan:|not used|^auto' "$RES/sys/list-devices.txt" | tr '\n' ' ')"
  echo "power:       $(on_ac)"
} | tee "$RES/sys/identity.txt"
SETS=$(sed -n 's/^cpu kernel sets: \(.*\) (using.*/\1/p' "$RES/sys/list-devices.txt" | tr -d ',')
ARM_SETS=$(for s in $SETS; do [ "$s" != portable ] && echo "$s"; done)
VK=0; grep -q '^auto -> vulkan' "$RES/sys/list-devices.txt" && VK=1
INTDOT_EXT=0; grep -q '"extension": true, "4x8BitPacked' "$RES/sys/vk-caps.json" && INTDOT_EXT=1
echo "CPU sets to test: $ARM_SETS; usable Vulkan device: $VK; integer dot extension: $INTDOT_EXT"

# Models present?
HAVE=""
for m in $MODELS; do
  if [ -r "$MODELS_DIR/$m.gguf" ]; then HAVE="$HAVE $m"; else echo "missing model: $MODELS_DIR/$m.gguf (see models.txt; skipped)"; fi
done
echo "models: $HAVE" > "$RES/models-present.txt"
if [ -z "$HAVE" ]; then echo "no models: run ./fetch-models.sh first (needs the internet)"; fi
clip() { echo "$KIT/clips/$1.wav"; }
ALLCLIPS=""; for c in $CLIPS; do ALLCLIPS="$ALLCLIPS $(clip $c)"; done

# ---------------------------------------------------------------- selftest
say "2/5 selftest"
run_st() {
  local name=$1; shift
  env "$@" "$BIN" --selftest --threads 8 > "$RES/selftest/$name.log" 2>&1
  local rc=$?
  echo "selftest $name: exit $rc, $(grep -c FAIL "$RES/selftest/$name.log") FAIL, $(tail -1 "$RES/selftest/$name.log")" | tee -a "$RES/selftest/summary.txt"
}
# Every CPU set the chip reports, and the Vulkan device auto picks.
run_st cpu-and-vulkan VOXASR_DEVICE=auto
if [ $VK = 1 ]; then
  run_st vulkan-fallback-kernels VOXVK_DENY_KERNELS=$OPTIONAL_KERNELS
  [ $INTDOT_EXT = 1 ] && run_st vulkan-int8-forced VOXVK_INT_DOT=1
fi

# ------------------------------------------------------------------ parity
G=$KIT/golden
GOLDENS="cpu vulkan-f32 vulkan-int8 vulkan-denyopt vulkan-shared28k"
# One process per model and backend, every clip; "path<TAB>text" per clip.
# Arguments: tag, model, extra environment ("" or VAR=value), then CLI flags.
parity_run() {
  local tag=$1 m=$2 e=$3; shift 3
  env $e "$BIN" --threads 8 "$@" "$MODELS_DIR/$m.gguf" $ALLCLIPS > "$RES/parity/$tag.$m.out" 2> "$RES/parity/$tag.$m.err"
  echo $?
}
match() {  # which goldens a transcript equals
  local m=$1 c=$2 f=$3 hit=""
  for g in $GOLDENS; do
    [ -r "$G/$g/$m.$c.txt" ] && cmp -s "$f" "$G/$g/$m.$c.txt" && hit="$hit${hit:+,}$g"
  done
  echo "${hit:-NONE}"
}
if [ "${SKIP_PARITY:-0}" != 1 ] && [ -n "$HAVE" ]; then
  say "3/5 transcript parity (golden: x86-64 CPU, RX 7800 XT Vulkan f32 and int8)"
  printf 'backend\tmodel\tclip\texpect\tmatches\tresult\n' > "$RES/parity/parity.tsv"
  BACKENDS=""
  for s in $ARM_SETS; do BACKENDS="$BACKENDS cpu-$s"; done
  [ $VK = 1 ] && BACKENDS="$BACKENDS vulkan"
  [ $VK = 1 ] && [ $INTDOT_EXT = 1 ] && BACKENDS="$BACKENDS vulkan-int8forced"
  # Each VOXVK fallback forced: no int8 GEMMs, every optional kernel
  # denied, and 28 KB of shared memory (drops gemm_big8, plain flash).
  [ $VK = 1 ] && BACKENDS="$BACKENDS vulkan-noint vulkan-denyopt vulkan-shared28k"
  for b in $BACKENDS; do
    for m in $HAVE; do
      case $b in
        cpu-*) rc=$(parity_run $b $m "" --device cpu --kernels ${b#cpu-}); expect=cpu;;
        vulkan) rc=$(parity_run $b $m "" --device vulkan); expect=vulkan;;
        vulkan-int8forced) rc=$(parity_run $b $m VOXVK_INT_DOT=1 --device vulkan); expect=vulkan-int8;;
        vulkan-noint) rc=$(parity_run $b $m VOXVK_DENY=int_dot --device vulkan); expect=vulkan;;
        vulkan-denyopt) rc=$(parity_run $b $m VOXVK_DENY_KERNELS=$OPTIONAL_KERNELS --device vulkan); expect=vulkan;;
        vulkan-shared28k) rc=$(parity_run $b $m VOXVK_MAX_SHARED=28000 --device vulkan); expect=vulkan;;
      esac
      for c in $CLIPS; do
        f=$RES/parity/$b.$m.$c.txt
        grep -F "$(clip $c)	" "$RES/parity/$b.$m.out" | cut -f2- > "$f"
        hit=$(match $m $c "$f")
        case $expect in
          cpu) [[ ",$hit," == *",cpu,"* ]] && r=same || r=DIFFERS;;
          vulkan) [ "$hit" != NONE ] && r=same || r=DIFFERS;;
          vulkan-int8) [[ ",$hit," == *",vulkan-int8,"* ]] && r=same || r=DIFFERS;;
        esac
        [ -s "$f" ] || r="EMPTY(exit $rc)"
        printf '%s\t%s\t%s\t%s\t%s\t%s\n' $b $m $c $expect "$hit" "$r" | tee -a "$RES/parity/parity.tsv"
        if [ "$r" = DIFFERS ]; then
          { echo "== $b $m $c"; echo "got:    $(cat "$f")"; for g in $GOLDENS; do [ -r "$G/$g/$m.$c.txt" ] && echo "$g: $(cat "$G/$g/$m.$c.txt")"; done; } >> "$RES/parity/differences.txt"
        fi
      done
    done
  done
  # CPU against GPU inside one process: the encoder outputs' difference.
  if [ $VK = 1 ]; then
    for m in $HAVE; do
      "$BIN" --compare "$MODELS_DIR/$m.gguf" "$(clip hello16k)" > "$RES/parity/compare.$m.txt" 2>&1
    done
  fi
fi

# ----------------------------------------------------------------- voxtype
# The shipping path: `voxtype transcribe` with the native runtime, on the CPU
# and on Vulkan. HOME and XDG dirs point into the results so nothing of the
# user's voxtype (config, state, GPU quarantine notes) is read or written.
if [ "${SKIP_PARITY:-0}" != 1 ] && [ -n "$HAVE" ] && [ -x "$KIT/bin/voxtype" ]; then
  say "3b/5 voxtype transcribe (native runtime)"
  V=$RES/voxtype
  mkdir -p "$V"/home/{cfg,state,data,cache,run}
  chmod 700 "$V/home/run"
  "$KIT/bin/voxtype" --version > "$V/version.txt" 2>&1
  printf 'device\tmodel\tclip\tmatches\tresult\n' > "$V/voxtype.tsv"
  DEVS=cpu; [ $VK = 1 ] && DEVS="cpu vulkan"
  for d in $DEVS; do
    for m in $HAVE; do
      case $m in cohere-*) fam=cohere;; *) fam=parakeet;; esac
      cfg=$V/$d.$m.toml
      printf 'engine = "%s"\n\n[%s]\nmodel = "%s"\nruntime = "native"\n\n[inference]\ndevice = "%s"\n' $fam $fam "$MODELS_DIR/$m.gguf" $d > "$cfg"
      for c in speech_long hello16k long30; do
        f=$V/$d.$m.$c.txt
        env HOME="$V/home" XDG_CONFIG_HOME="$V/home/cfg" XDG_STATE_HOME="$V/home/state" XDG_DATA_HOME="$V/home/data" \
          XDG_CACHE_HOME="$V/home/cache" XDG_RUNTIME_DIR="$V/home/run" \
          "$KIT/bin/voxtype" -c "$cfg" -v transcribe "$(clip $c)" > "$V/$d.$m.$c.out" 2> "$V/$d.$m.$c.err"
        tail -1 "$V/$d.$m.$c.out" > "$f"
        hit=$(match $m $c "$f")
        if [ $d = cpu ]; then [[ ",$hit," == *",cpu,"* ]] && r=same || r=DIFFERS; else [ "$hit" != NONE ] && r=same || r=DIFFERS; fi
        [ -s "$f" ] || r=EMPTY
        printf '%s\t%s\t%s\t%s\t%s\n' $d $m $c "$hit" "$r" | tee -a "$V/voxtype.tsv"
      done
    done
  done
fi

# ------------------------------------------------------------------- speed
NPROC=$(nproc)
if [ "$QUICK" = 1 ]; then RUNS=3; FRESH=0; else RUNS=5; FRESH=3; fi
audio_s() {  # duration of a 16 kHz mono 16-bit wav from its size
  local n; n=$(stat -c %s "$1"); awk -v n=$n 'BEGIN{printf "%.2f", (n-44)/32000}'
}
row() { printf '%s\n' "$*" | tee -a "$RES/speed/speed.tsv"; }
steady() {  # tag device threads kernels model clip [VAR=value]
  local tag=$1 d=$2 th=$3 k=$4 m=$5 c=$6 e=${7:-}
  local l0 l1 out
  l0=$(load1)
  out=$(env $e "$BIN" --device $d --runs $RUNS --threads $th ${k:+--kernels $k} "$MODELS_DIR/$m.gguf" "$(clip $c)" 2> "$RES/speed/$tag.$th.${k:-auto}.$m.$c.err")
  l1=$(load1)
  local med min
  med=$(echo "$out" | awk -F'\t' '$1=="voxasr"{print $4}'); min=$(echo "$out" | awk -F'\t' '$1=="voxasr"{print $6}')
  local dev; dev=$(sed -n 's/^voxasr: device \(.*\), [0-9]* CPU threads.*/\1/p' "$RES/speed/$tag.$th.${k:-auto}.$m.$c.err" | head -1)
  local a; a=$(audio_s "$(clip $c)")
  row "steady	$tag	$th	${k:-auto}	$dev	$m	$c	$a	${med:-ERR}	${min:-ERR}	$(awk -v a=$a -v m=${med:-0} 'BEGIN{ if (m>0) printf "%.1f", a*1000/m; else print "-" }')	-	-	$l0	$l1	$(on_ac)"
}
fresh() {  # a new process per run: load + first transcription; tag device threads model clip
  local tag=$1 d=$2 th=$3 m=$4 c=$5
  local i t0 t1 l0 l1 walls="" loads="" totals=""
  l0=$(load1)
  for i in $(seq $FRESH); do
    t0=$(now_ms)
    "$BIN" --device $d --timings --threads $th "$MODELS_DIR/$m.gguf" "$(clip $c)" > /dev/null 2> "$RES/speed/fresh.$tag.$th.$m.$c.$i.err"
    t1=$(now_ms)
    walls="$walls $((t1 - t0))"
    loads="$loads $(sed -n 's/.*model loaded in \([0-9]*\) ms.*/\1/p' "$RES/speed/fresh.$tag.$th.$m.$c.$i.err" | head -1)"
    totals="$totals $(sed -n 's/.*, total \([0-9.]*\) ms .*/\1/p' "$RES/speed/fresh.$tag.$th.$m.$c.$i.err" | head -1)"
  done
  l1=$(load1)
  local mw ml mt
  mw=$(echo $walls | tr ' ' '\n' | sort -n | awk '{a[NR]=$1} END{print a[int((NR+1)/2)]}')
  ml=$(echo $loads | tr ' ' '\n' | sort -n | awk '{a[NR]=$1} END{print a[int((NR+1)/2)]}')
  mt=$(echo $totals | tr ' ' '\n' | sort -n | awk '{a[NR]=$1} END{print a[int((NR+1)/2)]}')
  local a; a=$(audio_s "$(clip $c)")
  row "fresh	$tag	$th	auto	-	$m	$c	$a	${mt:-ERR}	-	-	${ml:-ERR}	${mw:-ERR}	$l0	$l1	$(on_ac)"
}
if [ "${SKIP_SPEED:-0}" != 1 ] && [ -n "$HAVE" ]; then
  say "4/5 speed (steady: $RUNS runs after a warmup, median; fresh: $FRESH new processes, median)"
  echo "kind	backend	threads	kernels	device	model	clip	audio_s	transcribe_ms	min_ms	x_realtime	load_ms	wall_ms	load1_before	load1_after	power" | tee "$RES/speed/speed.tsv"
  THREADS="4 8"; [ "$NPROC" != 4 ] && [ "$NPROC" != 8 ] && THREADS="$THREADS $NPROC"
  for m in $HAVE; do
    for c in $SPEED_CLIPS; do
      for th in $THREADS; do steady cpu cpu $th "" $m $c; done
      # Each CPU set at 8 threads: are the tiers faster than each other?
      for s in $ARM_SETS; do steady cpu cpu 8 $s $m $c; done
      if [ $VK = 1 ]; then
        steady vulkan vulkan 8 "" $m $c
        [ $INTDOT_EXT = 1 ] && steady vulkan-int8forced vulkan 8 "" $m $c VOXVK_INT_DOT=1
      fi
      if [ "$FRESH" -gt 0 ]; then
        fresh cpu cpu 8 $m $c
        [ "$NPROC" != 8 ] && fresh cpu cpu $NPROC $m $c
        [ $VK = 1 ] && fresh vulkan vulkan 8 $m $c
      fi
    done
  done
fi

# ----------------------------------------------------------------- summary
say "5/5 summary"
for z in /sys/class/thermal/thermal_zone*; do echo "$(cat $z/type 2>/dev/null) $(cat $z/temp 2>/dev/null)"; done > "$RES/sys/thermal-end.txt"
cat /proc/loadavg > "$RES/sys/loadavg-end.txt"
{
  echo "voxasr arm-check, $(date -Is)"
  echo "kit: $(head -1 "$KIT/VERSION" 2>/dev/null)"
  echo
  cat "$RES/sys/identity.txt"
  echo
  echo "selftest:"; sed 's/^/  /' "$RES/selftest/summary.txt" 2>/dev/null
  if [ -r "$RES/parity/parity.tsv" ]; then
    echo; echo "parity (same/DIFFERS/EMPTY per backend):"
    awk -F'\t' 'NR>1{n[$1" "$6]++} END{for (k in n) print "  " k ": " n[k]}' "$RES/parity/parity.tsv" | sort
    [ -s "$RES/parity/differences.txt" ] && echo "  differences: parity/differences.txt"
  fi
  if [ -r "$RES/voxtype/voxtype.tsv" ]; then
    echo; echo "voxtype transcribe (native runtime):"
    awk -F'\t' 'NR>1{n[$1" "$5]++} END{for (k in n) print "  " k ": " n[k]}' "$RES/voxtype/voxtype.tsv" | sort
  fi
  if [ -r "$RES/speed/speed.tsv" ]; then
    echo; echo "speed (ms per transcription, x realtime; steady unless marked):"
    awk -F'\t' 'NR>1{printf "  %-6s %-18s %3s %-12s %-32s %-9s %9s ms %7sx  load %s->%s %s\n", $1, $2, $3, $4, $6, $7, $9, $11, $14, $15, $16}' "$RES/speed/speed.tsv"
  fi
} > "$RES/summary.txt"
cat "$RES/summary.txt"
tar -C "$KIT" -czf "$RES.tar.gz" "$(basename "$RES")"
echo
echo "done: copy back $RES.tar.gz"
