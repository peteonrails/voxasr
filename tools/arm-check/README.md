# arm-check: voxasr on a Snapdragon laptop

A self-contained check of the native engine on real Snapdragon hardware:
the AArch64 CPU kernel sets, Vulkan on Mesa's turnip (and each fallback
forced), transcript parity against golden transcripts from the x86-64
desktop, voxtype itself on the native runtime, and a speed table. It ships
two prebuilt aarch64 binaries: `bin/voxasr` (the engine CLI, generic
ARMv8-A) and `bin/voxtype` (built like the release aarch64-cpu image:
neoverse-n1 baseline, plus `native-engine`). It
was written before anyone here had the hardware: everything it checks was
first verified under qemu-aarch64 and with Vulkan features forced off on an
RX 7800 XT (see PROGRESS.md, "aarch64").

## Run it

On the laptop (Omarchy's Snapdragon ISO, any user, no root):

```sh
tar xzf arm-check-kit-<commit>.tar.gz
cd arm-check
./fetch-models.sh        # once: 5.1 GB into ~/.local/share/voxtype/models
./run.sh                 # plug in the charger; QUICK=1 ./run.sh for a short pass
```

Copy back the one file it names at the end,
`arm-check/arm-check-results-<host>-<time>.tar.gz`.

- Read-only for the system: no sudo, nothing installed, nothing outside
  the `arm-check` directory written. `run.sh` uses no network.
- `fetch-models.sh` is the only network step. It skips models that are
  already there with the right size and sha256, so a voxtype install that
  has them needs nothing.
- `vulkaninfo` (package `vulkan-tools`) is used if installed, not needed:
  `voxasr --vk-caps` records what the engine depends on.
- Options: `MODELS_DIR=...` (default `~/.local/share/voxtype/models`),
  `QUICK=1` (3 timed runs instead of 5, no fresh-process table),
  `SKIP_SPEED=1`, `SKIP_PARITY=1`.
- Time: not measured on the hardware yet. The full run is a few hundred
  transcriptions; expect roughly 30-60 minutes, and about 10 with `QUICK=1`.

## Models (from voxtype's catalog, `src/setup/model.rs`)

| File | Size | URL |
|---|---|---|
| parakeet-tdt-0.6b-v3-Q8_0.gguf | 739,508,576 | https://models.voxtype.io/parakeet/parakeet-tdt-0.6b-v3-q8_0-gguf/parakeet-tdt-0.6b-v3-Q8_0.gguf |
| parakeet-tdt-0.6b-v3-F16.gguf | 1,255,869,856 | https://models.voxtype.io/parakeet/parakeet-tdt-0.6b-v3-f16-gguf/parakeet-tdt-0.6b-v3-F16.gguf |
| parakeet-ultra-Q8_0.gguf | 740,363,168 | https://models.voxtype.io/parakeet/parakeet-ultra-q8_0-a1539be1b849ea7463b88343e5277b373d0c4ea9/parakeet-ultra-Q8_0.gguf |
| cohere-transcribe-03-2026-Q8_0.gguf | 2,410,655,232 | https://models.voxtype.io/cohere/cohere-transcribe-03-2026-q8_0-gguf/cohere-transcribe-03-2026-Q8_0.gguf |

sha256s are in `models.txt`; the golden transcripts were made from files
with exactly those hashes.

## What it records (`arm-check-results-*/`)

1. `sys/`: `uname -a`, `/proc/cpuinfo`, `lscpu`, os-release, DMI
   (product name, BIOS), `/sys/devices/soc0`, device-tree model and
   compatible strings, CPU frequencies and governors, thermal zones at the
   start and end, AC or battery, load average, kernel/Mesa/Vulkan package
   versions (pacman), Vulkan ICDs, GPU lines from dmesg (if readable),
   `vulkaninfo --summary`, `--json` and full output (if installed),
   `voxasr --list-devices` and `voxasr --vk-caps` (JSON per device:
   driver name and Mesa version, subgroup size/min/max and operations,
   shared memory, workgroup limits, integer dot product acceleration flags,
   cooperative matrix extension and shapes, maxStorageBufferRange,
   maxMemoryAllocationSize, maxBufferSize, queue timestamp bits, memory
   heaps, and voxasr's verdict: usable or why not, int8 GEMMs on or off,
   kernels left out). `sys/identity.txt` is the one-screen version.
2. `selftest/`: `voxasr --selftest` over every CPU kernel set the chip
   reports (`neon-i8mm`, `neon-dotprod`, `neon`) and the Vulkan device;
   then Vulkan again with every optional kernel denied (all the fallback
   paths) and with the int8 GEMMs forced on (`VOXVK_INT_DOT=1`; turnip
   emulates signed packed dot products, so they are off by default there).
3. `parity/`: every model on six clips (`clips/`: 1 s to 30 s) on each CPU
   set, on Vulkan, and on Vulkan with each fallback forced: int8 GEMMs on
   (`VOXVK_INT_DOT=1`), off (`VOXVK_DENY=int_dot`), every optional kernel
   denied (`VOXVK_DENY_KERNELS=...`), and 28 KB of shared memory
   (`VOXVK_MAX_SHARED=28000`). Compared with `golden/` (also in
   `golden/golden.json`), all from the x86-64 desktop: CPU (`cpu`), the RX
   7800 XT with f32 GEMMs (`vulkan-f32`), int8 GEMMs (`vulkan-int8`), every
   optional kernel denied (`vulkan-denyopt`) and 28 KB of shared memory
   (`vulkan-shared28k`); `golden/SOURCE.txt` says what made them. `parity.tsv`
   lists which goldens each transcript equals; `differences.txt` shows
   any that differ next to the goldens; `compare.<model>.txt` is
   `voxasr --compare` (CPU against GPU encoder outputs in one process).
   `voxtype/`: `voxtype transcribe` (native runtime) per model on three
   clips, on the CPU and on Vulkan, against the same goldens. It runs
   with HOME and the XDG directories inside the results, so the user's
   voxtype config and state are neither read nor written.
4. `speed/speed.tsv`: per model on a 5 s and a 30 s clip: steady state
   (one process, a warmup, then the median of 5 runs) on the CPU at 4, 8
   and all threads, each CPU kernel set at 8 threads, Vulkan, and Vulkan
   with int8 forced; and fresh processes (load plus first transcription,
   median of 3: load ms, transcribe ms, wall ms) on the CPU and Vulkan.
   Every row has the 1-minute load average before and after, and AC or
   battery.
5. `summary.txt`: identity, selftest results, parity counts, the speed
   table. `run.log` has everything printed.

## What to expect

- CPU: each kernel set must give `cpu` golden transcripts exactly. Under
  qemu all three did, on all four models and every clip.
- Vulkan: turnip has not been run. A transcript equal to any golden is
  "same"; the default on Adreno uses f32 GEMMs, so `vulkan-f32` or `cpu`
  are the likely matches. Known near-ties: Parakeet Q8_0 `hello16k`
  ("Rattle" on the RX 7800 XT, "rattle" on the CPU), and Q8_0 `long30`
  with every optional kernel denied ("does it work." instead of "Does it
  work?", which is why that run has its own golden).
- If the Vulkan device is not used, `sys/identity.txt` and
  `sys/vk-caps.json` say why (`missing`), and the Vulkan rows are skipped.

## Which Zenbook 14

The Snapdragon Zenbook 14 is ASUS's Zenbook A14, model UX3407
([ASUS spec page](https://www.asus.com/laptops/for-home/zenbook/asus-zenbook-a14-ux3407/techspec/);
the Linux device-tree patches name the same split,
[LKML](https://lkml.indiana.edu/hypermail/linux/kernel/2504.2/01739.html)):

| Model | SoC | CPU | GPU (Mesa turnip) |
|---|---|---|---|
| UX3407QA | Snapdragon X (X1-26-100) or X Plus (X1P-42-100) | 8 Oryon cores | Adreno X1-45 (a7xx) |
| UX3407RA | Snapdragon X Elite (X1E-78-100) | 12 Oryon cores | Adreno X1-85 (a7xx) |
| UX3407NA | Snapdragon X2 Elite (X2E-88-100), 2026 | 18 cores (Oryon gen 3) | Adreno X2 series (a8xx; Mesa 26.0 or later) |

The kit tells them apart from what it records: the DMI product name
(contains `UX3407QA`, `RA` or `NA`), the device-tree compatible strings,
`/sys/devices/soc0/machine`, the core count and `CPU part` values in
`/proc/cpuinfo`, the CPU features (first-gen Oryon: `asimddp ... i8mm
bf16`, no `sve`; X2 is reported to add SVE2 and SME), and the Vulkan
device name (`Adreno X1-45`, `X1-85` or an X2 part). Things that differ
for voxasr:
- CPU: all first-gen parts pick `neon-i8mm`; X2 should too (SVE2/SME are
  not used).
- Vulkan: X1-45 and X1-85 are both a7xx with 32 KB of shared memory and
  subgroups of 128; X2 is a8xx with subgroups of 64. Mesa 26.3.2 reports
  signed packed int8 dot products as not accelerated on every Adreno, so
  the int8 GEMMs stay off; Mesa main (27.0-devel) reports them accelerated
  where the GPU has `has_compliant_dp4acc` (a7xx_gen3, so X2 but not X1),
  and then they turn on. `sys/vk-caps.json` shows which.

## Building the kit (x86-64 dev machine)

```sh
tools/arm-check/build-kit.sh            # aarch64 binary + clips, pack the tarball
GOLDEN=1 tools/arm-check/build-kit.sh   # also regenerate golden/ (needs the RX 7800 XT)
```

It cross-builds `bin/voxasr` for generic ARMv8-A and `bin/voxtype` from
`~/Work/voxtype/.worktrees/native-arm` (override with `VOXTYPE_DIR`, skip
with `SKIP_VOXTYPE=1`) with the user-space toolchain in
`~/.local/share/voxasr-arm` (see PROGRESS.md) and writes
`target/arm-check-kit-<commit>.tar.gz` (about 15 MB). `bin/`, `clips/` and `VERSION`
are build outputs and not committed; `golden/` is.
