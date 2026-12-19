# voxasr progress log

## 2026-12-18

### Reference (transcribe.cpp 0.5.2 as a black box, `reftool/`)

8 threads, best of 3 runs, model `parakeet-tdt-0.6b-v3-F16.gguf`. The machine
was busy (Rattle bootstrap, other agents), so timings move by +-30%.

| Fixture | Audio | Transcript | CPU | Vulkan (RX 7800 XT) |
|---|---|---|---|---|
| speech_hello.wav | 1.0 s | Hello world. | 51.5 ms | 42.8 ms |
| speech_long.wav | 4.8 s | This is a longer test of voice activity detection with multiple words and phrases. | 94-144 ms | 51.2 ms |
| hello16k.wav | 4.9 s | Hello comma this is Vox type written in Rattle period new line does it work question mark. | 106-120 ms | 47.9 ms |

Model load: 277 ms (CPU, mmap), 508 ms (Vulkan).

### Milestones

1. GGUF reader, WAV reader, mel frontend, FastConformer encoder, TDT greedy
   decoder, CPU backend: **all three transcripts identical to the reference
   on the first run** (plain-Rust twin).
2. Vulkan backend (voxvk + 8 shaders): all three transcripts identical.
3. `--selftest`: every op on Vulkan vs the CPU reference, random inputs,
   max relative error 1e-7 .. 2e-6 (threshold 1e-3).
4. `--compare`: full model, CPU vs GPU joint-network input (encoder
   output projected), max relative error 8e-7 .. 2e-5, transcripts identical.
5. Bazel module (`MODULE.bazel`, `engine/`, `cli/`, `voxvk/`) analyzes
   cleanly; waiting for the Rattle compiler to finish bootstrapping.

### Performance (plain-Rust twin, `-C target-cpu=x86-64-v3`, 8 threads)

| Step | hello16k.wav total | Notes |
|---|---|---|
| CPU v1 | 560 ms | dot-product 4x4 GEMM, rows split across threads |
| CPU v2 | 163-175 ms | packed 16-column panels, 6x16 outer-product microkernel, K blocked by 256, N split across threads, barrier + RwLock tiles to write rows back |
| Vulkan v1 | 109 ms | 64x64 tiled GEMM, one submit per transcription |
| Vulkan v2 | 48-59 ms | split-K GEMM (+ reduce kernel), mel frames on 4 threads |

Per-pass GPU time (hello16k, T=61 encoder frames): ~33 ms, of which GEMM
21 ms, attention 5.4 ms, split-K reduce 3.5 ms, layer norm 1.5 ms.

### Decisions

- **CPU weights F32, GPU weights F16.** The CPU inner loop is then pure FMA
  with no conversion; cost is 2.4 GB resident on the CPU path. The GPU keeps
  the file's F16 bytes and unpacks in the shader.
- **CPU threading without unsafe.** Each op uses `std::thread::scope`;
  outputs are split with `split_at_mut`. The GEMM splits N (so each thread
  streams only its slice of the weights), computes into a per-thread tile
  behind an `RwLock`, waits on a `Barrier`, then each thread copies its rows
  out of every tile. Measured spawn overhead: 58 us per scope with 7 spawns.
- **Small ops use fewer threads** (one per 64k values) because spawning costs
  more than the work for T~60.
- **Decode on the CPU for both backends**, four threads (measured: 1 thread
  34 ms, 2: 17 ms, 4: 13 ms, 8: 22 ms on hello16k).
- **Split-K on the GPU** when a GEMM has fewer than ~320 workgroups: at T=61
  a 1024x1024 projection has only 16 64x64 tiles. 146 us -> 45 us.

### More performance work (twin)

- LSTM: input and recurrent weights interleaved per gate row at load, one
  GEMV over [x; h] per layer (half the thread regions per predictor step).
- Fast `exp` (range reduction + degree-6 polynomial, < 4e-7 relative error,
  unit-tested) for SiLU, sigmoid, tanh and softmax on the CPU. Rattle's
  `f32::exp` goes through f64 with a correctness proof and would cost
  ~16 million slow calls per encoder pass.
- Relative positions computed once per planned capacity; a clip copies the
  middle rows.
- Attention: scores by groups of 8 lanes with `subgroupClusteredAdd`, and the
  score array in shared memory shrunk to 1024 entries for T <= 1024 (a
  second pipeline handles up to 6144). Shared-memory size was limiting
  occupancy: 160 us -> 50 us per layer at T=61.
- GEMM v3: BK=32, 16-byte vector loads of A and of F16 B (8 halves), next
  K slice prefetched into registers. Same speed as v2 at T=61; the GEMM is
  latency-bound at this size (~2.5-4 TFLOPS).

Vulkan, RX 7800 XT, best of 5 (reference in parentheses):
speech_hello 21-25 ms (42.8), speech_long 37-39 ms (51.2), hello16k
45-48 ms (47.9).

### NVIDIA (GTX 1660 Ti on the build server, Docker `rc-120-vulkan` image,
NVIDIA ICD json written by hand since the container toolkit didn't mount one)

- Detected as `vulkan:0 NVIDIA GeForce GTX 1660 Ti [discrete, 6390 MiB]`,
  chosen by auto.
- `--selftest`: all 15 op checks pass (max rel err 1.4e-7 .. 2.1e-6).
- Transcripts identical to the reference on all three fixtures.
- Times (i9-9900KF host, shared): speech_hello 64 ms, speech_long 109 ms,
  hello16k 131 ms (GPU encode ~45-54 ms; the CPU decode loop on that host
  is slower, 50-70 ms). CPU backend there: 144 / 275 / 297 ms.
- The reference tool couldn't run there (built on this Zen 5 host, SIGILL
  on the i9), so no transcribe.cpp timing on NVIDIA.

### Proved part

`extents/` is a plain-Rattle crate (`src/lib.rt`, `#[total]`, contracts):
`fits(len, rows, cols)` ensures `result ≡ true → rows * cols ≤ len`, and
`gemm_fits` for both operands of a matmul. Every Vulkan dispatch asserts
these before recording, since shaders index buffers by the shapes they
are given and nothing on the GPU checks a bound.

### Rattle build (23:00)

- The bootstrap's stage-1 compiler lacks the `bodies` step, so Bazel can't
  use it. The stage-2 compiler (full, unoptimized) worked through a
  `--@rattle//bazel:rattle=//tools:stage2` genrule; the final compiler
  (finished 23:01) is now the default.
- **Rattle accepted every engine file on the first try** (the code was
  written to avoid known gaps: no `str::replace`, no hot `f32::exp`,
  no `unsafe`). Errors hit, all outside the Rust code:
  - `error: the crate name 'voxasr-cli' isn't an identifier` -> target
    renamed `voxasr_cli`.
  - link error `undefined reference to vx_kernel_times`: a stale
    libvoxvk.so (run ./build-voxvk.sh after changing voxvk).
  - stage-1 compiler: `error: the bootstrap compiler doesn't have this step`.
- Proofs: `extents` proved by `auto` with no hand-written proof; breaking a
  body gives `fits has goals that its tactic doesn't prove ... result =
  leb args.rows args.len`. The engine crate proves memory-safe with
  `proved` on. The CLI gets a conditional verdict over the 15 voxvk imports.
- The Rattle O3 code uses AVX2 (`vfmadd231ps ymm`, 101 sites), no AVX-512:
  the backend targets x86-64-v3.
- Verdict binary without `o3` was 2.5-5x slower on the CPU path; with
  `o3 = True` it matches the unproved O3 build.

Rattle binary (`bazel-bin/cli/voxasr_cli`, verdict, O3), all transcripts
identical to the reference on CPU and Vulkan; selftest passes; `--compare`
CPU vs GPU max rel err 1.2e-6 / 4.3e-4 / 1.7e-6.

Timings at the same moment as the reference (load average ~24-30 from
other agents' Rattle builds; 8 threads; best of 3):

| | speech_hello | speech_long | hello16k |
|---|---|---|---|
| transcribe.cpp CPU | 51-56 ms | 103-113 ms | 107-110 ms |
| voxasr (Rattle) CPU | 123-141 ms | 219-242 ms | 220-235 ms |
| transcribe.cpp Vulkan | 22-31 ms | 47 ms | 52-53 ms |
| voxasr (Rattle) Vulkan | 34-35 ms | 54-60 ms | 51-57 ms |

On a quieter machine an hour earlier, the twin measured Vulkan 21/37/45 ms
and CPU 77/153/150 ms against the reference's 43/51/48 and 52/94-144/
106-120 ms. The CPU gap under load comes from a thread spawn per op
(58 us each, more when the machine is busy) and 8-wide FMAs where ggml uses
AVX-512.

### Next

- A persistent CPU worker pool that stays in safe code (barrier-phased
  workers owning output row ranges), to drop the per-op spawns.
- GPU GEMM for small M (T < 100): latency-bound at ~3 TFLOPS.
- Decode loop on the GPU, or fused joint + argmax, for slower host CPUs
  (the i9 server spent 50-70 ms there).
- Long audio: chunking beyond 6144 encoder frames (~8 min).
- Q8_0 weights: one more GEMM variant per backend.
- More plain-Rattle contracts: the WAV parser's sample range, the
  `Cursor::take` bound in the GGUF reader.

## 2026-12-18/19: Vulkan speed vs transcribe.cpp (RX 7800 XT)

Goal: match (within 3%) or beat transcribe.cpp 0.5.2 Vulkan on every clip,
steady state (median of 7) and end to end (fresh process). Benchmark:
`bench/run.sh` (exclusive flock on ~/Work/rattle-src/bench.lock, waits for
1-minute load < 3, interleaves reference and voxasr). `bench/long35.wav`
(36.4 s) is the three fixtures x3 with 0.5 s gaps (`bench/make_long35.py`).

Starting point (load ~4, steady medians): long35 voxasr 320-380 ms vs
reference 175 ms; reference stages mel 6 / encode 111 / decode 58 ms,
voxasr mel 18 / encode 205 / decode 118 ms.

What changed, in order of effect:

1. **TDT decode on the GPU** (`vkdec.rs`, kernels `gemv_f16`, `dec_step`,
   `argmax`). The greedy loop stays on the host (`tdt::greedy`, shared with
   the CPU path through a `JointSource` trait); each step that needs logits
   records one batch: the LSTM (fused [Wx|Wh] rows), the predictor
   projection, the joint for a window of 8 frames, and the argmax, then
   reads back 16 floats. Blank steps inside the window cost nothing. The
   first window joins the encoder's batch, so a short clip is one submit
   per emitted token plus one. long35 decode 118 -> ~20 ms of GPU.
2. **One submit for the encoder**: mel goes through staging inside the
   batch (`vx_stage_write` + `vx_copy`), relative positions are resident
   (a clip reads the middle rows through a buffer view), no readback.
3. **Graphics queue** instead of the async compute queue.
4. **Small-M GEMM** (M <= 16): no shared memory, 16 lanes per column
   group, 4 columns per group, 16-byte weight loads, K order rotated per
   group to spread memory channels. 64 -> ~30 us for a 1024x4096 F16
   matrix at M=1.
5. **Attention for T >= 128**: 8 queries per workgroup, keys 32 at a time
   with an online softmax. long35: 50 -> 10 ms per pass.
6. **Large-M GEMM** (M >= 128): 128x64 tiles, 8x4 per thread. ff-up at
   T=455: 890 -> 667 us.
7. **Mel**: the filterbank product skips each triangle's zeros, all
   threads. long35: 18 -> 4.5 ms.
8. **Load**: only the GGUF header is read on the host; the tensor data
   goes from the file to one resident GPU buffer (`vx_file_to_buffer`:
   four parallel `pread`s per 32 MB half of the staging buffer, the GPU
   copying one half while the next is read), and matrices are views into
   it. The CPU copy of the TDT head is no longer loaded on GPU runs. One
   Vulkan instance is shared by enumeration and the context. Load 770 ->
   350 ms; end-to-end CLI ~800 -> ~400 ms (reference ~490 ms).

New voxvk imports (all in the verdict's axioms): `vx_stage_write`,
`vx_stage_read`, `vx_copy`, `vx_file_to_buffer`. Engine and extents still
prove; the CLI's verdict lists 19 axioms.

### Result (bench/run1.txt, 2026-12-19, Rattle verdict binary bazel-bin/cli/voxasr_cli)

Load average 2.7-3.3 at the start of each clip. Steady state: median of 7
after one warmup, two interleaved rounds per clip. End to end: fresh
process (load, device init, one transcription), median of 5.

| Clip | Steady: transcribe.cpp | Steady: voxasr | E2E: transcribe.cpp | E2E: voxasr |
|---|---|---|---|---|
| speech_hello (1.0 s) | 19.1 / 21.8 ms | 15.4 / 14.8 ms | 358 ms | 216 ms |
| speech_long (4.8 s) | 38.1 / 41.3 ms | 23.6 / 23.0 ms | 387 ms | 225 ms |
| hello16k (4.9 s) | 39.9 / 44.7 ms | 23.9 / 23.6 ms | 380 ms | 228 ms |
| long35 (36.4 s) | 128.5 / 125.8 ms | 103.2 / 102.9 ms | 486 ms | 335 ms |

Transcripts identical to the reference on all four clips; `--selftest`
(19 checks) and `--compare` (CPU decode vs GPU decode vs CPU backend) pass.

## 2026-12-19: new repo, plain Rust workspace (phase 0 of the native-engine plan)

Seeded from `~/Work/rattle-src/voxasr` at d9597f4. Restructured into a plain
Cargo workspace on stable rustc (1.100.1):

| Crate | Was | Notes |
|---|---|---|
| `crates/voxasr-core` | `engine/src` (gguf, mel, conformer, parakeet, tdt, ops, cpu, kernels, selftest, wav), `extents/` | `#![forbid(unsafe_code)]`, no dependencies |
| `crates/voxasr-x86` | (new) | intrinsics kernel sets |
| `crates/voxasr-vk` | `engine/src/vk.rs`, `vkdec.rs`, `voxvk/` | voxvk's C ABI is gone: `ctx.rs` is an internal Rust module |
| `crates/voxasr` | `engine/src/api.rs`, `device.rs` | facade; mmap `TensorSource` |
| `tools/cli`, `tools/reftool` | `cli/`, `reftool/` | reftool stays its own workspace (not a default member) |

Removed with the Rattle/Bazel scaffolding:
- `MODULE.bazel`, `MODULE.bazel.lock`, `.bazelrc`, `.bazelversion`,
  `user.bazelrc`, every `BUILD.bazel`, `build-voxvk.sh` (staged libvoxvk.so
  for Bazel).
- The Rattle crate root `engine/src/lib.rs` and the twin root
  `engine/twin/lib.rs` (the `#[path]` trick that compiled one source tree
  twice).
- The `*_rattle.rs` swaps: `v8_rattle.rs` (`Simd<f32, 8>`) and
  `vkffi_rattle.rs` (Rattle's FFI imports). Their plain-Rust twins became
  `voxasr-core/src/v8.rs` and, for vkffi, direct calls into `voxasr-vk`.
- `extents/src/lib.rt` and `extents/proofs/Lib.antt` (the proved plain-Rattle
  shape checks). The same bodies live on as plain Rust in
  `voxasr-core/src/extents.rs` with unit tests; the proofs stay in rattle-src.
- `voxvk`'s `cdylib` crate type and its `extern "C"`/`#[no_mangle]` entry
  points.

Other changes in the move:
- The GGUF parser reads only the header, through a `TensorSource` trait
  (`read_at`, optional borrowed `bytes`, optional `path`). Core ships
  `MemSource` and `FileSource` (pread); the facade adds `MmapSource`.
- `to_f32` decodes Q8_0 as well.
- SPIR-V is committed in `crates/voxasr-vk/spv/`; `build-shaders.sh` rebuilds
  it and `build-shaders.sh --check` fails on stale or orphaned files.
- Portable kernels fuse multiply-adds only where the target has FMA:
  `f32::mul_add` at the x86-64 baseline calls libm's software `fmaf`
  (encode took 17 s for a 1 s clip).

Transcripts after the move, F16, all three fixtures: identical to the
reference on CPU and Vulkan.
