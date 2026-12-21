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

## 2026-12-19: phase 0 (Model/Session split, CPU speed, Q8_0, parity)

### Model, sessions, errors

- `Runtime` (kernel set, persistent pool, devices) -> `Arc<Model>`
  (immutable weights in `Arc<CpuWeights>` / `Arc<VkWeights>`, frontend
  tables, model definition) -> `Session` (activation arenas, decode state).
- `Ops` gained arenas (`arena_create`, `buffer`, `arena_free`; a re-plan
  frees the old plan, which leaked before) and `flush`/`read` return
  `EngineError { DeviceLost, OutOfDeviceMemory, Timeout, Unsupported,
  Failed }`. Recording failures are kept and returned by the next flush.
  Weights moved to a separate `WeightSink`.
- Vulkan: `Instance` and `DeviceCtx` are `Arc`s (the last drop destroys
  them; listings reuse a live instance through a `Weak`), buffers are RAII,
  each session has its own `Stream` (command buffers, fence, staging).
  Fence waits are finite: 20x the batch's expected time at the slowest rate
  measured (a per-device-type prior first), at least 2 s; a timeout marks
  the device lost. No panicking drop: a stream whose submission timed out
  waits up to 2 s at drop, then leaks rather than free under the GPU.
- `VOXASR_FAULT=device_lost@N|fence_timeout@N`. Results in the table below.

### CPU

- Kernel sets behind `KernelSet` (safe fn pointers): portable (core),
  AVX2+FMA+F16C and AVX-512(+VNNI) (`voxasr-x86`, `#[target_feature]`
  intrinsics, chosen by `is_x86_feature_detected!`; the binary is built for
  the baseline). Shapes after transcribe-rt-asm's proved kernels: 16x16 fused
  binary16 tile with 1 KB prefetch, 8x32 f32 block, 4-panel matvec.
- Weights stay F16/Q8_0 in panels (no 2.4 GB F32 copy). Routing by T: fused
  tiles up to 64 rows (16 on one thread), widened panel sets in k-slices of
  256 above. Every kernel adds one ordered FMA chain per output, so a split
  never changes a sum.
- Persistent pool (`crates/voxasr/src/pool.rs`): atomic claim counter,
  spin 1 ms then park; a gate word (job id, open bit, joiner count) so a job
  waits only for workers that joined it. The first design made every worker
  acknowledge every job; at a load average of ~300 a test took 12 minutes.
- Attention: block products per head and row tile over the local window's
  band (was per-row dot products).
- Side ops (layer norm, GLU, BN+SiLU, softmax exp, the subsampling convs,
  epilogues) go through the kernel set; the element-wise ones repeat the
  scalar fast exp lane by lane and agree with it to the bit.
- Load: contiguous-write panel packing, the decoder head packed on the pool,
  huge-page advice, and the file unmapped in the background after
  `MADV_DONTNEED` (a plain background munmap held the mm lock against the
  next page fault for ~45 ms). ~200 ms at load ~15, vs the reference's
  ~170-230 ms.
- Memory: dropping a CPU model left 1.2 GB resident (glibc's dynamic mmap
  threshold puts the weight buffers on the heap); the model now calls
  `malloc_trim(0)` when it goes. `--reload 3`: 1.32 GB loaded, 8 MB after
  each drop. Vulkan: 1313 MiB of process VRAM loaded, none after drop, the
  render-node fd closed, RSS steady at ~22 MB (driver libraries).

### Q8_0

- CPU: activations quantized per row and 32-block as ggml's x86 quantizer
  does (`d = amax/127` kept as f16, scale by `127/amax`, round half to
  even), integer dot products (`vpdpbusd` with a `128 * sum(w)` correction;
  `vpmaddubsw` with the sign moved onto the weights on AVX2).
- Vulkan: weights repacked as int8 + f16 scales, dequantized in the GEMM
  (small/tile/big) and GEMV shaders; activations quantized in a pass of
  their own (`quant_q8`). Without that pass the Vulkan transcript of
  `long30` differed from the reference's; the reference's CPU and Vulkan
  Q8_0 transcripts agree with each other.

### Parity with transcribe.cpp 0.5.2: two measured behaviours

`long30` (34.9 s) did not match on any backend, F16 or Q8_0, while every
other fixture did. Probing the reference as a black box on prefixes of
`long30` (10, 20, 25, 28, 30, 32 s):

1. Not numerical noise: the first divergent decision had a 0.12 logit
   margin. Rounding activations to f16 (as ggml's F16 matmul does), f32 mel
   statistics and an f32 positional table changed nothing.
2. Prefixes up to 20 s (T <= 251 encoder frames) matched, longer ones did
   not: local attention. A +-256-frame window (NeMo's long-form setting
   for Parakeet, `rel_pos_local_attn` [256, 256]) matched the full clip;
   128, 192 and 300 did not.
3. The remaining differences sat at the ends of the cut-off prefixes:
   dropping the centered STFT's last frame (`n / hop` frames, not
   `n / hop + 1`) made every prefix match.

Both are now the defaults (`parakeet::DEFAULT_ATT_WINDOW`,
`VOXASR_ATT_WINDOW=0` for full context). For dictation-length clips
(<= 20.5 s) the window changes nothing.

Q8_0 near-ties: activation quantization amplifies last-bit differences
(a value tips across a rounding boundary and the change propagates through
24 layers), so the margin between portable and AVX-512 differs by up to
0.09 logits. `hello16k` at Q8_0 flipped "Rattle"/"rattle" between kernel
sets until the quantizer matched ggml's (`127/amax`, ties to even).

### Fault injection (bench/faults.sh, RX 7800 XT, speech_long, F16)

| Fault | --fallback | Exit | Result |
|---|---|---|---|
| device_lost@1 | no | 1 | "device lost", no transcript, no panic |
| device_lost@1 | yes | 0 | reloaded on the CPU, transcript identical |
| device_lost@3 | no | 1 | "device lost" (fault in the decoder's windows) |
| device_lost@3 | yes | 0 | reloaded on the CPU, transcript identical |
| fence_timeout@1 | no | 1 | "device timed out"; the drop waited out the real fence and freed normally |
| fence_timeout@1 | yes | 0 | reloaded on the CPU, transcript identical |
| fence_timeout@4 | no | 1 | "device timed out" |
| fence_timeout@4 | yes | 0 | reloaded on the CPU, transcript identical |

Fence timeouts in normal runs: 2 s (the floor) for decoder windows; an
encoder pass gets 20x its expected time at the device-type prior (a
`long35` pass: ~11 s).

### Release on drop (--reload 3, speech_long)

- Vulkan: process VRAM (DRM fdinfo) 1313 MiB loaded, none after each drop;
  the render-node fd closes; RSS settles at ~22 MB (driver libraries) and
  does not grow.
- CPU: RSS 1.32 GB loaded, ~8 MB after each drop.

### CPU speed (bench/cpu.sh; ref-native, 17,336 zmm, checked each run)

Round 1 (commit f28c2b8; 1-minute load < 8 at each start, 5-minute ~50-80):

| Clip | Threads | ref steady | voxasr steady | ref e2e | voxasr e2e |
|---|---|---|---|---|---|
| speech_hello | 1 | 123.5 ms | 100.1 ms | 400 ms | 670 ms |
| speech_hello | 8 | 40.0 ms | 40.5 ms | 346 ms | 304 ms |
| speech_long | 1 | 477.3 ms | 377.7 ms | 724 ms | 804 ms |
| speech_long | 8 | 87.2 ms | 87.8 ms | 378 ms | 351 ms |
| hello16k | 1 | 548.4 ms | 398.4 ms | 941 ms | 1100 ms |
| hello16k | 8 | 106.5 ms | 99.7 ms | 386 ms | 417 ms |
| long30 | 1 | 4156.7 ms | 3445.8 ms | 5102 ms | 4392 ms |
| long30 | 8 | 764.4 ms | 658.3 ms | 1119 ms | 979 ms |

The 1-thread end-to-end losses were the load packing 1.2 GB on one thread;
loading now uses every core up to 8 (282 ms at --threads 1). Round 2 ran
on a more contended machine (both engines 30-50% slower); voxasr lost more
than ggml at 8 threads on short clips there, which led to splitting
products into two jobs per thread (a preempted worker holds up less).
A/B tests of those changes were inconclusive at +-30% noise.

### Vulkan speed (bench/run.sh, RX 7800 XT, with the Rattle seed binary)

The desktop now keeps the GPU 30-100% busy (Hyprland and a Chromium GPU
process, by DRM fdinfo), which it wasn't during the seed's benchmark.
Steady medians, interleaved:

| Clip | reftool | voxasr (this repo) | seed (Rattle build) |
|---|---|---|---|
| speech_hello | 35.5 / 47.4 ms | 54.1 / 53.1 ms | 52.8 / 53.0 ms |
| speech_long | 61.1 / 56.2 ms | 81.1 / 80.6 ms | 80.7 / 80.6 ms |
| hello16k | 67.1 / 60.5 ms | 84.1 / 85.0 ms | 84.6 / 85.1 ms |
| long30 | 485.2 / 478.6 ms | 298.7 / 299.9 ms | 298.6 / 291.8 ms |

- No regression: this repo and the seed are within 1-3%.
- On a shared GPU the seed's short-clip lead (15 vs 19-21 ms on an idle
  GPU) becomes a deficit; the long-clip lead holds (~38% faster).
- Not the submissions: decoding on the CPU (one GPU submission) gives the
  same times. Not the queue: the async compute queue is 10-15% slower.
  Not clocks: memory at 1218 MHz and shader at 2.7 GHz during the runs.
  Not split-K: the small-M target from 1 to 256 changes nothing.
  `gemm_small16` takes ~230 us per call under contention (~30 us idle);
  RADV reports ~96 VGPRs for it, and `gemm_small64` (unused at
  SMALL_M = 16) spills 668 VGPRs. Next: leaner small-M kernels (fewer
  accumulators per lane, more waves) measured on a shared GPU.

### Next steps

- Vulkan small-M kernels under desktop contention (above).
- The hybrid-laptop GPU-release measurement (`--reload` on a dGPU laptop:
  `runtime_status` reaching `suspended`, `/dev/nvidia*` closed): needs
  hardware Pete provides.
- Quiet-machine CPU benchmark to settle the 8-thread small-T rows (ties in
  round 1) and the decoder's frame window (A/B inconclusive under load).

## 2026-12-19: phase 1, native Sortformer diarizer (branch p1/sortformer)

Model: `diar_streaming_sortformer_4spk-v2.1-Q8_0.gguf` (sha256 a5dacdc6...),
the file E0-E4 used. Reference: transcribe-cpp 0.5.2's DIARIZE role as a
black box, through `~/Work/voxasr-research/diar-eval` (CPU, 8 threads, whole
file, default preset); its RTTMs for the parity corpus are in
`diar-eval/out/p1ref/`. Machine load was 35-60 all afternoon (other agents).

### Design

- `conformer.rs`: `Encoder::run` = `subsample()` + `layers()`, because the
  speaker cache holds subsampled (pre-encode) frames. Linear-layer and
  depthwise biases are optional (Sortformer's NEST encoder has them, Parakeet
  doesn't); the encoder loader moved to `load.rs`.
- `sortformer.rs`: the model (17 conformer blocks with xscaling and full
  attention, 512->192 projection, 18 post-LN Transformer blocks, ReLU, fc1,
  ReLU, 4-way head, sigmoid) and `StreamState` (speaker cache, FIFO, silence
  profile; NeMo's synchronous `streaming_update` and AOSC compression,
  translated, see PROVENANCE.md). The AOSC constants and `xscaling: true`
  come from the model's own `model_config.yaml`; the GGUF has only the
  geometry (chunk 188, cache 188, FIFO 0, update 188).
- `diarize.rs`: the stream. Pre-emphasized PCM tail plus mel frames computed
  as their windows fill (the frontend is unnormalized, so frames equal the
  batch ones); chunks cut on NeMo's `streaming_feat_loader` grid (mode B)
  or, in mode A, the remainder of each feed (less the 80 ms right context) as
  a short chunk when it is at least `min_chunk` frames. Each chunk: pre-encode
  on the device, read back; `[cache | FIFO | chunk] * sqrt(512)` uploaded;
  layers, Transformer, head; probabilities read back; host-side update.
  Turns: a slot is active while p > 0.5; a turn still open at the end of an
  update is cut at `committed_ms` and continues from there in the next.
  Snapshot: magic `VXSF`, version 1, model id (FNV-1a of the GGUF header plus
  64 samples of 4 KiB of tensor data), the config, PCM tail, pending mel,
  cache, FIFO, silence profile, open turns. 1.14 MB in mode B mid-file,
  0.4 MB in mode A.
- Ops added (portable, AVX2, AVX-512, Vulkan, with selftest cases): plain
  multi-head `attention` with NeMo's future-key mask (head width 24: values
  padded to whole panels), `Act::Sigmoid` in every matmul epilogue, and
  `activate` (element-wise act; the head's input ReLU).
- Facade: `Model` is a family enum (Parakeet | Sortformer); `Model::diarizer`
  gives a `DiarizeStream` (feed, flush, reset, snapshot, restore,
  committed_ms, samples_fed). CLI: `voxasr diarize`.

### First results

- First run: segmentation identical to the reference on tts3, humans2 and
  mix4 (every turn, start and duration), with xscaling on, full attention and
  plain p > 0.5 binarization (the frontend's `n / hop` frame count, as for
  Parakeet).
- zoomhard: same three slots and turns; 15 frames of 4500 flip near the
  threshold (DER 0.58 against the reference at no collar). Chunks 0 and 1
  match exactly; the flips start in chunk 2, which has 29 frames within 0.02
  of the threshold. Our own kernel sets disagree with each other by as much
  (portable vs AVX-512: 26 flipped frames, up to 0.012 in chunk 0 before any
  cache effect): Q8_0 activation quantization turns last-bit differences into
  whole quantization steps. Against the ground truth the reference scores
  10.70 and our sets 10.58-11.79 (Vulkan picks S2 instead of S4 for the
  pitched voice at an ambiguous chunk start; same segmentation otherwise).
  Tried and dropped: never updating the mean silence embedding (54 flips).
- Slice invariance (mode B): 30 s, 7 s, 1 s and 333 ms feeds give
  bit-identical probabilities and RTTMs to one whole-file feed (mix4,
  zoomhard).
- Snapshot invariance: zoomhard, 7 s feeds, stop at 180 s (B) or 182 s (A,
  on a feed boundary), snapshot, restore in a new process, finish:
  probabilities bit-identical to the continuous run in both modes; the RTTMs
  are identical once the pieces of the turn that spans the process boundary
  are merged.
- Positions: each layer's projected relative positions depend only on the
  sequence length, so a stream projects the table for its longest sequence
  once and every chunk reads the middle rows (bit-identical).

### Numerics against the reference (flipped 80 ms frames, mode B, CPU AVX-512)

Flipped = frames whose binarized slots differ from the reference RTTM's.

| variant | humans2 | mix4 | zoomhard | IS1009a (14 min) | TS3003a (25 min) |
|---|---|---|---|---|---|
| base (as shipped) | 0 | 0 | 15 | 80 | 64 |
| activations rounded to F16 before F16 products (ggml's CPU F16 matmul) | 0 | 0 | 22 | 86 | 38 |
| ggml-style Q8 rounding of the subsampling output layer's input, (channel, freq) blocks | 0 | 0 | 446 | - | - |
| small Q8_0 matrices (the 4x192 head) kept Q8 with quantized activations | 1 (an extra 0.1 s label) | - | 36 | - | - |

- Base matches the reference exactly through chunk 13 of IS1009a and chunk 8
  of TS3003a, then drifts by 0.3-0.8% of frames; the flipped frames sit near
  the threshold (median margin 0.004 on zoomhard).
- So the reference keeps the head and the subsampling output layer at
  higher precision than Q8 x Q8 (as voxasr does: small matrices and the
  reordered output layer are F32). F16 rounding is within the noise either
  way and is not used.
- Conclusion: the residual is threshold noise, not a modelling difference.
  Q8_0 activation quantization turns last-bit differences (summation order in
  layer norms and softmax) into whole quantization steps, and our own kernel
  sets differ from each other by as much as from the reference.

### Turn reports, Vulkan invariance, presets

- Turns follow voxtype's `TurnSource` seam: a turn running at `committed_ms`
  is reported with `open` and `t1_ms = committed_ms`, and again by later
  updates with the same slot and start (latest wins). Snapshot version 2.
- Vulkan: 7 s and 1 s feeds give probabilities bit-identical to one
  whole-file feed; feed half, snapshot, restore in a new process, finish:
  bit-identical. A Vulkan snapshot restores on the CPU (the state is plain
  host data; the continuation then has CPU numerics).
- `crates/voxasr/tests/diarize.rs` checks slice and snapshot invariance,
  refusal of a snapshot from other settings, and mode A's commit lag
  (<= 170 ms per 30 s feed) on real audio when the model is present.
- Presets `very_high` and `low` run on CPU and Vulkan (tts3: same three
  speakers).

### Speed (bench/diar.sh, TS3003a 25 min, steady state, median of 3, interleaved under the bench lock)

| round (load) | transcribe-cpp CPU 8 thr | voxasr CPU 8 thr (AVX-512) |
|---|---|---|
| 1 (52) | 42.8x | 82.7x |
| 2 (25) | 43.7x | 97.8x |

| round (load) | transcribe-cpp Vulkan | voxasr Vulkan (RX 7800 XT) |
|---|---|---|
| 1 (160) | 308.8x | 477.9x |
| 2 (101) | 244.6x | 405.2x |

The machine ran a local llama-server (~8 cores, and the GPU at times) and
other agents' work throughout; E3's quiet-machine reference figures were 78x
(CPU) and 417x (Vulkan). The Vulkan rounds ran on 18d1f26's kernels.

- Vulkan relative attention for 64-wide heads now uses the flash kernel
  (body shared with the 128-wide one, 16 query rows per workgroup): 260 ->
  96 ms of GPU time on zoomhard; the diarizer 320-389x -> 454-493x
  (interleaved A/B, same lock). GPU time is then GEMMs (Q8) 35%, Q8
  activation quantization 15%, plain attention 20%.

## 2026-12-19: phase 1, native ECAPA-TDNN speaker embedder (branch `p1/ecapa`)

Research files outside the repo: venv `~/Work/voxasr-research/venv-ecapa`
(Python 3.12, torch 2.11 CPU, speechbrain 1.1.2, onnxruntime), scripts in
`~/Work/voxasr-research/ecapa-scripts`, downloads in `ecapa-dl/`, clip list
and embeddings in `ecapa-work/`.

### Which checkpoint voxtype's ONNX is

`~/.local/share/voxtype/models/ecapa_tdnn.onnx` (84,028,639 bytes, opset 18,
exported by PyTorch 2.9.0): input `audio [B, N]` raw 16 kHz, output
`embedding [1, 1, 192]`. 20,854,727 parameters in 232 initializers.

- All 200 weight tensors of SpeechBrain `speechbrain/spkrec-ecapa-voxceleb`
  `embedding_model.ckpt` (ECAPA_TDNN, channels [1024]*4 + [3072], kernels
  [5,3,3,3,1], dilations [1,2,3,4,1], attention 128, lin_neurons 192) are in
  the ONNX under `embedding_model.*`, **bit-identical**. The 31 missing ckpt
  entries are BatchNorm `num_batches_tracked` counters. No other weights.
- The graph is Fbank (STFT n_fft 400, hop 160, Hamming, center + constant
  pad 200, power, 80 triangular mel filters, 10 log10(clamp 1e-10), top_db
  80) -> sentence mean normalisation (no std) -> embedding_model. It ends at
  `fc` (transpose): **no `mean_var_norm_emb`, no L2 normalisation**, so the
  output is the raw embedding (norms ~200-280).
- SpeechBrain's own `EncoderClassifier.encode_batch` against the ONNX on 40
  clips: cosine 1.000000 (min), max abs difference ~0.01 on norms ~250.

So the ONNX is spkrec-ecapa-voxceleb, and the parity gate is against that
checkpoint.

Clips: `ecapa-work/clips.txt`, 306 RTTM speaker turns of 1-8 s (seeded
random): 150 from the 6 AMI meetings, 156 from the 21 VoxConverse files,
1017 s in all.

### Converter (`tools/convert/ecapa_spkrec_to_gguf.py`)

SpeechBrain checkpoint `speechbrain/spkrec-ecapa-voxceleb` at HF revision
`0f99f2d0ebe89ac095bcc5903c4dd8f72b367286` (`embedding_model.ckpt` sha256
`0575cb64...0126a2`). Keys and tensor names follow the `ecapa_tdnn` schema
as the published langid GGUFs have it (`stt.frontend.*`,
`stt.ecapa_tdnn.*`; `blk.N.conv.weight` as `[k][out][in]`, BatchNorm as
`bn.scale`/`bn.shift`, MFA and ASP-TDNN weights split by input block,
`asp_bn` folded into `fc`), no `cls.*` and no label keys; our own keys are
`voxasr.role = speaker_embedding`, `voxasr.embedding.model_id`
(`repo@commit`) and `voxasr.embedding.checkpoint_sha256`.

| File | Bytes | Types |
|---|---|---|
| `spkrec-ecapa-voxceleb-F32.gguf` | 83,095,808 | all F32 |
| `spkrec-ecapa-voxceleb-F16.gguf` | 41,677,056 | matrices F16, vectors F32 |
| `spkrec-ecapa-voxceleb-Q8_0.gguf` | 24,719,616 | 1x1 layers Q8_0 (19), dilated convs and `fc` F16, vectors F32 |

The filterbank the converter writes equals the ONNX export's bit for bit
(max abs difference 0.0); the periodic Hamming window differs from the
export's constant by 2e-7 (f64 vs f32 cosines).

A float64 numpy forward pass straight from the GGUF
(`ecapa-scripts/ref_gguf_numpy.py`) matched the ONNX at cosine 1.000000 on
20 clips (F32) before any Rust existed.

**Q8_0 on `fc` fails; everything else is fine.** First Q8_0 file (every
linear layer Q8_0): min cosine 0.914 against the ONNX. One group at a time
(numpy, 20 clips): tdnn1/2 0.99993, SE 0.99994, MFA 0.99999, ASP TDNN
0.999998, ASP attention 0.999997, **fc 0.915**. Folding `asp_bn` into `fc`
scales its input columns by |gamma/sqrt(var)| = 3e-6 .. 449 (median 3.8 on
the mean half, 135 on the std half), so folded column maxima span 3e-8 ..
525 and a Q8_0 block of 32 columns keeps only its largest. The converter
keeps `fc.weight` at F16 in Q8_0 files.

### Native embedder

`crates/voxasr-core/src/ecapa.rs` (model + forward on host buffers),
`CpuOps::matmul_host` (products on host slices, BatchNorm fused as a
post-affine), `Model::embedder() -> Embedder` with `embed` and
`embed_ranges`, CLI `voxasr embed`. The STFT is one product (frames times
windowed cos/sin rows, [402][400]); dilated convs gather reflect-padded
rows `[T][k * C_in]` and run one product; the ASP mean/std terms are one
constant bias per clip.

### Parity gate (306 clips, 1-8 s, 1012 s of AMI + VoxConverse)

Cosine against the ONNX (`ecapa-work/onnx_emb.npy`), AVX-512, 8 threads:

| Model | min | p1 | median | mean | < 0.995 |
|---|---|---|---|---|---|
| F32 | 0.999999 | 1.000000 | 1.000000 | 1.000000 | 0 |
| F16 | 0.999998 | 0.999999 | 1.000000 | 1.000000 | 0 |
| Q8_0 | 0.997856 | 0.999627 | 0.999923 | 0.999899 | 0 |

Q8_0 against native F32: min 0.997831, median 0.999923 (gate 0.995: pass).
The worst clip in every column is the same 1.08 s AMI turn (ES2004c
8956320-8973600). AVX2 and portable kernel sets on 60 clips (F16): min
0.999998. **Parity passes: the thresholds and enrolled profiles carry
over.** The embedding is SpeechBrain's raw output; `Embedder.normalize`
(default true) L2-normalises it, `--raw` / `normalize = false` gives the
ONNX's vectors (norms ~200-280). voxtype's centroid update is a running
mean of raw vectors, so normalised inputs weight each window equally
instead of by its norm: keep `normalize = false` for a drop-in swap.

Parakeet transcripts after the `cpu.rs` change (row-split of narrow
products): identical to main's binary on speech_long, hello16k and long30,
F16 and Q8_0, AVX-512 and AVX2.

### Speed gate (interleaved with ONNX Runtime, bench lock, AVX-512 host)

ONNX Runtime 1.x on voxtype's `ecapa_tdnn.onnx` from Python
(`ecapa-scripts/bench_onnx.py`: wavs read first, a warmup pass, then timed
passes of `session.run` only); native `voxasr embed --clips --runs N`. Both
time only the embedding calls. Real-time factor = audio seconds / wall
seconds. The machine was shared throughout (load in the table).

8 threads, all 306 clips (1012 s), median of 3 passes per entry:

| Round (load) | ONNX 8 thr | ONNX default thr | native F16 | native Q8_0 | native F32 |
|---|---|---|---|---|---|
| 1 (25) | 66.9x | 35.3x | 177.1x | 185.3x | 183.8x |
| 2 (37) | 88.1x | 35.3x | 204.4x | 208.9x | 197.5x |
| 3 (35) | 85.8x | 28.9x | 199.3x | 189.1x | 178.8x |

1 thread, 60 clips (214 s), median of 2 passes, lock per measurement:

| Round (load) | ONNX | native F16 | native Q8_0 | native F32 |
|---|---|---|---|---|
| 1 (30) | 43.7x | 55.6x | 55.0x | 54.2x |
| 2 (14) | 43.3x | 55.3x | 57.3x | 53.7x |
| 3 (12) | 43.3x | 56.4x | 55.1x | 54.2x |

**Speed passes**: about 2.3x ONNX at 8 threads and 1.28x at 1 thread.
ONNX Runtime's default thread count (all cores) is slower than 8 threads
on this shared machine. Q8_0 is no faster than F16 here (activation
quantisation per product offsets the smaller weights); its gain is size.

Profile at 8 threads (F16, 60 clips, per embedding of a 3.6 s clip, about
13 ms): MFA 4.0 ms, tdnn1 1.8, tdnn2 1.8, Res2Net convs 1.6, ASP products
0.9, pooling stats 0.7, gathers 0.5, the rest under 0.4 each. What got it
there from 55x: row-splitting narrow products (Res2Net and ASP-TDNN have
128 outputs, 4 panel sets), one-row matrices as host f32 (a one-row
product on the packed path was ~0.5 ms of fixed cost), and parallel host
passes (gathers, SE mean, residual + concat).

### Decisions downstream

Within-recording clip pairs (2363, 730 same speaker by RTTM): F16 makes
the same match decision as the ONNX on every pair at 0.25 and 0.5; Q8_0
flips 6 pairs at 0.25 (accuracy 0.8218 vs ONNX 0.8210) and none at 0.5.

### Parity gate: the corpus (13b90a4, CPU AVX-512, 8 threads)

`diar-eval/out/p1nat/` (run.sh, score.sh, scores.jsonl). DER against the
ground truth with score.py's defaults (250 ms collar each side, overlap
scored, AMI UEMs); "B vs ref" is our mode B scored against the reference's
RTTM directly at no collar.

| set | files | B - ref DER: mean / max abs | within 0.1 | mean DER ref / B / A30 |
|---|---|---|---|---|
| AMI (ihm) | 6 | +0.06 / 0.10 | 6 | 25.19 / 25.24 / 25.27 |
| all files with <= 4 true speakers | 17 | +0.07 / 0.43 | 14 | 10.76 / 10.83 / 10.85 |
| VoxConverse with > 4 true speakers | 14 | +0.34 / 9.29 | 5 | 27.01 / 27.35 / 25.62 |

- Identical segmentation (0.00 at no collar) on tts3, humans2, mix4, dxokr,
  euqef, fuzfh; within 0.11 at no collar on luobn, tnjoh, tvtoe.
- The <= 4-speaker files outside 0.1: aepyx +0.43, zoomhard +0.20,
  tiido +0.17. The gap is threshold noise (see the numerics section): our
  own backends spread as much on the same files, and the reference falls
  inside that spread every time (DER vs truth, mode B, whole file):

  | file | transcribe-cpp | AVX-512 | AVX2 | portable | Vulkan | our spread |
  |---|---|---|---|---|---|---|
  | aepyx | 3.69 | 4.12 | 4.12 | 4.12 | 3.63 | 0.49 |
  | tiido | 5.30 | 5.47 | 5.23 | 5.25 | 5.36 | 0.24 |
  | zoomhard | 10.70 | 10.90 | 11.79 | 10.64 | 10.58 | 1.21 |
  | ES2004c | 18.28 | 18.38 | 18.25 | - | 18.32 | 0.13 |
- More than 4 speakers is past the model's capacity; which voices fold
  into which slot is chaotic, so a small numeric difference can move whole
  speakers (cadba -9.3, xtzoq +8.6). Both directions occur and the mean is
  +0.34. Not a parity signal either way.

### Mode A gate (30 s feeds, min chunk 2 s)

AMI: A30 - B = -0.16, -0.01, -0.12, +0.28, -0.05, +0.25 (mean +0.03, max
+0.28): within 1 point on every meeting. Over all 31 files the mean is
-0.77 (mode A's shorter chunks help the crowded VoxConverse files, as E1
found for short chunk geometries).

### Speed at 4 threads (TS3003a, interleaved under the lock)

| round (load) | transcribe-cpp CPU 4 thr | voxasr CPU 4 thr |
|---|---|---|
| 1 (40) | 32.8x | 60.7x |
| 2 (23) | 31.1x | 95.8x |

### Vulkan plain attention in blocks

32 query rows of one head per workgroup, keys and values loaded once per
block into shared memory, online softmax: plain attention on zoomhard
152-183 -> 78 ms of GPU time; the diarizer about 490x -> 550x real time
(interleaved A/B, 3 rounds).

## 2026-12-19/20: official A/B tables, decoder weights, GPU placement, words

### Official tables (`bench/official.sh`)

Strict A/B: reference and voxasr back to back under one exclusive lock,
3 rounds per row with the order alternating, steady = one process, warmup,
median of 7; e2e = 5 fresh-process pairs, median. The reference's zmm
count (17,336) is checked before every row. The machine was shared and the
load was not waited out (noted per row); a quiet-machine pass will confirm.
Ratios are voxasr / reference (below 1 = voxasr faster), each round in
parentheses.

CPU, ref-native, at fef6712 (`bench/results/official-cpu.txt`). The F16
rows ran under heavy contention (other agents' builds and evals), the
Q8_0 rows at load ~8-12:

| Model | Clip | Thr | ref steady ms | vox steady ms | vox/ref (rounds) | ref e2e ms | vox e2e ms | vox/ref (rounds) | text | load 1/5/15 |
|---|---|---|---|---|---|---|---|---|---|---|
| F16 | speech_hello | 1 | 214.5 | 152.5 | **0.71** (0.75 0.71 0.71) | 599 | 464 | **0.77** (0.76 0.78 0.74) | yes | 21.95 141.08 157.04 |
| F16 | speech_hello | 8 | 69.0 | 68.9 | **1.00** (0.96 1.03 1.01) | 420 | 344 | **0.82** (0.76 0.82 1.00) | yes | 18.12 18.81 52.78 |
| F16 | speech_long | 1 | 650.2 | 509.4 | **0.78** (0.82 0.77 0.78) | 1033 | 878 | **0.85** (0.85 0.83 0.82) | yes | 13.00 15.28 39.69 |
| F16 | speech_long | 8 | 162.3 | 157.7 | **0.97** (1.10 0.90 0.97) | 543 | 465 | **0.86** (0.83 0.90 0.85) | yes | 18.57 16.48 32.34 |
| F16 | hello16k | 1 | 741.5 | 614.0 | **0.83** (0.90 0.83 0.82) | 1324 | 1126 | **0.85** (0.86 0.83 0.95) | yes | 16.87 14.94 22.45 |
| F16 | hello16k | 8 | 167.7 | 193.9 | **1.16** (1.17 1.25 1.04) | 594 | 492 | **0.83** (0.84 0.83 0.77) | yes | 70.33 217.44 179.16 |
| F16 | long30 | 1 | 4442.9 | 3209.6 | **0.72** (0.67 0.72 0.72) | 4970 | 3626 | **0.73** (0.78 0.72 0.76) | yes | 26.72 164.79 164.01 |
| F16 | long30 | 8 | 1116.7 | 486.9 | **0.44** (0.73 0.44 0.88) | 1295 | 1400 | **1.08** (1.15 1.07 0.95) | yes | 27.44 23.92 23.40 |
| F16 | long35 | 1 | 4435.7 | 3204.3 | **0.72** (0.78 0.80 0.57) | 5283 | 3628 | **0.69** (0.73 0.68 0.66) | yes | 27.81 26.45 25.82 |
| F16 | long35 | 8 | 995.3 | 464.6 | **0.47** (0.52 0.81 0.42) | 1487 | 1174 | **0.79** (0.76 0.80 0.88) | yes | 8.95 14.52 19.46 |
| Q8_0 | speech_hello | 1 | 193.4 | 75.6 | **0.39** (0.41 0.57 0.39) | 372 | 233 | **0.63** (0.58 0.64 0.59) | yes | 11.58 14.09 16.10 |
| Q8_0 | speech_hello | 8 | 44.4 | 51.8 | **1.17** (1.09 1.41 0.88) | 234 | 183 | **0.78** (0.85 0.76 0.78) | yes | 10.63 13.71 15.93 |
| Q8_0 | speech_long | 1 | 693.5 | 343.3 | **0.50** (0.41 0.59 0.50) | 795 | 503 | **0.63** (0.74 0.57 0.53) | yes | 12.27 13.95 15.97 |
| Q8_0 | speech_long | 8 | 102.1 | 65.7 | **0.64** (0.64 0.60 0.62) | 453 | 292 | **0.64** (0.64 0.71 0.62) | yes | 10.87 13.36 15.68 |
| Q8_0 | hello16k | 1 | 614.4 | 378.0 | **0.62** (0.65 0.47 0.59) | 837 | 563 | **0.67** (0.67 0.53 0.62) | NO | 12.14 13.55 15.71 |
| Q8_0 | hello16k | 8 | 105.1 | 63.2 | **0.60** (0.59 0.60 0.68) | 314 | 208 | **0.66** (0.67 0.68 0.53) | NO | 12.29 13.37 15.53 |
| Q8_0 | long30 | 1 | 4332.9 | 2378.8 | **0.55** (0.52 0.55 0.55) | 4622 | 2769 | **0.60** (0.54 0.65 0.63) | yes | 12.35 13.32 15.48 |
| Q8_0 | long30 | 8 | 1110.0 | 346.7 | **0.31** (0.31 0.80 0.30) | 905 | 533 | **0.59** (0.60 0.59 0.58) | yes | 8.41 11.31 14.13 |
| Q8_0 | long35 | 1 | 4769.9 | 2401.1 | **0.50** (0.57 0.46 0.52) | 5149 | 2753 | **0.53** (0.70 0.52 0.48) | yes | 10.88 11.53 14.04 |
| Q8_0 | long35 | 8 | 732.7 | 584.3 | **0.80** (0.80 0.52 0.55) | 947 | 876 | **0.93** (0.63 0.93 0.61) | yes | 8.63 10.21 12.84 |

- voxasr is faster in 17 of 20 steady rows and 19 of 20 end-to-end rows.
  The 8-thread short-clip rows are the weak spot under contention (F16
  hello16k 1.16, Q8_0 speech_hello 1.17, each with one round near 1.0).
- "text NO" is Q8_0 hello16k, "rattle" vs the reference's "Rattle" (see
  below).
- long30 at 8 threads is not behind (0.44 steady at F16, 0.31 at Q8_0).
  The scaling gap that remained was the decoder (next section).

Vulkan, reftool, at 3a52289, before the placement fix (`bench/results/
official-vulkan-3a52289.txt`; the post-fix table is for the quiet pass):

| Model | Clip | Thr | ref steady ms | vox steady ms | vox/ref (rounds) | ref e2e ms | vox e2e ms | vox/ref (rounds) | text | load 1/5/15 |
|---|---|---|---|---|---|---|---|---|---|---|
| F16 | speech_hello | 8 | 64.4 | 82.8 | **1.29** (1.60 0.41 0.58) | 818 | 581 | **0.71** (0.64 0.73 0.74) | yes | 6.13 9.75 16.78, gpu 0 100 |
| F16 | speech_long | 8 | 53.5 | 42.6 | **0.80** (0.82 0.78 0.78) | 832 | 604 | **0.73** (0.76 0.68 0.77) | yes | 151.54 243.58 191.41, gpu 0 42 |
| F16 | hello16k | 8 | 62.8 | 45.6 | **0.73** (0.70 0.76 0.79) | 877 | 615 | **0.70** (0.69 0.74 0.70) | yes | 99.46 222.15 185.93, gpu 0 28 |
| F16 | long30 | 8 | 467.4 | 397.5 | **0.85** (0.80 0.84 0.87) | 1306 | 956 | **0.73** (0.72 0.76 0.73) | yes | 69.76 203.23 180.79, gpu 0 30 |
| F16 | long35 | 8 | 492.1 | 442.1 | **0.90** (0.90 0.90 0.90) | 1290 | 1022 | **0.79** (0.75 0.82 0.77) | yes | 40.28 170.49 170.94, gpu 0 43 |
| Q8_0 | speech_hello | 8 | 32.6 | 34.1 | **1.04** (1.04 0.95 1.06) | 497 | 749 | **1.51** (1.46 1.51 1.51) | yes | 28.75 143.45 161.61, gpu 0 25 |
| Q8_0 | speech_long | 8 | 51.5 | 59.6 | **1.16** (1.16 1.16 1.16) | 511 | 777 | **1.52** (1.60 1.45 1.50) | yes | 24.83 133.31 157.77, gpu 0 40 |
| Q8_0 | hello16k | 8 | 54.8 | 63.4 | **1.16** (1.15 1.05 1.33) | 503 | 770 | **1.53** (1.53 1.51 1.53) | yes | 24.01 122.74 153.47, gpu 0 32 |
| Q8_0 | long30 | 8 | 184.2 | 272.4 | **1.48** (1.48 1.44 1.48) | 637 | 1030 | **1.62** (1.56 1.60 1.72) | yes | 21.26 114.19 149.83, gpu 0 88 |
| Q8_0 | long35 | 8 | 203.9 | 284.2 | **1.39** (1.37 1.50 1.35) | 713 | 1101 | **1.54** (1.53 1.54 1.63) | yes | 23.01 102.92 144.53, gpu 0 38 |

### Decoder weights in their own type (d80d943, 8e704cf)

The CPU decoder widened F16 and Q8_0 head weights to f32 and streamed
49 MB per step. They now stay binary16 (`matvec4_f16`, `tile_f16` for the
joint's window) or Q8_0 (`matvec4_q8w`, `tile_q8w`, per-block scales in a
panel layout, `q * d` computed in the kernel, exact in f32). Every output is
still one FMA chain from zero, bit for bit the f32 path (unit tests on every
kernel set). Decode on long30: F16 294 / 106 ms at 1 / 8 threads becomes
~70-100 / ~35 ms (reference 146 / 64); Q8_0 at 8 threads 92 ms becomes
28-49 ms (reference 102).

### Vulkan placement and load (9381841, 0cb184c, 3fe914f)

- The F16 bulk was one 1.2 GB buffer. With the desktop holding ~15 of 16 GB
  of VRAM, the kernel placed it in GTT on every run (1.23 GB resident GTT,
  365 MB VRAM by DRM fdinfo) and never migrated it: buffers move whole and a
  submission migrates only so many bytes. It now goes up in pieces of about
  64 MB: 0.9-1.35 GB in VRAM under the same pressure, the range the reftool
  lands in too (its own runs varied from 0.01 to 1.06 GB in GTT).
  `VK_EXT_memory_priority` (0.5, 0.75 or 1.0) made no consistent
  difference and was not kept.
- Q8_0 files uploaded the whole file as a bulk nothing read; then pieces
  spanned the Q8_0 tensors between F16 ones. Parakeet Q8_0 after load:
  1153 MiB on the GPU, now 793 MiB (585 MB Q8_0 + 151 MB F16 in the file).
- Uploads are staged and submitted together, Q8_0 repacked straight into
  staging. Load, interleaved: Q8_0 594-616 ms becomes 498-539 (reftool
  539-611); F16 410-452 becomes 354-385 (reftool 582-636).
- `--mem` prints resident VRAM and GTT after load and after each file.

GPU footprint, Q8_0 (MiB, VRAM + GTT, from `--mem`): weights and session
base ~793 after load; activation arena +48 for hello16k (4.9 s), +294 for
long35 (35 s). F16: ~1270 after load, arena +288 for long35. voxtype's
`prepare()` sizing a session for 30 s therefore costs ~250 MB of arena.
The arena is the next footprint target: ~8 MB per second of audio is more
than the activations need.

### F16 at mid T on Vulkan: diagnosis (not fixed yet)

Per-kernel GPU profile, hello16k, 10 runs: F16 `gemm_reduce` 173 us a call
against 8 us in the Q8_0 run (same kernel, same shapes, 2420 calls), and
`gemm_f16` 221 us against `gemm_q8`'s 122 us. In the F16 run GTT grew by
42 MB during the first transcription and VRAM did not: the session arena,
which holds split-K's partial sums, landed in GTT because the F16 weights
leave no VRAM under the desktop's pressure. Every split-K product writes
and the reduce reads its partials over PCIe. 1 s clips use less split-K.
Next: allocate the session's arena before (or with priority over) the
weights, or keep split-K scratch in a small dedicated buffer allocated at
session creation, then re-measure F16 against the reftool and the worker.

### Word timestamps (99292a1)

`Transcript.words` (`voxasr::Word { text, t0_ms, t1_ms }`) after NeMo's TDT
timestamps: greedy records each token's frame and duration, 80 ms a frame,
special tokens dropped, a word starts at the first token and at every
U+2581 piece. Against transcribe-cpp 0.5.2's `words` (reftool
`REFTOOL_WORDS=1`) on 7 fixtures x F16/Q8_0 x CPU/Vulkan: the same words,
no timing difference over one frame (a few of exactly one frame, on
near-tie durations).

### Faults and release (rerun at fef6712)

`bench/faults.sh`: device_lost@1/@3 and fence_timeout@1/@4 exit 1 cleanly
without `--fallback` and reload on the CPU with identical transcripts with
it. `--reload 5` on F16 and Q8_0, CPU and Vulkan: VRAM back to none, the
render node closed after every drop (`device nodes none`), RSS back to
~8 MB (CPU) and ~23 MB (Vulkan; driver libraries), creeping ~0.1 MB per
round.

### Q8_0 hello16k "rattle"

My own parity run passed at 892edcd and has failed since f5efa1a
(vectorized side ops): AVX2/AVX-512 give "rattle", portable and the
reference "Rattle". The deciding margin is 0.003 logits; swapping any one
of the AVX `axpy`, `mul_acc` or `exp_sum` for the portable version flips
it back (FMA fusion and summation order in side ops). Not chased: same
word up to case, within the quantized-weights WER gate.

### Benchmark lock

flock has no FIFO order: overlapping `flock -s` holders starved this
table's `flock -x` for 42+ minutes at a time. Long tables belong in a quiet
pass.

## 2026-12-21: Long-clip Vulkan speed (`p2/vk-longclip`)

Targets on RX 7800 XT (RADV NAVI32): Cohere Q4_K_M 30 s regression (1.05x
vs transcribe.cpp 0.5.2), Cohere Q8_0 30 s parity (0.98x), and Parakeet
v3 F16 long clips (0.81-0.90x).

### Changes
- **Cooperative-matrix GEMMs for F16, Q8_0, and Q4_K with split-K (`gemm_cm_f16`, `gemm_cm_q8`, `gemm_cm_q4k`, `gemm_reduce`):**
  - Enabled `coopmat_f16` by default on devices that expose 16x16x16 f16 x f16 -> f32 cooperative matrices (`VOXVK_COOPMAT_F16=0` or `VOXVK_DENY=coopmat` disables; `gemm_cm_q8` and `gemm_cm_q4k` added to `COOPMAT_KERNELS` and `OPTIONAL`).
  - Wired split-K into `matmul_cm()` (`VOXVK_CM_TARGET`, default 320, `VOXVK_CM_M`, default 128) and added GELU epilogue support (`flags & 16`) to `gemm_reduce.comp`.
  - `gemm_cm_q4k` caches Q4_K super-block headers (`dm` + 12 bytes of scales) across all 8 sub-blocks of each 256-value block and broadcasts decoded `(d1, m1)` across 4-lane row groups.
  - `gemm_big4_q4ki` (used on non-coopmat GPUs and `17 <= M < 128`) computes `sum(a_q)` once per row in `load_tile` via `subgroupClusteredAdd(..., 2u)` instead of recomputing it 16x per K step, and decodes Q4_K scales from 3 words.
- **Relative flash attention (`attention_flash.glsl`):** online softmax moved to 16-lane clustered reductions once per (query, key) instead of once per feature, keeping LDS under 10 KB for high occupancy (`attention_flash160` 84.8 -> 76.2 ms over 4 runs).
- **Decoder MHA (`mha.comp`):** vectorized `K` and `V` loads with `vec4` (`F4Buf`) and split `V` accumulation 4-way across 32-lane groups when `dk <= 128` and 16-byte aligned (fallback preserved for unaligned/odd `dk`). Cut `mha` GPU time in half on Cohere `long30` (159.5 -> 73.0 ms over 4 runs).
- **Decoder Q4_K GEMV (`gemv_q.glsl`):** cut `QA == 2` Q8_K activation quantization from 13 barriers to 3 for `K <= 4096` (bit-identical) and broadcast Q4_K super-block headers across 16-lane groups (199.6 -> 185.7 ms over 4 runs).
- **Selftest:** checks coopmat Q8_0 / Q4_K rows tightly (`<= 1e-3`) against exact dequantized f32 (`3.32e-4` on `matmul q8_0 m=130`) while keeping the `<= 1e-5` int8-vs-f32 check on non-coopmat rows.

### Interleaved benchmark vs transcribe.cpp 0.5.2 (RX 7800 XT, 8 threads, load 4.2-6.0, ring=0)

Steady-state median ms (two interleaved rounds of 5 runs each under `gpu.lock` + `bench.lock`):

| Model (Vulkan, warm) | `speech_hello` (~1 s) | `hello16k` (~5 s) | `long30` (30 s) | `long35` (35 s) |
|---|---|---|---|---|
| Parakeet v3 F16 | 15.2 / 23.9 (**0.63x**) | 21.3 / 42.7 (**0.50x**) | 83.2 / 117.7 (**0.71x**) | 88.0 / 121.3 (**0.73x**) |
| Cohere Q8_0 | 28.3 / 52.3 (**0.54x**) | 48.0 / 81.8 (**0.59x**) | 221.7 / 266.3 (**0.83x**) | - |
| Cohere Q4_K_M | 42.5 / 54.7 (**0.78x**) | 49.8 / 76.0 (**0.66x**) | 224.8 / 260.9 (**0.86x**, was 1.05x) | - |

### Verification
- `cargo clippy --workspace --all-targets -- -D warnings` clean; `cargo test --workspace` all green (including `spirv_fresh` and `gpu_repack_matches_host_repack`).
- `--selftest` passes on default, `VOXVK_DENY=coopmat`, `VOXVK_DENY=int_dot`, and `VOXVK_MAX_SHARED=28000`.
- Transcript parity vs `p2/integration` (`3e36ca0`) across Parakeet v3 F16/Q8_0, Ultra Q8_0/Q4_K_M, Cohere Q8_0/Q4_K_M, Nemotron, GigaAM, Sortformer, and Whisper base.en/small/large-v3-turbo: 24/25 byte-identical; the single difference (`v3-q8 long30.wav`) now matches the unquantized F16 reference because `gemm_cm_q8` keeps activations in f16.

## 2026-12-21: Per-submission timing, submit splitting, and contention test (`p2/vk-contention`)

### Changes
- **Per-submission timing (`ctx.rs`, `vk.rs`):** `Stream::submit` records `SubmitTiming` (`gpu_ns`, `wall_ns`, `dispatches`, `macs`, `timeout_ns`) and `VOXVK_SUBMIT_TRACE=1` prints each submission. `VkOps::take_profile` now reports submit count and longest single submission (`max submit X ms gpu / Y ms wall, D dispatches`).
- **Automatic submit splitting (`vk.rs`):** `VkOps::dispatch` flushes once a batch accumulates `VOXVK_SUBMIT_GMAC` GMACs (default `64`, `0` disables). Short clips (~1-10 s) stay a single submit; 30-35 s encoders split into ~7-15 ms submits on RX 7800 XT (~100-180 ms on a 10x slower iGPU), keeping individual ring submissions far below the 2 s amdgpu/fence timeout without measurable overhead.

### Contention measurements (RX 7800 XT, `ring=0` throughout, 0 errors/mismatches)

| Scenario | Model / Clip | Unsplit max submit (gpu / wall) | Split max submit (gpu / wall) |
|---|---|---|---|
| Isolated | Parakeet v3 F16 `long35` | 55.7 / 55.9 ms (650 disp) | 12.3 / 12.5 ms (40G) |
| Isolated | Cohere Q4_K_M `long30` | 139.6 / 139.7 ms (1258 disp) | 9.4 / 9.5 ms (40G) |
| Isolated | Whisper `large-v3-turbo` `long30` | 142.4 / 142.5 ms (292 disp) | 8.7 / 8.8 ms (40G) |
| Step 1 (vs `v3-q8` split 40G, 88-98% busy) | Cohere Q4_K_M / v3 F16 / Whisper turbo | 112.8 / 54.0 / 112.6 ms wall | 12.7 / 15.1 / 11.5 ms wall (40G) |
| Step 2 (vs unsplit `cohere-q8` 115ms submits, 97-99% busy) | Cohere Q4_K_M / v3 F16 / Whisper turbo | 115.0 / 153.3 / 110.4 ms wall | 6.8-7.7 ms gpu; 108.8-116.3 ms wall waiting on unsplit bg (40G) |
| Step 3 (2 bg clients: `cohere-q8` + `v3-q8`, 100% busy, 10.2 GiB VRAM, all split 64G) | Cohere Q4_K_M / v3 F16 / Whisper turbo | - | **9.6 / 15.6 ms**, **11.3 / 27.6 ms**, **6.8 / 14.1 ms** (gpu / wall) |



