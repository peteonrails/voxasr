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

### Next

- Attention kernel with subgroup reductions (5.4 ms/pass now).
- Decoder: fewer thread regions per step.
- Rattle build: compile with Bazel once `rattle/build/rattle` exists.
