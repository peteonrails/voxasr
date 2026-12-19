# voxasr design

voxasr is a speech-to-text inference engine written in Rattle (its Rust
dialect, with plain-Rattle modules where a contract pays off). It runs on a
Vulkan GPU when one is present and on the CPU otherwise. The first model is
NVIDIA's Parakeet TDT 0.6B v3 (FastConformer encoder, TDT transducer head)
read from a GGUF file.

This is a new design. It was written after studying transcribe.cpp as a
black box and at the level of structure (file layout, API, scheduling,
comments that describe performance problems). No kernel, shader or function
of transcribe.cpp was translated. The math comes from the papers, NeMo's
public model definitions and the GGUF spec (see PROVENANCE.md).

## 1. Lessons from transcribe.cpp

Written before any engine code. These are observations about its design,
in my own words.

**What works**

- *One library, many model families, one public API.* A model is opened
  once, sessions are cheap, and a run takes PCM and returns text plus
  timings. voxtype already depends on that shape, so voxasr keeps it:
  `Model::load` once, `Session::transcribe` many times.
- *A shared conformer module.* Several families (Parakeet, Canary,
  Cohere, GigaAM, ...) reuse one set of conformer helpers, with per-family
  knobs. That is the right axis of reuse, and voxasr makes it the core:
  model definitions are thin descriptions over shared blocks.
- *Load-time weight transforms.* BatchNorm is folded into a scale and a
  shift at load. The encoder half of the TDT joint is applied to every
  frame once, before the decode loop, instead of once per decode step.
  Both are cheap wins and voxasr does both.
- *All metadata needed to run is in the GGUF.* Hyperparameters, the
  frontend settings, durations, the vocabulary and the blank id are keys
  in the file, so the engine needs no side files. voxasr reads only these
  keys and the tensor shapes, and checks shapes against the keys.

**What is slow or awkward**

- *A general graph library underneath, and its quirks leak upward.* The
  encoder is expressed in ggml's generic ops, so model code is full of
  workarounds for what a particular backend lacks: im2col forced to F16,
  a Metal kernel that is not compiled in, a direct depthwise op that
  misbehaves for F16 kernels on some backends, separate code paths per
  batch size. There are environment variables to pick conv algorithms per
  backend. The lesson: own a *small* set of fused ops that the model
  actually needs, each with a kernel per backend, so there is nothing to
  work around.
- *Relative-position attention is built from reshapes.* The Transformer-XL
  "skew" is done by concatenating a zero column, reshaping, slicing and
  copying a `[2T-1, T]` score matrix per head. That is several full
  passes over memory to move numbers into place. In voxasr the skew is an
  index computation inside the attention kernel (`p[T-1-i+j]`), so the
  shifted matrix is never materialized.
- *Depthwise conv through im2col.* im2col inflates the activation by the
  kernel width only to feed a matmul whose inner dimension is that same
  width; their own comments measure it as almost pure memory traffic.
  voxasr has a direct depthwise kernel, fused with the folded BatchNorm
  and the SiLU that follow it.
- *Graphs rebuilt per call.* The encoder graph is built and scheduled on
  every run, and buffer sizes are discovered by the scheduler. voxasr plans
  its activation arena from the sequence length once (`prepare`), and the
  hot path allocates nothing.
- *The transducer decoder is a sequence of tiny graphs on the CPU.* Each
  decode step builds or reuses a ggml graph and dispatches it through the
  backend machinery, even on a GPU build, and the decoder weights are kept
  a second time as F32. The per-step dispatch overhead shows in its own
  log (~180 us per iteration). voxasr runs the decode loop as plain code
  over direct GEMV kernels with resident F32 decoder weights (they are
  small: ~70 MB), and runs the LSTM only when a token is emitted.
- *Size and surface.* The public header is ~2,800 lines and the library
  carries VAD, diarization, streaming, phrase boosting and twenty-odd
  families. voxasr starts with a narrow API and adds features as model
  definitions, not as flags on a shared core.

## 2. Architecture

```
            +------------------------------------------------------+
  CLI ----> | Session (api.rs): load once, prepare(T), transcribe   |
            +------------------------------------------------------+
                 |                |                      |
            frontend (mel)   model definition      decode (TDT greedy)
            wav.rs mel.rs    parakeet.rs           tdt.rs, CPU always
                                   |
                         Ops trait (ops.rs): ~10 fused ops
                          /                       \
               CpuOps (cpu.rs)                VkOps (vk.rs)
               Simd<f32,8>, scoped threads    records dispatches
               = the reference                       |
                                         voxvk: trusted Rust+ash cdylib,
                                         C ABI, SPIR-V embedded
```

### Shared core vs model definitions

- `gguf.rs`: the GGUF reader. Parses keys and tensor infos and checks that
  every tensor's byte range lies inside the file before anything reads it.
- `ops.rs`: the op interface (`Ops` trait) and the handles: `Buf` (an
  activation region), `Weight` (a resident weight). Ops are coarse and
  fused: `matmul` (with bias, activation and scaled-residual epilogue),
  `layer_norm`, `glu`, `dwconv1d_bn_silu`, `rel_attention`,
  `conv2d_s2` (first subsampling conv), `dwconv2d_s2`, plus `upload` and
  `download`.
- `conformer.rs`: a FastConformer layer and the dw-striding subsampler
  written once against `Ops`. Canary, Cohere and GigaAM encoders are
  conformers with different knobs (norm type, xscaling, bias), so their
  definitions would call the same block.
- `parakeet.rs`: the Parakeet model definition: which tensors, which
  hyperparameters, the order of blocks, and the TDT head.
- A new architecture (Whisper, Moonshine) adds a model definition file and,
  only if needed, a new op with a kernel per backend.

### Backends

One trait, two implementations, chosen at run time.

- **CPU** (`cpu.rs`): safe Rattle/Rust only, `Simd<f32, 8>` inner loops,
  `std::thread::scope` per op, rows of the output split between threads
  with `chunks_mut` (so it needs no unsafe code and the compiler proves it
  memory safe). Weights are converted from F16 to F32 at load: it doubles
  resident memory (2.4 GB) but makes the inner loop pure FMA. The CPU
  kernels are also the reference that the GPU kernels are tested against.
- **Vulkan** (`vk.rs` + `voxvk`): weights are uploaded once into one
  device-local buffer and stay F16 there; kernels unpack F16 and
  accumulate in F32. Activations live in one arena buffer whose layout is
  planned per sequence length. A transcription records every encoder
  dispatch into one command buffer and submits it once. Shaders reach
  buffers through buffer device addresses passed in push constants, so
  there are no descriptor sets to manage and the trusted host code stays
  small.

### Device selection

`--device auto|cpu|vulkan|vulkan:N`, or `VOXASR_DEVICE`. `auto`
enumerates Vulkan physical devices, drops CPU-type devices (llvmpipe,
lavapipe), prefers a discrete GPU, then an integrated GPU, and otherwise
uses the CPU backend. If `libvulkan.so.1` is missing, enumeration returns
no devices and auto picks the CPU. The choice is reported on stderr and by
`--list-devices`.

### Memory

- Weights: resident, uploaded once (GPU: F16, one buffer; CPU: F32).
- Activations: a static plan. `prepare(n_mel_frames)` sizes every buffer
  for that length; later runs up to that length reuse it. Nothing in the
  encoder or decode hot path allocates.
- Decoder: the TDT loop keeps the LSTM state, the predictor output and the
  logits in preallocated vectors.

### Precision

F16 weights, F32 activations, F32 accumulation everywhere. Room for Q8_0:
`Weight` carries a dtype and the matmul kernels dispatch on it, so a
quantized weight type is one more kernel variant per backend.

### The decode loop

TDT greedy decoding is sequential and data dependent, and per step it is a
few small GEMVs. It runs on the CPU for both backends: the GPU computes the
encoder output and its joint projection for all frames in one pass, and the
host downloads `T x 640` floats. Each decode step is then
`logits = W_out relu(E[t] + P(g)) + b`; the LSTM and `P(g)` run only after
a non-blank token. This avoids a GPU round trip per step.

## 3. What Rattle proves and what is trusted

Built with the bootstrapped compiler (`rattle/build/rattle`, 2026-12-18).

- **Proved functionally** (plain Rattle, `extents/src/lib.rt`, `#[total]`):
  `fits(len, rows, cols)` ensures `result ≡ true → rows * cols ≤ len`;
  `gemm_fits` gives both operand bounds of a matmul; `range_fits` ensures
  `result ≡ true → start + len ≤ file_len`. The default tactic proves all
  three; breaking `fits`'s body makes the build refuse it (checked). Every
  Vulkan dispatch asserts these before recording, and the GGUF reader
  accepts a tensor only through `range_fits`.
- **Proved memory safe**: the whole engine crate (`//engine:voxasr`, Rust
  dialect, no `unsafe`) builds as a proved library: a theorem and typing
  check, with the voxvk imports as hypotheses. That covers the CPU kernels,
  the threading (scoped threads, `RwLock`, `Barrier`), the GGUF/WAV
  parsers, the decoder and the Vulkan backend's host side.
- **Conditional verdict for the program**: `//cli:voxasr_cli` is built with
  `axioms = ["voxasr::vkffi::*"]` at O3. Rattle prints the verdict "the
  program's MIR keeps main's contract if these axioms hold" and lists the
  15 `vx_*` imports in `voxasr_cli.verdict.axioms`.
- **Trusted**: voxvk (Rust + ash, ~600 lines, `unsafe` throughout), the
  SPIR-V shaders (their indexing must stay within the shapes the host
  passes), the Vulkan loader and driver, the image's Rust std and libc,
  Rattle's front end and the backend/link as its threat model says. The
  import contracts are only signatures plus "safe at any arguments" and
  "touches only the slices it is given".

## 4. Decisions log

See PROGRESS.md for dated decisions and measurements.
