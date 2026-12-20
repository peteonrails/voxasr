# voxasr design

voxasr is a speech-to-text inference engine in plain Rust on stable rustc,
with a core (`voxasr-core`) kept within Rattle's subset (no unsafe code, no
dependencies) so it can be proved later. It runs on a Vulkan GPU when one is
present and on the CPU otherwise. The first model is NVIDIA's Parakeet TDT
0.6B v3 (FastConformer encoder, TDT transducer head) read from a GGUF file,
at F16 or Q8_0.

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
                 Runtime (one per process): CPU kernel set, thread pool, devices
                    | load(path, device) -> Arc<Model>
                 Model (immutable, shared): weights, frontend tables, model definition
                    | session() -> Session
                 Session (&mut): activation arenas, decode state; prepare, transcribe
                    |
        frontend (mel)    model definition (parakeet, conformer)    decode (TDT greedy)
                                 |
               WeightSink (load) + Ops (run): ~10 fused ops, fallible flush/read
                     /                                  \
     CpuLoader -> CpuWeights + CpuOps              VkLoader -> VkWeights + VkOps
     KernelSet: portable | avx2 | avx512           DeviceCtx (Arc) + Stream per session
     Parallel: persistent pool (facade)            SPIR-V committed, ash `loaded`
```

| Crate | Holds |
|---|---|
| `voxasr-core` | GGUF over `TensorSource`, `extents`, mel, conformer, parakeet, tdt + `JointSource`, `Ops`/`WeightSink`, the CPU backend on a `KernelSet` with the portable reference set, `Parallel` + `Slots`, selftest. `#![forbid(unsafe_code)]`, no dependencies. |
| `voxasr-x86` | AVX2+FMA+F16C and AVX-512(+VNNI) kernel sets: `#[target_feature]` intrinsics behind safe wrappers, handed out only after `is_x86_feature_detected!`. The binary is built for the x86-64 baseline. |
| `voxasr-vk` | `Instance`, `DeviceCtx`, `Buffer`, `Stream` (ctx.rs, on ash with libvulkan dlopen'd), `VkOps`, the GPU TDT decoder, the shaders and their committed SPIR-V. |
| `voxasr` | `Runtime`, `Model`, `Session`, `Error`; device selection; the mmap `TensorSource`; the persistent pool. |

### Small models: ECAPA-TDNN speaker embeddings

Small models (ECAPA now; Silero, GTCRN later) run on the host and are written
against the concrete CPU backend, not `dyn Ops`: weights still go through
`CpuLoader` (packed panels, F16 and Q8_0 kept as stored), and the forward
pass calls `CpuOps::matmul_host`, a product on host slices with an optional
per-column affine applied to each output piece while it is in cache (the
BatchNorm that follows each TDNN's ReLU). Everything else (reflect-padded
gathering for dilated convs, Res2Net chunks, squeeze-excitation, attentive
pooling) is plain loops. `Model::embedder()` gives an `Embedder` (`embed`,
`embed_ranges`); `Runtime::load` routes `general.architecture =
ecapa_tdnn` there and always loads it on the CPU. Matrices applied to one
vector per clip (SE, pooled statistics, `fc`) are kept as host f32 rows:
on the packed path a one-row product is all fixed cost.

Narrow products (few 16-column panel sets, e.g. the 128-wide Res2Net convs)
split their row tiles across jobs as well as their panels, so every thread
gets work; each product's sums are unchanged (rows are independent).

### Weights and sessions

Weights go through a `WeightSink` at load and end up immutable and shared
(`Arc<CpuWeights>`, `Arc<VkWeights>`), so dictation, both meeting tracks and
a diarizer can share one model. A session owns its activations: `Ops`
allocates buffers in arenas (`arena_create`, `buffer`, `arena_free`), and a
session frees its plan's arena when it re-plans for a longer clip.

### Failure

`flush` and `read` return `EngineError { DeviceLost, OutOfDeviceMemory,
Timeout, Unsupported, Failed }`. Ops record work and keep the first failure
(an allocation the device refused), which the next `flush` returns. Fence
waits are finite: 20 times the time the batch should take at the slowest
rate the stream has measured (a prior per device type before that), at least
2 s. A timeout marks the device lost; drops then wait briefly for the work
and leak what they can't free safely rather than panic. `Model::is_lost`
tells the caller to drop the model and reload, on the CPU if need be.
`VOXASR_FAULT=device_lost@N|fence_timeout@N` fakes either failure on the
Nth compute submission.

### CPU backend

- Weights stay as stored: F16 and Q8_0 matrices are packed once into
  panels of 16 output features (`[n/16][k][16]`); no F32 copy.
- Products route by row count: up to 64 rows (16 on one thread), the fused
  binary16 tile kernel widens weights in registers as it streams them
  (16x16 on AVX-512, 6x16 on AVX2); above, panel sets are widened a slice
  of k at a time and the f32 block kernel (8x32, 6x16) runs every row tile
  against them, so activations stay in cache. Q8_0 quantizes activations per
  row and 32-block (as ggml does) and uses integer dot products
  (`vpdpbusd`, `vpmaddubsw`).
- Every product kernel adds one ordered FMA chain per output, so a product
  split in k, across threads or across kernel sets is the same sum.
- Attention runs as block products per head and row tile, over the band of
  keys the local window allows.
- Work runs on a persistent pool: atomic claim counter, spin then park, and
  a gate so a job waits only for the workers that joined it.

### Vulkan backend

Unchanged in kind from the Rattle version: weights uploaded once (the
file's tensor data streamed into one buffer, matrices are views), F16 kept
F16 and Q8_0 repacked as int8 plus f16 scales and dequantized in the GEMM
and GEMV shaders; activations planned per length; one submit per
transcription plus one per decoder window; buffers reached by device
address. Q8_0 products quantize their activations in a pass of their own,
as ggml's Vulkan backend does. Large-M Q8_0 products run on packed int8
dot products when the device has VK_KHR_shader_integer_dot_product (the
pass then writes int8 values and a scale per block; each block's integer
sum is exact, then scaled by both scales; `VOXVK_INT_DOT=0` keeps the f32
path). One-row quantized products quantize the row inside the GEMV's own
workgroup, so a decoder step's product is one dispatch.

### Fidelity to the reference

Two behaviours of transcribe.cpp 0.5.2 were measured (black box) and are
matched: the mel frontend drops the centered STFT's last frame, and past
257 encoder frames attention is local, +-256 frames (NeMo's long-form
setting for these models; `VOXASR_ATT_WINDOW=0` restores full context).

A model that carries its own segmenter (Parakeet Ultra: a VAD head on the
subsampler, `segment.rs`) is handled the way its reference transcripts show:
full attention, and audio longer than 30 s cut at pauses into segments that
are transcribed one by one with a fresh decoder, their words offset by the
segment start. The head runs over 120 s blocks; its subsampling reuses the
session's plan in windows (one frame of context each, the same scheme as
`subsample` itself), so a long file needs no arena larger than one segment.
`Model::self_segments` tells a caller not to window such a model itself.

### Device selection

`--device auto|cpu|vulkan|vulkan:N`, or `VOXASR_DEVICE`. `auto` enumerates
Vulkan physical devices, drops CPU-type devices (llvmpipe, lavapipe), prefers
a discrete GPU, then an integrated GPU, and otherwise uses the CPU backend. If
`libvulkan.so.1` is missing, enumeration returns no devices and auto picks
the CPU. CPU kernels: `--kernels auto|portable|avx2|avx512` or
`VOXASR_KERNELS`.

### The decode loop

TDT greedy decoding is sequential and data dependent; `tdt::greedy` runs it
over a `JointSource`. On the CPU the predictor and joint run per step on
packed f32 weights. On a GPU each step that needs logits records one batch
(the LSTM, the predictor projection, the joint for a window of 8 frames and
an argmax) and reads back 16 numbers; blank steps inside the window cost
nothing.

### Diarization (Sortformer)

`Model::diarizer(DiarizeParams) -> DiarizeStream` on a GGUF whose
`general.architecture` is `sortformer` (NVIDIA's streaming Sortformer 4spk
v2.1). The stream owns a session's ops and activation plan, plus a
fixed-size state: the speaker cache (188 pre-encoded frames), FIFO, silence
profile, PCM tail and pending mel.

```
model.diarizer(DiarizeParams { mode, preset, threshold })
  feed(&[f32]) -> DiarUpdate { committed_ms, first_frame, probs, turns }
  flush()      -> DiarUpdate     (end of audio; closes every turn)
  reset()                        (new stream: no audio, no speakers)
  snapshot() -> Vec<u8>          (versioned, tied to the model file)
  restore(&[u8])                 (same model, same params; any process)
  committed_ms(), samples_fed()
Turn { t0_ms, t1_ms, slot, p, open }   slot 0.. in order of first speech
```

- **Timeline.** Times are on the stream's own clock: 0 is the first sample
  since the stream began or was reset. A caller that skips audio (pauses,
  dropped silence) keeps its own offset; the model never sees a splice.
- **Modes.** `FixedGrid` (B) cuts chunks every 188 frames (15.04 s) from the
  start, so any slicing of the audio gives the batch result; up to one chunk
  waits for the next feed. `OnFeed { min_chunk_ms }` (A) also commits the end
  of each feed as a short chunk (all but the last 80 ms plus 16 ms of STFT
  window), unless it is shorter than `min_chunk_ms` (default 2 s).
- **Turns.** A slot is active while its probability is above `threshold`
  (0.5). `turns` holds the turns that ended in the newly committed frames
  and those still running at `committed_ms`, which carry `open` and end at
  `committed_ms`. Later updates report an open turn again with the same slot
  and `t0_ms` and a later `t1_ms`; the latest report replaces the earlier
  ones. `probs` gives every committed frame's four probabilities (80 ms
  frames from `first_frame`), for callers that weigh activity themselves
  (e.g. a line's dominant slot).
- **What mode A leaves pending.** A feed commits through the last whole
  80 ms frame that has its 80 ms of right context and 16 ms of STFT window
  after it, so `committed_ms` trails the audio fed by about 90-170 ms (160 ms
  for 30 s feeds), plus any
  remainder shorter than `min_chunk_ms` (use 0 to commit every whole frame
  that can be). The rest is committed by the next feed or by `flush`.
- **Slots.** The cache keeps each speaker's voice between chunks, so slot k
  means the same voice for the life of the stream (E0's 101-minute re-slot
  is a model failure, not a reset). At most four slots; a fifth voice is
  folded into one of them.
- **Cost.** Constant per chunk whatever the meeting length. Per 15 s chunk:
  two submissions on a GPU (pre-encode and read back, then the layers), the
  cache update on the host.
- **Failure.** If `feed` or `flush` fails, the updates of chunks it had
  already run are lost with the error. Drop the stream, reload the model if
  it is lost (`Model::is_lost`; on the CPU if need be), make a new stream,
  `restore` the last snapshot and feed the audio since it again.

### K-quants (Q4_K, Q6_K)

Q4_K_M files mix Q4_K (most matrices), Q8_0 and F16, and Cohere's ties its
head to a Q6_K embedding. On the CPU a K-quant matrix is repacked once into
16-column panels per 256-value super-block (scales, mins and quants laid out
for `vpdpbusd` / `vpmaddubsw`, Q4_K's nibbles kept packed) and multiplied
against activations quantized as ggml's Q8_K (per row and 256 values); each
super-block's dot product is an exact integer sum, followed by one (Q6_K) or
two (Q4_K) multiply-adds, so the kernel sets agree to the bit (the portable
set up to its unfused multiply-add). On Vulkan Q4_K is read in place from
the file's blocks (bulk-uploaded like F16) and Q6_K is repacked at load to
int8 values with an f32 scale per 16; activations are Q8_K-quantized in a
pass of their own and the GEMM/GEMV shaders dequantize the weights.

### Cohere Transcribe (encoder-decoder)

`general.architecture = cohere_asr`: the FastConformer encoder (`conformer.rs`
with biases, 48 x 1280), a projection to 1024, and an 8-layer pre-LN
Transformer decoder decoded greedily. The decoder is written against `Ops`
like everything else: per layer the self-attention keys and values are
cached in a buffer of `max_seq` rows (the step's K/V product writes straight
into its row), the cross-attention keys and values are computed once per
clip, and attention is a new coarse op, `mha` (queries over a separate
key/value buffer, causal from a position or not). The prompt runs as one
pass of P rows; every later token is one pass of one row whose only
readback is the next token: `Ops::argmax` (on Vulkan a kernel and an 8-byte
copy in the same submission). Embedding rows are looked up on the host from
the file's bytes (the same matrix is the head on the device).

## 3. Proofs

The Rattle build and its proofs (the `extents` contracts, the engine's
memory-safety theorem, the CLI's conditional verdict over the voxvk imports)
stay in `~/Work/rattle-src/voxasr`. Here the core is written to stay within
Rattle's subset so it can be proved again; the x86 kernels and the Vulkan
layer are the trusted parts.

## 4. Decisions log

See PROGRESS.md for dated decisions and measurements.
