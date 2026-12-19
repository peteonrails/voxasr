# Provenance

Sources used per module. "transcribe.cpp" below always means it was used as
a black box (its behaviour through the `transcribe-cpp` 0.5.2 crate's public
API, for reference transcripts and timings) or for design lessons written in
DESIGN.md section 1. No transcribe.cpp function, kernel or shader was
translated or paraphrased, and its source was not open while the
corresponding voxasr code was written. The same holds for transcribe-rt's
`stt/` and `parakeet/` directories (derived from transcribe.cpp per
transcribe-rt's NOTICE): they were never opened.

Everything here is MIT, as the repository is, except the parts translated
from NVIDIA NeMo (Apache-2.0; marked below, notice at the end).

## voxasr-core

| Module | Sources |
|---|---|
| `gguf.rs` | GGUF format spec (ggml `docs/gguf.md`: header, KV types 0-12, tensor infos, `general.alignment`, data section, Q8_0 block layout). `TensorSource` is original. |
| `extents.rs` | voxasr's own plain-Rattle `extents` crate (proved there), as plain Rust. |
| `wav.rs` | RIFF/WAVE chunk format (Microsoft RIFF spec). Chunk-walk approach also used by the earlier voxtype Rattle POC parser (Pete's own code). |
| `mel.rs` | NeMo `AudioToMelSpectrogramPreprocessor` / `FilterbankFeatures` (public source and docs): pre-emphasis, centered STFT with constant padding, `torch.hann_window(periodic=False)` zero-padded to n_fft, power spectrum, log with 2^-24 additive guard, per-feature normalization (unbiased std + 1e-5). Mel filterbank: librosa `filters.mel` with Slaney scale and Slaney area normalization (htk=False), as NeMo calls it. Parameters from the GGUF's `stt.frontend.*` keys. Radix-2 FFT: textbook Cooley-Tukey. Frame count `n / hop` (the centered STFT's last frame dropped): **black-box measurement** of transcribe.cpp 0.5.2 (transcripts of `long30` cut mid-word at 10/20/25/28/30/32 s match only that way; see PROGRESS.md 2026-12-19). |
| `conformer.rs` | Gulati et al., "Conformer" (2020); Rekesh et al., "Fast Conformer" (2023) for 8x dw-striding subsampling; NeMo `ConformerLayer`, `ConformerConvolution`, `ConvSubsampling(dw_striding)`, `RelPositionalEncoding`, `RelPositionMultiHeadAttention` (Transformer-XL relative attention, Dai et al. 2019, with `pos_bias_u/v` and `rel_shift`). Local attention window: NeMo's documented long-form setting for Parakeet (`change_attention_model("rel_pos_local_attn", [256, 256])`), and a **black-box measurement** of transcribe.cpp 0.5.2 (its transcripts on clips over 257 encoder frames match a +-256 window and no other tried). |
| `tdt.rs` | Xu et al., "Efficient Sequence Transduction by Jointly Predicting Tokens and Durations" (TDT, 2023); Graves, "Sequence Transduction with RNNs" (2012); NeMo `RNNTDecoder` (embedding with blank as pad, LSTM stack, PyTorch gate order i,f,g,o), `RNNTJoint`, `GreedyTDTInfer` loop semantics. |
| `parakeet.rs` | GGUF metadata keys and tensor names/shapes of `parakeet-tdt-0.6b-v3-{F16,Q8_0}.gguf` (data-format interop). BatchNorm folding: standard eval-mode identity. SentencePiece detokenization convention (U+2581 marks a word start). |
| `ops.rs`, `selftest.rs`, `v8.rs` | Original. |
| `load.rs` | The encoder loader moved out of `parakeet.rs` (same sources). Folding the depthwise conv's bias into the BatchNorm shift: standard eval-mode identity. |
| `sortformer.rs` | Park et al., "Sortformer: Seamless Integration of Speaker Diarization and ASR by Bridging Timestamps and Tokens" (2024); Medennikov et al., "Streaming Sortformer: Speaker Cache-Based Online Speaker Diarization with Arrival-Time Ordering" (2025); NeMo's `SortformerEncLabelModel` (`frontend_encoder`, `forward_infer`, `forward_streaming_step`: xscaling after concatenation, projection, post-LN Transformer, ReLU-linear-ReLU-linear-sigmoid head) and `TransformerEncoderBlock`/`MultiHeadAttention` (post-LN, scores scaled by 1/sqrt(d_head)). **`StreamState::update`, `silence_profile`, `compress`, `boost_topk` and the score functions are translations of NeMo's `SortformerModules.streaming_update`, `_get_silence_profile`, `_compress_spkcache`, `_get_log_pred_scores`, `_disable_low_scores`, `_boost_topk_scores`, `_get_topk_indices` and `_gather_spkcache_and_preds`** (NeMo `nemo/collections/asr/modules/sortformer_modules.py`, main branch fetched 2026-12-19; Apache-2.0, Copyright (c) 2019-2026 NVIDIA CORPORATION & AFFILIATES; see the notice below). Tie-breaking in the top-k selections (higher score first, then lower index) is ours; NeMo leaves it to `torch.topk`. The AOSC constants (3 silence frames per speaker, floor 0.25, latest boost 0.05, silence threshold 0.2, boost rates 0.75/1.5, minimum positive rate 0.5) and xscaling are the model's own `model_config.yaml` (read from the `.nemo` archive's header on Hugging Face); the GGUF carries only the stream geometry. Tensor names and shapes: the `diar_streaming_sortformer_4spk-v2.1-Q8_0.gguf` file (data-format interop). The model card's latency presets (very high, low) for `Preset`. |
| `diarize.rs` | Chunk grid: a translation of NeMo's `SortformerModules.streaming_feat_loader` (Apache-2.0, as above): chunks of `chunk_len * 8` mel frames, left context `min(lc * 8, start)`, right context `min(rc * 8, remaining)`, `lc = round(left / 8)`, `rc = ceil(right / 8)`. The rest (incremental mel with a PCM tail, the on-feed mode, turn emission, snapshots) is original. Binarization at p > 0.5 with no padding or minimum durations: a **black-box measurement** of transcribe-cpp 0.5.2's DIARIZE role (its RTTMs for tts3, humans2 and mix4 are reproduced exactly only that way). |
| `par.rs` | Original (`Slots`: disjoint `&mut` pieces behind uncontended mutexes so the core stays free of unsafe code). |
| `kernels.rs` | Original. Fast exp: Cody-Waite range reduction with a Taylor polynomial. Panel packing `[n/16][k][16]`, the per-product row tiles `[k][rows]`, and "product kernels add one ordered FMA chain per element" follow the design of transcribe-rt's `kernels/packed.rs` (not listed in its NOTICE as derived; read for design, rewritten). Q8_0 activation quantization (`d = amax/127` kept as f16, scale by `127/amax`, round half to even) and integer dot per 32-block: ggml's documented Q8_0 x Q8_0 behaviour on x86 (ggml, MIT, ggml-org); the unsigned-by-signed `vpdpbusd` trick with a `128 * sum(w)` correction and the `vpmaddubsw` sign trick are standard. |
| `cpu.rs` | Original: routing by row count (fused binary16 tiles up to 64 rows, widened panels in slices of k above, after transcribe-rt's routing rule "fused for binary16 products with t <= 64"), banded relative attention as block products. |

## voxasr-x86

| Module | Sources |
|---|---|
| `avx512.rs` | Original intrinsics. Shapes from the kernels proved in transcribe-rt-asm (branch `asm-kernels`, `asm/src/lib.rt`, read for design only): the 8x32 f32 block (two 16-wide panels), the 16x16 fused binary16 tile with a 1 KB weight prefetch, and the 4-panel one-row matvec. The proofs stay in rattle-src. Widening uses `vcvtph2ps` (exact). |
| `avx2.rs` | Original intrinsics: 6x16 tiles (the 12-accumulator shape of voxasr's earlier `gemm_panels`), `vpmaddubsw` Q8 tile. |
| `lib.rs` | Original. |

## voxasr-vk

| Module | Sources |
|---|---|
| `ctx.rs` | Vulkan 1.2 spec (buffer device address, push constants, pipeline barriers, timestamp queries, fences, `VK_ERROR_DEVICE_LOST`); ash 0.38 API. Was voxvk (original). |
| `vk.rs`, `vkdec.rs` | Original. Q8_0 activation quantization before Q8_0 products: ggml's behaviour (its Vulkan backend's integer-dot paths take quantized activations); the transcripts of transcribe.cpp 0.5.2 on Vulkan match only with it (`long30`). |
| `shaders/*` | Original GLSL. GL_EXT_buffer_reference / _uvec2 specs. Tiled shared-memory GEMM is the standard textbook scheme. |

## voxasr (facade)

| Module | Sources |
|---|---|
| `runtime.rs`, `device.rs`, `source.rs` | Original. |
| `diarize.rs` | Original (the facade over `voxasr_core::diarize`). |
| `pool.rs` | Original. Spin-then-park workers and atomic job counters after transcribe-rt's `kernels/pool.rs` (not listed in its NOTICE; read for design). The gate word (job id, open bit, joiner count) is new. |

## tools

| Module | Sources |
|---|---|
| `cli` | Original. |
| `reftool` | Uses the `transcribe-cpp` 0.5.2 public Rust API only, to produce reference transcripts and timings. Not part of the engine. |

## Apache-2.0 notice for code translated from NVIDIA NeMo

The files marked above as translations of NeMo contain logic translated
from NVIDIA NeMo (https://github.com/NVIDIA/NeMo), which carries this notice:

    Copyright (c) 2019-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.

    Licensed under the Apache License, Version 2.0 (the "License");
    you may not use this file except in compliance with the License.
    You may obtain a copy of the License at

        http://www.apache.org/licenses/LICENSE-2.0

    Unless required by applicable law or agreed to in writing, software
    distributed under the License is distributed on an "AS IS" BASIS,
    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
    See the License for the specific language governing permissions and
    limitations under the License.

The translated parts are modified (rewritten in Rust for a batch of one,
with deterministic tie-breaking). Shipping them in an MIT crate means
shipping this notice and the Apache-2.0 licence text with it (a `NOTICE`
file); add both before the repository goes public.

## Model weights

The Sortformer GGUF is NVIDIA's `diar_streaming_sortformer_4spk-v2.1`,
under the NVIDIA Open Model License. It is not part of this repository.
