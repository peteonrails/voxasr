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
from NVIDIA NeMo (Apache-2.0: the Sortformer streaming update and chunk grid)
and from SpeechBrain (Apache-2.0: `ecapa.rs`). Both are marked in their rows
below; the notices are at the end.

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
| `ecapa.rs` | **Translated (math and structure) from SpeechBrain 1.1.2, Apache-2.0**: `lobes/models/ECAPA_TDNN.py` (TDNNBlock conv -> ReLU -> BatchNorm order, Res2NetBlock chunk recurrence, SEBlock, SERes2NetBlock residual, AttentiveStatisticsPooling with global context, its `_compute_statistics` with eps clamp, ECAPA_TDNN forward), `lobes/features.py` (Fbank), `processing/features.py` (STFT defaults: centred, constant pad, periodic Hamming; `spectral_magnitude`; Filterbank triangular filters, `_amplitude_to_DB` with top_db; InputNormalization sentence mean), `nnet/CNN.py` (`padding="same"` with `padding_mode="reflect"`). Paper: Desplanques, Thienpondt, Demuynck, "ECAPA-TDNN", Interspeech 2020. No SpeechBrain code is copied; the Rust is new, but it follows that implementation operation by operation, so treat it as a derivative of Apache-2.0 code (keep SpeechBrain's copyright and licence notice with it when the repository is published). GGUF key names (`stt.frontend.*`, `stt.ecapa_tdnn.*`) and tensor names/layouts (`blk.N.conv.weight` as `[k][out][in]`, BatchNorm as `bn.scale`/`bn.shift`, MFA and ASP-TDNN weights split by input, asp_bn folded into `fc`): read from the header of the published `handy-computer/lang-id-voxlingua107-ecapa-gguf` files (data-format interop, as for Parakeet); transcribe.cpp's source was not read. STFT as a product with windowed DFT rows, the split-weight constant bias, and the host-side layout are original. |
| `ops.rs`, `selftest.rs`, `v8.rs` | Original. |
| `cohere.rs` | Architecture from the model's published files on Hugging Face (`CohereLabs/cohere-transcribe-03-2026`, Apache-2.0), read locally from voxtype's ONNX model directory: `config.json` (encoder: FastConformer, d 1280, 48 layers, rel_pos, dw_striding 8x, xscaling false, biases; `transf_decoder`: pre_ln, relu, 8 x 1024, 8 heads, fixed positions; `prompt_defaults`), `generation_config.json`, `tokenizer.json` (BPE with byte fallback, U+2581 as space), and the node list of the published ONNX export `decoder_model_merged.onnx` (onnx-community export of the same model: embedding + position gather, add, LayerNorm eps 1e-5, per layer self-attention, cross-attention, ReLU MLP each after a LayerNorm with residual adds, final LayerNorm, head with bias; attention scale 1/sqrt(128)); only op types, names and attributes were read, with a small protobuf reader. The prompt (`<|startofcontext|><|startoftranscript|><|emo:undefined|><|lang|><|lang|><|pnc|><|noitn|><|notimestamp|><|nodiarize|>`) is the config's `prompt_defaults` in NeMo's Canary-2 slot order, confirmed as a **black-box measurement** of transcribe-cpp 0.5.2 (identical transcripts, see PROGRESS.md 2026-12-20). GGUF keys and tensor names: the `cohere-transcribe-03-2026-{Q8_0,Q4_K_M}.gguf` headers (data-format interop). The encoder is `conformer.rs` unchanged. The decode loop, KV caches and buffer plan are original. No transformers or NeMo code was read for this file. |
| `kquant.rs` | **ggml (MIT, Copyright (c) 2023-2024 The ggml authors, ggml-org), read from the copy vendored in whisper-rs-sys 0.15.0 (whisper.cpp/ggml)**: the block layouts `block_q4_K`, `block_q6_K`, `block_q8_K` (`ggml-common.h`) and the reference routines `get_scale_min_k4`, `dequantize_row_q4_K`, `dequantize_row_q6_K` and `quantize_row_q8_K_ref` (`ggml-quants.c`), which `scale_min_k4`, `dequant_q4k`, `dequant_q6k` and `quantize_rows_q8k` follow operation by operation; that ggml's x86 CPU quantizes activations to Q8_K for Q4_K and Q6_K products (`vec_dot_type` in `ggml-cpu.c`). transcribe.cpp was not read. The panel layouts and the integer tile kernels (exact per-super-block sums, then one or two FMAs) are original. |
| `load.rs` | The encoder loader moved out of `parakeet.rs` (same sources). Folding the depthwise conv's bias into the BatchNorm shift: standard eval-mode identity. |
| `sortformer.rs` | Park et al., "Sortformer: Seamless Integration of Speaker Diarization and ASR by Bridging Timestamps and Tokens" (2024); Medennikov et al., "Streaming Sortformer: Speaker Cache-Based Online Speaker Diarization with Arrival-Time Ordering" (2025); NeMo's `SortformerEncLabelModel` (`frontend_encoder`, `forward_infer`, `forward_streaming_step`: xscaling after concatenation, projection, post-LN Transformer, ReLU-linear-ReLU-linear-sigmoid head) and `TransformerEncoderBlock`/`MultiHeadAttention` (post-LN, scores scaled by 1/sqrt(d_head)). **`StreamState::update`, `silence_profile`, `compress`, `boost_topk` and the score functions are translations of NeMo's `SortformerModules.streaming_update`, `_get_silence_profile`, `_compress_spkcache`, `_get_log_pred_scores`, `_disable_low_scores`, `_boost_topk_scores`, `_get_topk_indices` and `_gather_spkcache_and_preds`** (NeMo `nemo/collections/asr/modules/sortformer_modules.py`, main branch fetched 2026-12-19; Apache-2.0, Copyright (c) 2019-2026 NVIDIA CORPORATION & AFFILIATES; see the notice below). Tie-breaking in the top-k selections (higher score first, then lower index) is ours; NeMo leaves it to `torch.topk`. The AOSC constants (3 silence frames per speaker, floor 0.25, latest boost 0.05, silence threshold 0.2, boost rates 0.75/1.5, minimum positive rate 0.5) and xscaling are the model's own `model_config.yaml` (read from the `.nemo` archive's header on Hugging Face); the GGUF carries only the stream geometry. Tensor names and shapes: the `diar_streaming_sortformer_4spk-v2.1-Q8_0.gguf` file (data-format interop). The model card's latency presets (very high, low) for `Preset`. |
| `diarize.rs` | Chunk grid: a translation of NeMo's `SortformerModules.streaming_feat_loader` (Apache-2.0, as above): chunks of `chunk_len * 8` mel frames, left context `min(lc * 8, start)`, right context `min(rc * 8, remaining)`, `lc = round(left / 8)`, `rc = ceil(right / 8)`. The rest (incremental mel with a PCM tail, the on-feed mode, turn emission, snapshots) is original. Binarization at p > 0.5 with no padding or minimum durations: a **black-box measurement** of transcribe-cpp 0.5.2's DIARIZE role (its RTTMs for tts3, humans2 and mix4 are reproduced exactly only that way). |
| `par.rs` | Original (`Slots`: disjoint `&mut` pieces behind uncontended mutexes so the core stays free of unsafe code). |
| `kernels.rs` | Original. Fast exp: Cody-Waite range reduction with a Taylor polynomial. Panel packing `[n/16][k][16]`, the per-product row tiles `[k][rows]`, and "product kernels add one ordered FMA chain per element" follow the design of transcribe-rt's `kernels/packed.rs` (not listed in its NOTICE as derived; read for design, rewritten). Q8_0 activation quantization (`d = amax/127` kept as f16, scale by `127/amax`, round half to even) and integer dot per 32-block: ggml's documented Q8_0 x Q8_0 behaviour on x86 (ggml, MIT, ggml-org); the unsigned-by-signed `vpdpbusd` trick with a `128 * sum(w)` correction and the `vpmaddubsw` sign trick are standard. |
| `whisper.rs` | **Translated from whisper.cpp v1.8.3 (MIT, Copyright (c) 2023-2024 The ggml authors, ggml-org), read from the copy vendored in whisper-rs-sys 0.15.0**: the legacy ggml model format and `whisper_model_load` (hyperparameters, mel filters, vocabulary, the tensor table, tensor names and shapes), `whisper_vocab` (special-token numbering, extra-token names), `g_lang` (the language table), `tokenize` (its regex, written out by hand under ECMAScript/"C" locale semantics, then longest-match over the vocabulary), and the graphs of `whisper_build_graph_conv/encoder/cross/decoder` (layer order, which projections carry biases, eps 1e-5, GELU). The structure follows whisper-rt (`~/Work/rattle-src/whisper-rt`, Pete's own whisper.cpp port, same licence and NOTICE). Expressing the convs as im2col products, stacking q/k/v into one product and keeping the query in the self-attention cache row are original. |
| `whisper_decode.rs` | **Translated from whisper.cpp v1.8.3 (MIT, as above)**: `whisper_full_with_state`, `whisper_process_logits`, `whisper_compute_logprobs/probs`, `whisper_sample_token`, `whisper_sample_token_topk`, `whisper_sequence_score`, `whisper_lang_auto_detect_with_state`, `whisper_full_default_params`, the non-speech token list; the beam bookkeeping keeps whisper.cpp's selection but moves caches by reassignment instead of copies through spare slots (original). `std::mt19937` from the C++ standard ([rand.eng.mers]); `std::discrete_distribution` and `generate_canonical` as libstdc++ 16 (GCC 16.2, GPL-3.0 with the runtime exception; behaviour reproduced from its headers, `bits/random.tcc`, not copied) implements them, so sampled decodes draw what whisper-rs built with that compiler draws. The step and attempt traces are original. |
| `whisper_mel.rs` | **Translated from whisper.cpp v1.8.3 (MIT, as above)** through whisper-rt: `log_mel_spectrogram` and its worker, `dft`, `fft`, the global sin/cos/Hann cache, the padding. Threading on `Parallel` is original. |
| `cpu.rs` | Original (`mha`, the decoder's attention over cached keys, is new for phase 2): `matmul_host` (products on host slices with a fused post-affine) and row-tile splitting of narrow products are new for phase 1. Routing by row count (fused binary16 tiles up to 64 rows, widened panels in slices of k above, after transcribe-rt's routing rule "fused for binary16 products with t <= 64"), banded relative attention as block products. |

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
| `shaders/attention_rows64.comp`, `gemv1_f16.comp`, `add.comp`, `im2col3.comp`, `gemm_cm_f16.comp` | Original (online-softmax attention with four rows and a quarter head a lane; one-row F16 product after `gemv_q.glsl`'s layout; the cooperative-matrix GEMM written from the GL_KHR_cooperative_matrix spec; rounding the activations to f16 as they are staged mirrors ggml's cooperative-matrix GEMM, a behaviour, not its code). |
| `shaders/*` | Original GLSL (`gemm_big4_q8i`: per-block exact integer dot products of int8 activations and weights, then both scales, the scheme ggml's integer-dot paths use, written from the GL_EXT_integer_dot_product spec; `mha` split over keys with a combine pass: the standard flash-decoding scheme); `load_qb` for B_Q4K decodes ggml's `block_q4_K` (layout as for `kquant.rs`) and `quant_q8k.comp` follows `quantize_row_q8_K_ref`. GL_EXT_buffer_reference / _uvec2 specs. Tiled shared-memory GEMM is the standard textbook scheme. |

## voxasr (facade)

| Module | Sources |
|---|---|
| `runtime.rs`, `device.rs`, `source.rs` | Original, except in `device.rs`: `ggml_vulkan_order` and `whisper_cpp_gpu` are **translated from ggml-vulkan as vendored by whisper.cpp v1.8.3 (MIT, Copyright (c) 2023-2024 The ggml authors, ggml-org), read from the copy in whisper-rs-sys 0.15.0, `ggml/src/ggml-vulkan/ggml-vulkan.cpp`**: `ggml_vk_instance_init`'s device list (GGML_VK_VISIBLE_DEVICES parsing, the discrete/integrated filter with `ggml_vk_device_is_supported`, the same-GPU check on UUID or LUID, the driver priorities per vendor, the first-non-CPU fallback), with `whisper_backend_init_gpu`'s `gpu_device` count from `whisper.cpp`. `ctx.rs`'s `GgmlFacts` gathers the properties that list reads. |
| `diarize.rs` | Original (the facade over `voxasr_core::diarize`). |
| `pool.rs` | Original. Spin-then-park workers and atomic job counters after transcribe-rt's `kernels/pool.rs` (not listed in its NOTICE; read for design). The gate word (job id, open bit, joiner count) is new. |

## tools

| Module | Sources |
|---|---|
| `cli` | Original. |
| `convert/ecapa_spkrec_to_gguf.py` | Original. Reads SpeechBrain's `embedding_model.ckpt` (state-dict names from `ECAPA_TDNN.py`) and `hyperparams.yaml`; mel filterbank formula as SpeechBrain's `Filterbank` computes it (in float32, so the matrix equals the ONNX export's bit for bit); BatchNorm eval-mode folding (standard); Q8_0 through gguf-py's `quants` (ggml's reference rounding). Key and tensor naming as for `ecapa.rs`. |
| `whisperref` | Uses whisper-rs 0.16.0's public API (MIT/Unlicense) with voxtype's parameters, to produce reference Whisper transcripts and timings. Not part of the engine. `bench/whisper/glslc-wrap/glslc` works around a glslc/whisper.cpp shader incompatibility when building it. |
| `reftool` | Uses the `transcribe-cpp` 0.5.2 public Rust API only, to produce reference transcripts and timings. Not part of the engine. |

## Apache-2.0 notices for translated code

Two sets of files contain logic translated from Apache-2.0 projects. Both
translations are modified (rewritten in Rust, for a batch of one, with
deterministic tie-breaking in NeMo's case). Shipping them in an MIT crate
means shipping these notices and the Apache-2.0 licence text with it (a
`NOTICE` file plus `LICENSE-APACHE`); add both before the repository goes
public.

**NVIDIA NeMo** (https://github.com/NVIDIA/NeMo), for `sortformer.rs`
(`StreamState`: streaming update, cache compression, scores) and
`diarize.rs` (the chunk grid):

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

**SpeechBrain 1.1.2** (https://github.com/speechbrain/speechbrain), for
`ecapa.rs` (ECAPA-TDNN and its Fbank frontend): licensed under the Apache
License, Version 2.0 (same terms as above). SpeechBrain ships no NOTICE
file and carries no single copyright line; its source files name their
authors instead (`lobes/models/ECAPA_TDNN.py`: Hwidong Na, 2020; the
features and CNN modules: their listed authors). The NOTICE file should
credit "SpeechBrain (https://speechbrain.github.io), Apache-2.0" and list
the files `ecapa.rs` follows, as its row above does.

## MIT notice for code translated from whisper.cpp

`whisper.rs`, `whisper_decode.rs` and `whisper_mel.rs` translate parts of
whisper.cpp (https://github.com/ggml-org/whisper.cpp), distributed under:

    MIT License

    Copyright (c) 2023-2024 The ggml authors

    Permission is hereby granted, free of charge, to any person obtaining a copy
    of this software and associated documentation files (the "Software"), to deal
    in the Software without restriction, including without limitation the rights
    to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
    copies of the Software, and to permit persons to whom the Software is
    furnished to do so, subject to the following conditions:

    The above copyright notice and this permission notice shall be included in all
    copies or substantial portions of the Software.

    THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
    IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
    FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
    AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
    LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
    OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
    SOFTWARE.

## Model weights

The Sortformer GGUF is NVIDIA's `diar_streaming_sortformer_4spk-v2.1`,
under the NVIDIA Open Model License. It is not part of this repository.
