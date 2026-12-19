# Provenance

Sources used per module. "transcribe.cpp" below always means it was used as
a black box (its behaviour through the `transcribe-cpp` 0.5.2 crate's public
API, for reference transcripts and timings) or for design lessons written in
DESIGN.md section 1. No transcribe.cpp function, kernel or shader was
translated or paraphrased, and its source was not open while the
corresponding voxasr code was written. The same holds for transcribe-rt's
`stt/` and `parakeet/` directories (derived from transcribe.cpp per
transcribe-rt's NOTICE): they were never opened.

Everything here is MIT, as the repository is, except that `ecapa.rs` follows SpeechBrain's Apache-2.0 implementation closely (see its row).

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
| `par.rs` | Original (`Slots`: disjoint `&mut` pieces behind uncontended mutexes so the core stays free of unsafe code). |
| `kernels.rs` | Original. Fast exp: Cody-Waite range reduction with a Taylor polynomial. Panel packing `[n/16][k][16]`, the per-product row tiles `[k][rows]`, and "product kernels add one ordered FMA chain per element" follow the design of transcribe-rt's `kernels/packed.rs` (not listed in its NOTICE as derived; read for design, rewritten). Q8_0 activation quantization (`d = amax/127` kept as f16, scale by `127/amax`, round half to even) and integer dot per 32-block: ggml's documented Q8_0 x Q8_0 behaviour on x86 (ggml, MIT, ggml-org); the unsigned-by-signed `vpdpbusd` trick with a `128 * sum(w)` correction and the `vpmaddubsw` sign trick are standard. |
| `cpu.rs` | Original: `matmul_host` (products on host slices with a fused post-affine) and row-tile splitting of narrow products are new for phase 1. Routing by row count (fused binary16 tiles up to 64 rows, widened panels in slices of k above, after transcribe-rt's routing rule "fused for binary16 products with t <= 64"), banded relative attention as block products. |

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
| `pool.rs` | Original. Spin-then-park workers and atomic job counters after transcribe-rt's `kernels/pool.rs` (not listed in its NOTICE; read for design). The gate word (job id, open bit, joiner count) is new. |

## tools

| Module | Sources |
|---|---|
| `cli` | Original. |
| `convert/ecapa_spkrec_to_gguf.py` | Original. Reads SpeechBrain's `embedding_model.ckpt` (state-dict names from `ECAPA_TDNN.py`) and `hyperparams.yaml`; mel filterbank formula as SpeechBrain's `Filterbank` computes it (in float32, so the matrix equals the ONNX export's bit for bit); BatchNorm eval-mode folding (standard); Q8_0 through gguf-py's `quants` (ggml's reference rounding). Key and tensor naming as for `ecapa.rs`. |
| `reftool` | Uses the `transcribe-cpp` 0.5.2 public Rust API only, to produce reference transcripts and timings. Not part of the engine. |
