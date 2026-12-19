# Provenance

Sources used per module. "transcribe.cpp" below always means it was used as
a black box (its CLI-level behaviour through the `transcribe-cpp` 0.5.2 crate,
for reference transcripts and timings) or for design lessons written in
DESIGN.md section 1. No transcribe.cpp function, kernel or shader was
translated or paraphrased, and its source was not open while the
corresponding voxasr code was written.

| Module | Sources |
|---|---|
| `engine/src/gguf.rs` | GGUF format spec (ggml `docs/gguf.md`: header, KV types 0-12, tensor infos, `general.alignment`, data section). IEEE 754 binary16 layout for `f16_to_f32`. |
| `engine/src/wav.rs` | RIFF/WAVE chunk format (Microsoft RIFF spec). Chunk-walk approach also used by the earlier voxtype Rattle POC parser (Pete's own code). |
| `engine/src/mel.rs` | NeMo `AudioToMelSpectrogramPreprocessor` / `FilterbankFeatures` (public source and docs): pre-emphasis, centered STFT with constant padding, `torch.hann_window(periodic=False)` zero-padded to n_fft, power spectrum, log with 2^-24 additive guard, per-feature normalization (unbiased std + 1e-5). Mel filterbank: librosa `filters.mel` with Slaney scale and Slaney area normalization (htk=False), as NeMo calls it. Parameters from the GGUF's `stt.frontend.*` keys. Radix-2 FFT: textbook Cooley-Tukey. |
| `engine/src/conformer.rs` | Gulati et al., "Conformer" (2020); Rekesh et al., "Fast Conformer" (2023) for 8x dw-striding subsampling; NeMo `ConformerLayer`, `ConformerConvolution`, `ConvSubsampling(dw_striding)`, `RelPositionalEncoding`, `RelPositionMultiHeadAttention` (Transformer-XL relative attention, Dai et al. 2019, with `pos_bias_u/v` and `rel_shift`). Hyperparameters and tensor shapes from the GGUF. |
| `engine/src/tdt.rs` | Xu et al., "Efficient Sequence Transduction by Jointly Predicting Tokens and Durations" (TDT, 2023); Graves, "Sequence Transduction with RNNs" (2012); NeMo `RNNTDecoder` (embedding with blank as pad, LSTM stack, PyTorch gate order i,f,g,o), `RNNTJoint` (enc/pred projections, activation, output layer), `GreedyTDTInfer` loop semantics (max_symbols, blank with duration 0 advances one frame). |
| `engine/src/parakeet.rs` | GGUF metadata keys and tensor names/shapes of `parakeet-tdt-0.6b-v3-F16.gguf` (data-format interop). BatchNorm folding: standard eval-mode identity. SentencePiece detokenization convention (U+2581 marks a word start). |
| `extents/` | Original plain-Rattle code; proofs by Rattle's default tactic. |
| `engine/src/selftest.rs` | Original. |
| `engine/src/kernels.rs`, `cpu.rs` | Original. Fast exp: standard Cody-Waite range reduction with a Taylor polynomial. Textbook register-blocked GEMM (4x4 output block, dot-product form), two-pass LayerNorm, numerically stable softmax. |
| `engine/src/ops.rs`, `api.rs`, `device.rs`, `cli/` | Original. |
| `engine/src/vk.rs`, `voxvk/src/lib.rs` | Vulkan 1.2 spec (buffer device address, push constants, pipeline barriers, timestamp queries); ash 0.38 API (local registry source). |
| `voxvk/shaders/*` | Original GLSL. GL_EXT_buffer_reference / _uvec2 specs. Tiled shared-memory GEMM is the standard textbook scheme. |
| `reftool/` | Uses the `transcribe-cpp` 0.5.2 public Rust API only, to produce reference transcripts and timings. Not part of the engine. |
