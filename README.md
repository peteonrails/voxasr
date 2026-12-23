# voxasr

Plain-Rust speech inference engine for [Voxtype](https://github.com/peteonrails/voxtype), built on stable `rustc` with zero C/C++ runtime dependencies.

## Crates

- `crates/voxasr-core`: safe, zero-dependency core graph and model implementations (Whisper, Parakeet TDT/Ultra, Cohere Transcribe, GigaAM, Nemotron ASR, SenseVoice, Sortformer diarization, ECAPA speaker embeddings)
- `crates/voxasr-x86`: x86-64 SIMD kernels (AVX2+FMA+F16C, AVX-512)
- `crates/voxasr-arm`: AArch64 SIMD kernels (NEON, FEAT_DotProd, FEAT_I8MM)
- `crates/voxasr-vk`: Vulkan compute backend via `ash` (runtime-loaded `libvulkan`)
- `crates/voxasr`: public `Runtime`, `Model`, `Session`, and device selection API
- `tools/cli`: CLI runner (`transcribe`, `--selftest`, `--compare`, `bench`)

## License

Dual-licensed under either:

- **GNU Affero General Public License v3.0 or later (`AGPL-3.0-or-later`)**: see [LICENSE](LICENSE), or
- **Commercial License** from Narrowband Games LLC: see [LICENSE-COMMERCIAL.md](LICENSE-COMMERCIAL.md) (`pete@narrowbandgames.com`).

Third-party notices are in [NOTICE](NOTICE) and [PROVENANCE.md](PROVENANCE.md).
