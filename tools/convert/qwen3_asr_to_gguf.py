#!/usr/bin/env python3
"""Convert Qwen/Qwen3-ASR-0.6B or Qwen/Qwen3-ASR-1.7B Hugging Face checkpoint
into a single self-contained GGUF for voxasr (general.architecture = qwen3_asr).

Usage:
    python3 tools/convert/qwen3_asr_to_gguf.py \
        --model-dir /path/to/Qwen3-ASR-0.6B \
        --out /path/to/qwen3-asr-0.6b-q8_0.gguf \
        --type q8_0
"""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import gguf
import numpy as np


def mel_filterbank_slaney(sr: int = 16000, n_fft: int = 400, n_mels: int = 128) -> np.ndarray:
    """Compute the exact Slaney-normalized Whisper mel filterbank (n_mels, n_fft//2+1)."""
    n_freqs = n_fft // 2 + 1
    f_min = 0.0
    f_max = sr / 2.0

    # Slaney mel scale (matches librosa / transformers WhisperFeatureExtractor)
    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = np.log(6.4) / 27.0

    def hz_to_mel(freq: float) -> float:
        if freq >= min_log_hz:
            return float(min_log_mel + np.log(freq / min_log_hz) / logstep)
        return float(freq / f_sp)

    def mel_to_hz(mels: np.ndarray) -> np.ndarray:
        hz = mels * f_sp
        mask = mels >= min_log_mel
        hz[mask] = min_log_hz * np.exp(logstep * (mels[mask] - min_log_mel))
        return hz

    mel_min = hz_to_mel(f_min)
    mel_max = hz_to_mel(f_max)
    mel_pts = np.linspace(mel_min, mel_max, n_mels + 2, dtype=np.float64)
    hz_pts = mel_to_hz(mel_pts)
    fft_freqs = np.linspace(0.0, sr / 2.0, n_freqs, dtype=np.float64)

    fdiff = np.diff(hz_pts)
    ramps = hz_pts[:, None] - fft_freqs[None, :]
    weights = np.zeros((n_mels, n_freqs), dtype=np.float64)
    for i in range(n_mels):
        lower = -ramps[i] / fdiff[i]
        upper = ramps[i + 2] / fdiff[i + 1]
        weights[i] = np.maximum(0.0, np.minimum(lower, upper))

    # Slaney area normalization
    enorm = 2.0 / (hz_pts[2 : n_mels + 2] - hz_pts[:n_mels])
    weights *= enorm[:, None]
    return np.ascontiguousarray(weights, dtype=np.float32)


class SafetensorsReader:
    """Minimal pure-Python reader for single or sharded .safetensors files."""

    def __init__(self, model_dir: Path) -> None:
        self.model_dir = model_dir
        self.index: dict[str, tuple[Path, int, int, int, list[int], str]] = {}

        index_path = model_dir / "model.safetensors.index.json"
        if index_path.exists():
            with open(index_path, "r", encoding="utf-8") as f:
                weight_map = json.load(f)["weight_map"]
            shard_files = sorted({model_dir / fname for fname in weight_map.values()})
        else:
            single = model_dir / "model.safetensors"
            if not single.exists():
                raise FileNotFoundError(f"neither model.safetensors nor index found in {model_dir}")
            shard_files = [single]

        for path in shard_files:
            with open(path, "rb") as f:
                hdr_len = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(hdr_len))
            data_start = 8 + hdr_len
            for name, info in hdr.items():
                if name == "__metadata__":
                    continue
                s, e = info["data_offsets"]
                self.index[name] = (path, data_start, s, e, info["shape"], info["dtype"])

    def has(self, name: str) -> bool:
        return name in self.index

    def load_f32(self, name: str) -> np.ndarray:
        path, data_start, s, e, shape, dtype = self.index[name]
        with open(path, "rb") as f:
            f.seek(data_start + s)
            raw = f.read(e - s)
        if dtype == "BF16":
            u16 = np.frombuffer(raw, dtype=np.uint16)
            arr = (u16.astype(np.uint32) << 16).view(np.float32)
        elif dtype == "F16":
            arr = np.frombuffer(raw, dtype=np.float16).astype(np.float32)
        elif dtype == "F32":
            arr = np.frombuffer(raw, dtype=np.float32).copy()
        else:
            raise ValueError(f"unsupported safetensors dtype {dtype} for {name}")
        return np.ascontiguousarray(arr.reshape(shape), dtype=np.float32)


def quantize_q8_0(w: np.ndarray) -> np.ndarray:
    """GGML Q8_0 quantization: blocks of 32 values -> (f16 scale, 32 x int8)."""
    w = np.ascontiguousarray(w, dtype=np.float32)
    assert w.ndim == 2 and w.shape[1] % 32 == 0, f"bad shape for Q8_0: {w.shape}"
    rows, cols = w.shape
    blocks = w.reshape(rows, cols // 32, 32)
    amax = np.max(np.abs(blocks), axis=-1, keepdims=True)
    d = amax / 127.0
    inv_d = np.where(d != 0.0, 1.0 / d, 0.0)
    qs = np.clip(np.rint(blocks * inv_d), -127, 127).astype(np.int8)
    d_f16 = d.astype(np.float16).view(np.uint8)
    q_u8 = qs.view(np.uint8)
    packed = np.concatenate([d_f16, q_u8], axis=-1)
    return np.ascontiguousarray(packed.reshape(rows, -1))


def add_matrix(writer: gguf.GGUFWriter, name: str, arr: np.ndarray, qtype: str) -> None:
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    if qtype == "q8_0":
        if arr.shape[1] % 32 != 0:
            writer.add_tensor(name, arr.astype(np.float16))
        else:
            writer.add_tensor(name, quantize_q8_0(arr), raw_dtype=gguf.GGMLQuantizationType.Q8_0)
    elif qtype == "f16":
        writer.add_tensor(name, arr.astype(np.float16))
    elif qtype == "f32":
        writer.add_tensor(name, arr)
    else:
        raise ValueError(f"unsupported quant type: {qtype}")


def add_f32(writer: gguf.GGUFWriter, name: str, arr: np.ndarray) -> None:
    writer.add_tensor(name, np.ascontiguousarray(arr, dtype=np.float32))


def load_tokens(model_dir: Path, vocab_size: int) -> tuple[list[str], dict[str, int]]:
    """Build the full vocab_size token table from vocab.json + tokenizer_config.json (or tokenizer.json)."""
    tokens = [""] * vocab_size
    tok2id: dict[str, int] = {}

    tok_json = model_dir / "tokenizer.json"
    if tok_json.exists():
        with open(tok_json, "r", encoding="utf-8") as f:
            tj = json.load(f)
        for tok, idx in tj["model"]["vocab"].items():
            if 0 <= idx < vocab_size:
                tokens[idx] = tok
                tok2id[tok] = idx
        for entry in tj.get("added_tokens", []):
            idx = int(entry["id"])
            content = entry["content"]
            if 0 <= idx < vocab_size:
                tokens[idx] = content
                tok2id[content] = idx
    else:
        with open(model_dir / "vocab.json", "r", encoding="utf-8") as f:
            vocab = json.load(f)
        for tok, idx in vocab.items():
            if 0 <= idx < vocab_size:
                tokens[idx] = tok
                tok2id[tok] = idx
        tc_path = model_dir / "tokenizer_config.json"
        if tc_path.exists():
            with open(tc_path, "r", encoding="utf-8") as f:
                tc = json.load(f)
            for idx_str, entry in tc.get("added_tokens_decoder", {}).items():
                idx = int(idx_str)
                content = entry["content"]
                if 0 <= idx < vocab_size:
                    tokens[idx] = content
                    tok2id[content] = idx

    return tokens, tok2id


def reorder_conv2d_weight(w: np.ndarray, pad_to_8: bool = False) -> np.ndarray:
    """Reorder PyTorch Conv2d [C_out, C_in, K_f=3, K_t=3] to voxasr unfold2d layout:
    [C_out, (kt * 3 + kf) * C_in + ch], optionally zero-padding cols to a multiple of 8."""
    c_out, c_in, kf, kt = w.shape
    assert kf == 3 and kt == 3, f"expected 3x3 conv, got {w.shape}"
    # Transpose (c_out, c_in, kf, kt) -> (c_out, kt, kf, c_in) -> (c_out, 9 * c_in)
    reordered = np.transpose(w, (0, 3, 2, 1)).reshape(c_out, 9 * c_in)
    if pad_to_8:
        inner = 9 * c_in
        row_w = ((inner + 7) // 8) * 8
        if row_w > inner:
            padded = np.zeros((c_out, row_w), dtype=np.float32)
            padded[:, :inner] = reordered
            return np.ascontiguousarray(padded)
    return np.ascontiguousarray(reordered)


def convert(model_dir: Path, out_path: Path, qtype: str) -> None:
    with open(model_dir / "config.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)

    thinker = cfg["thinker_config"]
    acfg = thinker["audio_config"]
    tcfg = thinker["text_config"]

    n_mels = int(acfg.get("num_mel_bins", 128))
    enc_d = int(acfg["d_model"])
    enc_layers = int(acfg["encoder_layers"])
    enc_heads = int(acfg["encoder_attention_heads"])
    enc_ffn = int(acfg["encoder_ffn_dim"])
    ds_hidden = int(acfg["downsample_hidden_size"])
    enc_out_dim = int(acfg["output_dim"])
    n_window = int(acfg.get("n_window", 50))
    n_window_infer = int(acfg.get("n_window_infer", 800))
    max_source_pos = int(acfg.get("max_source_positions", 1500))

    dec_d = int(tcfg["hidden_size"])
    dec_ffn = int(tcfg["intermediate_size"])
    dec_layers = int(tcfg["num_hidden_layers"])
    dec_heads = int(tcfg["num_attention_heads"])
    dec_kv_heads = int(tcfg["num_key_value_heads"])
    dec_head_dim = int(tcfg.get("head_dim", dec_d // dec_heads))
    dec_rms_eps = float(tcfg.get("rms_norm_eps", 1e-6))
    dec_rope_theta = float(tcfg.get("rope_theta", 1000000.0))
    vocab_size = int(tcfg["vocab_size"])

    tokens, tok2id = load_tokens(model_dir, vocab_size)

    def req_tok(name: str) -> int:
        if name not in tok2id:
            raise KeyError(f"missing required token {name!r} in tokenizer")
        return tok2id[name]

    im_start = req_tok("<|im_start|>")
    im_end = req_tok("<|im_end|>")
    endoftext = req_tok("<|endoftext|>")
    audio_start = int(thinker.get("audio_start_token_id", req_tok("<|audio_start|>")))
    audio_end = int(thinker.get("audio_end_token_id", req_tok("<|audio_end|>")))
    asr_text = req_tok("<asr_text>")
    nl = req_tok("\u010a")  # GPT-2 byte-level BPE for '\n'
    sys_tok = req_tok("system")
    usr_tok = req_tok("user")
    asst_tok = req_tok("assistant")

    prefix_ids = [im_start, sys_tok, nl, im_end, nl, im_start, usr_tok, nl, audio_start]
    suffix_ids = [audio_end, im_end, nl, im_start, asst_tok, nl]
    eos_ids = [im_end, endoftext]

    reader = SafetensorsReader(model_dir)

    embed_w = reader.load_f32("thinker.model.embed_tokens.weight")
    tied = bool(tcfg.get("tie_word_embeddings", True))
    lm_head_w = None
    if reader.has("thinker.lm_head.weight"):
        cand = reader.load_f32("thinker.lm_head.weight")
        if not np.array_equal(embed_w, cand):
            tied = False
            lm_head_w = cand
        else:
            tied = True

    writer = gguf.GGUFWriter(str(out_path), arch="qwen3_asr")
    writer.add_name(model_dir.name)

    # Audio frontend metadata
    writer.add_uint32("qwen3_asr.audio.sample_rate", 16000)
    writer.add_uint32("qwen3_asr.audio.n_fft", 400)
    writer.add_uint32("qwen3_asr.audio.hop_length", 160)
    writer.add_uint32("qwen3_asr.audio.num_mel_bins", n_mels)

    # Audio encoder metadata
    writer.add_uint32("qwen3_asr.encoder.d_model", enc_d)
    writer.add_uint32("qwen3_asr.encoder.n_layers", enc_layers)
    writer.add_uint32("qwen3_asr.encoder.n_heads", enc_heads)
    writer.add_uint32("qwen3_asr.encoder.d_ff", enc_ffn)
    writer.add_uint32("qwen3_asr.encoder.downsample_hidden_size", ds_hidden)
    writer.add_uint32("qwen3_asr.encoder.output_dim", enc_out_dim)
    writer.add_uint32("qwen3_asr.encoder.n_window", n_window)
    writer.add_uint32("qwen3_asr.encoder.n_window_infer", n_window_infer)
    writer.add_uint32("qwen3_asr.encoder.max_source_positions", max_source_pos)
    writer.add_float32("qwen3_asr.encoder.layer_norm_eps", 1e-5)

    # Decoder metadata
    writer.add_uint32("qwen3_asr.decoder.hidden_size", dec_d)
    writer.add_uint32("qwen3_asr.decoder.intermediate_size", dec_ffn)
    writer.add_uint32("qwen3_asr.decoder.n_layers", dec_layers)
    writer.add_uint32("qwen3_asr.decoder.n_heads", dec_heads)
    writer.add_uint32("qwen3_asr.decoder.n_kv_heads", dec_kv_heads)
    writer.add_uint32("qwen3_asr.decoder.head_dim", dec_head_dim)
    writer.add_float32("qwen3_asr.decoder.rms_norm_eps", dec_rms_eps)
    writer.add_float64("qwen3_asr.decoder.rope_theta", dec_rope_theta)
    writer.add_uint32("qwen3_asr.decoder.vocab_size", vocab_size)
    writer.add_bool("qwen3_asr.decoder.tied_embeddings", tied)

    # Prompt & special token metadata
    writer.add_array("qwen3_asr.prompt.prefix_ids", prefix_ids)
    writer.add_array("qwen3_asr.prompt.suffix_ids", suffix_ids)
    writer.add_array("qwen3_asr.prompt.eos_ids", eos_ids)
    writer.add_uint32("qwen3_asr.prompt.asr_text_id", asr_text)
    writer.add_token_list(tokens)

    # Mel filterbank
    mel_fb = mel_filterbank_slaney(16000, 400, n_mels)
    add_f32(writer, "frontend.mel_filterbank", mel_fb)

    # Audio encoder Conv2d stem
    ap = "thinker.audio_tower"
    c1 = reorder_conv2d_weight(reader.load_f32(f"{ap}.conv2d1.weight"), pad_to_8=True)
    add_f32(writer, "enc.conv1.weight", c1)
    add_f32(writer, "enc.conv1.bias", reader.load_f32(f"{ap}.conv2d1.bias"))

    c2 = reorder_conv2d_weight(reader.load_f32(f"{ap}.conv2d2.weight"), pad_to_8=True)
    add_matrix(writer, "enc.conv2.weight", c2, qtype)
    add_f32(writer, "enc.conv2.bias", reader.load_f32(f"{ap}.conv2d2.bias"))

    c3 = reorder_conv2d_weight(reader.load_f32(f"{ap}.conv2d3.weight"), pad_to_8=True)
    add_matrix(writer, "enc.conv3.weight", c3, qtype)
    add_f32(writer, "enc.conv3.bias", reader.load_f32(f"{ap}.conv2d3.bias"))

    # conv_out: PyTorch expects flattened (c, f) per time step; unfold2d outputs [t][f][c].
    # Permute input columns from (c, f) to (f, c).
    f3 = (((n_mels + 1) // 2 + 1) // 2 + 1) // 2
    conv_out = reader.load_f32(f"{ap}.conv_out.weight")
    assert conv_out.shape == (enc_d, ds_hidden * f3), f"bad conv_out shape: {conv_out.shape}"
    conv_out_fc = np.transpose(conv_out.reshape(enc_d, ds_hidden, f3), (0, 2, 1)).reshape(enc_d, f3 * ds_hidden)
    add_matrix(writer, "enc.conv_out.weight", conv_out_fc, qtype)

    # Audio encoder Transformer layers
    for i in range(enc_layers):
        lp = f"{ap}.layers.{i}"
        add_f32(writer, f"enc.blk.{i}.attn_ln.weight", reader.load_f32(f"{lp}.self_attn_layer_norm.weight"))
        add_f32(writer, f"enc.blk.{i}.attn_ln.bias", reader.load_f32(f"{lp}.self_attn_layer_norm.bias"))

        q_w = reader.load_f32(f"{lp}.self_attn.q_proj.weight")
        k_w = reader.load_f32(f"{lp}.self_attn.k_proj.weight")
        v_w = reader.load_f32(f"{lp}.self_attn.v_proj.weight")
        add_matrix(writer, f"enc.blk.{i}.attn_qkv.weight", np.concatenate([q_w, k_w, v_w], axis=0), qtype)

        q_b = reader.load_f32(f"{lp}.self_attn.q_proj.bias")
        k_b = reader.load_f32(f"{lp}.self_attn.k_proj.bias")
        v_b = reader.load_f32(f"{lp}.self_attn.v_proj.bias")
        add_f32(writer, f"enc.blk.{i}.attn_qkv.bias", np.concatenate([q_b, k_b, v_b], axis=0))

        add_matrix(writer, f"enc.blk.{i}.attn_out.weight", reader.load_f32(f"{lp}.self_attn.out_proj.weight"), qtype)
        add_f32(writer, f"enc.blk.{i}.attn_out.bias", reader.load_f32(f"{lp}.self_attn.out_proj.bias"))

        add_f32(writer, f"enc.blk.{i}.ffn_ln.weight", reader.load_f32(f"{lp}.final_layer_norm.weight"))
        add_f32(writer, f"enc.blk.{i}.ffn_ln.bias", reader.load_f32(f"{lp}.final_layer_norm.bias"))
        add_matrix(writer, f"enc.blk.{i}.ffn_fc1.weight", reader.load_f32(f"{lp}.fc1.weight"), qtype)
        add_f32(writer, f"enc.blk.{i}.ffn_fc1.bias", reader.load_f32(f"{lp}.fc1.bias"))
        add_matrix(writer, f"enc.blk.{i}.ffn_fc2.weight", reader.load_f32(f"{lp}.fc2.weight"), qtype)
        add_f32(writer, f"enc.blk.{i}.ffn_fc2.bias", reader.load_f32(f"{lp}.fc2.bias"))

    # Audio encoder post-norm & projector
    add_f32(writer, "enc.ln_post.weight", reader.load_f32(f"{ap}.ln_post.weight"))
    add_f32(writer, "enc.ln_post.bias", reader.load_f32(f"{ap}.ln_post.bias"))
    add_matrix(writer, "enc.proj1.weight", reader.load_f32(f"{ap}.proj1.weight"), qtype)
    add_f32(writer, "enc.proj1.bias", reader.load_f32(f"{ap}.proj1.bias"))
    add_matrix(writer, "enc.proj2.weight", reader.load_f32(f"{ap}.proj2.weight"), qtype)
    add_f32(writer, "enc.proj2.bias", reader.load_f32(f"{ap}.proj2.bias"))

    # Qwen3 LLM decoder
    add_matrix(writer, "dec.embed.weight", embed_w, qtype)
    if not tied and lm_head_w is not None:
        add_matrix(writer, "dec.lm_head.weight", lm_head_w, qtype)
    add_f32(writer, "dec.norm.weight", reader.load_f32("thinker.model.norm.weight"))

    for i in range(dec_layers):
        lp = f"thinker.model.layers.{i}"
        add_f32(writer, f"dec.blk.{i}.attn_norm.weight", reader.load_f32(f"{lp}.input_layernorm.weight"))
        add_matrix(writer, f"dec.blk.{i}.attn_q.weight", reader.load_f32(f"{lp}.self_attn.q_proj.weight"), qtype)
        add_matrix(writer, f"dec.blk.{i}.attn_k.weight", reader.load_f32(f"{lp}.self_attn.k_proj.weight"), qtype)
        add_matrix(writer, f"dec.blk.{i}.attn_v.weight", reader.load_f32(f"{lp}.self_attn.v_proj.weight"), qtype)
        add_matrix(writer, f"dec.blk.{i}.attn_o.weight", reader.load_f32(f"{lp}.self_attn.o_proj.weight"), qtype)
        add_f32(writer, f"dec.blk.{i}.attn_q_norm.weight", reader.load_f32(f"{lp}.self_attn.q_norm.weight"))
        add_f32(writer, f"dec.blk.{i}.attn_k_norm.weight", reader.load_f32(f"{lp}.self_attn.k_norm.weight"))
        add_f32(writer, f"dec.blk.{i}.ffn_norm.weight", reader.load_f32(f"{lp}.post_attention_layernorm.weight"))

        gate_w = reader.load_f32(f"{lp}.mlp.gate_proj.weight")
        up_w = reader.load_f32(f"{lp}.mlp.up_proj.weight")
        add_matrix(writer, f"dec.blk.{i}.ffn_gate_up.weight", np.concatenate([gate_w, up_w], axis=0), qtype)
        add_matrix(writer, f"dec.blk.{i}.ffn_down.weight", reader.load_f32(f"{lp}.mlp.down_proj.weight"), qtype)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert Qwen3-ASR safetensors checkpoint to voxasr GGUF")
    ap.add_argument("--model-dir", type=Path, required=True, help="Directory with config.json, model.safetensors, vocab.json")
    ap.add_argument("--out", type=Path, required=True, help="Output GGUF path")
    ap.add_argument("--type", dest="qtype", default="q8_0", choices=("q8_0", "f16", "f32"), help="Matrix quantization type")
    args = ap.parse_args()
    convert(args.model_dir, args.out, args.qtype)
    size_mb = args.out.stat().st_size / (1024 * 1024)
    print(f"Wrote {args.out} ({size_mb:.1f} MiB, type={args.qtype})")


if __name__ == "__main__":
    main()
