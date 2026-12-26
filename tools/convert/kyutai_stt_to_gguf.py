#!/usr/bin/env python3
"""Convert Kyutai STT (kyutai/stt-1b-en_fr) checkpoints (Mimi neural audio codec
encoder + delayed-streams Transformer LM + SentencePiece tokenizer) into a single
self-contained GGUF for voxasr.

Usage:
    python3 tools/convert/kyutai_stt_to_gguf.py \
        --model-dir /tmp/kyutai-stt \
        --out /tmp/kyutai-stt/kyutai-stt-1b-q8_0.gguf \
        --type q8_0
"""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import gguf
import numpy as np
import sentencepiece as spm


def load_safetensors(path: Path, prefix_filter: tuple[str, ...] | None = None) -> dict[str, np.ndarray]:
    """Minimal safetensors reader supporting F32, F16, and BF16 without requiring the safetensors package."""
    tensors: dict[str, np.ndarray] = {}
    with open(path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len))
        base = 8 + hdr_len
        for name, meta in hdr.items():
            if name == "__metadata__":
                continue
            if prefix_filter is not None and not name.startswith(prefix_filter):
                continue
            dtype = meta["dtype"]
            shape = meta["shape"]
            start, end = meta["data_offsets"]
            f.seek(base + start)
            raw = f.read(end - start)
            if dtype == "F32":
                arr = np.frombuffer(raw, dtype=np.float32).reshape(shape).copy()
            elif dtype == "F16":
                arr = np.frombuffer(raw, dtype=np.float16).astype(np.float32).reshape(shape)
            elif dtype == "BF16":
                u16 = np.frombuffer(raw, dtype=np.uint16).astype(np.uint32)
                arr = (u16 << 16).view(np.float32).reshape(shape)
            else:
                raise ValueError(f"unsupported safetensors dtype {dtype} for {name}")
            tensors[name] = arr
    return tensors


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
    assert arr.ndim == 2, f"{name}: expected 2D matrix, got {arr.shape}"
    if qtype == "q8_0" and arr.shape[1] % 32 == 0:
        q = quantize_q8_0(arr)
        writer.add_tensor(name, q, raw_dtype=gguf.GGMLQuantizationType.Q8_0)
    elif qtype == "f16" or (qtype == "q8_0" and arr.shape[1] % 32 != 0):
        writer.add_tensor(name, arr.astype(np.float16))
    elif qtype == "f32":
        writer.add_tensor(name, arr)
    else:
        raise ValueError(f"unsupported quant type: {qtype}")


def add_f32(writer: gguf.GGUFWriter, name: str, arr: np.ndarray) -> None:
    writer.add_tensor(name, np.ascontiguousarray(arr, dtype=np.float32))


def conv1d_to_mat(w: np.ndarray) -> np.ndarray:
    """Convert PyTorch Conv1d weight [out_c, in_c, k] -> [out_c, k * in_c]
    matching voxasr Ops::unfold1d column layout (q * in_c + ch)."""
    assert w.ndim == 3, f"expected 3D conv weight, got {w.shape}"
    out_c, in_c, k = w.shape
    return np.ascontiguousarray(w.transpose(0, 2, 1).reshape(out_c, k * in_c), dtype=np.float32)


def convert(model_dir: Path, out_path: Path, qtype: str) -> None:
    cfg_path = model_dir / "config.json"
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    mimi_name = cfg.get("mimi_name", "mimi-pytorch-e351c8d8@125.safetensors")
    tok_name = cfg.get("tokenizer_name", "tokenizer_en_fr_audio_8000.model")
    mimi_path = model_dir / mimi_name
    lm_path = model_dir / "model.safetensors"
    tok_path = model_dir / tok_name

    print(f"Loading Mimi encoder from {mimi_path}...")
    mimi = load_safetensors(
        mimi_path,
        prefix_filter=("encoder.", "encoder_transformer.", "downsample.", "quantizer."),
    )
    print(f"Loading STT LM from {lm_path}...")
    lm = load_safetensors(lm_path)

    sp = spm.SentencePieceProcessor()
    sp.load(str(tok_path))
    vocab_size = sp.get_piece_size()
    tokens = [sp.id_to_piece(i) for i in range(vocab_size)]

    dim = int(cfg["dim"])
    n_layers = int(cfg["num_layers"])
    n_heads = int(cfg["num_heads"])
    n_q = int(cfg["n_q"])
    audio_card = int(cfg["card"])
    text_card = int(cfg["text_card"])
    assert vocab_size == text_card, f"vocab mismatch: {vocab_size} vs {text_card}"
    d_ff = int(lm["transformer.layers.0.gating.linear_out.weight"].shape[1])
    context = int(cfg.get("context", 750))
    rope_theta = float(cfg.get("max_period", 100000.0))
    text_pad_id = int(cfg.get("existing_text_padding_id", 3))
    stt_cfg = cfg.get("stt_config", {})
    audio_delay_s = float(stt_cfg.get("audio_delay_seconds", 0.5))
    silence_prefix_s = float(stt_cfg.get("audio_silence_prefix_seconds", 0.0))

    writer = gguf.GGUFWriter(str(out_path), arch="kyutai_stt")
    writer.add_name(model_dir.name)
    writer.add_string("voxasr.role", "asr")

    # Audio & Mimi encoder hyperparameters
    writer.add_uint32("kyutai_stt.sample_rate", 24000)
    writer.add_uint32("kyutai_stt.frame_size", 1920)
    writer.add_float32("kyutai_stt.frame_rate", 12.5)
    writer.add_uint32("kyutai_stt.mimi.dim", 512)
    writer.add_uint32("kyutai_stt.mimi.n_layers", 8)
    writer.add_uint32("kyutai_stt.mimi.n_heads", 8)
    writer.add_uint32("kyutai_stt.mimi.d_ff", 2048)
    writer.add_uint32("kyutai_stt.mimi.context", 250)
    writer.add_float32("kyutai_stt.mimi.rope_theta", 10000.0)
    writer.add_uint32("kyutai_stt.mimi.n_q", n_q)
    writer.add_uint32("kyutai_stt.mimi.rvq_dim", 256)
    writer.add_uint32("kyutai_stt.mimi.codebook_size", audio_card)

    # LM hyperparameters
    writer.add_uint32("kyutai_stt.lm.dim", dim)
    writer.add_uint32("kyutai_stt.lm.n_layers", n_layers)
    writer.add_uint32("kyutai_stt.lm.n_heads", n_heads)
    writer.add_uint32("kyutai_stt.lm.d_ff", d_ff)
    writer.add_uint32("kyutai_stt.lm.context", context)
    writer.add_float32("kyutai_stt.lm.rope_theta", rope_theta)
    writer.add_float32("kyutai_stt.lm.rms_eps", 1e-8)
    writer.add_uint32("kyutai_stt.lm.text_card", text_card)
    writer.add_uint32("kyutai_stt.lm.audio_card", audio_card)
    writer.add_uint32("kyutai_stt.lm.text_padding_id", text_pad_id)
    writer.add_uint32("kyutai_stt.lm.end_of_padding_id", 0)
    writer.add_float32("kyutai_stt.audio_delay_seconds", audio_delay_s)
    writer.add_float32("kyutai_stt.audio_silence_prefix_seconds", silence_prefix_s)

    writer.add_token_list(tokens)

    # --- Mimi SEANet causal conv encoder ---
    # conv0 has in_c * k = 1 * 7 = 7 (not a multiple of 32); keep in F32.
    add_f32(writer, "mimi.seanet.conv0.weight", conv1d_to_mat(mimi["encoder.model.0.conv.conv.weight"]))
    add_f32(writer, "mimi.seanet.conv0.bias", mimi["encoder.model.0.conv.conv.bias"])

    stages = [(0, 1, 3), (1, 4, 6), (2, 7, 9), (3, 10, 12)]
    for s, res_i, down_i in stages:
        add_matrix(writer, f"mimi.seanet.s{s}.res1.weight", conv1d_to_mat(mimi[f"encoder.model.{res_i}.block.1.conv.conv.weight"]), qtype)
        add_f32(writer, f"mimi.seanet.s{s}.res1.bias", mimi[f"encoder.model.{res_i}.block.1.conv.conv.bias"])
        add_matrix(writer, f"mimi.seanet.s{s}.res2.weight", conv1d_to_mat(mimi[f"encoder.model.{res_i}.block.3.conv.conv.weight"]), qtype)
        add_f32(writer, f"mimi.seanet.s{s}.res2.bias", mimi[f"encoder.model.{res_i}.block.3.conv.conv.bias"])
        add_matrix(writer, f"mimi.seanet.s{s}.down.weight", conv1d_to_mat(mimi[f"encoder.model.{down_i}.conv.conv.weight"]), qtype)
        add_f32(writer, f"mimi.seanet.s{s}.down.bias", mimi[f"encoder.model.{down_i}.conv.conv.bias"])

    add_matrix(writer, "mimi.seanet.conv_last.weight", conv1d_to_mat(mimi["encoder.model.14.conv.conv.weight"]), qtype)
    add_f32(writer, "mimi.seanet.conv_last.bias", mimi["encoder.model.14.conv.conv.bias"])

    # --- Mimi 8-layer Encoder Transformer (with LayerScale folded into out_proj & linear2) ---
    for li in range(8):
        p = f"encoder_transformer.transformer.layers.{li}"
        ls1 = mimi[f"{p}.layer_scale_1.scale"][:, None]
        ls2 = mimi[f"{p}.layer_scale_2.scale"][:, None]
        add_f32(writer, f"mimi.enc.{li}.norm1.weight", mimi[f"{p}.norm1.weight"])
        add_f32(writer, f"mimi.enc.{li}.norm1.bias", mimi[f"{p}.norm1.bias"])
        add_matrix(writer, f"mimi.enc.{li}.attn_qkv.weight", mimi[f"{p}.self_attn.in_proj_weight"], qtype)
        add_matrix(writer, f"mimi.enc.{li}.attn_out.weight", mimi[f"{p}.self_attn.out_proj.weight"] * ls1, qtype)
        add_f32(writer, f"mimi.enc.{li}.norm2.weight", mimi[f"{p}.norm2.weight"])
        add_f32(writer, f"mimi.enc.{li}.norm2.bias", mimi[f"{p}.norm2.bias"])
        add_matrix(writer, f"mimi.enc.{li}.ffn_up.weight", mimi[f"{p}.linear1.weight"], qtype)
        add_matrix(writer, f"mimi.enc.{li}.ffn_down.weight", mimi[f"{p}.linear2.weight"] * ls2, qtype)

    # --- Mimi 25 Hz -> 12.5 Hz Downsample ---
    add_matrix(writer, "mimi.downsample.weight", conv1d_to_mat(mimi["downsample.conv.conv.conv.weight"]), qtype)

    # --- Mimi Split RVQ (1 semantic + 31 acoustic codebooks) ---
    add_matrix(writer, "mimi.rvq_first.in_proj.weight", mimi["quantizer.rvq_first.input_proj.weight"].squeeze(-1), qtype)
    add_matrix(writer, "mimi.rvq_rest.in_proj.weight", mimi["quantizer.rvq_rest.input_proj.weight"].squeeze(-1), qtype)

    for q in range(n_q):
        if q == 0:
            es = mimi["quantizer.rvq_first.vq.layers.0._codebook.embedding_sum"]
            cu = mimi["quantizer.rvq_first.vq.layers.0._codebook.cluster_usage"]
        else:
            es = mimi[f"quantizer.rvq_rest.vq.layers.{q - 1}._codebook.embedding_sum"]
            cu = mimi[f"quantizer.rvq_rest.vq.layers.{q - 1}._codebook.cluster_usage"]
        cb = (es / np.maximum(cu, 1e-5)[:, None]).astype(np.float32)
        bias = (-0.5 * np.sum(cb * cb, axis=-1)).astype(np.float32)
        add_matrix(writer, f"mimi.rvq.{q}.codebook", cb, qtype)
        add_f32(writer, f"mimi.rvq.{q}.bias", bias)

    # --- STT LM Embeddings ---
    add_matrix(writer, "lm.text_emb.weight", lm["text_emb.weight"], qtype)
    for q in range(n_q):
        add_matrix(writer, f"lm.emb.{q}.weight", lm[f"emb.{q}.weight"], qtype)

    # --- STT LM Transformer Layers ---
    for li in range(n_layers):
        p = f"transformer.layers.{li}"
        add_f32(writer, f"lm.blk.{li}.norm1.weight", lm[f"{p}.norm1.alpha"].reshape(-1))
        add_matrix(writer, f"lm.blk.{li}.attn_qkv.weight", lm[f"{p}.self_attn.in_proj_weight"], qtype)
        add_matrix(writer, f"lm.blk.{li}.attn_out.weight", lm[f"{p}.self_attn.out_proj.weight"], qtype)
        add_f32(writer, f"lm.blk.{li}.norm2.weight", lm[f"{p}.norm2.alpha"].reshape(-1))
        add_matrix(writer, f"lm.blk.{li}.ffn_in.weight", lm[f"{p}.gating.linear_in.weight"], qtype)
        add_matrix(writer, f"lm.blk.{li}.ffn_out.weight", lm[f"{p}.gating.linear_out.weight"], qtype)

    # --- STT LM Output Head ---
    add_f32(writer, "lm.out_norm.weight", lm["out_norm.alpha"].reshape(-1))
    add_matrix(writer, "lm.text_linear.weight", lm["text_linear.weight"], qtype)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"Wrote {out_path} ({size_mb:.1f} MB, quant={qtype}, layers={n_layers}, n_q={n_q}, vocab={vocab_size})")


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert Kyutai STT (Mimi + LM) to GGUF for voxasr")
    ap.add_argument("--model-dir", type=Path, required=True, help="Directory with config.json, model.safetensors, mimi*.safetensors, tokenizer*.model")
    ap.add_argument("--out", type=Path, required=True, help="Output GGUF path")
    ap.add_argument("--type", dest="qtype", choices=["q8_0", "f16", "f32"], default="q8_0")
    args = ap.parse_args()
    convert(args.model_dir, args.out, args.qtype)


if __name__ == "__main__":
    main()
