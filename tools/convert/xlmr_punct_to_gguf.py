#!/usr/bin/env python3
"""Convert 1-800-BAD-CODE/xlm-roberta_punctuation_fullstop_truecase ONNX +
tokenizer.json into a single self-contained GGUF for voxasr.

Usage:
    python3 tools/convert/xlmr_punct_to_gguf.py \
        --onnx /path/to/model.onnx \
        --tokenizer /path/to/tokenizer.json \
        --out /path/to/xlmr-punct-q8_0.gguf \
        --type q8_0
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import gguf
import numpy as np
import onnx
from onnx import numpy_helper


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
    d_f16 = d.astype(np.float16).view(np.uint8)  # (rows, nb, 2)
    q_u8 = qs.view(np.uint8)  # (rows, nb, 32)
    packed = np.concatenate([d_f16, q_u8], axis=-1)  # (rows, nb, 34)
    return np.ascontiguousarray(packed.reshape(rows, -1))


def add_matrix(writer: gguf.GGUFWriter, name: str, arr: np.ndarray, qtype: str) -> None:
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    if qtype == "q8_0":
        q = quantize_q8_0(arr)
        writer.add_tensor(
            name,
            q,
            raw_dtype=gguf.GGMLQuantizationType.Q8_0,
        )
    elif qtype == "f16":
        writer.add_tensor(name, arr.astype(np.float16))
    elif qtype == "f32":
        writer.add_tensor(name, arr)
    else:
        raise ValueError(f"unsupported quant type: {qtype}")


def add_f32(writer: gguf.GGUFWriter, name: str, arr: np.ndarray) -> None:
    writer.add_tensor(name, np.ascontiguousarray(arr, dtype=np.float32))


def map_matmul_weights(model: onnx.ModelProto, inits: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Map anonymous onnx::MatMul_* initializers to logical weight names."""
    mapped: dict[str, np.ndarray] = {}
    layer_re = re.compile(
        r"/bert_model/encoder/layer\.(\d+)/(attention/self/(query|key|value)|attention/output/dense|intermediate/dense|output/dense)/MatMul_output_0$"
    )
    head_re = re.compile(
        r"/_decoder/_(punct_head_post|punct_head_pre|seg_head|cap_head)/_linears\.(\d+)/MatMul_output_0$"
    )
    for node in model.graph.node:
        if node.op_type != "MatMul" or len(node.input) < 2:
            continue
        w_name = node.input[1]
        if w_name not in inits:
            continue
        out_name = node.output[0]
        # ONNX MatMul computes x @ W where W is (in, out); transpose to (out, in).
        w_t = np.ascontiguousarray(inits[w_name].T, dtype=np.float32)

        m = layer_re.match(out_name)
        if m:
            layer_idx = int(m.group(1))
            part = m.group(2)
            mapped[f"layer.{layer_idx}.{part}"] = w_t
            continue

        m = head_re.match(out_name)
        if m:
            head_kind = m.group(1)
            linear_idx = int(m.group(2))
            mapped[f"head.{head_kind}.{linear_idx}"] = w_t
            continue

    return mapped


def convert(onnx_path: Path, tokenizer_path: Path, out_path: Path, qtype: str) -> None:
    model = onnx.load(str(onnx_path))
    inits = {t.name: numpy_helper.to_array(t) for t in model.graph.initializer}
    matmuls = map_matmul_weights(model, inits)

    with open(tokenizer_path, "r", encoding="utf-8") as f:
        tok = json.load(f)

    vocab_entries = tok["model"]["vocab"]
    tokens = [entry[0] for entry in vocab_entries]
    scores = [float(entry[1]) for entry in vocab_entries]
    unk_id = int(tok["model"].get("unk_id", 3))

    word_emb = inits["bert_model.embeddings.word_embeddings.weight"].astype(np.float32)
    pos_emb = inits["bert_model.embeddings.position_embeddings.weight"].astype(np.float32)
    tok_type_emb = inits["bert_model.embeddings.token_type_embeddings.weight"].astype(np.float32)
    # token_type_ids is always 0; fold token_type_embeddings[0] into pos_emb.
    pos_emb_folded = pos_emb + tok_type_emb[0:1, :]

    vocab_size, hidden_size = word_emb.shape
    max_pos = pos_emb.shape[0]
    assert vocab_size == len(tokens), f"vocab mismatch: {vocab_size} vs {len(tokens)}"

    num_layers = 0
    while f"layer.{num_layers}.attention/self/query" in matmuls:
        num_layers += 1
    assert num_layers == 12, f"expected 12 layers, found {num_layers}"

    intermediate_size = matmuls["layer.0.intermediate/dense"].shape[0]
    num_heads = 12

    writer = gguf.GGUFWriter(str(out_path), arch="xlmr_punct")
    writer.add_name("xlm-roberta-punctuation-fullstop-truecase")
    writer.add_string("voxasr.role", "punctuation")
    writer.add_uint32("xlmr.vocab_size", vocab_size)
    writer.add_uint32("xlmr.hidden_size", hidden_size)
    writer.add_uint32("xlmr.num_layers", num_layers)
    writer.add_uint32("xlmr.num_heads", num_heads)
    writer.add_uint32("xlmr.intermediate_size", intermediate_size)
    writer.add_uint32("xlmr.max_position_embeddings", max_pos)
    writer.add_uint32("xlmr.pos_offset", 2)
    writer.add_float32("xlmr.layer_norm_eps", 1e-5)
    writer.add_float32("xlmr.seg_threshold", 0.05)
    writer.add_uint32("xlmr.bos_id", 0)
    writer.add_uint32("xlmr.pad_id", 1)
    writer.add_uint32("xlmr.eos_id", 2)
    writer.add_uint32("xlmr.unk_id", unk_id)

    writer.add_token_list(tokens)
    writer.add_token_scores(scores)

    # Embeddings
    add_matrix(writer, "emb.word.weight", word_emb, qtype)
    add_f32(writer, "emb.pos.weight", pos_emb_folded)
    add_f32(writer, "emb.ln.weight", inits["bert_model.embeddings.LayerNorm.mod.weight"])
    add_f32(writer, "emb.ln.bias", inits["bert_model.embeddings.LayerNorm.mod.bias"])

    # Transformer encoder layers
    for i in range(num_layers):
        p = f"bert_model.encoder.layer.{i}"
        q_w = matmuls[f"layer.{i}.attention/self/query"]
        k_w = matmuls[f"layer.{i}.attention/self/key"]
        v_w = matmuls[f"layer.{i}.attention/self/value"]
        qkv_w = np.concatenate([q_w, k_w, v_w], axis=0)
        qkv_b = np.concatenate(
            [
                inits[f"{p}.attention.self.query.bias"],
                inits[f"{p}.attention.self.key.bias"],
                inits[f"{p}.attention.self.value.bias"],
            ],
            axis=0,
        )
        add_matrix(writer, f"blk.{i}.attn_qkv.weight", qkv_w, qtype)
        add_f32(writer, f"blk.{i}.attn_qkv.bias", qkv_b)
        add_matrix(writer, f"blk.{i}.attn_out.weight", matmuls[f"layer.{i}.attention/output/dense"], qtype)
        add_f32(writer, f"blk.{i}.attn_out.bias", inits[f"{p}.attention.output.dense.bias"])
        add_f32(writer, f"blk.{i}.attn_ln.weight", inits[f"{p}.attention.output.LayerNorm.mod.weight"])
        add_f32(writer, f"blk.{i}.attn_ln.bias", inits[f"{p}.attention.output.LayerNorm.mod.bias"])

        add_matrix(writer, f"blk.{i}.ffn_up.weight", matmuls[f"layer.{i}.intermediate/dense"], qtype)
        add_f32(writer, f"blk.{i}.ffn_up.bias", inits[f"{p}.intermediate.dense.bias"])
        add_matrix(writer, f"blk.{i}.ffn_down.weight", matmuls[f"layer.{i}.output/dense"], qtype)
        add_f32(writer, f"blk.{i}.ffn_down.bias", inits[f"{p}.output.dense.bias"])
        add_f32(writer, f"blk.{i}.ffn_ln.weight", inits[f"{p}.output.LayerNorm.mod.weight"])
        add_f32(writer, f"blk.{i}.ffn_ln.bias", inits[f"{p}.output.LayerNorm.mod.bias"])

    # Decoder MLP heads (kept in F32; ~2.2 MB total)
    head_specs = [
        ("post", "punct_head_post"),
        ("pre", "punct_head_pre"),
        ("seg", "seg_head"),
        ("cap", "cap_head"),
    ]
    for short, full in head_specs:
        for idx in (0, 1):
            add_f32(writer, f"head.{short}.{idx}.weight", matmuls[f"head.{full}.{idx}"])
            add_f32(writer, f"head.{short}.{idx}.bias", inits[f"_decoder._{full}._linears.{idx}.bias"])
    add_f32(writer, "head.punct_emb.weight", inits["_decoder._punct_emb.weight"])

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"Wrote {out_path} ({size_mb:.1f} MB, quant={qtype}, layers={num_layers}, vocab={vocab_size})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--type", dest="qtype", choices=["q8_0", "f16", "f32"], default="q8_0")
    args = ap.parse_args()
    convert(args.onnx, args.tokenizer, args.out, args.qtype)


if __name__ == "__main__":
    main()
