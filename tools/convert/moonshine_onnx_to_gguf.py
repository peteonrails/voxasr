#!/usr/bin/env python3
"""Convert HuggingFace Optimum Moonshine ONNX models + tokenizer.json into a
single self-contained GGUF for voxasr.

Supports moonshine-tiny, moonshine-base, and moonshine-base-ja (both
`dense`/`up_proj`/`down_proj` and `o_proj`/`fc1`/`fc2` Optimum export naming).

Usage:
    python3 tools/convert/moonshine_onnx_to_gguf.py \
        --model-dir /path/to/moonshine-tiny \
        --out /tmp/moonshine-tiny-q8_0.gguf \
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


def collect_inits(graph: onnx.GraphProto) -> dict[str, np.ndarray]:
    return {t.name: numpy_helper.to_array(t) for t in graph.initializer}


def extract_encoder_matmuls(enc: onnx.ModelProto, inits: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Map anonymous encoder MatMul initializers to logical weight names (transposed to [out, in])."""
    mapped: dict[str, np.ndarray] = {}
    layer_re = re.compile(
        r"/layers\.(\d+)/(self_attn/(q_proj|k_proj|v_proj|dense|o_proj)|mlp/(fc1|fc2))/MatMul$"
    )
    for node in enc.graph.node:
        if node.op_type != "MatMul" or len(node.input) < 2:
            continue
        w_name = node.input[1]
        if w_name not in inits:
            continue
        m = layer_re.match(node.name)
        if not m:
            continue
        layer_idx = int(m.group(1))
        part = m.group(2)
        part = part.replace("dense", "o_proj")
        mapped[f"enc.{layer_idx}.{part}"] = np.ascontiguousarray(inits[w_name].T, dtype=np.float32)
    return mapped


def extract_decoder_matmuls(
    dec_graph: onnx.GraphProto, inits: dict[str, np.ndarray]
) -> dict[str, np.ndarray]:
    """Map anonymous decoder MatMul initializers to logical weight names (transposed to [out, in])."""
    mapped: dict[str, np.ndarray] = {}
    layer_re = re.compile(
        r"/model/decoder/layers\.(\d+)/"
        r"(self_attn/(q_proj|k_proj|v_proj|dense|o_proj)"
        r"|encoder_attn/(q_proj|k_proj|v_proj|dense|o_proj)"
        r"|mlp/(up_proj|down_proj|fc1|fc2))/MatMul$"
    )
    for node in dec_graph.node:
        if node.op_type != "MatMul" or len(node.input) < 2:
            continue
        w_name = node.input[1]
        if w_name not in inits:
            continue
        m = layer_re.match(node.name)
        if not m:
            continue
        layer_idx = int(m.group(1))
        part = m.group(2)
        part = part.replace("dense", "o_proj")
        part = part.replace("mlp/fc1", "mlp/up_proj").replace("mlp/fc2", "mlp/down_proj")
        mapped[f"dec.{layer_idx}.{part}"] = np.ascontiguousarray(inits[w_name].T, dtype=np.float32)
    return mapped


def extract_groupnorm_params(
    enc: onnx.ModelProto, inits: dict[str, np.ndarray]
) -> tuple[np.ndarray, np.ndarray]:
    gn_w = None
    gn_b = None
    for node in enc.graph.node:
        if node.name == "/groupnorm/Mul" and node.op_type == "Mul":
            for inp in node.input:
                if inp in inits:
                    gn_w = inits[inp].reshape(-1).astype(np.float32)
        elif node.name == "/groupnorm/Add" and node.op_type == "Add":
            for inp in node.input:
                if inp in inits:
                    gn_b = inits[inp].reshape(-1).astype(np.float32)
    if gn_w is None or gn_b is None:
        raise RuntimeError("could not locate /groupnorm/Mul or /groupnorm/Add weights in encoder_model.onnx")
    return gn_w, gn_b


def find_dec_init(inits: dict[str, np.ndarray], candidates: list[str]) -> np.ndarray:
    for c in candidates:
        if c in inits:
            return inits[c].astype(np.float32)
    raise KeyError(f"none of {candidates} found in decoder initializers")


def load_vocab(tokenizer_path: Path, vocab_size: int) -> tuple[list[str], int, int]:
    with open(tokenizer_path, "r", encoding="utf-8") as f:
        tok = json.load(f)
    tokens = [""] * vocab_size
    for piece, tid in tok["model"]["vocab"].items():
        if 0 <= tid < vocab_size:
            tokens[tid] = piece
    bos_id = 1
    eos_id = 2
    for added in tok.get("added_tokens", []):
        tid = int(added["id"])
        content = added["content"]
        if 0 <= tid < vocab_size:
            tokens[tid] = content
        if content == "<s>":
            bos_id = tid
        elif content == "</s>":
            eos_id = tid
    return tokens, bos_id, eos_id


def convert(model_dir: Path, out_path: Path, qtype: str) -> None:
    enc_path = model_dir / "encoder_model.onnx"
    dec_path = model_dir / "decoder_model_merged.onnx"
    tok_path = model_dir / "tokenizer.json"

    enc = onnx.load(str(enc_path))
    dec = onnx.load(str(dec_path))

    enc_inits = collect_inits(enc.graph)
    dec_inits = collect_inits(dec.graph)

    # Merged decoder has an If node; else_branch is the uncached branch with all projections.
    if_nodes = [n for n in dec.graph.node if n.op_type == "If"]
    if if_nodes:
        else_graph = next(a.g for a in if_nodes[0].attribute if a.name == "else_branch")
        # Include subgraph initializers if any.
        dec_inits.update(collect_inits(else_graph))
    else:
        else_graph = dec.graph

    enc_mm = extract_encoder_matmuls(enc, enc_inits)
    dec_mm = extract_decoder_matmuls(else_graph, dec_inits)

    # Infer hyperparameters from weights.
    d_model = int(enc_inits["layer_norm.weight"].shape[0])
    enc_layers = 0
    while f"enc.{enc_layers}.self_attn/q_proj" in enc_mm:
        enc_layers += 1
    dec_layers = 0
    while f"dec.{dec_layers}.self_attn/q_proj" in dec_mm:
        dec_layers += 1
    assert enc_layers > 0 and dec_layers > 0, f"bad layer counts: enc={enc_layers}, dec={dec_layers}"

    enc_d_ff = int(enc_mm["enc.0.mlp/fc1"].shape[0])
    dec_d_ff = int(dec_mm["dec.0.mlp/up_proj"].shape[0]) // 2

    # Head count from decoder KV input shape [batch, heads, seq, dk].
    kv_input = next(i for i in dec.graph.input if i.name == "past_key_values.0.decoder.key")
    n_heads = int(kv_input.type.tensor_type.shape.dim[1].dim_value)
    dk = int(kv_input.type.tensor_type.shape.dim[3].dim_value)
    assert n_heads * dk == d_model, f"n_heads ({n_heads}) * dk ({dk}) != d_model ({d_model})"

    # Rotary dimension from inv_freq.
    inv_freq = next(
        v for k, v in enc_inits.items() if "rotary" in k and v.dtype == np.float32
    ).reshape(-1)
    rotary_dim = int(inv_freq.size * 2)
    # Verify theta = 10000.0 (or infer from inv_freq[1]).
    rope_theta = 10000.0
    if inv_freq.size > 1:
        # inv_freq[1] = theta^(-2 / rotary_dim)
        inferred = float(inv_freq[1] ** (-rotary_dim / 2.0))
        if abs(inferred - 10000.0) > 10.0:
            rope_theta = inferred

    embed_w = find_dec_init(
        dec_inits,
        ["model.decoder.embed_tokens.weight_merged_0", "model.decoder.embed_tokens.weight"],
    )
    vocab_size = int(embed_w.shape[0])
    assert embed_w.shape == (vocab_size, d_model)

    tokens, bos_id, eos_id = load_vocab(tok_path, vocab_size)

    writer = gguf.GGUFWriter(str(out_path), arch="moonshine")
    writer.add_name(model_dir.name)
    writer.add_uint32("moonshine.sample_rate", 16000)
    writer.add_uint32("moonshine.d_model", d_model)
    writer.add_uint32("moonshine.n_heads", n_heads)
    writer.add_uint32("moonshine.enc_layers", enc_layers)
    writer.add_uint32("moonshine.dec_layers", dec_layers)
    writer.add_uint32("moonshine.enc_d_ff", enc_d_ff)
    writer.add_uint32("moonshine.dec_d_ff", dec_d_ff)
    writer.add_uint32("moonshine.rotary_dim", rotary_dim)
    writer.add_float32("moonshine.rope_theta", rope_theta)
    writer.add_float32("moonshine.layer_norm_eps", 1e-5)
    writer.add_uint32("moonshine.max_seq_len", 448)

    writer.add_token_list(tokens)
    writer.add_bos_token_id(bos_id)
    writer.add_eos_token_id(eos_id)

    # Encoder frontend.
    conv1_w = enc_inits["conv1.weight"].reshape(d_model, 127).astype(np.float32)
    add_f32(writer, "enc.conv1.weight", conv1_w)
    gn_w, gn_b = extract_groupnorm_params(enc, enc_inits)
    add_f32(writer, "enc.groupnorm.weight", gn_w)
    add_f32(writer, "enc.groupnorm.bias", gn_b)

    # conv2: [2*d, d, 7] -> transpose to [2*d, 7, d] -> [2*d, 7*d] for unfold1d.
    conv2_w = np.transpose(enc_inits["conv2.weight"], (0, 2, 1)).reshape(2 * d_model, 7 * d_model)
    add_matrix(writer, "enc.conv2.weight", conv2_w, qtype)
    add_f32(writer, "enc.conv2.bias", enc_inits["conv2.bias"])

    # conv3: [d, 2*d, 3] -> transpose to [d, 3, 2*d] -> [d, 6*d] for unfold1d.
    conv3_w = np.transpose(enc_inits["conv3.weight"], (0, 2, 1)).reshape(d_model, 3 * 2 * d_model)
    add_matrix(writer, "enc.conv3.weight", conv3_w, qtype)
    add_f32(writer, "enc.conv3.bias", enc_inits["conv3.bias"])

    # Encoder transformer layers.
    for i in range(enc_layers):
        add_f32(writer, f"enc.layers.{i}.norm_attn.weight", enc_inits[f"layers.{i}.input_layernorm.weight"])
        add_matrix(writer, f"enc.layers.{i}.attn.q.weight", enc_mm[f"enc.{i}.self_attn/q_proj"], qtype)
        add_matrix(writer, f"enc.layers.{i}.attn.k.weight", enc_mm[f"enc.{i}.self_attn/k_proj"], qtype)
        add_matrix(writer, f"enc.layers.{i}.attn.v.weight", enc_mm[f"enc.{i}.self_attn/v_proj"], qtype)
        add_matrix(writer, f"enc.layers.{i}.attn.o.weight", enc_mm[f"enc.{i}.self_attn/o_proj"], qtype)
        add_f32(writer, f"enc.layers.{i}.norm_ff.weight", enc_inits[f"layers.{i}.post_attention_layernorm.weight"])
        add_matrix(writer, f"enc.layers.{i}.ff.fc1.weight", enc_mm[f"enc.{i}.mlp/fc1"], qtype)
        add_f32(writer, f"enc.layers.{i}.ff.fc1.bias", enc_inits[f"layers.{i}.mlp.fc1.bias"])
        add_matrix(writer, f"enc.layers.{i}.ff.fc2.weight", enc_mm[f"enc.{i}.mlp/fc2"], qtype)
        add_f32(writer, f"enc.layers.{i}.ff.fc2.bias", enc_inits[f"layers.{i}.mlp.fc2.bias"])

    add_f32(writer, "enc.norm.weight", enc_inits["layer_norm.weight"])

    # Decoder embeddings (also tied lm_head).
    add_matrix(writer, "dec.embed.weight", embed_w, qtype)

    # Decoder transformer layers.
    for i in range(dec_layers):
        p = f"model.decoder.layers.{i}"
        add_f32(
            writer,
            f"dec.layers.{i}.norm_self.weight",
            find_dec_init(dec_inits, [f"{p}.input_layernorm.weight_merged_0", f"{p}.input_layernorm.weight"]),
        )
        add_matrix(writer, f"dec.layers.{i}.self_attn.q.weight", dec_mm[f"dec.{i}.self_attn/q_proj"], qtype)
        add_matrix(writer, f"dec.layers.{i}.self_attn.k.weight", dec_mm[f"dec.{i}.self_attn/k_proj"], qtype)
        add_matrix(writer, f"dec.layers.{i}.self_attn.v.weight", dec_mm[f"dec.{i}.self_attn/v_proj"], qtype)
        add_matrix(writer, f"dec.layers.{i}.self_attn.o.weight", dec_mm[f"dec.{i}.self_attn/o_proj"], qtype)
        add_f32(
            writer,
            f"dec.layers.{i}.norm_cross.weight",
            find_dec_init(
                dec_inits,
                [f"{p}.post_attention_layernorm.weight_merged_0", f"{p}.post_attention_layernorm.weight"],
            ),
        )
        add_matrix(writer, f"dec.layers.{i}.cross_attn.q.weight", dec_mm[f"dec.{i}.encoder_attn/q_proj"], qtype)
        add_matrix(writer, f"dec.layers.{i}.cross_attn.k.weight", dec_mm[f"dec.{i}.encoder_attn/k_proj"], qtype)
        add_matrix(writer, f"dec.layers.{i}.cross_attn.v.weight", dec_mm[f"dec.{i}.encoder_attn/v_proj"], qtype)
        add_matrix(writer, f"dec.layers.{i}.cross_attn.o.weight", dec_mm[f"dec.{i}.encoder_attn/o_proj"], qtype)
        add_f32(
            writer,
            f"dec.layers.{i}.norm_ff.weight",
            find_dec_init(dec_inits, [f"{p}.final_layernorm.weight_merged_0", f"{p}.final_layernorm.weight"]),
        )

        # Swap halves of up_proj weight and bias: ONNX computes value=first_half, gate=second_half
        # -> silu(gate) * value; voxasr Ops::swiglu computes silu(first_half) * second_half.
        up_w = dec_mm[f"dec.{i}.mlp/up_proj"]
        up_w_swapped = np.concatenate([up_w[dec_d_ff:, :], up_w[:dec_d_ff, :]], axis=0)
        up_b = find_dec_init(
            dec_inits,
            [
                f"{p}.mlp.up_proj.bias_merged_0",
                f"{p}.mlp.up_proj.bias",
                f"{p}.mlp.fc1.bias_merged_0",
                f"{p}.mlp.fc1.bias",
            ],
        )
        up_b_swapped = np.concatenate([up_b[dec_d_ff:], up_b[:dec_d_ff]], axis=0)
        add_matrix(writer, f"dec.layers.{i}.ff.up.weight", up_w_swapped, qtype)
        add_f32(writer, f"dec.layers.{i}.ff.up.bias", up_b_swapped)

        down_b = find_dec_init(
            dec_inits,
            [
                f"{p}.mlp.down_proj.bias_merged_0",
                f"{p}.mlp.down_proj.bias",
                f"{p}.mlp.fc2.bias_merged_0",
                f"{p}.mlp.fc2.bias",
            ],
        )
        add_matrix(writer, f"dec.layers.{i}.ff.down.weight", dec_mm[f"dec.{i}.mlp/down_proj"], qtype)
        add_f32(writer, f"dec.layers.{i}.ff.down.bias", down_b)

    add_f32(
        writer,
        "dec.norm.weight",
        find_dec_init(dec_inits, ["model.decoder.norm.weight_merged_0", "model.decoder.norm.weight"]),
    )

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(
        f"Wrote {out_path} ({size_mb:.2f} MiB, {qtype}): "
        f"d={d_model}, heads={n_heads}, enc={enc_layers}, dec={dec_layers}, "
        f"enc_ff={enc_d_ff}, dec_ff={dec_d_ff}, rotary={rotary_dim}, vocab={vocab_size}"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert Moonshine ONNX models to a single GGUF.")
    ap.add_argument("--model-dir", type=Path, required=True, help="Directory with encoder_model.onnx, decoder_model_merged.onnx, tokenizer.json")
    ap.add_argument("--out", type=Path, required=True, help="Output .gguf path")
    ap.add_argument("--type", choices=["q8_0", "f16", "f32"], default="q8_0", help="Weight quantization type (default: q8_0)")
    args = ap.parse_args()
    convert(args.model_dir, args.out, args.type)


if __name__ == "__main__":
    main()
