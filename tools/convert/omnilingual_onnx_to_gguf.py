#!/usr/bin/env python3
"""Convert Meta / sherpa-onnx Omnilingual ASR CTC ONNX + tokens.txt into a
single self-contained GGUF for voxasr.

Usage:
    python3 tools/convert/omnilingual_onnx_to_gguf.py \
        --onnx /path/to/model.onnx \
        --tokens /path/to/tokens.txt \
        --out /path/to/omnilingual-300m-q8_0.gguf \
        --type q8_0
"""

from __future__ import annotations

import argparse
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
    if qtype == "q8_0" and arr.shape[1] % 32 == 0:
        q = quantize_q8_0(arr)
        writer.add_tensor(
            name,
            q,
            raw_dtype=gguf.GGMLQuantizationType.Q8_0,
        )
    elif qtype == "f16":
        writer.add_tensor(name, arr.astype(np.float16))
    elif qtype in ("f32", "q8_0"):
        writer.add_tensor(name, arr)
    else:
        raise ValueError(f"unsupported quant type: {qtype}")


def add_f32(writer: gguf.GGUFWriter, name: str, arr: np.ndarray) -> None:
    writer.add_tensor(name, np.ascontiguousarray(arr, dtype=np.float32))


def load_tokens(tokens_path: Path) -> list[str]:
    by_id: dict[int, str] = {}
    with open(tokens_path, "r", encoding="utf-8") as f:
        for line_no, raw in enumerate(f, 1):
            line = raw.rstrip("\r\n")
            if not line:
                continue
            idx = line.rfind(" ")
            if idx < 0:
                raise ValueError(f"{tokens_path}:{line_no}: missing id separator")
            tok = line[:idx]
            tid = int(line[idx + 1 :])
            by_id[tid] = tok
    if not by_id:
        raise ValueError(f"{tokens_path}: empty vocabulary")
    n = max(by_id) + 1
    if len(by_id) != n or min(by_id) != 0:
        raise ValueError(f"{tokens_path}: non-contiguous token ids (count={len(by_id)}, max={n - 1})")
    return [by_id[i] for i in range(n)]


def extract_graph_weights(
    model: onnx.ModelProto, inits: dict[str, np.ndarray]
) -> tuple[dict[str, np.ndarray], list[dict[str, int]], dict[str, int]]:
    """Map anonymous ONNX initializers to logical names and extract conv attrs."""
    mapped: dict[str, np.ndarray] = {}
    fe_specs: dict[int, dict[str, int]] = {}
    pos_spec: dict[str, int] = {}

    fe_conv_re = re.compile(r"/model/feature_extractor/layers/layers\.(\d+)/conv/Conv$")
    fe_ln_mul_re = re.compile(r"/model/feature_extractor/layers/layers\.(\d+)/layer_norm/Mul$")
    fe_ln_add_re = re.compile(r"/model/feature_extractor/layers/layers\.(\d+)/layer_norm/Add_1$")
    enc_mm_re = re.compile(
        r"/model/encoder/layers\.(\d+)/(self_attn/(q_proj|k_proj|v_proj|output_proj)|ffn/(inner_proj|output_proj))/MatMul$"
    )

    for node in model.graph.node:
        if node.op_type == "Conv":
            attrs = {a.name: (list(a.ints) if a.ints else a.i) for a in node.attribute}
            m = fe_conv_re.match(node.name)
            if m:
                idx = int(m.group(1))
                w = inits[node.input[1]].astype(np.float32)  # [c_out, c_in, k]
                b = inits[node.input[2]].astype(np.float32)
                c_out, c_in, k = w.shape
                stride = int(attrs["strides"][0])
                pad = int(attrs["pads"][0])
                if pad != 0:
                    raise ValueError(f"unexpected feature extractor pad={pad} at layer {idx}")
                fe_specs[idx] = {"c_in": c_in, "c_out": c_out, "kernel": k, "stride": stride}
                # Rearrange [c_out, c_in, k] -> [c_out, k, c_in] -> [c_out, k * c_in]
                # to match voxasr Ops::unfold1d layout out[o][q * c_in + ch].
                mapped[f"fe.{idx}.conv.weight"] = np.ascontiguousarray(
                    w.transpose(0, 2, 1).reshape(c_out, k * c_in)
                )
                mapped[f"fe.{idx}.conv.bias"] = b
                continue
            if node.name == "/model/pos_encoder/conv/Conv":
                w = inits[node.input[1]].astype(np.float32)  # [d, d/groups, k]
                b = inits[node.input[2]].astype(np.float32)
                groups = int(attrs["group"])
                k = int(attrs["kernel_shape"][0])
                pad = int(attrs["pads"][0])
                if pad != k // 2:
                    raise ValueError(f"unexpected pos_encoder pad={pad} for kernel={k}")
                pos_spec = {"kernel": k, "groups": groups}
                mapped["pos_conv.weight"] = w
                mapped["pos_conv.bias"] = b
                continue

        if node.op_type == "Mul":
            m = fe_ln_mul_re.match(node.name)
            if m:
                idx = int(m.group(1))
                mapped[f"fe.{idx}.ln.weight"] = inits[node.input[1]].astype(np.float32)
                continue

        if node.op_type == "Add":
            m = fe_ln_add_re.match(node.name)
            if m:
                idx = int(m.group(1))
                mapped[f"fe.{idx}.ln.bias"] = inits[node.input[1]].astype(np.float32)
                continue

        if node.op_type == "MatMul" and len(node.input) >= 2 and node.input[1] in inits:
            # ONNX MatMul computes x @ W where W is (in, out); transpose to (out, in).
            w_t = np.ascontiguousarray(inits[node.input[1]].T, dtype=np.float32)
            if node.name == "/model/model_dim_proj/MatMul":
                mapped["fe.proj.weight"] = w_t
                continue
            if node.name == "/model/final_proj/MatMul":
                mapped["ctc.weight"] = w_t
                continue
            m = enc_mm_re.match(node.name)
            if m:
                layer_idx = int(m.group(1))
                part = m.group(2)
                mapped[f"blk.{layer_idx}.{part}"] = w_t
                continue

    n_fe = len(fe_specs)
    fe_list = [fe_specs[i] for i in range(n_fe)]
    return mapped, fe_list, pos_spec


def convert(onnx_path: Path, tokens_path: Path, out_path: Path, qtype: str) -> None:
    model = onnx.load(str(onnx_path))
    inits = {t.name: numpy_helper.to_array(t) for t in model.graph.initializer}
    meta = {p.key: p.value for p in model.metadata_props}

    tokens = load_tokens(tokens_path)
    vocab_size = len(tokens)

    mapped, fe_list, pos_spec = extract_graph_weights(model, inits)
    assert len(fe_list) > 0, "no feature extractor layers found"
    assert pos_spec, "no positional conv encoder found"

    sample_rate = int(meta.get("sample_rate", 16000))
    d_model = int(mapped["fe.proj.weight"].shape[0])
    fe_dim = int(mapped["fe.proj.weight"].shape[1])
    d_ff = int(mapped["blk.0.ffn/inner_proj"].shape[0])

    n_layers = 0
    while f"blk.{n_layers}.self_attn/q_proj" in mapped:
        n_layers += 1
    assert n_layers > 0, "no transformer encoder layers found"

    # Wav2Vec2 Large uses 64 dims per head (1024 / 64 = 16 heads).
    assert d_model % 64 == 0, f"unexpected d_model={d_model}"
    n_heads = d_model // 64

    ctc_w = mapped["ctc.weight"]
    assert ctc_w.shape == (vocab_size, d_model), f"ctc weight shape {ctc_w.shape} != ({vocab_size}, {d_model})"

    writer = gguf.GGUFWriter(str(out_path), arch="omnilingual")
    comment = meta.get("comment", "300M-CTC")
    writer.add_name(f"omnilingual-{comment.lower()}")
    writer.add_uint32("omnilingual.sample_rate", sample_rate)
    writer.add_uint32("omnilingual.d_model", d_model)
    writer.add_uint32("omnilingual.n_heads", n_heads)
    writer.add_uint32("omnilingual.d_ff", d_ff)
    writer.add_uint32("omnilingual.n_layers", n_layers)
    writer.add_float32("omnilingual.layer_norm_eps", 1e-5)
    writer.add_uint32("omnilingual.fe.n_layers", len(fe_list))
    writer.add_uint32("omnilingual.fe.dim", fe_dim)
    for i, spec in enumerate(fe_list):
        writer.add_uint32(f"omnilingual.fe.{i}.c_in", spec["c_in"])
        writer.add_uint32(f"omnilingual.fe.{i}.c_out", spec["c_out"])
        writer.add_uint32(f"omnilingual.fe.{i}.kernel", spec["kernel"])
        writer.add_uint32(f"omnilingual.fe.{i}.stride", spec["stride"])
    writer.add_uint32("omnilingual.pos_conv.kernel", pos_spec["kernel"])
    writer.add_uint32("omnilingual.pos_conv.groups", pos_spec["groups"])
    writer.add_uint32("omnilingual.blank_id", 0)
    writer.add_token_list(tokens)

    # Feature extractor layers
    for i, spec in enumerate(fe_list):
        w = mapped[f"fe.{i}.conv.weight"]
        # Layer 0 has k*c_in = 10 (not divisible by 32), keep in F32 (20 KB).
        if w.shape[1] % 32 == 0:
            add_matrix(writer, f"fe.{i}.conv.weight", w, qtype)
        else:
            add_f32(writer, f"fe.{i}.conv.weight", w)
        add_f32(writer, f"fe.{i}.conv.bias", mapped[f"fe.{i}.conv.bias"])
        add_f32(writer, f"fe.{i}.ln.weight", mapped[f"fe.{i}.ln.weight"])
        add_f32(writer, f"fe.{i}.ln.bias", mapped[f"fe.{i}.ln.bias"])

    # Post-extract LayerNorm and model_dim projection
    add_f32(writer, "fe.post_ln.weight", inits["model.encoder_frontend.post_extract_layer_norm.weight"])
    add_f32(writer, "fe.post_ln.bias", inits["model.encoder_frontend.post_extract_layer_norm.bias"])
    add_matrix(writer, "fe.proj.weight", mapped["fe.proj.weight"], qtype)
    add_f32(writer, "fe.proj.bias", inits["model.encoder_frontend.model_dim_proj.bias"])

    # Grouped positional conv encoder: split into `groups` independent [g_c, k * g_c] matmuls
    pos_w = mapped["pos_conv.weight"]  # [d_model, g_c, k]
    pos_b = mapped["pos_conv.bias"]  # [d_model]
    groups = pos_spec["groups"]
    k_pos = pos_spec["kernel"]
    g_c = d_model // groups
    assert pos_w.shape == (d_model, g_c, k_pos), f"unexpected pos_conv.weight shape {pos_w.shape}"
    for g in range(groups):
        wg = pos_w[g * g_c : (g + 1) * g_c, :, :]  # [g_c, g_c, k_pos]
        wg_flat = np.ascontiguousarray(wg.transpose(0, 2, 1).reshape(g_c, k_pos * g_c))
        bg = pos_b[g * g_c : (g + 1) * g_c]
        add_matrix(writer, f"pos_conv.{g}.weight", wg_flat, qtype)
        add_f32(writer, f"pos_conv.{g}.bias", bg)

    # Transformer encoder layers (pre-LN)
    for i in range(n_layers):
        p = f"model.encoder.layers.{i}"
        add_f32(writer, f"blk.{i}.attn_ln.weight", inits[f"{p}.self_attn_layer_norm.weight"])
        add_f32(writer, f"blk.{i}.attn_ln.bias", inits[f"{p}.self_attn_layer_norm.bias"])

        qkv_w = np.concatenate(
            [
                mapped[f"blk.{i}.self_attn/q_proj"],
                mapped[f"blk.{i}.self_attn/k_proj"],
                mapped[f"blk.{i}.self_attn/v_proj"],
            ],
            axis=0,
        )
        qkv_b = np.concatenate(
            [
                inits[f"{p}.self_attn.q_proj.bias"],
                inits[f"{p}.self_attn.k_proj.bias"],
                inits[f"{p}.self_attn.v_proj.bias"],
            ],
            axis=0,
        )
        add_matrix(writer, f"blk.{i}.attn_qkv.weight", qkv_w, qtype)
        add_f32(writer, f"blk.{i}.attn_qkv.bias", qkv_b)
        add_matrix(writer, f"blk.{i}.attn_out.weight", mapped[f"blk.{i}.self_attn/output_proj"], qtype)
        add_f32(writer, f"blk.{i}.attn_out.bias", inits[f"{p}.self_attn.output_proj.bias"])

        add_f32(writer, f"blk.{i}.ffn_ln.weight", inits[f"{p}.ffn_layer_norm.weight"])
        add_f32(writer, f"blk.{i}.ffn_ln.bias", inits[f"{p}.ffn_layer_norm.bias"])
        add_matrix(writer, f"blk.{i}.ffn_up.weight", mapped[f"blk.{i}.ffn/inner_proj"], qtype)
        add_f32(writer, f"blk.{i}.ffn_up.bias", inits[f"{p}.ffn.inner_proj.bias"])
        add_matrix(writer, f"blk.{i}.ffn_down.weight", mapped[f"blk.{i}.ffn/output_proj"], qtype)
        add_f32(writer, f"blk.{i}.ffn_down.bias", inits[f"{p}.ffn.output_proj.bias"])

    # Final encoder LayerNorm + CTC head
    add_f32(writer, "enc_ln.weight", inits["model.encoder.layer_norm.weight"])
    add_f32(writer, "enc_ln.bias", inits["model.encoder.layer_norm.bias"])
    add_matrix(writer, "ctc.weight", ctc_w, qtype)
    add_f32(writer, "ctc.bias", inits["model.final_proj.bias"])

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(
        f"Wrote {out_path} ({size_mb:.1f} MB, quant={qtype}, "
        f"fe_layers={len(fe_list)}, enc_layers={n_layers}, d={d_model}, vocab={vocab_size})"
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", type=Path, required=True)
    ap.add_argument("--tokens", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--type", dest="qtype", choices=["q8_0", "f16", "f32"], default="q8_0")
    args = ap.parse_args()
    convert(args.onnx, args.tokens, args.out, args.qtype)


if __name__ == "__main__":
    main()
