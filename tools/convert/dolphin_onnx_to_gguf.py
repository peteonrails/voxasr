#!/usr/bin/env python3
"""Convert DataoceanAI / Sherpa-ONNX Dolphin CTC ONNX + tokens.txt into a
single self-contained GGUF for voxasr.

Supports both int8-quantized (`model.int8.onnx` with MatMulInteger) and
float32 (`model.onnx` with MatMul) exports.

Usage:
    python3 tools/convert/dolphin_onnx_to_gguf.py \
        --onnx /path/to/dolphin-base/model.int8.onnx \
        --out /tmp/dolphin-base-q8_0.gguf \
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
    d_f16 = d.astype(np.float16).view(np.uint8)
    q_u8 = qs.view(np.uint8)
    packed = np.concatenate([d_f16, q_u8], axis=-1)
    return np.ascontiguousarray(packed.reshape(rows, -1))


def add_matrix(writer: gguf.GGUFWriter, name: str, arr: np.ndarray, qtype: str) -> None:
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    if qtype == "q8_0":
        q = quantize_q8_0(arr)
        writer.add_tensor(name, q, raw_dtype=gguf.GGMLQuantizationType.Q8_0)
    elif qtype == "f16":
        writer.add_tensor(name, arr.astype(np.float16))
    elif qtype == "f32":
        writer.add_tensor(name, arr)
    else:
        raise ValueError(f"unsupported quant type: {qtype}")


def add_f32(writer: gguf.GGUFWriter, name: str, arr: np.ndarray) -> None:
    writer.add_tensor(name, np.ascontiguousarray(arr, dtype=np.float32))


def dequantize_weight(w_name: str, zp_name: str | None, scale_name: str | None, inits: dict[str, np.ndarray]) -> np.ndarray:
    w_q = inits[w_name].astype(np.float32)
    zp = float(inits[zp_name]) if (zp_name and zp_name in inits) else 0.0
    if scale_name is None:
        base = w_name.removesuffix("_quantized")
        scale_name = f"{base}_scale"
    scale = inits[scale_name].astype(np.float32)
    return (w_q - zp) * scale


def extract_linear_weights(model: onnx.ModelProto, inits: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Map MatMulInteger / MatMul nodes to logical weight names, transposed to (out, in)."""
    # Find scale initializer for each MatMulInteger via the Mul node on its output or scale mul.
    scale_by_prefix: dict[str, str] = {}
    for node in model.graph.node:
        if node.op_type == "Mul" and node.output and node.output[0].endswith("_quant_scales_mul:0"):
            for inp in node.input:
                if inp in inits and inp.endswith("_scale"):
                    prefix = node.output[0].removesuffix("_quant_scales_mul:0")
                    scale_by_prefix[prefix] = inp

    mapped: dict[str, np.ndarray] = {}
    layer_re = re.compile(
        r"^/encoder/encoders/encoders\.(\d+)/"
        r"(feed_forward_macaron/w_[12]|feed_forward/w_[12]|"
        r"attn/linear_(?:q|k|v|out|pos)|"
        r"cgmlp/channel_proj1/channel_proj1\.0|cgmlp/channel_proj2|"
        r"merge_proj)/MatMul_output_0"
    )

    for node in model.graph.node:
        if node.op_type == "MatMulInteger":
            out_name = node.output[0]
            w_name = node.input[1]
            if w_name not in inits:
                continue
            zp_name = node.input[3] if len(node.input) > 3 else None
            prefix = out_name.removesuffix("_output_0_output_quantized")
            scale_name = scale_by_prefix.get(prefix)
            w = dequantize_weight(w_name, zp_name, scale_name, inits)
        elif node.op_type == "MatMul":
            out_name = node.output[0]
            w_name = node.input[1]
            if w_name not in inits:
                continue
            w = inits[w_name].astype(np.float32)
        else:
            continue

        # ONNX MatMul computes x @ W where W is (in, out); transpose to (out, in).
        w_t = np.ascontiguousarray(w.T, dtype=np.float32)

        if out_name.startswith("/encoder/embed/out/out.0/MatMul_output_0"):
            mapped["embed.out"] = w_t
            continue
        if out_name.startswith("/ctc_lo/MatMul_output_0"):
            mapped["ctc.head"] = w_t
            continue
        m = layer_re.match(out_name)
        if m:
            idx = int(m.group(1))
            part = m.group(2)
            mapped[f"blk.{idx}.{part}"] = w_t

    return mapped


def load_tokens(tokens_path: Path) -> list[str]:
    entries: dict[int, str] = {}
    with open(tokens_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if not line:
                continue
            idx = line.rfind(" ")
            assert idx > 0, f"malformed token line: {line!r}"
            tok = line[:idx]
            tid = int(line[idx + 1 :])
            entries[tid] = tok
    n = len(entries)
    return [entries[i] for i in range(n)]


def convert(onnx_path: Path, tokens_path: Path, out_path: Path, qtype: str) -> None:
    model = onnx.load(str(onnx_path))
    meta = {p.key: p.value for p in model.metadata_props}
    inits = {t.name: numpy_helper.to_array(t) for t in model.graph.initializer}
    linears = extract_linear_weights(model, inits)

    tokens = load_tokens(tokens_path)
    vocab_size = len(tokens)

    mean = np.array([float(x) for x in meta["mean"].split(",")], dtype=np.float32)
    invstd = np.array([float(x) for x in meta["invstd"].split(",")], dtype=np.float32)
    n_mels = int(mean.shape[0])
    assert invstd.shape == (n_mels,), f"cmvn mismatch: {mean.shape} vs {invstd.shape}"

    conv0_w = inits["m.encoder.embed.conv.0.weight"].astype(np.float32)  # [C, 1, 3, 3]
    conv0_b = inits["m.encoder.embed.conv.0.bias"].astype(np.float32)
    conv2_w = inits["m.encoder.embed.conv.2.weight"].astype(np.float32)  # [C, C, 3, 3]
    conv2_b = inits["m.encoder.embed.conv.2.bias"].astype(np.float32)
    sub_c = int(conv0_w.shape[0])

    # Count encoder layers
    n_blocks = 0
    while f"blk.{n_blocks}.attn/linear_q" in linears:
        n_blocks += 1
    assert n_blocks > 0, "no encoder blocks found in ONNX graph"

    d_model = int(linears["embed.out"].shape[0])
    pos_u0 = inits["m.encoder.encoders.0.attn.pos_bias_u"].astype(np.float32)
    n_heads = int(pos_u0.shape[0])
    d_ff = int(linears["blk.0.feed_forward/w_1"].shape[0])
    cgmlp_dim = int(linears["blk.0.cgmlp/channel_proj1/channel_proj1.0"].shape[0])
    kernel_size = int(inits["m.encoder.encoders.0.cgmlp.csgu.conv.weight"].shape[2])

    # Subsampling output freq bins: (80 - 3)//2 + 1 = 39; (39 - 3)//2 + 1 = 19
    f1 = (n_mels - 3) // 2 + 1
    f2 = (f1 - 3) // 2 + 1
    assert linears["embed.out"].shape == (d_model, sub_c * f2), (
        f"unexpected embed.out shape {linears['embed.out'].shape} vs ({d_model}, {sub_c * f2})"
    )
    assert linears["ctc.head"].shape == (vocab_size, d_model), (
        f"unexpected ctc.head shape {linears['ctc.head'].shape} vs ({vocab_size}, {d_model})"
    )

    comment = meta.get("comment", "base")
    writer = gguf.GGUFWriter(str(out_path), arch="dolphin")
    writer.add_name(f"dolphin-{comment}")
    writer.add_uint32("stt.dolphin.encoder.n_blocks", n_blocks)
    writer.add_uint32("stt.dolphin.encoder.d_model", d_model)
    writer.add_uint32("stt.dolphin.encoder.n_heads", n_heads)
    writer.add_uint32("stt.dolphin.encoder.d_ff", d_ff)
    writer.add_uint32("stt.dolphin.encoder.cgmlp_dim", cgmlp_dim)
    writer.add_uint32("stt.dolphin.encoder.kernel_size", kernel_size)
    writer.add_uint32("stt.dolphin.encoder.subsampling_channels", sub_c)
    writer.add_float32("stt.dolphin.encoder.layer_norm_eps", 1e-12)

    writer.add_uint32("stt.frontend.sample_rate", 16000)
    writer.add_uint32("stt.frontend.n_fft", 512)
    writer.add_uint32("stt.frontend.win_length", 500)
    writer.add_uint32("stt.frontend.hop_length", 160)
    writer.add_uint32("stt.frontend.num_mels", n_mels)
    writer.add_float32("stt.frontend.f_min", 0.0)
    writer.add_float32("stt.frontend.f_max", 8000.0)

    writer.add_token_list(tokens)
    writer.add_uint32("tokenizer.ggml.blank_token_id", 0)

    # Frontend CMVN
    add_f32(writer, "frontend.cmvn.mean", mean)
    add_f32(writer, "frontend.cmvn.invstd", invstd)

    # Subsampling:
    # conv0: [sub_c, 1, 3, 3] -> [sub_c, 9] (F32; cols=9 is not a multiple of 32)
    add_f32(writer, "enc.sub.conv0.weight", conv0_w.reshape(sub_c, 9))
    add_f32(writer, "enc.sub.conv0.bias", conv0_b)
    # conv2: [sub_c, sub_c, 3, 3] (out, in, kt, kf) -> (out, kt, kf, in) -> [sub_c, 9 * sub_c]
    # Matches Ops::unfold2d column order ((kt * 3 + kf) * c + ch).
    conv2_nhwc = np.transpose(conv2_w, (0, 2, 3, 1)).reshape(sub_c, 9 * sub_c)
    add_matrix(writer, "enc.sub.conv2.weight", conv2_nhwc, qtype)
    add_f32(writer, "enc.sub.conv2.bias", conv2_b)
    # embed.out: ONNX input is (c, f); reorder columns to (f, c) to match channels-last [T][f][c].
    emb_out_w = linears["embed.out"].reshape(d_model, sub_c, f2)
    emb_out_w = np.transpose(emb_out_w, (0, 2, 1)).reshape(d_model, f2 * sub_c)
    add_matrix(writer, "enc.sub.out.weight", emb_out_w, qtype)
    add_f32(writer, "enc.sub.out.bias", inits["m.encoder.embed.out.0.bias"])

    # E-Branchformer encoder blocks
    for i in range(n_blocks):
        p = f"m.encoder.encoders.{i}"
        dst = f"enc.blk.{i}"

        # Macaron FF1
        add_f32(writer, f"{dst}.norm_ff_mac.weight", inits[f"{p}.norm_ff_macaron.weight"])
        add_f32(writer, f"{dst}.norm_ff_mac.bias", inits[f"{p}.norm_ff_macaron.bias"])
        add_matrix(writer, f"{dst}.ff_mac.w1.weight", linears[f"blk.{i}.feed_forward_macaron/w_1"], qtype)
        add_f32(writer, f"{dst}.ff_mac.w1.bias", inits[f"{p}.feed_forward_macaron.w_1.bias"])
        add_matrix(writer, f"{dst}.ff_mac.w2.weight", linears[f"blk.{i}.feed_forward_macaron/w_2"], qtype)
        add_f32(writer, f"{dst}.ff_mac.w2.bias", inits[f"{p}.feed_forward_macaron.w_2.bias"])

        # Self-attention (relative position)
        add_f32(writer, f"{dst}.norm_mha.weight", inits[f"{p}.norm_mha.weight"])
        add_f32(writer, f"{dst}.norm_mha.bias", inits[f"{p}.norm_mha.bias"])
        qkv_w = np.concatenate(
            [
                linears[f"blk.{i}.attn/linear_q"],
                linears[f"blk.{i}.attn/linear_k"],
                linears[f"blk.{i}.attn/linear_v"],
            ],
            axis=0,
        )
        qkv_b = np.concatenate(
            [
                inits[f"{p}.attn.linear_q.bias"],
                inits[f"{p}.attn.linear_k.bias"],
                inits[f"{p}.attn.linear_v.bias"],
            ],
            axis=0,
        )
        add_matrix(writer, f"{dst}.attn.qkv.weight", qkv_w, qtype)
        add_f32(writer, f"{dst}.attn.qkv.bias", qkv_b)
        add_matrix(writer, f"{dst}.attn.pos.weight", linears[f"blk.{i}.attn/linear_pos"], qtype)
        add_f32(writer, f"{dst}.attn.pos_bias_u", inits[f"{p}.attn.pos_bias_u"])
        add_f32(writer, f"{dst}.attn.pos_bias_v", inits[f"{p}.attn.pos_bias_v"])
        add_matrix(writer, f"{dst}.attn.out.weight", linears[f"blk.{i}.attn/linear_out"], qtype)
        add_f32(writer, f"{dst}.attn.out.bias", inits[f"{p}.attn.linear_out.bias"])

        # cgMLP + CSGU
        add_f32(writer, f"{dst}.norm_mlp.weight", inits[f"{p}.norm_mlp.weight"])
        add_f32(writer, f"{dst}.norm_mlp.bias", inits[f"{p}.norm_mlp.bias"])
        add_matrix(writer, f"{dst}.cgmlp.proj1.weight", linears[f"blk.{i}.cgmlp/channel_proj1/channel_proj1.0"], qtype)
        add_f32(writer, f"{dst}.cgmlp.proj1.bias", inits[f"{p}.cgmlp.channel_proj1.0.bias"])
        add_f32(writer, f"{dst}.cgmlp.csgu.norm.weight", inits[f"{p}.cgmlp.csgu.norm.weight"])
        add_f32(writer, f"{dst}.cgmlp.csgu.norm.bias", inits[f"{p}.cgmlp.csgu.norm.bias"])
        csgu_conv_w = inits[f"{p}.cgmlp.csgu.conv.weight"].reshape(cgmlp_dim // 2, kernel_size)
        add_f32(writer, f"{dst}.cgmlp.csgu.conv.weight", csgu_conv_w)
        add_f32(writer, f"{dst}.cgmlp.csgu.conv.bias", inits[f"{p}.cgmlp.csgu.conv.bias"])
        add_matrix(writer, f"{dst}.cgmlp.proj2.weight", linears[f"blk.{i}.cgmlp/channel_proj2"], qtype)
        add_f32(writer, f"{dst}.cgmlp.proj2.bias", inits[f"{p}.cgmlp.channel_proj2.bias"])

        # Merge module (depthwise conv fusion + merge_proj)
        dw_fusion_w = inits[f"{p}.depthwise_conv_fusion.weight"].reshape(2 * d_model, kernel_size)
        add_f32(writer, f"{dst}.dw_fusion.weight", dw_fusion_w)
        add_f32(writer, f"{dst}.dw_fusion.bias", inits[f"{p}.depthwise_conv_fusion.bias"])
        add_matrix(writer, f"{dst}.merge_proj.weight", linears[f"blk.{i}.merge_proj"], qtype)
        add_f32(writer, f"{dst}.merge_proj.bias", inits[f"{p}.merge_proj.bias"])

        # Macaron FF2
        add_f32(writer, f"{dst}.norm_ff.weight", inits[f"{p}.norm_ff.weight"])
        add_f32(writer, f"{dst}.norm_ff.bias", inits[f"{p}.norm_ff.bias"])
        add_matrix(writer, f"{dst}.ff.w1.weight", linears[f"blk.{i}.feed_forward/w_1"], qtype)
        add_f32(writer, f"{dst}.ff.w1.bias", inits[f"{p}.feed_forward.w_1.bias"])
        add_matrix(writer, f"{dst}.ff.w2.weight", linears[f"blk.{i}.feed_forward/w_2"], qtype)
        add_f32(writer, f"{dst}.ff.w2.bias", inits[f"{p}.feed_forward.w_2.bias"])

        # Final block norm
        add_f32(writer, f"{dst}.norm_final.weight", inits[f"{p}.norm_final.weight"])
        add_f32(writer, f"{dst}.norm_final.bias", inits[f"{p}.norm_final.bias"])

    # Post-encoder norm + CTC head
    add_f32(writer, "enc.after_norm.weight", inits["m.encoder.after_norm.weight"])
    add_f32(writer, "enc.after_norm.bias", inits["m.encoder.after_norm.bias"])
    add_matrix(writer, "ctc.head.weight", linears["ctc.head"], qtype)
    add_f32(writer, "ctc.head.bias", inits["m.ctc.ctc_lo.bias"])

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(
        f"Wrote {out_path} ({size_mb:.1f} MB, quant={qtype}, "
        f"blocks={n_blocks}, d_model={d_model}, vocab={vocab_size})"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert Dolphin CTC ONNX model to voxasr GGUF")
    ap.add_argument("--onnx", type=Path, required=True, help="Path to model.int8.onnx or model.onnx")
    ap.add_argument("--tokens", type=Path, default=None, help="Path to tokens.txt (defaults to sibling of --onnx)")
    ap.add_argument("--out", type=Path, required=True, help="Output GGUF path")
    ap.add_argument("--type", dest="qtype", choices=["q8_0", "f16", "f32"], default="q8_0")
    args = ap.parse_args()
    tokens_path = args.tokens if args.tokens is not None else args.onnx.parent / "tokens.txt"
    convert(args.onnx, tokens_path, args.out, args.qtype)


if __name__ == "__main__":
    main()
