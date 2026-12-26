#!/usr/bin/env python3
"""Convert Sherpa-ONNX / FunASR Paraformer ONNX + tokens.txt into a single
self-contained GGUF for voxasr (general.architecture = "paraformer").

Supports both dynamically-quantized int8 ONNX (model.int8.onnx with
MatMulInteger) and full-precision ONNX (model.onnx with MatMul), for both
paraformer-en and paraformer-zh.

Usage:
    python3 tools/convert/paraformer_onnx_to_gguf.py \
        --onnx /path/to/model.int8.onnx \
        --tokens /path/to/tokens.txt \
        --out /tmp/paraformer-en-q8_0.gguf \
        --type q8_0
"""

from __future__ import annotations

import argparse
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
    assert arr.ndim == 2, f"{name}: expected 2D matrix, got {arr.shape}"
    if qtype == "q8_0" and arr.shape[1] % 32 == 0:
        q = quantize_q8_0(arr)
        writer.add_tensor(
            name,
            q,
            raw_dtype=gguf.GGMLQuantizationType.Q8_0,
        )
    elif qtype in ("q8_0", "f16"):
        writer.add_tensor(name, arr.astype(np.float16))
    elif qtype == "f32":
        writer.add_tensor(name, arr)
    else:
        raise ValueError(f"unsupported quant type: {qtype}")


def add_f32(writer: gguf.GGUFWriter, name: str, arr: np.ndarray) -> None:
    writer.add_tensor(name, np.ascontiguousarray(arr, dtype=np.float32))


def load_tokens(tokens_path: Path) -> list[str]:
    entries: list[tuple[int, str]] = []
    with open(tokens_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\r\n")
            if not line:
                continue
            parts = line.rsplit(" ", 1)
            assert len(parts) == 2, f"malformed tokens.txt line: {line!r}"
            tok, idx = parts[0], int(parts[1])
            entries.append((idx, tok))
    entries.sort(key=lambda x: x[0])
    for i, (idx, _) in enumerate(entries):
        assert i == idx, f"non-contiguous token id {idx} at position {i}"
    return [tok for _, tok in entries]


class OnnxGraphExtractor:
    """Node-name-agnostic weight extractor for fp32 and dynamic-int8 ONNX."""

    def __init__(self, model: onnx.ModelProto) -> None:
        self.model = model
        self.inits: dict[str, np.ndarray] = {
            t.name: numpy_helper.to_array(t) for t in model.graph.initializer
        }
        self.producer: dict[str, onnx.NodeProto] = {}
        self.consumers: dict[str, list[onnx.NodeProto]] = {}
        for node in model.graph.node:
            for o in node.output:
                self.producer[o] = node
            for i in node.input:
                self.consumers.setdefault(i, []).append(node)

    def dequant_matmul(self, node: onnx.NodeProto) -> np.ndarray:
        """Return linear weight as (out_features, in_features) float32."""
        if node.op_type == "MatMul":
            w = self.inits[node.input[1]].astype(np.float32)
            return np.ascontiguousarray(w.T)
        if node.op_type != "MatMulInteger":
            raise RuntimeError(f"expected MatMul or MatMulInteger, got {node.op_type}")

        wq = self.inits[node.input[1]].astype(np.float32)
        if len(node.input) > 3 and node.input[3] in self.inits:
            wzp = self.inits[node.input[3]].astype(np.float32)
        else:
            wzp = 0.0

        cur = node.output[0]
        w_scale = None
        for _ in range(4):
            cs = self.consumers.get(cur, [])
            if not cs:
                break
            nxt = cs[0]
            if nxt.op_type == "Cast":
                cur = nxt.output[0]
            elif nxt.op_type == "Mul":
                other = nxt.input[1] if nxt.input[0] == cur else nxt.input[0]
                if other in self.inits:
                    w_scale = self.inits[other].astype(np.float32)
                else:
                    pn = self.producer.get(other)
                    if pn and pn.op_type == "Mul":
                        for inp in pn.input:
                            if inp in self.inits:
                                w_scale = self.inits[inp].astype(np.float32)
                                break
                break
            else:
                break
        if w_scale is None:
            raise RuntimeError(f"could not locate weight scale for {node.name}")
        w = (wq - wzp) * w_scale
        return np.ascontiguousarray(w.T)

    def matmul_for_bias(self, bias_name: str) -> np.ndarray:
        """Find the MatMul / MatMulInteger feeding the Add of `bias_name`."""
        add_nodes = [c for c in self.consumers.get(bias_name, []) if c.op_type == "Add"]
        if len(add_nodes) != 1:
            raise RuntimeError(f"{bias_name}: expected 1 Add consumer, got {len(add_nodes)}")
        add = add_nodes[0]
        cur = add.input[1] if add.input[0] == bias_name else add.input[0]
        for _ in range(6):
            pn = self.producer.get(cur)
            if pn is None:
                raise RuntimeError(f"{bias_name}: dead end at {cur}")
            if pn.op_type in ("MatMul", "MatMulInteger"):
                return self.dequant_matmul(pn)
            if pn.op_type == "Cast":
                cur = pn.input[0]
            elif pn.op_type == "Mul":
                picked = None
                for inp in pn.input:
                    ip = self.producer.get(inp)
                    if ip and ip.op_type in ("Cast", "MatMulInteger", "MatMul"):
                        picked = inp
                        break
                if picked is None:
                    raise RuntimeError(f"{bias_name}: cannot trace back through Mul {pn.input}")
                cur = picked
            else:
                raise RuntimeError(f"{bias_name}: unexpected op {pn.op_type}")
        raise RuntimeError(f"{bias_name}: exceeded trace depth")

    def matmul_after_norm_bias(self, norm_bias_name: str) -> np.ndarray:
        """Find the bias-less MatMul / MatMulInteger immediately after a LayerNorm bias Add."""
        add_nodes = [c for c in self.consumers.get(norm_bias_name, []) if c.op_type == "Add"]
        if len(add_nodes) != 1:
            raise RuntimeError(f"{norm_bias_name}: expected 1 Add consumer, got {len(add_nodes)}")
        cur = add_nodes[0].output[0]
        for c in self.consumers.get(cur, []):
            if c.op_type in ("MatMul", "MatMulInteger"):
                return self.dequant_matmul(c)
            if c.op_type == "DynamicQuantizeLinear":
                for c2 in self.consumers.get(c.output[0], []):
                    if c2.op_type == "MatMulInteger":
                        return self.dequant_matmul(c2)
        raise RuntimeError(f"{norm_bias_name}: could not find following MatMul")

    def extract_cif_output(self) -> tuple[np.ndarray, np.ndarray]:
        """Trace forward from predictor.cif_conv1d.weight to find cif_output weight and bias."""
        conv_nodes = [
            c for c in self.consumers.get("predictor.cif_conv1d.weight", []) if c.op_type == "Conv"
        ]
        if len(conv_nodes) != 1:
            raise RuntimeError("could not find predictor.cif_conv1d Conv node")
        cur = conv_nodes[0].output[0]
        weight = None
        bias = None
        for _ in range(12):
            cs = self.consumers.get(cur, [])
            if not cs:
                break
            n = cs[0]
            if n.op_type in ("MatMul", "MatMulInteger"):
                weight = self.dequant_matmul(n)
            elif n.op_type == "Add" and weight is not None:
                for inp in n.input:
                    if inp in self.inits:
                        bias = self.inits[inp].astype(np.float32).reshape(-1)
                        break
            elif n.op_type == "Sigmoid":
                break
            cur = n.output[0]
        if weight is None or bias is None:
            raise RuntimeError("could not extract predictor.cif_output weight/bias")
        return weight, bias


def convert(onnx_path: Path, tokens_path: Path, out_path: Path, qtype: str, model_name: str | None) -> None:
    model = onnx.load(str(onnx_path))
    meta = {kv.key: kv.value for kv in model.metadata_props}

    lfr_m = int(meta.get("lfr_window_size", 7))
    lfr_n = int(meta.get("lfr_window_shift", 6))
    neg_mean = np.array([float(x) for x in meta["neg_mean"].split(",")], dtype=np.float32)
    inv_stddev = np.array([float(x) for x in meta["inv_stddev"].split(",")], dtype=np.float32)

    tokens = load_tokens(tokens_path)
    vocab_size = len(tokens)
    d_input = len(neg_mean)
    assert len(inv_stddev) == d_input
    n_mels = d_input // lfr_m
    assert n_mels * lfr_m == d_input

    ex = OnnxGraphExtractor(model)
    inits = ex.inits

    # Discover layer counts and dimensions
    n_enc0 = sum(1 for k in inits if k.startswith("encoder.model.encoders0.") and k.endswith(".norm1.weight"))
    n_enc = sum(1 for k in inits if k.startswith("encoder.model.encoders.") and k.endswith(".norm1.weight"))
    n_dec = sum(1 for k in inits if k.startswith("decoder.model.decoders.") and k.endswith(".norm1.weight"))
    n_dec3 = sum(1 for k in inits if k.startswith("decoder.model.decoders3.") and k.endswith(".norm1.weight"))
    assert n_enc0 == 1 and n_enc > 0, f"unexpected encoder counts: enc0={n_enc0}, enc={n_enc}"
    assert n_dec > 0 and n_dec3 == 1, f"unexpected decoder counts: dec={n_dec}, dec3={n_dec3}"

    d_model = int(inits["encoder.model.after_norm.weight"].shape[0])
    d_ff = int(inits["encoder.model.encoders0.0.feed_forward.w_1.bias"].shape[0])
    enc_kernel = int(inits["encoder.model.encoders0.0.self_attn.fsmn_block.weight"].shape[2])
    dec_d_model = int(inits["decoder.model.after_norm.weight"].shape[0])
    dec_d_ff = int(inits["decoder.model.decoders.0.feed_forward.w_1.bias"].shape[0])
    dec_kernel = int(inits["decoder.model.decoders.0.self_attn.fsmn_block.weight"].shape[2])
    assert dec_d_model == d_model, f"encoder/decoder d_model mismatch: {d_model} vs {dec_d_model}"

    # Paraformer-large uses 4 attention heads (dk = 128 for d_model = 512).
    n_heads = 4
    assert d_model % n_heads == 0

    name = model_name or onnx_path.parent.name
    writer = gguf.GGUFWriter(str(out_path), arch="paraformer")
    writer.add_name(name)

    # Frontend metadata (matches SenseVoice KaldiFbank keys)
    writer.add_string("stt.frontend.type", "kaldi_fbank_lfr")
    writer.add_uint32("stt.frontend.sample_rate", 16000)
    writer.add_uint32("stt.frontend.num_mels", n_mels)
    writer.add_uint32("stt.frontend.win_length", 400)
    writer.add_uint32("stt.frontend.hop_length", 160)
    writer.add_string("stt.frontend.window", "hamming")
    writer.add_bool("stt.frontend.snip_edges", True)
    writer.add_float32("stt.frontend.dither", 0.0)
    writer.add_bool("stt.frontend.upscale_samples", True)
    writer.add_uint32("stt.frontend.lfr_m", lfr_m)
    writer.add_uint32("stt.frontend.lfr_n", lfr_n)

    # Paraformer architecture metadata
    writer.add_uint32("stt.paraformer.encoder.n_blocks", n_enc0 + n_enc)
    writer.add_uint32("stt.paraformer.encoder.d_input", d_input)
    writer.add_uint32("stt.paraformer.encoder.d_model", d_model)
    writer.add_uint32("stt.paraformer.encoder.n_heads", n_heads)
    writer.add_uint32("stt.paraformer.encoder.d_ff", d_ff)
    writer.add_uint32("stt.paraformer.encoder.kernel_size", enc_kernel)
    writer.add_uint32("stt.paraformer.decoder.n_blocks", n_dec)
    writer.add_uint32("stt.paraformer.decoder.n_final_blocks", n_dec3)
    writer.add_uint32("stt.paraformer.decoder.d_model", dec_d_model)
    writer.add_uint32("stt.paraformer.decoder.n_heads", n_heads)
    writer.add_uint32("stt.paraformer.decoder.d_ff", dec_d_ff)
    writer.add_uint32("stt.paraformer.decoder.kernel_size", dec_kernel)
    writer.add_float32("stt.paraformer.cif.threshold", 1.0)
    writer.add_float32("stt.paraformer.cif.tail_threshold", 0.45)
    writer.add_float32("stt.paraformer.layer_norm_eps", 1e-12)

    # Tokenizer metadata
    writer.add_token_list(tokens)
    blank_id = tokens.index("<blank>") if "<blank>" in tokens else 0
    bos_id = tokens.index("<s>") if "<s>" in tokens else 1
    eos_id = tokens.index("</s>") if "</s>" in tokens else 2
    unk_id = tokens.index("<unk>") if "<unk>" in tokens else vocab_size - 1
    writer.add_uint32("tokenizer.ggml.blank_token_id", blank_id)
    writer.add_uint32("tokenizer.ggml.bos_token_id", bos_id)
    writer.add_uint32("tokenizer.ggml.eos_token_id", eos_id)
    writer.add_uint32("tokenizer.ggml.unk_token_id", unk_id)

    # Frontend CMVN
    add_f32(writer, "frontend.cmvn.shift", neg_mean)
    add_f32(writer, "frontend.cmvn.scale", inv_stddev)

    # Helper for SANM encoder layer
    def write_enc_layer(src_prefix: str, dst_prefix: str) -> None:
        add_f32(writer, f"{dst_prefix}.norm_attn.weight", inits[f"{src_prefix}.norm1.weight"])
        add_f32(writer, f"{dst_prefix}.norm_attn.bias", inits[f"{src_prefix}.norm1.bias"])
        qkv_b = f"{src_prefix}.self_attn.linear_q_k_v.bias"
        add_matrix(writer, f"{dst_prefix}.attn.qkv.weight", ex.matmul_for_bias(qkv_b), qtype)
        add_f32(writer, f"{dst_prefix}.attn.qkv.bias", inits[qkv_b])
        out_b = f"{src_prefix}.self_attn.linear_out.bias"
        add_matrix(writer, f"{dst_prefix}.attn.out.weight", ex.matmul_for_bias(out_b), qtype)
        add_f32(writer, f"{dst_prefix}.attn.out.bias", inits[out_b])
        add_f32(writer, f"{dst_prefix}.attn.fsmn.weight", inits[f"{src_prefix}.self_attn.fsmn_block.weight"])
        add_f32(writer, f"{dst_prefix}.norm_ffn.weight", inits[f"{src_prefix}.norm2.weight"])
        add_f32(writer, f"{dst_prefix}.norm_ffn.bias", inits[f"{src_prefix}.norm2.bias"])
        fc1_b = f"{src_prefix}.feed_forward.w_1.bias"
        add_matrix(writer, f"{dst_prefix}.ffn.fc1.weight", ex.matmul_for_bias(fc1_b), qtype)
        add_f32(writer, f"{dst_prefix}.ffn.fc1.bias", inits[fc1_b])
        fc2_b = f"{src_prefix}.feed_forward.w_2.bias"
        add_matrix(writer, f"{dst_prefix}.ffn.fc2.weight", ex.matmul_for_bias(fc2_b), qtype)
        add_f32(writer, f"{dst_prefix}.ffn.fc2.bias", inits[fc2_b])

    write_enc_layer("encoder.model.encoders0.0", "enc.encoders0.0")
    for i in range(n_enc):
        write_enc_layer(f"encoder.model.encoders.{i}", f"enc.encoders.{i}")
    add_f32(writer, "enc.after_norm.weight", inits["encoder.model.after_norm.weight"])
    add_f32(writer, "enc.after_norm.bias", inits["encoder.model.after_norm.bias"])

    # CIF predictor
    # cif_conv1d.weight is [out_ch, in_ch, 3] -> flatten to [out_ch, in_ch * 3] for im2col_k3 + matmul.
    cif_conv_w = inits["predictor.cif_conv1d.weight"].astype(np.float32)
    assert cif_conv_w.shape == (d_model, d_model, 3), f"unexpected cif_conv1d shape {cif_conv_w.shape}"
    add_matrix(writer, "cif.conv.weight", cif_conv_w.reshape(d_model, d_model * 3), qtype)
    add_f32(writer, "cif.conv.bias", inits["predictor.cif_conv1d.bias"])
    cif_out_w, cif_out_b = ex.extract_cif_output()
    assert cif_out_w.shape == (1, d_model) and cif_out_b.shape == (1,)
    add_f32(writer, "cif.out.weight", cif_out_w)
    add_f32(writer, "cif.out.bias", cif_out_b)

    # SANM decoder layers (decoders.0..n_dec-1)
    for i in range(n_dec):
        sp = f"decoder.model.decoders.{i}"
        dp = f"dec.decoders.{i}"
        add_f32(writer, f"{dp}.norm1.weight", inits[f"{sp}.norm1.weight"])
        add_f32(writer, f"{dp}.norm1.bias", inits[f"{sp}.norm1.bias"])
        fc1_b = f"{sp}.feed_forward.w_1.bias"
        add_matrix(writer, f"{dp}.ffn.fc1.weight", ex.matmul_for_bias(fc1_b), qtype)
        add_f32(writer, f"{dp}.ffn.fc1.bias", inits[fc1_b])
        ffn_norm_b = f"{sp}.feed_forward.norm.bias"
        add_f32(writer, f"{dp}.ffn.norm.weight", inits[f"{sp}.feed_forward.norm.weight"])
        add_f32(writer, f"{dp}.ffn.norm.bias", inits[ffn_norm_b])
        add_matrix(writer, f"{dp}.ffn.fc2.weight", ex.matmul_after_norm_bias(ffn_norm_b), qtype)

        add_f32(writer, f"{dp}.norm2.weight", inits[f"{sp}.norm2.weight"])
        add_f32(writer, f"{dp}.norm2.bias", inits[f"{sp}.norm2.bias"])
        add_f32(writer, f"{dp}.attn.fsmn.weight", inits[f"{sp}.self_attn.fsmn_block.weight"])

        add_f32(writer, f"{dp}.norm3.weight", inits[f"{sp}.norm3.weight"])
        add_f32(writer, f"{dp}.norm3.bias", inits[f"{sp}.norm3.bias"])
        q_b = f"{sp}.src_attn.linear_q.bias"
        add_matrix(writer, f"{dp}.cross.q.weight", ex.matmul_for_bias(q_b), qtype)
        add_f32(writer, f"{dp}.cross.q.bias", inits[q_b])
        kv_b = f"{sp}.src_attn.linear_k_v.bias"
        add_matrix(writer, f"{dp}.cross.kv.weight", ex.matmul_for_bias(kv_b), qtype)
        add_f32(writer, f"{dp}.cross.kv.bias", inits[kv_b])
        co_b = f"{sp}.src_attn.linear_out.bias"
        add_matrix(writer, f"{dp}.cross.out.weight", ex.matmul_for_bias(co_b), qtype)
        add_f32(writer, f"{dp}.cross.out.bias", inits[co_b])

    # Final FFN-only decoder layer (decoders3.0)
    sp = "decoder.model.decoders3.0"
    dp = "dec.decoders3.0"
    add_f32(writer, f"{dp}.norm1.weight", inits[f"{sp}.norm1.weight"])
    add_f32(writer, f"{dp}.norm1.bias", inits[f"{sp}.norm1.bias"])
    fc1_b = f"{sp}.feed_forward.w_1.bias"
    add_matrix(writer, f"{dp}.ffn.fc1.weight", ex.matmul_for_bias(fc1_b), qtype)
    add_f32(writer, f"{dp}.ffn.fc1.bias", inits[fc1_b])
    ffn_norm_b = f"{sp}.feed_forward.norm.bias"
    add_f32(writer, f"{dp}.ffn.norm.weight", inits[f"{sp}.feed_forward.norm.weight"])
    add_f32(writer, f"{dp}.ffn.norm.bias", inits[ffn_norm_b])
    add_matrix(writer, f"{dp}.ffn.fc2.weight", ex.matmul_after_norm_bias(ffn_norm_b), qtype)

    # Decoder output norm and projection
    add_f32(writer, "dec.after_norm.weight", inits["decoder.model.after_norm.weight"])
    add_f32(writer, "dec.after_norm.bias", inits["decoder.model.after_norm.bias"])
    out_b = "decoder.model.output_layer.bias"
    out_w = ex.matmul_for_bias(out_b)
    assert out_w.shape == (vocab_size, dec_d_model), f"output_layer shape {out_w.shape} vs vocab {vocab_size}"
    add_matrix(writer, "dec.output.weight", out_w, qtype)
    add_f32(writer, "dec.output.bias", inits[out_b])

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(
        f"Wrote {out_path} ({size_mb:.1f} MB, quant={qtype}, "
        f"enc={n_enc0 + n_enc}, dec={n_dec}+{n_dec3}, vocab={vocab_size})"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert Sherpa-ONNX Paraformer to GGUF")
    ap.add_argument("--onnx", type=Path, required=True, help="Path to model.int8.onnx or model.onnx")
    ap.add_argument("--tokens", type=Path, required=True, help="Path to tokens.txt")
    ap.add_argument("--out", type=Path, required=True, help="Output GGUF path")
    ap.add_argument("--type", dest="qtype", choices=["q8_0", "f16", "f32"], default="q8_0")
    ap.add_argument("--name", type=str, default=None, help="Optional general.name metadata")
    args = ap.parse_args()
    convert(args.onnx, args.tokens, args.out, args.qtype, args.name)


if __name__ == "__main__":
    main()
