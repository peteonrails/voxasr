#!/usr/bin/env python3
"""Convert NVIDIA Canary-1B-v2 (.nemo tar archive) into a self-contained GGUF
for voxasr (`general.architecture = "canary"`).

No `nemo_toolkit` installation is required: `.nemo` is a standard tar archive
containing `model_config.yaml`, `model_weights.ckpt`, and the SentencePiece
`.vocab` file.

Usage:
    python3 tools/convert/canary_nemo_to_gguf.py \
        --nemo /path/to/canary-1b-v2.nemo \
        --out /path/to/canary-1b-v2-q8_0.gguf \
        --type q8_0
"""

from __future__ import annotations

import argparse
import os
import tarfile
from pathlib import Path
from typing import Any

import gguf
import numpy as np
import torch
import yaml


CANARY_V2_LANGUAGES = [
    "bg", "hr", "cs", "da", "nl", "en", "et", "fi", "fr", "de",
    "el", "hu", "it", "lv", "lt", "mt", "pl", "pt", "ro", "sk",
    "sl", "es", "sv", "ru", "uk",
]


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


def to_np(sd: dict[str, torch.Tensor], key: str) -> np.ndarray:
    return np.ascontiguousarray(sd[key].detach().cpu().to(torch.float32).numpy())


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


def add_conv(writer: gguf.GGUFWriter, name: str, arr: np.ndarray, qtype: str) -> None:
    """Keep 1D pointwise conv weights in F16 (or F32 when --type f32)."""
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    if qtype == "f32":
        writer.add_tensor(name, arr)
    else:
        writer.add_tensor(name, arr.astype(np.float16))


def add_f32(writer: gguf.GGUFWriter, name: str, arr: np.ndarray) -> None:
    writer.add_tensor(name, np.ascontiguousarray(arr, dtype=np.float32))


def find_tar_member(tf: tarfile.TarFile, target_name: str) -> tarfile.TarInfo:
    base = target_name.removeprefix("nemo:")
    for m in tf.getmembers():
        clean = m.name.lstrip("./")
        if clean == base or os.path.basename(clean) == base:
            return m
    raise FileNotFoundError(f"member {target_name!r} not found in .nemo archive")


def load_vocab_from_nemo(tf: tarfile.TarFile, cfg: dict[str, Any]) -> list[str]:
    tok_cfg = cfg["tokenizer"]
    spe_vocab_name = tok_cfg.get("spe_tokenizer_vocab")
    if not spe_vocab_name:
        raise ValueError("model_config.yaml missing tokenizer.spe_tokenizer_vocab")
    member = find_tar_member(tf, spe_vocab_name)
    f = tf.extractfile(member)
    assert f is not None
    raw = f.read().decode("utf-8")
    tokens: list[str] = []
    for line in raw.splitlines():
        if not line:
            continue
        piece = line.split("\t", 1)[0]
        tokens.append(piece)
    return tokens


def token_id(vocab: list[str], piece: str) -> int:
    try:
        return vocab.index(piece)
    except ValueError as exc:
        raise ValueError(f"special token {piece!r} not found in vocabulary") from exc


def convert(nemo_path: Path, out_path: Path, qtype: str, model_name: str) -> None:
    print(f"Opening {nemo_path} ...")
    with tarfile.open(str(nemo_path), "r:*") as tf:
        cfg_member = find_tar_member(tf, "model_config.yaml")
        cfg_file = tf.extractfile(cfg_member)
        assert cfg_file is not None
        cfg = yaml.safe_load(cfg_file.read())

        vocab = load_vocab_from_nemo(tf, cfg)
        print(f"Loaded vocabulary: {len(vocab)} tokens")

        ckpt_member = find_tar_member(tf, "model_weights.ckpt")
        ckpt_file = tf.extractfile(ckpt_member)
        assert ckpt_file is not None
        print(f"Loading model_weights.ckpt ({ckpt_member.size / (1 << 20):.1f} MiB) ...")
        sd: dict[str, torch.Tensor] = torch.load(ckpt_file, map_location="cpu", weights_only=True)

    pre = cfg["preprocessor"]
    enc = cfg["encoder"]
    dec = cfg["transf_decoder"]["config_dict"]

    sample_rate = int(pre.get("sample_rate", 16000))
    n_fft = int(pre.get("n_fft", 512))
    win_length = int(round(float(pre.get("window_size", 0.025)) * sample_rate))
    hop_length = int(round(float(pre.get("window_stride", 0.01)) * sample_rate))
    n_mels = int(pre.get("features", 128))
    f_min = float(pre.get("lowfreq", 0.0))
    f_max = float(pre.get("highfreq") or (sample_rate / 2.0))
    preemph = float(pre.get("preemph", 0.97))
    normalize = str(pre.get("normalize", "per_feature"))
    window = str(pre.get("window", "hann"))

    enc_layers = int(enc["n_layers"])
    enc_d = int(enc["d_model"])
    enc_heads = int(enc["n_heads"])
    enc_d_ff = enc_d * int(enc.get("ff_expansion_factor", 4))
    enc_kconv = int(enc["conv_kernel_size"])
    enc_sub_factor = int(enc["subsampling_factor"])
    enc_sub_channels = int(enc["subsampling_conv_channels"])
    enc_use_bias = "encoder.layers.0.feed_forward1.linear1.bias" in sd

    dec_layers = int(dec["num_layers"])
    dec_d = int(dec["hidden_size"])
    dec_d_ff = int(dec["inner_size"])
    dec_heads = int(dec["num_attention_heads"])
    dec_max_seq = int(dec["max_sequence_length"])
    dec_act = str(dec.get("hidden_act", "relu"))

    emb_w = to_np(sd, "transf_decoder._embedding.token_embedding.weight")
    head_w = to_np(sd, "log_softmax.mlp.layer0.weight")
    head_b = to_np(sd, "log_softmax.mlp.layer0.bias")
    assert emb_w.shape == (len(vocab), dec_d), f"embedding shape {emb_w.shape} != ({len(vocab)}, {dec_d})"
    tied_weights = bool(np.array_equal(emb_w, head_w))
    has_enc_dec_proj = "encoder_decoder_proj.weight" in sd

    print(
        f"Encoder: {enc_layers}L d={enc_d} h={enc_heads} ff={enc_d_ff} k={enc_kconv} "
        f"sub={enc_sub_factor}x/{enc_sub_channels}ch bias={enc_use_bias}"
    )
    print(
        f"Decoder: {dec_layers}L d={dec_d} h={dec_heads} ff={dec_d_ff} "
        f"max_seq={dec_max_seq} act={dec_act} tied={tied_weights} proj={has_enc_dec_proj}"
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = gguf.GGUFWriter(str(out_path), arch="canary")
    writer.add_name(model_name)

    # Frontend metadata
    writer.add_uint32("stt.frontend.sample_rate", sample_rate)
    writer.add_uint32("stt.frontend.n_fft", n_fft)
    writer.add_uint32("stt.frontend.win_length", win_length)
    writer.add_uint32("stt.frontend.hop_length", hop_length)
    writer.add_uint32("stt.frontend.num_mels", n_mels)
    writer.add_float32("stt.frontend.f_min", f_min)
    writer.add_float32("stt.frontend.f_max", f_max)
    writer.add_float32("stt.frontend.pre_emphasis", preemph)
    writer.add_string("stt.frontend.normalize", normalize)
    writer.add_string("stt.frontend.window", window)

    # Encoder metadata
    writer.add_uint32("stt.canary.encoder.n_layers", enc_layers)
    writer.add_uint32("stt.canary.encoder.d_model", enc_d)
    writer.add_uint32("stt.canary.encoder.n_heads", enc_heads)
    writer.add_uint32("stt.canary.encoder.d_ff", enc_d_ff)
    writer.add_uint32("stt.canary.encoder.conv_kernel", enc_kconv)
    writer.add_uint32("stt.canary.encoder.subsampling_factor", enc_sub_factor)
    writer.add_uint32("stt.canary.encoder.subsampling_channels", enc_sub_channels)
    writer.add_bool("stt.canary.encoder.use_bias", enc_use_bias)

    # Decoder & head metadata
    writer.add_uint32("stt.canary.decoder.n_layers", dec_layers)
    writer.add_uint32("stt.canary.decoder.hidden_size", dec_d)
    writer.add_uint32("stt.canary.decoder.inner_size", dec_d_ff)
    writer.add_uint32("stt.canary.decoder.n_heads", dec_heads)
    writer.add_uint32("stt.canary.decoder.max_seq_len", dec_max_seq)
    writer.add_string("stt.canary.decoder.activation", dec_act)
    writer.add_bool("stt.canary.head.tied_weights", tied_weights)

    # Tokenizer & special prompt token IDs
    writer.add_token_list(vocab)
    writer.add_uint32("tokenizer.ggml.unknown_token_id", token_id(vocab, "<unk>"))
    writer.add_uint32("tokenizer.ggml.padding_token_id", token_id(vocab, "<pad>"))
    writer.add_uint32("tokenizer.ggml.eos_token_id", token_id(vocab, "<|endoftext|>"))
    writer.add_uint32("tokenizer.ggml.bos_token_id", token_id(vocab, "<|startoftranscript|>"))

    writer.add_uint32("stt.canary.prompt.startofcontext_id", token_id(vocab, "<|startofcontext|>"))
    writer.add_uint32("stt.canary.prompt.startoftranscript_id", token_id(vocab, "<|startoftranscript|>"))
    writer.add_uint32("stt.canary.prompt.emo_undefined_id", token_id(vocab, "<|emo:undefined|>"))
    writer.add_uint32("stt.canary.prompt.pnc_id", token_id(vocab, "<|pnc|>"))
    writer.add_uint32("stt.canary.prompt.nopnc_id", token_id(vocab, "<|nopnc|>"))
    writer.add_uint32("stt.canary.prompt.itn_id", token_id(vocab, "<|itn|>"))
    writer.add_uint32("stt.canary.prompt.noitn_id", token_id(vocab, "<|noitn|>"))
    writer.add_uint32("stt.canary.prompt.timestamp_id", token_id(vocab, "<|timestamp|>"))
    writer.add_uint32("stt.canary.prompt.notimestamp_id", token_id(vocab, "<|notimestamp|>"))
    writer.add_uint32("stt.canary.prompt.diarize_id", token_id(vocab, "<|diarize|>"))
    writer.add_uint32("stt.canary.prompt.nodiarize_id", token_id(vocab, "<|nodiarize|>"))
    writer.add_string("stt.canary.prompt.default_source_lang", "en")
    writer.add_string("stt.canary.prompt.default_target_lang", "en")
    writer.add_array("stt.canary.languages", CANARY_V2_LANGUAGES)

    # Frontend tables (exact NeMo mel filterbank & Hann window)
    if "preprocessor.featurizer.fb" in sd:
        fb = to_np(sd, "preprocessor.featurizer.fb")
        if fb.ndim == 3 and fb.shape[0] == 1:
            fb = fb[0]
        add_f32(writer, "frontend.mel_filterbank", fb)
    if "preprocessor.featurizer.window" in sd:
        add_f32(writer, "frontend.window", to_np(sd, "preprocessor.featurizer.window"))

    # Encoder subsampler (kept in F32)
    for idx in (0, 2, 3, 5, 6):
        add_f32(writer, f"enc.pre_encode.conv.{idx}.weight", to_np(sd, f"encoder.pre_encode.conv.{idx}.weight"))
        add_f32(writer, f"enc.pre_encode.conv.{idx}.bias", to_np(sd, f"encoder.pre_encode.conv.{idx}.bias"))
    add_f32(writer, "enc.pre_encode.out.weight", to_np(sd, "encoder.pre_encode.out.weight"))
    add_f32(writer, "enc.pre_encode.out.bias", to_np(sd, "encoder.pre_encode.out.bias"))

    # FastConformer encoder layers
    for i in range(enc_layers):
        s = f"encoder.layers.{i}"
        d = f"enc.blocks.{i}"

        # FF1
        add_f32(writer, f"{d}.norm_ff1.weight", to_np(sd, f"{s}.norm_feed_forward1.weight"))
        add_f32(writer, f"{d}.norm_ff1.bias", to_np(sd, f"{s}.norm_feed_forward1.bias"))
        add_matrix(writer, f"{d}.ff1.linear1.weight", to_np(sd, f"{s}.feed_forward1.linear1.weight"), qtype)
        add_matrix(writer, f"{d}.ff1.linear2.weight", to_np(sd, f"{s}.feed_forward1.linear2.weight"), qtype)
        if enc_use_bias:
            add_f32(writer, f"{d}.ff1.linear1.bias", to_np(sd, f"{s}.feed_forward1.linear1.bias"))
            add_f32(writer, f"{d}.ff1.linear2.bias", to_np(sd, f"{s}.feed_forward1.linear2.bias"))

        # Self-attention: keep Q, K, V weights adjacent and same-dtype for zero-copy load::mat_from
        add_f32(writer, f"{d}.norm_attn.weight", to_np(sd, f"{s}.norm_self_att.weight"))
        add_f32(writer, f"{d}.norm_attn.bias", to_np(sd, f"{s}.norm_self_att.bias"))
        add_matrix(writer, f"{d}.attn.linear_q.weight", to_np(sd, f"{s}.self_attn.linear_q.weight"), qtype)
        add_matrix(writer, f"{d}.attn.linear_k.weight", to_np(sd, f"{s}.self_attn.linear_k.weight"), qtype)
        add_matrix(writer, f"{d}.attn.linear_v.weight", to_np(sd, f"{s}.self_attn.linear_v.weight"), qtype)
        if enc_use_bias:
            add_f32(writer, f"{d}.attn.linear_q.bias", to_np(sd, f"{s}.self_attn.linear_q.bias"))
            add_f32(writer, f"{d}.attn.linear_k.bias", to_np(sd, f"{s}.self_attn.linear_k.bias"))
            add_f32(writer, f"{d}.attn.linear_v.bias", to_np(sd, f"{s}.self_attn.linear_v.bias"))
        add_matrix(writer, f"{d}.attn.linear_out.weight", to_np(sd, f"{s}.self_attn.linear_out.weight"), qtype)
        if enc_use_bias:
            add_f32(writer, f"{d}.attn.linear_out.bias", to_np(sd, f"{s}.self_attn.linear_out.bias"))
        add_matrix(writer, f"{d}.attn.linear_pos.weight", to_np(sd, f"{s}.self_attn.linear_pos.weight"), qtype)
        add_f32(writer, f"{d}.attn.pos_bias_u", to_np(sd, f"{s}.self_attn.pos_bias_u"))
        add_f32(writer, f"{d}.attn.pos_bias_v", to_np(sd, f"{s}.self_attn.pos_bias_v"))

        # Conv module (keep convs & batch norm in F16/F32)
        add_f32(writer, f"{d}.norm_conv.weight", to_np(sd, f"{s}.norm_conv.weight"))
        add_f32(writer, f"{d}.norm_conv.bias", to_np(sd, f"{s}.norm_conv.bias"))
        add_conv(writer, f"{d}.conv.pointwise1.weight", to_np(sd, f"{s}.conv.pointwise_conv1.weight"), qtype)
        if enc_use_bias:
            add_f32(writer, f"{d}.conv.pointwise1.bias", to_np(sd, f"{s}.conv.pointwise_conv1.bias"))
        add_f32(writer, f"{d}.conv.depthwise.weight", to_np(sd, f"{s}.conv.depthwise_conv.weight"))
        if enc_use_bias:
            add_f32(writer, f"{d}.conv.depthwise.bias", to_np(sd, f"{s}.conv.depthwise_conv.bias"))
        add_f32(writer, f"{d}.conv.bn.weight", to_np(sd, f"{s}.conv.batch_norm.weight"))
        add_f32(writer, f"{d}.conv.bn.bias", to_np(sd, f"{s}.conv.batch_norm.bias"))
        add_f32(writer, f"{d}.conv.bn.running_mean", to_np(sd, f"{s}.conv.batch_norm.running_mean"))
        add_f32(writer, f"{d}.conv.bn.running_var", to_np(sd, f"{s}.conv.batch_norm.running_var"))
        add_conv(writer, f"{d}.conv.pointwise2.weight", to_np(sd, f"{s}.conv.pointwise_conv2.weight"), qtype)
        if enc_use_bias:
            add_f32(writer, f"{d}.conv.pointwise2.bias", to_np(sd, f"{s}.conv.pointwise_conv2.bias"))

        # FF2
        add_f32(writer, f"{d}.norm_ff2.weight", to_np(sd, f"{s}.norm_feed_forward2.weight"))
        add_f32(writer, f"{d}.norm_ff2.bias", to_np(sd, f"{s}.norm_feed_forward2.bias"))
        add_matrix(writer, f"{d}.ff2.linear1.weight", to_np(sd, f"{s}.feed_forward2.linear1.weight"), qtype)
        add_matrix(writer, f"{d}.ff2.linear2.weight", to_np(sd, f"{s}.feed_forward2.linear2.weight"), qtype)
        if enc_use_bias:
            add_f32(writer, f"{d}.ff2.linear1.bias", to_np(sd, f"{s}.feed_forward2.linear1.bias"))
            add_f32(writer, f"{d}.ff2.linear2.bias", to_np(sd, f"{s}.feed_forward2.linear2.bias"))

        # Output norm
        add_f32(writer, f"{d}.norm_out.weight", to_np(sd, f"{s}.norm_out.weight"))
        add_f32(writer, f"{d}.norm_out.bias", to_np(sd, f"{s}.norm_out.bias"))

    # Optional encoder-to-decoder projection (absent when enc_d == dec_d)
    if has_enc_dec_proj:
        add_matrix(writer, "enc_dec_proj.weight", to_np(sd, "encoder_decoder_proj.weight"), qtype)
        add_f32(writer, "enc_dec_proj.bias", to_np(sd, "encoder_decoder_proj.bias"))

    # Decoder embeddings & positional encodings
    add_matrix(writer, "dec.embed.token.weight", emb_w, qtype)
    add_f32(writer, "dec.embed.pos_enc", to_np(sd, "transf_decoder._embedding.position_embedding.pos_enc"))
    add_f32(writer, "dec.embed.norm.weight", to_np(sd, "transf_decoder._embedding.layer_norm.weight"))
    add_f32(writer, "dec.embed.norm.bias", to_np(sd, "transf_decoder._embedding.layer_norm.bias"))

    # Transformer decoder layers
    for i in range(dec_layers):
        s = f"transf_decoder._decoder.layers.{i}"
        d = f"dec.blocks.{i}"

        # Self-attention (keep K and V weights adjacent and same-dtype for zero-copy stacking)
        add_f32(writer, f"{d}.norm_self.weight", to_np(sd, f"{s}.layer_norm_1.weight"))
        add_f32(writer, f"{d}.norm_self.bias", to_np(sd, f"{s}.layer_norm_1.bias"))
        add_matrix(writer, f"{d}.self_attn.q.weight", to_np(sd, f"{s}.first_sub_layer.query_net.weight"), qtype)
        add_matrix(writer, f"{d}.self_attn.k.weight", to_np(sd, f"{s}.first_sub_layer.key_net.weight"), qtype)
        add_matrix(writer, f"{d}.self_attn.v.weight", to_np(sd, f"{s}.first_sub_layer.value_net.weight"), qtype)
        add_f32(writer, f"{d}.self_attn.q.bias", to_np(sd, f"{s}.first_sub_layer.query_net.bias"))
        add_f32(writer, f"{d}.self_attn.k.bias", to_np(sd, f"{s}.first_sub_layer.key_net.bias"))
        add_f32(writer, f"{d}.self_attn.v.bias", to_np(sd, f"{s}.first_sub_layer.value_net.bias"))
        add_matrix(writer, f"{d}.self_attn.out.weight", to_np(sd, f"{s}.first_sub_layer.out_projection.weight"), qtype)
        add_f32(writer, f"{d}.self_attn.out.bias", to_np(sd, f"{s}.first_sub_layer.out_projection.bias"))

        # Cross-attention (keep K and V weights adjacent and same-dtype for zero-copy stacking)
        add_f32(writer, f"{d}.norm_cross.weight", to_np(sd, f"{s}.layer_norm_2.weight"))
        add_f32(writer, f"{d}.norm_cross.bias", to_np(sd, f"{s}.layer_norm_2.bias"))
        add_matrix(writer, f"{d}.cross_attn.q.weight", to_np(sd, f"{s}.second_sub_layer.query_net.weight"), qtype)
        add_matrix(writer, f"{d}.cross_attn.k.weight", to_np(sd, f"{s}.second_sub_layer.key_net.weight"), qtype)
        add_matrix(writer, f"{d}.cross_attn.v.weight", to_np(sd, f"{s}.second_sub_layer.value_net.weight"), qtype)
        add_f32(writer, f"{d}.cross_attn.q.bias", to_np(sd, f"{s}.second_sub_layer.query_net.bias"))
        add_f32(writer, f"{d}.cross_attn.k.bias", to_np(sd, f"{s}.second_sub_layer.key_net.bias"))
        add_f32(writer, f"{d}.cross_attn.v.bias", to_np(sd, f"{s}.second_sub_layer.value_net.bias"))
        add_matrix(writer, f"{d}.cross_attn.out.weight", to_np(sd, f"{s}.second_sub_layer.out_projection.weight"), qtype)
        add_f32(writer, f"{d}.cross_attn.out.bias", to_np(sd, f"{s}.second_sub_layer.out_projection.bias"))

        # Feed-forward
        add_f32(writer, f"{d}.norm_ff.weight", to_np(sd, f"{s}.layer_norm_3.weight"))
        add_f32(writer, f"{d}.norm_ff.bias", to_np(sd, f"{s}.layer_norm_3.bias"))
        add_matrix(writer, f"{d}.ff.dense_in.weight", to_np(sd, f"{s}.third_sub_layer.dense_in.weight"), qtype)
        add_f32(writer, f"{d}.ff.dense_in.bias", to_np(sd, f"{s}.third_sub_layer.dense_in.bias"))
        add_matrix(writer, f"{d}.ff.dense_out.weight", to_np(sd, f"{s}.third_sub_layer.dense_out.weight"), qtype)
        add_f32(writer, f"{d}.ff.dense_out.bias", to_np(sd, f"{s}.third_sub_layer.dense_out.bias"))

    # Final norm & head
    add_f32(writer, "dec.final_norm.weight", to_np(sd, "transf_decoder._decoder.final_layer_norm.weight"))
    add_f32(writer, "dec.final_norm.bias", to_np(sd, "transf_decoder._decoder.final_layer_norm.bias"))
    if not tied_weights:
        add_matrix(writer, "head.weight", head_w, qtype)
    add_f32(writer, "head.bias", head_b)

    print(f"Writing {out_path} ({qtype}) ...")
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    size_mb = out_path.stat().st_size / (1 << 20)
    print(f"Done: {out_path} ({size_mb:.1f} MiB)")


def main() -> None:
    p = argparse.ArgumentParser(description="Convert NVIDIA Canary-1B-v2 .nemo to voxasr GGUF")
    p.add_argument("--nemo", required=True, type=Path, help="Path to canary-1b-v2.nemo")
    p.add_argument("--out", required=True, type=Path, help="Output .gguf path")
    p.add_argument("--type", default="q8_0", choices=["q8_0", "f16", "f32"], help="Weight quantization type (default: q8_0)")
    p.add_argument("--name", default="nvidia-canary-1b-v2", help="Model name metadata")
    args = p.parse_args()
    convert(args.nemo, args.out, args.type, args.name)


if __name__ == "__main__":
    main()
