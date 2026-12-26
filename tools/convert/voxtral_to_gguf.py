#!/usr/bin/env python3
"""Mistral Voxtral Mini (Hugging Face safetensors) to GGUF.

Stream-converts `mistralai/Voxtral-Mini-3B-2507` (Apache-2.0) — Whisper-large-v3
128-mel audio encoder, 2-layer GELU multimodal projector, and Ministral 3B GQA
decoder with Tekken BPE tokenizer — into a single self-contained GGUF file
(`general.architecture = "voxtral"`).

Tensors are streamed one at a time directly from safetensors shards to the GGUF
file so peak RAM stays modest even for 4.7B-parameter checkpoints.

Usage:
  python3 voxtral_to_gguf.py <model_dir> <out.gguf> [--type q8_0|f16|f32]
"""

import argparse
import base64
import json
import math
import os
import struct
import sys

import numpy as np
import gguf


# Standard GPT-2 byte-to-unicode bijection so arbitrary Tekken token bytes can
# be stored losslessly as UTF-8 strings in `tokenizer.ggml.tokens`.
def bytes_to_unicode():
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def whisper_mel_filters(n_mels=128, n_fft=400, sample_rate=16000):
    """Slaney-scale area-normalized mel filterbank matching Whisper / librosa."""
    n_freqs = n_fft // 2 + 1
    f_min = 0.0
    f_max = sample_rate / 2.0

    f_sp = 200.0 / 3.0
    min_log_hz = 1000.0
    min_log_mel = (min_log_hz - f_min) / f_sp
    logstep = math.log(6.4) / 27.0

    def hz_to_mel(hz):
        if hz >= min_log_hz:
            return min_log_mel + math.log(hz / min_log_hz) / logstep
        return (hz - f_min) / f_sp

    def mel_to_hz(m):
        m = np.asarray(m, dtype=np.float64)
        hz = f_min + f_sp * m
        log_region = m >= min_log_mel
        hz[log_region] = min_log_hz * np.exp(logstep * (m[log_region] - min_log_mel))
        return hz

    mel_pts = np.linspace(hz_to_mel(f_min), hz_to_mel(f_max), n_mels + 2)
    hz_pts = mel_to_hz(mel_pts)
    fft_freqs = np.linspace(0.0, f_max, n_freqs)

    weights = np.zeros((n_mels, n_freqs), dtype=np.float64)
    fdiff = np.diff(hz_pts)
    ramps = hz_pts[:, None] - fft_freqs[None, :]
    for i in range(n_mels):
        lower = -ramps[i] / fdiff[i]
        upper = ramps[i + 2] / fdiff[i + 1]
        weights[i] = np.maximum(0.0, np.minimum(lower, upper))

    enorm = 2.0 / (hz_pts[2 : n_mels + 2] - hz_pts[:n_mels])
    weights *= enorm[:, None]
    return weights.astype(np.float32)


class ShardedSafetensors:
    """Minimal zero-dependency streaming reader for sharded safetensors."""

    def __init__(self, model_dir):
        self.model_dir = model_dir
        self.files = {}
        self.index = {}
        idx_path = os.path.join(model_dir, "model.safetensors.index.json")
        if os.path.exists(idx_path):
            with open(idx_path, "r", encoding="utf-8") as f:
                wm = json.load(f)["weight_map"]
            shard_names = sorted(set(wm.values()))
        else:
            single = os.path.join(model_dir, "model.safetensors")
            if not os.path.exists(single):
                raise SystemExit(f"no safetensors found in {model_dir}")
            shard_names = ["model.safetensors"]

        for sname in shard_names:
            spath = os.path.join(model_dir, sname)
            with open(spath, "rb") as f:
                hlen = struct.unpack("<Q", f.read(8))[0]
                hdr = json.loads(f.read(hlen))
            data_offset = 8 + hlen
            self.files[sname] = (spath, data_offset)
            for k, info in hdr.items():
                if k == "__metadata__":
                    continue
                self.index[k] = (sname, info["dtype"], tuple(info["shape"]), info["data_offsets"])

    def read_f32(self, key):
        sname, dtype, shape, (off0, off1) = self.index[key]
        spath, data_offset = self.files[sname]
        with open(spath, "rb") as f:
            f.seek(data_offset + off0)
            raw = f.read(off1 - off0)
        if dtype == "F32":
            arr = np.frombuffer(raw, dtype="<f4").copy()
        elif dtype == "BF16":
            u16 = np.frombuffer(raw, dtype="<u2")
            arr = (u16.astype(np.uint32) << 16).view(np.float32)
        elif dtype == "F16":
            arr = np.frombuffer(raw, dtype="<f2").astype(np.float32)
        else:
            raise ValueError(f"unsupported safetensors dtype {dtype} for {key}")
        return arr.reshape(shape)


def load_tekken(tekken_path, vocab_size):
    with open(tekken_path, "r", encoding="utf-8") as f:
        tk = json.load(f)
    cfg = tk["config"]
    n_special = int(cfg["default_num_special_tokens"])
    specials = tk["special_tokens"]
    vocab = tk["vocab"]

    b2u = bytes_to_unicode()
    tokens = [""] * vocab_size
    for s in specials:
        r = int(s["rank"])
        if r < n_special and r < vocab_size:
            tokens[r] = s["token_str"]
    for item in vocab[: vocab_size - n_special]:
        idx = int(item["rank"]) + n_special
        if idx < vocab_size:
            raw = base64.b64decode(item["token_bytes"])
            tokens[idx] = "".join(b2u[b] for b in raw)

    # Build bytes -> token_id lookup for language tags (`lang:<code>`).
    b2id = {}
    for item in vocab[: vocab_size - n_special]:
        raw = base64.b64decode(item["token_bytes"])
        b2id[raw] = int(item["rank"]) + n_special
    return n_special, tokens, b2id


def build_tensor_plan(cfg):
    """Return ordered list of (gguf_name, hf_key, shape, kind) tuples."""
    ac = cfg["audio_config"]
    tc = cfg["text_config"]
    n_enc = int(ac["num_hidden_layers"])
    n_dec = int(tc["num_hidden_layers"])
    n_mels = int(ac["num_mel_bins"])
    enc_d = int(ac["hidden_size"])
    enc_ff = int(ac["intermediate_size"])
    enc_pos = int(ac["max_source_positions"])
    dec_d = int(tc["hidden_size"])
    dec_heads = int(tc["num_attention_heads"])
    dec_kv_heads = int(tc["num_key_value_heads"])
    dec_dk = int(tc["head_dim"])
    dec_ff = int(tc["intermediate_size"])
    vocab = int(tc["vocab_size"])

    plan = [
        ("frontend.mel_filterbank", None, (n_mels, 201), "vec"),
        ("enc.conv1.weight", "audio_tower.conv1.weight", (enc_d, n_mels * 3), "mat"),
        ("enc.conv1.bias", "audio_tower.conv1.bias", (enc_d,), "vec"),
        ("enc.conv2.weight", "audio_tower.conv2.weight", (enc_d, enc_d * 3), "mat"),
        ("enc.conv2.bias", "audio_tower.conv2.bias", (enc_d,), "vec"),
        ("enc.embed_positions.weight", "audio_tower.embed_positions.weight", (enc_pos, enc_d), "vec"),
    ]
    for i in range(n_enc):
        hp = f"audio_tower.layers.{i}"
        gp = f"enc.blk.{i}"
        plan += [
            (f"{gp}.attn_norm.weight", f"{hp}.self_attn_layer_norm.weight", (enc_d,), "vec"),
            (f"{gp}.attn_norm.bias", f"{hp}.self_attn_layer_norm.bias", (enc_d,), "vec"),
            (f"{gp}.attn_q.weight", f"{hp}.self_attn.q_proj.weight", (enc_d, enc_d), "mat"),
            (f"{gp}.attn_q.bias", f"{hp}.self_attn.q_proj.bias", (enc_d,), "vec"),
            (f"{gp}.attn_k.weight", f"{hp}.self_attn.k_proj.weight", (enc_d, enc_d), "mat"),
            (f"{gp}.attn_v.weight", f"{hp}.self_attn.v_proj.weight", (enc_d, enc_d), "mat"),
            (f"{gp}.attn_v.bias", f"{hp}.self_attn.v_proj.bias", (enc_d,), "vec"),
            (f"{gp}.attn_out.weight", f"{hp}.self_attn.out_proj.weight", (enc_d, enc_d), "mat"),
            (f"{gp}.attn_out.bias", f"{hp}.self_attn.out_proj.bias", (enc_d,), "vec"),
            (f"{gp}.ffn_norm.weight", f"{hp}.final_layer_norm.weight", (enc_d,), "vec"),
            (f"{gp}.ffn_norm.bias", f"{hp}.final_layer_norm.bias", (enc_d,), "vec"),
            (f"{gp}.ffn_up.weight", f"{hp}.fc1.weight", (enc_ff, enc_d), "mat"),
            (f"{gp}.ffn_up.bias", f"{hp}.fc1.bias", (enc_ff,), "vec"),
            (f"{gp}.ffn_down.weight", f"{hp}.fc2.weight", (enc_d, enc_ff), "mat"),
            (f"{gp}.ffn_down.bias", f"{hp}.fc2.bias", (enc_d,), "vec"),
        ]
    plan += [
        ("enc.norm.weight", "audio_tower.layer_norm.weight", (enc_d,), "vec"),
        ("enc.norm.bias", "audio_tower.layer_norm.bias", (enc_d,), "vec"),
        ("proj.linear_1.weight", "multi_modal_projector.linear_1.weight", (dec_d, enc_ff), "mat"),
        ("proj.linear_2.weight", "multi_modal_projector.linear_2.weight", (dec_d, dec_d), "mat"),
        ("dec.embed_tokens.weight", "language_model.model.embed_tokens.weight", (vocab, dec_d), "mat"),
    ]
    d_q = dec_heads * dec_dk
    d_kv = dec_kv_heads * dec_dk
    for i in range(n_dec):
        hp = f"language_model.model.layers.{i}"
        gp = f"dec.blk.{i}"
        plan += [
            (f"{gp}.attn_norm.weight", f"{hp}.input_layernorm.weight", (dec_d,), "vec"),
            (f"{gp}.attn_q.weight", f"{hp}.self_attn.q_proj.weight", (d_q, dec_d), "mat"),
            (f"{gp}.attn_k.weight", f"{hp}.self_attn.k_proj.weight", (d_kv, dec_d), "mat"),
            (f"{gp}.attn_v.weight", f"{hp}.self_attn.v_proj.weight", (d_kv, dec_d), "mat"),
            (f"{gp}.attn_out.weight", f"{hp}.self_attn.o_proj.weight", (dec_d, d_q), "mat"),
            (f"{gp}.ffn_norm.weight", f"{hp}.post_attention_layernorm.weight", (dec_d,), "vec"),
            (f"{gp}.ffn_gate.weight", f"{hp}.mlp.gate_proj.weight", (dec_ff, dec_d), "mat"),
            (f"{gp}.ffn_up.weight", f"{hp}.mlp.up_proj.weight", (dec_ff, dec_d), "mat"),
            (f"{gp}.ffn_down.weight", f"{hp}.mlp.down_proj.weight", (dec_d, dec_ff), "mat"),
        ]
    plan += [
        ("dec.norm.weight", "language_model.model.norm.weight", (dec_d,), "vec"),
        ("dec.lm_head.weight", "language_model.lm_head.weight", (vocab, dec_d), "mat"),
    ]
    return plan


def tensor_dtype_and_nbytes(shape, kind, wtype):
    n = 1
    for d in shape:
        n *= d
    if kind == "vec" or wtype == "f32":
        return shape, np.dtype(np.float32), n * 4, None
    if wtype == "f16" or shape[-1] % 32 != 0:
        return shape, np.dtype(np.float16), n * 2, None
    # Q8_0: 34 bytes per 32 elements; GGUFWriter.add_tensor_info expects byte shape.
    byte_shape = shape[:-1] + ((shape[-1] // 32) * 34,)
    return byte_shape, np.dtype(np.uint8), (n // 32) * 34, gguf.GGMLQuantizationType.Q8_0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model_dir", help="directory with config.json, tekken.json, and safetensors")
    ap.add_argument("out", help="output .gguf path")
    ap.add_argument("--type", choices=["q8_0", "f16", "f32"], default="q8_0")
    ap.add_argument("--repo", default="mistralai/Voxtral-Mini-3B-2507")
    a = ap.parse_args()

    with open(os.path.join(a.model_dir, "config.json"), "r", encoding="utf-8") as f:
        cfg = json.load(f)
    if cfg.get("model_type") != "voxtral":
        raise SystemExit(f"expected model_type 'voxtral', got {cfg.get('model_type')!r}")

    ac = cfg["audio_config"]
    tc = cfg["text_config"]
    n_mels = int(ac["num_mel_bins"])
    vocab_size = int(tc["vocab_size"])

    tekken_path = os.path.join(a.model_dir, "tekken.json")
    n_special, tokens, b2id = load_tekken(tekken_path, vocab_size)

    gen_cfg = {}
    gen_path = os.path.join(a.model_dir, "generation_config.json")
    if os.path.exists(gen_path):
        with open(gen_path, "r", encoding="utf-8") as f:
            gen_cfg = json.load(f)

    bos_id = int(gen_cfg.get("bos_token_id", 1))
    eos_id = int(gen_cfg.get("eos_token_id", 2))
    pad_id = int(gen_cfg.get("pad_token_id", 11))
    audio_id = int(cfg.get("audio_token_id", 24))

    # Supported language codes for optional `lang:<code>` prompting.
    lang_prefix = [b2id[b"lang"], b2id[b":"]]
    lang_codes = []
    lang_ids = []
    for code in ("en", "fr", "de", "es", "it", "pt", "nl", "hi"):
        raw = code.encode("ascii")
        if raw in b2id:
            lang_codes.append(code)
            lang_ids.append(b2id[raw])

    reader = ShardedSafetensors(a.model_dir)
    plan = build_tensor_plan(cfg)

    w = gguf.GGUFWriter(a.out, "voxtral")
    w.add_name(a.repo)
    w.add_string("general.basename", "Voxtral-Mini-3B-2507")
    w.add_string("general.size_label", "4.7B")
    w.add_author("Mistral AI")
    w.add_string("general.license", "apache-2.0")

    # Audio frontend metadata.
    w.add_uint32("stt.frontend.sample_rate", 16000)
    w.add_uint32("stt.frontend.num_mels", n_mels)
    w.add_uint32("stt.frontend.n_fft", 400)
    w.add_uint32("stt.frontend.hop_length", 160)
    w.add_uint32("stt.frontend.chunk_length_s", 30)

    # Audio encoder + projector hyperparameters.
    w.add_uint32("voxtral.encoder.n_layers", int(ac["num_hidden_layers"]))
    w.add_uint32("voxtral.encoder.d_model", int(ac["hidden_size"]))
    w.add_uint32("voxtral.encoder.n_heads", int(ac["num_attention_heads"]))
    w.add_uint32("voxtral.encoder.head_dim", int(ac["head_dim"]))
    w.add_uint32("voxtral.encoder.d_ff", int(ac["intermediate_size"]))
    w.add_uint32("voxtral.encoder.max_source_positions", int(ac["max_source_positions"]))
    w.add_uint32("voxtral.encoder.downsample_factor", 4)

    # Mistral 3B decoder hyperparameters.
    w.add_uint32("voxtral.decoder.n_layers", int(tc["num_hidden_layers"]))
    w.add_uint32("voxtral.decoder.d_model", int(tc["hidden_size"]))
    w.add_uint32("voxtral.decoder.n_heads", int(tc["num_attention_heads"]))
    w.add_uint32("voxtral.decoder.n_kv_heads", int(tc["num_key_value_heads"]))
    w.add_uint32("voxtral.decoder.head_dim", int(tc["head_dim"]))
    w.add_uint32("voxtral.decoder.d_ff", int(tc["intermediate_size"]))
    w.add_float64("voxtral.decoder.rms_norm_eps", float(tc["rms_norm_eps"]))
    w.add_float64("voxtral.decoder.rope_theta", float(tc["rope_theta"]))
    w.add_uint32("voxtral.decoder.vocab_size", vocab_size)
    w.add_uint32("voxtral.decoder.max_position_embeddings", int(tc.get("max_position_embeddings", 32768)))

    # Special token IDs and language tags.
    w.add_uint32("voxtral.tokens.bos", bos_id)
    w.add_uint32("voxtral.tokens.eos", eos_id)
    w.add_uint32("voxtral.tokens.inst", 3)
    w.add_uint32("voxtral.tokens.end_inst", 4)
    w.add_uint32("voxtral.tokens.pad", pad_id)
    w.add_uint32("voxtral.tokens.audio", audio_id)
    w.add_uint32("voxtral.tokens.begin_audio", 25)
    w.add_uint32("voxtral.tokens.transcribe", 34)
    w.add_uint32("voxtral.tokens.num_special", n_special)
    w.add_array("voxtral.tokens.lang_prefix", lang_prefix)
    w.add_array("voxtral.languages.codes", lang_codes)
    w.add_array("voxtral.languages.token_ids", lang_ids)

    w.add_tokenizer_model("tekken")
    w.add_token_list(tokens)

    # Register tensor descriptors up front so data can be streamed one tensor at a time.
    counts = {}
    for gname, _hf_key, shape, kind in plan:
        info_shape, np_dt, nbytes, raw_dt = tensor_dtype_and_nbytes(shape, kind, a.type)
        w.add_tensor_info(gname, info_shape, np_dt, nbytes, raw_dtype=raw_dt)
        label = "Q8_0" if raw_dt is not None else ("F16" if np_dt == np.float16 else "F32")
        counts[label] = counts.get(label, 0) + 1

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_ti_data_to_file()

    mel_fb = whisper_mel_filters(n_mels=n_mels, n_fft=400, sample_rate=16000)

    for idx, (gname, hf_key, shape, kind) in enumerate(plan):
        if hf_key is None:
            arr = mel_fb
        else:
            arr = reader.read_f32(hf_key).reshape(shape)
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        _info_shape, np_dt, _nbytes, raw_dt = tensor_dtype_and_nbytes(shape, kind, a.type)
        if raw_dt is not None:
            data = gguf.quants.quantize(arr, raw_dt)
        elif np_dt == np.float16:
            data = arr.astype(np.float16)
        else:
            data = arr
        w.write_tensor_data(data)
        del arr, data
        if (idx + 1) % 100 == 0 or idx + 1 == len(plan):
            print(f"  [{idx + 1}/{len(plan)}] wrote {gname}", file=sys.stderr, flush=True)

    w.close()
    sz_mb = os.path.getsize(a.out) / (1024 * 1024)
    print(f"wrote {a.out} ({sz_mb:.1f} MiB), tensors: {counts}", file=sys.stderr)


if __name__ == "__main__":
    main()
