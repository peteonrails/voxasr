#!/usr/bin/env python3
"""SpeechBrain spkrec ECAPA-TDNN (speaker embeddings) to GGUF.

Reads the `embedding_model.ckpt` and `hyperparams.yaml` of a SpeechBrain
speaker-verification ECAPA (`speechbrain/spkrec-ecapa-voxceleb`, Apache-2.0)
and writes one GGUF that holds everything the engine needs to go from 16 kHz
PCM to the embedding: the Fbank frontend's settings and mel filterbank, and
the ECAPA-TDNN weights. There is no classifier: the file's role is speaker
embedding (`voxasr.role = "speaker_embedding"`).

Keys follow the `ecapa_tdnn` architecture schema (`stt.frontend.*`,
`stt.ecapa_tdnn.*`); keys of our own are under `voxasr.*`.

Tensors (shapes in numpy order, row-major; GGUF lists them reversed):

  frontend.mel_filterbank      [n_mels][n_fft/2+1]  triangular filters, F32
  blk.0.conv.weight            [k][C][n_mels]       one [out][in] matrix per tap
  blk.0.conv.bias, .bn.scale, .bn.shift  [C]
  blk.i.tdnn1.weight           [C][C]               (i = 1..3) 1x1 conv
  blk.i.res2.j.conv.weight     [k][C/s][C/s]        (j = 0..s-2) dilated conv
  blk.i.tdnn2.weight           [C][C]
  blk.i.se.c1.weight [se][C], blk.i.se.c2.weight [C][se] (+ .bias)
  mfa.w{1,2,3}.weight          [C_mfa][C]           the MFA conv split by input block
  mfa.bias, mfa.bn.scale, mfa.bn.shift
  asp.tdnn.{x,mean,std}.weight [A][C_mfa]           the ASP TDNN split by input
  asp.tdnn.bias, asp.tdnn.bn.scale, asp.tdnn.bn.shift
  asp.attn.weight [C_mfa][A], asp.attn.bias
  fc.weight [E][2 C_mfa], fc.bias [E]               asp_bn folded in

Every TDNN block is conv -> ReLU -> BatchNorm, so a BatchNorm cannot be
folded into its own conv; it is stored as `bn.scale`/`bn.shift`
(eval-mode: scale = gamma / sqrt(var + eps), shift = beta - mean * scale).
The pooled-statistics BatchNorm (`asp_bn`) comes right before `fc` with no
activation in between, so it is folded into `fc` exactly.

Types: --type f32 keeps everything F32. --type f16 stores every weight
matrix as F16. --type q8_0 stores the linear (1x1) layers as Q8_0 and the
dilated convs (k > 1) as --conv-type (F16 by default, as upstream keeps
`.conv.weight` at F16/F32). Vectors and the filterbank are always F32.

`fc.weight` stays F16 in a q8_0 file. Folding asp_bn scales its input
columns by 3e-6 .. 449 (the std half of the pooled statistics has tiny
variance), so the folded columns' magnitudes span 3e-8 .. 525, and a Q8_0
block of 32 columns keeps only its largest: Q8_0 there alone drops the
cosine to the ONNX to 0.915 (20 clips), against 0.9999 for every other
linear layer in Q8_0.

Usage:
  python3 -I ecapa_spkrec_to_gguf.py <checkpoint dir> <out.gguf> [--type f32|f16|q8_0] [--conv-type f32|f16]
"""

import argparse
import hashlib
import math
import os
import re
import sys

import numpy as np
import torch
import gguf

BN_EPS = 1e-5
# Linear layers a q8_0 file keeps at F16 (see the module comment).
KEEP_F16 = ("fc.weight",)


def read_hparams(path):
    """The few values we need from hyperparams.yaml (plain parsing, no yaml eval)."""
    text = open(path).read()

    def ints(key):
        m = re.search(r"^\s*" + key + r":\s*\[([^\]]*)\]", text, re.M)
        if not m:
            raise SystemExit(f"hyperparams.yaml: no {key}")
        return [int(v) for v in m.group(1).split(",")]

    def one(key):
        m = re.search(r"^\s*" + key + r":\s*([0-9.]+)\s*$", text, re.M)
        if not m:
            raise SystemExit(f"hyperparams.yaml: no {key}")
        return int(m.group(1))

    if "speechbrain.lobes.models.ECAPA_TDNN.ECAPA_TDNN" not in text:
        raise SystemExit("hyperparams.yaml: not an ECAPA_TDNN embedding model")
    if "speechbrain.lobes.features.Fbank" not in text or "norm_type: sentence" not in text:
        raise SystemExit("hyperparams.yaml: expected Fbank features and sentence mean normalisation")
    return {
        "n_mels": one("n_mels"),
        "channels": ints("channels"),
        "kernel_sizes": ints("kernel_sizes"),
        "dilations": ints("dilations"),
        "attention_channels": one("attention_channels"),
        "lin_neurons": one("lin_neurons"),
    }


def mel_filterbank(n_mels, n_fft, sample_rate, f_min, f_max):
    """SpeechBrain's Filterbank (triangular, HTK mel, frozen), in float32 as it computes it.

    Filter i has its centre at hz[i+1] and half-width hz[i+1] - hz[i] on
    both sides (SpeechBrain's definition), height 1, no area normalisation.
    """
    to_mel = lambda hz: 2595 * math.log10(1 + hz / 700)
    mel = torch.linspace(to_mel(f_min), to_mel(f_max), n_mels + 2)
    hz = 700 * (10 ** (mel / 2595) - 1)
    band = (hz[1:] - hz[:-1])[:-1]
    f_central = hz[1:-1]
    n_stft = n_fft // 2 + 1
    all_freqs = torch.linspace(0, sample_rate // 2, n_stft)
    slope = (all_freqs[None, :] - f_central[:, None]) / band[:, None]
    fb = torch.clamp(torch.minimum(slope + 1.0, -slope + 1.0), min=0.0)
    return fb.numpy().astype(np.float32)  # [n_mels][n_stft]


def bn_fold(sd, prefix):
    g = sd[prefix + ".weight"].double()
    b = sd[prefix + ".bias"].double()
    m = sd[prefix + ".running_mean"].double()
    v = sd[prefix + ".running_var"].double()
    scale = g / torch.sqrt(v + BN_EPS)
    shift = b - m * scale
    return scale, shift


class Writer:
    def __init__(self, w, wtype, conv_type):
        self.w = w
        self.wtype = wtype
        self.conv_type = conv_type
        self.counts = {}

    def _put(self, name, arr, kind):
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        if kind == "vec":
            t = "F32"
        elif kind == "conv":
            t = {"f32": "F32", "f16": "F16", "q8_0": self.conv_type.upper()}[self.wtype]
        else:  # linear
            t = {"f32": "F32", "f16": "F16", "q8_0": "Q8_0"}[self.wtype]
        if t == "Q8_0" and (arr.shape[-1] % 32 != 0 or name in KEEP_F16):
            t = "F16"
        if t == "F32":
            self.w.add_tensor(name, arr)
        elif t == "F16":
            self.w.add_tensor(name, arr.astype(np.float16))
        else:
            q = gguf.quants.quantize(arr, gguf.GGMLQuantizationType.Q8_0)
            self.w.add_tensor(name, q, raw_dtype=gguf.GGMLQuantizationType.Q8_0)
        self.counts[t] = self.counts.get(t, 0) + 1

    def vec(self, name, t):
        self._put(name, t.detach().double().numpy(), "vec")

    def linear(self, name, t):
        self._put(name, t.detach().double().numpy(), "linear")

    def conv(self, name, t):
        self._put(name, t.detach().double().numpy(), "conv")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ckpt_dir", help="directory with embedding_model.ckpt and hyperparams.yaml")
    ap.add_argument("out", help="output .gguf")
    ap.add_argument("--type", choices=["f32", "f16", "q8_0"], default="f16")
    ap.add_argument("--conv-type", choices=["f32", "f16"], default="f16", help="dilated conv weights in a q8_0 file")
    ap.add_argument("--source-commit", default=None, help="HF revision of the checkpoint (read from .cache metadata if absent)")
    ap.add_argument("--repo", default="speechbrain/spkrec-ecapa-voxceleb")
    a = ap.parse_args()

    hp = read_hparams(os.path.join(a.ckpt_dir, "hyperparams.yaml"))
    ckpt = os.path.join(a.ckpt_dir, "embedding_model.ckpt")
    sd = torch.load(ckpt, map_location="cpu", weights_only=True)
    ckpt_sha = hashlib.sha256(open(ckpt, "rb").read()).hexdigest()
    commit = a.source_commit
    if commit is None:
        meta = os.path.join(a.ckpt_dir, ".cache", "huggingface", "download", "embedding_model.ckpt.metadata")
        if os.path.exists(meta):
            commit = open(meta).read().split()[0]

    ch, ks, dil = hp["channels"], hp["kernel_sizes"], hp["dilations"]
    n_mels, att, emb = hp["n_mels"], hp["attention_channels"], hp["lin_neurons"]
    if len(ch) != 5 or ch[1:4] != [ch[0]] * 3 or ks[4] != 1:
        raise SystemExit(f"unsupported ECAPA layout: channels {ch} kernels {ks}")
    C, Cm = ch[0], ch[4]
    # Res2Net scale and SE width come from the weights (SpeechBrain defaults 8 and 128).
    n_res2 = len([k for k in sd if re.match(r"blocks\.1\.res2net_block\.blocks\.\d+\.conv\.conv\.weight", k)])
    scale = n_res2 + 1
    se = sd["blocks.1.se_block.conv1.conv.weight"].shape[0]
    if "fc.conv.weight" not in sd or sd["fc.conv.weight"].shape[0] != emb:
        raise SystemExit("checkpoint has no fc of the expected width")

    arch = "ecapa_tdnn"
    w = gguf.GGUFWriter(a.out, arch)
    w.add_name("speechbrain/spkrec-ecapa-voxceleb")
    w.add_string("general.basename", "spkrec-ecapa-voxceleb")
    w.add_string("general.size_label", "21M")
    w.add_author("SpeechBrain")
    w.add_string("general.organization", "speechbrain")
    w.add_license("apache-2.0")
    w.add_string("general.license.name", "Apache License 2.0")
    w.add_string("general.license.link", "https://www.apache.org/licenses/LICENSE-2.0")
    w.add_string("general.repo_url", f"https://huggingface.co/{a.repo}")
    w.add_string("general.source.url", f"https://huggingface.co/{a.repo}")
    if commit:
        w.add_string("general.source.commit", commit)
    w.add_description(
        f"SpeechBrain ECAPA-TDNN speaker embeddings (VoxCeleb), {emb}-dim. Converted from {a.repo} for voxasr; "
        "the embedding is the output of fc, before any normalisation."
    )
    ftype = {"f32": 0, "f16": 1, "q8_0": 7}[a.type]
    w.add_uint32("general.file_type", ftype)
    w.add_array("general.tags", ["speaker-embedding", "speaker-verification", "ecapa-tdnn", "voxceleb", "speechbrain"])
    w.add_string("stt.variant", "spkrec-ecapa-voxceleb")

    sr, n_fft, hop, win = 16000, 400, 160, 400
    w.add_string("stt.frontend.type", "speechbrain_fbank")
    w.add_uint32("stt.frontend.sample_rate", sr)
    w.add_uint32("stt.frontend.n_fft", n_fft)
    w.add_uint32("stt.frontend.hop_length", hop)
    w.add_uint32("stt.frontend.win_length", win)
    w.add_uint32("stt.frontend.num_mels", n_mels)
    w.add_string("stt.frontend.window", "hamming_periodic")
    w.add_string("stt.frontend.pad_mode", "constant")
    w.add_float32("stt.frontend.log_clamp_min", 1e-10)
    w.add_float32("stt.frontend.top_db", 80.0)
    w.add_string("stt.frontend.normalize", "sentence_mean")

    w.add_array("stt.ecapa_tdnn.channels", ch)
    w.add_array("stt.ecapa_tdnn.kernel_sizes", ks)
    w.add_array("stt.ecapa_tdnn.dilations", dil)
    w.add_uint32("stt.ecapa_tdnn.res2net_scale", scale)
    w.add_uint32("stt.ecapa_tdnn.se_channels", se)
    w.add_uint32("stt.ecapa_tdnn.attention_channels", att)
    w.add_float32("stt.ecapa_tdnn.asp_eps", 1e-12)
    w.add_uint32("stt.ecapa_tdnn.embedding_dim", emb)

    w.add_bool("stt.capability.translate", False)
    w.add_bool("stt.capability.lang_detect", False)
    w.add_bool("stt.capability.streaming", False)
    w.add_bool("stt.capability.speaker_diarization", False)

    w.add_string("voxasr.role", "speaker_embedding")
    w.add_string("voxasr.embedding.model_id", f"{a.repo}@{commit or 'unknown'}")
    w.add_string("voxasr.embedding.checkpoint_sha256", ckpt_sha)

    W = Writer(w, a.type, a.conv_type)
    fb = mel_filterbank(n_mels, n_fft, sr, 0.0, sr // 2)
    w.add_tensor("frontend.mel_filterbank", fb)

    def tdnn(dst, src, kind):
        """A TDNN block: `<dst>.weight`/`.bias` (`<dst>.conv.*` for a dilated
        conv, as the schema names them) and `<dst>.bn.scale`/`.bn.shift`."""
        wt = sd[src + ".conv.conv.weight"]  # [out][in][k]
        if kind == "conv":
            wn = dst + ".conv"
            W.conv(wn + ".weight", wt.permute(2, 0, 1))  # [k][out][in]
        else:
            wn = dst
            W.linear(wn + ".weight", wt[:, :, 0])
        W.vec(wn + ".bias", sd[src + ".conv.conv.bias"])
        s, t = bn_fold(sd, src + ".norm.norm")
        W.vec(dst + ".bn.scale", s)
        W.vec(dst + ".bn.shift", t)

    tdnn("blk.0", "blocks.0", "conv")
    for i in range(1, 4):
        p = f"blocks.{i}"
        tdnn(f"blk.{i}.tdnn1", p + ".tdnn1", "linear")
        for j in range(scale - 1):
            tdnn(f"blk.{i}.res2.{j}", f"{p}.res2net_block.blocks.{j}", "conv")
        tdnn(f"blk.{i}.tdnn2", p + ".tdnn2", "linear")
        W.linear(f"blk.{i}.se.c1.weight", sd[p + ".se_block.conv1.conv.weight"][:, :, 0])
        W.vec(f"blk.{i}.se.c1.bias", sd[p + ".se_block.conv1.conv.bias"])
        W.linear(f"blk.{i}.se.c2.weight", sd[p + ".se_block.conv2.conv.weight"][:, :, 0])
        W.vec(f"blk.{i}.se.c2.bias", sd[p + ".se_block.conv2.conv.bias"])
        if p + ".shortcut.conv.weight" in sd:
            raise SystemExit("SE-Res2Net shortcut conv not supported (in != out channels)")

    mw = sd["mfa.conv.conv.weight"][:, :, 0]  # [Cm][3C]
    for i in range(3):
        W.linear(f"mfa.w{i + 1}.weight", mw[:, i * C:(i + 1) * C])
    W.vec("mfa.bias", sd["mfa.conv.conv.bias"])
    s, t = bn_fold(sd, "mfa.norm.norm")
    W.vec("mfa.bn.scale", s)
    W.vec("mfa.bn.shift", t)

    aw = sd["asp.tdnn.conv.conv.weight"][:, :, 0]  # [A][3 Cm]: x, mean, std
    for i, part in enumerate(("x", "mean", "std")):
        W.linear(f"asp.tdnn.{part}.weight", aw[:, i * Cm:(i + 1) * Cm])
    W.vec("asp.tdnn.bias", sd["asp.tdnn.conv.conv.bias"])
    s, t = bn_fold(sd, "asp.tdnn.norm.norm")
    W.vec("asp.tdnn.bn.scale", s)
    W.vec("asp.tdnn.bn.shift", t)
    W.linear("asp.attn.weight", sd["asp.conv.conv.weight"][:, :, 0])
    W.vec("asp.attn.bias", sd["asp.conv.conv.bias"])

    # fc(asp_bn(p)) = W (s p + t) + b = (W s) p + (W t + b)
    s, t = bn_fold(sd, "asp_bn.norm")
    fw = sd["fc.conv.weight"][:, :, 0].double()
    W.linear("fc.weight", fw * s[None, :])
    W.vec("fc.bias", fw @ t + sd["fc.conv.bias"].double())

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"{a.out}: {os.path.getsize(a.out)} bytes, tensors {W.counts}, model_id {a.repo}@{commit}")


if __name__ == "__main__":
    sys.exit(main())
