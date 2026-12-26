#!/usr/bin/env python3
"""Convert gtcrn_simple.onnx (GTCRN 16 kHz speech enhancer) to GGUF.

Reads the ONNX graph, folds decoder BatchNorms into their preceding
ConvTranspose layers, and writes clean F32 tensors under
`general.architecture = "gtcrn"`, `voxasr.role = "enhance"`.

Usage:
  python3 gtcrn_onnx_to_gguf.py <gtcrn_simple.onnx> <out.gguf>
"""

import argparse
import sys
import numpy as np
import onnx
from onnx import numpy_helper
import gguf

BN_EPS = 1e-5


def fold_bn_conv_transpose(w, b, gamma, beta, mean, var, groups=1):
    """Fold eval BatchNorm into ConvTranspose2d weight [C_in, C_out/g, kH, kW]."""
    scale = gamma / np.sqrt(var + BN_EPS)
    c_out = gamma.shape[0]
    if groups == 1:
        # w is [C_in, C_out, kH, kW]
        w_f = w * scale.reshape(1, c_out, 1, 1)
    elif groups == c_out:
        # depthwise: w is [C_out, 1, kH, kW]
        w_f = w * scale.reshape(c_out, 1, 1, 1)
    else:
        # grouped: w is [C_in, C_out/g, kH, kW], C_in/g channels map to C_out/g outputs
        c_in = w.shape[0]
        in_per_g = c_in // groups
        out_per_g = c_out // groups
        w_f = w.copy()
        for g in range(groups):
            s = scale[g * out_per_g : (g + 1) * out_per_g].reshape(1, out_per_g, 1, 1)
            w_f[g * in_per_g : (g + 1) * in_per_g] *= s
    b_f = (b - mean) * scale + beta
    return w_f.astype(np.float32), b_f.astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("onnx_path")
    ap.add_argument("out_gguf")
    args = ap.parse_args()

    model = onnx.load(args.onnx_path)
    inits = {t.name: numpy_helper.to_array(t).astype(np.float32) for t in model.graph.initializer}

    # Collect compute nodes in topological order.
    convs = [n for n in model.graph.node if n.op_type == "Conv"]
    deconvs = [n for n in model.graph.node if n.op_type == "ConvTranspose"]
    bns = [n for n in model.graph.node if n.op_type == "BatchNormalization"]
    prelus = [n for n in model.graph.node if n.op_type == "PRelu"]
    grus = [n for n in model.graph.node if n.op_type == "GRU"]
    matmuls = [n for n in model.graph.node if n.op_type == "MatMul"]

    assert len(convs) == 11, f"expected 11 Conv, got {len(convs)}"
    assert len(deconvs) == 11, f"expected 11 ConvTranspose, got {len(deconvs)}"
    assert len(bns) == 11, f"expected 11 BN, got {len(bns)}"
    assert len(prelus) == 15, f"expected 15 PRelu, got {len(prelus)}"
    assert len(grus) == 14, f"expected 14 GRU, got {len(grus)}"
    assert len(matmuls) == 12, f"expected 12 MatMul, got {len(matmuls)}"

    w = gguf.GGUFWriter(args.out_gguf, "gtcrn")
    w.add_string("voxasr.role", "enhance")
    w.add_uint32("gtcrn.sample_rate", 16000)
    w.add_uint32("gtcrn.n_fft", 512)
    w.add_uint32("gtcrn.hop_length", 256)

    def add(name, arr):
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        w.add_tensor(name, arr)

    # ERB matrices: matmuls[0] is [192, 64] (bm), matmuls[11] is [64, 192] (bs)
    add("erb.bm", inits[matmuls[0].input[1]])
    add("erb.bs", inits[matmuls[11].input[1]])

    # Encoder conv 0 & 1 (BN already folded in ONNX)
    add("enc.0.w", inits[convs[0].input[1]])
    add("enc.0.b", inits[convs[0].input[2]])
    add("enc.0.prelu", inits[prelus[0].input[1]].reshape(1))

    add("enc.1.w", inits[convs[1].input[1]])
    add("enc.1.b", inits[convs[1].input[2]])
    add("enc.1.prelu", inits[prelus[1].input[1]].reshape(1))

    # Encoder GTConvBlocks 0..2 (convs[2..11], prelus[2..8], grus[0..3], matmuls[1..4])
    for i in range(3):
        c_base = 2 + i * 3
        p_base = 2 + i * 2
        g_node = grus[i]
        m_node = matmuls[1 + i]
        add(f"enc.gt.{i}.pw1.w", inits[convs[c_base].input[1]].reshape(16, 24))
        add(f"enc.gt.{i}.pw1.b", inits[convs[c_base].input[2]])
        add(f"enc.gt.{i}.prelu1", inits[prelus[p_base].input[1]].reshape(1))
        add(f"enc.gt.{i}.dw.w", inits[convs[c_base + 1].input[1]].reshape(16, 3, 3))
        add(f"enc.gt.{i}.dw.b", inits[convs[c_base + 1].input[2]])
        add(f"enc.gt.{i}.prelu2", inits[prelus[p_base + 1].input[1]].reshape(1))
        add(f"enc.gt.{i}.pw2.w", inits[convs[c_base + 2].input[1]].reshape(8, 16))
        add(f"enc.gt.{i}.pw2.b", inits[convs[c_base + 2].input[2]])
        add(f"enc.gt.{i}.tra.w", inits[g_node.input[1]].reshape(48, 8))
        add(f"enc.gt.{i}.tra.r", inits[g_node.input[2]].reshape(48, 16))
        add(f"enc.gt.{i}.tra.b", inits[g_node.input[3]].reshape(96))
        add(f"enc.gt.{i}.tra.fc.w", inits[m_node.input[1]].reshape(16, 8))
        add(f"enc.gt.{i}.tra.fc.b", inits[f"encoder.en_convs.{2 + i}.tra.att_fc.bias"])

    # DPGRNN 1 & 2 (grus[3..11], matmuls[4..8])
    for d in range(2):
        g_base = 3 + d * 4
        m_base = 4 + d * 2
        prefix = f"dpgrnn{d + 1}"
        # Intra: 2 bidirectional GRUs [2, 12, 8], [2, 12, 4], [2, 24]
        for grp in range(2):
            gn = grus[g_base + grp]
            add(f"dp.{d}.intra.g{grp}.w", inits[gn.input[1]].reshape(2, 12, 8))
            add(f"dp.{d}.intra.g{grp}.r", inits[gn.input[2]].reshape(2, 12, 4))
            add(f"dp.{d}.intra.g{grp}.b", inits[gn.input[3]].reshape(2, 24))
        add(f"dp.{d}.intra.fc.w", inits[matmuls[m_base].input[1]].reshape(16, 16))
        add(f"dp.{d}.intra.fc.b", inits[f"{prefix}.intra_fc.bias"])
        add(f"dp.{d}.intra.ln.w", inits[f"{prefix}.intra_ln.weight"])
        add(f"dp.{d}.intra.ln.b", inits[f"{prefix}.intra_ln.bias"])
        # Inter: 2 unidirectional GRUs [1, 24, 8], [1, 24, 8], [1, 48]
        for grp in range(2):
            gn = grus[g_base + 2 + grp]
            add(f"dp.{d}.inter.g{grp}.w", inits[gn.input[1]].reshape(24, 8))
            add(f"dp.{d}.inter.g{grp}.r", inits[gn.input[2]].reshape(24, 8))
            add(f"dp.{d}.inter.g{grp}.b", inits[gn.input[3]].reshape(48))
        add(f"dp.{d}.inter.fc.w", inits[matmuls[m_base + 1].input[1]].reshape(16, 16))
        add(f"dp.{d}.inter.fc.b", inits[f"{prefix}.inter_fc.bias"])
        add(f"dp.{d}.inter.ln.w", inits[f"{prefix}.inter_ln.weight"])
        add(f"dp.{d}.inter.ln.b", inits[f"{prefix}.inter_ln.bias"])

    # Decoder GTConvBlocks 0..2 (deconvs[0..9], bns[0..9], prelus[8..14], grus[11..14], matmuls[8..11])
    for i in range(3):
        d_base = i * 3
        p_base = 8 + i * 2
        g_node = grus[11 + i]
        m_node = matmuls[8 + i]

        # pw1: ConvTranspose [24, 16, 1, 1] -> transpose to [16, 24]
        w1, b1 = fold_bn_conv_transpose(
            inits[deconvs[d_base].input[1]],
            inits[deconvs[d_base].input[2]],
            inits[bns[d_base].input[1]],
            inits[bns[d_base].input[2]],
            inits[bns[d_base].input[3]],
            inits[bns[d_base].input[4]],
            groups=1,
        )
        add(f"dec.gt.{i}.pw1.w", w1.reshape(24, 16).T)
        add(f"dec.gt.{i}.pw1.b", b1)
        add(f"dec.gt.{i}.prelu1", inits[prelus[p_base].input[1]].reshape(1))

        # dw: ConvTranspose [16, 1, 3, 3] with pads=(2*dil, 1) == causal Conv2d with flipped [3, 3] kernel!
        wd, bd = fold_bn_conv_transpose(
            inits[deconvs[d_base + 1].input[1]],
            inits[deconvs[d_base + 1].input[2]],
            inits[bns[d_base + 1].input[1]],
            inits[bns[d_base + 1].input[2]],
            inits[bns[d_base + 1].input[3]],
            inits[bns[d_base + 1].input[4]],
            groups=16,
        )
        wd_flipped = wd.reshape(16, 3, 3)[:, ::-1, ::-1]
        add(f"dec.gt.{i}.dw.w", wd_flipped)
        add(f"dec.gt.{i}.dw.b", bd)
        add(f"dec.gt.{i}.prelu2", inits[prelus[p_base + 1].input[1]].reshape(1))

        # pw2: ConvTranspose [16, 8, 1, 1] -> transpose to [8, 16]
        w2, b2 = fold_bn_conv_transpose(
            inits[deconvs[d_base + 2].input[1]],
            inits[deconvs[d_base + 2].input[2]],
            inits[bns[d_base + 2].input[1]],
            inits[bns[d_base + 2].input[2]],
            inits[bns[d_base + 2].input[3]],
            inits[bns[d_base + 2].input[4]],
            groups=1,
        )
        add(f"dec.gt.{i}.pw2.w", w2.reshape(16, 8).T)
        add(f"dec.gt.{i}.pw2.b", b2)

        add(f"dec.gt.{i}.tra.w", inits[g_node.input[1]].reshape(48, 8))
        add(f"dec.gt.{i}.tra.r", inits[g_node.input[2]].reshape(48, 16))
        add(f"dec.gt.{i}.tra.b", inits[g_node.input[3]].reshape(96))
        add(f"dec.gt.{i}.tra.fc.w", inits[m_node.input[1]].reshape(16, 8))
        add(f"dec.gt.{i}.tra.fc.b", inits[f"decoder.de_convs.{i}.tra.att_fc.bias"])

    # Decoder final two ConvTranspose2d: de_convs.3 (groups=2, [16, 8, 1, 5]) and de_convs.4 (groups=1, [16, 2, 1, 5])
    w3, b3 = fold_bn_conv_transpose(
        inits[deconvs[9].input[1]],
        inits[deconvs[9].input[2]],
        inits[bns[9].input[1]],
        inits[bns[9].input[2]],
        inits[bns[9].input[3]],
        inits[bns[9].input[4]],
        groups=2,
    )
    add("dec.3.w", w3.reshape(16, 8, 5))
    add("dec.3.b", b3)
    add("dec.3.prelu", inits[prelus[14].input[1]].reshape(1))

    w4, b4 = fold_bn_conv_transpose(
        inits[deconvs[10].input[1]],
        inits[deconvs[10].input[2]],
        inits[bns[10].input[1]],
        inits[bns[10].input[2]],
        inits[bns[10].input[3]],
        inits[bns[10].input[4]],
        groups=1,
    )
    add("dec.4.w", w4.reshape(16, 2, 5))
    add("dec.4.b", b4)

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    print(f"Wrote {args.out_gguf}")


if __name__ == "__main__":
    main()
