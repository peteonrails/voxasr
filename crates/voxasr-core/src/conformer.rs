//! FastConformer encoder, written once against `Ops`. Follows the
//! Conformer paper (Gulati et al. 2020) as implemented in NVIDIA NeMo's
//! ConformerLayer / ConvSubsampling ("dw_striding") / RelPositionalEncoding,
//! with FastConformer's 8x depthwise-separable subsampling (Rekesh et al. 2023).
//!
//! Per layer: x += 0.5 FF1(LN x); x += MHSA_relpos(LN x); x += Conv(LN x);
//! x += 0.5 FF2(LN x); x = LN x.

use crate::ops::{s2_len, Act, ArenaId, Buf, EngineError, Ops, Weight};

pub struct Norm {
    pub gamma: Weight,
    pub beta: Weight,
}

pub struct ConformerLayer {
    pub norm_ff1: Norm,
    pub ff1_up: Weight,
    pub ff1_down: Weight,
    pub norm_attn: Norm,
    /// q, k and v projections stacked: [3d][d].
    pub qkv: Weight,
    pub out: Weight,
    pub pos: Weight,
    pub bias_u: Weight,
    pub bias_v: Weight,
    pub norm_conv: Norm,
    pub pw1: Weight,
    pub dw: Weight,
    /// BatchNorm folded at load: y = x * bn_scale + bn_shift.
    pub bn_scale: Weight,
    pub bn_shift: Weight,
    pub pw2: Weight,
    pub norm_ff2: Norm,
    pub ff2_up: Weight,
    pub ff2_down: Weight,
    pub norm_out: Norm,
}

/// dw_striding subsampling: conv3x3/2 + ReLU, then twice
/// (depthwise conv3x3/2, pointwise conv, ReLU), then a linear layer over
/// (channels x freq). Activations are channels-last [t][f][c]; the linear
/// layer's input columns were reordered to (f, c) at load to match.
pub struct Subsampler {
    pub channels: usize,
    pub conv0_w: Weight,
    pub conv0_b: Weight,
    pub dw1_w: Weight,
    pub dw1_b: Weight,
    pub pw1_w: Weight,
    pub pw1_b: Weight,
    pub dw2_w: Weight,
    pub dw2_b: Weight,
    pub pw2_w: Weight,
    pub pw2_b: Weight,
    pub out_w: Weight,
    pub out_b: Weight,
}

pub struct Encoder {
    /// Local attention: keys within this many frames of the query (0 = all).
    pub att_window: usize,
    pub d_model: usize,
    pub heads: usize,
    pub d_ff: usize,
    pub n_mels: usize,
    pub sub: Subsampler,
    pub layers: Vec<ConformerLayer>,
}

/// Activation buffers for every length up to `cap_mel` mel frames.
pub struct Plan {
    /// The arena that holds every buffer below.
    pub arena: ArenaId,
    pub cap_mel: usize,
    pub mel: Buf,
    pub s1: Buf,
    pub s2a: Buf,
    pub s2b: Buf,
    pub s3a: Buf,
    pub s3b: Buf,
    pub x: Buf,
    pub x2: Buf,
    pub h: Buf,
    pub big: Buf,
    pub pos_in: Buf,
    pub pos_p: Buf,
    pub att: Buf,
    pub glu: Buf,
    pub cv: Buf,
}

/// Output frames per subsampling window (15.36 s of audio at 80 ms).
pub const SUB_CHUNK: usize = 192;

pub fn encoder_len(n_mel: usize) -> usize {
    s2_len(s2_len(s2_len(n_mel)))
}

/// Sinusoidal relative positions T-1 down to -(T-1), as [2T-1][d].
pub fn rel_positions(t: usize, d: usize, out: &mut [f32]) {
    let rows = 2 * t - 1;
    let mut r = 0;
    while r < rows {
        let p = (t as f64) - 1.0 - (r as f64);
        let mut i = 0;
        while i < d / 2 {
            let div = (-(2.0 * (i as f64)) * (10000.0f64).ln() / (d as f64)).exp();
            let a = p * div;
            out[r * d + 2 * i] = a.sin() as f32;
            out[r * d + 2 * i + 1] = a.cos() as f32;
            i += 1;
        }
        r += 1;
    }
}

impl Encoder {
    /// Buffers for clips up to `cap_mel` frames, in a new arena of `ops`.
    pub fn plan(&self, ops: &mut dyn Ops, cap_mel: usize) -> Result<Plan, EngineError> {
        let c = self.sub.channels;
        let f1 = s2_len(self.n_mels);
        let f2 = s2_len(f1);
        let f3 = s2_len(f2);
        let t1 = s2_len(cap_mel);
        let t2 = s2_len(t1);
        let t = s2_len(t2);
        let d = self.d_model;
        let mut wide = self.d_ff;
        if 3 * d > wide {
            wide = 3 * d;
        }
        let a = ops.arena_create();
        // The subsampling up to its last depthwise conv runs in windows of
        // SUB_CHUNK output frames (plus one frame of context), so s1 and s2
        // stop growing with the clip: at full length s1 alone was ~60% of
        // the arena. s2b reuses s1 (dead after the first depthwise conv).
        // s3a and s3b are full length (small); s3b reuses s1 when it fits.
        let alias = |b: Buf, len: usize| Buf { id: b.id, len, off: b.off };
        let w3 = t.min(SUB_CHUNK + 1);
        let plan = (|| -> Result<Plan, EngineError> {
            let s1 = ops.buffer(a, t1.min(4 * w3) * f1 * c)?;
            let s3b = if s1.len >= t * f3 * c { alias(s1, t * f3 * c) } else { ops.buffer(a, t * f3 * c)? };
            Ok(Plan {
                arena: a,
                cap_mel,
                mel: ops.buffer(a, cap_mel * self.n_mels)?,
                s1,
                s2a: ops.buffer(a, t2.min(2 * w3) * f2 * c)?,
                s2b: alias(s1, t2.min(2 * w3) * f2 * c),
                s3a: ops.buffer(a, t * f3 * c)?,
                s3b,
                x: ops.buffer(a, t * d)?,
                x2: ops.buffer(a, t * d)?,
                h: ops.buffer(a, t * d)?,
                big: ops.buffer(a, t * wide)?,
                pos_in: ops.buffer(a, (2 * t - 1) * d)?,
                pos_p: ops.buffer(a, (2 * t - 1) * d)?,
                att: ops.buffer(a, t * d)?,
                glu: ops.buffer(a, t * d)?,
                cv: ops.buffer(a, t * d)?,
            })
        })();
        if plan.is_err() {
            ops.arena_free(a);
        }
        plan
    }

    /// Queue the encoder for `n_mel` frames already written to `plan.mel`.
    /// `pos` holds the relative positions for this T (rows T-1 .. -(T-1)).
    /// Returns T and the buffer that holds the result, [T][d]. `pos` must hold the
    /// relative positions for T (see `rel_positions`) in `plan.pos_in`.
    pub fn run(&self, ops: &mut dyn Ops, plan: &Plan, pos: Buf, n_mel: usize) -> (usize, Buf) {
        let s = &self.sub;
        let c = s.channels;
        let f0 = self.n_mels;
        let f1 = s2_len(f0);
        let f2 = s2_len(f1);
        let t = encoder_len(n_mel);
        let d = self.d_model;
        let f3 = s2_len(f2);
        // Output frames [q0, q1) of the subsampling need mel frames
        // [8 q0 - 7, 8 q1 - 1]. A window starts one output frame early, at
        // mel 8 (q0 - 1), so the zero padding its convolutions add at the
        // start only reaches frame q0 - 1, which the window before it then
        // overwrites: windows run last to first. Every kept value comes
        // from the same inputs as on the whole clip, and the last pointwise
        // conv runs once over the whole length, as before.
        // Every window is full size (the last one overlaps the one before
        // it), so each pass has the same shape and a backend picks the same
        // kernels for it whatever the clip length; a short tail window had
        // the GPU split the pointwise conv's K and round differently.
        let mut windows: Vec<(usize, usize)> = Vec::new();
        let mut q = 0;
        while q + SUB_CHUNK < t {
            windows.push((q, q + SUB_CHUNK));
            q += SUB_CHUNK;
        }
        windows.push((t.saturating_sub(SUB_CHUNK), t));
        for &(q0, q1) in windows.iter().rev() {
            let (start, skip) = if q0 == 0 { (0, 0) } else { (8 * (q0 - 1), 1) };
            let end = if q1 == t { n_mel } else { 8 * q1 };
            let l1 = s2_len(end - start);
            let l2 = s2_len(l1);
            ops.conv2d_s2_relu(plan.mel.view(start * f0), plan.s1, end - start, f0, &s.conv0_w, &s.conv0_b);
            ops.dwconv2d_s2(plan.s1, plan.s2a, l1, f1, c, &s.dw1_w, &s.dw1_b);
            ops.matmul(plan.s2a, &s.pw1_w, Some(&s.pw1_b), plan.s2b, l2 * f2, Act::Relu, 0.0);
            ops.dwconv2d_s2(plan.s2b, plan.s3a.view((q0 - skip) * f3 * c), l2, f2, c, &s.dw2_w, &s.dw2_b);
        }
        ops.matmul(plan.s3a, &s.pw2_w, Some(&s.pw2_b), plan.s3b, t * f3, Act::Relu, 0.0);
        ops.matmul(plan.s3b, &s.out_w, Some(&s.out_b), plan.x, t, Act::None, 0.0);

        let dk = d / self.heads;
        let eps = 1e-5;
        let mut cur = plan.x;
        let mut other = plan.x2;
        let mut li = 0;
        while li < self.layers.len() {
            let l = &self.layers[li];
            // Macaron feed-forward 1.
            ops.layer_norm(cur, plan.h, t, d, &l.norm_ff1.gamma, &l.norm_ff1.beta, eps);
            ops.matmul(plan.h, &l.ff1_up, None, plan.big, t, Act::Silu, 0.0);
            ops.matmul(plan.big, &l.ff1_down, None, cur, t, Act::None, 0.5);
            // Self-attention with relative positions.
            ops.layer_norm(cur, plan.h, t, d, &l.norm_attn.gamma, &l.norm_attn.beta, eps);
            ops.matmul(plan.h, &l.qkv, None, plan.big, t, Act::None, 0.0);
            ops.matmul(pos, &l.pos, None, plan.pos_p, 2 * t - 1, Act::None, 0.0);
            ops.rel_attention(plan.big, plan.pos_p, &l.bias_u, &l.bias_v, plan.att, t, self.heads, dk, self.att_window);
            ops.matmul(plan.att, &l.out, None, cur, t, Act::None, 1.0);
            // Convolution module.
            ops.layer_norm(cur, plan.h, t, d, &l.norm_conv.gamma, &l.norm_conv.beta, eps);
            ops.matmul(plan.h, &l.pw1, None, plan.big, t, Act::None, 0.0);
            ops.glu(plan.big, plan.glu, t, d);
            ops.dwconv1d_bn_silu(plan.glu, plan.cv, t, d, &l.dw, &l.bn_scale, &l.bn_shift);
            ops.matmul(plan.cv, &l.pw2, None, cur, t, Act::None, 1.0);
            // Macaron feed-forward 2.
            ops.layer_norm(cur, plan.h, t, d, &l.norm_ff2.gamma, &l.norm_ff2.beta, eps);
            ops.matmul(plan.h, &l.ff2_up, None, plan.big, t, Act::Silu, 0.0);
            ops.matmul(plan.big, &l.ff2_down, None, cur, t, Act::None, 0.5);
            // Output norm into the other residual buffer, which becomes current.
            ops.layer_norm(cur, other, t, d, &l.norm_out.gamma, &l.norm_out.beta, eps);
            let tmp = cur;
            cur = other;
            other = tmp;
            li += 1;
        }
        (t, cur)
    }
}
