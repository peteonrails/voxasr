//! FastConformer encoder, written once against `Ops`. Follows the
//! Conformer paper (Gulati et al. 2020) as implemented in NVIDIA NeMo's
//! ConformerLayer / ConvSubsampling ("dw_striding") / RelPositionalEncoding,
//! with FastConformer's 8x depthwise-separable subsampling (Rekesh et al. 2023).
//!
//! Per layer: x += 0.5 FF1(LN x); x += MHSA_relpos(LN x); x += Conv(LN x);
//! x += 0.5 FF2(LN x); x = LN x.

use crate::ops::{causal_s2_len, s2_len, Act, ArenaId, Buf, EngineError, Ops, Weight};

pub struct Norm {
    pub gamma: Weight,
    pub beta: Weight,
}

/// How the conv module normalizes the depthwise conv's output.
pub enum ConvNorm {
    /// BatchNorm folded at load, y = x * scale + shift (the depthwise conv's
    /// bias folded into the shift), fused with the conv and the SiLU.
    Batch { scale: Weight, shift: Weight },
    /// LayerNorm over the channels (`conv_norm_type = layer_norm`), after
    /// the depthwise conv and its bias if any, then SiLU.
    Layer { norm: Norm, dw_b: Option<Weight> },
}

/// One conformer block. The linear layers' biases are optional: Parakeet's
/// encoder has none (`use_bias = false`), Sortformer's NEST encoder has
/// them all.
pub struct ConformerLayer {
    pub norm_ff1: Norm,
    pub ff1_up: Weight,
    pub ff1_up_b: Option<Weight>,
    pub ff1_down: Weight,
    pub ff1_down_b: Option<Weight>,
    pub norm_attn: Norm,
    /// q, k and v projections stacked: [3d][d].
    pub qkv: Weight,
    /// Their biases stacked: [3d].
    pub qkv_b: Option<Weight>,
    pub out: Weight,
    pub out_b: Option<Weight>,
    pub pos: Weight,
    pub bias_u: Weight,
    pub bias_v: Weight,
    pub norm_conv: Norm,
    pub pw1: Weight,
    pub pw1_b: Option<Weight>,
    pub dw: Weight,
    pub conv_norm: ConvNorm,
    pub pw2: Weight,
    pub pw2_b: Option<Weight>,
    pub norm_ff2: Norm,
    pub ff2_up: Weight,
    pub ff2_up_b: Option<Weight>,
    pub ff2_down: Weight,
    pub ff2_down_b: Option<Weight>,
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
    /// NeMo's `chunked_limited` attention (chunk size, chunks of left
    /// context), which replaces the window when set: a cache-aware
    /// streaming model run offline.
    pub chunked: Option<(usize, usize)>,
    /// Frames of left context of the depthwise conv ((kernel - 1) / 2 for a
    /// centered conv, kernel - 1 for a causal one).
    pub conv_left: usize,
    /// Causal subsampling convs (NeMo's `causal_downsampling`).
    pub causal_sub: bool,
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

/// Relative positions for `layers_with`.
#[derive(Clone, Copy)]
pub enum Positions<'a> {
    /// The sinusoid table for this T (rows T-1 .. -(T-1)), projected per layer.
    Table(Buf),
    /// Each layer's projected table for `cap_t` frames (`project_positions`).
    Projected(&'a [Buf], usize),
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
    /// Output length of one subsampling conv.
    fn s2(&self, n: usize) -> usize {
        if self.causal_sub {
            causal_s2_len(n)
        } else {
            s2_len(n)
        }
    }

    /// Encoder frames for `n_mel` mel frames.
    pub fn out_len(&self, n_mel: usize) -> usize {
        self.s2(self.s2(self.s2(n_mel)))
    }

    /// Buffers for clips up to `cap_mel` frames, in a new arena of `ops`.
    pub fn plan(&self, ops: &mut dyn Ops, cap_mel: usize) -> Result<Plan, EngineError> {
        self.plan_with(ops, cap_mel, self.out_len(cap_mel))
    }

    /// Buffers for subsampling up to `cap_mel` frames and for running the
    /// layers over up to `cap_t` frames (which may be more than `cap_mel`
    /// subsamples to: a streaming model prepends cached frames).
    pub fn plan_with(&self, ops: &mut dyn Ops, cap_mel: usize, cap_t: usize) -> Result<Plan, EngineError> {
        let c = self.sub.channels;
        let f1 = self.s2(self.n_mels);
        let f2 = self.s2(f1);
        let f3 = self.s2(f2);
        let t1 = self.s2(cap_mel);
        let t2 = self.s2(t1);
        let t3 = self.s2(t2);
        let t = if cap_t > t3 { cap_t } else { t3 };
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
        let w3 = t3.min(SUB_CHUNK + if self.causal_sub { 2 } else { 1 });
        let plan = (|| -> Result<Plan, EngineError> {
            let s1 = ops.buffer(a, t1.min(4 * w3) * f1 * c)?;
            let s3b = if s1.len >= t3 * f3 * c { alias(s1, t3 * f3 * c) } else { ops.buffer(a, t3 * f3 * c)? };
            Ok(Plan {
                arena: a,
                cap_mel,
                mel: ops.buffer(a, cap_mel * self.n_mels)?,
                s1,
                s2a: ops.buffer(a, t2.min(2 * w3) * f2 * c)?,
                s2b: alias(s1, t2.min(2 * w3) * f2 * c),
                s3a: ops.buffer(a, t3 * f3 * c)?,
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
    /// `pos` must hold the relative positions for this T (rows T-1 ..
    /// -(T-1), see `rel_positions`). Returns T and the buffer that holds the
    /// result, [T][d].
    pub fn run(&self, ops: &mut dyn Ops, plan: &Plan, pos: Buf, n_mel: usize) -> (usize, Buf) {
        let t = self.subsample(ops, plan, n_mel);
        let out = self.layers(ops, plan, pos, t);
        (t, out)
    }

    /// Queue the subsampling (NeMo's `pre_encode`) of the `n_mel` frames in
    /// `plan.mel` into `plan.x`, [T][d]. Returns T.
    pub fn subsample(&self, ops: &mut dyn Ops, plan: &Plan, n_mel: usize) -> usize {
        let s = &self.sub;
        let c = s.channels;
        let f0 = self.n_mels;
        let f1 = self.s2(f0);
        let f2 = self.s2(f1);
        let t = self.out_len(n_mel);
        let f3 = self.s2(f2);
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
        // Causal convs (output o reads inputs 2o-2 ..= 2o) need two frames
        // of left context instead of one, and a window that is not the last
        // ends at mel 8 (q1 - 1), the last frame its outputs read, so the
        // zero after it is never read.
        let ctx = if self.causal_sub { 2 } else { 1 };
        let mut windows: Vec<(usize, usize)> = Vec::new();
        let mut q = 0;
        while q + SUB_CHUNK < t {
            windows.push((q, q + SUB_CHUNK));
            q += SUB_CHUNK;
        }
        windows.push((t.saturating_sub(SUB_CHUNK), t));
        for &(q0, q1) in windows.iter().rev() {
            let skip = q0.min(ctx);
            let start = 8 * (q0 - skip);
            let end = if q1 == t {
                n_mel
            } else if self.causal_sub {
                8 * (q1 - 1) + 1
            } else {
                8 * q1
            };
            let l1 = self.s2(end - start);
            let l2 = self.s2(l1);
            let s3 = plan.s3a.view((q0 - skip) * f3 * c);
            if self.causal_sub {
                ops.conv2d_s2_relu_causal(plan.mel.view(start * f0), plan.s1, end - start, f0, &s.conv0_w, &s.conv0_b);
                ops.dwconv2d_s2_causal(plan.s1, plan.s2a, l1, f1, c, &s.dw1_w, &s.dw1_b);
                ops.matmul(plan.s2a, &s.pw1_w, Some(&s.pw1_b), plan.s2b, l2 * f2, Act::Relu, 0.0);
                ops.dwconv2d_s2_causal(plan.s2b, s3, l2, f2, c, &s.dw2_w, &s.dw2_b);
            } else {
                ops.conv2d_s2_relu(plan.mel.view(start * f0), plan.s1, end - start, f0, &s.conv0_w, &s.conv0_b);
                ops.dwconv2d_s2(plan.s1, plan.s2a, l1, f1, c, &s.dw1_w, &s.dw1_b);
                ops.matmul(plan.s2a, &s.pw1_w, Some(&s.pw1_b), plan.s2b, l2 * f2, Act::Relu, 0.0);
                ops.dwconv2d_s2(plan.s2b, s3, l2, f2, c, &s.dw2_w, &s.dw2_b);
            }
        }
        ops.matmul(plan.s3a, &s.pw2_w, Some(&s.pw2_b), plan.s3b, t * f3, Act::Relu, 0.0);
        ops.matmul(plan.s3b, &s.out_w, Some(&s.out_b), plan.x, t, Act::None, 0.0);
        t
    }

    /// Queue the conformer layers over the `t` frames in `plan.x`, [T][d].
    /// Returns the buffer that holds the result (`plan.x` or `plan.x2`).
    pub fn layers(&self, ops: &mut dyn Ops, plan: &Plan, pos: Buf, t: usize) -> Buf {
        self.layers_with(ops, plan, Positions::Table(pos), t)
    }

    /// Project the relative positions for `cap_t` frames (rows `cap_t - 1`
    /// .. `-(cap_t - 1)` of `pos`) through every layer's position weights
    /// into `out[layer]`, each [2 cap_t - 1][d]. The projection is row by
    /// row, so a sequence of `t <= cap_t` frames reads the middle rows
    /// (see `Positions::Projected`).
    pub fn project_positions(&self, ops: &mut dyn Ops, pos: Buf, cap_t: usize, out: &[Buf]) {
        for (l, o) in self.layers.iter().zip(out.iter()) {
            ops.matmul(pos, &l.pos, None, *o, 2 * cap_t - 1, Act::None, 0.0);
        }
    }

    /// As `layers`, with the positions given either as the table (projected
    /// per layer here) or already projected for `cap_t` frames.
    pub fn layers_with(&self, ops: &mut dyn Ops, plan: &Plan, pos: Positions, t: usize) -> Buf {
        self.layers_each(ops, plan, pos, t, &mut |_, _, _| {})
    }

    /// As `layers_with`, calling `after(ops, layer, output)` once each
    /// layer is queued (for tracing a backend layer by layer).
    pub fn layers_each(&self, ops: &mut dyn Ops, plan: &Plan, pos: Positions, t: usize, after: &mut dyn FnMut(&mut dyn Ops, usize, Buf)) -> Buf {
        let d = self.d_model;
        let dk = d / self.heads;
        let eps = 1e-5;
        let mut cur = plan.x;
        let mut other = plan.x2;
        let mut li = 0;
        while li < self.layers.len() {
            let l = &self.layers[li];
            // Macaron feed-forward 1.
            ops.layer_norm(cur, plan.h, t, d, &l.norm_ff1.gamma, &l.norm_ff1.beta, eps);
            ops.matmul(plan.h, &l.ff1_up, l.ff1_up_b.as_ref(), plan.big, t, Act::Silu, 0.0);
            ops.matmul(plan.big, &l.ff1_down, l.ff1_down_b.as_ref(), cur, t, Act::None, 0.5);
            // Self-attention with relative positions.
            ops.layer_norm(cur, plan.h, t, d, &l.norm_attn.gamma, &l.norm_attn.beta, eps);
            ops.matmul(plan.h, &l.qkv, l.qkv_b.as_ref(), plan.big, t, Act::None, 0.0);
            let pos_p = match pos {
                Positions::Table(table) => {
                    ops.matmul(table, &l.pos, None, plan.pos_p, 2 * t - 1, Act::None, 0.0);
                    plan.pos_p
                }
                Positions::Projected(per_layer, cap_t) => per_layer[li].view((cap_t - t) * d),
            };
            match self.chunked {
                Some((chunk, left)) => ops.rel_attention_chunked(plan.big, pos_p, &l.bias_u, &l.bias_v, plan.att, t, self.heads, dk, chunk, left),
                None => ops.rel_attention(plan.big, pos_p, &l.bias_u, &l.bias_v, plan.att, t, self.heads, dk, self.att_window),
            }
            ops.matmul(plan.att, &l.out, l.out_b.as_ref(), cur, t, Act::None, 1.0);
            // Convolution module.
            ops.layer_norm(cur, plan.h, t, d, &l.norm_conv.gamma, &l.norm_conv.beta, eps);
            ops.matmul(plan.h, &l.pw1, l.pw1_b.as_ref(), plan.big, t, Act::None, 0.0);
            ops.glu(plan.big, plan.glu, t, d);
            match &l.conv_norm {
                ConvNorm::Batch { scale, shift } => ops.dwconv1d_bn_silu(plan.glu, plan.cv, t, d, &l.dw, scale, shift),
                ConvNorm::Layer { norm, dw_b } => {
                    ops.dwconv1d(plan.glu, plan.cv, t, d, &l.dw, dw_b.as_ref(), self.conv_left);
                    ops.layer_norm(plan.cv, plan.glu, t, d, &norm.gamma, &norm.beta, eps);
                    ops.activate(plan.glu, plan.cv, t * d, Act::Silu);
                }
            }
            ops.matmul(plan.cv, &l.pw2, l.pw2_b.as_ref(), cur, t, Act::None, 1.0);
            // Macaron feed-forward 2.
            ops.layer_norm(cur, plan.h, t, d, &l.norm_ff2.gamma, &l.norm_ff2.beta, eps);
            ops.matmul(plan.h, &l.ff2_up, l.ff2_up_b.as_ref(), plan.big, t, Act::Silu, 0.0);
            ops.matmul(plan.big, &l.ff2_down, l.ff2_down_b.as_ref(), cur, t, Act::None, 0.5);
            // Output norm into the other residual buffer, which becomes current.
            ops.layer_norm(cur, other, t, d, &l.norm_out.gamma, &l.norm_out.beta, eps);
            let tmp = cur;
            cur = other;
            other = tmp;
            after(ops, li, cur);
            li += 1;
        }
        cur
    }
}

