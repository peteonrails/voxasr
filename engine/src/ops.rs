//! The op interface that model definitions are written against, and that
//! each backend implements. Ops are coarse and fused on purpose: a model
//! needs about ten of them, and each has one kernel per backend.
//!
//! Layout conventions: activations are row-major `[rows][cols]` f32. A
//! matrix weight is `[n][k]` row-major (one output per row), the layout
//! PyTorch's Linear and GGUF's `ne = [k, n]` both use. `matmul` computes
//! `out[m][n] = act(sum_k x[m][k] * w[n][k] + bias[n])`, then either stores
//! it or adds `accumulate * value` to what `out` holds.

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Act {
    None,
    Relu,
    Silu,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum DType {
    F32,
    F16,
}

/// An activation buffer, sized when it is created, or a view of one that
/// starts `off` values in (only matmul inputs take views).
#[derive(Clone, Copy)]
pub struct Buf {
    pub id: u32,
    pub len: usize,
    pub off: usize,
}

impl Buf {
    /// The part of this buffer from `skip` values on.
    pub fn view(self, skip: usize) -> Buf {
        assert!(skip <= self.len);
        Buf { id: self.id, len: self.len - skip, off: self.off + skip }
    }
}

/// A resident weight: `rows x cols` values.
#[derive(Clone, Copy)]
pub struct Weight {
    pub id: u32,
    pub rows: usize,
    pub cols: usize,
    pub dtype: DType,
}

pub trait Ops {
    fn name(&self) -> String;

    /// Upload an F16 matrix given as the concatenation of `parts` (little-endian half floats).
    fn weight_f16(&mut self, parts: &[&[u8]], rows: usize, cols: usize) -> Weight;
    fn weight_f32(&mut self, data: &[f32], rows: usize, cols: usize) -> Weight;
    /// A resident F16 matrix that is a byte range of the model file, if the
    /// backend loaded the file's tensor data in bulk (see VkOps::load_bulk).
    fn weight_in_file(&mut self, _file_offset: usize, _rows: usize, _cols: usize) -> Option<Weight> {
        None
    }
    /// Called once after the last weight is uploaded.
    fn weights_done(&mut self);

    fn buffer(&mut self, len: usize) -> Buf;
    fn write(&mut self, b: Buf, data: &[f32]);
    /// Like `write`, but may be queued with the work that follows.
    fn upload(&mut self, b: Buf, data: &[f32]) {
        self.write(b, data);
    }
    /// Waits for all queued work, then copies `out.len()` values from the start of `b`.
    fn read(&mut self, b: Buf, out: &mut [f32]);

    fn matmul(&mut self, x: Buf, w: &Weight, bias: Option<&Weight>, out: Buf, m: usize, act: Act, accumulate: f32);
    fn layer_norm(&mut self, x: Buf, out: Buf, rows: usize, cols: usize, gamma: &Weight, beta: &Weight, eps: f32);
    /// out[r][c] = x[r][c] * sigmoid(x[r][c + cols]); x has 2*cols columns.
    fn glu(&mut self, x: Buf, out: Buf, rows: usize, cols: usize);
    /// Depthwise conv over time (kernel `w.cols`, centered, zero padded), then
    /// `* scale + shift` per channel, then SiLU. x and out are [t][c].
    fn dwconv1d_bn_silu(&mut self, x: Buf, out: Buf, t: usize, c: usize, w: &Weight, scale: &Weight, shift: &Weight);
    /// Relative-position self-attention (Transformer-XL style, as in NeMo's
    /// RelPositionMultiHeadAttention) without the output projection.
    /// qkv is [t][3*d] (q, then k, then v), pos is [2t-1][d] already projected,
    /// u and v are [heads][dk]; out is [t][d].
    fn rel_attention(&mut self, qkv: Buf, pos: Buf, u: &Weight, v: &Weight, out: Buf, t: usize, heads: usize, dk: usize);
    /// 3x3, stride 2, padding 1 conv from one input channel to `c` channels,
    /// plus bias and ReLU. x is [t_in][f_in]; out is [t_out][f_out][c].
    fn conv2d_s2_relu(&mut self, x: Buf, out: Buf, t_in: usize, f_in: usize, w: &Weight, bias: &Weight);
    /// Depthwise 3x3, stride 2, padding 1 conv plus bias. x is
    /// [t_in][f_in][c]; out is [t_out][f_out][c].
    fn dwconv2d_s2(&mut self, x: Buf, out: Buf, t_in: usize, f_in: usize, c: usize, w: &Weight, bias: &Weight);

    /// Start running what is queued (a no-op on the CPU).
    fn flush(&mut self);

    /// Per-op time since the last call, if the backend measures it.
    fn take_profile(&mut self) -> String {
        String::new()
    }
}

/// Output length of a 3-wide, stride-2, padding-1 conv.
pub fn s2_len(n: usize) -> usize {
    (n + 1) / 2
}
