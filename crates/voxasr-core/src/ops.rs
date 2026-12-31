//! The op interface that model definitions are written against, and that
//! each backend implements. Ops are coarse and fused on purpose: a model
//! needs about ten of them, and each has one kernel per backend.
//!
//! Two traits, because weights and activations live differently:
//!
//! - [`WeightSink`] receives a model's weights at load. What it builds is
//!   immutable and shared (`Arc`) by every session on the model.
//! - [`Ops`] is one session's view: activation buffers in arenas, and the
//!   ops themselves. Ops record work (a GPU backend batches it); `flush` and
//!   `read` run it and report failures. A failure while recording (an
//!   allocation the device refused) is kept and returned by the next
//!   `flush` or `read`.
//!
//! Layout conventions: activations are row-major `[rows][cols]` f32. A
//! matrix weight is `[n][k]` row-major (one output per row), the layout
//! PyTorch's Linear and GGUF's `ne = [k, n]` both use. `matmul` computes
//! `out[m][n] = act(sum_k x[m][k] * w[n][k] + bias[n])`, then either stores
//! it or adds `accumulate * value` to what `out` holds.

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Act {
    None,
    Relu,
    Silu,
    Sigmoid,
    /// GELU, tanh approximation: 0.5 x (1 + tanh(sqrt(2/pi) (x + 0.044715 x^3))).
    Gelu,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum DType {
    F32,
    F16,
    /// ggml's Q8_0: blocks of 32 int8 values with one f16 scale.
    Q8_0,
    /// ggml's Q4_K: super-blocks of 256 values in 144 bytes (see `kquant`).
    Q4K,
    /// ggml's Q5_K: super-blocks of 256 values in 176 bytes (see `kquant`).
    Q5K,
    /// ggml's Q6_K: super-blocks of 256 values in 210 bytes (see `kquant`).
    Q6K,
}

impl DType {
    /// ggml's K-quants, whose rows are super-blocks of 256 values.
    pub fn is_kquant(self) -> bool {
        matches!(self, DType::Q4K | DType::Q5K | DType::Q6K)
    }
}

/// Why a backend could not run.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum EngineError {
    /// The device was lost (driver reset, GPU hang, unplugged); every later
    /// call on it fails the same way. Drop the model and load it again,
    /// on the CPU if need be.
    DeviceLost,
    /// The device ran out of memory.
    OutOfDeviceMemory,
    /// A submission did not finish in time. The device is treated as lost.
    Timeout,
    /// The model or op needs something this backend or device lacks.
    Unsupported(String),
    /// Anything else (a driver call failed, a shape that cannot fit).
    Failed(String),
}

impl std::fmt::Display for EngineError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            EngineError::DeviceLost => write!(f, "device lost"),
            EngineError::OutOfDeviceMemory => write!(f, "out of device memory"),
            EngineError::Timeout => write!(f, "device timed out"),
            EngineError::Unsupported(s) => write!(f, "unsupported: {}", s),
            EngineError::Failed(s) => write!(f, "{}", s),
        }
    }
}

impl std::error::Error for EngineError {}

impl From<EngineError> for String {
    fn from(e: EngineError) -> String {
        e.to_string()
    }
}

/// An activation buffer, sized when it is created, or a view of one that
/// starts `off` values in (only matmul inputs take views).
#[derive(Clone, Copy, Debug)]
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

/// A group of activation buffers that are freed together.
pub type ArenaId = u32;

/// A resident weight: `rows x cols` values, an index into the backend's weight set.
#[derive(Clone, Copy, Debug)]
pub struct Weight {
    pub id: u32,
    pub rows: usize,
    pub cols: usize,
    pub dtype: DType,
}

/// Receives a model's weights at load.
pub trait WeightSink {
    /// An F16 matrix given as the concatenation of `parts` (little-endian halves).
    fn weight_f16(&mut self, parts: &[&[u8]], rows: usize, cols: usize) -> Result<Weight, EngineError>;
    fn weight_f32(&mut self, data: &[f32], rows: usize, cols: usize) -> Result<Weight, EngineError>;
    /// A Q8_0 matrix given as the concatenation of `parts` (ggml blocks of 34
    /// bytes: an f16 scale, then 32 int8 values). `cols` is a multiple of 32.
    fn weight_q8_0(&mut self, _parts: &[&[u8]], _rows: usize, _cols: usize) -> Result<Weight, EngineError> {
        Err(EngineError::Unsupported(String::from("Q8_0 weights")))
    }
    /// A Q4_K, Q5_K or Q6_K matrix given as the concatenation of `parts` (ggml
    /// super-blocks of 256 values per row). `cols` is a multiple of 256.
    fn weight_kquant(&mut self, _parts: &[&[u8]], _rows: usize, _cols: usize, dtype: DType) -> Result<Weight, EngineError> {
        Err(EngineError::Unsupported(format!("{:?} weights", dtype)))
    }
    /// A resident matrix that is a byte range of the model file, if the
    /// backend loaded the file's tensor data in bulk.
    fn weight_in_file(&mut self, _file_offset: usize, _rows: usize, _cols: usize, _dtype: DType) -> Option<Weight> {
        None
    }
    /// If this sink replays pre-packed weights (e.g. from a panel cache),
    /// claim the next weight without requiring the caller to read or convert
    /// tensor bytes from the source. Normal packing sinks return `None`.
    fn take_cached(&mut self, _rows: usize, _cols: usize, _dtype: DType) -> Option<Weight> {
        None
    }
}

pub trait Ops {
    fn name(&self) -> String;

    /// A new, empty arena.
    fn arena_create(&mut self) -> ArenaId;
    /// A buffer of `len` f32 values in `arena`, zeroed.
    fn buffer(&mut self, arena: ArenaId, len: usize) -> Result<Buf, EngineError>;
    /// Free every buffer of `arena`. Its `Buf`s must not be used again.
    fn arena_free(&mut self, arena: ArenaId);

    /// Copy `data` into the start of `b`, now.
    fn write(&mut self, b: Buf, data: &[f32]) -> Result<(), EngineError>;
    /// Like `write`, but may be queued with the work that follows.
    fn upload(&mut self, b: Buf, data: &[f32]) -> Result<(), EngineError> {
        self.write(b, data)
    }
    /// Runs all queued work, then copies `out.len()` values from the start of `b`.
    fn read(&mut self, b: Buf, out: &mut [f32]) -> Result<(), EngineError>;
    /// Runs all queued work, then the index of the first largest of the
    /// first `n` values of `x` (NaN never wins). `x` must hold `n + 1`
    /// values (a GPU kernel may read one past).
    fn argmax(&mut self, x: Buf, n: usize) -> Result<usize, EngineError> {
        let mut v = vec![0.0f32; n];
        self.read(x, &mut v)?;
        Ok(argmax(&v))
    }

    fn matmul(&mut self, x: Buf, w: &Weight, bias: Option<&Weight>, out: Buf, m: usize, act: Act, accumulate: f32);
    fn layer_norm(&mut self, x: Buf, out: Buf, rows: usize, cols: usize, gamma: &Weight, beta: &Weight, eps: f32);
    /// RMSNorm per row: out[r][c] = x[r][c] / sqrt(mean(x[r]^2) + eps) * gamma[c].
    fn rms_norm(&mut self, x: Buf, out: Buf, rows: usize, cols: usize, gamma: &Weight, eps: f32);
    /// out[r][c] = x[r][c] * sigmoid(x[r][c + cols]); x has 2*cols columns.
    fn glu(&mut self, x: Buf, out: Buf, rows: usize, cols: usize);
    /// out[r][c] = silu(x[r][c]) * x[r][c + cols]; x has 2*cols columns.
    fn swiglu(&mut self, x: Buf, out: Buf, rows: usize, cols: usize);
    /// Depthwise conv over time (kernel `w.cols`, centered, zero padded), then
    /// `* scale + shift` per channel, then SiLU. x and out are [t][c].
    fn dwconv1d_bn_silu(&mut self, x: Buf, out: Buf, t: usize, c: usize, w: &Weight, scale: &Weight, shift: &Weight);
    /// Relative-position self-attention (Transformer-XL style, as in NeMo's
    /// RelPositionMultiHeadAttention) without the output projection.
    /// qkv is [t][3*d] (q, then k, then v), pos is [2t-1][d] already projected,
    /// u and v are [heads][dk]; out is [t][d]. Query i attends to keys j with
    /// |i - j| <= window, or to every key when window is 0.
    #[allow(clippy::too_many_arguments)]
    fn rel_attention(&mut self, qkv: Buf, pos: Buf, u: &Weight, v: &Weight, out: Buf, t: usize, heads: usize, dk: usize, window: usize);
    /// Multi-head scaled dot-product self-attention without positions (the
    /// Transformer encoder's, as in NeMo's MultiHeadAttention), without the
    /// output projection. qkv is [t][3*d] (q, then k, then v); out is
    /// [t][d]. Query i attends to every key j, or with `future = Some(f)`
    /// only to keys j <= i + f (NeMo's `diag` mask; 0 is causal).
    fn attention(&mut self, qkv: Buf, out: Buf, t: usize, heads: usize, dk: usize, future: Option<usize>);
    /// Multi-head scaled dot-product self-attention with a per-query sliding
    /// window (no positions): query `i` attends keys `j` in
    /// `[i.saturating_sub(left - 1), (i + right.max(1)).min(t))` (i.e.
    /// `0 <= i - j < left` or `0 < j - i < right`; requires `left >= 1`).
    /// `qkv` is `[t][3 * heads * dk]` (q, k, v); `out` is `[t][heads * dk]`.
    #[allow(clippy::too_many_arguments)]
    fn attention_window(&mut self, qkv: Buf, out: Buf, t: usize, heads: usize, dk: usize, left: usize, right: usize);
    /// Multi-head scaled dot-product attention of `rows` queries over `n_kv`
    /// keys (the Transformer decoder's self- and cross-attention), without
    /// the output projection. Query `r`, head `h` is `q[r * q_stride + h *
    /// dk ..]`; key and value `j` of head `h` are `k[j * kv_stride + h * dk
    /// ..]` and `v[j * kv_stride + h * dk ..]` (k and v may be views of one
    /// buffer); out is [rows][heads * dk]. Scores are scaled by 1/sqrt(dk).
    /// With `causal = Some(p0)`, query r sits at position p0 + r and attends
    /// keys j <= p0 + r; with `None`, every key.
    fn mha(&mut self, q: Buf, q_stride: usize, k: Buf, v: Buf, kv_stride: usize, out: Buf, rows: usize, n_kv: usize, heads: usize, dk: usize, causal: Option<usize>);
    /// Grouped-query attention: as `mha`, with `kv_heads` key/value heads
    /// shared evenly across `heads` query heads (`heads % kv_heads == 0`).
    #[allow(clippy::too_many_arguments)]
    fn gqa(&mut self, q: Buf, q_stride: usize, k: Buf, v: Buf, kv_stride: usize, out: Buf, rows: usize, n_kv: usize, heads: usize, kv_heads: usize, dk: usize, causal: Option<usize>);
    /// out[i] = act(x[i]) for the first `n` values.
    fn activate(&mut self, x: Buf, out: Buf, n: usize, act: Act);
    /// 3x3, stride 2, padding 1 conv from one input channel to `c` channels,
    /// plus bias and ReLU. x is [t_in][f_in]; out is [t_out][f_out][c].
    fn conv2d_s2_relu(&mut self, x: Buf, out: Buf, t_in: usize, f_in: usize, w: &Weight, bias: &Weight);
    /// As `conv2d_s2_relu` with SiLU instead of ReLU.
    fn conv2d_s2_silu(&mut self, x: Buf, out: Buf, t_in: usize, f_in: usize, w: &Weight, bias: &Weight);
    /// Depthwise 3x3, stride 2, padding 1 conv plus bias. x is
    /// [t_in][f_in][c]; out is [t_out][f_out][c].
    fn dwconv2d_s2(&mut self, x: Buf, out: Buf, t_in: usize, f_in: usize, c: usize, w: &Weight, bias: &Weight);

    // The ops below serve the conformer variants (GigaAM, cache-aware
    // streaming FastConformers); see `conformer.rs` and `gigaam.rs`.

    /// As `conv2d_s2_relu` with causal padding (NeMo's CausalConv2D): two
    /// zero rows and columns before the input and one after, so output o
    /// reads inputs 2o-2 ..= 2o on both axes. out is
    /// [causal_s2_len(t_in)][causal_s2_len(f_in)][c].
    fn conv2d_s2_relu_causal(&mut self, x: Buf, out: Buf, t_in: usize, f_in: usize, w: &Weight, bias: &Weight);
    /// As `dwconv2d_s2` with causal padding (see `conv2d_s2_relu_causal`).
    fn dwconv2d_s2_causal(&mut self, x: Buf, out: Buf, t_in: usize, f_in: usize, c: usize, w: &Weight, bias: &Weight);
    /// Depthwise conv over time with `left` frames of left context and
    /// `w.cols - 1 - left` of right context (zero padded), plus the bias if
    /// any. x and out are [t][c].
    #[allow(clippy::too_many_arguments)]
    fn dwconv1d(&mut self, x: Buf, out: Buf, t: usize, c: usize, w: &Weight, bias: Option<&Weight>, left: usize);
    /// `rel_attention` under NeMo's `chunked_limited` mask: frames are cut
    /// into chunks of `chunk`, and a query in chunk c attends to the keys of
    /// chunks c - left_chunks ..= c.
    #[allow(clippy::too_many_arguments)]
    fn rel_attention_chunked(&mut self, qkv: Buf, pos: Buf, u: &Weight, v: &Weight, out: Buf, t: usize, heads: usize, dk: usize, chunk: usize, left_chunks: usize);
    /// im2col for a 1-D conv over time: out[o][q * c + ch] =
    /// x[o * stride + q - pad][ch] (zero outside 0..t_in), for q < k and the
    /// `conv_len(t_in, k, stride, pad)` output frames. x is [t_in][c].
    /// With `round_f16` each value is rounded to binary16 (to nearest,
    /// ties to even), as ggml's im2col does for its conv ops.
    #[allow(clippy::too_many_arguments)]
    fn unfold1d(&mut self, x: Buf, out: Buf, t_in: usize, c: usize, k: usize, stride: usize, pad: usize, round_f16: bool);
    /// Rotary position embedding per head of `dk` values (rotate-half
    /// pairs e and e + dk/2): out = x * cos + rotate_half(x) * sin. `table`
    /// is [rows][dk]: dk/2 cosines, then dk/2 sines, for each row's
    /// position. x and out are [rows][heads * dk].
    fn rope(&mut self, x: Buf, out: Buf, rows: usize, heads: usize, dk: usize, table: Buf);
    /// Copy x [rows][cols] (row stride `x_stride`) into columns
    /// `out_col .. out_col + cols` of out (row stride `out_stride`).
    #[allow(clippy::too_many_arguments)]
    fn copy_cols(&mut self, x: Buf, out: Buf, rows: usize, cols: usize, x_stride: usize, out_stride: usize, out_col: usize);
    /// out[i] += x[i] for the first `n` values.
    fn add_to(&mut self, x: Buf, out: Buf, n: usize);
    /// For each row r of x [rows][cols]: out[2r] = the index of its largest
    /// value (the first on ties), out[2r + 1] = 0.
    fn argmax_rows(&mut self, x: Buf, out: Buf, rows: usize, cols: usize);

    /// Run what is queued and wait for it (a no-op on the CPU), returning
    /// the first failure since the last flush.
    fn flush(&mut self) -> Result<(), EngineError>;

    /// Copy the first `n` values of `src` into `dst`, after the queued work.
    /// The default reads them back and writes them; backends queue a copy.
    fn copy(&mut self, src: Buf, dst: Buf, n: usize) -> Result<(), EngineError> {
        let mut v = vec![0.0f32; n];
        self.read(src, &mut v)?;
        self.write(dst, &v)
    }
    /// out[i] += x[i] for the first `n` values.
    fn add(&mut self, x: Buf, out: Buf, n: usize);
    /// The im2col of a 3-tap 1-D conv with padding 1: x is [t_in][c], out is
    /// [t_out][c * 3] with out[t][ch * 3 + k] = x[t * stride + k - 1][ch]
    /// (0 outside x), t_out = (t_in - 1) / stride + 1. A conv weight stored
    /// as PyTorch's [out][c][3] is then an ordinary [out][c * 3] matrix.
    fn im2col_k3(&mut self, x: Buf, out: Buf, t_in: usize, c: usize, stride: usize);

    // Ops for GigaAM-v4 Zapformer.

    /// Interleaved rotary position embedding per head of `dk` values
    /// (adjacent pairs 2e and 2e+1): out[2e] = x[2e]*cos - x[2e+1]*sin,
    /// out[2e+1] = x[2e]*sin + x[2e+1]*cos. `table` is [rows][dk] (dk/2
    /// cosines then dk/2 sines). May run in place (`x.id == out.id`).
    fn rope_interleaved(&mut self, x: Buf, out: Buf, rows: usize, heads: usize, dk: usize, table: Buf);
    /// out[i] = alpha * x[i] + beta * y[i] for the first `n` values. May
    /// alias `out` with `x` and/or `y`.
    fn scale_add(&mut self, x: Buf, y: Buf, out: Buf, n: usize, alpha: f32, beta: f32);
    /// out[i] = x[i] * y[i] for the first `n` values. May alias `out` with
    /// `x` and/or `y`.
    fn mul(&mut self, x: Buf, y: Buf, out: Buf, n: usize);
    /// out[r][c] = x[r * x_stride + c] * sigmoid(gate[r * gate_stride + gate_col + c]).
    #[allow(clippy::too_many_arguments)]
    fn gated_mul(&mut self, x: Buf, gate: Buf, out: Buf, rows: usize, cols: usize, x_stride: usize, gate_stride: usize, gate_col: usize);
    /// For each channel ch < c: m = mean_{r < t}(x[r][ch]) * weight[ch];
    /// out[r][ch] += m. x and out are [t][c].
    fn temporal_mean_add(&mut self, x: Buf, out: Buf, t: usize, c: usize, weight: &Weight);
    /// 3x3 2-D im2col: x is [t_in][f_in][c]; out is [t_out * f_out][9 * c]
    /// with columns ordered ((kt * 3 + kf) * c + ch).
    #[allow(clippy::too_many_arguments)]
    fn unfold2d(&mut self, x: Buf, out: Buf, t_in: usize, f_in: usize, c: usize, stride: usize, pad_t_top: usize, pad_t_bot: usize, pad_f_left: usize, pad_f_right: usize);
    /// Depthwise 3x3 stride-1 conv plus bias, channels last: x and out are
    /// [t][f][c]; w is [c][9]; bias is [c].
    #[allow(clippy::too_many_arguments)]
    fn dwconv2d_k3(&mut self, x: Buf, out: Buf, t: usize, f: usize, c: usize, pad_t_top: usize, pad_f_left: usize, w: &Weight, bias: &Weight);
    /// Transpose each [m][n] slice of [batch][m][n] into [batch][n][m].
    fn transpose_last2(&mut self, x: Buf, out: Buf, batch: usize, m: usize, n: usize);

    /// Per-op time since the last call, if the backend measures it.
    fn take_profile(&mut self) -> String {
        String::new()
    }
}

/// The index of the first largest value (NaN never wins).
pub fn argmax(v: &[f32]) -> usize {
    let mut best = 0;
    let mut bv = f32::NEG_INFINITY;
    for (i, &x) in v.iter().enumerate() {
        if x > bv {
            bv = x;
            best = i;
        }
    }
    best
}

/// Output length of a 3-wide, stride-2, padding-1 conv.
pub fn s2_len(n: usize) -> usize {
    (n + 1) / 2
}

/// Output length of a 3-wide, stride-2 conv with causal padding (2 before, 1 after).
pub fn causal_s2_len(n: usize) -> usize {
    n / 2 + 1
}

/// Output length of a `k`-wide conv with stride `stride` and `pad` zeros on each side.
pub fn conv_len(n: usize, k: usize, stride: usize, pad: usize) -> usize {
    if n + 2 * pad < k {
        0
    } else {
        (n + 2 * pad - k) / stride + 1
    }
}
