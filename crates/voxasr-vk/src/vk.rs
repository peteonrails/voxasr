//! The Vulkan backend.
//!
//! - [`VkLoader`] receives the weights: the model file's F16 tensor data is
//!   streamed into resident buffers of about `BULK_PIECE` bytes each
//!   (`load_bulk`) and matrices are views into them; anything transformed at load (fused LSTM weights, folded
//!   BatchNorm, reordered columns) goes into chunk buffers. F16 stays F16.
//!   Q8_0 is repacked as int8 values followed by f16 scales and dequantized
//!   in the shaders.
//! - [`VkWeights`] is the immutable result, shared by every session.
//! - [`VkOps`] is a session: its own command buffer, fence and staging
//!   ([`Stream`]), and activation arenas. Ops record dispatches; `flush`
//!   submits the batch, so a transcription is one submit plus the reads.

use crate::ctx::{f32_bytes, f32_bytes_mut, Buffer, DeviceCtx, Stream, KERNEL_NAMES};
use std::sync::Arc;
use voxasr_core::ops::{causal_s2_len, conv_len, s2_len, Act, ArenaId, Buf, DType, EngineError, Ops, Weight, WeightSink};

pub const K_GEMM_F16: u32 = 0;
pub const K_GEMM_F32: u32 = 1;
const K_LAYERNORM: u32 = 2;
const K_GLU: u32 = 3;
const K_DWCONV1D: u32 = 4;
const K_ATTENTION: u32 = 5;
const K_CONV2D: u32 = 6;
const K_DWCONV2D: u32 = 7;
const K_GEMM_REDUCE: u32 = 8;
const K_ATTENTION_LONG: u32 = 9;
pub const K_GEMV_F16: u32 = 10;
pub const K_DEC_STEP: u32 = 11;
pub const K_ARGMAX: u32 = 12;
const ATT_SHORT_T: usize = 1024;
const K_GEMM_SMALL16: u32 = 13;
const K_GEMM_SMALL32: u32 = 14;
const K_GEMM_SMALL64: u32 = 15;
/// Up to this many rows, an F16 matmul uses the bandwidth-bound kernel.
const SMALL_M: usize = 16;
const K_ATTENTION_FLASH: u32 = 16;
/// From this length on, attention uses the query-blocked online-softmax kernel.
const FLASH_T: usize = 128;
const K_GEMM_BIG4: u32 = 17;
const K_GEMM_BIG8: u32 = 18;
const K_GEMM_Q8: u32 = 19;
const K_GEMM_SMALL16_Q8: u32 = 20;
const K_GEMM_SMALL32_Q8: u32 = 21;
const K_GEMM_SMALL64_Q8: u32 = 22;
const K_GEMM_BIG4_Q8: u32 = 23;
pub const K_GEMV_Q8: u32 = 24;
const K_QUANT_Q8: u32 = 25;
const K_ATTENTION_PLAIN: u32 = 26;
const K_ACT: u32 = 27;
const K_ATTENTION_FLASH64: u32 = 28;
const K_ATTENTION_PLAIN_FLASH: u32 = 29;
/// Longest sequence the plain attention kernel takes (its score array).
const ATT_PLAIN_MAX_T: usize = 1024;
pub(crate) const K_REPACK_Q8: u32 = 30;
/// Q4_K kernels (gemm, small16, small32, small64, big4); Q6_K follow at +5.
const K_GEMM_Q4K: u32 = 31;
const K_GEMM_Q6K: u32 = 36;
const K_QUANT_Q8K: u32 = 41;
const K_MHA: u32 = 42;
const K_MHA_COMBINE: u32 = 43;
const K_ATTENTION_FLASH160: u32 = 44;
/// One-row products with the activation quantized in the workgroup: Q8_0, Q4_K, Q6_K.
const K_GEMV1_Q8: u32 = 45;
const K_GEMV1_Q4K: u32 = 46;
const K_GEMV1_Q6K: u32 = 47;
/// Longest K the one-row products take (their shared activation row).
const GEMV1_MAX_K: usize = 4096;
/// Large-M Q8_0 products on packed int8 dot products (when the device has them).
const K_QUANT_Q8I: u32 = 48;
const K_GEMM_BIG4_Q8I: u32 = 49;
const K_GEMM_BIG4_Q4KI: u32 = 50;
const K_ADD: u32 = 56;
const K_IM2COL3: u32 = 57;
const K_ATTENTION_ROWS64: u32 = 58;
const K_GEMV1_F16: u32 = 59;
const K_GEMM_CM_F16: u32 = 60;
const K_GEMM_CM_Q8: u32 = 61;
const K_GEMM_CM_Q4K: u32 = 62;
const K_RMSNORM: u32 = 63;
const K_ROPE_INTERLEAVED: u32 = 64;
const K_SCALE_ADD: u32 = 65;
const K_GATED_MUL: u32 = 66;
const K_TEMPORAL_MEAN_ADD: u32 = 67;
const K_UNFOLD2D: u32 = 68;
const K_DWCONV2D_K3: u32 = 69;
const K_TRANSPOSE_LAST2: u32 = 70;
const K_SWIGLU: u32 = 71;
const K_MUL: u32 = 72;
/// Q5_K kernels (gemm, small16, small32, small64, big4), then one-row gemv1.
const K_GEMM_Q5K: u32 = 73;
const K_GEMV1_Q5K: u32 = 78;
const K_ATTENTION_WINDOW: u32 = 79;
/// Longest K the one-row F16 product takes (its shared activation row).
const GEMV1_F16_MAX_K: usize = 5120;
/// Most keys `mha` takes (its score array).
pub const MHA_MAX_KEYS: usize = 4096;
const K_DWCONV1D_PLAIN: u32 = 51;
const K_UNFOLD1D: u32 = 52;
const K_ROPE: u32 = 53;
const K_COPY_COLS: u32 = 54;
const K_ADD_TO: u32 = 55;
/// Split K until a GEMM has about this many workgroups.
const TARGET_GROUPS: usize = 320;

const CHUNK_BYTES: u64 = 64 << 20;
/// Target size of one bulk weight buffer. One 1.2 GB buffer was placed in
/// GTT whenever VRAM was busy (the kernel falls back for an allocation it
/// cannot fit) and never moved back: a move is all or nothing, and a
/// command submission migrates only so many bytes. Pieces this size are
/// placed in VRAM by evicting idle buffers, as the reference's are.
const BULK_PIECE: u64 = 64 << 20;
/// The largest gap between tensors that one bulk piece spans.
const BULK_GAP: usize = 64 << 10;
pub const ATT_MAX_T: usize = 6144;
/// Whether matmul takes Q8_0 weights.
pub const Q8_MATMUL: bool = true;
/// Bytes at the end of a session's staging buffer kept for the decoder.
pub const DECODE_STAGING: u64 = 64 << 10;

pub(crate) fn push_addr(p: &mut Vec<u32>, a: u64) {
    p.push((a & 0xffff_ffff) as u32);
    p.push((a >> 32) as u32);
}

fn env_usize(k: &str, d: usize) -> usize {
    std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d)
}

fn ceil_div(a: usize, b: usize) -> u32 {
    ((a + b - 1) / b) as u32
}

/// Every weight's device address (and its dtype-specific layout), plus the
/// buffers that hold them.
pub struct VkWeights {
    addrs: Vec<u64>,
    _bulk: Vec<Buffer>,
    _chunks: Vec<Buffer>,
}

impl VkWeights {
    pub fn addr(&self, w: &Weight) -> u64 {
        self.addrs[w.id as usize]
    }
}

/// Builds [`VkWeights`] on a device.
pub struct VkLoader {
    ctx: Arc<DeviceCtx>,
    stream: Stream,
    addrs: Vec<u64>,
    /// Bulk pieces: each holds file bytes `[start, start + len)`, sorted.
    bulk: Vec<(Buffer, usize, usize)>,
    /// The file with the Q8_0 tensors the GPU repacks at `finish`, and their
    /// ranges `(start, len)`, sorted, adjacent ones merged.
    raw_q8: (String, Vec<(usize, usize)>),
    /// Pending repacks: (file offset, destination address, blocks).
    repacks: Vec<(u64, u64, usize)>,
    chunks: Vec<Buffer>,
    chunk_used: u64,
}

impl VkLoader {
    pub fn new(ctx: &Arc<DeviceCtx>) -> Result<VkLoader, EngineError> {
        Ok(VkLoader { ctx: ctx.clone(), stream: Stream::new(ctx, 64 << 20)?, addrs: Vec::new(), bulk: Vec::new(), raw_q8: (String::new(), Vec::new()), repacks: Vec::new(), chunks: Vec::new(), chunk_used: 0 })
    }

    pub fn ctx(&self) -> &Arc<DeviceCtx> {
        &self.ctx
    }

    /// Upload the file ranges `tensors` (`(start, len)`, the tensors to be
    /// used as they are) of the file at `path` into resident buffers of
    /// about `BULK_PIECE` bytes, split between tensors; `weight_in_file`
    /// then hands out views of them. A piece covers a run of tensors whose
    /// gaps are at most `BULK_GAP` (alignment, small F32 vectors): in a
    /// Q8_0 file the F16 tensors sit between Q8_0 ones, and spanning those
    /// put ~400 MB of unused Q8_0 bytes in VRAM.
    pub fn load_bulk(&mut self, path: &str, tensors: &[(usize, usize)]) -> Result<(), String> {
        self.bulk = self.upload_pieces(path, tensors)?;
        Ok(())
    }

    /// Repack these Q8_0 tensors (file ranges) on the GPU: matrices then
    /// come through `weight_in_file` with no host repack (reading, repacking
    /// and staging 585 MB on one thread was most of a Q8_0 load). `finish`
    /// reads them, a piece at a time, so the device never holds them twice.
    pub fn load_raw_q8(&mut self, path: &str, tensors: &[(usize, usize)]) {
        let mut t = tensors.to_vec();
        t.sort_unstable();
        // A weight may span adjacent tensors.
        t.dedup_by(|next, prev| {
            let adjacent = prev.0 + prev.1 == next.0;
            if adjacent {
                prev.1 += next.1;
            }
            adjacent
        });
        self.raw_q8 = (path.to_string(), t);
    }

    fn upload_pieces(&mut self, path: &str, tensors: &[(usize, usize)]) -> Result<Vec<(Buffer, usize, usize)>, String> {
        let mut out = Vec::new();
        let mut t: Vec<(usize, usize)> = tensors.iter().copied().filter(|r| r.1 > 0).collect();
        t.sort_unstable();
        let mut i = 0;
        while i < t.len() {
            let start = t[i].0;
            let mut end = t[i].0 + t[i].1;
            i += 1;
            while i < t.len() && t[i].0 <= end + BULK_GAP && ((t[i].0 + t[i].1 - start) as u64) <= BULK_PIECE {
                end = end.max(t[i].0 + t[i].1);
                i += 1;
            }
            let len = end - start;
            // 16 bytes of slack: repack_q8 may read one word past an odd block.
            let buf = self.ctx.buffer(len as u64 + 16, false).map_err(|e| format!("weight buffer: {}", e))?;
            self.stream.file_to_buffer(path, start as u64, len as u64, &buf, 0).map_err(|e| format!("loading weights: {}", e))?;
            out.push((buf, start, len));
        }
        Ok(out)
    }

    /// The piece of `pieces` holding file bytes `[offset, offset + bytes)`,
    /// as (its device address, the offset in it).
    fn find_piece(pieces: &[(Buffer, usize, usize)], offset: usize, bytes: usize) -> Option<(u64, usize)> {
        let at = pieces.partition_point(|p| p.1 <= offset);
        let (b, start, len) = at.checked_sub(1).map(|i| &pieces[i])?;
        if offset < *start || !voxasr_core::extents::range_fits(*len as u64, (offset - start) as u64, bytes as u64) {
            return None;
        }
        Some((b.addr, offset - start))
    }

    /// The weights, once every staged upload has landed.
    pub fn finish(mut self) -> Result<Arc<VkWeights>, EngineError> {
        self.complete()?;
        Ok(Arc::new(VkWeights { addrs: self.addrs, _bulk: self.bulk.into_iter().map(|b| b.0).collect(), _chunks: self.chunks }))
    }

    /// Land every staged upload and run the pending repacks.
    fn complete(&mut self) -> Result<(), EngineError> {
        self.stream.flush_staged()?;
        let repacks = std::mem::take(&mut self.repacks);
        self.stream.repack_q8_file(&self.raw_q8.0, repacks)?;
        self.raw_q8.1.clear();
        Ok(())
    }

    /// Reserve `bytes` (256-aligned) of chunk memory: (chunk index, offset).
    fn reserve(&mut self, bytes: u64) -> Result<(usize, u64), EngineError> {
        let need = (bytes + 255) / 256 * 256;
        let fits = match self.chunks.last() {
            Some(c) => self.chunk_used + need <= c.size,
            None => false,
        };
        if !fits {
            let size = need.max(CHUNK_BYTES);
            self.chunks.push(self.ctx.buffer(size, false)?);
            self.chunk_used = 0;
        }
        let off = self.chunk_used;
        self.chunk_used += need;
        Ok((self.chunks.len() - 1, off))
    }

    /// Reserve `len` bytes of chunk memory and stage them, written by `fill`.
    fn upload_with(&mut self, len: usize, rows: usize, cols: usize, dtype: DType, fill: &mut dyn FnMut(&mut [u8])) -> Result<Weight, EngineError> {
        let (ci, off) = self.reserve(len as u64)?;
        self.stream.stage(&self.chunks[ci], off, len, fill)?;
        let id = self.addrs.len() as u32;
        self.addrs.push(self.chunks[ci].addr + off);
        Ok(Weight { id, rows, cols, dtype })
    }

    fn upload(&mut self, parts: &[&[u8]], rows: usize, cols: usize, dtype: DType) -> Result<Weight, EngineError> {
        let total: usize = parts.iter().map(|p| p.len()).sum();
        self.upload_with(total, rows, cols, dtype, &mut |out| {
            let mut at = 0;
            for part in parts {
                out[at..at + part.len()].copy_from_slice(part);
                at += part.len();
            }
        })
    }
}

/// Q8_0 rows (ggml blocks) as the shaders read them, into `out`: `rows *
/// cols` int8 values, row-major, then `rows * cols / 32` f16 scales.
fn repack_q8(parts: &[&[u8]], rows: usize, cols: usize, out: &mut [u8]) {
    let (vals, scales) = out.split_at_mut(rows * cols);
    let mut b = 0;
    for part in parts {
        for blk in part.as_chunks::<34>().0 {
            vals[b * 32..b * 32 + 32].copy_from_slice(&blk[2..34]);
            scales[2 * b..2 * b + 2].copy_from_slice(&blk[..2]);
            b += 1;
        }
    }
}

/// Q6_K rows (ggml blocks) as the shaders read them, into `out`: `rows *
/// cols` int8 values `q - 32`, row-major, then one f32 scale `d * sc` per 16
/// values (exact: 11 by 8 significant bits).
fn repack_q6k(parts: &[&[u8]], rows: usize, cols: usize, out: &mut [u8]) {
    use voxasr_core::kquant::{q6k_raw, Q6K_BLOCK, QK_K};
    let (vals, scales) = out.split_at_mut(rows * cols);
    let mut scratch = Vec::new();
    let bytes: &[u8] = if parts.len() == 1 {
        parts[0]
    } else {
        for p in parts {
            scratch.extend_from_slice(p);
        }
        &scratch
    };
    for (b, blk) in bytes.as_chunks::<Q6K_BLOCK>().0.iter().enumerate() {
        let d = voxasr_core::kernels::f16_to_f32((blk[208] as u16) | ((blk[209] as u16) << 8));
        for i in 0..QK_K {
            vals[b * QK_K + i] = (q6k_raw(blk, i) as i32 - 32) as i8 as u8;
        }
        for j in 0..16 {
            let sc = d * (blk[192 + j] as i8 as f32);
            scales[(b * 16 + j) * 4..(b * 16 + j) * 4 + 4].copy_from_slice(&sc.to_le_bytes());
        }
    }
}

impl WeightSink for VkLoader {
    fn weight_f16(&mut self, parts: &[&[u8]], rows: usize, cols: usize) -> Result<Weight, EngineError> {
        let total: usize = parts.iter().map(|p| p.len()).sum();
        if !cols.is_multiple_of(2) || total != rows * cols * 2 {
            return Err(EngineError::Failed(String::from("weight_f16: size mismatch")));
        }
        self.upload(parts, rows, cols, DType::F16)
    }

    fn weight_f32(&mut self, data: &[f32], rows: usize, cols: usize) -> Result<Weight, EngineError> {
        if data.len() != rows * cols {
            return Err(EngineError::Failed(String::from("weight_f32: size mismatch")));
        }
        self.upload(&[f32_bytes(data)], rows, cols, DType::F32)
    }

    fn weight_q8_0(&mut self, parts: &[&[u8]], rows: usize, cols: usize) -> Result<Weight, EngineError> {
        let total: usize = parts.iter().map(|p| p.len()).sum();
        if !cols.is_multiple_of(32) || total != rows * cols / 32 * 34 {
            return Err(EngineError::Failed(String::from("weight_q8_0: size mismatch")));
        }
        let len = rows * cols + rows * cols / 32 * 2;
        self.upload_with(len, rows, cols, DType::Q8_0, &mut |out| repack_q8(parts, rows, cols, out))
    }

    fn weight_kquant(&mut self, parts: &[&[u8]], rows: usize, cols: usize, dtype: DType) -> Result<Weight, EngineError> {
        use voxasr_core::kquant::{Q4K_BLOCK, Q5K_BLOCK, Q6K_BLOCK, QK_K};
        let total: usize = parts.iter().map(|p| p.len()).sum();
        let bs = match dtype {
            DType::Q4K => Q4K_BLOCK,
            DType::Q5K => Q5K_BLOCK,
            DType::Q6K => Q6K_BLOCK,
            _ => return Err(EngineError::Failed(String::from("weight_kquant: not a K-quant"))),
        };
        if !cols.is_multiple_of(QK_K) || total != rows * cols / QK_K * bs {
            return Err(EngineError::Failed(String::from("weight_kquant: size mismatch")));
        }
        if dtype == DType::Q4K || dtype == DType::Q5K {
            // The shaders read Q4_K and Q5_K blocks as the file holds them.
            return self.upload(parts, rows, cols, dtype);
        }
        let len = rows * cols + rows * cols / 16 * 4;
        self.upload_with(len, rows, cols, dtype, &mut |out| repack_q6k(parts, rows, cols, out))
    }

    fn weight_in_file(&mut self, file_offset: usize, rows: usize, cols: usize, dtype: DType) -> Option<Weight> {
        match dtype {
            DType::Q4K | DType::Q5K => {
                use voxasr_core::kquant::{Q4K_BLOCK, Q5K_BLOCK, QK_K};
                if !cols.is_multiple_of(QK_K) {
                    return None;
                }
                let bs = if dtype == DType::Q4K { Q4K_BLOCK } else { Q5K_BLOCK };
                let (addr, off) = Self::find_piece(&self.bulk, file_offset, rows * cols / QK_K * bs)?;
                if !off.is_multiple_of(4) {
                    return None;
                }
                let id = self.addrs.len() as u32;
                self.addrs.push(addr + off as u64);
                Some(Weight { id, rows, cols, dtype })
            }
            DType::F16 => {
                let (addr, off) = Self::find_piece(&self.bulk, file_offset, rows * cols * 2)?;
                if !cols.is_multiple_of(8) || !off.is_multiple_of(16) {
                    return None;
                }
                let id = self.addrs.len() as u32;
                self.addrs.push(addr + off as u64);
                Some(Weight { id, rows, cols, dtype: DType::F16 })
            }
            DType::Q8_0 => {
                let nblk = rows * cols / 32;
                if !cols.is_multiple_of(32) {
                    return None;
                }
                let at = self.raw_q8.1.partition_point(|t| t.0 <= file_offset).checked_sub(1)?;
                let (start, len) = self.raw_q8.1[at];
                if !file_offset.is_multiple_of(4) || !voxasr_core::extents::range_fits(len as u64, (file_offset - start) as u64, (nblk * 34) as u64) {
                    return None;
                }
                let (ci, doff) = self.reserve((nblk * 34) as u64).ok()?;
                let dst = self.chunks[ci].addr + doff;
                self.repacks.push((file_offset as u64, dst, nblk));
                let id = self.addrs.len() as u32;
                self.addrs.push(dst);
                Some(Weight { id, rows, cols, dtype: DType::Q8_0 })
            }
            _ => None,
        }
    }
}

/// A Vulkan session.
pub struct VkOps {
    // First, so it is dropped (and waits for its last submission) before the
    // buffers below are freed.
    stream: Stream,
    ctx: Arc<DeviceCtx>,
    pub weights: Arc<VkWeights>,
    bufs: Vec<Option<Buffer>>,
    arenas: Vec<Vec<u32>>,
    /// Split-K partials.
    scratch: Option<Buffer>,
    /// Quantized activations for Q8_0 products.
    qscratch: Option<Buffer>,
    /// `argmax`'s result (two floats).
    argbuf: Option<Buffer>,
    /// `mha`'s per-split partials.
    mhascratch: Option<Buffer>,
    /// The first failure while recording, returned by the next flush or read.
    error: Option<EngineError>,
    pub gpu_ns: i64,
    pub dispatches: usize,
    pub submits: usize,
    pub max_submit_gpu_ns: i64,
    pub max_submit_wall_ns: u64,
    pub max_submit_dispatches: u64,
    /// Split command buffers once accumulated MACs reach this budget (0 = no
    /// auto-split; VOXVK_SUBMIT_GMAC in GMACs).
    max_submit_macs: f64,
    big_m: usize,
    big_tn: usize,
    small_target: usize,
    /// From this length on, head-width-64 attention runs a row per lane
    /// (`attention_rows64`; VOXVK_ROWS64_T).
    rows64_t: usize,
    /// One-row F16 products on `gemv1_f16` (off unless a model asks:
    /// `prefer_gemv1_f16`; VOXVK_GEMV1_F16 overrides).
    gemv1_f16: bool,
    /// Large-M F16, Q8_0 and Q4_K products on cooperative matrices when the
    /// device has them (VOXVK_COOPMAT_F16=0 turns them off).
    coopmat_f16: bool,
    /// Minimum M rows for cooperative-matrix GEMMs (VOXVK_CM_M).
    cm_m: usize,
    /// Target workgroups for cooperative-matrix split-K (VOXVK_CM_TARGET).
    cm_target: usize,
    /// How K-quant products quantize their activations: 0 not at all, 1 as
    /// Q8_0 (blocks of 32), 2 as Q8_K (blocks of 256, the default).
    kq_act: u32,
    /// From this many rows on, Q8_0 and Q4_K products use the int8 kernels.
    int8_m: usize,
}

impl VkOps {
    pub fn new(ctx: &Arc<DeviceCtx>, weights: Arc<VkWeights>) -> Result<VkOps, EngineError> {
        Ok(VkOps {
            stream: Stream::new(ctx, 1 << 20)?,
            ctx: ctx.clone(),
            weights,
            bufs: Vec::new(),
            arenas: Vec::new(),
            scratch: None,
            qscratch: None,
            argbuf: None,
            mhascratch: None,
            error: None,
            gpu_ns: 0,
            dispatches: 0,
            submits: 0,
            max_submit_gpu_ns: 0,
            max_submit_wall_ns: 0,
            max_submit_dispatches: 0,
            max_submit_macs: (env_usize("VOXVK_SUBMIT_GMAC", 64) as f64) * 1e9,
            big_m: env_usize("VOXASR_BIG_M", 128),
            big_tn: env_usize("VOXASR_BIG_TN", 4),
            small_target: env_usize("VOXASR_SMALL_TARGET", 256),
            rows64_t: env_usize("VOXVK_ROWS64_T", ATT_PLAIN_MAX_T + 1),
            gemv1_f16: env_usize("VOXVK_GEMV1_F16", 0) != 0,
            coopmat_f16: env_usize("VOXVK_COOPMAT_F16", 1) != 0,
            cm_m: env_usize("VOXVK_CM_M", 128),
            cm_target: env_usize("VOXVK_CM_TARGET", 320),
            int8_m: env_usize("VOXASR_VK_INT8_M", 17),
            kq_act: match std::env::var("VOXASR_VK_KQ_ACT").as_deref() {
                Ok("none") => 0,
                Ok("q8_0") => 1,
                _ => 2,
            },
        })
    }

    pub fn ctx(&self) -> &Arc<DeviceCtx> {
        &self.ctx
    }

    /// Whether Q8_0 and Q4_K products of `rows` rows run on the int8 kernels.
    pub fn int8_rows(&self, rows: usize) -> bool {
        self.ctx.int_dot && self.ctx.has(K_GEMM_BIG4_Q8I) && self.ctx.has(K_QUANT_Q8I) && rows >= self.int8_m
    }

    /// Minimum rows for cooperative-matrix Q8_0/Q4_K products, if active.
    pub fn coopmat_min_rows(&self) -> Option<usize> {
        if self.coopmat_f16 && self.ctx.coopmat && self.ctx.has(K_GEMM_CM_Q8) && self.ctx.has(K_GEMM_CM_Q4K) {
            Some(self.cm_m)
        } else {
            None
        }
    }

    /// Checks: no int8 or cooperative-matrix kernels, and K-quant activations
    /// quantized per 32 as the int8 kernels do, so their results can be
    /// compared with these.
    pub fn use_f32_kernels(&mut self) {
        self.int8_m = usize::MAX;
        self.coopmat_f16 = false;
        self.kq_act = 1;
    }

    /// The fence timeout the last submission used, in ns.
    pub fn last_timeout_ns(&self) -> u64 {
        self.stream.last_timeout_ns
    }

    /// Make the staging buffer hold `bytes` for uploads plus the decoder's
    /// area at its end.
    /// Run one-row F16 products on the single-dispatch GEMV (Whisper's
    /// decoder). Unless VOXVK_GEMV1_F16 is set, which wins.
    pub fn prefer_gemv1_f16(&mut self, on: bool) {
        if std::env::var("VOXVK_GEMV1_F16").is_err() {
            self.gemv1_f16 = on;
        }
    }

    /// Run large-M F16 products on cooperative matrices when the device
    /// has them (Whisper's encoder): activations are rounded to f16 on the
    /// way in, as ggml's cooperative-matrix GEMM rounds them. Unless
    /// VOXVK_COOPMAT_F16 is set, which wins.
    pub fn prefer_coopmat(&mut self, on: bool) {
        if std::env::var("VOXVK_COOPMAT_F16").is_err() {
            self.coopmat_f16 = on;
        }
    }

    /// Cooperative-matrix product for F16, Q8_0 or Q4_K weights: split-K
    /// when the output grid is small, any activation (including GELU) in the
    /// epilogue.
    fn matmul_cm(&mut self, kernel: u32, x: Buf, w: &Weight, bias: Option<&Weight>, out: Buf, m: usize, act: Act, accumulate: f32) {
        let (n, k) = (w.rows, w.cols);
        if !voxasr_core::extents::gemm_fits(x.len, out.len, m, k, n) {
            self.keep(Err(EngineError::Failed(format!("matmul: bad shape m={} k={} n={}", m, k, n))));
            return;
        }
        let mut flags: u32 = match act {
            Act::None => 0,
            Act::Relu => 2,
            Act::Silu => 4,
            Act::Sigmoid => 6,
            Act::Gelu => 16,
        };
        let groups = ceil_div(n, 128) as usize * ceil_div(m, 128) as usize;
        let mut splits = 1usize;
        if groups < self.cm_target && k >= 512 {
            splits = ((self.cm_target + groups - 1) / groups).min(k / 256).max(1);
        }
        let kchunk = ((k + splits - 1) / splits + 31) / 32 * 32;
        let splits = (k + kchunk - 1) / kchunk;
        let mut out_addr = self.baddr(out);
        if splits > 1 {
            let need = (splits * m * n * 4) as u64;
            if self.scratch.as_ref().map(|s| s.size < need).unwrap_or(true) {
                if self.stream.recording() {
                    if let Err(e) = self.flush() {
                        self.keep(Err(e));
                        return;
                    }
                }
                match self.ctx.buffer(need, false) {
                    Ok(b) => self.scratch = Some(b),
                    Err(e) => {
                        self.keep(Err(e));
                        return;
                    }
                }
            }
            out_addr = self.scratch.as_ref().map(|s| s.addr).unwrap_or(0);
        }
        let mut p: Vec<u32> = Vec::with_capacity(20);
        push_addr(&mut p, self.baddr(x));
        push_addr(&mut p, self.waddr(w));
        push_addr(&mut p, out_addr);
        match bias {
            Some(b) => {
                flags |= 1;
                push_addr(&mut p, self.waddr(b));
            }
            None => push_addr(&mut p, 0),
        }
        if accumulate != 0.0 {
            flags |= 8;
        }
        for v in [m, n, k, flags as usize, k, k, n, kchunk] {
            p.push(v as u32);
        }
        p.push(accumulate.to_bits());
        if kernel != K_GEMM_CM_F16 {
            p.push(0);
            let sa = self.wscale(w);
            push_addr(&mut p, sa);
        }
        self.dispatch(kernel, &p, ceil_div(n, 128), ceil_div(m, 128), splits as u32, (m * n * k) as f64);
        if splits > 1 {
            let mut r: Vec<u32> = Vec::with_capacity(12);
            push_addr(&mut r, out_addr);
            push_addr(&mut r, self.baddr(out));
            r.push(p[6]);
            r.push(p[7]);
            r.push(m as u32);
            r.push(n as u32);
            r.push(splits as u32);
            r.push(flags);
            r.push(n as u32);
            r.push(accumulate.to_bits());
            self.dispatch(K_GEMM_REDUCE, &r, ceil_div(m * n, 256), 1, 1, (m * n * splits) as f64);
        }
    }

    /// Run head-width-64 attention from `t` frames on on `attention_rows64`.
    /// Unless VOXVK_ROWS64_T is set, which wins.
    pub fn set_rows64_from(&mut self, t: usize) {
        if std::env::var("VOXVK_ROWS64_T").is_err() {
            self.rows64_t = t;
        }
    }

    pub fn ensure_staging(&mut self, bytes: u64) -> Result<(), EngineError> {
        self.stream.ensure_staging(bytes + DECODE_STAGING)
    }

    /// Byte offset of the decoder's staging area.
    pub fn decode_staging(&self) -> u64 {
        self.stream.staging.size - DECODE_STAGING
    }

    pub fn stage_write(&mut self, offset: u64, data: &[f32]) -> Result<(), EngineError> {
        self.stream.staging.host_write(offset, f32_bytes(data))
    }

    pub fn stage_read(&self, offset: u64, out: &mut [f32]) -> Result<(), EngineError> {
        self.stream.staging.host_read(offset, f32_bytes_mut(out))
    }

    fn keep(&mut self, r: Result<(), EngineError>) {
        if let Err(e) = r {
            if self.error.is_none() {
                self.error = Some(e);
            }
        }
    }

    fn buffer_of(&self, b: Buf) -> Option<&Buffer> {
        self.bufs.get(b.id as usize).and_then(|o| o.as_ref())
    }

    pub fn waddr(&self, w: &Weight) -> u64 {
        self.weights.addr(w)
    }

    /// Where a Q8_0 or repacked Q6_K weight's scales start (after its int8
    /// values), else 0.
    pub fn wscale(&self, w: &Weight) -> u64 {
        if w.dtype == DType::Q8_0 || w.dtype == DType::Q6K {
            self.weights.addr(w) + (w.rows * w.cols) as u64
        } else {
            0
        }
    }

    pub fn baddr(&self, b: Buf) -> u64 {
        match self.buffer_of(b) {
            Some(buf) => buf.addr + (b.off as u64) * 4,
            None => 0,
        }
    }

    /// Record a copy between a buffer and staging in the open batch.
    pub fn record_copy(&mut self, to_host: bool, b: Buf, staging_offset: u64, floats: usize) {
        let r = match self.bufs.get(b.id as usize).and_then(|o| o.as_ref()) {
            Some(buf) => self.stream.copy(to_host, buf, (b.off * 4) as u64, staging_offset, (floats * 4) as u64),
            None => Err(EngineError::Failed(String::from("copy: freed buffer"))),
        };
        self.keep(r);
    }

    pub fn dispatch(&mut self, kernel: u32, push: &[u32], gx: u32, gy: u32, gz: u32, macs: f64) {
        if self.error.is_some() {
            return;
        }
        let r = self.stream.dispatch(kernel, push, [gx, gy, gz], macs);
        self.keep(r);
        self.dispatches += 1;
        if self.error.is_none() && self.max_submit_macs > 0.0 && self.stream.batch_macs() >= self.max_submit_macs {
            let r = self.flush();
            self.keep(r);
        }
    }

    /// Fail with the kept error, if any.
    fn take_error(&mut self) -> Result<(), EngineError> {
        match self.error.take() {
            Some(e) => {
                // Drop what was recorded with it.
                if self.stream.recording() {
                    let _ = self.stream.submit();
                }
                Err(e)
            }
            None => Ok(()),
        }
    }
}

impl VkOps {
    /// `rel_attention` with a symmetric `window`, or with `chunk` != 0 a
    /// chunked_limited mask (`lchunks` chunks of left context).
    #[allow(clippy::too_many_arguments)]
    fn rel_attention_masked(&mut self, qkv: Buf, pos: Buf, u: &Weight, v: &Weight, out: Buf, t: usize, heads: usize, dk: usize, window: usize, chunk: usize, lchunks: usize) {
        use voxasr_core::extents::fits;
        let d = heads * dk;
        if t == 0 || t > ATT_MAX_T || dk > 256 {
            self.keep(Err(EngineError::Unsupported(format!("attention over {} frames (at most {})", t, ATT_MAX_T))));
            return;
        }
        if !(fits(qkv.len, t, 3 * d) && fits(pos.len, 2 * t - 1, d) && fits(out.len, t, d) && u.rows * u.cols >= d && v.rows * v.cols >= d) {
            self.keep(Err(EngineError::Failed(String::from("rel_attention: bad shape"))));
            return;
        }
        let mut p: Vec<u32> = Vec::with_capacity(15);
        push_addr(&mut p, self.baddr(qkv));
        push_addr(&mut p, self.baddr(pos));
        push_addr(&mut p, self.waddr(u));
        push_addr(&mut p, self.waddr(v));
        push_addr(&mut p, self.baddr(out));
        p.push(t as u32);
        p.push(heads as u32);
        p.push(dk as u32);
        p.push(window as u32);
        p.push(chunk as u32);
        p.push(lchunks as u32);
        let span = if chunk > 0 { ((lchunks + 1) * chunk).min(t) } else if window > 0 { (2 * window + 1).min(t) } else { t };
        let macs = (3 * t * span * d) as f64;
        let has = |k: u32| self.ctx.has(k);
        if dk == 128 && t >= FLASH_T && has(K_ATTENTION_FLASH) {
            self.dispatch(K_ATTENTION_FLASH, &p, ceil_div(t, 8), heads as u32, 1, macs);
        } else if dk == 160 && t >= FLASH_T && has(K_ATTENTION_FLASH160) {
            self.dispatch(K_ATTENTION_FLASH160, &p, ceil_div(t, 6), heads as u32, 1, macs);
        } else if dk == 64 && t >= FLASH_T && has(K_ATTENTION_FLASH64) {
            self.dispatch(K_ATTENTION_FLASH64, &p, ceil_div(t, 16), heads as u32, 1, macs);
        } else {
            let kernel = if t <= ATT_SHORT_T { K_ATTENTION } else { K_ATTENTION_LONG };
            self.dispatch(kernel, &p, t as u32, heads as u32, 1, macs);
        }
    }
}

impl VkOps {
    /// `conv2d_s2` with `lead` zero rows and columns before the input
    /// (1: padding 1 on both sides; 2: causal, 2 before and 1 after).
    #[allow(clippy::too_many_arguments)]
    fn conv2d_s2_lead(&mut self, x: Buf, out: Buf, t_in: usize, f_in: usize, w: &Weight, bias: &Weight, lead: usize, act: Act) {
        let s2 = |n: usize| if lead == 1 { s2_len(n) } else { causal_s2_len(n) };
        use voxasr_core::extents::fits;
        let c = w.rows;
        if !(w.cols == 9 && bias.cols >= c && fits(x.len, t_in, f_in) && fits(out.len, s2(t_in), s2(f_in) * c)) {
            self.keep(Err(EngineError::Failed(String::from("conv2d_s2: bad shape"))));
            return;
        }
        let mut p: Vec<u32> = Vec::with_capacity(13);
        push_addr(&mut p, self.baddr(x));
        push_addr(&mut p, self.baddr(out));
        push_addr(&mut p, self.waddr(w));
        push_addr(&mut p, self.waddr(bias));
        p.push(t_in as u32);
        p.push(f_in as u32);
        p.push(c as u32);
        p.push(lead as u32);
        p.push(if act == Act::Silu { 1 } else { 0 });
        let n = s2(t_in) * s2(f_in) * c;
        self.dispatch(K_CONV2D, &p, ceil_div(n, 256), 1, 1, (n * 9) as f64);
    }

    /// `dwconv2d_s2` with `lead` zero rows and columns before the input.
    #[allow(clippy::too_many_arguments)]
    fn dwconv2d_s2_lead(&mut self, x: Buf, out: Buf, t_in: usize, f_in: usize, c: usize, w: &Weight, bias: &Weight, lead: usize) {
        let s2 = |n: usize| if lead == 1 { s2_len(n) } else { causal_s2_len(n) };
        use voxasr_core::extents::fits;
        if !(w.rows == c && w.cols == 9 && bias.cols >= c && fits(x.len, t_in, f_in * c) && fits(out.len, s2(t_in), s2(f_in) * c)) {
            self.keep(Err(EngineError::Failed(String::from("dwconv2d_s2: bad shape"))));
            return;
        }
        let mut p: Vec<u32> = Vec::with_capacity(12);
        push_addr(&mut p, self.baddr(x));
        push_addr(&mut p, self.baddr(out));
        push_addr(&mut p, self.waddr(w));
        push_addr(&mut p, self.waddr(bias));
        p.push(t_in as u32);
        p.push(f_in as u32);
        p.push(c as u32);
        p.push(lead as u32);
        let n = s2(t_in) * s2(f_in) * c;
        self.dispatch(K_DWCONV2D, &p, ceil_div(n, 256), 1, 1, (n * 9) as f64);
    }
}

impl Ops for VkOps {
    fn name(&self) -> String {
        format!("vulkan:{} ({})", self.ctx.desc.index, self.ctx.desc.name)
    }

    fn arena_create(&mut self) -> ArenaId {
        self.arenas.push(Vec::new());
        (self.arenas.len() - 1) as ArenaId
    }

    fn buffer(&mut self, arena: ArenaId, len: usize) -> Result<Buf, EngineError> {
        let b = self.ctx.buffer((len * 4) as u64, false)?;
        let id = self.bufs.len() as u32;
        self.bufs.push(Some(b));
        match self.arenas.get_mut(arena as usize) {
            Some(a) => a.push(id),
            None => return Err(EngineError::Failed(String::from("buffer: no such arena"))),
        }
        Ok(Buf { id, len, off: 0 })
    }

    fn arena_free(&mut self, arena: ArenaId) {
        if self.stream.recording() {
            // Nothing recorded may still use these buffers when they go.
            let r = self.flush();
            self.keep(r);
        }
        if let Some(a) = self.arenas.get_mut(arena as usize) {
            for id in a.drain(..) {
                self.bufs[id as usize] = None;
            }
        }
    }

    fn write(&mut self, b: Buf, data: &[f32]) -> Result<(), EngineError> {
        if data.len() > b.len {
            return Err(EngineError::Failed(String::from("write: too long")));
        }
        self.flush()?;
        let Some(buf) = self.bufs.get(b.id as usize).and_then(|o| o.as_ref()) else {
            return Err(EngineError::Failed(String::from("write: freed buffer")));
        };
        self.stream.write(buf, (b.off * 4) as u64, f32_bytes(data))
    }

    fn upload(&mut self, b: Buf, data: &[f32]) -> Result<(), EngineError> {
        if data.len() > b.len {
            return Err(EngineError::Failed(String::from("upload: too long")));
        }
        if (data.len() as u64) * 4 + DECODE_STAGING > self.stream.staging.size {
            return self.write(b, data);
        }
        self.flush()?;
        self.stream.staging.host_write(0, f32_bytes(data))?;
        self.record_copy(false, b, 0, data.len());
        Ok(())
    }

    fn read(&mut self, b: Buf, out: &mut [f32]) -> Result<(), EngineError> {
        if out.len() > b.len {
            return Err(EngineError::Failed(String::from("read: too long")));
        }
        self.flush()?;
        let Some(buf) = self.bufs.get(b.id as usize).and_then(|o| o.as_ref()) else {
            return Err(EngineError::Failed(String::from("read: freed buffer")));
        };
        self.stream.read(buf, (b.off * 4) as u64, f32_bytes_mut(out))
    }

    fn matmul(&mut self, x: Buf, w: &Weight, bias: Option<&Weight>, out: Buf, m: usize, act: Act, accumulate: f32) {
        // One row against F16 weights: one dispatch, no split-K reduce, any
        // activation (GELU included) in its epilogue.
        if m == 1 && w.dtype == DType::F16 && w.cols.is_multiple_of(16) && w.cols <= GEMV1_F16_MAX_K && self.baddr(x).is_multiple_of(16) && self.gemv1_f16 && self.ctx.has(K_GEMV1_F16) {
            if !voxasr_core::extents::gemm_fits(x.len, out.len, 1, w.cols, w.rows) {
                self.keep(Err(EngineError::Failed(format!("matmul: bad shape k={} n={}", w.cols, w.rows))));
                return;
            }
            let mut flags: u32 = match act {
                Act::None => 0,
                Act::Relu => 2,
                Act::Silu => 4,
                Act::Sigmoid => 6,
                Act::Gelu => 16,
            };
            let mut p: Vec<u32> = Vec::with_capacity(20);
            push_addr(&mut p, self.baddr(x));
            push_addr(&mut p, self.waddr(w));
            push_addr(&mut p, self.baddr(out));
            match bias {
                Some(b) => {
                    flags |= 1;
                    push_addr(&mut p, self.waddr(b));
                }
                None => push_addr(&mut p, 0),
            }
            if accumulate != 0.0 {
                flags |= 8;
            }
            for v in [1, w.rows, w.cols, flags as usize, w.cols, w.cols, w.rows, w.cols] {
                p.push(v as u32);
            }
            p.push(accumulate.to_bits());
            self.dispatch(K_GEMV1_F16, &p, ceil_div(w.rows, 8), 1, 1, (w.rows * w.cols) as f64);
            return;
        }
        if self.coopmat_f16 && self.ctx.coopmat && m >= self.cm_m && self.baddr(x).is_multiple_of(16) {
            let cm = match w.dtype {
                DType::F16 if w.cols.is_multiple_of(8) => Some(K_GEMM_CM_F16),
                DType::Q8_0 if w.cols.is_multiple_of(32) => Some(K_GEMM_CM_Q8),
                DType::Q4K if w.cols.is_multiple_of(256) => Some(K_GEMM_CM_Q4K),
                _ => None,
            };
            if let Some(k_cm) = cm.filter(|&k_cm| self.ctx.has(k_cm)) {
                return self.matmul_cm(k_cm, x, w, bias, out, m, act, accumulate);
            }
        }
        // GELU is a pass of its own after the product (the GEMM epilogues
        // carry two bits of activation).
        if act == Act::Gelu {
            if accumulate != 0.0 {
                self.keep(Err(EngineError::Unsupported(String::from("matmul: GELU with accumulate"))));
                return;
            }
            self.matmul(x, w, bias, out, m, Act::None, 0.0);
            self.activate(out, out, m * w.rows, Act::Gelu);
            return;
        }
        let n = w.rows;
        let k = w.cols;
        if !voxasr_core::extents::gemm_fits(x.len, out.len, m, k, n) || m == 0 || !k.is_multiple_of(8) {
            self.keep(Err(EngineError::Failed(format!("matmul: bad shape m={} k={} n={}", m, k, n))));
            return;
        }
        let mut flags: u32 = match act {
            Act::None => 0,
            Act::Relu => 2,
            Act::Silu => 4,
            Act::Sigmoid => 6,
            Act::Gelu => 0,
        };
        // One row against quantized weights: one dispatch that quantizes
        // the row in the workgroup (as the passes below would) and reduces
        // each output's K without a split.
        let gemv = match w.dtype {
            DType::Q8_0 => Some(K_GEMV1_Q8),
            DType::Q4K if self.kq_act == 2 => Some(K_GEMV1_Q4K),
            DType::Q5K if self.kq_act == 2 => Some(K_GEMV1_Q5K),
            DType::Q6K if self.kq_act == 2 => Some(K_GEMV1_Q6K),
            _ => None,
        };
        // Q8_0 rows in steps of 32 values; Q8_K's reduction walks whole 1024s.
        let qblock = if w.dtype == DType::Q8_0 { 32 } else { 1024 };
        if let (1, Some(kernel)) = (m, gemv) {
            if k <= GEMV1_MAX_K && k.is_multiple_of(qblock) && self.baddr(x).is_multiple_of(16) {
                let mut p: Vec<u32> = Vec::with_capacity(22);
                push_addr(&mut p, self.baddr(x));
                push_addr(&mut p, self.waddr(w));
                push_addr(&mut p, self.baddr(out));
                match bias {
                    Some(b) => {
                        flags |= 1;
                        push_addr(&mut p, self.waddr(b));
                    }
                    None => push_addr(&mut p, 0),
                }
                if accumulate != 0.0 {
                    flags |= 8;
                }
                for v in [1, n, k, flags as usize, k, k, n, k] {
                    p.push(v as u32);
                }
                p.push(accumulate.to_bits());
                p.push(0);
                let sa = self.wscale(w);
                push_addr(&mut p, sa);
                self.dispatch(kernel, &p, ceil_div(n, 8), 1, 1, (n * k) as f64);
                return;
            }
        }
        // Q8_0: the activations are quantized first, as ggml does (on the
        // CPU and in its Vulkan integer-dot paths), and the GEMM reads those.
        let mut xaddr = self.baddr(x);
        let kq = w.dtype.is_kquant();
        if (kq && !k.is_multiple_of(256)) || (w.dtype == DType::Q8_0 && !k.is_multiple_of(32)) {
            self.keep(Err(EngineError::Failed(format!("matmul: {:?} weights with k={}", w.dtype, k))));
            return;
        }
        // Large-M Q8_0 runs on int8 dot products when the device has them
        // (VOXVK_INT_DOT=0 turns them off): the activations then go to the
        // GEMM as int8 values plus a scale per block instead of q * d.
        let int8_kernel = if w.dtype == DType::Q4K { K_GEMM_BIG4_Q4KI } else { K_GEMM_BIG4_Q8I };
        let int8 = (w.dtype == DType::Q8_0 || (w.dtype == DType::Q4K && k.is_multiple_of(256)))
            && m >= self.int8_m
            && self.ctx.int_dot
            && self.ctx.has(int8_kernel)
            && self.ctx.has(K_QUANT_Q8I)
            && self.baddr(x).is_multiple_of(16);
        let quant_kernel = match w.dtype {
            DType::Q8_0 | DType::Q4K if int8 => Some((K_QUANT_Q8I, 4usize, 256usize)),
            DType::Q8_0 => Some((K_QUANT_Q8, 4usize, 256usize)),
            DType::Q4K | DType::Q5K | DType::Q6K if self.kq_act == 1 => Some((K_QUANT_Q8, 4, 256)),
            DType::Q4K | DType::Q5K | DType::Q6K if self.kq_act == 2 => Some((K_QUANT_Q8K, 256, 64)),
            _ => None,
        };
        if let Some((qk, block, wg)) = quant_kernel {
            let need = (m * k * 4) as u64;
            if self.qscratch.as_ref().map(|s| s.size < need).unwrap_or(true) {
                if self.stream.recording() {
                    if let Err(e) = self.flush() {
                        self.keep(Err(e));
                        return;
                    }
                }
                match self.ctx.buffer(need, false) {
                    Ok(b) => self.qscratch = Some(b),
                    Err(e) => {
                        self.keep(Err(e));
                        return;
                    }
                }
            }
            let qa = self.qscratch.as_ref().map(|s| s.addr).unwrap_or(0);
            let mut q: Vec<u32> = Vec::with_capacity(8);
            push_addr(&mut q, xaddr);
            push_addr(&mut q, qa);
            q.push(m as u32);
            q.push(k as u32);
            if int8 {
                push_addr(&mut q, qa + (m * k) as u64);
            }
            self.dispatch(qk, &q, ceil_div(m * k / block, wg), 1, 1, (m * k) as f64);
            xaddr = qa;
        }
        let mut p: Vec<u32> = Vec::with_capacity(17);
        push_addr(&mut p, xaddr);
        push_addr(&mut p, self.waddr(w));
        push_addr(&mut p, self.baddr(out));
        match bias {
            Some(b) => {
                flags |= 1;
                push_addr(&mut p, self.waddr(b));
            }
            None => push_addr(&mut p, 0),
        }
        if accumulate != 0.0 {
            flags |= 8;
        }
        let q8 = w.dtype == DType::Q8_0 || kq;
        let small = (w.dtype == DType::F16 || q8) && m <= SMALL_M && !int8;
        // The quantized large-M kernels exist for TN = 4 only. A device
        // without room for a large-M kernel's tiles (see `caps`) runs the
        // 64x64 GEMM instead, and TN = 4 when TN = 8 does not fit.
        let big_tn = if q8 || !self.ctx.has(K_GEMM_BIG8) { 4 } else { self.big_tn };
        let big_kernel = match w.dtype {
            DType::Q4K => K_GEMM_Q4K + 4,
            DType::Q5K => K_GEMM_Q5K + 4,
            DType::Q6K => K_GEMM_Q6K + 4,
            DType::Q8_0 => K_GEMM_BIG4_Q8,
            _ if big_tn == 8 => K_GEMM_BIG8,
            _ => K_GEMM_BIG4,
        };
        let big = ((w.dtype == DType::F16 || q8) && m >= self.big_m && self.ctx.has(big_kernel)) || int8;
        let (col_tile, row_tile, k_quantum) = if small {
            (64, m, 128)
        } else if big {
            (16 * big_tn, 128, 32)
        } else {
            (64, 64, 32)
        };
        let groups = ceil_div(n, col_tile) as usize * ceil_div(m, row_tile) as usize;
        let target = if small { self.small_target } else { TARGET_GROUPS };
        let mut splits = 1;
        if groups < target {
            splits = ((target + groups - 1) / groups).min(k / (2 * k_quantum)).max(1);
        }
        let kchunk = ((k + splits - 1) / splits + k_quantum - 1) / k_quantum * k_quantum;
        let splits = (k + kchunk - 1) / kchunk;
        if splits > 1 {
            let need = (splits * m * n * 4) as u64;
            let grow = match &self.scratch {
                Some(s) => s.size < need,
                None => true,
            };
            if grow {
                if self.stream.recording() {
                    if let Err(e) = self.flush() {
                        self.keep(Err(e));
                        return;
                    }
                }
                match self.ctx.buffer(need, false) {
                    Ok(b) => self.scratch = Some(b),
                    Err(e) => {
                        self.keep(Err(e));
                        return;
                    }
                }
            }
            // The partial pass writes raw sums to the scratch buffer.
            let sa = self.scratch.as_ref().map(|s| s.addr).unwrap_or(0);
            p[4] = (sa & 0xffff_ffff) as u32;
            p[5] = (sa >> 32) as u32;
        }
        p.push(m as u32);
        p.push(n as u32);
        p.push(k as u32);
        p.push(flags);
        p.push(k as u32);
        p.push(k as u32);
        p.push(n as u32);
        p.push(kchunk as u32);
        p.push(accumulate.to_bits());
        // bscale: an 8-byte aligned uvec2 after alpha.
        p.push(0);
        let sa = self.wscale(w);
        push_addr(&mut p, sa);
        let macs = (m * n * k) as f64;
        let kbase = match w.dtype {
            DType::Q4K => Some(K_GEMM_Q4K),
            DType::Q5K => Some(K_GEMM_Q5K),
            DType::Q6K => Some(K_GEMM_Q6K),
            _ => None,
        };
        if int8 {
            push_addr(&mut p, xaddr + (m * k) as u64);
            let kernel = if w.dtype == DType::Q4K { K_GEMM_BIG4_Q4KI } else { K_GEMM_BIG4_Q8I };
            self.dispatch(kernel, &p, ceil_div(n, 64), ceil_div(m, 128), splits as u32, macs);
        } else if let Some(kb) = kbase {
            if big {
                self.dispatch(kb + 4, &p, ceil_div(n, 16 * big_tn), ceil_div(m, 128), splits as u32, macs);
            } else if small {
                let off = if m <= 16 { 1 } else if m <= 32 { 2 } else { 3 };
                self.dispatch(kb + off, &p, ceil_div(n, 64), 1, splits as u32, macs);
            } else {
                self.dispatch(kb, &p, ceil_div(n, 64), ceil_div(m, 64), splits as u32, macs);
            }
        } else if big {
            let kernel = if q8 {
                K_GEMM_BIG4_Q8
            } else if big_tn == 8 {
                K_GEMM_BIG8
            } else {
                K_GEMM_BIG4
            };
            self.dispatch(kernel, &p, ceil_div(n, 16 * big_tn), ceil_div(m, 128), splits as u32, macs);
        } else if small {
            let kernel = match (m <= 16, m <= 32, q8) {
                (true, _, false) => K_GEMM_SMALL16,
                (false, true, false) => K_GEMM_SMALL32,
                (false, false, false) => K_GEMM_SMALL64,
                (true, _, true) => K_GEMM_SMALL16_Q8,
                (false, true, true) => K_GEMM_SMALL32_Q8,
                (false, false, true) => K_GEMM_SMALL64_Q8,
            };
            self.dispatch(kernel, &p, ceil_div(n, 64), 1, splits as u32, macs);
        } else {
            let kernel = match w.dtype {
                DType::F16 => K_GEMM_F16,
                DType::Q8_0 => K_GEMM_Q8,
                DType::F32 | DType::Q4K | DType::Q5K | DType::Q6K => K_GEMM_F32,
            };
            self.dispatch(kernel, &p, ceil_div(n, 64), ceil_div(m, 64), splits as u32, macs);
        }
        if splits > 1 {
            let mut r: Vec<u32> = Vec::with_capacity(12);
            r.push(p[4]);
            r.push(p[5]);
            push_addr(&mut r, self.baddr(out));
            r.push(p[6]);
            r.push(p[7]);
            r.push(m as u32);
            r.push(n as u32);
            r.push(splits as u32);
            r.push(flags);
            r.push(n as u32);
            r.push(accumulate.to_bits());
            self.dispatch(K_GEMM_REDUCE, &r, ceil_div(m * n, 256), 1, 1, (m * n * splits) as f64);
        }
    }

    fn layer_norm(&mut self, x: Buf, out: Buf, rows: usize, cols: usize, gamma: &Weight, beta: &Weight, eps: f32) {
        use voxasr_core::extents::fits;
        if !(fits(x.len, rows, cols) && fits(out.len, rows, cols) && gamma.rows * gamma.cols >= cols && beta.rows * beta.cols >= cols) {
            self.keep(Err(EngineError::Failed(String::from("layer_norm: bad shape"))));
            return;
        }
        let mut p: Vec<u32> = Vec::with_capacity(11);
        push_addr(&mut p, self.baddr(x));
        push_addr(&mut p, self.baddr(out));
        push_addr(&mut p, self.waddr(gamma));
        push_addr(&mut p, self.waddr(beta));
        p.push(rows as u32);
        p.push(cols as u32);
        p.push(eps.to_bits());
        self.dispatch(K_LAYERNORM, &p, rows as u32, 1, 1, (rows * cols) as f64);
    }

    fn rms_norm(&mut self, x: Buf, out: Buf, rows: usize, cols: usize, gamma: &Weight, eps: f32) {
        use voxasr_core::extents::fits;
        if !(fits(x.len, rows, cols) && fits(out.len, rows, cols) && gamma.rows * gamma.cols >= cols) {
            self.keep(Err(EngineError::Failed(String::from("rms_norm: bad shape"))));
            return;
        }
        if rows == 0 {
            return;
        }
        let mut p: Vec<u32> = Vec::with_capacity(9);
        push_addr(&mut p, self.baddr(x));
        push_addr(&mut p, self.baddr(out));
        push_addr(&mut p, self.waddr(gamma));
        p.push(rows as u32);
        p.push(cols as u32);
        p.push(eps.to_bits());
        self.dispatch(K_RMSNORM, &p, rows as u32, 1, 1, (2 * rows * cols) as f64);
    }

    fn glu(&mut self, x: Buf, out: Buf, rows: usize, cols: usize) {
        use voxasr_core::extents::fits;
        if !(fits(x.len, rows, 2 * cols) && fits(out.len, rows, cols)) {
            self.keep(Err(EngineError::Failed(String::from("glu: bad shape"))));
            return;
        }
        let mut p: Vec<u32> = Vec::with_capacity(6);
        push_addr(&mut p, self.baddr(x));
        push_addr(&mut p, self.baddr(out));
        p.push(rows as u32);
        p.push(cols as u32);
        self.dispatch(K_GLU, &p, ceil_div(rows * cols, 256), 1, 1, (rows * cols) as f64);
    }

    fn swiglu(&mut self, x: Buf, out: Buf, rows: usize, cols: usize) {
        use voxasr_core::extents::fits;
        if !(fits(x.len, rows, 2 * cols) && fits(out.len, rows, cols)) {
            self.keep(Err(EngineError::Failed(String::from("swiglu: bad shape"))));
            return;
        }
        let mut p: Vec<u32> = Vec::with_capacity(6);
        push_addr(&mut p, self.baddr(x));
        push_addr(&mut p, self.baddr(out));
        p.push(rows as u32);
        p.push(cols as u32);
        self.dispatch(K_SWIGLU, &p, ceil_div(rows * cols, 256), 1, 1, (rows * cols) as f64);
    }

    fn dwconv1d_bn_silu(&mut self, x: Buf, out: Buf, t: usize, c: usize, w: &Weight, scale: &Weight, shift: &Weight) {
        use voxasr_core::extents::fits;
        if !(fits(x.len, t, c) && fits(out.len, t, c) && w.rows == c && scale.rows * scale.cols >= c && shift.rows * shift.cols >= c) {
            self.keep(Err(EngineError::Failed(String::from("dwconv1d: bad shape"))));
            return;
        }
        let mut p: Vec<u32> = Vec::with_capacity(13);
        push_addr(&mut p, self.baddr(x));
        push_addr(&mut p, self.baddr(out));
        push_addr(&mut p, self.waddr(w));
        push_addr(&mut p, self.waddr(scale));
        push_addr(&mut p, self.waddr(shift));
        p.push(t as u32);
        p.push(c as u32);
        p.push(w.cols as u32);
        self.dispatch(K_DWCONV1D, &p, ceil_div(t * c, 256), 1, 1, (t * c * w.cols) as f64);
    }

    fn rel_attention(&mut self, qkv: Buf, pos: Buf, u: &Weight, v: &Weight, out: Buf, t: usize, heads: usize, dk: usize, window: usize) {
        self.rel_attention_masked(qkv, pos, u, v, out, t, heads, dk, window, 0, 0);
    }

    fn attention(&mut self, qkv: Buf, out: Buf, t: usize, heads: usize, dk: usize, future: Option<usize>) {
        use voxasr_core::extents::fits;
        let d = heads * dk;
        // The online-softmax kernels (head widths up to 64) have no length
        // limit; the plain one keeps every score of a row.
        let flash = dk <= 64 && t >= 64 && self.ctx.has(K_ATTENTION_PLAIN_FLASH);
        // From `rows64_t` frames on, or past the plain kernel's limit when
        // the device lacks the plain flash kernel.
        let rows64 = dk == 64 && (t >= self.rows64_t || (!flash && t > ATT_PLAIN_MAX_T)) && self.baddr(qkv).is_multiple_of(16) && self.ctx.has(K_ATTENTION_ROWS64);
        if t == 0 || (t > ATT_PLAIN_MAX_T && !flash && !rows64) || dk > 256 {
            self.keep(Err(EngineError::Unsupported(format!("plain attention over {} frames (at most {}), head width {}", t, ATT_PLAIN_MAX_T, dk))));
            return;
        }
        if !(fits(qkv.len, t, 3 * d) && fits(out.len, t, d)) {
            self.keep(Err(EngineError::Failed(String::from("attention: bad shape"))));
            return;
        }
        let mut p: Vec<u32> = Vec::with_capacity(9);
        push_addr(&mut p, self.baddr(qkv));
        push_addr(&mut p, self.baddr(out));
        p.push(t as u32);
        p.push(heads as u32);
        p.push(dk as u32);
        p.push(future.is_some() as u32);
        p.push(future.unwrap_or(0).min(u32::MAX as usize) as u32);
        if rows64 {
            self.dispatch(K_ATTENTION_ROWS64, &p, ceil_div(t, 256), heads as u32, 1, (2 * t * t * d) as f64);
        } else if flash {
            self.dispatch(K_ATTENTION_PLAIN_FLASH, &p, ceil_div(t, 32), heads as u32, 1, (2 * t * t * d) as f64);
        } else {
            self.dispatch(K_ATTENTION_PLAIN, &p, t as u32, heads as u32, 1, (2 * t * t * d) as f64);
        }
    }

    fn attention_window(&mut self, qkv: Buf, out: Buf, t: usize, heads: usize, dk: usize, left: usize, right: usize) {
        use voxasr_core::extents::fits;
        let d = heads * dk;
        if t == 0 || d == 0 {
            return;
        }
        if left == 0 || dk > 256 {
            self.keep(Err(EngineError::Unsupported(format!("attention_window: left={}, dk={}", left, dk))));
            return;
        }
        if !(fits(qkv.len, t, 3 * d) && fits(out.len, t, d)) {
            self.keep(Err(EngineError::Failed(String::from("attention_window: bad shape"))));
            return;
        }
        let mut p: Vec<u32> = Vec::with_capacity(9);
        push_addr(&mut p, self.baddr(qkv));
        push_addr(&mut p, self.baddr(out));
        p.push(t as u32);
        p.push(heads as u32);
        p.push(dk as u32);
        p.push(left as u32);
        p.push(right as u32);
        let span = (left + right.max(1)).min(t);
        self.dispatch(K_ATTENTION_WINDOW, &p, t as u32, heads as u32, 1, (2 * t * span * d) as f64);
    }

    fn argmax(&mut self, x: Buf, n: usize) -> Result<usize, EngineError> {
        if x.len < n + 1 || n == 0 {
            return Err(EngineError::Failed(String::from("argmax: bad shape")));
        }
        if self.argbuf.is_none() {
            if self.stream.recording() {
                self.flush()?;
            }
            self.argbuf = Some(self.ctx.buffer(16, false)?);
        }
        let ra = self.argbuf.as_ref().map(|b| b.addr).unwrap_or(0);
        let mut p: Vec<u32> = Vec::with_capacity(7);
        push_addr(&mut p, self.baddr(x));
        push_addr(&mut p, ra);
        p.push(n as u32);
        p.push(n as u32);
        p.push(0);
        self.dispatch(K_ARGMAX, &p, 1, 1, 1, n as f64);
        let at = self.decode_staging();
        let r = match self.argbuf.as_ref() {
            Some(b) => self.stream.copy(true, b, 0, at, 8),
            None => Err(EngineError::Failed(String::from("argmax: no buffer"))),
        };
        self.keep(r);
        self.flush()?;
        let mut res = [0.0f32; 2];
        self.stage_read(at, &mut res)?;
        Ok(res[0] as usize)
    }

    fn mha(&mut self, q: Buf, q_stride: usize, k: Buf, v: Buf, kv_stride: usize, out: Buf, rows: usize, n_kv: usize, heads: usize, dk: usize, causal: Option<usize>) {
        self.gqa(q, q_stride, k, v, kv_stride, out, rows, n_kv, heads, heads, dk, causal);
    }

    fn gqa(&mut self, q: Buf, q_stride: usize, k: Buf, v: Buf, kv_stride: usize, out: Buf, rows: usize, n_kv: usize, heads: usize, kv_heads: usize, dk: usize, causal: Option<usize>) {
        let d = heads * dk;
        let d_kv = kv_heads * dk;
        let need = |b: Buf, n: usize, stride: usize, w: usize| n == 0 || b.len >= (n - 1) * stride + w;
        if n_kv == 0 || n_kv > MHA_MAX_KEYS || dk > 256 || rows == 0 || kv_heads == 0 || !heads.is_multiple_of(kv_heads) {
            self.keep(Err(EngineError::Unsupported(format!("gqa over {} keys (at most {}), head width {}, {}/{} heads", n_kv, MHA_MAX_KEYS, dk, heads, kv_heads))));
            return;
        }
        if !(need(q, rows, q_stride, d) && need(k, n_kv, kv_stride, d_kv) && need(v, n_kv, kv_stride, d_kv) && voxasr_core::extents::fits(out.len, rows, d) && causal.is_none_or(|p0| p0 + rows <= n_kv)) {
            self.keep(Err(EngineError::Failed(String::from("gqa: bad shape"))));
            return;
        }
        // Split the keys so even one row keeps the GPU busy: about 8 splits
        // of 32 to 256 keys (mha.comp's score array), merged by mha_combine.
        // (One split up to 128 keys, saving the combine dispatch, measured
        // slower: 8 workgroups.)
        let chunk = n_kv.div_ceil(8).clamp(32, 256).div_ceil(16) * 16;
        let splits = n_kv.div_ceil(chunk);
        let need = (rows * heads * splits * (dk + 2) * 4) as u64;
        if splits > 1 && self.mhascratch.as_ref().map(|s| s.size < need).unwrap_or(true) {
            if self.stream.recording() {
                if let Err(e) = self.flush() {
                    self.keep(Err(e));
                    return;
                }
            }
            match self.ctx.buffer(need.max(1 << 20), false) {
                Ok(b) => self.mhascratch = Some(b),
                Err(e) => {
                    self.keep(Err(e));
                    return;
                }
            }
        }
        let part = if splits > 1 { self.mhascratch.as_ref().map(|s| s.addr).unwrap_or(0) } else { 0 };
        let mut p: Vec<u32> = Vec::with_capacity(19);
        push_addr(&mut p, self.baddr(q));
        push_addr(&mut p, self.baddr(k));
        push_addr(&mut p, self.baddr(v));
        push_addr(&mut p, self.baddr(out));
        push_addr(&mut p, part);
        p.push(q_stride as u32);
        p.push(kv_stride as u32);
        p.push(n_kv as u32);
        p.push(heads as u32);
        p.push(dk as u32);
        p.push(causal.is_some() as u32);
        p.push(causal.unwrap_or(0) as u32);
        p.push(chunk as u32);
        p.push(kv_heads as u32);
        self.dispatch(K_MHA, &p, rows as u32, heads as u32, splits as u32, (2 * rows * n_kv * d) as f64);
        if splits > 1 {
            let mut c: Vec<u32> = Vec::with_capacity(7);
            push_addr(&mut c, part);
            push_addr(&mut c, self.baddr(out));
            c.push(heads as u32);
            c.push(dk as u32);
            c.push(splits as u32);
            self.dispatch(K_MHA_COMBINE, &c, rows as u32, heads as u32, 1, (rows * d * splits) as f64);
        }
    }

    fn copy(&mut self, src: Buf, dst: Buf, n: usize) -> Result<(), EngineError> {
        if src.len < n || dst.len < n {
            return Err(EngineError::Failed(String::from("copy: too long")));
        }
        self.activate(src, dst, n, Act::None);
        Ok(())
    }

    fn add(&mut self, x: Buf, out: Buf, n: usize) {
        if x.len < n || out.len < n {
            self.keep(Err(EngineError::Failed(String::from("add: bad shape"))));
            return;
        }
        let mut p: Vec<u32> = Vec::with_capacity(5);
        push_addr(&mut p, self.baddr(x));
        push_addr(&mut p, self.baddr(out));
        p.push(n as u32);
        self.dispatch(K_ADD, &p, ceil_div(n, 256), 1, 1, n as f64);
    }

    fn im2col_k3(&mut self, x: Buf, out: Buf, t_in: usize, c: usize, stride: usize) {
        let t_out = (t_in - 1) / stride + 1;
        if !voxasr_core::extents::fits(x.len, t_in, c) || !voxasr_core::extents::fits(out.len, t_out, 3 * c) || stride == 0 {
            self.keep(Err(EngineError::Failed(String::from("im2col_k3: bad shape"))));
            return;
        }
        let mut p: Vec<u32> = Vec::with_capacity(8);
        push_addr(&mut p, self.baddr(x));
        push_addr(&mut p, self.baddr(out));
        for v in [t_in, c, stride, t_out] {
            p.push(v as u32);
        }
        self.dispatch(K_IM2COL3, &p, ceil_div(c, 256), t_out as u32, 1, (t_out * c * 3) as f64);
    }

    fn activate(&mut self, x: Buf, out: Buf, n: usize, act: Act) {
        if x.len < n || out.len < n {
            self.keep(Err(EngineError::Failed(String::from("activate: bad shape"))));
            return;
        }
        let a: u32 = match act {
            Act::None => 0,
            Act::Relu => 1,
            Act::Silu => 2,
            Act::Sigmoid => 3,
            Act::Gelu => 4,
        };
        let mut p: Vec<u32> = Vec::with_capacity(6);
        push_addr(&mut p, self.baddr(x));
        push_addr(&mut p, self.baddr(out));
        p.push(n as u32);
        p.push(a);
        self.dispatch(K_ACT, &p, ceil_div(n, 256), 1, 1, n as f64);
    }

    fn conv2d_s2_relu(&mut self, x: Buf, out: Buf, t_in: usize, f_in: usize, w: &Weight, bias: &Weight) {
        self.conv2d_s2_lead(x, out, t_in, f_in, w, bias, 1, Act::Relu);
    }

    fn conv2d_s2_silu(&mut self, x: Buf, out: Buf, t_in: usize, f_in: usize, w: &Weight, bias: &Weight) {
        self.conv2d_s2_lead(x, out, t_in, f_in, w, bias, 1, Act::Silu);
    }

    fn dwconv2d_s2(&mut self, x: Buf, out: Buf, t_in: usize, f_in: usize, c: usize, w: &Weight, bias: &Weight) {
        self.dwconv2d_s2_lead(x, out, t_in, f_in, c, w, bias, 1);
    }

    fn conv2d_s2_relu_causal(&mut self, x: Buf, out: Buf, t_in: usize, f_in: usize, w: &Weight, bias: &Weight) {
        self.conv2d_s2_lead(x, out, t_in, f_in, w, bias, 2, Act::Relu);
    }

    fn dwconv2d_s2_causal(&mut self, x: Buf, out: Buf, t_in: usize, f_in: usize, c: usize, w: &Weight, bias: &Weight) {
        self.dwconv2d_s2_lead(x, out, t_in, f_in, c, w, bias, 2);
    }

    fn dwconv1d(&mut self, x: Buf, out: Buf, t: usize, c: usize, w: &Weight, bias: Option<&Weight>, left: usize) {
        use voxasr_core::extents::fits;
        if !(fits(x.len, t, c) && fits(out.len, t, c) && w.rows == c && left < w.cols && bias.is_none_or(|b| b.rows * b.cols >= c)) {
            self.keep(Err(EngineError::Failed(String::from("dwconv1d: bad shape"))));
            return;
        }
        let mut p: Vec<u32> = Vec::with_capacity(13);
        push_addr(&mut p, self.baddr(x));
        push_addr(&mut p, self.baddr(out));
        push_addr(&mut p, self.waddr(w));
        push_addr(&mut p, match bias {
            Some(b) => self.waddr(b),
            None => self.waddr(w),
        });
        p.push(t as u32);
        p.push(c as u32);
        p.push(w.cols as u32);
        p.push(left as u32);
        p.push(bias.is_some() as u32);
        self.dispatch(K_DWCONV1D_PLAIN, &p, ceil_div(t * c, 256), 1, 1, (t * c * w.cols) as f64);
    }

    fn rel_attention_chunked(&mut self, qkv: Buf, pos: Buf, u: &Weight, v: &Weight, out: Buf, t: usize, heads: usize, dk: usize, chunk: usize, left_chunks: usize) {
        if chunk == 0 {
            self.keep(Err(EngineError::Failed(String::from("rel_attention_chunked: chunk 0"))));
            return;
        }
        self.rel_attention_masked(qkv, pos, u, v, out, t, heads, dk, 0, chunk, left_chunks);
    }

    fn unfold1d(&mut self, x: Buf, out: Buf, t_in: usize, c: usize, k: usize, stride: usize, pad: usize, round_f16: bool) {
        use voxasr_core::extents::fits;
        let t_out = conv_len(t_in, k, stride, pad);
        if !(stride > 0 && fits(x.len, t_in, c) && fits(out.len, t_out, k * c)) {
            self.keep(Err(EngineError::Failed(String::from("unfold1d: bad shape"))));
            return;
        }
        let mut p: Vec<u32> = Vec::with_capacity(11);
        push_addr(&mut p, self.baddr(x));
        push_addr(&mut p, self.baddr(out));
        p.push(t_in as u32);
        p.push(c as u32);
        p.push(k as u32);
        p.push(stride as u32);
        p.push(pad as u32);
        p.push(t_out as u32);
        p.push(round_f16 as u32);
        self.dispatch(K_UNFOLD1D, &p, ceil_div(t_out * k * c, 256), 1, 1, (t_out * k * c) as f64);
    }

    fn rope(&mut self, x: Buf, out: Buf, rows: usize, heads: usize, dk: usize, table: Buf) {
        use voxasr_core::extents::fits;
        let d = heads * dk;
        if !(dk.is_multiple_of(2) && fits(x.len, rows, d) && fits(out.len, rows, d) && fits(table.len, rows, dk)) {
            self.keep(Err(EngineError::Failed(String::from("rope: bad shape"))));
            return;
        }
        let mut p: Vec<u32> = Vec::with_capacity(9);
        push_addr(&mut p, self.baddr(x));
        push_addr(&mut p, self.baddr(out));
        push_addr(&mut p, self.baddr(table));
        p.push(rows as u32);
        p.push(heads as u32);
        p.push(dk as u32);
        self.dispatch(K_ROPE, &p, ceil_div(rows * d / 2, 256), 1, 1, (rows * d) as f64);
    }

    fn copy_cols(&mut self, x: Buf, out: Buf, rows: usize, cols: usize, x_stride: usize, out_stride: usize, out_col: usize) {
        use voxasr_core::extents::fits;
        if !(cols <= x_stride && out_col + cols <= out_stride && (rows == 0 || (rows - 1) * x_stride + cols <= x.len) && fits(out.len, rows, out_stride)) {
            self.keep(Err(EngineError::Failed(String::from("copy_cols: bad shape"))));
            return;
        }
        let mut p: Vec<u32> = Vec::with_capacity(9);
        push_addr(&mut p, self.baddr(x));
        push_addr(&mut p, self.baddr(out));
        p.push(rows as u32);
        p.push(cols as u32);
        p.push(x_stride as u32);
        p.push(out_stride as u32);
        p.push(out_col as u32);
        self.dispatch(K_COPY_COLS, &p, ceil_div(rows * cols, 256), 1, 1, (rows * cols) as f64);
    }

    fn add_to(&mut self, x: Buf, out: Buf, n: usize) {
        if x.len < n || out.len < n {
            self.keep(Err(EngineError::Failed(String::from("add_to: bad shape"))));
            return;
        }
        let mut p: Vec<u32> = Vec::with_capacity(5);
        push_addr(&mut p, self.baddr(x));
        push_addr(&mut p, self.baddr(out));
        p.push(n as u32);
        self.dispatch(K_ADD_TO, &p, ceil_div(n, 256), 1, 1, n as f64);
    }

    fn argmax_rows(&mut self, x: Buf, out: Buf, rows: usize, cols: usize) {
        use voxasr_core::extents::fits;
        if !(cols > 0 && fits(x.len, rows, cols) && out.len >= 2 * rows) {
            self.keep(Err(EngineError::Failed(String::from("argmax_rows: bad shape"))));
            return;
        }
        // The decoder's argmax: tokens [0, cols), no duration outputs.
        let mut p: Vec<u32> = Vec::with_capacity(7);
        push_addr(&mut p, self.baddr(x));
        push_addr(&mut p, self.baddr(out));
        p.push(cols as u32);
        p.push(cols as u32);
        p.push(0);
        self.dispatch(K_ARGMAX, &p, rows as u32, 1, 1, (rows * cols) as f64);
    }

    fn rope_interleaved(&mut self, x: Buf, out: Buf, rows: usize, heads: usize, dk: usize, table: Buf) {
        use voxasr_core::extents::fits;
        let d = heads * dk;
        if !(dk.is_multiple_of(2) && fits(x.len, rows, d) && fits(out.len, rows, d) && fits(table.len, rows, dk)) {
            self.keep(Err(EngineError::Failed(String::from("rope_interleaved: bad shape"))));
            return;
        }
        if rows == 0 || d == 0 {
            return;
        }
        let mut p: Vec<u32> = Vec::with_capacity(9);
        push_addr(&mut p, self.baddr(x));
        push_addr(&mut p, self.baddr(out));
        push_addr(&mut p, self.baddr(table));
        p.push(rows as u32);
        p.push(heads as u32);
        p.push(dk as u32);
        self.dispatch(K_ROPE_INTERLEAVED, &p, ceil_div(rows * d / 2, 256), 1, 1, (rows * d) as f64);
    }

    fn scale_add(&mut self, x: Buf, y: Buf, out: Buf, n: usize, alpha: f32, beta: f32) {
        if x.len < n || y.len < n || out.len < n {
            self.keep(Err(EngineError::Failed(String::from("scale_add: bad shape"))));
            return;
        }
        if n == 0 {
            return;
        }
        let mut p: Vec<u32> = Vec::with_capacity(9);
        push_addr(&mut p, self.baddr(x));
        push_addr(&mut p, self.baddr(y));
        push_addr(&mut p, self.baddr(out));
        p.push(n as u32);
        p.push(alpha.to_bits());
        p.push(beta.to_bits());
        self.dispatch(K_SCALE_ADD, &p, ceil_div(n, 256), 1, 1, n as f64);
    }

    fn mul(&mut self, x: Buf, y: Buf, out: Buf, n: usize) {
        if x.len < n || y.len < n || out.len < n {
            self.keep(Err(EngineError::Failed(String::from("mul: bad shape"))));
            return;
        }
        if n == 0 {
            return;
        }
        let mut p: Vec<u32> = Vec::with_capacity(7);
        push_addr(&mut p, self.baddr(x));
        push_addr(&mut p, self.baddr(y));
        push_addr(&mut p, self.baddr(out));
        p.push(n as u32);
        self.dispatch(K_MUL, &p, ceil_div(n, 256), 1, 1, n as f64);
    }

    fn gated_mul(&mut self, x: Buf, gate: Buf, out: Buf, rows: usize, cols: usize, x_stride: usize, gate_stride: usize, gate_col: usize) {
        use voxasr_core::extents::fits;
        if !(cols <= x_stride
            && gate_col + cols <= gate_stride
            && (rows == 0 || ((rows - 1) * x_stride + cols <= x.len && (rows - 1) * gate_stride + gate_col + cols <= gate.len))
            && fits(out.len, rows, cols))
        {
            self.keep(Err(EngineError::Failed(String::from("gated_mul: bad shape"))));
            return;
        }
        if rows == 0 || cols == 0 {
            return;
        }
        let mut p: Vec<u32> = Vec::with_capacity(11);
        push_addr(&mut p, self.baddr(x));
        push_addr(&mut p, self.baddr(gate));
        push_addr(&mut p, self.baddr(out));
        p.push(rows as u32);
        p.push(cols as u32);
        p.push(x_stride as u32);
        p.push(gate_stride as u32);
        p.push(gate_col as u32);
        self.dispatch(K_GATED_MUL, &p, ceil_div(rows * cols, 256), 1, 1, (rows * cols) as f64);
    }

    fn temporal_mean_add(&mut self, x: Buf, out: Buf, t: usize, c: usize, weight: &Weight) {
        use voxasr_core::extents::fits;
        if !(fits(x.len, t, c) && fits(out.len, t, c) && weight.cols == c) {
            self.keep(Err(EngineError::Failed(String::from("temporal_mean_add: bad shape"))));
            return;
        }
        if t == 0 || c == 0 {
            return;
        }
        let mut p: Vec<u32> = Vec::with_capacity(8);
        push_addr(&mut p, self.baddr(x));
        push_addr(&mut p, self.baddr(out));
        push_addr(&mut p, self.waddr(weight));
        p.push(t as u32);
        p.push(c as u32);
        self.dispatch(K_TEMPORAL_MEAN_ADD, &p, ceil_div(c, 256), 1, 1, (2 * t * c) as f64);
    }

    fn unfold2d(&mut self, x: Buf, out: Buf, t_in: usize, f_in: usize, c: usize, stride: usize, pad_t_top: usize, pad_t_bot: usize, pad_f_left: usize, pad_f_right: usize) {
        use voxasr_core::extents::fits;
        if stride == 0 || t_in + pad_t_top + pad_t_bot < 3 || f_in + pad_f_left + pad_f_right < 3 {
            self.keep(Err(EngineError::Failed(String::from("unfold2d: bad shape"))));
            return;
        }
        let t_out = (t_in + pad_t_top + pad_t_bot - 3) / stride + 1;
        let f_out = (f_in + pad_f_left + pad_f_right - 3) / stride + 1;
        let row_w = (9 * c).div_ceil(8) * 8;
        let n = t_out * f_out * row_w;
        if !(fits(x.len, t_in * f_in, c) && out.len >= n) {
            self.keep(Err(EngineError::Failed(String::from("unfold2d: buffer too small"))));
            return;
        }
        let mut p: Vec<u32> = Vec::with_capacity(12);
        push_addr(&mut p, self.baddr(x));
        push_addr(&mut p, self.baddr(out));
        p.push(t_in as u32);
        p.push(f_in as u32);
        p.push(c as u32);
        p.push(stride as u32);
        p.push(pad_t_top as u32);
        p.push(pad_f_left as u32);
        p.push(t_out as u32);
        p.push(f_out as u32);
        self.dispatch(K_UNFOLD2D, &p, ceil_div(n, 256), 1, 1, n as f64);
    }

    fn dwconv2d_k3(&mut self, x: Buf, out: Buf, t: usize, f: usize, c: usize, pad_t_top: usize, pad_f_left: usize, w: &Weight, bias: &Weight) {
        use voxasr_core::extents::fits;
        if !(fits(x.len, t * f, c) && fits(out.len, t * f, c) && w.rows == c && w.cols == 9 && bias.cols == c) {
            self.keep(Err(EngineError::Failed(String::from("dwconv2d_k3: bad shape"))));
            return;
        }
        let n = t * f * c;
        if n == 0 {
            return;
        }
        let mut p: Vec<u32> = Vec::with_capacity(13);
        push_addr(&mut p, self.baddr(x));
        push_addr(&mut p, self.baddr(out));
        push_addr(&mut p, self.waddr(w));
        push_addr(&mut p, self.waddr(bias));
        p.push(t as u32);
        p.push(f as u32);
        p.push(c as u32);
        p.push(pad_t_top as u32);
        p.push(pad_f_left as u32);
        self.dispatch(K_DWCONV2D_K3, &p, ceil_div(n, 256), 1, 1, (9 * n) as f64);
    }

    fn transpose_last2(&mut self, x: Buf, out: Buf, batch: usize, m: usize, n: usize) {
        use voxasr_core::extents::fits;
        if !(fits(x.len, batch, m * n) && fits(out.len, batch, m * n)) {
            self.keep(Err(EngineError::Failed(String::from("transpose_last2: bad shape"))));
            return;
        }
        let total = batch * m * n;
        if total == 0 {
            return;
        }
        let mut p: Vec<u32> = Vec::with_capacity(7);
        push_addr(&mut p, self.baddr(x));
        push_addr(&mut p, self.baddr(out));
        p.push(batch as u32);
        p.push(m as u32);
        p.push(n as u32);
        self.dispatch(K_TRANSPOSE_LAST2, &p, ceil_div(total, 256), 1, 1, total as f64);
    }

    fn flush(&mut self) -> Result<(), EngineError> {
        self.take_error()?;
        let ns = self.stream.submit()?;
        let st = self.stream.last_submit;
        if st.dispatches > 0 {
            self.gpu_ns += ns;
            self.submits += 1;
            if st.gpu_ns > self.max_submit_gpu_ns {
                self.max_submit_gpu_ns = st.gpu_ns;
            }
            if st.wall_ns > self.max_submit_wall_ns {
                self.max_submit_wall_ns = st.wall_ns;
                self.max_submit_dispatches = st.dispatches;
            }
        }
        Ok(())
    }

    fn take_profile(&mut self) -> String {
        let mut s = format!(
            "  gpu {:.2} ms over {} dispatches ({} submits, max submit {:.2} ms gpu / {:.2} ms wall, {} dispatches)\n",
            (self.gpu_ns as f64) / 1e6,
            self.dispatches,
            self.submits,
            (self.max_submit_gpu_ns as f64) / 1e6,
            (self.max_submit_wall_ns as f64) / 1e6,
            self.max_submit_dispatches,
        );
        if let Some((ns, calls)) = self.stream.take_kernel_times() {
            for (k, name) in KERNEL_NAMES.iter().enumerate() {
                if calls[k] > 0 {
                    s.push_str(&format!("    {:<15} {:>8.2} ms {:>6} calls\n", name, (ns[k] as f64) / 1e6, calls[k]));
                }
            }
        }
        self.gpu_ns = 0;
        self.dispatches = 0;
        self.submits = 0;
        self.max_submit_gpu_ns = 0;
        self.max_submit_wall_ns = 0;
        self.max_submit_dispatches = 0;
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ctx::Instance;
    use std::io::Write;

    /// The GPU repack of file-layout Q8_0 writes exactly what the host repack
    /// writes, for an even and an odd number of blocks, a tensor larger than
    /// a staging half, two weights sharing it and a weight spanning two
    /// tensors. Skipped without a Vulkan device.
    #[test]
    fn gpu_repack_matches_host_repack() {
        let Ok(inst) = Instance::new() else { return eprintln!("no Vulkan loader: skipped") };
        if inst.devices().is_empty() {
            return eprintln!("no Vulkan device: skipped");
        }
        let ctx = DeviceCtx::open(inst, 0).expect("device");
        // 12, 3, 255, 16 and 16 blocks. The last two have no padding between.
        let shapes = [(6usize, 64usize), (3usize, 32usize), (255usize, 32usize), (4usize, 128usize), (4usize, 128usize)];
        let mut file: Vec<u8> = Vec::new();
        let mut starts = Vec::new();
        let mut seed = 12345u32;
        for &(r, c) in &shapes {
            starts.push(file.len());
            for _ in 0..r * c / 32 {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                file.extend_from_slice(&((seed >> 16) as u16 & 0x3bff).to_le_bytes());
                for _ in 0..32 {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    file.push((seed >> 24) as u8);
                }
            }
            while !file.len().is_multiple_of(32) {
                file.push(0xee);
            }
        }
        let path = std::env::temp_dir().join(format!("voxasr-repack-test-{}.bin", std::process::id()));
        std::fs::File::create(&path).and_then(|mut f| f.write_all(&file)).expect("write test file");
        let p = path.to_string_lossy().into_owned();
        let mut l = VkLoader::new(&ctx).expect("loader");
        let ranges: Vec<(usize, usize)> = shapes.iter().zip(&starts).map(|(&(r, c), &s)| (s, r * c / 32 * 34)).collect();
        // Halves of 2 KiB hold 60 blocks.
        l.stream = Stream::new(&ctx, 4096).expect("stream");
        l.load_raw_q8(&p, &ranges);
        let mut pairs = Vec::new();
        let spanning = ((8usize, 128usize), (ranges[3].0, ranges[3].1 + ranges[4].1));
        for ((r, c), (s, n)) in shapes.iter().copied().zip(ranges.iter().copied()).chain([(shapes[2], ranges[2]), spanning]) {
            let gpu = l.weight_in_file(s, r, c, DType::Q8_0).expect("raw Q8_0 view");
            let host = l.weight_q8_0(&[&file[s..s + n]], r, c).expect("host repack");
            pairs.push((gpu, host, r * c + r * c / 32 * 2));
        }
        l.complete().expect("complete");
        let _ = std::fs::remove_file(&path);
        let read = |l: &mut VkLoader, w: &Weight, len: usize| -> Vec<u8> {
            let a = l.addrs[w.id as usize];
            let ci = l.chunks.iter().position(|c| a >= c.addr && a < c.addr + c.size).expect("chunk");
            let mut out = vec![0u8; len];
            let chunk = &l.chunks[ci];
            let off = a - chunk.addr;
            let (stream, chunk) = (&mut l.stream, &l.chunks[ci]);
            stream.read(chunk, off, &mut out).expect("read back");
            out
        };
        for (gpu, host, len) in &pairs {
            assert_eq!(read(&mut l, gpu, *len), read(&mut l, host, *len), "repack differs for {}x{}", gpu.rows, gpu.cols);
        }
    }

    /// Bulk-loaded zero-copy Q5_K (`weight_in_file`) computes the exact same
    /// matmul output as staged `weight_kquant`. Skipped without a Vulkan device.
    #[test]
    fn q5k_bulk_weight_in_file_matches_upload() {
        use voxasr_core::kernels::f32_to_f16;
        use voxasr_core::kquant::{Q5K_BLOCK, QK_K};
        let Ok(inst) = Instance::new() else { return eprintln!("no Vulkan loader: skipped") };
        if inst.devices().is_empty() {
            return eprintln!("no Vulkan device: skipped");
        }
        let ctx = DeviceCtx::open(inst, 0).expect("device");
        let (rows, cols) = (64usize, 1024usize);
        let nb = rows * cols / QK_K;
        let mut seed = 98765u32;
        let mut next = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed >> 8
        };
        let mut file = vec![0u8; 64]; // non-zero 64-byte aligned offset
        let start = file.len();
        for _ in 0..nb {
            file.extend_from_slice(&f32_to_f16((next() % 1000) as f32 * 1e-5 + 1e-5).to_le_bytes());
            file.extend_from_slice(&f32_to_f16((next() % 1000) as f32 * 1e-5).to_le_bytes());
            for _ in 0..172 {
                file.push((next() & 0xff) as u8);
            }
        }
        let nbytes = nb * Q5K_BLOCK;
        let path = std::env::temp_dir().join(format!("voxasr-q5k-bulk-{}.bin", std::process::id()));
        std::fs::File::create(&path).and_then(|mut f| f.write_all(&file)).expect("write test file");
        let p = path.to_string_lossy().into_owned();
        let mut l = VkLoader::new(&ctx).expect("loader");
        l.load_bulk(&p, &[(start, nbytes)]).expect("bulk upload");
        let w_bulk = l.weight_in_file(start, rows, cols, DType::Q5K).expect("bulk Q5_K view");
        let w_up = l.weight_kquant(&[&file[start..start + nbytes]], rows, cols, DType::Q5K).expect("staged Q5_K");
        let weights = l.finish().expect("finish");
        let _ = std::fs::remove_file(&path);

        let mut ops = VkOps::new(&ctx, weights).expect("ops");
        for m in [1usize, 5usize] {
            let x: Vec<f32> = (0..m * cols).map(|i| ((i * 23 % 101) as f32 - 50.0) * 0.03).collect();
            let a = ops.arena_create();
            let xb = ops.buffer(a, x.len()).unwrap();
            let o1 = ops.buffer(a, m * rows).unwrap();
            let o2 = ops.buffer(a, m * rows).unwrap();
            ops.write(xb, &x).unwrap();
            ops.matmul(xb, &w_bulk, None, o1, m, Act::None, 0.0);
            ops.matmul(xb, &w_up, None, o2, m, Act::None, 0.0);
            let mut r1 = vec![0.0f32; m * rows];
            let mut r2 = vec![0.0f32; m * rows];
            ops.read(o1, &mut r1).unwrap();
            ops.read(o2, &mut r2).unwrap();
            ops.arena_free(a);
            assert!(r1.iter().zip(&r2).all(|(a, b)| a.to_bits() == b.to_bits()), "m={}", m);
        }
    }
}

