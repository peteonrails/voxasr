//! The CPU backend.
//!
//! - [`CpuLoader`] is the [`WeightSink`]: matrices are packed once into
//!   panels (see `kernels`), binary16 stays binary16 and Q8_0 stays 8-bit;
//!   vectors and small matrices stay row-major f32. [`CpuWeights`] is the
//!   immutable result, shared by every session.
//! - [`CpuOps`] is a session: activation arenas plus the ops, run on a
//!   [`KernelSet`] over a [`Parallel`] pool.
//!
//! Products are routed by the number of rows `m` (frames):
//! - binary16 weights, `m <= fused_rows`: the fused tile kernel, which widens
//!   weights in registers as it streams them; jobs split the panels.
//! - otherwise: weights widened (or read, for f32) a panel set at a time, in
//!   slices of `k` that keep every row's slice of the activations in cache,
//!   and the f32 block kernel; jobs split the panels.
//! - Q8_0 weights: activations quantized per row and block of 32, integer
//!   tile kernel.
//! - one row (`m == 1`): `matvec4`.
//!
//! Each job builds its band of the output in thread-local tiles, then
//! writes it into the output's row pieces (one lock each) with the bias,
//! activation and accumulate rule applied.

use crate::kernels::{self, KernelSet, PANEL, Q8_BLOCK_BYTES};
use crate::kquant;
use crate::ops::{causal_s2_len, s2_len, Act, ArenaId, Buf, DType, EngineError, Ops, Weight, WeightSink};
use crate::par::{rows_mut, Parallel, Slots};
use std::cell::RefCell;
use std::sync::Arc;
use std::time::Instant;

/// Where a packed matrix lives in its arena.
#[derive(Clone, Copy, Debug)]
pub struct Span {
    pub chunk: usize,
    pub off: usize,
    pub len: usize,
}

/// A weight as the CPU keeps it.
pub enum CpuMat {
    /// Row-major f32 (vectors and matrices only used by element-wise ops).
    Rows(Vec<f32>),
    /// Row-major f32 stored in the `f32s` arena (e.g. from a read-only cache).
    RowsArena(Span),
    /// f32 panels `[np][k][16]`.
    F32 { n: usize, k: usize, np: usize, at: Span },
    /// binary16 panels `[np][k][16]`.
    F16 { n: usize, k: usize, np: usize, at: Span },
    /// Q8 panels: `np` panels of `k / 32` blocks of `Q8_BLOCK_BYTES`.
    Q8 { n: usize, k: usize, np: usize, at: Span },
    /// Q4_K panels: `np` panels of `k / 256` super-blocks of `Q4K_PANEL_BYTES`.
    Q4K { n: usize, k: usize, np: usize, at: Span },
    /// Q5_K panels: `np` panels of `k / 256` super-blocks of `Q5K_PANEL_BYTES`.
    Q5K { n: usize, k: usize, np: usize, at: Span },
    /// Q6_K panels: `np` panels of `k / 256` super-blocks of `Q6K_PANEL_BYTES`.
    Q6K { n: usize, k: usize, np: usize, at: Span },
}

/// Bytes per arena chunk: above glibc's largest mmap threshold (32 MB), so
/// every chunk is its own mapping and goes back to the system when freed,
/// and large enough that most of it lies in whole 2 MB pages.
const CHUNK_BYTES: usize = 64 << 20;

/// Read-only contiguous backing storage for an [`Arena`].
///
/// The facade crate implements this over a read-only `mmap` panel cache while
/// `voxasr-core` stays 100% safe Rust. Implementations must guarantee that
/// the slice starts on a 64-byte boundary so panel offsets remain 64-byte
/// aligned.
pub trait ArenaBacking<T>: Send + Sync {
    fn as_slice(&self) -> &[T];
}

/// Packed matrices of one element type, either in owned 64-byte-aligned heap
/// chunks or in a read-only shared backing (e.g. a memory-mapped panel cache).
pub enum Arena<T> {
    Owned {
        chunks: Vec<Vec<T>>,
        /// Elements used in the last chunk (from its aligned start).
        used: usize,
        /// Each chunk's first 64-byte aligned element.
        start: Vec<usize>,
    },
    Backed(Arc<dyn ArenaBacking<T>>),
}

impl<T: Default + Clone> Arena<T> {
    fn new() -> Arena<T> {
        Arena::Owned { chunks: Vec::new(), used: 0, start: Vec::new() }
    }

    /// Construct a read-only arena backed by `backing`.
    pub fn from_backing(backing: Arc<dyn ArenaBacking<T>>) -> Arena<T> {
        Arena::Backed(backing)
    }

    fn alloc(&mut self, len: usize, advise: Option<Advise>) -> Span {
        let Arena::Owned { chunks, used, start } = self else {
            panic!("Arena::alloc on read-only backed arena");
        };
        let size = std::mem::size_of::<T>();
        let align = 64 / size;
        let room = match chunks.last() {
            Some(c) => c.len() - start[chunks.len() - 1],
            None => 0,
        };
        let at = (*used + align - 1) / align * align;
        if chunks.is_empty() || at + len > room {
            let n = (CHUNK_BYTES / size).max(len) + align;
            let v = vec![T::default(); n];
            if let Some(a) = advise {
                a(v.as_ptr() as usize, n * size);
            }
            let addr = v.as_ptr() as usize;
            let first = ((64 - addr % 64) % 64) / size;
            chunks.push(v);
            start.push(first);
            *used = len;
            return Span { chunk: chunks.len() - 1, off: first, len };
        }
        *used = at + len;
        let c = chunks.len() - 1;
        Span { chunk: c, off: start[c] + at, len }
    }

    #[inline]
    pub fn slice(&self, s: Span) -> &[T] {
        match self {
            Arena::Owned { chunks, .. } => &chunks[s.chunk][s.off..s.off + s.len],
            Arena::Backed(b) => &b.as_slice()[s.off..s.off + s.len],
        }
    }

    fn slice_mut(&mut self, s: Span) -> &mut [T] {
        let Arena::Owned { chunks, .. } = self else {
            panic!("Arena::slice_mut on read-only backed arena");
        };
        &mut chunks[s.chunk][s.off..s.off + s.len]
    }
}

/// Bytes per serialized [`CpuMat`] record in a panel cache table.
pub const CACHE_MAT_RECORD_BYTES: usize = 32;

/// Signature of the CPU panel packing layout (PANEL, Q8/K-quant block sizes).
/// Included in panel cache headers so any layout change automatically
/// invalidates stale caches.
pub const PANEL_CACHE_LAYOUT_SIG: u64 = ((PANEL as u64) & 0xff)
    | (((Q8_BLOCK_BYTES as u64) & 0x3fff) << 8)
    | (((kquant::Q4K_PANEL_BYTES as u64) & 0x3fff) << 22)
    | (((kquant::Q5K_PANEL_BYTES as u64) & 0x3fff) << 36)
    | (((kquant::Q6K_PANEL_BYTES as u64) & 0x3fff) << 50);

/// Serialized descriptor table and arena element counts for saving [`CpuWeights`].
pub struct WeightCacheLayout {
    pub table: Vec<u8>,
    pub n_mats: usize,
    pub f32_len: usize,
    pub f16_len: usize,
    pub q8_len: usize,
}

#[inline]
fn align_up(v: usize, align: usize) -> usize {
    (v + align - 1) / align * align
}

const ZEROS_64: [u8; 64] = [0u8; 64];

pub struct CpuWeights {
    pub mats: Vec<CpuMat>,
    pub f32s: Arena<f32>,
    pub f16s: Arena<u16>,
    pub q8s: Arena<u8>,
}

impl CpuWeights {
    /// Resident bytes of the weights.
    pub fn bytes(&self) -> usize {
        let mut b = 0;
        for m in &self.mats {
            b += match m {
                CpuMat::Rows(v) => v.len() * 4,
                CpuMat::RowsArena(at) => at.len * 4,
                CpuMat::F32 { at, .. } => at.len * 4,
                CpuMat::F16 { at, .. } => at.len * 2,
                CpuMat::Q8 { at, .. } | CpuMat::Q4K { at, .. } | CpuMat::Q5K { at, .. } | CpuMat::Q6K { at, .. } => at.len,
            };
        }
        b
    }

    #[inline]
    pub fn rows(&self, w: &Weight) -> &[f32] {
        match &self.mats[w.id as usize] {
            CpuMat::Rows(v) => v,
            CpuMat::RowsArena(at) => self.f32s.slice(*at),
            _ => &[],
        }
    }

    /// Compute the 64-byte-aligned panel cache layout and descriptor table.
    pub fn cache_layout(&self) -> WeightCacheLayout {
        let mut table = Vec::with_capacity(self.mats.len() * CACHE_MAT_RECORD_BYTES);
        let mut f32_off = 0usize;
        let mut f16_off = 0usize;
        let mut q8_off = 0usize;
        let mut push_rec = |kind: u8, n: usize, k: usize, np: usize, off: usize, len: usize| {
            table.push(kind);
            table.extend_from_slice(&[0u8; 3]);
            table.extend_from_slice(&(n as u32).to_le_bytes());
            table.extend_from_slice(&(k as u32).to_le_bytes());
            table.extend_from_slice(&(np as u32).to_le_bytes());
            table.extend_from_slice(&(off as u64).to_le_bytes());
            table.extend_from_slice(&(len as u64).to_le_bytes());
        };
        for m in &self.mats {
            match m {
                CpuMat::Rows(v) => {
                    f32_off = align_up(f32_off, 16);
                    push_rec(0, 0, 0, 0, f32_off, v.len());
                    f32_off += v.len();
                }
                CpuMat::RowsArena(at) => {
                    f32_off = align_up(f32_off, 16);
                    push_rec(0, 0, 0, 0, f32_off, at.len);
                    f32_off += at.len;
                }
                CpuMat::F32 { n, k, np, at } => {
                    f32_off = align_up(f32_off, 16);
                    push_rec(1, *n, *k, *np, f32_off, at.len);
                    f32_off += at.len;
                }
                CpuMat::F16 { n, k, np, at } => {
                    f16_off = align_up(f16_off, 32);
                    push_rec(2, *n, *k, *np, f16_off, at.len);
                    f16_off += at.len;
                }
                CpuMat::Q8 { n, k, np, at } => {
                    q8_off = align_up(q8_off, 64);
                    push_rec(3, *n, *k, *np, q8_off, at.len);
                    q8_off += at.len;
                }
                CpuMat::Q4K { n, k, np, at } => {
                    q8_off = align_up(q8_off, 64);
                    push_rec(4, *n, *k, *np, q8_off, at.len);
                    q8_off += at.len;
                }
                CpuMat::Q5K { n, k, np, at } => {
                    q8_off = align_up(q8_off, 64);
                    push_rec(5, *n, *k, *np, q8_off, at.len);
                    q8_off += at.len;
                }
                CpuMat::Q6K { n, k, np, at } => {
                    q8_off = align_up(q8_off, 64);
                    push_rec(6, *n, *k, *np, q8_off, at.len);
                    q8_off += at.len;
                }
            }
        }
        WeightCacheLayout { table, n_mats: self.mats.len(), f32_len: f32_off, f16_len: f16_off, q8_len: q8_off }
    }

    /// Stream the `f32s` arena (all `Rows`, `RowsArena`, and `F32` panels)
    /// in native-endian byte order, matching [`Self::cache_layout`].
    pub fn write_f32_arena<W: std::io::Write>(&self, out: &mut W) -> std::io::Result<()> {
        let mut written = 0usize;
        let mut buf = Vec::with_capacity(16384 * 4);
        for m in &self.mats {
            let slice: &[f32] = match m {
                CpuMat::Rows(v) => v,
                CpuMat::RowsArena(at) => self.f32s.slice(*at),
                CpuMat::F32 { at, .. } => self.f32s.slice(*at),
                _ => continue,
            };
            let aligned = align_up(written, 16);
            let pad = (aligned - written) * 4;
            if pad > 0 {
                out.write_all(&ZEROS_64[..pad])?;
            }
            written = aligned;
            for chunk in slice.chunks(16384) {
                buf.clear();
                for &x in chunk {
                    buf.extend_from_slice(&x.to_ne_bytes());
                }
                out.write_all(&buf)?;
            }
            written += slice.len();
        }
        Ok(())
    }

    /// Stream the `f16s` arena in native-endian byte order, matching [`Self::cache_layout`].
    pub fn write_f16_arena<W: std::io::Write>(&self, out: &mut W) -> std::io::Result<()> {
        let mut written = 0usize;
        let mut buf = Vec::with_capacity(32768 * 2);
        for m in &self.mats {
            let CpuMat::F16 { at, .. } = m else { continue };
            let slice = self.f16s.slice(*at);
            let aligned = align_up(written, 32);
            let pad = (aligned - written) * 2;
            if pad > 0 {
                out.write_all(&ZEROS_64[..pad])?;
            }
            written = aligned;
            for chunk in slice.chunks(32768) {
                buf.clear();
                for &x in chunk {
                    buf.extend_from_slice(&x.to_ne_bytes());
                }
                out.write_all(&buf)?;
            }
            written += slice.len();
        }
        Ok(())
    }

    /// Stream the `q8s` arena (all `Q8`, `Q4K`, `Q5K`, `Q6K` panels), matching [`Self::cache_layout`].
    pub fn write_q8_arena<W: std::io::Write>(&self, out: &mut W) -> std::io::Result<()> {
        let mut written = 0usize;
        for m in &self.mats {
            let at = match m {
                CpuMat::Q8 { at, .. } | CpuMat::Q4K { at, .. } | CpuMat::Q5K { at, .. } | CpuMat::Q6K { at, .. } => *at,
                _ => continue,
            };
            let slice = self.q8s.slice(at);
            let aligned = align_up(written, 64);
            let pad = aligned - written;
            if pad > 0 {
                out.write_all(&ZEROS_64[..pad])?;
            }
            written = aligned;
            out.write_all(slice)?;
            written += slice.len();
        }
        Ok(())
    }

    /// Reconstruct [`CpuWeights`] from a serialized descriptor table and
    /// read-only backed arenas. Validates every span's alignment, shape, and
    /// bounds before returning.
    pub fn from_cache(
        table: &[u8],
        f32s: Arc<dyn ArenaBacking<f32>>,
        f16s: Arc<dyn ArenaBacking<u16>>,
        q8s: Arc<dyn ArenaBacking<u8>>,
    ) -> Result<Arc<CpuWeights>, String> {
        if table.len() % CACHE_MAT_RECORD_BYTES != 0 {
            return Err(String::from("panel cache: truncated table"));
        }
        let n_mats = table.len() / CACHE_MAT_RECORD_BYTES;
        let f32_total = f32s.as_slice().len();
        let f16_total = f16s.as_slice().len();
        let q8_total = q8s.as_slice().len();
        let mut mats = Vec::with_capacity(n_mats);
        for rec in table.chunks_exact(CACHE_MAT_RECORD_BYTES) {
            let kind = rec[0];
            if rec[1] != 0 || rec[2] != 0 || rec[3] != 0 {
                return Err(String::from("panel cache: non-zero padding in table"));
            }
            let n = u32::from_le_bytes([rec[4], rec[5], rec[6], rec[7]]) as usize;
            let k = u32::from_le_bytes([rec[8], rec[9], rec[10], rec[11]]) as usize;
            let np = u32::from_le_bytes([rec[12], rec[13], rec[14], rec[15]]) as usize;
            let off_u64 = u64::from_le_bytes([rec[16], rec[17], rec[18], rec[19], rec[20], rec[21], rec[22], rec[23]]);
            let len_u64 = u64::from_le_bytes([rec[24], rec[25], rec[26], rec[27], rec[28], rec[29], rec[30], rec[31]]);
            let off = usize::try_from(off_u64).map_err(|_| String::from("panel cache: offset overflow"))?;
            let len = usize::try_from(len_u64).map_err(|_| String::from("panel cache: length overflow"))?;
            let at = Span { chunk: 0, off, len };
            let check_span = |total: usize, align: usize| -> Result<(), String> {
                if off % align != 0 {
                    return Err(String::from("panel cache: unaligned span"));
                }
                match off.checked_add(len) {
                    Some(end) if end <= total => Ok(()),
                    _ => Err(String::from("panel cache: span out of bounds")),
                }
            };
            let mat = match kind {
                0 => {
                    if n != 0 || k != 0 || np != 0 {
                        return Err(String::from("panel cache: bad rows descriptor"));
                    }
                    check_span(f32_total, 16)?;
                    CpuMat::RowsArena(at)
                }
                1 => {
                    if !packs(n, k) || np != kernels::panel_count(n) || np.checked_mul(k).and_then(|v| v.checked_mul(PANEL)) != Some(len) {
                        return Err(String::from("panel cache: bad f32 descriptor"));
                    }
                    check_span(f32_total, 16)?;
                    CpuMat::F32 { n, k, np, at }
                }
                2 => {
                    if !packs(n, k) || np != kernels::panel_count(n) || np.checked_mul(k).and_then(|v| v.checked_mul(PANEL)) != Some(len) {
                        return Err(String::from("panel cache: bad f16 descriptor"));
                    }
                    check_span(f16_total, 32)?;
                    CpuMat::F16 { n, k, np, at }
                }
                3 => {
                    if !packs(n, k) || k % 32 != 0 || np != kernels::panel_count(n) || np.checked_mul(k / 32).and_then(|v| v.checked_mul(Q8_BLOCK_BYTES)) != Some(len) {
                        return Err(String::from("panel cache: bad q8 descriptor"));
                    }
                    check_span(q8_total, 64)?;
                    CpuMat::Q8 { n, k, np, at }
                }
                4 | 5 | 6 => {
                    let pbytes = match kind {
                        4 => kquant::Q4K_PANEL_BYTES,
                        5 => kquant::Q5K_PANEL_BYTES,
                        _ => kquant::Q6K_PANEL_BYTES,
                    };
                    if !packs(n, k) || k % kquant::QK_K != 0 || np != kernels::panel_count(n) || np.checked_mul(k / kquant::QK_K).and_then(|v| v.checked_mul(pbytes)) != Some(len) {
                        return Err(String::from("panel cache: bad kquant descriptor"));
                    }
                    check_span(q8_total, 64)?;
                    match kind {
                        4 => CpuMat::Q4K { n, k, np, at },
                        5 => CpuMat::Q5K { n, k, np, at },
                        _ => CpuMat::Q6K { n, k, np, at },
                    }
                }
                _ => return Err(format!("panel cache: unknown mat kind {}", kind)),
            };
            mats.push(mat);
        }
        Ok(Arc::new(CpuWeights {
            mats,
            f32s: Arena::from_backing(f32s),
            f16s: Arena::from_backing(f16s),
            q8s: Arena::from_backing(q8s),
        }))
    }
}

/// Replays pre-packed [`CpuWeights`] through a model loader's [`WeightSink`]
/// calls without reading or repacking tensor bytes from the model file.
pub struct CpuCacheReplay {
    weights: Arc<CpuWeights>,
    next: usize,
}

impl CpuCacheReplay {
    pub fn new(weights: Arc<CpuWeights>) -> CpuCacheReplay {
        CpuCacheReplay { weights, next: 0 }
    }

    pub fn finish(self) -> Result<Arc<CpuWeights>, String> {
        if self.next != self.weights.mats.len() {
            return Err(format!("panel cache: consumed {} weights, expected {}", self.next, self.weights.mats.len()));
        }
        Ok(self.weights)
    }

    fn claim(&mut self, rows: usize, cols: usize, dtype: DType) -> Result<Weight, EngineError> {
        let id = self.next;
        let Some(mat) = self.weights.mats.get(id) else {
            return Err(EngineError::Failed(String::from("panel cache: weight count mismatch")));
        };
        if !packs(rows, cols) {
            let expected_len = rows.checked_mul(cols).ok_or_else(|| EngineError::Failed(String::from("panel cache: size overflow")))?;
            let ok = match mat {
                CpuMat::Rows(v) => v.len() == expected_len,
                CpuMat::RowsArena(at) => at.len == expected_len,
                _ => false,
            };
            if !ok {
                return Err(EngineError::Failed(String::from("panel cache: rows weight mismatch")));
            }
            self.next += 1;
            return Ok(Weight { id: id as u32, rows, cols, dtype: DType::F32 });
        }
        let ok = match (dtype, mat) {
            (DType::F32, CpuMat::F32 { n, k, .. }) => *n == rows && *k == cols,
            (DType::F16, CpuMat::F16 { n, k, .. }) => *n == rows && *k == cols,
            (DType::Q8_0, CpuMat::Q8 { n, k, .. }) => *n == rows && *k == cols,
            (DType::Q4K, CpuMat::Q4K { n, k, .. }) => *n == rows && *k == cols,
            (DType::Q5K, CpuMat::Q5K { n, k, .. }) => *n == rows && *k == cols,
            (DType::Q6K, CpuMat::Q6K { n, k, .. }) => *n == rows && *k == cols,
            _ => false,
        };
        if !ok {
            return Err(EngineError::Failed(String::from("panel cache: packed weight mismatch")));
        }
        self.next += 1;
        Ok(Weight { id: id as u32, rows, cols, dtype })
    }
}

impl WeightSink for CpuCacheReplay {
    fn take_cached(&mut self, rows: usize, cols: usize, dtype: DType) -> Option<Weight> {
        self.claim(rows, cols, dtype).ok()
    }

    fn weight_f16(&mut self, _parts: &[&[u8]], rows: usize, cols: usize) -> Result<Weight, EngineError> {
        self.claim(rows, cols, DType::F16)
    }

    fn weight_f32(&mut self, _data: &[f32], rows: usize, cols: usize) -> Result<Weight, EngineError> {
        self.claim(rows, cols, DType::F32)
    }

    fn weight_q8_0(&mut self, _parts: &[&[u8]], rows: usize, cols: usize) -> Result<Weight, EngineError> {
        self.claim(rows, cols, DType::Q8_0)
    }

    fn weight_kquant(&mut self, _parts: &[&[u8]], rows: usize, cols: usize, dtype: DType) -> Result<Weight, EngineError> {
        self.claim(rows, cols, dtype)
    }

    fn weight_in_file(&mut self, _file_offset: usize, rows: usize, cols: usize, dtype: DType) -> Option<Weight> {
        self.claim(rows, cols, dtype).ok()
    }
}

/// Whether a matrix is kept as panels for products.
fn packs(rows: usize, cols: usize) -> bool {
    rows >= 64 && cols >= 32
}

/// A memory hint for a fresh buffer, given its address and length in bytes
/// (the facade asks for huge pages; it touches nothing).
pub type Advise = fn(addr: usize, bytes: usize);

/// Builds [`CpuWeights`].
pub struct CpuLoader {
    w: CpuWeights,
    par: Arc<dyn Parallel>,
    advise: Option<Advise>,
}

impl CpuLoader {
    pub fn new(par: Arc<dyn Parallel>) -> CpuLoader {
        CpuLoader { w: CpuWeights { mats: Vec::new(), f32s: Arena::new(), f16s: Arena::new(), q8s: Arena::new() }, par, advise: None }
    }

    /// Call `advise` on every large buffer before its first write.
    pub fn with_advise(mut self, advise: Advise) -> CpuLoader {
        self.advise = Some(advise);
        self
    }

    pub fn finish(self) -> Arc<CpuWeights> {
        Arc::new(self.w)
    }

    fn push(&mut self, m: CpuMat, rows: usize, cols: usize, dtype: DType) -> Weight {
        let id = self.w.mats.len() as u32;
        self.w.mats.push(m);
        Weight { id, rows, cols, dtype }
    }
}

/// Bytes `[at, at + len)` of the concatenation of `parts`.
fn concat_range<'a>(parts: &[&'a [u8]], at: usize, len: usize, scratch: &'a mut Vec<u8>) -> &'a [u8] {
    let mut off = 0;
    for p in parts {
        if at >= off && at + len <= off + p.len() {
            return &p[at - off..at - off + len];
        }
        off += p.len();
    }
    scratch.clear();
    let mut off = 0;
    for p in parts {
        let lo = at.max(off);
        let hi = (at + len).min(off + p.len());
        if lo < hi {
            scratch.extend_from_slice(&p[lo - off..hi - off]);
        }
        off += p.len();
    }
    scratch
}

/// Pack `np` panels into `arena` in parallel: `f(p, out_panel)`.
fn pack_parallel<T: Send + Default + Clone>(arena: &mut Arena<T>, par: &dyn Parallel, advise: Option<Advise>, np: usize, panel_len: usize, f: &(dyn Fn(usize, &mut [T]) + Sync)) -> Span {
    let at = arena.alloc(np * panel_len, advise);
    let data = arena.slice_mut(at);
    let parts = par.threads().min(np).max(1);
    rows_mut(par, data, panel_len, np, parts, &|first, chunk| {
        for (i, panel) in chunk.chunks_mut(panel_len).enumerate() {
            f(first + i, panel);
        }
    });
    at
}

impl WeightSink for CpuLoader {
    fn weight_f16(&mut self, parts: &[&[u8]], rows: usize, cols: usize) -> Result<Weight, EngineError> {
        let total: usize = parts.iter().map(|p| p.len()).sum();
        if total != rows * cols * 2 {
            return Err(EngineError::Failed(String::from("weight_f16: size mismatch")));
        }
        if !packs(rows, cols) {
            let mut v = Vec::with_capacity(rows * cols);
            for part in parts {
                for h in part.as_chunks::<2>().0 {
                    v.push(kernels::f16_to_f32((h[0] as u16) | ((h[1] as u16) << 8)));
                }
            }
            return Ok(self.push(CpuMat::Rows(v), rows, cols, DType::F32));
        }
        let np = kernels::panel_count(rows);
        let at = pack_parallel(&mut self.w.f16s, self.par.as_ref(), self.advise, np, cols * PANEL, &|p, out: &mut [u16]| {
            // The panel's rows, as one slice of bytes when they lie in one part.
            let r0 = (p * PANEL).min(rows);
            let r1 = ((p + 1) * PANEL).min(rows);
            let mut scratch = Vec::new();
            let bytes = concat_range(parts, r0 * cols * 2, (r1 - r0) * cols * 2, &mut scratch);
            kernels::pack_panel_f16(bytes, r1 - r0, cols, 0, out);
        });
        Ok(self.push(CpuMat::F16 { n: rows, k: cols, np, at }, rows, cols, DType::F16))
    }

    fn weight_f32(&mut self, data: &[f32], rows: usize, cols: usize) -> Result<Weight, EngineError> {
        if data.len() != rows * cols {
            return Err(EngineError::Failed(String::from("weight_f32: size mismatch")));
        }
        if !packs(rows, cols) {
            return Ok(self.push(CpuMat::Rows(data.to_vec()), rows, cols, DType::F32));
        }
        let np = kernels::panel_count(rows);
        let at = pack_parallel(&mut self.w.f32s, self.par.as_ref(), self.advise, np, cols * PANEL, &|p, out: &mut [f32]| {
            kernels::pack_panel_f32(data, rows, cols, p, out);
        });
        Ok(self.push(CpuMat::F32 { n: rows, k: cols, np, at }, rows, cols, DType::F32))
    }

    fn weight_q8_0(&mut self, parts: &[&[u8]], rows: usize, cols: usize) -> Result<Weight, EngineError> {
        let total: usize = parts.iter().map(|p| p.len()).sum();
        if cols % 32 != 0 || total != rows * cols / 32 * 34 {
            return Err(EngineError::Failed(String::from("weight_q8_0: size mismatch")));
        }
        let row_bytes = cols / 32 * 34;
        if !packs(rows, cols) {
            let mut scratch = Vec::new();
            let bytes = concat_range(parts, 0, total, &mut scratch).to_vec();
            let mut v = Vec::with_capacity(rows * cols);
            for blk in bytes.as_chunks::<34>().0 {
                let d = kernels::f16_to_f32((blk[0] as u16) | ((blk[1] as u16) << 8));
                for &q in &blk[2..] {
                    v.push(d * (q as i8 as f32));
                }
            }
            return Ok(self.push(CpuMat::Rows(v), rows, cols, DType::F32));
        }
        let np = kernels::panel_count(rows);
        let panel_len = cols / 32 * Q8_BLOCK_BYTES;
        let at = pack_parallel(&mut self.w.q8s, self.par.as_ref(), self.advise, np, panel_len, &|p, out: &mut [u8]| {
            let r0 = (p * PANEL).min(rows);
            let r1 = ((p + 1) * PANEL).min(rows);
            let mut scratch = Vec::new();
            let bytes = concat_range(parts, r0 * row_bytes, (r1 - r0) * row_bytes, &mut scratch);
            kernels::pack_panel_q8(bytes, r1 - r0, cols, 0, out);
        });
        Ok(self.push(CpuMat::Q8 { n: rows, k: cols, np, at }, rows, cols, DType::Q8_0))
    }

    fn weight_kquant(&mut self, parts: &[&[u8]], rows: usize, cols: usize, dtype: DType) -> Result<Weight, EngineError> {
        let total: usize = parts.iter().map(|p| p.len()).sum();
        let (bs, panel_bytes) = match dtype {
            DType::Q4K => (kquant::Q4K_BLOCK, kquant::Q4K_PANEL_BYTES),
            DType::Q5K => (kquant::Q5K_BLOCK, kquant::Q5K_PANEL_BYTES),
            DType::Q6K => (kquant::Q6K_BLOCK, kquant::Q6K_PANEL_BYTES),
            _ => return Err(EngineError::Failed(String::from("weight_kquant: not a K-quant"))),
        };
        if cols % kquant::QK_K != 0 || total != rows * cols / kquant::QK_K * bs {
            return Err(EngineError::Failed(String::from("weight_kquant: size mismatch")));
        }
        let row_bytes = cols / kquant::QK_K * bs;
        if !packs(rows, cols) {
            let mut scratch = Vec::new();
            let bytes = concat_range(parts, 0, total, &mut scratch).to_vec();
            let mut v = vec![0.0f32; rows * cols];
            for (i, blk) in bytes.chunks(bs).enumerate() {
                let dst = &mut v[i * kquant::QK_K..(i + 1) * kquant::QK_K];
                match dtype {
                    DType::Q4K => kquant::dequant_q4k(blk, dst),
                    DType::Q5K => kquant::dequant_q5k(blk, dst),
                    _ => kquant::dequant_q6k(blk, dst),
                }
            }
            return Ok(self.push(CpuMat::Rows(v), rows, cols, DType::F32));
        }
        let np = kernels::panel_count(rows);
        let panel_len = cols / kquant::QK_K * panel_bytes;
        let at = pack_parallel(&mut self.w.q8s, self.par.as_ref(), self.advise, np, panel_len, &|p, out: &mut [u8]| {
            let r0 = (p * PANEL).min(rows);
            let r1 = ((p + 1) * PANEL).min(rows);
            let mut scratch = Vec::new();
            let bytes = concat_range(parts, r0 * row_bytes, (r1 - r0) * row_bytes, &mut scratch);
            match dtype {
                DType::Q4K => kquant::pack_panel_q4k(bytes, r1 - r0, cols, 0, out),
                DType::Q5K => kquant::pack_panel_q5k(bytes, r1 - r0, cols, 0, out),
                _ => kquant::pack_panel_q6k(bytes, r1 - r0, cols, 0, out),
            }
        });
        let m = match dtype {
            DType::Q4K => CpuMat::Q4K { n: rows, k: cols, np, at },
            DType::Q5K => CpuMat::Q5K { n: rows, k: cols, np, at },
            _ => CpuMat::Q6K { n: rows, k: cols, np, at },
        };
        Ok(self.push(m, rows, cols, dtype))
    }
}

thread_local! {
    /// Per-thread scratch: [0] product band, [1] widened weights.
    static SCRATCH: RefCell<[Vec<f32>; 2]> = const { RefCell::new([Vec::new(), Vec::new()]) };
}

/// Tuning knobs (environment overrides for experiments).
#[derive(Clone, Copy, Debug)]
pub struct Tuning {
    /// Up to this many rows, binary16 products use the fused tile kernel.
    pub fused_rows: usize,
    /// Slice of `k` for the block path.
    pub kc: usize,
    /// Product jobs per thread.
    pub jobs_per_thread: usize,
}

impl Default for Tuning {
    fn default() -> Tuning {
        let env = |k: &str, d: usize| std::env::var(k).ok().and_then(|v| v.parse().ok()).unwrap_or(d);
        Tuning { fused_rows: env("VOXASR_FUSED_ROWS", 64), kc: env("VOXASR_KC", 256), jobs_per_thread: env("VOXASR_JOBS_PER_THREAD", 2).max(1) }
    }
}

/// Activation tiles up to this many floats are packed on the calling thread.
const SERIAL_PACK: usize = 1 << 16;

/// A CPU session.
pub struct CpuOps {
    pub weights: Arc<CpuWeights>,
    pub ks: &'static KernelSet,
    pub par: Arc<dyn Parallel>,
    pub tuning: Tuning,
    bufs: Vec<Vec<f32>>,
    arenas: Vec<Vec<u32>>,
    /// Packed activations for products.
    xpack: Vec<f32>,
    xq: Vec<u8>,
    xd: Vec<f32>,
    /// Q8_K block sums (per 16 quants) for K-quant products.
    xs: Vec<i32>,
    /// Keys, positions and values packed per head for attention.
    attn: Vec<f32>,
    profile: bool,
    prof_names: Vec<&'static str>,
    prof_ms: Vec<f64>,
    prof_calls: Vec<usize>,
}

impl CpuOps {
    pub fn new(weights: Arc<CpuWeights>, ks: &'static KernelSet, par: Arc<dyn Parallel>) -> CpuOps {
        CpuOps {
            weights,
            ks,
            par,
            tuning: Tuning::default(),
            bufs: Vec::new(),
            arenas: Vec::new(),
            xpack: Vec::new(),
            xq: Vec::new(),
            xd: Vec::new(),
            xs: Vec::new(),
            attn: Vec::new(),
            profile: std::env::var("VOXASR_PROFILE").map(|v| v == "1").unwrap_or(false),
            prof_names: Vec::new(),
            prof_ms: Vec::new(),
            prof_calls: Vec::new(),
        }
    }

    /// Add the time since `t` to the profile under `name` (no-op unless profiling).
    pub fn note(&mut self, name: &'static str, t: Option<Instant>) {
        let Some(t) = t else { return };
        let dt = t.elapsed().as_secs_f64() * 1000.0;
        if let Some(i) = self.prof_names.iter().position(|n| *n == name) {
            self.prof_ms[i] += dt;
            self.prof_calls[i] += 1;
            return;
        }
        self.prof_names.push(name);
        self.prof_ms.push(dt);
        self.prof_calls.push(1);
    }

    /// The start of a profiled section: `Some(now)` when profiling (`VOXASR_PROFILE=1`).
    pub fn clock(&self) -> Option<Instant> {
        if self.profile {
            Some(Instant::now())
        } else {
            None
        }
    }

    fn take(&mut self, b: Buf) -> Vec<f32> {
        std::mem::take(&mut self.bufs[b.id as usize])
    }

    fn give(&mut self, b: Buf, v: Vec<f32>) {
        self.bufs[b.id as usize] = v;
    }

    /// Row pieces for an element-wise op over `rows` rows: one per thread,
    /// fewer when the op is small.
    fn parts(&self, rows: usize, work: usize) -> usize {
        let by_work = work / 16384 + 1;
        self.par.threads().min(rows).min(by_work).max(1)
    }

    /// The panels `[p0, p1)` each job owns, for `units` units of `unit` panels.
    /// Several jobs per thread, claimed as threads free up, so a thread the
    /// system preempts holds up a small share rather than a whole product.
    fn split(&self, units: usize) -> Vec<(usize, usize)> {
        let threads = self.par.threads();
        let per_thread = if threads > 1 { self.tuning.jobs_per_thread } else { 1 };
        let jobs = (threads * per_thread).min(units).max(1);
        let mut out = Vec::with_capacity(jobs);
        let mut at = 0;
        for j in 0..jobs {
            let n = units / jobs + if j < units % jobs { 1 } else { 0 };
            out.push((at, at + n));
            at += n;
        }
        out
    }
}

/// Write rows `[r0, r0 + rows)` x columns `[c0, c0 + cols)` of the product
/// from a `[rows][cols_stride]` tile into `piece` (the output rows from
/// `r0`, `n` wide), applying the bias, activation and accumulate rule.
#[allow(clippy::too_many_arguments)]
fn epilogue(ks: &KernelSet, tile: &[f32], tile_stride: usize, rows: usize, c0: usize, cols: usize, n: usize, bias: Option<&[f32]>, act: Act, accumulate: f32, piece: &mut [f32]) {
    let b = bias.map(|b| &b[c0..c0 + cols]);
    for r in 0..rows {
        let src = &tile[r * tile_stride..r * tile_stride + cols];
        let dst = &mut piece[r * n + c0..r * n + c0 + cols];
        (ks.epilogue)(src, b, act, accumulate, dst);
    }
}

/// What a product job reads its weights from.
enum Wsrc<'a> {
    F16(&'a [u16]),
    F32(&'a [f32]),
    Q8(&'a [u8]),
    Q4K(&'a [u8]),
    Q5K(&'a [u8]),
    Q6K(&'a [u8]),
}

impl CpuOps {
    /// `out[m][n] (= or +=) act(x . w^T + bias)` on packed weights.
    #[allow(clippy::too_many_arguments)]
    fn product(&mut self, x: Buf, wid: u32, bias: Option<&Weight>, out: Buf, m: usize, act: Act, accumulate: f32) {
        let weights = self.weights.clone();
        let bias: Option<&[f32]> = bias.map(|b| weights.rows(b));
        let mut o = self.take(out);
        let xv = std::mem::take(&mut self.bufs[x.id as usize]);
        self.product_slices(&xv[x.off..], wid, bias, &mut o[out.off..], m, act, accumulate, None);
        self.bufs[x.id as usize] = xv;
        self.give(out, o);
    }

    /// A product on host slices (profiled as `name`), for models whose activations live outside
    /// the arenas (the small models: ECAPA): `out[m][n] = act(x . w^T +
    /// bias)` (or `+= accumulate * ...`), then, with `post = (scale,
    /// shift)`, `out[r][c] = out[r][c] * scale[c] + shift[c]` on each piece
    /// while it is in cache (a BatchNorm after the activation). `x` holds at
    /// least `m * w.cols` values, `out` at least `m * w.rows`.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_host(&mut self, name: &'static str, x: &[f32], w: &Weight, bias: Option<&[f32]>, out: &mut [f32], m: usize, act: Act, post: Option<(&[f32], &[f32])>) {
        let t0 = self.clock();
        let (n, k) = (w.rows, w.cols);
        assert!(x.len() >= m * k && out.len() >= m * n, "matmul_host: buffer too small");
        assert!(bias.is_none_or(|b| b.len() >= n) && post.is_none_or(|(a, b)| a.len() >= n && b.len() >= n), "matmul_host: vectors");
        if m == 0 {
            return;
        }
        let weights = self.weights.clone();
        if matches!(weights.mats[w.id as usize], CpuMat::Rows(_) | CpuMat::RowsArena(_)) {
            let wr = weights.rows(w);
            let ks = self.ks;
            let mut tmp = vec![0.0f32; n];
            for r in 0..m {
                let xr = &x[r * k..(r + 1) * k];
                let row = &mut out[r * n..(r + 1) * n];
                for j in 0..n {
                    tmp[j] = (ks.dot)(xr, &wr[j * k..(j + 1) * k]);
                }
                (ks.epilogue)(&tmp, bias, act, 0.0, row);
                if let Some((a, b)) = post {
                    affine(row, a, b);
                }
            }
        } else {
            self.product_slices(x, w.id, bias, out, m, act, 0.0, post);
        }
        self.note(name, t0);
    }

    #[allow(clippy::too_many_arguments)]
    fn product_slices(&mut self, x: &[f32], wid: u32, bias: Option<&[f32]>, o: &mut [f32], m: usize, act: Act, accumulate: f32, post: Option<(&[f32], &[f32])>) {
        let weights = self.weights.clone();
        let (n, k, np, w) = match &weights.mats[wid as usize] {
            CpuMat::F16 { n, k, np, at } => (*n, *k, *np, Wsrc::F16(weights.f16s.slice(*at))),
            CpuMat::F32 { n, k, np, at } => (*n, *k, *np, Wsrc::F32(weights.f32s.slice(*at))),
            CpuMat::Q8 { n, k, np, at } => (*n, *k, *np, Wsrc::Q8(weights.q8s.slice(*at))),
            CpuMat::Q4K { n, k, np, at } => (*n, *k, *np, Wsrc::Q4K(weights.q8s.slice(*at))),
            CpuMat::Q5K { n, k, np, at } => (*n, *k, *np, Wsrc::Q5K(weights.q8s.slice(*at))),
            CpuMat::Q6K { n, k, np, at } => (*n, *k, *np, Wsrc::Q6K(weights.q8s.slice(*at))),
            CpuMat::Rows(_) | CpuMat::RowsArena(_) => unreachable!(),
        };
        let ks = self.ks;
        let par = self.par.clone();
        {
            let xs = &x[..m * k];
            if m == 1 {
                match w {
                    Wsrc::F32(data) => {
                        matvec(ks, par.as_ref(), xs, data, n, k, np, bias, act, accumulate, &mut o[..n]);
                    }
                    Wsrc::F16(data) => {
                        matvec_f16(ks, par.as_ref(), xs, data, n, k, np, bias, act, accumulate, &mut o[..n]);
                    }
                    Wsrc::Q8(data) => {
                        let nb = k / 32;
                        self.xq.resize(nb * 32, 0);
                        self.xd.resize(nb, 0.0);
                        (ks.quantize_rows_q8)(xs, 1, k, 1, 0, &mut self.xq, &mut self.xd);
                        let (xq, xd) = (&self.xq[..nb * 32], &self.xd[..nb]);
                        let g4 = 4 * nb * Q8_BLOCK_BYTES;
                        matvec_by(ks, par.as_ref(), k, np, bias, act, accumulate, &mut o[..n], &|g, tmp| {
                            (ks.matvec4_q8)(xq, xd, &data[g * g4..(g + 1) * g4], tmp);
                        });
                    }
                    Wsrc::Q4K(data) | Wsrc::Q5K(data) | Wsrc::Q6K(data) => {
                        let (pbytes, mv_fn) = match w {
                            Wsrc::Q4K(_) => (kquant::Q4K_PANEL_BYTES, ks.matvec4_q4k),
                            Wsrc::Q5K(_) => (kquant::Q5K_PANEL_BYTES, ks.matvec4_q5k),
                            _ => (kquant::Q6K_PANEL_BYTES, ks.matvec4_q6k),
                        };
                        let nb = k / kquant::QK_K;
                        self.xq.resize(nb * kquant::QK_K, 0);
                        self.xd.resize(nb, 0.0);
                        self.xs.resize(nb * 16, 0);
                        if let Some(qf) = ks.quantize_row_q8k {
                            qf(xs, &mut self.xq[..nb * kquant::QK_K], &mut self.xd[..nb], &mut self.xs[..nb * 16]);
                        } else {
                            (ks.quantize_rows_q8k)(xs, 1, k, 1, 0, &mut self.xq, &mut self.xd, &mut self.xs);
                        }
                        let (xq, xd, xsum) = (&self.xq[..nb * kquant::QK_K], &self.xd[..nb], &self.xs[..nb * 16]);
                        let g4 = 4 * nb * pbytes;
                        matvec_by(ks, par.as_ref(), k, np, bias, act, accumulate, &mut o[..n], &|g, tmp| {
                            mv_fn(xq, xd, xsum, &data[g * g4..(g + 1) * g4], tmp);
                        });
                    }
                }
                if let Some((a, b)) = post {
                    affine(&mut o[..n], a, b);
                }
                return;
            }
            // How rows are tiled, and which kernel runs.
            enum Path {
                Fused,
                Block,
                Q8,
                Qk,
            }
            // A job that runs a whole product alone re-widens every panel per
            // row tile on the fused path: one thread keeps it to one tile.
            let fused_rows = if par.threads() > 1 { self.tuning.fused_rows } else { ks.tile_rows.min(self.tuning.fused_rows) };
            let path = match w {
                Wsrc::F16(_) if m <= fused_rows => Path::Fused,
                Wsrc::Q8(_) => Path::Q8,
                Wsrc::Q4K(_) | Wsrc::Q5K(_) | Wsrc::Q6K(_) => Path::Qk,
                _ => Path::Block,
            };
            let (rows_per, unit) = match path {
                Path::Fused => (ks.tile_rows, 1),
                Path::Block => (ks.block_rows, ks.block_panels),
                Path::Q8 => (ks.q8_rows, 1),
                Path::Qk => (ks.qk_rows, 1),
            };
            let ntiles = (m + rows_per - 1) / rows_per;
            // Pack (or quantize) the activations once per product.
            match path {
                Path::Q8 => {
                    let nb = k / 32;
                    let qtile = nb * rows_per * 32;
                    let dtile = nb * rows_per;
                    self.xq.resize(ntiles * qtile, 0);
                    self.xd.resize(ntiles * dtile, 0.0);
                    if ntiles == 1 || ntiles * k * rows_per <= SERIAL_PACK {
                        for b in 0..ntiles {
                            (ks.quantize_rows_q8)(xs, m, k, rows_per, b, &mut self.xq[b * qtile..(b + 1) * qtile], &mut self.xd[b * dtile..(b + 1) * dtile]);
                        }
                    } else {
                        let (qs, ds) = (&mut self.xq, &mut self.xd);
                        let qslots = Slots::new(&mut qs[..], &vec![qtile; ntiles]);
                        let dslots = Slots::new(&mut ds[..], &vec![dtile; ntiles]);
                        par.run(ntiles, &|b| {
                            if let (Some(q), Some(d)) = (qslots.take(b), dslots.take(b)) {
                                (ks.quantize_rows_q8)(xs, m, k, rows_per, b, q, d);
                            }
                        });
                    }
                }
                Path::Qk => {
                    let nb = k / kquant::QK_K;
                    let qtile = nb * rows_per * kquant::QK_K;
                    let dtile = nb * rows_per;
                    let stile = nb * rows_per * 16;
                    self.xq.resize(ntiles * qtile, 0);
                    self.xd.resize(ntiles * dtile, 0.0);
                    self.xs.resize(ntiles * stile, 0);
                    if ntiles == 1 || ntiles * k * rows_per <= SERIAL_PACK {
                        for b in 0..ntiles {
                            (ks.quantize_rows_q8k)(
                                xs,
                                m,
                                k,
                                rows_per,
                                b,
                                &mut self.xq[b * qtile..(b + 1) * qtile],
                                &mut self.xd[b * dtile..(b + 1) * dtile],
                                &mut self.xs[b * stile..(b + 1) * stile],
                            );
                        }
                    } else {
                        let (qs, ds, ss) = (&mut self.xq, &mut self.xd, &mut self.xs);
                        let qslots = Slots::new(&mut qs[..], &vec![qtile; ntiles]);
                        let dslots = Slots::new(&mut ds[..], &vec![dtile; ntiles]);
                        let sslots = Slots::new(&mut ss[..], &vec![stile; ntiles]);
                        par.run(ntiles, &|b| {
                            if let (Some(q), Some(d), Some(s)) = (qslots.take(b), dslots.take(b), sslots.take(b)) {
                                (ks.quantize_rows_q8k)(xs, m, k, rows_per, b, q, d, s);
                            }
                        });
                    }
                }
                _ => {
                    self.xpack.resize(ntiles * k * rows_per, 0.0);
                    if ntiles * k * rows_per <= SERIAL_PACK {
                        // Small: a pool round costs more than the copy.
                        for (b, t) in self.xpack.chunks_mut(k * rows_per).enumerate() {
                            kernels::pack_rows(xs, m, k, rows_per, b, t);
                        }
                    } else {
                        let tiles = Slots::new(&mut self.xpack[..], &vec![k * rows_per; ntiles]);
                        par.run(ntiles, &|b| {
                            if let Some(t) = tiles.take(b) {
                                kernels::pack_rows(xs, m, k, rows_per, b, t);
                            }
                        });
                    }
                }
            }
            let xp: &[f32] = &self.xpack;
            let xq: &[u8] = &self.xq;
            let xd: &[f32] = &self.xd;
            let xsum: &[i32] = &self.xs;
            let units = np / unit;
            let ranges = self.split(units);
            // Narrow products (few panel sets) also split the row tiles, so
            // every thread gets work; each group re-reads its panels.
            let want = if par.threads() > 1 { par.threads() * self.tuning.jobs_per_thread } else { 1 };
            let groups = if ranges.len() < want { (want / ranges.len()).min(ntiles).max(1) } else { 1 };
            let pieces = Slots::new(&mut o[..m * n], &vec![rows_per * n; ntiles]);
            let kc = self.tuning.kc.max(16) / 16 * 16;
            let tile = rows_per * PANEL * unit;
            par.run(ranges.len() * groups, &|job| {
                let j = job / groups;
                let (u0, u1) = ranges[j];
                if u0 == u1 {
                    return;
                }
                let nu = u1 - u0;
                // This job's row tiles: [b0, b0 + nt).
                let g = job % groups;
                let b0 = g * ntiles / groups;
                let nt = (g + 1) * ntiles / groups - b0;
                SCRATCH.with(|s| {
                    let mut s = s.borrow_mut();
                    let [band, wide] = &mut *s;
                    let first = j * nt / ranges.len();
                    match (&path, &w) {
                        (Path::Fused, Wsrc::F16(_)) | (Path::Q8, Wsrc::Q8(_)) | (Path::Qk, Wsrc::Q4K(_)) | (Path::Qk, Wsrc::Q5K(_)) | (Path::Qk, Wsrc::Q6K(_)) => {
                            // Stream panels in small strips with `[u_local][bi][tile]`
                            // layout so `band` stays L2-resident and each `bi`
                            // step is contiguous instead of striding across all `nu`.
                            const NU_STRIP: usize = 16;
                            let mut us = 0;
                            while us < nu {
                                let nu_s = NU_STRIP.min(nu - us);
                                band.clear();
                                band.resize(nu_s * nt * tile, 0.0);
                                match (&path, &w) {
                                    (Path::Fused, Wsrc::F16(data)) => {
                                        for ul in 0..nu_s {
                                            let p = u0 + us + ul;
                                            let panel = &data[p * k * PANEL..(p + 1) * k * PANEL];
                                            for bi in 0..nt {
                                                let b = b0 + bi;
                                                let xt = &xp[b * k * rows_per..(b + 1) * k * rows_per];
                                                let y = &mut band[(ul * nt + bi) * tile..(ul * nt + bi + 1) * tile];
                                                (ks.tile_f16)(xt, panel, y);
                                            }
                                        }
                                    }
                                    (Path::Q8, Wsrc::Q8(data)) => {
                                        let nb = k / 32;
                                        let plen = nb * Q8_BLOCK_BYTES;
                                        for ul in 0..nu_s {
                                            let p = u0 + us + ul;
                                            let panel = &data[p * plen..(p + 1) * plen];
                                            for bi in 0..nt {
                                                let b = b0 + bi;
                                                let q = &xq[b * nb * rows_per * 32..(b + 1) * nb * rows_per * 32];
                                                let d = &xd[b * nb * rows_per..(b + 1) * nb * rows_per];
                                                let y = &mut band[(ul * nt + bi) * tile..(ul * nt + bi + 1) * tile];
                                                (ks.tile_q8)(q, d, panel, y);
                                            }
                                        }
                                    }
                                    (Path::Qk, Wsrc::Q4K(data)) | (Path::Qk, Wsrc::Q5K(data)) | (Path::Qk, Wsrc::Q6K(data)) => {
                                        let nb = k / kquant::QK_K;
                                        let (pbytes, tile_fn) = match w {
                                            Wsrc::Q4K(_) => (kquant::Q4K_PANEL_BYTES, ks.tile_q4k),
                                            Wsrc::Q5K(_) => (kquant::Q5K_PANEL_BYTES, ks.tile_q5k),
                                            _ => (kquant::Q6K_PANEL_BYTES, ks.tile_q6k),
                                        };
                                        let plen = nb * pbytes;
                                        let (qn, dn, sn) = (nb * rows_per * kquant::QK_K, nb * rows_per, nb * rows_per * 16);
                                        for ul in 0..nu_s {
                                            let p = u0 + us + ul;
                                            let panel = &data[p * plen..(p + 1) * plen];
                                            for bi in 0..nt {
                                                let b = b0 + bi;
                                                let y = &mut band[(ul * nt + bi) * tile..(ul * nt + bi + 1) * tile];
                                                tile_fn(&xq[b * qn..(b + 1) * qn], &xd[b * dn..(b + 1) * dn], &xsum[b * sn..(b + 1) * sn], panel, y);
                                            }
                                        }
                                    }
                                    _ => unreachable!(),
                                }
                                let c0 = (u0 + us) * unit * PANEL;
                                for i in 0..nt {
                                    let bi = (first + i) % nt;
                                    let b = b0 + bi;
                                    let rows = rows_per.min(m - b * rows_per);
                                    let mut piece = pieces.lock(b);
                                    let Some(piece) = piece.as_mut() else { continue };
                                    for ul in 0..nu_s {
                                        let cs = c0 + ul * unit * PANEL;
                                        if cs >= n {
                                            break;
                                        }
                                        let w_cols = (unit * PANEL).min(n - cs);
                                        let t = &band[(ul * nt + bi) * tile..(ul * nt + bi + 1) * tile];
                                        epilogue(ks, t, unit * PANEL, rows, cs, w_cols, n, bias, act, accumulate, piece);
                                        if let Some((a, sh)) = post {
                                            for r in 0..rows {
                                                affine(&mut piece[r * n + cs..r * n + cs + w_cols], &a[cs..cs + w_cols], &sh[cs..cs + w_cols]);
                                            }
                                        }
                                    }
                                }
                                us += nu_s;
                            }
                        }
                        _ => {
                            // band: [nt][nu][rows_per][16 * unit]
                            band.clear();
                            band.resize(nt * nu * tile, 0.0);
                            // Slices of k, so each row tile's slice stays in cache
                            // across the job's panel sets; chains stay in k order.
                            let mut c0 = 0;
                            while c0 < k {
                                let kk = kc.min(k - c0);
                                for u in 0..nu {
                                    let p0 = (u0 + u) * unit;
                                    let wslice: &[f32] = match &w {
                                        Wsrc::F16(data) => {
                                            wide.resize(unit * kk * PANEL, 0.0);
                                            for q in 0..unit {
                                                let src = &data[((p0 + q) * k + c0) * PANEL..((p0 + q) * k + c0 + kk) * PANEL];
                                                (ks.widen)(src, &mut wide[q * kk * PANEL..(q + 1) * kk * PANEL]);
                                            }
                                            &wide[..unit * kk * PANEL]
                                        }
                                        Wsrc::F32(data) => {
                                            if unit == 1 {
                                                &data[(p0 * k + c0) * PANEL..(p0 * k + c0 + kk) * PANEL]
                                            } else {
                                                wide.resize(unit * kk * PANEL, 0.0);
                                                for q in 0..unit {
                                                    let src = &data[((p0 + q) * k + c0) * PANEL..((p0 + q) * k + c0 + kk) * PANEL];
                                                    wide[q * kk * PANEL..(q + 1) * kk * PANEL].copy_from_slice(src);
                                                }
                                                &wide[..unit * kk * PANEL]
                                            }
                                        }
                                        Wsrc::Q8(_) | Wsrc::Q4K(_) | Wsrc::Q5K(_) | Wsrc::Q6K(_) => unreachable!(),
                                    };
                                    for bi in 0..nt {
                                        let base = (b0 + bi) * k * rows_per;
                                        let xt = &xp[base + c0 * rows_per..base + (c0 + kk) * rows_per];
                                        let y = &mut band[(bi * nu + u) * tile..(bi * nu + u + 1) * tile];
                                        (ks.block_f32)(xt, wslice, y);
                                    }
                                }
                                c0 += kk;
                            }
                            // Write the band, a row tile at a time, each job starting
                            // at its own tile so the jobs don't queue on one lock.
                            let c0 = u0 * unit * PANEL;
                            for i in 0..nt {
                                let bi = (first + i) % nt;
                                let b = b0 + bi;
                                let rows = rows_per.min(m - b * rows_per);
                                let mut piece = pieces.lock(b);
                                let Some(piece) = piece.as_mut() else { continue };
                                for u in 0..nu {
                                    let cs = c0 + u * unit * PANEL;
                                    if cs >= n {
                                        break;
                                    }
                                    let w = (unit * PANEL).min(n - cs);
                                    let t = &band[(bi * nu + u) * tile..(bi * nu + u + 1) * tile];
                                    epilogue(ks, t, unit * PANEL, rows, cs, w, n, bias, act, accumulate, piece);
                                    if let Some((a, sh)) = post {
                                        for r in 0..rows {
                                            affine(&mut piece[r * n + cs..r * n + cs + w], &a[cs..cs + w], &sh[cs..cs + w]);
                                        }
                                    }
                                }
                            }
                        }
                    }
                });
            });
        }
    }
}

/// `y = y * a + b`, lane by lane.
pub fn affine(y: &mut [f32], a: &[f32], b: &[f32]) {
    let n = y.len();
    let (a, b) = (&a[..n], &b[..n]);
    for i in 0..n {
        y[i] = y[i] * a[i] + b[i];
    }
}

/// `y = act(x . w^T + bias)` (or `y += accumulate * ...`) for one row `x`
/// and f32 panels, `matvec4` over groups of four panels split across jobs.
#[allow(clippy::too_many_arguments)]
pub fn matvec(ks: &KernelSet, par: &dyn Parallel, x: &[f32], w: &[f32], n: usize, k: usize, np: usize, bias: Option<&[f32]>, act: Act, accumulate: f32, y: &mut [f32]) {
    let g4 = 4 * k * PANEL;
    matvec_by(ks, par, k, np, bias, act, accumulate, &mut y[..n], &|g, tmp| (ks.matvec4_f32)(x, &w[g * g4..(g + 1) * g4], tmp));
}

/// As `matvec` for binary16 panels (bit for bit `matvec` on the widened
/// weights, at half the bytes read).
#[allow(clippy::too_many_arguments)]
pub fn matvec_f16(ks: &KernelSet, par: &dyn Parallel, x: &[f32], w: &[u16], n: usize, k: usize, np: usize, bias: Option<&[f32]>, act: Act, accumulate: f32, y: &mut [f32]) {
    let g4 = 4 * k * PANEL;
    matvec_by(ks, par, k, np, bias, act, accumulate, &mut y[..n], &|g, tmp| (ks.matvec4_f16)(x, &w[g * g4..(g + 1) * g4], tmp));
}

/// As `matvec` for Q8_0 panels in the decoder's layout (`q` `[np][k][16]`,
/// `d` `[np][k / 32][16]`): bit for bit `matvec` on the dequantized weights.
#[allow(clippy::too_many_arguments)]
pub fn matvec_q8w(ks: &KernelSet, par: &dyn Parallel, x: &[f32], q: &[i8], d: &[f32], n: usize, k: usize, np: usize, bias: Option<&[f32]>, act: Act, accumulate: f32, y: &mut [f32]) {
    let (q4, d4) = (4 * k * PANEL, 4 * (k / 32) * PANEL);
    matvec_by(ks, par, k, np, bias, act, accumulate, &mut y[..n], &|g, tmp| (ks.matvec4_q8w)(x, &q[g * q4..(g + 1) * q4], &d[g * d4..(g + 1) * d4], tmp));
}

/// The job split and epilogue of `matvec`; `group(g, tmp)` writes the 64
/// raw outputs of panel group `g`.
#[allow(clippy::too_many_arguments)]
fn matvec_by(ks: &KernelSet, par: &dyn Parallel, k: usize, np: usize, bias: Option<&[f32]>, act: Act, accumulate: f32, y: &mut [f32], group: &(dyn Fn(usize, &mut [f32]) + Sync)) {
    let n = y.len();
    let groups = np / 4;
    // Enough work per job to beat the dispatch: about 64k multiply-adds.
    let jobs = par.threads().min(groups).min((groups * 64 * k) / 65536 + 1).max(1);
    if jobs == 1 {
        let mut tmp = [0.0f32; 64];
        let mut done = 0;
        let mut g = 0;
        while done < n {
            group(g, &mut tmp);
            let cols = 64.min(n - done);
            (ks.epilogue)(&tmp[..cols], bias.map(|b| &b[(g * 64)..(g * 64 + cols)]), act, accumulate, &mut y[done..done + cols]);
            done += cols;
            g += 1;
        }
        return;
    }
    let base = groups / jobs;
    let rem = groups % jobs;
    let mut sizes = [0usize; 64];
    let mut sizes_vec = Vec::new();
    let sz: &mut [usize] = if jobs <= sizes.len() {
        &mut sizes[..jobs]
    } else {
        sizes_vec.resize(jobs, 0);
        &mut sizes_vec[..]
    };
    let mut g0_arr = [0usize; 64];
    let mut g0_vec = Vec::new();
    let g0s: &mut [usize] = if jobs <= g0_arr.len() {
        &mut g0_arr[..jobs]
    } else {
        g0_vec.resize(jobs, 0);
        &mut g0_vec[..]
    };
    let mut at = 0;
    for j in 0..jobs {
        g0s[j] = at;
        let g = base + usize::from(j < rem);
        sz[j] = (g * 64).min(n.saturating_sub(at * 64));
        at += g;
    }
    let slots = Slots::new(y, sz);
    par.run(slots.len(), &|j| {
        let Some(out) = slots.take(j) else { return };
        let mut g = g0s[j];
        let mut tmp = [0.0f32; 64];
        let mut done = 0;
        while done < out.len() {
            group(g, &mut tmp);
            let cols = 64.min(out.len() - done);
            (ks.epilogue)(&tmp[..cols], bias.map(|b| &b[(g * 64)..(g * 64 + cols)]), act, accumulate, &mut out[done..done + cols]);
            done += cols;
            g += 1;
        }
    });
}

impl CpuOps {
    /// `conv2d_s2` with `lead` zero rows and columns before the input
    /// (1: padding 1 on both sides; 2: causal, 2 before and 1 after).
    #[allow(clippy::too_many_arguments)]
    pub fn conv2d_s2_lead(&mut self, x: Buf, out: Buf, t_in: usize, f_in: usize, w: &Weight, bias: &Weight, lead: usize, act: Act) {
        let t0 = self.clock();
        let c = w.rows;
        let t_out = if lead == 1 { s2_len(t_in) } else { causal_s2_len(t_in) };
        let f_out = if lead == 1 { s2_len(f_in) } else { causal_s2_len(f_in) };
        let weights = self.weights.clone();
        let (ws, bs) = (weights.rows(w), weights.rows(bias));
        let mut wt = vec![0.0f32; 9 * c];
        for ch in 0..c {
            for q in 0..9 {
                wt[q * c + ch] = ws[ch * 9 + q];
            }
        }
        let ks = self.ks;
        let par = self.par.clone();
        let parts = self.parts(t_out, t_out * f_out * c * 9);
        let mut o = self.take(out);
        {
            let xs = &self.bufs[x.id as usize][x.off..];
            let wtr = &wt;
            rows_mut(par.as_ref(), &mut o[out.off..out.off + t_out * f_out * c], f_out * c, t_out, parts, &|first, chunk| {
                let rows = chunk.len() / (f_out * c);
                for r in 0..rows {
                    let to = first + r;
                    for fo in 0..f_out {
                        let base = (r * f_out + fo) * c;
                        let dst = &mut chunk[base..base + c];
                        dst.copy_from_slice(&bs[..c]);
                        for kh in 0..3 {
                            let ti = 2 * to + kh;
                            if ti < lead || ti - lead >= t_in {
                                continue;
                            }
                            for kx in 0..3 {
                                let fi = 2 * fo + kx;
                                if fi < lead || fi - lead >= f_in {
                                    continue;
                                }
                                let xv = xs[(ti - lead) * f_in + fi - lead];
                                let wb = &wtr[(kh * 3 + kx) * c..(kh * 3 + kx + 1) * c];
                                (ks.axpy)(xv, wb, dst);
                            }
                        }
                        match act {
                            Act::Silu => {
                                for v in dst.iter_mut() {
                                    *v = kernels::silu(*v);
                                }
                            }
                            _ => {
                                for v in dst.iter_mut() {
                                    if *v < 0.0 {
                                        *v = 0.0;
                                    }
                                }
                            }
                        }
                    }
                }
            });
        }
        self.give(out, o);
        self.note("conv2d_s2", t0);
    }

    /// `dwconv2d_s2` with `lead` zero rows and columns before the input (see `conv2d_s2_relu_lead`).
    #[allow(clippy::too_many_arguments)]
    pub fn dwconv2d_s2_lead(&mut self, x: Buf, out: Buf, t_in: usize, f_in: usize, c: usize, w: &Weight, bias: &Weight, lead: usize) {
        let t0 = self.clock();
        let t_out = if lead == 1 { s2_len(t_in) } else { causal_s2_len(t_in) };
        let f_out = if lead == 1 { s2_len(f_in) } else { causal_s2_len(f_in) };
        let weights = self.weights.clone();
        let (ws, bs) = (weights.rows(w), weights.rows(bias));
        let mut wt = vec![0.0f32; 9 * c];
        for ch in 0..c {
            for q in 0..9 {
                wt[q * c + ch] = ws[ch * 9 + q];
            }
        }
        let ks = self.ks;
        let par = self.par.clone();
        let parts = self.parts(t_out, t_out * f_out * c * 9);
        let mut o = self.take(out);
        {
            let xs = &self.bufs[x.id as usize][x.off..];
            let wtr = &wt;
            rows_mut(par.as_ref(), &mut o[out.off..out.off + t_out * f_out * c], f_out * c, t_out, parts, &|first, chunk| {
                let rows = chunk.len() / (f_out * c);
                for r in 0..rows {
                    let to = first + r;
                    for fo in 0..f_out {
                        let base = (r * f_out + fo) * c;
                        let dst = &mut chunk[base..base + c];
                        dst.copy_from_slice(&bs[..c]);
                        for kh in 0..3 {
                            let ti = 2 * to + kh;
                            if ti < lead || ti - lead >= t_in {
                                continue;
                            }
                            for kx in 0..3 {
                                let fi = 2 * fo + kx;
                                if fi < lead || fi - lead >= f_in {
                                    continue;
                                }
                                let src = ((ti - lead) * f_in + fi - lead) * c;
                                mul_acc(ks, &wtr[(kh * 3 + kx) * c..(kh * 3 + kx + 1) * c], &xs[src..src + c], dst);
                            }
                        }
                    }
                }
            });
        }
        self.give(out, o);
        self.note("dwconv2d_s2", t0);
    }
}

impl CpuOps {
    /// `rel_attention` over the keys `keys` gives each query.
    #[allow(clippy::too_many_arguments)]
    pub fn rel_attention_keys(&mut self, qkv: Buf, pos: Buf, u: &Weight, v: &Weight, out: Buf, t: usize, heads: usize, dk: usize, keys: Keys) {
        let t0 = self.clock();
        let d = heads * dk;
        let weights = self.weights.clone();
        let (uu, vv) = (weights.rows(u), weights.rows(v));
        let ks = self.ks;
        let par = self.par.clone();
        let mut o = self.take(out);
        if dk % (PANEL * ks.block_panels) != 0 {
            // Head widths the block kernel can't tile: one row at a time.
            let parts = self.parts(t, t * t * d);
            let q = &self.bufs[qkv.id as usize][qkv.off..];
            let p = &self.bufs[pos.id as usize][pos.off..];
            rows_mut(par.as_ref(), &mut o[out.off..out.off + t * d], d, t, parts, &|first, chunk| {
                let rows = chunk.len() / d;
                rel_attention_rows_keys(ks, q, p, uu, vv, t, heads, dk, keys, first, rows, chunk);
            });
        } else {
            let q = &self.bufs[qkv.id as usize][qkv.off..];
            let p = &self.bufs[pos.id as usize][pos.off..];
            rel_attention_blocks_keys(ks, par.as_ref(), &mut self.attn, q, p, uu, vv, t, heads, dk, keys, &mut o[out.off..out.off + t * d]);
        }
        self.give(out, o);
        self.note("rel_attention", t0);
    }
}

impl Ops for CpuOps {
    fn name(&self) -> String {
        format!("cpu ({}, {} threads)", self.ks.name, self.par.threads())
    }

    fn arena_create(&mut self) -> ArenaId {
        self.arenas.push(Vec::new());
        (self.arenas.len() - 1) as ArenaId
    }

    fn buffer(&mut self, arena: ArenaId, len: usize) -> Result<Buf, EngineError> {
        let id = self.bufs.len() as u32;
        self.bufs.push(vec![0.0f32; len]);
        match self.arenas.get_mut(arena as usize) {
            Some(a) => a.push(id),
            None => return Err(EngineError::Failed(String::from("buffer: no such arena"))),
        }
        Ok(Buf { id, len, off: 0 })
    }

    fn arena_free(&mut self, arena: ArenaId) {
        if let Some(a) = self.arenas.get_mut(arena as usize) {
            for id in a.drain(..) {
                self.bufs[id as usize] = Vec::new();
            }
        }
    }

    fn write(&mut self, b: Buf, data: &[f32]) -> Result<(), EngineError> {
        let dst = &mut self.bufs[b.id as usize];
        if data.len() > dst.len().saturating_sub(b.off) {
            return Err(EngineError::Failed(String::from("write: too long")));
        }
        dst[b.off..b.off + data.len()].copy_from_slice(data);
        Ok(())
    }

    fn read(&mut self, b: Buf, out: &mut [f32]) -> Result<(), EngineError> {
        let src = &self.bufs[b.id as usize];
        if out.len() > src.len().saturating_sub(b.off) {
            return Err(EngineError::Failed(String::from("read: too long")));
        }
        out.copy_from_slice(&src[b.off..b.off + out.len()]);
        Ok(())
    }

    fn argmax(&mut self, x: Buf, n: usize) -> Result<usize, EngineError> {
        let src = &self.bufs[x.id as usize];
        if n > src.len().saturating_sub(x.off) {
            return Err(EngineError::Failed(String::from("argmax: too long")));
        }
        Ok(crate::ops::argmax(&src[x.off..x.off + n]))
    }

    fn matmul(&mut self, x: Buf, w: &Weight, bias: Option<&Weight>, out: Buf, m: usize, act: Act, accumulate: f32) {
        let t0 = self.clock();
        assert!(x.id != out.id, "matmul: in place");
        let n = w.rows;
        let k = w.cols;
        assert!(crate::extents::gemm_fits(x.len, out.len, m, k, n), "matmul: buffer too small");
        if m == 0 {
            return;
        }
        match &self.weights.mats[w.id as usize] {
            CpuMat::Rows(_) | CpuMat::RowsArena(_) => {
                // Small matrices: a dot product per output.
                let weights = self.weights.clone();
                let wr = weights.rows(w);
                let bias: Option<&[f32]> = bias.map(|b| weights.rows(b));
                let ks = self.ks;
                let par = self.par.clone();
                let mut o = self.take(out);
                {
                    let xs = &self.bufs[x.id as usize][x.off..x.off + m * k];
                    let parts = self.parts(m, m * n * k / 64);
                    rows_mut(par.as_ref(), &mut o[out.off..out.off + m * n], n, m, parts, &|first, chunk| {
                        let rows = chunk.len() / n;
                        let mut tmp = vec![0.0f32; n];
                        for r in 0..rows {
                            let xr = &xs[(first + r) * k..(first + r + 1) * k];
                            for j in 0..n {
                                tmp[j] = (ks.dot)(xr, &wr[j * k..(j + 1) * k]);
                            }
                            epilogue(ks, &tmp, n, 1, 0, n, n, bias, act, accumulate, &mut chunk[r * n..(r + 1) * n]);
                        }
                    });
                }
                self.give(out, o);
            }
            _ => self.product(x, w.id, bias, out, m, act, accumulate),
        }
        self.note("matmul", t0);
    }

    fn layer_norm(&mut self, x: Buf, out: Buf, rows: usize, cols: usize, gamma: &Weight, beta: &Weight, eps: f32) {
        let t0 = self.clock();
        assert!(x.id != out.id && crate::extents::fits(x.len, rows, cols) && crate::extents::fits(out.len, rows, cols), "layer_norm: shapes");
        let weights = self.weights.clone();
        let (g, b) = (weights.rows(gamma), weights.rows(beta));
        let ks = self.ks;
        let par = self.par.clone();
        let parts = self.parts(rows, rows * cols);
        let mut o = self.take(out);
        {
            let xs = &self.bufs[x.id as usize][x.off..];
            rows_mut(par.as_ref(), &mut o[out.off..out.off + rows * cols], cols, rows, parts, &|first, chunk| {
                for (i, row) in chunk.chunks_mut(cols).enumerate() {
                    (ks.layer_norm)(&xs[(first + i) * cols..(first + i + 1) * cols], g, b, eps, row);
                }
            });
        }
        self.give(out, o);
        self.note("layer_norm", t0);
    }

    fn rms_norm(&mut self, x: Buf, out: Buf, rows: usize, cols: usize, gamma: &Weight, eps: f32) {
        let t0 = self.clock();
        assert!(x.id != out.id && cols > 0 && crate::extents::fits(x.len, rows, cols) && crate::extents::fits(out.len, rows, cols), "rms_norm: shapes");
        let parts = self.parts(rows, rows * cols);
        let mut o = self.take(out);
        {
            let g = self.weights.rows(gamma);
            assert!(g.len() >= cols, "rms_norm: weight len");
            let xs = &self.bufs[x.id as usize][x.off..];
            let run_rows = |first: usize, chunk: &mut [f32]| {
                for (i, row) in chunk.chunks_mut(cols).enumerate() {
                    let src = &xs[(first + i) * cols..(first + i + 1) * cols];
                    let mut sum = 0.0f32;
                    for &v in src {
                        sum += v * v;
                    }
                    let inv = 1.0 / (sum / cols as f32 + eps).sqrt();
                    for c in 0..cols {
                        row[c] = src[c] * inv * g[c];
                    }
                }
            };
            if parts == 1 || self.par.threads() == 1 {
                run_rows(0, &mut o[out.off..out.off + rows * cols]);
            } else {
                rows_mut(self.par.as_ref(), &mut o[out.off..out.off + rows * cols], cols, rows, parts, &run_rows);
            }
        }
        self.give(out, o);
        self.note("rms_norm", t0);
    }

    fn glu(&mut self, x: Buf, out: Buf, rows: usize, cols: usize) {
        let t0 = self.clock();
        assert!(x.id != out.id && crate::extents::fits(x.len, rows, 2 * cols) && crate::extents::fits(out.len, rows, cols), "glu: shapes");
        let par = self.par.clone();
        let ks = self.ks;
        let parts = self.parts(rows, rows * cols);
        let mut o = self.take(out);
        {
            let xs = &self.bufs[x.id as usize][x.off..];
            rows_mut(par.as_ref(), &mut o[out.off..out.off + rows * cols], cols, rows, parts, &|first, chunk| {
                for (r, row) in chunk.chunks_mut(cols).enumerate() {
                    let src = &xs[(first + r) * 2 * cols..(first + r + 1) * 2 * cols];
                    (ks.glu)(&src[..cols], &src[cols..], row);
                }
            });
        }
        self.give(out, o);
        self.note("glu", t0);
    }

    fn swiglu(&mut self, x: Buf, out: Buf, rows: usize, cols: usize) {
        let t0 = self.clock();
        assert!(x.id != out.id && crate::extents::fits(x.len, rows, 2 * cols) && crate::extents::fits(out.len, rows, cols), "swiglu: shapes");
        let ks = self.ks;
        let parts = self.parts(rows, rows * cols);
        let mut o = self.take(out);
        {
            let xs = &self.bufs[x.id as usize][x.off..];
            let run_rows = |first: usize, chunk: &mut [f32]| {
                for (r, row) in chunk.chunks_mut(cols).enumerate() {
                    let src = &xs[(first + r) * 2 * cols..(first + r + 1) * 2 * cols];
                    (ks.epilogue)(&src[..cols], None, Act::Silu, 0.0, row);
                    for c in 0..cols {
                        row[c] *= src[cols + c];
                    }
                }
            };
            if parts == 1 || self.par.threads() == 1 {
                run_rows(0, &mut o[out.off..out.off + rows * cols]);
            } else {
                rows_mut(self.par.as_ref(), &mut o[out.off..out.off + rows * cols], cols, rows, parts, &run_rows);
            }
        }
        self.give(out, o);
        self.note("swiglu", t0);
    }

    fn dwconv1d_bn_silu(&mut self, x: Buf, out: Buf, t: usize, c: usize, w: &Weight, scale: &Weight, shift: &Weight) {
        let t0 = self.clock();
        assert!(x.id != out.id);
        let kw = w.cols;
        let half = (kw - 1) / 2;
        let weights = self.weights.clone();
        let (ws, sc, sh) = (weights.rows(w), weights.rows(scale), weights.rows(shift));
        // Kernel transposed to [tap][channel] so the channel loop is contiguous.
        let mut wt = vec![0.0f32; kw * c];
        for ch in 0..c {
            for q in 0..kw {
                wt[q * c + ch] = ws[ch * kw + q];
            }
        }
        let ks = self.ks;
        let par = self.par.clone();
        let parts = self.parts(t, t * c * kw);
        let mut o = self.take(out);
        {
            let xs = &self.bufs[x.id as usize][x.off..];
            let wtr = &wt;
            rows_mut(par.as_ref(), &mut o[out.off..out.off + t * c], c, t, parts, &|first, chunk| {
                for (r, row) in chunk.chunks_mut(c).enumerate() {
                    let ti = first + r;
                    row.fill(0.0);
                    for q in 0..kw {
                        if ti + q >= half && ti + q - half < t {
                            let src = (ti + q - half) * c;
                            // row += wt[q] * x[src] lane by lane.
                            mul_acc(ks, &wtr[q * c..(q + 1) * c], &xs[src..src + c], row);
                        }
                    }
                    (ks.bn_silu)(row, sc, sh);
                }
            });
        }
        self.give(out, o);
        self.note("dwconv1d_bn_silu", t0);
    }

    fn rel_attention(&mut self, qkv: Buf, pos: Buf, u: &Weight, v: &Weight, out: Buf, t: usize, heads: usize, dk: usize, window: usize) {
        self.rel_attention_keys(qkv, pos, u, v, out, t, heads, dk, Keys::Window(window));
    }

    fn attention(&mut self, qkv: Buf, out: Buf, t: usize, heads: usize, dk: usize, future: Option<usize>) {
        let t0 = self.clock();
        let d = heads * dk;
        assert!(qkv.id != out.id && crate::extents::fits(qkv.len, t, 3 * d) && crate::extents::fits(out.len, t, d), "attention: shapes");
        let ks = self.ks;
        let par = self.par.clone();
        let mut o = self.take(out);
        {
            let q = &self.bufs[qkv.id as usize][qkv.off..];
            attention_blocks(ks, par.as_ref(), &mut self.attn, q, t, heads, dk, future, &mut o[out.off..out.off + t * d]);
        }
        self.give(out, o);
        self.note("attention", t0);
    }

    fn attention_window(&mut self, qkv: Buf, out: Buf, t: usize, heads: usize, dk: usize, left: usize, right: usize) {
        let t0 = self.clock();
        let d = heads * dk;
        assert!(left >= 1, "attention_window: left must be >= 1");
        assert!(qkv.id != out.id && crate::extents::fits(qkv.len, t, 3 * d) && crate::extents::fits(out.len, t, d), "attention_window: shapes");
        if t == 0 || d == 0 {
            self.note("attention_window", t0);
            return;
        }
        let stride = 3 * d;
        let r_span = right.max(1);
        let ks = self.ks;
        let par = self.par.clone();
        let span = (left + r_span).min(t);
        let parts = self.parts(t, t * heads * span * dk);
        let mut o = self.take(out);
        {
            let qv = &self.bufs[qkv.id as usize][qkv.off..];
            rows_mut(par.as_ref(), &mut o[out.off..out.off + t * d], d, t, parts, &|first, chunk| {
                for (r, row) in chunk.chunks_mut(d).enumerate() {
                    let i = first + r;
                    let lo = i.saturating_sub(left - 1);
                    let hi = (i + r_span).min(t);
                    let len = hi - lo;
                    let k_base = &qv[lo * stride + d..];
                    let v_base = &qv[lo * stride + 2 * d..];
                    for h in 0..heads {
                        let q_h = &qv[i * stride + h * dk..i * stride + (h + 1) * dk];
                        mha_row(ks, q_h, k_base, v_base, stride, h * dk, len, &mut row[h * dk..(h + 1) * dk]);
                    }
                }
            });
        }
        self.give(out, o);
        self.note("attention_window", t0);
    }

    fn mha(&mut self, q: Buf, q_stride: usize, k: Buf, v: Buf, kv_stride: usize, out: Buf, rows: usize, n_kv: usize, heads: usize, dk: usize, causal: Option<usize>) {
        self.gqa(q, q_stride, k, v, kv_stride, out, rows, n_kv, heads, heads, dk, causal);
    }

    fn gqa(&mut self, q: Buf, q_stride: usize, k: Buf, v: Buf, kv_stride: usize, out: Buf, rows: usize, n_kv: usize, heads: usize, kv_heads: usize, dk: usize, causal: Option<usize>) {
        let t0 = self.clock();
        let d = heads * dk;
        let d_kv = kv_heads * dk;
        let need = |b: Buf, n: usize, stride: usize, w: usize| n == 0 || b.len >= (n - 1) * stride + w;
        assert!(kv_heads > 0 && heads % kv_heads == 0, "gqa: heads");
        assert!(out.id != q.id && out.id != k.id && out.id != v.id, "gqa: in place");
        assert!(need(q, rows, q_stride, d) && need(k, n_kv, kv_stride, d_kv) && need(v, n_kv, kv_stride, d_kv) && crate::extents::fits(out.len, rows, d), "gqa: shapes");
        assert!(causal.is_none_or(|p0| p0 + rows <= n_kv), "gqa: causal rows past the keys");
        let group = heads / kv_heads;
        let ks = self.ks;
        let mut o = self.take(out);
        if rows == 1 {
            let hi = match causal {
                Some(p0) => p0 + 1,
                None => n_kv,
            };
            let dst = &mut o[out.off..out.off + d];
            if hi == 0 {
                dst.fill(0.0);
            } else {
                let qs = &self.bufs[q.id as usize][q.off..q.off + d];
                let kb = &self.bufs[k.id as usize][k.off..];
                let vb = &self.bufs[v.id as usize][v.off..];
                if self.par.threads() == 1 || heads * hi * dk < (1 << 16) {
                    SCRATCH.with(|s| {
                        let mut s = s.borrow_mut();
                        let [sc, meta] = &mut *s;
                        sc.resize(heads * hi, 0.0);
                        meta.resize(2 * heads, 0.0);
                        let (mx, tot) = meta[..2 * heads].split_at_mut(heads);
                        gqa_row_chunk(ks, qs, kb, vb, kv_stride, heads, kv_heads, dk, 0, hi, &mut sc[..heads * hi], mx, tot, dst);
                        for h in 0..heads {
                            let inv = 1.0 / tot[h];
                            let oh = &mut dst[h * dk..(h + 1) * dk];
                            for e in 0..dk {
                                oh[e] *= inv;
                            }
                        }
                    });
                } else {
                    // Per-KV-head parallel GQA: exact 0..hi summation order
                    // (thread-count invariant), shares K/V reads across GQA
                    // head groups, and avoids per-head heap allocations.
                    let par = self.par.clone();
                    let slots = Slots::new(dst, &vec![group * dk; kv_heads]);
                    par.run(kv_heads, &|kvh| {
                        let Some(out_g) = slots.take(kvh) else { return };
                        let h0 = kvh * group;
                        if group == 1 {
                            mha_row(ks, &qs[h0 * dk..(h0 + 1) * dk], kb, vb, kv_stride, kvh * dk, hi, out_g);
                        } else {
                            SCRATCH.with(|s| {
                                let mut s = s.borrow_mut();
                                let [sc, meta] = &mut *s;
                                sc.resize(group * hi, 0.0);
                                meta.resize(2 * group, 0.0);
                                let (mx, tot) = meta[..2 * group].split_at_mut(group);
                                gqa_group_row(ks, &qs[h0 * dk..(h0 + group) * dk], kb, vb, kv_stride, kvh * dk, group, hi, &mut sc[..group * hi], mx, tot, out_g);
                            });
                        }
                    });
                }
            }
        } else {
            let par = self.par.clone();
            let qs = &self.bufs[q.id as usize][q.off..];
            let kb = &self.bufs[k.id as usize][k.off..];
            let vb = &self.bufs[v.id as usize][v.off..];
            let units = rows * heads;
            if units * n_kv * dk < (1 << 16) || par.threads() == 1 {
                for u in 0..units {
                    let (r, h) = (u / heads, u % heads);
                    let kvh = h / group;
                    let hi = match causal {
                        Some(p0) => p0 + r + 1,
                        None => n_kv,
                    };
                    mha_row(ks, &qs[r * q_stride + h * dk..r * q_stride + (h + 1) * dk], kb, vb, kv_stride, kvh * dk, hi, &mut o[out.off + u * dk..out.off + (u + 1) * dk]);
                }
            } else {
                let slots = Slots::new(&mut o[out.off..out.off + rows * d], &vec![dk; units]);
                par.run(units, &|u| {
                    let Some(dst) = slots.take(u) else { return };
                    let (r, h) = (u / heads, u % heads);
                    let kvh = h / group;
                    let hi = match causal {
                        Some(p0) => p0 + r + 1,
                        None => n_kv,
                    };
                    mha_row(ks, &qs[r * q_stride + h * dk..r * q_stride + (h + 1) * dk], kb, vb, kv_stride, kvh * dk, hi, dst);
                });
            }
        }
        self.give(out, o);
        self.note("mha", t0);
    }

    fn activate(&mut self, x: Buf, out: Buf, n: usize, act: Act) {
        let t0 = self.clock();
        assert!(x.id != out.id && x.len >= n && out.len >= n, "activate: shapes");
        let ks = self.ks;
        let par = self.par.clone();
        let parts = self.parts(n, n);
        let mut o = self.take(out);
        {
            let xs = &self.bufs[x.id as usize][x.off..x.off + n];
            rows_mut(par.as_ref(), &mut o[out.off..out.off + n], 1, n, parts, &|first, chunk| {
                (ks.epilogue)(&xs[first..first + chunk.len()], None, act, 0.0, chunk);
            });
        }
        self.give(out, o);
        self.note("activate", t0);
    }

    fn copy(&mut self, src: Buf, dst: Buf, n: usize) -> Result<(), EngineError> {
        if src.len < n || dst.len < n {
            return Err(EngineError::Failed(String::from("copy: too long")));
        }
        if src.id == dst.id {
            self.bufs[src.id as usize].copy_within(src.off..src.off + n, dst.off);
            return Ok(());
        }
        let o = self.take(dst);
        let mut o = o;
        o[dst.off..dst.off + n].copy_from_slice(&self.bufs[src.id as usize][src.off..src.off + n]);
        self.give(dst, o);
        Ok(())
    }

    fn add(&mut self, x: Buf, out: Buf, n: usize) {
        let t0 = self.clock();
        assert!(x.id != out.id && x.len >= n && out.len >= n, "add: shapes");
        let par = self.par.clone();
        let parts = self.parts(n, n);
        let mut o = self.take(out);
        {
            let xs = &self.bufs[x.id as usize][x.off..x.off + n];
            rows_mut(par.as_ref(), &mut o[out.off..out.off + n], 1, n, parts, &|first, chunk| {
                for (i, v) in chunk.iter_mut().enumerate() {
                    *v += xs[first + i];
                }
            });
        }
        self.give(out, o);
        self.note("add", t0);
    }

    fn im2col_k3(&mut self, x: Buf, out: Buf, t_in: usize, c: usize, stride: usize) {
        let t0 = self.clock();
        let t_out = (t_in - 1) / stride + 1;
        assert!(x.id != out.id && crate::extents::fits(x.len, t_in, c) && crate::extents::fits(out.len, t_out, 3 * c), "im2col_k3: shapes");
        let par = self.par.clone();
        let parts = self.parts(t_out, t_out * c * 3);
        let mut o = self.take(out);
        {
            let xs = &self.bufs[x.id as usize][x.off..x.off + t_in * c];
            rows_mut(par.as_ref(), &mut o[out.off..out.off + t_out * 3 * c], 3 * c, t_out, parts, &|first, chunk| {
                for (r, row) in chunk.chunks_mut(3 * c).enumerate() {
                    let t = first + r;
                    for k in 0..3 {
                        let src = t * stride + k;
                        if src >= 1 && src - 1 < t_in {
                            let xr = &xs[(src - 1) * c..src * c];
                            for ch in 0..c {
                                row[ch * 3 + k] = xr[ch];
                            }
                        } else {
                            for ch in 0..c {
                                row[ch * 3 + k] = 0.0;
                            }
                        }
                    }
                }
            });
        }
        self.give(out, o);
        self.note("im2col_k3", t0);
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
        let t0 = self.clock();
        assert!(x.id != out.id);
        let kw = w.cols;
        assert!(left < kw && w.rows == c, "dwconv1d: shapes");
        let weights = self.weights.clone();
        let ws = weights.rows(w);
        let bs: Option<&[f32]> = bias.map(|b| weights.rows(b));
        let mut wt = vec![0.0f32; kw * c];
        for ch in 0..c {
            for q in 0..kw {
                wt[q * c + ch] = ws[ch * kw + q];
            }
        }
        let ks = self.ks;
        let par = self.par.clone();
        let parts = self.parts(t, t * c * kw);
        let mut o = self.take(out);
        {
            let xs = &self.bufs[x.id as usize][x.off..];
            let wtr = &wt;
            rows_mut(par.as_ref(), &mut o[out.off..out.off + t * c], c, t, parts, &|first, chunk| {
                for (r, row) in chunk.chunks_mut(c).enumerate() {
                    let ti = first + r;
                    match bs {
                        Some(b) => row.copy_from_slice(&b[..c]),
                        None => row.fill(0.0),
                    }
                    for q in 0..kw {
                        if ti + q >= left && ti + q - left < t {
                            let src = (ti + q - left) * c;
                            mul_acc(ks, &wtr[q * c..(q + 1) * c], &xs[src..src + c], row);
                        }
                    }
                }
            });
        }
        self.give(out, o);
        self.note("dwconv1d", t0);
    }

    fn rel_attention_chunked(&mut self, qkv: Buf, pos: Buf, u: &Weight, v: &Weight, out: Buf, t: usize, heads: usize, dk: usize, chunk: usize, left_chunks: usize) {
        assert!(chunk > 0, "rel_attention_chunked: chunk 0");
        self.rel_attention_keys(qkv, pos, u, v, out, t, heads, dk, Keys::Chunked(chunk, left_chunks));
    }

    fn unfold1d(&mut self, x: Buf, out: Buf, t_in: usize, c: usize, k: usize, stride: usize, pad: usize, round_f16: bool) {
        let t0 = self.clock();
        assert!(x.id != out.id && stride > 0);
        let t_out = crate::ops::conv_len(t_in, k, stride, pad);
        assert!(crate::extents::fits(out.len, t_out, k * c) && crate::extents::fits(x.len, t_in, c), "unfold1d: shapes");
        let par = self.par.clone();
        let parts = self.parts(t_out, t_out * k * c);
        let mut o = self.take(out);
        {
            let xs = &self.bufs[x.id as usize][x.off..];
            rows_mut(par.as_ref(), &mut o[out.off..out.off + t_out * k * c], k * c, t_out, parts, &|first, chunk| {
                for (r, row) in chunk.chunks_mut(k * c).enumerate() {
                    let base = (first + r) * stride;
                    for q in 0..k {
                        let dst = &mut row[q * c..(q + 1) * c];
                        if base + q >= pad && base + q - pad < t_in {
                            let src = (base + q - pad) * c;
                            dst.copy_from_slice(&xs[src..src + c]);
                        } else {
                            dst.fill(0.0);
                        }
                        if round_f16 {
                            for v in dst.iter_mut() {
                                *v = kernels::f16_to_f32(kernels::f32_to_f16(*v));
                            }
                        }
                    }
                }
            });
        }
        self.give(out, o);
        self.note("unfold1d", t0);
    }

    fn rope(&mut self, x: Buf, out: Buf, rows: usize, heads: usize, dk: usize, table: Buf) {
        let t0 = self.clock();
        assert!(x.id != out.id && dk % 2 == 0);
        let d = heads * dk;
        assert!(crate::extents::fits(x.len, rows, d) && crate::extents::fits(out.len, rows, d) && crate::extents::fits(table.len, rows, dk), "rope: shapes");
        let par = self.par.clone();
        let parts = self.parts(rows, rows * d);
        let half = dk / 2;
        let mut o = self.take(out);
        {
            let xs = &self.bufs[x.id as usize][x.off..];
            let tb = &self.bufs[table.id as usize][table.off..];
            rows_mut(par.as_ref(), &mut o[out.off..out.off + rows * d], d, rows, parts, &|first, chunk| {
                for (r, row) in chunk.chunks_mut(d).enumerate() {
                    let i = first + r;
                    let (cs, sn) = (&tb[i * dk..i * dk + half], &tb[i * dk + half..(i + 1) * dk]);
                    let xr = &xs[i * d..(i + 1) * d];
                    for h in 0..heads {
                        let b = h * dk;
                        for e in 0..half {
                            let (a, z) = (xr[b + e], xr[b + half + e]);
                            row[b + e] = a * cs[e] - z * sn[e];
                            row[b + half + e] = z * cs[e] + a * sn[e];
                        }
                    }
                }
            });
        }
        self.give(out, o);
        self.note("rope", t0);
    }

    fn copy_cols(&mut self, x: Buf, out: Buf, rows: usize, cols: usize, x_stride: usize, out_stride: usize, out_col: usize) {
        let t0 = self.clock();
        assert!(x.id != out.id && cols <= x_stride && out_col + cols <= out_stride);
        assert!(rows == 0 || ((rows - 1) * x_stride + cols <= x.len && crate::extents::fits(out.len, rows, out_stride)), "copy_cols: shapes");
        let mut o = self.take(out);
        {
            let xs = &self.bufs[x.id as usize][x.off..];
            let os = &mut o[out.off..];
            for r in 0..rows {
                os[r * out_stride + out_col..r * out_stride + out_col + cols].copy_from_slice(&xs[r * x_stride..r * x_stride + cols]);
            }
        }
        self.give(out, o);
        self.note("copy_cols", t0);
    }

    fn add_to(&mut self, x: Buf, out: Buf, n: usize) {
        let t0 = self.clock();
        assert!(x.id != out.id && x.len >= n && out.len >= n, "add_to: shapes");
        let mut o = self.take(out);
        {
            let xs = &self.bufs[x.id as usize][x.off..x.off + n];
            for (y, v) in o[out.off..out.off + n].iter_mut().zip(xs) {
                *y += *v;
            }
        }
        self.give(out, o);
        self.note("add_to", t0);
    }

    fn argmax_rows(&mut self, x: Buf, out: Buf, rows: usize, cols: usize) {
        let t0 = self.clock();
        assert!(x.id != out.id && cols > 0 && crate::extents::fits(x.len, rows, cols) && out.len >= 2 * rows, "argmax_rows: shapes");
        let mut o = self.take(out);
        {
            let xs = &self.bufs[x.id as usize][x.off..x.off + rows * cols];
            for r in 0..rows {
                let row = &xs[r * cols..(r + 1) * cols];
                let mut best = 0;
                for (j, &v) in row.iter().enumerate() {
                    if v > row[best] {
                        best = j;
                    }
                }
                o[out.off + 2 * r] = best as f32;
                o[out.off + 2 * r + 1] = 0.0;
            }
        }
        self.give(out, o);
        self.note("argmax_rows", t0);
    }

    fn rope_interleaved(&mut self, x: Buf, out: Buf, rows: usize, heads: usize, dk: usize, table: Buf) {
        let t0 = self.clock();
        assert!(dk % 2 == 0, "rope_interleaved: odd dk");
        let d = heads * dk;
        assert!(crate::extents::fits(x.len, rows, d) && crate::extents::fits(out.len, rows, d) && crate::extents::fits(table.len, rows, dk), "rope_interleaved: shapes");
        let par = self.par.clone();
        let parts = self.parts(rows, rows * d);
        let half = dk / 2;
        let in_place = x.id == out.id;
        let mut o = self.take(out);
        {
            let tb = &self.bufs[table.id as usize][table.off..];
            if in_place {
                assert!(x.off == out.off, "rope_interleaved: in-place offset mismatch");
                rows_mut(par.as_ref(), &mut o[out.off..out.off + rows * d], d, rows, parts, &|first, chunk| {
                    for (r, row) in chunk.chunks_mut(d).enumerate() {
                        let i = first + r;
                        let (cs, sn) = (&tb[i * dk..i * dk + half], &tb[i * dk + half..(i + 1) * dk]);
                        for h in 0..heads {
                            let b = h * dk;
                            for e in 0..half {
                                let (x0, x1) = (row[b + 2 * e], row[b + 2 * e + 1]);
                                row[b + 2 * e] = x0 * cs[e] - x1 * sn[e];
                                row[b + 2 * e + 1] = x0 * sn[e] + x1 * cs[e];
                            }
                        }
                    }
                });
            } else {
                let xs = &self.bufs[x.id as usize][x.off..];
                rows_mut(par.as_ref(), &mut o[out.off..out.off + rows * d], d, rows, parts, &|first, chunk| {
                    for (r, row) in chunk.chunks_mut(d).enumerate() {
                        let i = first + r;
                        let (cs, sn) = (&tb[i * dk..i * dk + half], &tb[i * dk + half..(i + 1) * dk]);
                        let xr = &xs[i * d..(i + 1) * d];
                        for h in 0..heads {
                            let b = h * dk;
                            for e in 0..half {
                                let (x0, x1) = (xr[b + 2 * e], xr[b + 2 * e + 1]);
                                row[b + 2 * e] = x0 * cs[e] - x1 * sn[e];
                                row[b + 2 * e + 1] = x0 * sn[e] + x1 * cs[e];
                            }
                        }
                    }
                });
            }
        }
        self.give(out, o);
        self.note("rope_interleaved", t0);
    }

    fn scale_add(&mut self, x: Buf, y: Buf, out: Buf, n: usize, alpha: f32, beta: f32) {
        let t0 = self.clock();
        assert!(x.len >= n && y.len >= n && out.len >= n, "scale_add: shapes");
        let mut o = self.take(out);
        if x.id == out.id && y.id == out.id {
            for i in 0..n {
                let vx = if alpha != 0.0 { alpha * o[x.off + i] } else { 0.0 };
                let vy = if beta != 0.0 { beta * o[y.off + i] } else { 0.0 };
                o[out.off + i] = vx + vy;
            }
        } else if x.id == out.id {
            let ys = &self.bufs[y.id as usize][y.off..y.off + n];
            for i in 0..n {
                let vx = if alpha != 0.0 { alpha * o[x.off + i] } else { 0.0 };
                let vy = if beta != 0.0 { beta * ys[i] } else { 0.0 };
                o[out.off + i] = vx + vy;
            }
        } else if y.id == out.id {
            let xs = &self.bufs[x.id as usize][x.off..x.off + n];
            for i in 0..n {
                let vx = if alpha != 0.0 { alpha * xs[i] } else { 0.0 };
                let vy = if beta != 0.0 { beta * o[y.off + i] } else { 0.0 };
                o[out.off + i] = vx + vy;
            }
        } else {
            let xs = &self.bufs[x.id as usize][x.off..x.off + n];
            let ys = &self.bufs[y.id as usize][y.off..y.off + n];
            for i in 0..n {
                let vx = if alpha != 0.0 { alpha * xs[i] } else { 0.0 };
                let vy = if beta != 0.0 { beta * ys[i] } else { 0.0 };
                o[out.off + i] = vx + vy;
            }
        }
        self.give(out, o);
        self.note("scale_add", t0);
    }

    fn mul(&mut self, x: Buf, y: Buf, out: Buf, n: usize) {
        let t0 = self.clock();
        assert!(x.len >= n && y.len >= n && out.len >= n, "mul: shapes");
        let mut o = self.take(out);
        if x.id == out.id && y.id == out.id {
            for i in 0..n {
                o[out.off + i] = o[x.off + i] * o[y.off + i];
            }
        } else if x.id == out.id {
            let ys = &self.bufs[y.id as usize][y.off..y.off + n];
            for i in 0..n {
                o[out.off + i] = o[x.off + i] * ys[i];
            }
        } else if y.id == out.id {
            let xs = &self.bufs[x.id as usize][x.off..x.off + n];
            for i in 0..n {
                o[out.off + i] = xs[i] * o[y.off + i];
            }
        } else {
            let xs = &self.bufs[x.id as usize][x.off..x.off + n];
            let ys = &self.bufs[y.id as usize][y.off..y.off + n];
            for i in 0..n {
                o[out.off + i] = xs[i] * ys[i];
            }
        }
        self.give(out, o);
        self.note("mul", t0);
    }

    fn gated_mul(&mut self, x: Buf, gate: Buf, out: Buf, rows: usize, cols: usize, x_stride: usize, gate_stride: usize, gate_col: usize) {
        let t0 = self.clock();
        assert!(
            cols <= x_stride
                && gate_col + cols <= gate_stride
                && (rows == 0 || ((rows - 1) * x_stride + cols <= x.len && (rows - 1) * gate_stride + gate_col + cols <= gate.len))
                && crate::extents::fits(out.len, rows, cols),
            "gated_mul: shapes"
        );
        assert!(gate.id != out.id, "gated_mul: gate aliases out");
        let in_place = x.id == out.id;
        let par = self.par.clone();
        let parts = self.parts(rows, rows * cols);
        let mut o = self.take(out);
        {
            let gs = &self.bufs[gate.id as usize][gate.off..];
            if in_place {
                assert!(x.off == out.off && x_stride == cols, "gated_mul: in-place stride mismatch");
                rows_mut(par.as_ref(), &mut o[out.off..out.off + rows * cols], cols, rows, parts, &|first, chunk| {
                    for (r, row) in chunk.chunks_mut(cols).enumerate() {
                        let gr = &gs[(first + r) * gate_stride + gate_col..];
                        for c in 0..cols {
                            row[c] *= 1.0 / (1.0 + (-gr[c]).exp());
                        }
                    }
                });
            } else {
                let xs = &self.bufs[x.id as usize][x.off..];
                rows_mut(par.as_ref(), &mut o[out.off..out.off + rows * cols], cols, rows, parts, &|first, chunk| {
                    for (r, row) in chunk.chunks_mut(cols).enumerate() {
                        let xr = &xs[(first + r) * x_stride..];
                        let gr = &gs[(first + r) * gate_stride + gate_col..];
                        for c in 0..cols {
                            row[c] = xr[c] * (1.0 / (1.0 + (-gr[c]).exp()));
                        }
                    }
                });
            }
        }
        self.give(out, o);
        self.note("gated_mul", t0);
    }

    fn temporal_mean_add(&mut self, x: Buf, out: Buf, t: usize, c: usize, weight: &Weight) {
        let t0 = self.clock();
        assert!(x.id != out.id && crate::extents::fits(x.len, t, c) && crate::extents::fits(out.len, t, c), "temporal_mean_add: shapes");
        if t == 0 || c == 0 {
            return;
        }
        let weights = self.weights.clone();
        let w = weights.rows(weight);
        assert!(w.len() == c, "temporal_mean_add: weight len");
        let mut o = self.take(out);
        {
            let xs = &self.bufs[x.id as usize][x.off..x.off + t * c];
            let mut mean = vec![0.0f32; c];
            for r in 0..t {
                let row = &xs[r * c..(r + 1) * c];
                for ch in 0..c {
                    mean[ch] += row[ch];
                }
            }
            let inv_t = 1.0 / (t as f32);
            for ch in 0..c {
                mean[ch] = mean[ch] * inv_t * w[ch];
            }
            let os = &mut o[out.off..out.off + t * c];
            for r in 0..t {
                let row = &mut os[r * c..(r + 1) * c];
                for ch in 0..c {
                    row[ch] += mean[ch];
                }
            }
        }
        self.give(out, o);
        self.note("temporal_mean_add", t0);
    }

    fn unfold2d(&mut self, x: Buf, out: Buf, t_in: usize, f_in: usize, c: usize, stride: usize, pad_t_top: usize, pad_t_bot: usize, pad_f_left: usize, pad_f_right: usize) {
        let t0 = self.clock();
        assert!(x.id != out.id && stride > 0 && t_in + pad_t_top + pad_t_bot >= 3 && f_in + pad_f_left + pad_f_right >= 3, "unfold2d: shapes");
        let t_out = (t_in + pad_t_top + pad_t_bot - 3) / stride + 1;
        let f_out = (f_in + pad_f_left + pad_f_right - 3) / stride + 1;
        let inner = 9 * c;
        let row_w = inner.div_ceil(8) * 8;
        assert!(crate::extents::fits(x.len, t_in * f_in, c) && crate::extents::fits(out.len, t_out * f_out, row_w), "unfold2d: buffer");
        let par = self.par.clone();
        let parts = self.parts(t_out, t_out * f_out * row_w);
        let mut o = self.take(out);
        {
            let xs = &self.bufs[x.id as usize][x.off..];
            rows_mut(par.as_ref(), &mut o[out.off..out.off + t_out * f_out * row_w], f_out * row_w, t_out, parts, &|first, chunk| {
                for (r, t_slice) in chunk.chunks_mut(f_out * row_w).enumerate() {
                    let to = first + r;
                    for fo in 0..f_out {
                        let dst = &mut t_slice[fo * row_w..(fo + 1) * row_w];
                        for kt in 0..3 {
                            let ti = (to * stride + kt) as isize - pad_t_top as isize;
                            for kf in 0..3 {
                                let fi = (fo * stride + kf) as isize - pad_f_left as isize;
                                let cell = &mut dst[(kt * 3 + kf) * c..(kt * 3 + kf + 1) * c];
                                if ti >= 0 && (ti as usize) < t_in && fi >= 0 && (fi as usize) < f_in {
                                    let src = ((ti as usize) * f_in + (fi as usize)) * c;
                                    cell.copy_from_slice(&xs[src..src + c]);
                                } else {
                                    cell.fill(0.0);
                                }
                            }
                        }
                        if row_w > inner {
                            dst[inner..row_w].fill(0.0);
                        }
                    }
                }
            });
        }
        self.give(out, o);
        self.note("unfold2d", t0);
    }

    fn dwconv2d_k3(&mut self, x: Buf, out: Buf, t: usize, f: usize, c: usize, pad_t_top: usize, pad_f_left: usize, w: &Weight, bias: &Weight) {
        let t0 = self.clock();
        assert!(x.id != out.id && crate::extents::fits(x.len, t * f, c) && crate::extents::fits(out.len, t * f, c), "dwconv2d_k3: shapes");
        let weights = self.weights.clone();
        let ws = weights.rows(w);
        let bs = weights.rows(bias);
        assert!(ws.len() == c * 9 && bs.len() == c, "dwconv2d_k3: weight len");
        let par = self.par.clone();
        let parts = self.parts(t, t * f * c * 9);
        let mut o = self.take(out);
        {
            let xs = &self.bufs[x.id as usize][x.off..];
            rows_mut(par.as_ref(), &mut o[out.off..out.off + t * f * c], f * c, t, parts, &|first, chunk| {
                for (r, t_slice) in chunk.chunks_mut(f * c).enumerate() {
                    let to = first + r;
                    for fo in 0..f {
                        let dst = &mut t_slice[fo * c..(fo + 1) * c];
                        dst.copy_from_slice(bs);
                        for kt in 0..3 {
                            let ti = (to + kt) as isize - pad_t_top as isize;
                            if ti < 0 || (ti as usize) >= t {
                                continue;
                            }
                            for kf in 0..3 {
                                let fi = (fo + kf) as isize - pad_f_left as isize;
                                if fi < 0 || (fi as usize) >= f {
                                    continue;
                                }
                                let src = &xs[((ti as usize) * f + (fi as usize)) * c..];
                                let k = kt * 3 + kf;
                                for ch in 0..c {
                                    dst[ch] += ws[ch * 9 + k] * src[ch];
                                }
                            }
                        }
                    }
                }
            });
        }
        self.give(out, o);
        self.note("dwconv2d_k3", t0);
    }

    fn transpose_last2(&mut self, x: Buf, out: Buf, batch: usize, m: usize, n: usize) {
        let t0 = self.clock();
        let mn = m * n;
        assert!(x.id != out.id && crate::extents::fits(x.len, batch, mn) && crate::extents::fits(out.len, batch, mn), "transpose_last2: shapes");
        let par = self.par.clone();
        let parts = self.parts(batch, batch * mn);
        let mut o = self.take(out);
        {
            let xs = &self.bufs[x.id as usize][x.off..];
            rows_mut(par.as_ref(), &mut o[out.off..out.off + batch * mn], mn, batch, parts, &|first, chunk| {
                for (r, dst) in chunk.chunks_mut(mn).enumerate() {
                    let src = &xs[(first + r) * mn..(first + r + 1) * mn];
                    for i in 0..m {
                        for j in 0..n {
                            dst[j * m + i] = src[i * n + j];
                        }
                    }
                }
            });
        }
        self.give(out, o);
        self.note("transpose_last2", t0);
    }

    fn flush(&mut self) -> Result<(), EngineError> {
        Ok(())
    }

    fn take_profile(&mut self) -> String {
        let mut out = String::new();
        for i in 0..self.prof_names.len() {
            out.push_str(&format!("  {:<18} {:>8.2} ms {:>6} calls\n", self.prof_names[i], self.prof_ms[i], self.prof_calls[i]));
        }
        self.prof_names.clear();
        self.prof_ms.clear();
        self.prof_calls.clear();
        out
    }
}

/// `y[i] += a[i] * b[i]`.
#[inline(always)]
fn mul_acc(ks: &KernelSet, a: &[f32], b: &[f32], y: &mut [f32]) {
    (ks.mul_acc)(a, b, y)
}

/// One query across all `heads` over key chunk `[j0, j1)`, reading K and V
/// sequentially per frame so every cache line is consumed across all heads
/// with no power-of-2 stride aliasing. Writes per-head `mx`, `tot`, and
/// unnormalized weighted sum `acc`.
#[allow(clippy::too_many_arguments)]
fn gqa_row_chunk(
    ks: &KernelSet,
    qs: &[f32],
    kb: &[f32],
    vb: &[f32],
    kv_stride: usize,
    heads: usize,
    kv_heads: usize,
    dk: usize,
    j0: usize,
    j1: usize,
    sc: &mut [f32],
    mx: &mut [f32],
    tot: &mut [f32],
    acc: &mut [f32],
) {
    let len = j1 - j0;
    let group = heads / kv_heads;
    let d_kv = kv_heads * dk;
    let scale = 1.0 / (dk as f32).sqrt();
    mx[..heads].fill(f32::NEG_INFINITY);
    acc[..heads * dk].fill(0.0);
    for idx in 0..len {
        let j = j0 + idx;
        let k_row = &kb[j * kv_stride..j * kv_stride + d_kv];
        for kvh in 0..kv_heads {
            let kj = &k_row[kvh * dk..(kvh + 1) * dk];
            for g in 0..group {
                let h = kvh * group + g;
                let s = (ks.dot)(&qs[h * dk..(h + 1) * dk], kj) * scale;
                sc[h * len + idx] = s;
                if s > mx[h] {
                    mx[h] = s;
                }
            }
        }
    }
    for h in 0..heads {
        tot[h] = (ks.exp_sum)(&mut sc[h * len..(h + 1) * len], mx[h]);
    }
    for idx in 0..len {
        let j = j0 + idx;
        let v_row = &vb[j * kv_stride..j * kv_stride + d_kv];
        for kvh in 0..kv_heads {
            let vj = &v_row[kvh * dk..(kvh + 1) * dk];
            for g in 0..group {
                let h = kvh * group + g;
                (ks.axpy)(sc[h * len + idx], vj, &mut acc[h * dk..(h + 1) * dk]);
            }
        }
    }
}

/// One GQA KV head shared across `group` query heads over keys `[0, hi)`.
#[allow(clippy::too_many_arguments)]
fn gqa_group_row(
    ks: &KernelSet,
    qs: &[f32],
    kb: &[f32],
    vb: &[f32],
    stride: usize,
    off: usize,
    group: usize,
    hi: usize,
    sc: &mut [f32],
    mx: &mut [f32],
    tot: &mut [f32],
    out: &mut [f32],
) {
    let dk = out.len() / group;
    let scale = 1.0 / (dk as f32).sqrt();
    mx[..group].fill(f32::NEG_INFINITY);
    for j in 0..hi {
        let kj = &kb[j * stride + off..j * stride + off + dk];
        for g in 0..group {
            let s = (ks.dot)(&qs[g * dk..(g + 1) * dk], kj) * scale;
            sc[g * hi + j] = s;
            if s > mx[g] {
                mx[g] = s;
            }
        }
    }
    for g in 0..group {
        tot[g] = (ks.exp_sum)(&mut sc[g * hi..(g + 1) * hi], mx[g]);
    }
    out.fill(0.0);
    for j in 0..hi {
        let vj = &vb[j * stride + off..j * stride + off + dk];
        for g in 0..group {
            (ks.axpy)(sc[g * hi + j], vj, &mut out[g * dk..(g + 1) * dk]);
        }
    }
    for g in 0..group {
        let inv = 1.0 / tot[g];
        let og = &mut out[g * dk..(g + 1) * dk];
        for e in 0..dk {
            og[e] *= inv;
        }
    }
}

/// One query of one head over keys `[0, hi)`: softmax(q . k_j / sqrt(dk)) . v.
/// Keys and values of that head start at `off` in each `stride`-long row.
pub fn mha_row(ks: &KernelSet, q: &[f32], k: &[f32], v: &[f32], stride: usize, off: usize, hi: usize, out: &mut [f32]) {
    if let Some(fast) = ks.mha_row_fast {
        if fast(q, k, v, stride, off, hi, ks.exp_sum, out) {
            return;
        }
    }
    let dk = q.len();
    let scale = 1.0 / (dk as f32).sqrt();
    let mut stack = [0.0f32; 512];
    let mut heap = Vec::new();
    let sc: &mut [f32] = if hi <= stack.len() {
        &mut stack[..hi]
    } else {
        heap.resize(hi, 0.0);
        &mut heap[..]
    };
    let mut mx = f32::NEG_INFINITY;
    for j in 0..hi {
        let s = (ks.dot)(q, &k[j * stride + off..j * stride + off + dk]) * scale;
        sc[j] = s;
        if s > mx {
            mx = s;
        }
    }
    let total = (ks.exp_sum)(sc, mx);
    out.fill(0.0);
    for j in 0..hi {
        (ks.axpy)(sc[j], &v[j * stride + off..j * stride + off + dk], out);
    }
    let inv = 1.0 / total;
    for e in 0..dk {
        out[e] *= inv;
    }
}

pub fn layer_norm_rows(x: &[f32], rows: usize, cols: usize, gamma: &[f32], beta: &[f32], eps: f32, out: &mut [f32]) {
    for r in 0..rows {
        let row = &x[r * cols..(r + 1) * cols];
        let mut mean = 0.0f32;
        for &v in row {
            mean += v;
        }
        mean /= cols as f32;
        let mut var = 0.0f32;
        for &v in row {
            let d = v - mean;
            var += d * d;
        }
        var /= cols as f32;
        let inv = 1.0 / (var + eps).sqrt();
        let o = &mut out[r * cols..(r + 1) * cols];
        for c in 0..cols {
            o[c] = (row[c] - mean) * inv * gamma[c] + beta[c];
        }
    }
}

/// Panels of `n` rows of `src` (row `j` at `src[j * stride..][..width]`),
/// `[np][width][16]`, zero rows past `n`: the layout `block_f32` reads.
fn pack_strided(src: &[f32], stride: usize, n: usize, width: usize, np: usize, out: &mut [f32]) {
    for p in 0..np {
        let panel = &mut out[p * width * PANEL..(p + 1) * width * PANEL];
        for l in 0..PANEL {
            let j = p * PANEL + l;
            if j < n {
                let row = &src[j * stride..j * stride + width];
                for e in 0..width {
                    panel[e * PANEL + l] = row[e];
                }
            } else {
                for e in 0..width {
                    panel[e * PANEL + l] = 0.0;
                }
            }
        }
    }
}

/// The keys each query of a relative-position attention sees.
#[derive(Clone, Copy, Debug)]
pub enum Keys {
    /// Keys within this many frames of the query, or all keys when 0.
    Window(usize),
    /// NeMo's `chunked_limited` mask: chunks of `.0` frames; a query sees
    /// its own chunk and the `.1` chunks before it.
    Chunked(usize, usize),
}

impl Keys {
    /// The keys `[lo, hi)` query `i` of `t` sees. Both ends are monotone in `i`.
    pub fn range(self, i: usize, t: usize) -> (usize, usize) {
        match self {
            Keys::Window(w) if w == 0 || w >= t => (0, t),
            Keys::Window(w) => (i.saturating_sub(w), (i + w + 1).min(t)),
            Keys::Chunked(c, l) => {
                let ci = i / c;
                (ci.saturating_sub(l) * c, ((ci + 1) * c).min(t))
            }
        }
    }
}

/// Relative-position attention as block products, per head and block of
/// query rows (the rows of `ks.block_rows`):
/// - scores: (q + u) against the head's keys, packed as panels;
/// - positions: (q + v) against the rows of `pos` the block needs, packed
///   as panels, then shifted into place (`p[T-1-i+j]`, Transformer-XL's skew,
///   as an index rather than a copy of the score matrix);
/// - values: the softmax numerators against the head's values.
///
/// With a window, each block touches only the keys within `window` of its
/// rows, so long clips cost O(T * window) rather than O(T^2).
///
/// Every score is `(qu . k + qv . p) * scale` and every output
/// `(sum_j e_j v_j) / sum_j e_j`, as `rel_attention_rows` computes them; the
/// dot products' summation order is the block kernel's.
#[allow(clippy::too_many_arguments)]
pub fn rel_attention_blocks(ks: &KernelSet, par: &dyn Parallel, pack: &mut Vec<f32>, qkv: &[f32], pos: &[f32], u: &[f32], vb: &[f32], t: usize, heads: usize, dk: usize, window: usize, out: &mut [f32]) {
    rel_attention_blocks_keys(ks, par, pack, qkv, pos, u, vb, t, heads, dk, Keys::Window(window), out)
}

/// `rel_attention_blocks` over the keys `keys` gives each query.
#[allow(clippy::too_many_arguments)]
pub fn rel_attention_blocks_keys(ks: &KernelSet, par: &dyn Parallel, pack: &mut Vec<f32>, qkv: &[f32], pos: &[f32], u: &[f32], vb: &[f32], t: usize, heads: usize, dk: usize, keys: Keys, out: &mut [f32]) {
    let d = heads * dk;
    let stride = 3 * d;
    let r = ks.block_rows;
    let bp = ks.block_panels;
    let group = PANEL * bp;
    let round = |n: usize| ((n + PANEL - 1) / PANEL + bp - 1) / bp * bp;
    let np_k = round(t);
    let np_p = round(2 * t - 1);
    let np_v = dk / PANEL;
    let per_head = np_k * dk * PANEL + np_p * dk * PANEL + np_v * t * PANEL;
    pack.resize(heads * per_head, 0.0);
    {
        let slots = Slots::new(&mut pack[..], &vec![per_head; heads]);
        par.run(heads, &|h| {
            let Some(hp) = slots.take(h) else { return };
            let (kp, rest) = hp.split_at_mut(np_k * dk * PANEL);
            let (pp, vp) = rest.split_at_mut(np_p * dk * PANEL);
            pack_strided(&qkv[d + h * dk..], stride, t, dk, np_k, kp);
            pack_strided(&pos[h * dk..], d, 2 * t - 1, dk, np_p, pp);
            // Value panels: panel q holds features 16q.. of every frame.
            for q in 0..np_v {
                let panel = &mut vp[q * t * PANEL..(q + 1) * t * PANEL];
                for j in 0..t {
                    let at = j * stride + 2 * d + h * dk + q * PANEL;
                    panel[j * PANEL..(j + 1) * PANEL].copy_from_slice(&qkv[at..at + PANEL]);
                }
            }
        });
    }
    let pack: &[f32] = pack;
    let nqb = (t + r - 1) / r;
    let scale = 1.0 / (dk as f32).sqrt();
    let pieces = Slots::new(out, &vec![r * d; nqb]);
    let tile = r * group;
    par.run(heads * nqb, &|job| {
        let h = job / nqb;
        let qb = job % nqb;
        let i0 = qb * r;
        let rows = r.min(t - i0);
        let i1 = i0 + rows - 1;
        let hp = &pack[h * per_head..(h + 1) * per_head];
        let kp = &hp[..np_k * dk * PANEL];
        let pp = &hp[np_k * dk * PANEL..(np_k + np_p) * dk * PANEL];
        let vp = &hp[(np_k + np_p) * dk * PANEL..];
        // Keys the block's rows can see: [j_lo, j_hi), in whole panel groups.
        let j_lo = keys.range(i0, t).0;
        let j_hi = keys.range(i1, t).1;
        let pk0 = j_lo / group * bp;
        let pk1 = ((j_hi + group - 1) / group * bp).min(np_k);
        // Position rows they need: m = T-1-i+j for those rows and keys.
        let m_lo = t - 1 - i1 + j_lo;
        let m_hi = t - 1 - i0 + (j_hi - 1);
        let pp0 = m_lo / group * bp;
        let pp1 = (m_hi / group * bp + bp).min(np_p);
        SCRATCH.with(|sc| {
            let mut sc = sc.borrow_mut();
            let [buf, xb] = &mut *sc;
            let sk = (pk1 - pk0) * PANEL;
            let sp = (pp1 - pp0) * PANEL;
            let nk = j_hi - j_lo;
            xb.clear();
            xb.resize(2 * dk * r + nk * r + nk + rows * dk + bp * nk * PANEL, 0.0);
            let (xu, rest) = xb.split_at_mut(dk * r);
            let (xv, rest) = rest.split_at_mut(dk * r);
            let (xp, rest) = rest.split_at_mut(nk * r);
            let (e, rest) = rest.split_at_mut(nk);
            let (ov, vs) = rest.split_at_mut(rows * dk);
            // Query blocks [dk][r]: q + u and q + v (zero past the last row).
            for j in 0..rows {
                let qrow = &qkv[(i0 + j) * stride + h * dk..(i0 + j) * stride + (h + 1) * dk];
                for c in 0..dk {
                    xu[c * r + j] = qrow[c] + u[h * dk + c];
                    xv[c * r + j] = qrow[c] + vb[h * dk + c];
                }
            }
            buf.clear();
            buf.resize(r * sk + r * sp + tile, 0.0);
            let (s_k, rest) = buf.split_at_mut(r * sk);
            let (s_p, y) = rest.split_at_mut(r * sp);
            for p in (pk0..pk1).step_by(bp) {
                y.fill(0.0);
                (ks.block_f32)(xu, &kp[p * dk * PANEL..(p + bp) * dk * PANEL], y);
                let c0 = (p - pk0) * PANEL;
                for j in 0..r {
                    s_k[j * sk + c0..j * sk + c0 + group].copy_from_slice(&y[j * group..(j + 1) * group]);
                }
            }
            for p in (pp0..pp1).step_by(bp) {
                y.fill(0.0);
                (ks.block_f32)(xv, &pp[p * dk * PANEL..(p + bp) * dk * PANEL], y);
                let c0 = (p - pp0) * PANEL;
                for j in 0..r {
                    s_p[j * sp + c0..j * sp + c0 + group].copy_from_slice(&y[j * group..(j + 1) * group]);
                }
            }
            // Softmax numerators per row over its own window, packed for the
            // value product as [nk][r] (zero outside the row's window).
            let mut inv = [0.0f32; 16];
            xp.fill(0.0);
            for j in 0..rows {
                let i = i0 + j;
                let (lo, hi) = keys.range(i, t);
                let ek = &mut e[..hi - lo];
                let mut mx = f32::NEG_INFINITY;
                for (c, slot) in ek.iter_mut().enumerate() {
                    let jj = lo + c;
                    let v = (s_k[j * sk + jj - pk0 * PANEL] + s_p[j * sp + (t - 1 - i + jj) - pp0 * PANEL]) * scale;
                    *slot = v;
                    if v > mx {
                        mx = v;
                    }
                }
                let total = (ks.exp_sum)(ek, mx);
                inv[j] = 1.0 / total;
                for (c, &v) in ek.iter().enumerate() {
                    xp[(lo + c - j_lo) * r + j] = v;
                }
            }
            // Values: y[r][16 bp] per group of value panels, into ov [rows][dk].
            for q in (0..np_v).step_by(bp) {
                // The groups' rows j_lo..j_hi, as bp consecutive panels.
                for b in 0..bp {
                    let src = &vp[(q + b) * t * PANEL + j_lo * PANEL..(q + b) * t * PANEL + j_hi * PANEL];
                    vs[b * nk * PANEL..(b + 1) * nk * PANEL].copy_from_slice(src);
                }
                y.fill(0.0);
                (ks.block_f32)(xp, &vs[..bp * nk * PANEL], y);
                for j in 0..rows {
                    let dst = &mut ov[j * dk + q * PANEL..j * dk + (q + bp) * PANEL];
                    let src = &y[j * group..(j + 1) * group];
                    for c in 0..group {
                        dst[c] = src[c] * inv[j];
                    }
                }
            }
            let mut piece = pieces.lock(qb);
            let Some(piece) = piece.as_mut() else { return };
            for j in 0..rows {
                piece[j * d + h * dk..j * d + (h + 1) * dk].copy_from_slice(&ov[j * dk..(j + 1) * dk]);
            }
        });
    });
}

/// Relative-position attention for query rows `i0 .. i0 + rows` (see Ops::rel_attention).
#[allow(clippy::too_many_arguments)]
pub fn rel_attention_rows(ks: &KernelSet, qkv: &[f32], pos: &[f32], u: &[f32], vb: &[f32], t: usize, heads: usize, dk: usize, window: usize, i0: usize, rows: usize, out: &mut [f32]) {
    rel_attention_rows_keys(ks, qkv, pos, u, vb, t, heads, dk, Keys::Window(window), i0, rows, out)
}

/// `rel_attention_rows` over the keys `keys` gives each query.
#[allow(clippy::too_many_arguments)]
pub fn rel_attention_rows_keys(ks: &KernelSet, qkv: &[f32], pos: &[f32], u: &[f32], vb: &[f32], t: usize, heads: usize, dk: usize, keys: Keys, i0: usize, rows: usize, out: &mut [f32]) {
    let d = heads * dk;
    let stride = 3 * d;
    let scale = 1.0 / (dk as f32).sqrt();
    let mut qu = vec![0.0f32; dk];
    let mut qv = vec![0.0f32; dk];
    let mut sc = vec![0.0f32; t];
    let mut acc = vec![0.0f32; dk];
    for r in 0..rows {
        let i = i0 + r;
        for h in 0..heads {
            let q = &qkv[i * stride + h * dk..i * stride + (h + 1) * dk];
            for e in 0..dk {
                qu[e] = q[e] + u[h * dk + e];
                qv[e] = q[e] + vb[h * dk + e];
            }
            let (lo, hi) = keys.range(i, t);
            let mut mx = f32::NEG_INFINITY;
            for j in lo..hi {
                let kb = j * stride + d + h * dk;
                let pb = (t - 1 - i + j) * d + h * dk;
                let s = ((ks.dot)(&qu, &qkv[kb..kb + dk]) + (ks.dot)(&qv, &pos[pb..pb + dk])) * scale;
                sc[j] = s;
                if s > mx {
                    mx = s;
                }
            }
            let total = (ks.exp_sum)(&mut sc[lo..hi], mx);
            acc.fill(0.0);
            for j in lo..hi {
                let vbase = j * stride + 2 * d + h * dk;
                (ks.axpy)(sc[j], &qkv[vbase..vbase + dk], &mut acc);
            }
            let inv = 1.0 / total;
            for e in 0..dk {
                out[r * d + h * dk + e] = acc[e] * inv;
            }
        }
    }
}

/// The keys query `i` sees: `[0, hi)`.
fn attention_hi(i: usize, t: usize, future: Option<usize>) -> usize {
    match future {
        Some(f) => (i + f + 1).min(t),
        None => t,
    }
}

/// Plain multi-head attention as block products, per head and block of
/// query rows (see `Ops::attention`): scores against the head's keys packed
/// as panels, the softmax numerators against its values packed as panels of
/// 16 features (the last zero-padded, so any head width works). Every score
/// is `q . k * scale` and every output `(sum_j e_j v_j) / sum_j e_j`, as
/// `attention_rows` computes them; the summation order is the block
/// kernel's.
#[allow(clippy::too_many_arguments)]
pub fn attention_blocks(ks: &KernelSet, par: &dyn Parallel, pack: &mut Vec<f32>, qkv: &[f32], t: usize, heads: usize, dk: usize, future: Option<usize>, out: &mut [f32]) {
    let d = heads * dk;
    let stride = 3 * d;
    let r = ks.block_rows;
    let bp = ks.block_panels;
    let group = PANEL * bp;
    let round = |n: usize| ((n + PANEL - 1) / PANEL + bp - 1) / bp * bp;
    let np_k = round(t);
    let np_v = round(dk);
    let dkp = np_v * PANEL;
    let per_head = np_k * dk * PANEL + np_v * t * PANEL;
    pack.resize(heads * per_head, 0.0);
    {
        let slots = Slots::new(&mut pack[..], &vec![per_head; heads]);
        par.run(heads, &|h| {
            let Some(hp) = slots.take(h) else { return };
            let (kp, vp) = hp.split_at_mut(np_k * dk * PANEL);
            pack_strided(&qkv[d + h * dk..], stride, t, dk, np_k, kp);
            // Value panels: panel q holds features 16q.. of every frame.
            for q in 0..np_v {
                let panel = &mut vp[q * t * PANEL..(q + 1) * t * PANEL];
                for j in 0..t {
                    for l in 0..PANEL {
                        let e = q * PANEL + l;
                        panel[j * PANEL + l] = if e < dk { qkv[j * stride + 2 * d + h * dk + e] } else { 0.0 };
                    }
                }
            }
        });
    }
    let pack: &[f32] = pack;
    let nqb = (t + r - 1) / r;
    let scale = 1.0 / (dk as f32).sqrt();
    let pieces = Slots::new(out, &vec![r * d; nqb]);
    let tile = r * group;
    par.run(heads * nqb, &|job| {
        let h = job / nqb;
        let qb = job % nqb;
        let i0 = qb * r;
        let rows = r.min(t - i0);
        let i1 = i0 + rows - 1;
        let hp = &pack[h * per_head..(h + 1) * per_head];
        let kp = &hp[..np_k * dk * PANEL];
        let vp = &hp[np_k * dk * PANEL..];
        let j_hi = attention_hi(i1, t, future);
        let pk1 = ((j_hi + group - 1) / group * bp).min(np_k);
        SCRATCH.with(|sc| {
            let mut sc = sc.borrow_mut();
            let [buf, xb] = &mut *sc;
            let sk = pk1 * PANEL;
            let nk = j_hi;
            xb.clear();
            xb.resize(dk * r + nk * r + nk + rows * dkp + bp * nk * PANEL, 0.0);
            let (xu, rest) = xb.split_at_mut(dk * r);
            let (xp, rest) = rest.split_at_mut(nk * r);
            let (e, rest) = rest.split_at_mut(nk);
            let (ov, vs) = rest.split_at_mut(rows * dkp);
            // Query block [dk][r] (zero past the last row).
            for j in 0..rows {
                let qrow = &qkv[(i0 + j) * stride + h * dk..(i0 + j) * stride + (h + 1) * dk];
                for c in 0..dk {
                    xu[c * r + j] = qrow[c];
                }
            }
            buf.clear();
            buf.resize(r * sk + tile, 0.0);
            let (s_k, y) = buf.split_at_mut(r * sk);
            for p in (0..pk1).step_by(bp) {
                y.fill(0.0);
                (ks.block_f32)(xu, &kp[p * dk * PANEL..(p + bp) * dk * PANEL], y);
                let c0 = p * PANEL;
                for j in 0..r {
                    s_k[j * sk + c0..j * sk + c0 + group].copy_from_slice(&y[j * group..(j + 1) * group]);
                }
            }
            // Softmax numerators per row over its keys, as [nk][r].
            let mut inv = [0.0f32; 16];
            xp.fill(0.0);
            for j in 0..rows {
                let hi = attention_hi(i0 + j, t, future);
                let ek = &mut e[..hi];
                let mut mx = f32::NEG_INFINITY;
                for (c, slot) in ek.iter_mut().enumerate() {
                    let v = s_k[j * sk + c] * scale;
                    *slot = v;
                    if v > mx {
                        mx = v;
                    }
                }
                let total = (ks.exp_sum)(ek, mx);
                inv[j] = 1.0 / total;
                for (c, &v) in ek.iter().enumerate() {
                    xp[c * r + j] = v;
                }
            }
            for q in (0..np_v).step_by(bp) {
                for b in 0..bp {
                    let src = &vp[(q + b) * t * PANEL..(q + b) * t * PANEL + nk * PANEL];
                    vs[b * nk * PANEL..(b + 1) * nk * PANEL].copy_from_slice(src);
                }
                y.fill(0.0);
                (ks.block_f32)(xp, &vs[..bp * nk * PANEL], y);
                for j in 0..rows {
                    let dst = &mut ov[j * dkp + q * PANEL..j * dkp + (q + bp) * PANEL];
                    let src = &y[j * group..(j + 1) * group];
                    for c in 0..group {
                        dst[c] = src[c] * inv[j];
                    }
                }
            }
            let mut piece = pieces.lock(qb);
            let Some(piece) = piece.as_mut() else { return };
            for j in 0..rows {
                piece[j * d + h * dk..j * d + (h + 1) * dk].copy_from_slice(&ov[j * dkp..j * dkp + dk]);
            }
        });
    });
}

/// Plain attention for query rows `i0 .. i0 + rows` (see Ops::attention).
#[allow(clippy::too_many_arguments)]
pub fn attention_rows(ks: &KernelSet, qkv: &[f32], t: usize, heads: usize, dk: usize, future: Option<usize>, i0: usize, rows: usize, out: &mut [f32]) {
    let d = heads * dk;
    let stride = 3 * d;
    let scale = 1.0 / (dk as f32).sqrt();
    let mut sc = vec![0.0f32; t];
    let mut acc = vec![0.0f32; dk];
    for r in 0..rows {
        let i = i0 + r;
        let hi = attention_hi(i, t, future);
        for h in 0..heads {
            let q = &qkv[i * stride + h * dk..i * stride + (h + 1) * dk];
            let mut mx = f32::NEG_INFINITY;
            for j in 0..hi {
                let kb = j * stride + d + h * dk;
                let s = (ks.dot)(q, &qkv[kb..kb + dk]) * scale;
                sc[j] = s;
                if s > mx {
                    mx = s;
                }
            }
            let total = (ks.exp_sum)(&mut sc[..hi], mx);
            acc.fill(0.0);
            for j in 0..hi {
                let vbase = j * stride + 2 * d + h * dk;
                (ks.axpy)(sc[j], &qkv[vbase..vbase + dk], &mut acc);
            }
            let inv = 1.0 / total;
            for e in 0..dk {
                out[r * d + h * dk + e] = acc[e] * inv;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::PORTABLE;
    use crate::par::Scoped;
    use crate::selftest::{rel_err, Rng};

    #[test]
    fn plain_attention_blocks_match_rows() {
        for &(heads, dk) in [(8usize, 24usize), (2, 64), (3, 16)].iter() {
            let d = heads * dk;
            for &t in [1usize, 2, 7, 13, 37, 70, 190].iter() {
                let mut rng = Rng::new(t as u64 + 3);
                let qkv = rng.fill(t * 3 * d, 1.0);
                let mut a = vec![0.0f32; t * d];
                let mut b = vec![0.0f32; t * d];
                for future in [None, Some(0usize), Some(7)] {
                    attention_rows(&PORTABLE, &qkv, t, heads, dk, future, 0, t, &mut a);
                    let mut pack = Vec::new();
                    attention_blocks(&PORTABLE, &Scoped(3), &mut pack, &qkv, t, heads, dk, future, &mut b);
                    let e = rel_err(&a, &b);
                    assert!(e < 1e-5, "t={} dk={} future={:?} rel err {}", t, dk, future, e);
                }
            }
        }
    }

    /// Every op writes its output where the output view starts and leaves
    /// the rest of the buffer alone (layer_norm once wrote from the
    /// buffer's start whatever the view's offset).
    #[test]
    fn outputs_land_at_the_view_offset() {
        use crate::ops::{Act, Ops, WeightSink};
        let par: std::sync::Arc<dyn Parallel> = std::sync::Arc::new(Scoped(3));
        let (rows, cols) = (5usize, 48usize);
        let mut rng = Rng::new(11);
        let mut loader = CpuLoader::new(par.clone());
        let gamma = loader.weight_f32(&rng.fill(cols, 1.0), 1, cols).unwrap();
        let beta = loader.weight_f32(&rng.fill(cols, 0.1), 1, cols).unwrap();
        let scale = loader.weight_f32(&rng.fill(cols, 1.0), 1, cols).unwrap();
        let shift = loader.weight_f32(&rng.fill(cols, 0.1), 1, cols).unwrap();
        let dw = loader.weight_f32(&rng.fill(cols * 3, 0.5), cols, 3).unwrap();
        let (heads, dk) = (2usize, 8usize);
        let d = heads * dk;
        let u = loader.weight_f32(&rng.fill(d, 0.1), 1, d).unwrap();
        let v = loader.weight_f32(&rng.fill(d, 0.1), 1, d).unwrap();
        let mut ops = CpuOps::new(loader.finish(), &PORTABLE, par);
        let x = rng.fill(rows * 3 * cols, 1.0);
        let pos = rng.fill((2 * rows - 1) * d, 1.0);
        let a = ops.arena_create();
        let xi = ops.buffer(a, x.len()).unwrap();
        let pi = ops.buffer(a, pos.len()).unwrap();
        ops.write(xi, &x).unwrap();
        ops.write(pi, &pos).unwrap();
        let pad = 7usize;
        type Op<'a> = Box<dyn Fn(&mut CpuOps, Buf) + 'a>;
        let cases: Vec<(&str, usize, Op)> = vec![
            ("layer_norm", rows * cols, Box::new(|o: &mut CpuOps, r: Buf| o.layer_norm(xi, r, rows, cols, &gamma, &beta, 1e-5))),
            ("glu", rows * cols, Box::new(|o: &mut CpuOps, r: Buf| o.glu(xi, r, rows, cols))),
            ("dwconv1d_bn_silu", rows * cols, Box::new(|o: &mut CpuOps, r: Buf| o.dwconv1d_bn_silu(xi, r, rows, cols, &dw, &scale, &shift))),
            ("attention", rows * d, Box::new(|o: &mut CpuOps, r: Buf| o.attention(xi, r, rows, heads, dk, None))),
            ("rel_attention", rows * d, Box::new(|o: &mut CpuOps, r: Buf| o.rel_attention(xi, pi, &u, &v, r, rows, heads, dk, 0))),
            ("activate", rows * cols, Box::new(|o: &mut CpuOps, r: Buf| o.activate(xi, r, rows * cols, Act::Silu))),
        ];
        for (name, n, op) in cases {
            let at0 = ops.buffer(a, n).unwrap();
            let big = ops.buffer(a, n + 2 * pad).unwrap();
            let fill = vec![-3.5f32; n + 2 * pad];
            ops.write(big, &fill).unwrap();
            op(&mut ops, at0);
            op(&mut ops, big.view(pad));
            let mut want = vec![0.0f32; n];
            let mut got = vec![0.0f32; n + 2 * pad];
            ops.read(at0, &mut want).unwrap();
            ops.read(big, &mut got).unwrap();
            assert!(got[..pad].iter().chain(&got[pad + n..]).all(|&v| v == -3.5), "{}: wrote outside the view", name);
            assert_eq!(&got[pad..pad + n], &want[..], "{}: output not at the view's offset", name);
        }
        ops.arena_free(a);
    }

    #[test]
    fn attention_blocks_match_rows() {
        let (heads, dk) = (4usize, 32usize);
        let d = heads * dk;
        for &t in [1usize, 2, 7, 13, 37, 70].iter() {
            let mut rng = Rng::new(t as u64);
            let qkv = rng.fill(t * 3 * d, 1.0);
            let pos = rng.fill((2 * t - 1) * d, 1.0);
            let u = rng.fill(d, 0.1);
            let v = rng.fill(d, 0.1);
            let mut a = vec![0.0f32; t * d];
            let mut b = vec![0.0f32; t * d];
            for &w in [0usize, 1, 5, 20].iter() {
                rel_attention_rows(&PORTABLE, &qkv, &pos, &u, &v, t, heads, dk, w, 0, t, &mut a);
                let mut pack = Vec::new();
                rel_attention_blocks(&PORTABLE, &Scoped(3), &mut pack, &qkv, &pos, &u, &v, t, heads, dk, w, &mut b);
                let e = rel_err(&a, &b);
                assert!(e < 1e-5, "t={} window={} rel err {}", t, w, e);
            }
        }
    }
}
