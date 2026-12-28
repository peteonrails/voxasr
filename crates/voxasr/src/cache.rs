//! Read-only `mmap` cache for packed CPU weight panels.
//!
//! Packing GGUF/ggml weights into 64-byte-aligned SIMD panels takes ~70-90 ms
//! on a 450M-parameter model. This cache saves the packed [`CpuWeights`]
//! arenas to disk once (atomically via temp file + `rename`) and reloads them
//! on subsequent runs via a strictly lazy `PROT_READ | MAP_PRIVATE` mapping,
//! cutting cold CPU load time to a few milliseconds with zero copies.
//!
//! File format (`VXPC0001`, little-endian header, native-endian arena data):
//! - 192-byte header (3 cache lines), validated by magic, version, endianness,
//!   panel layout signature, canonical source path hash, source size + mtime,
//!   exact total file size, 64-byte section alignment, and an FNV-1a checksum
//!   over the header and descriptor table.
//! - Descriptor table (`n_mats * 32` bytes), padded to 64 bytes.
//! - `f32s` arena (64-byte aligned, includes `Rows` and `F32` panels), padded to 64 bytes.
//! - `f16s` arena (64-byte aligned), padded to 64 bytes.
//! - `q8s` arena (64-byte aligned, includes `Q8`, `Q4K`, `Q5K`, `Q6K` panels), padded to 64 bytes.
//!
//! Environment variables:
//! - `VOXASR_NO_PANEL_CACHE=1`: disable both reading and writing the cache.
//! - `VOXASR_CACHE_DIR`: override the cache directory (else
//!   `$XDG_CACHE_HOME/voxasr/panels`, else `$HOME/.cache/voxasr/panels`).

use crate::source::MmapInner;
use std::io::{BufWriter, Write};
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use voxasr_core::cpu::{ArenaBacking, CpuWeights, CACHE_MAT_RECORD_BYTES, PANEL_CACHE_LAYOUT_SIG};

const MAGIC: [u8; 8] = *b"VXPC0001";
const PANEL_CACHE_VERSION: u32 = 1;
const HEADER_BYTES: usize = 192;
const SECTION_ALIGN: u64 = 64;
const ZEROS_64: [u8; 64] = [0u8; 64];

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

#[inline]
fn native_flags() -> u32 {
    if cfg!(target_endian = "big") {
        1
    } else {
        0
    }
}

#[inline]
fn align_up_u64(v: u64, align: u64) -> Option<u64> {
    v.checked_add(align - 1).map(|x| x / align * align)
}

fn fnv1a_step(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Two independent 64-bit hashes of `bytes` for 128-bit path keying.
fn hash128(bytes: &[u8]) -> (u64, u64) {
    let h1 = fnv1a_step(0xcbf2_9ce4_8422_2325, bytes);
    let mut h2 = 0x9e37_79b9_7f4a_7c15u64;
    for &b in bytes {
        h2 ^= b as u64;
        h2 = h2.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        h2 ^= h2 >> 31;
    }
    (h1, h2)
}

#[derive(Clone, Copy, Debug)]
struct SourceStamp {
    path_hash_lo: u64,
    path_hash_hi: u64,
    src_len: u64,
    mtime_secs: i64,
    mtime_nanos: u32,
}

impl SourceStamp {
    fn from_path(path: &str) -> Option<SourceStamp> {
        let meta = std::fs::metadata(path).ok()?;
        let canon = std::fs::canonicalize(path).unwrap_or_else(|_| PathBuf::from(path));
        let (path_hash_lo, path_hash_hi) = hash128(canon.to_string_lossy().as_bytes());
        let mtime_secs = meta.mtime();
        let mtime_nanos = u32::try_from(meta.mtime_nsec()).unwrap_or(0);
        Some(SourceStamp {
            path_hash_lo,
            path_hash_hi,
            src_len: meta.len(),
            mtime_secs,
            mtime_nanos,
        })
    }

    fn filename(&self) -> String {
        format!("{:016x}{:016x}.vxpc", self.path_hash_lo, self.path_hash_hi)
    }
}

/// Resolve the panel cache directory, or `None` if caching is disabled or no
/// cache location is available.
pub(crate) fn cache_dir() -> Option<PathBuf> {
    if std::env::var("VOXASR_NO_PANEL_CACHE").ok().as_deref() == Some("1") {
        return None;
    }
    if let Ok(d) = std::env::var("VOXASR_CACHE_DIR") {
        if !d.is_empty() {
            return Some(PathBuf::from(d));
        }
    }
    if let Ok(xdg) = std::env::var("XDG_CACHE_HOME") {
        if !xdg.is_empty() {
            return Some(PathBuf::from(xdg).join("voxasr").join("panels"));
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        if !home.is_empty() {
            return Some(PathBuf::from(home).join(".cache").join("voxasr").join("panels"));
        }
    }
    None
}

/// A read-only typed slice view into a shared `MmapInner` region.
///
/// Soundness invariants enforced by [`MmapTypedSlice::new`]:
/// - `T` is restricted to `u8`, `u16`, `f32` (all bit patterns valid, no padding).
/// - `byte_off` and `(mapping.as_ptr() + byte_off)` are 64-byte aligned
///   (satisfying both Rust's `align_of::<T>()` and AVX-512 cache-line alignment).
/// - `byte_off + elem_len * size_of::<T>() <= mapping.len()`.
/// - `_mapping` keeps the read-only `MAP_PRIVATE` mapping alive for the slice's lifetime.
struct MmapTypedSlice<T> {
    _mapping: Arc<MmapInner>,
    ptr: *const T,
    elem_len: usize,
}

unsafe impl<T: Send + Sync> Send for MmapTypedSlice<T> {}
unsafe impl<T: Send + Sync> Sync for MmapTypedSlice<T> {}

impl<T: Copy + Send + Sync + 'static> MmapTypedSlice<T> {
    fn new(mapping: Arc<MmapInner>, byte_off: u64, elem_len: u64) -> Result<MmapTypedSlice<T>, String> {
        let off = usize::try_from(byte_off).map_err(|_| String::from("panel cache: offset overflow"))?;
        let len = usize::try_from(elem_len).map_err(|_| String::from("panel cache: length overflow"))?;
        if off % 64 != 0 {
            return Err(String::from("panel cache: section not 64-byte aligned"));
        }
        let byte_len = len.checked_mul(std::mem::size_of::<T>()).ok_or_else(|| String::from("panel cache: byte length overflow"))?;
        let end = off.checked_add(byte_len).ok_or_else(|| String::from("panel cache: range overflow"))?;
        if end > mapping.len() {
            return Err(String::from("panel cache: section past end of file"));
        }
        if len == 0 {
            return Ok(MmapTypedSlice {
                _mapping: mapping,
                ptr: std::ptr::NonNull::<T>::dangling().as_ptr(),
                elem_len: 0,
            });
        }
        let raw = unsafe { mapping.as_ptr().add(off) };
        if (raw as usize) % 64 != 0 {
            return Err(String::from("panel cache: mapped pointer not 64-byte aligned"));
        }
        Ok(MmapTypedSlice {
            _mapping: mapping,
            ptr: raw as *const T,
            elem_len: len,
        })
    }
}

impl ArenaBacking<u8> for MmapTypedSlice<u8> {
    #[inline]
    fn as_slice(&self) -> &[u8] {
        if self.elem_len == 0 {
            return &[];
        }
        unsafe { std::slice::from_raw_parts(self.ptr, self.elem_len) }
    }
}

impl ArenaBacking<u16> for MmapTypedSlice<u16> {
    #[inline]
    fn as_slice(&self) -> &[u16] {
        if self.elem_len == 0 {
            return &[];
        }
        unsafe { std::slice::from_raw_parts(self.ptr, self.elem_len) }
    }
}

impl ArenaBacking<f32> for MmapTypedSlice<f32> {
    #[inline]
    fn as_slice(&self) -> &[f32] {
        if self.elem_len == 0 {
            return &[];
        }
        unsafe { std::slice::from_raw_parts(self.ptr, self.elem_len) }
    }
}

#[derive(Clone, Copy)]
struct Header {
    version: u32,
    flags: u32,
    layout_sig: u64,
    src_len: u64,
    mtime_secs: i64,
    mtime_nanos: u32,
    n_mats: u32,
    model_id: u64,
    path_hash_lo: u64,
    path_hash_hi: u64,
    table_off: u64,
    table_bytes: u64,
    f32_off: u64,
    f32_elems: u64,
    f16_off: u64,
    f16_elems: u64,
    q8_off: u64,
    q8_bytes: u64,
    total_file_bytes: u64,
    checksum: u64,
}

impl Header {
    fn encode(&self, table: &[u8]) -> [u8; HEADER_BYTES] {
        let mut h = [0u8; HEADER_BYTES];
        h[0..8].copy_from_slice(&MAGIC);
        h[8..12].copy_from_slice(&self.version.to_le_bytes());
        h[12..16].copy_from_slice(&self.flags.to_le_bytes());
        h[16..24].copy_from_slice(&self.layout_sig.to_le_bytes());
        h[24..32].copy_from_slice(&self.src_len.to_le_bytes());
        h[32..40].copy_from_slice(&self.mtime_secs.to_le_bytes());
        h[40..44].copy_from_slice(&self.mtime_nanos.to_le_bytes());
        h[44..48].copy_from_slice(&self.n_mats.to_le_bytes());
        h[48..56].copy_from_slice(&self.model_id.to_le_bytes());
        h[56..64].copy_from_slice(&self.path_hash_lo.to_le_bytes());
        h[64..72].copy_from_slice(&self.path_hash_hi.to_le_bytes());
        h[72..80].copy_from_slice(&self.table_off.to_le_bytes());
        h[80..88].copy_from_slice(&self.table_bytes.to_le_bytes());
        h[88..96].copy_from_slice(&self.f32_off.to_le_bytes());
        h[96..104].copy_from_slice(&self.f32_elems.to_le_bytes());
        h[104..112].copy_from_slice(&self.f16_off.to_le_bytes());
        h[112..120].copy_from_slice(&self.f16_elems.to_le_bytes());
        h[120..128].copy_from_slice(&self.q8_off.to_le_bytes());
        h[128..136].copy_from_slice(&self.q8_bytes.to_le_bytes());
        h[136..144].copy_from_slice(&self.total_file_bytes.to_le_bytes());
        // Bytes 144..184 reserved zero.
        let mut csum = fnv1a_step(0xcbf2_9ce4_8422_2325, &h[0..184]);
        csum = fnv1a_step(csum, table);
        h[184..192].copy_from_slice(&csum.to_le_bytes());
        h
    }

    fn decode(b: &[u8]) -> Option<Header> {
        if b.len() < HEADER_BYTES || b[0..8] != MAGIC {
            return None;
        }
        let u32_at = |o: usize| u32::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3]]);
        let u64_at = |o: usize| u64::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3], b[o + 4], b[o + 5], b[o + 6], b[o + 7]]);
        let i64_at = |o: usize| i64::from_le_bytes([b[o], b[o + 1], b[o + 2], b[o + 3], b[o + 4], b[o + 5], b[o + 6], b[o + 7]]);
        Some(Header {
            version: u32_at(8),
            flags: u32_at(12),
            layout_sig: u64_at(16),
            src_len: u64_at(24),
            mtime_secs: i64_at(32),
            mtime_nanos: u32_at(40),
            n_mats: u32_at(44),
            model_id: u64_at(48),
            path_hash_lo: u64_at(56),
            path_hash_hi: u64_at(64),
            table_off: u64_at(72),
            table_bytes: u64_at(80),
            f32_off: u64_at(88),
            f32_elems: u64_at(96),
            f16_off: u64_at(104),
            f16_elems: u64_at(112),
            q8_off: u64_at(120),
            q8_bytes: u64_at(128),
            total_file_bytes: u64_at(136),
            checksum: u64_at(184),
        })
    }
}

/// Attempt to load cached packed [`CpuWeights`] (and cached `model_id`) for `model_path`
/// from the configured panel cache directory. Returns `None` on any miss, mismatch,
/// corruption, or I/O error.
pub(crate) fn load_cached(model_path: &str) -> Option<(Arc<CpuWeights>, u64)> {
    let dir = cache_dir()?;
    load_cached_in(model_path, &dir)
}

pub(crate) fn load_cached_in(model_path: &str, dir: &Path) -> Option<(Arc<CpuWeights>, u64)> {
    let stamp = SourceStamp::from_path(model_path)?;
    let path = dir.join(stamp.filename());
    let path_str = path.to_str()?;
    let mapping = Arc::new(MmapInner::open(path_str).ok()?);
    let data = mapping.as_slice();
    let hdr = Header::decode(data)?;

    if hdr.version != PANEL_CACHE_VERSION
        || hdr.flags != native_flags()
        || hdr.layout_sig != PANEL_CACHE_LAYOUT_SIG
        || hdr.src_len != stamp.src_len
        || hdr.mtime_secs != stamp.mtime_secs
        || hdr.mtime_nanos != stamp.mtime_nanos
        || hdr.path_hash_lo != stamp.path_hash_lo
        || hdr.path_hash_hi != stamp.path_hash_hi
        || hdr.total_file_bytes != data.len() as u64
    {
        return None;
    }

    if hdr.table_off != HEADER_BYTES as u64
        || hdr.table_bytes != (hdr.n_mats as u64).checked_mul(CACHE_MAT_RECORD_BYTES as u64)?
        || hdr.f32_off % SECTION_ALIGN != 0
        || hdr.f16_off % SECTION_ALIGN != 0
        || hdr.q8_off % SECTION_ALIGN != 0
    {
        return None;
    }

    let table_end = hdr.table_off.checked_add(hdr.table_bytes)?;
    let f32_end = hdr.f32_off.checked_add(hdr.f32_elems.checked_mul(4)?)?;
    let f16_end = hdr.f16_off.checked_add(hdr.f16_elems.checked_mul(2)?)?;
    let q8_end = hdr.q8_off.checked_add(hdr.q8_bytes)?;
    if table_end > hdr.f32_off || f32_end > hdr.f16_off || f16_end > hdr.q8_off || q8_end > hdr.total_file_bytes {
        return None;
    }

    let table_start = usize::try_from(hdr.table_off).ok()?;
    let table_len = usize::try_from(hdr.table_bytes).ok()?;
    let table = data.get(table_start..table_start.checked_add(table_len)?)?;

    let mut csum = fnv1a_step(0xcbf2_9ce4_8422_2325, &data[0..184]);
    csum = fnv1a_step(csum, table);
    if csum != hdr.checksum {
        return None;
    }

    let f32s = Arc::new(MmapTypedSlice::<f32>::new(mapping.clone(), hdr.f32_off, hdr.f32_elems).ok()?);
    let f16s = Arc::new(MmapTypedSlice::<u16>::new(mapping.clone(), hdr.f16_off, hdr.f16_elems).ok()?);
    let q8s = Arc::new(MmapTypedSlice::<u8>::new(mapping.clone(), hdr.q8_off, hdr.q8_bytes).ok()?);

    let weights = CpuWeights::from_cache(table, f32s, f16s, q8s).ok()?;
    Some((weights, hdr.model_id))
}

/// Atomically save packed [`CpuWeights`] for `model_path` into the configured
/// panel cache directory. Silently ignores all errors (e.g. read-only FS,
/// permissions, disk full) so inference never fails due to caching.
pub(crate) fn save_cached(model_path: &str, weights: &CpuWeights, model_id: u64) {
    if let Some(dir) = cache_dir() {
        let _ = save_cached_in(model_path, &dir, weights, model_id);
    }
}

pub(crate) fn save_cached_in(model_path: &str, dir: &Path, weights: &CpuWeights, model_id: u64) -> Result<PathBuf, String> {
    let stamp = SourceStamp::from_path(model_path).ok_or_else(|| String::from("panel cache: cannot stat model"))?;
    std::fs::create_dir_all(dir).map_err(|e| format!("panel cache: mkdir: {}", e))?;

    let layout = weights.cache_layout();
    let n_mats = u32::try_from(layout.n_mats).map_err(|_| String::from("panel cache: too many mats"))?;
    let table_off = HEADER_BYTES as u64;
    let table_bytes = layout.table.len() as u64;
    let f32_off = align_up_u64(table_off.checked_add(table_bytes).ok_or("overflow")?, SECTION_ALIGN).ok_or("overflow")?;
    let f32_bytes = (layout.f32_len as u64).checked_mul(4).ok_or("overflow")?;
    let f16_off = align_up_u64(f32_off.checked_add(f32_bytes).ok_or("overflow")?, SECTION_ALIGN).ok_or("overflow")?;
    let f16_bytes = (layout.f16_len as u64).checked_mul(2).ok_or("overflow")?;
    let q8_off = align_up_u64(f16_off.checked_add(f16_bytes).ok_or("overflow")?, SECTION_ALIGN).ok_or("overflow")?;
    let q8_bytes = layout.q8_len as u64;
    let total_file_bytes = align_up_u64(q8_off.checked_add(q8_bytes).ok_or("overflow")?, SECTION_ALIGN).ok_or("overflow")?;

    let hdr = Header {
        version: PANEL_CACHE_VERSION,
        flags: native_flags(),
        layout_sig: PANEL_CACHE_LAYOUT_SIG,
        src_len: stamp.src_len,
        mtime_secs: stamp.mtime_secs,
        mtime_nanos: stamp.mtime_nanos,
        n_mats,
        model_id,
        path_hash_lo: stamp.path_hash_lo,
        path_hash_hi: stamp.path_hash_hi,
        table_off,
        table_bytes,
        f32_off,
        f32_elems: layout.f32_len as u64,
        f16_off,
        f16_elems: layout.f16_len as u64,
        q8_off,
        q8_bytes,
        total_file_bytes,
        checksum: 0,
    };
    let hdr_bytes = hdr.encode(&layout.table);

    let final_path = dir.join(stamp.filename());
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_name = format!(".{}.tmp.{}.{}", stamp.filename(), std::process::id(), seq);
    let tmp_path = dir.join(tmp_name);

    let write_res = (|| -> std::io::Result<()> {
        let file = std::fs::OpenOptions::new().write(true).create_new(true).open(&tmp_path)?;
        let mut w = BufWriter::with_capacity(1 << 20, file);
        let pad_to = |w: &mut BufWriter<std::fs::File>, cur: u64, target: u64| -> std::io::Result<()> {
            let pad = (target - cur) as usize;
            if pad > 0 {
                w.write_all(&ZEROS_64[..pad])?;
            }
            Ok(())
        };
        w.write_all(&hdr_bytes)?;
        w.write_all(&layout.table)?;
        pad_to(&mut w, table_off + table_bytes, f32_off)?;
        weights.write_f32_arena(&mut w)?;
        pad_to(&mut w, f32_off + f32_bytes, f16_off)?;
        weights.write_f16_arena(&mut w)?;
        pad_to(&mut w, f16_off + f16_bytes, q8_off)?;
        weights.write_q8_arena(&mut w)?;
        pad_to(&mut w, q8_off + q8_bytes, total_file_bytes)?;
        w.flush()?;
        Ok(())
    })();

    if let Err(e) = write_res {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(format!("panel cache: write: {}", e));
    }

    if let Err(e) = std::fs::rename(&tmp_path, &final_path) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(format!("panel cache: rename: {}", e));
    }
    Ok(final_path)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;
    use voxasr_core::cpu::{CpuCacheReplay, CpuLoader, CpuOps};
    use voxasr_core::ops::{DType, WeightSink};
    use voxasr_core::par::Serial;
    use voxasr_core::selftest;

    static ENV_LOCK: Mutex<()> = Mutex::new(());

    struct TempDir(PathBuf);
    impl TempDir {
        fn new(tag: &str) -> TempDir {
            let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
            let p = std::env::temp_dir().join(format!("voxasr_cache_test_{}_{}_{}", tag, std::process::id(), seq));
            std::fs::create_dir_all(&p).unwrap();
            TempDir(p)
        }
    }
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn build_sample_weights() -> (Arc<CpuWeights>, selftest::TestWeights) {
        let par: Arc<dyn voxasr_core::par::Parallel> = Arc::new(Serial);
        let mut loader = CpuLoader::new(par);
        let tw = selftest::build_weights(&mut loader, true).unwrap();
        (loader.finish(), tw)
    }

    #[test]
    fn round_trip_miss_write_hit_and_exact_parity() {
        let tmp = TempDir::new("roundtrip");
        let model_file = tmp.0.join("fake.gguf");
        std::fs::write(&model_file, b"GGUF_FAKE_MODEL_CONTENT_12345").unwrap();
        let cache_dir = tmp.0.join("panels");
        let model_str = model_file.to_str().unwrap();

        // 1. Cache miss initially.
        assert!(load_cached_in(model_str, &cache_dir).is_none());

        // 2. Build weights, run selftest reference, and save to cache.
        let (orig_weights, orig_tw) = build_sample_weights();
        let par: Arc<dyn voxasr_core::par::Parallel> = Arc::new(Serial);
        let ks = crate::pick_kernels(crate::KernelChoice::Auto).unwrap();
        let mut orig_ops = CpuOps::new(orig_weights.clone(), ks, par.clone());
        let orig_out = selftest::run(&mut orig_ops, &orig_tw).unwrap();

        let saved_path = save_cached_in(model_str, &cache_dir, &orig_weights, 0x1234_5678_9abc_def0).unwrap();
        assert!(saved_path.exists());

        // 3. Cache hit loads zero-copy CpuWeights with identical model_id.
        let (cached_weights, cached_id) = load_cached_in(model_str, &cache_dir).expect("expected cache hit");
        assert_eq!(cached_id, 0x1234_5678_9abc_def0);
        assert_eq!(cached_weights.bytes(), orig_weights.bytes());

        // 4. Replay through selftest::build_weights using CpuCacheReplay.
        let mut replay = CpuCacheReplay::new(cached_weights);
        let replay_tw = selftest::build_weights(&mut replay, true).unwrap();
        let replay_weights = replay.finish().unwrap();

        // 5. Run selftest on cached mmap weights: bit-exact parity!
        let mut cached_ops = CpuOps::new(replay_weights, ks, par);
        let cached_out = selftest::run(&mut cached_ops, &replay_tw).unwrap();
        assert_eq!(orig_out.len(), cached_out.len());
        for ((n1, v1, _), (n2, v2, _)) in orig_out.iter().zip(cached_out.iter()) {
            assert_eq!(n1, n2);
            assert_eq!(v1.len(), v2.len());
            for (i, (a, b)) in v1.iter().zip(v2.iter()).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "mismatch in {} at {}: {} vs {}", n1, i, a, b);
            }
        }
    }

    #[test]
    fn stale_mtime_and_size_invalidation() {
        let tmp = TempDir::new("stale");
        let model_file = tmp.0.join("model.gguf");
        std::fs::write(&model_file, b"version_one_model_bytes").unwrap();
        let cache_dir = tmp.0.join("panels");
        let model_str = model_file.to_str().unwrap();

        let (weights, _) = build_sample_weights();
        save_cached_in(model_str, &cache_dir, &weights, 42).unwrap();
        assert!(load_cached_in(model_str, &cache_dir).is_some());

        // Change content (same length) and bump mtime by 2 seconds via utimens/sleep-free rewrite.
        std::thread::sleep(std::time::Duration::from_millis(20));
        std::fs::write(&model_file, b"version_two_model_bytes").unwrap();
        assert!(load_cached_in(model_str, &cache_dir).is_none(), "mtime change must invalidate cache");

        // Re-save and verify size change also invalidates.
        save_cached_in(model_str, &cache_dir, &weights, 43).unwrap();
        assert!(load_cached_in(model_str, &cache_dir).is_some());
        std::fs::write(&model_file, b"version_three_longer_model_bytes").unwrap();
        assert!(load_cached_in(model_str, &cache_dir).is_none(), "size change must invalidate cache");
    }

    #[test]
    fn truncated_and_corrupt_cache_rejected() {
        let tmp = TempDir::new("corrupt");
        let model_file = tmp.0.join("model.gguf");
        std::fs::write(&model_file, b"model_bytes_for_corrupt_test").unwrap();
        let cache_dir = tmp.0.join("panels");
        let model_str = model_file.to_str().unwrap();

        let (weights, _) = build_sample_weights();
        let cache_path = save_cached_in(model_str, &cache_dir, &weights, 99).unwrap();
        let orig_bytes = std::fs::read(&cache_path).unwrap();
        assert!(load_cached_in(model_str, &cache_dir).is_some());

        // 1. Truncate by 1 byte -> rejected.
        std::fs::write(&cache_path, &orig_bytes[..orig_bytes.len() - 1]).unwrap();
        assert!(load_cached_in(model_str, &cache_dir).is_none());

        // 2. Truncate to half header -> rejected.
        std::fs::write(&cache_path, &orig_bytes[..64]).unwrap();
        assert!(load_cached_in(model_str, &cache_dir).is_none());

        // 3. Corrupt magic -> rejected.
        let mut bad = orig_bytes.clone();
        bad[0] ^= 0xff;
        std::fs::write(&cache_path, &bad).unwrap();
        assert!(load_cached_in(model_str, &cache_dir).is_none());

        // 4. Corrupt descriptor table byte -> checksum catches it -> rejected.
        let mut bad_tbl = orig_bytes.clone();
        bad_tbl[HEADER_BYTES] ^= 0x01;
        std::fs::write(&cache_path, &bad_tbl).unwrap();
        assert!(load_cached_in(model_str, &cache_dir).is_none());

        // 5. Append trailing garbage -> exact file size check catches it -> rejected.
        let mut trailing = orig_bytes.clone();
        trailing.push(0);
        std::fs::write(&cache_path, &trailing).unwrap();
        assert!(load_cached_in(model_str, &cache_dir).is_none());

        // 6. Restore original -> valid again.
        std::fs::write(&cache_path, &orig_bytes).unwrap();
        assert!(load_cached_in(model_str, &cache_dir).is_some());
    }

    #[test]
    fn env_opt_out_and_custom_dir() {
        let _g = ENV_LOCK.lock().unwrap();
        let prev_no = std::env::var("VOXASR_NO_PANEL_CACHE").ok();
        let prev_dir = std::env::var("VOXASR_CACHE_DIR").ok();

        let tmp = TempDir::new("env");
        std::env::set_var("VOXASR_CACHE_DIR", &tmp.0);
        std::env::remove_var("VOXASR_NO_PANEL_CACHE");
        assert_eq!(cache_dir(), Some(tmp.0.clone()));

        std::env::set_var("VOXASR_NO_PANEL_CACHE", "1");
        assert_eq!(cache_dir(), None);

        // Restore env.
        match prev_no {
            Some(v) => std::env::set_var("VOXASR_NO_PANEL_CACHE", v),
            None => std::env::remove_var("VOXASR_NO_PANEL_CACHE"),
        }
        match prev_dir {
            Some(v) => std::env::set_var("VOXASR_CACHE_DIR", v),
            None => std::env::remove_var("VOXASR_CACHE_DIR"),
        }
    }

    #[test]
    fn replay_mismatch_fails_cleanly() {
        let par: Arc<dyn voxasr_core::par::Parallel> = Arc::new(Serial);
        let mut loader = CpuLoader::new(par);
        loader.weight_f32(&[1.0, 2.0, 3.0, 4.0], 2, 2).unwrap();
        let weights = loader.finish();

        // Asking for wrong shape fails cleanly.
        let mut replay = CpuCacheReplay::new(weights.clone());
        assert!(replay.take_cached(3, 3, DType::F32).is_none());
        assert!(replay.weight_f32(&[0.0; 9], 3, 3).is_err());

        // Consuming fewer weights than stored fails finish().
        let replay2 = CpuCacheReplay::new(weights);
        assert!(replay2.finish().is_err());
    }

    #[test]
    fn unwritable_cache_dir_degrades_silently() {
        let tmp = TempDir::new("unwritable");
        let model_file = tmp.0.join("model.gguf");
        std::fs::write(&model_file, b"model_bytes_unwritable_test").unwrap();
        // Use an existing regular file as the "directory" so create_dir_all fails on any UID (even root).
        let not_a_dir = tmp.0.join("blocker");
        std::fs::write(&not_a_dir, b"x").unwrap();

        let (weights, _) = build_sample_weights();
        let model_str = model_file.to_str().unwrap();
        assert!(save_cached_in(model_str, &not_a_dir, &weights, 7).is_err());
        assert!(load_cached_in(model_str, &not_a_dir).is_none());
    }

    #[test]
    fn nemotron3_diar_mmap_cache_roundtrip() {
        use voxasr_core::gguf::{self, MemSource};
        use voxasr_core::mel::Frontend;
        use voxasr_core::nemotron3_diar::{self, Config, Stream};

        // Build a minimal BF16 + F16 + F32 nemotron3_diar GGUF on disk.
        let tmp = TempDir::new("n3d-cache");
        let model_file = tmp.0.join("n3d.gguf");
        let cache_dir = tmp.0.join("panels");
        let n_mels = 16usize;
        let sub = 8usize;
        let up = 8usize;
        let n_spk = 8usize;
        let n_fft = 64usize;
        let win_len = 48usize;
        let hop = 160usize;
        let n_bins = n_fft / 2 + 1;
        let (d, heads, d_ff, hd, fin) = (32usize, 4usize, 64usize, 16usize, n_mels * sub);

        struct B {
            kvs: Vec<(String, u32, Vec<u8>)>,
            tensors: Vec<(String, Vec<u64>, u32, Vec<u8>)>,
        }
        impl B {
            fn kv_str(&mut self, k: &str, v: &str) {
                let mut b = Vec::new();
                b.extend_from_slice(&(v.len() as u64).to_le_bytes());
                b.extend_from_slice(v.as_bytes());
                self.kvs.push((k.to_string(), 8, b));
            }
            fn kv_u32(&mut self, k: &str, v: u32) {
                self.kvs.push((k.to_string(), 4, v.to_le_bytes().to_vec()));
            }
            fn kv_f32(&mut self, k: &str, v: f32) {
                self.kvs.push((k.to_string(), 6, v.to_le_bytes().to_vec()));
            }
            fn add_f32(&mut self, name: &str, dims: &[u64], data: &[f32]) {
                let raw: Vec<u8> = data.iter().flat_map(|x| x.to_le_bytes()).collect();
                self.tensors.push((name.to_string(), dims.to_vec(), gguf::TYPE_F32, raw));
            }
            fn add_bf16(&mut self, name: &str, dims: &[u64], data: &[f32]) {
                let raw: Vec<u8> = data.iter().flat_map(|x| ((x.to_bits() >> 16) as u16).to_le_bytes()).collect();
                self.tensors.push((name.to_string(), dims.to_vec(), gguf::TYPE_BF16, raw));
            }
        }
        let mut b = B { kvs: Vec::new(), tensors: Vec::new() };
        let det = |seed: u32, n: usize, scale: f32| -> Vec<f32> {
            let mut s = seed | 1;
            (0..n)
                .map(|_| {
                    s = s.wrapping_mul(1664525).wrapping_add(1013904223);
                    (((s >> 8) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0) * scale
                })
                .collect()
        };
        b.kv_str("general.architecture", "nemotron3_diar");
        b.kv_u32("stt.nemotron3_diar.max_speakers", n_spk as u32);
        b.kv_u32("stt.nemotron3_diar.frame_hop", (hop * sub) as u32);
        b.kv_u32("stt.nemotron3_diar.output_hop", hop as u32);
        b.kv_u32("stt.nemotron3_diar.upsample_factor", up as u32);
        b.kv_u32("stt.nemotron3_diar.encoder.n_layers", 1);
        b.kv_u32("stt.nemotron3_diar.encoder.d_model", d as u32);
        b.kv_u32("stt.nemotron3_diar.encoder.n_heads", heads as u32);
        b.kv_u32("stt.nemotron3_diar.encoder.d_ff", d_ff as u32);
        b.kv_u32("stt.nemotron3_diar.encoder.feat_in", n_mels as u32);
        b.kv_u32("stt.nemotron3_diar.encoder.subsampling_factor", sub as u32);
        b.kv_str("stt.nemotron3_diar.encoder.subsampling", "feature_stacking");
        b.kv_f32("stt.nemotron3_diar.encoder.rope_base", 10000.0);
        b.kv_f32("stt.nemotron3_diar.encoder.rotary_fraction", 1.0);
        b.kv_f32("stt.nemotron3_diar.encoder.layer_norm_eps", 1e-5);
        b.kv_str("stt.nemotron3_diar.encoder.activation", "gelu");
        b.kv_u32("stt.nemotron3_diar.head.d_model", hd as u32);
        b.kv_u32("stt.nemotron3_diar.aosc.spkcache_sil_frames_per_spk", 1);
        b.kv_f32("stt.nemotron3_diar.aosc.pred_score_threshold", 0.25);
        b.kv_f32("stt.nemotron3_diar.aosc.scores_boost_latest", 0.05);
        b.kv_f32("stt.nemotron3_diar.aosc.sil_threshold", 0.2);
        b.kv_f32("stt.nemotron3_diar.aosc.strong_boost_rate", 0.75);
        b.kv_f32("stt.nemotron3_diar.aosc.weak_boost_rate", 1.5);
        b.kv_f32("stt.nemotron3_diar.aosc.min_pos_scores_rate", 0.5);
        b.kv_u32("stt.nemotron3_diar.aosc.max_index", 99999);
        b.kv_u32("stt.nemotron3_diar.stream.spkcache_len", 24);
        b.kv_u32("stt.nemotron3_diar.stream.fifo_len", 8);
        b.kv_u32("stt.nemotron3_diar.stream.chunk_len", 6);
        b.kv_u32("stt.nemotron3_diar.stream.chunk_right_context", 2);
        b.kv_u32("stt.nemotron3_diar.stream.spkcache_update_period", 6);
        b.kv_u32("stt.frontend.num_mels", n_mels as u32);
        b.kv_u32("stt.frontend.sample_rate", 16000);
        b.kv_u32("stt.frontend.n_fft", n_fft as u32);
        b.kv_u32("stt.frontend.win_length", win_len as u32);
        b.kv_u32("stt.frontend.hop_length", hop as u32);
        b.kv_str("stt.frontend.window", "hann_symmetric");
        b.kv_str("stt.frontend.normalize", "none");
        b.kv_f32("stt.frontend.dither", 0.0);
        b.kv_f32("stt.frontend.pre_emphasis", 0.97);

        let win: Vec<f32> = (0..win_len).map(|i| (0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / (win_len - 1) as f64).cos()) as f32).collect();
        let mut fb = vec![0.0f32; n_mels * n_bins];
        for m in 0..n_mels {
            fb[m * n_bins + ((m + 1) * (n_bins - 1)) / (n_mels + 1)] = 1.0;
        }
        b.add_f32("frontend.window", &[win_len as u64], &win);
        b.add_f32("frontend.mel_filterbank", &[n_bins as u64, n_mels as u64], &fb);
        b.add_bf16("enc.pre_encode.proj.weight", &[fin as u64, d as u64], &det(1, d * fin, 0.08));
        b.add_f32("enc.embed.norm.weight", &[d as u64], &vec![1.0; d]);
        b.add_f32("enc.embed.norm.bias", &[d as u64], &vec![0.0; d]);
        b.add_f32("enc.blocks.0.norm_1.weight", &[d as u64], &vec![1.0; d]);
        b.add_f32("enc.blocks.0.norm_1.bias", &[d as u64], &vec![0.0; d]);
        b.add_bf16("enc.blocks.0.attn.qkv.weight", &[d as u64, (3 * d) as u64], &det(2, 3 * d * d, 0.08));
        b.add_bf16("enc.blocks.0.attn.out.weight", &[d as u64, d as u64], &det(3, d * d, 0.08));
        b.add_f32("enc.blocks.0.attn.out.bias", &[d as u64], &det(4, d, 0.02));
        b.add_f32("enc.blocks.0.norm_2.weight", &[d as u64], &vec![1.0; d]);
        b.add_f32("enc.blocks.0.norm_2.bias", &[d as u64], &vec![0.0; d]);
        b.add_bf16("enc.blocks.0.ff.in.weight", &[d as u64, d_ff as u64], &det(5, d_ff * d, 0.08));
        b.add_f32("enc.blocks.0.ff.in.bias", &[d_ff as u64], &det(6, d_ff, 0.02));
        b.add_bf16("enc.blocks.0.ff.out.weight", &[d_ff as u64, d as u64], &det(7, d * d_ff, 0.08));
        b.add_f32("enc.blocks.0.ff.out.bias", &[d as u64], &det(8, d, 0.02));
        b.add_f32("enc.final_norm.weight", &[d as u64], &vec![1.0; d]);
        b.add_f32("enc.final_norm.bias", &[d as u64], &vec![0.0; d]);
        b.add_bf16("diar.encoder_proj.weight", &[d as u64, hd as u64], &det(9, hd * d, 0.08));
        b.add_f32("diar.encoder_proj.bias", &[hd as u64], &det(10, hd, 0.02));
        b.add_bf16("diar.upsample.conv.weight", &[3, hd as u64, (hd * up) as u64], &det(11, hd * up * hd * 3, 0.08));
        b.add_f32("diar.upsample.conv.bias", &[(hd * up) as u64], &det(12, hd * up, 0.02));
        b.add_bf16("diar.fc1.weight", &[hd as u64, hd as u64], &det(13, hd * hd, 0.08));
        b.add_f32("diar.fc1.bias", &[hd as u64], &det(14, hd, 0.02));
        b.add_bf16("diar.single_spk_head.weight", &[hd as u64, n_spk as u64], &det(15, n_spk * hd, 0.2));
        b.add_f32("diar.single_spk_head.bias", &[n_spk as u64], &[0.3, -0.3, 0.2, -0.2, 0.4, -0.4, 0.1, -0.1]);
        b.add_f32("diar.sil_emb", &[d as u64], &det(16, d, 0.1));
        let (kvs, tensors) = (b.kvs, b.tensors);

        let mut raw = Vec::new();
        raw.extend_from_slice(b"GGUF");
        raw.extend_from_slice(&3u32.to_le_bytes());
        raw.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        raw.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
        for (k, ty, v) in &kvs {
            raw.extend_from_slice(&(k.len() as u64).to_le_bytes());
            raw.extend_from_slice(k.as_bytes());
            raw.extend_from_slice(&ty.to_le_bytes());
            raw.extend_from_slice(v);
        }
        let mut data = Vec::new();
        for (name, dims, dtype, bytes) in &tensors {
            while data.len() % 32 != 0 {
                data.push(0);
            }
            let off = data.len() as u64;
            data.extend_from_slice(bytes);
            raw.extend_from_slice(&(name.len() as u64).to_le_bytes());
            raw.extend_from_slice(name.as_bytes());
            raw.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &dim in dims {
                raw.extend_from_slice(&dim.to_le_bytes());
            }
            raw.extend_from_slice(&dtype.to_le_bytes());
            raw.extend_from_slice(&off.to_le_bytes());
        }
        while raw.len() % 32 != 0 {
            raw.push(0);
        }
        raw.extend_from_slice(&data);
        std::fs::write(&model_file, &raw).unwrap();
        let model_str = model_file.to_str().unwrap();

        let g = gguf::parse(&raw).unwrap();
        let src = MemSource(raw);
        let par: Arc<dyn voxasr_core::par::Parallel> = Arc::new(Serial);
        let mut loader = CpuLoader::new(par.clone());
        let def_orig = nemotron3_diar::load(&g, &src, &mut loader).unwrap();
        let orig_weights = loader.finish();

        // Save to on-disk VXPC0001 mmap cache and reload via load_cached_in + CpuCacheReplay.
        save_cached_in(model_str, &cache_dir, &orig_weights, 0xfeed_face).unwrap();
        let (mmap_weights, cid) = load_cached_in(model_str, &cache_dir).expect("cache hit");
        assert_eq!(cid, 0xfeed_face);
        let mut replay = CpuCacheReplay::new(mmap_weights);
        let def_cached = nemotron3_diar::load(&g, &src, &mut replay).unwrap();
        let cached_weights = replay.finish().unwrap();

        let pcm: Vec<f32> = (0..16_000).map(|i| 0.35 * (i as f32 * 0.03).sin()).collect();
        let ks = crate::runtime::available_kernels()[0];
        let eval = |def: &nemotron3_diar::Nemotron3Diar, weights: Arc<voxasr_core::cpu::CpuWeights>| {
            let m = &def.mel;
            let mut fe = Frontend::new(voxasr_core::mel::MelConfig {
                sample_rate: m.sample_rate,
                n_fft: m.n_fft,
                win_length: m.win_length,
                hop: m.hop,
                n_mels: m.n_mels,
                f_min: m.f_min,
                f_max: m.f_max,
                preemph: m.preemph,
                normalize: m.normalize,
            })
            .unwrap();
            fe.set_tables(Some(&def.mel_filters), Some(&def.mel_window)).unwrap();
            let cfg = Config { mode: voxasr_core::diarize::Mode::FixedGrid, params: def.params(crate::Preset::Default), threshold: 0.5 };
            let mut ops = CpuOps::new(weights, ks, par.clone());
            let plan = def.plan(&mut ops, &cfg.params).unwrap();
            let mut st = Stream::new(def, cfg, 1);
            let mut out = st.feed(def, &fe, &mut ops, &plan, par.as_ref(), &pcm).unwrap().probs;
            out.extend(st.flush(def, &fe, &mut ops, &plan, par.as_ref()).unwrap().probs);
            out
        };
        let a = eval(&def_orig, orig_weights);
        let b = eval(&def_cached, cached_weights);
        assert_eq!(a.len(), b.len());
        for (i, (u, v)) in a.iter().zip(&b).enumerate() {
            assert_eq!(u.to_bits(), v.to_bits(), "mmap cache mismatch at {}", i);
        }
    }
}
