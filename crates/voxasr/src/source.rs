//! Tensor sources backed by the file system: a read-only memory map, with a
//! positioned-read fallback (`voxasr_core::gguf::FileSource`).
//!
//! The map is private, read-only, and strictly lazy on open (no eager
//! `MADV_WILLNEED`): callers that will stream the whole file (e.g. CPU weight
//! packing on a panel-cache miss) opt in via [`MmapSource::advise_willneed`].

use std::os::unix::io::AsRawFd;
use std::sync::Arc;
use voxasr_core::gguf::TensorSource;

extern "C" {
    fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, off: i64) -> *mut u8;
    fn munmap(addr: *mut u8, len: usize) -> i32;
    fn madvise(addr: *mut u8, len: usize, advice: i32) -> i32;
}

const PROT_READ: i32 = 1;
const MAP_PRIVATE: i32 = 2;
const MADV_WILLNEED: i32 = 3;
const MADV_DONTNEED: i32 = 4;
const MADV_HUGEPAGE: i32 = 14;

/// Give freed heap memory back to the system. glibc raises its mmap
/// threshold after the first large free, so most weight buffers come from
/// the heap, and freeing them alone does not lower the resident size.
pub fn release_free_memory() {
    #[cfg(target_env = "gnu")]
    {
        extern "C" {
            fn malloc_trim(pad: usize) -> i32;
        }
        unsafe { malloc_trim(0) };
    }
}

/// Ask for transparent huge pages over the whole 2 MB pages inside
/// `[addr, addr + bytes)` (a hint: the kernel may decline). Weights are
/// streamed every pass, so fewer TLB misses help, and loading faults in
/// 2 MB at a time.
pub fn advise_hugepages(addr: usize, bytes: usize) {
    const HUGE: usize = 2 << 20;
    let start = addr.div_ceil(HUGE) * HUGE;
    let end = (addr + bytes) / HUGE * HUGE;
    if end > start {
        unsafe { madvise(start as *mut u8, end - start, MADV_HUGEPAGE) };
    }
}

/// Owned read-only `MAP_PRIVATE` file mapping shared across `Arc` handles.
pub(crate) struct MmapInner {
    ptr: *const u8,
    len: usize,
}

// The mapping is read-only and lives as long as the Arc<MmapInner>.
unsafe impl Send for MmapInner {}
unsafe impl Sync for MmapInner {}

impl MmapInner {
    pub(crate) fn open_file(file: &std::fs::File, path: &str) -> Result<MmapInner, String> {
        let len = file.metadata().map_err(|e| format!("cannot stat {}: {}", path, e))?.len() as usize;
        if len == 0 {
            return Err(format!("{} is empty", path));
        }
        let p = unsafe { mmap(std::ptr::null_mut(), len, PROT_READ, MAP_PRIVATE, file.as_raw_fd(), 0) };
        if p as isize == -1 || p.is_null() {
            return Err(format!("cannot map {}: {}", path, std::io::Error::last_os_error()));
        }
        Ok(MmapInner { ptr: p, len })
    }

    pub(crate) fn open(path: &str) -> Result<MmapInner, String> {
        let file = std::fs::File::open(path).map_err(|e| format!("cannot open {}: {}", path, e))?;
        Self::open_file(&file, path)
    }

    #[inline]
    pub(crate) fn as_ptr(&self) -> *const u8 {
        self.ptr
    }

    #[inline]
    pub(crate) fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub(crate) fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    pub(crate) fn advise_willneed(&self) {
        unsafe { madvise(self.ptr as *mut u8, self.len, MADV_WILLNEED) };
    }
}

impl AsRef<[u8]> for MmapInner {
    #[inline]
    fn as_ref(&self) -> &[u8] {
        self.as_slice()
    }
}

impl Drop for MmapInner {
    fn drop(&mut self) {
        // Zap the page tables first: madvise holds the mm lock for reading,
        // so other threads keep faulting pages in, and the munmap that
        // follows (which holds it for writing) has nothing left to walk.
        unsafe {
            madvise(self.ptr as *mut u8, self.len, MADV_DONTNEED);
            munmap(self.ptr as *mut u8, self.len);
        }
    }
}

/// A read-only private mapping of a whole file (strictly lazy until advised).
pub struct MmapSource {
    inner: Arc<MmapInner>,
    path: String,
    allow_shared: bool,
}

impl MmapSource {
    pub fn open(path: &str) -> Result<MmapSource, String> {
        let inner = Arc::new(MmapInner::open(path)?);
        Ok(MmapSource { inner, path: String::from(path), allow_shared: false })
    }

    /// Advise the kernel to fault the mapping ahead (use on cache miss when
    /// the whole file is about to be streamed for weight packing).
    pub fn advise_willneed(&self) {
        self.inner.advise_willneed();
    }

    /// Allow callers (such as `HostRows`) to retain zero-copy `Arc` slices
    /// into this mapping. Only enable on lazy cache-hit loads where the bulk
    /// of the file was never faulted into RSS.
    pub fn with_shared_bytes(mut self, allow: bool) -> Self {
        self.allow_shared = allow;
        self
    }

    fn all(&self) -> &[u8] {
        self.inner.as_slice()
    }
}

impl TensorSource for MmapSource {
    fn len(&self) -> u64 {
        self.inner.len() as u64
    }
    fn read_at(&self, offset: u64, out: &mut [u8]) -> Result<(), String> {
        match self.bytes(offset, out.len()) {
            Some(b) => {
                out.copy_from_slice(b);
                Ok(())
            }
            None => Err(format!("{}: read past the end", self.path)),
        }
    }
    fn bytes(&self, offset: u64, len: usize) -> Option<&[u8]> {
        if !voxasr_core::extents::range_fits(self.inner.len() as u64, offset, len as u64) {
            return None;
        }
        let o = offset as usize;
        Some(&self.all()[o..o + len])
    }
    fn shared_bytes(&self, offset: u64, len: usize) -> Option<(Arc<dyn AsRef<[u8]> + Send + Sync>, usize)> {
        if !self.allow_shared || !voxasr_core::extents::range_fits(self.inner.len() as u64, offset, len as u64) {
            return None;
        }
        let backing: Arc<dyn AsRef<[u8]> + Send + Sync> = self.inner.clone();
        Some((backing, offset as usize))
    }
    fn path(&self) -> Option<&str> {
        Some(&self.path)
    }
}
