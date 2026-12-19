//! Tensor sources backed by the file system: a read-only memory map, with a
//! positioned-read fallback (`voxasr_core::gguf::FileSource`).
//!
//! The map is private and read-only; tensor bytes are borrowed from it, so
//! the CPU backend packs weights straight from the page cache.

use std::os::unix::io::AsRawFd;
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
    let start = (addr + HUGE - 1) / HUGE * HUGE;
    let end = (addr + bytes) / HUGE * HUGE;
    if end > start {
        unsafe { madvise(start as *mut u8, end - start, MADV_HUGEPAGE) };
    }
}

/// A read-only private mapping of a whole file.
pub struct MmapSource {
    ptr: *const u8,
    len: usize,
    path: String,
}

// The mapping is read-only and lives as long as the value.
unsafe impl Send for MmapSource {}
unsafe impl Sync for MmapSource {}

impl MmapSource {
    pub fn open(path: &str) -> Result<MmapSource, String> {
        let file = std::fs::File::open(path).map_err(|e| format!("cannot open {}: {}", path, e))?;
        let len = file.metadata().map_err(|e| format!("cannot stat {}: {}", path, e))?.len() as usize;
        if len == 0 {
            return Err(format!("{} is empty", path));
        }
        let p = unsafe { mmap(std::ptr::null_mut(), len, PROT_READ, MAP_PRIVATE, file.as_raw_fd(), 0) };
        if p as isize == -1 || p.is_null() {
            return Err(format!("cannot map {}: {}", path, std::io::Error::last_os_error()));
        }
        unsafe { madvise(p, len, MADV_WILLNEED) };
        Ok(MmapSource { ptr: p, len, path: String::from(path) })
    }

    fn all(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }
}

impl Drop for MmapSource {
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

impl TensorSource for MmapSource {
    fn len(&self) -> u64 {
        self.len as u64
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
        if !voxasr_core::extents::range_fits(self.len as u64, offset, len as u64) {
            return None;
        }
        let o = offset as usize;
        Some(&self.all()[o..o + len])
    }
    fn path(&self) -> Option<&str> {
        Some(&self.path)
    }
}
