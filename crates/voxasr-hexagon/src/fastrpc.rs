//! Dynamic (`dlopen`) Qualcomm FastRPC transport and DMA-BUF buffer allocator.
//!
//! Never links against `libcdsprpc` at build time so binaries built with
//! `voxasr-hexagon` run cleanly on non-Snapdragon ARM64 hosts (Raspberry Pi,
//! AWS Graviton, NVIDIA DGX Spark) and x86-64 hosts alike.
//!
//! Buffer allocation uses `rpcmem_alloc2`/`rpcmem_alloc` when exported by
//! `libcdsprpc.so`, falling back to standard Linux `/dev/dma_heap/system`
//! (`DMA_HEAP_IOCTL_ALLOC`) + `mmap` + `remote_register_buf_attr`. Every
//! buffer tracks its backing so `free_buffer` deregisters and unmaps before
//! releasing the allocation, preventing NPU IOVA or DMA-BUF descriptor leaks
//! across repeated model load/unload cycles.

use crate::abi;
use std::ffi::CStr;
use std::fs::OpenOptions;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use voxasr_core::ops::EngineError;

/// Candidate shared library names for the Qualcomm cDSP FastRPC runtime.
pub const CANDIDATE_SONAMES: [&CStr; 2] = [c"libcdsprpc.so", c"libcdsprpc.so.1"];

/// Qualcomm FastRPC domain IDs (from `remote.h`).
pub const ADSP_DOMAIN_ID: i32 = 0;
pub const MDSP_DOMAIN_ID: i32 = 1;
pub const SDSP_DOMAIN_ID: i32 = 2;
pub const CDSP_DOMAIN_ID: i32 = 3;
pub const CDSP1_DOMAIN_ID: i32 = 4;

/// `remote_session_control` request IDs (from `remote.h`).
pub const FASTRPC_THREAD_PARAMS: u32 = 1;
pub const DSPRPC_CONTROL_UNSIGNED_MODULE: u32 = 2;

/// `remote_handle_control` request IDs (from `remote.h`).
pub const DSPRPC_CONTROL_LATENCY: u32 = 1;
pub const DSPRPC_GET_DSP_INFO: u32 = 2;

/// `remote_dsp_capability.attribute_ID` values (from `remote.h`).
pub const DSP_ATTR_DOMAIN_SUPPORT: u32 = 0;
pub const DSP_ATTR_UNSIGNED_PD_SUPPORT: u32 = 1;
pub const DSP_ATTR_HVX_SUPPORT_64B: u32 = 2;
pub const DSP_ATTR_HVX_SUPPORT_128B: u32 = 3;
pub const DSP_ATTR_VTCM_PAGE: u32 = 4;
pub const DSP_ATTR_VTCM_COUNT: u32 = 5;
pub const DSP_ATTR_ARCH_VER: u32 = 6;

/// `rpcmem` heap/flag constants (from Qualcomm `rpcmem.h`).
pub const RPCMEM_HEAP_ID_SYSTEM: i32 = 25;
pub const RPCMEM_DEFAULT_FLAGS: u32 = 1;

/// `remote_register_buf_attr` attribute flags.
pub const FASTRPC_ATTR_NONE: i32 = 0;
pub const FASTRPC_ATTR_KEEP_MAP: i32 = 8;

/// `fastrpc_mmap` flags.
pub const FASTRPC_MAP_STATIC: i32 = 0;

/// FastRPC `REMOTE_SCALARS_MAKEX` bit packing (Qualcomm `remote.h`).
pub const fn remote_scalars_makex(
    attr: u32,
    method: u32,
    in_bufs: u32,
    out_bufs: u32,
    in_handles: u32,
    out_handles: u32,
) -> u32 {
    ((attr & 0x7) << 29)
        | ((method & 0x1f) << 24)
        | ((in_bufs & 0xff) << 16)
        | ((out_bufs & 0xff) << 8)
        | ((in_handles & 0x0f) << 4)
        | (out_handles & 0x0f)
}

pub const fn remote_scalars_method(sc: u32) -> u32 {
    (sc >> 24) & 0x1f
}

pub const fn remote_scalars_inbufs(sc: u32) -> u32 {
    (sc >> 16) & 0xff
}

pub const fn remote_scalars_outbufs(sc: u32) -> u32 {
    (sc >> 8) & 0xff
}

/// Decode Qualcomm's BCD `ARCH_VER` capability (e.g. `0x73 -> 73`, `0x75 -> 75`, `0x79 -> 79`).
pub const fn decode_dsp_arch_bcd(val: u32) -> u32 {
    let low = val & 0xff;
    let hi_nib = (low >> 4) & 0xf;
    let lo_nib = low & 0xf;
    if hi_nib <= 9 && lo_nib <= 9 {
        hi_nib * 10 + lo_nib
    } else {
        low
    }
}

/// Result of dynamically probing for `libcdsprpc`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct LibProbeResult {
    pub loaded: bool,
    pub soname: Option<String>,
    pub error: Option<String>,
}

/// Probe `libcdsprpc.so` / `libcdsprpc.so.1` via `dlopen` without keeping the
/// handle open.
pub fn probe_libcdsprpc() -> LibProbeResult {
    probe_sonames(&CANDIDATE_SONAMES)
}

/// Probe an arbitrary list of candidate shared library names via `dlopen`.
pub fn probe_sonames(sonames: &[&CStr]) -> LibProbeResult {
    #[cfg(target_os = "linux")]
    {
        use std::ffi::{c_char, c_int, c_void};
        use std::sync::Mutex;

        #[link(name = "dl")]
        extern "C" {
            fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
            fn dlclose(handle: *mut c_void) -> c_int;
            fn dlerror() -> *const c_char;
        }

        const RTLD_LAZY: c_int = 0x00001;
        const RTLD_LOCAL: c_int = 0x00000;

        static DL_LOCK: Mutex<()> = Mutex::new(());
        let _guard = match DL_LOCK.lock() {
            Ok(g) => g,
            Err(p) => p.into_inner(),
        };

        let mut last_err: Option<String> = None;
        for &soname in sonames {
            unsafe {
                let _ = dlerror();
            }
            let handle = unsafe { dlopen(soname.as_ptr(), RTLD_LAZY | RTLD_LOCAL) };
            if !handle.is_null() {
                unsafe {
                    dlclose(handle);
                }
                return LibProbeResult {
                    loaded: true,
                    soname: Some(soname.to_string_lossy().into_owned()),
                    error: None,
                };
            }
            let err_ptr = unsafe { dlerror() };
            if !err_ptr.is_null() {
                let msg = unsafe { CStr::from_ptr(err_ptr) }
                    .to_string_lossy()
                    .into_owned();
                last_err = Some(msg);
            }
        }
        LibProbeResult {
            loaded: false,
            soname: None,
            error: last_err.or_else(|| Some(String::from("library not found"))),
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = sonames;
        LibProbeResult {
            loaded: false,
            soname: None,
            error: Some(String::from(
                "libcdsprpc dynamic loading is only supported on Linux",
            )),
        }
    }
}

/// Probe Linux `/dev/dma_heap/{system,qcom,system}` accessibility.
pub fn probe_dma_heap(dev_dir: &Path) -> (Option<PathBuf>, bool, Option<String>) {
    const CANDIDATES: [&str; 2] = ["dma_heap/system", "dma_heap/qcom,system"];
    for rel in CANDIDATES {
        let path = dev_dir.join(rel);
        if !path.exists() {
            continue;
        }
        match OpenOptions::new().read(true).write(true).open(&path) {
            Ok(_) => return (Some(path), true, None),
            Err(e) if e.kind() == ErrorKind::PermissionDenied => {
                let msg = format!(
                    "permission denied on {} (add user to video/render/fastrpc group or udev rule)",
                    path.display()
                );
                return (Some(path), false, Some(msg));
            }
            Err(e) => {
                let msg = format!("cannot open {}: {}", path.display(), e);
                return (Some(path), false, Some(msg));
            }
        }
    }
    (None, false, None)
}

/// Metadata returned when a FastRPC DSP session is opened.
#[derive(Clone, Debug)]
pub struct SessionHandle {
    pub handle: u64,
    pub dsp_arch: u32,
    pub uses_handle_uri: bool,
    pub skel_path: Option<PathBuf>,
}

/// Backing storage type for a [`TransportBuf`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TransportBufKind {
    /// Allocated via `rpcmem_alloc2` / `rpcmem_alloc`.
    RpcMem,
    /// Allocated via `/dev/dma_heap/system` `DMA_HEAP_IOCTL_ALLOC` + `mmap`.
    DmaHeap,
    /// Host-heap 128B-aligned buffer owned by the in-process mock transport.
    MockHeap,
}

/// A CPU-accessible shared buffer allocated by a [`FastRpcTransport`].
///
/// Must always be released via [`FastRpcTransport::free_buffer`]; callers wrap
/// this in [`crate::ctx::HexagonBuffer`] for RAII cleanup.
pub struct TransportBuf {
    pub ptr: *mut u8,
    /// Logical byte length requested by the caller.
    pub len: usize,
    /// Actual mapped/allocated byte length (page-aligned for DMA-BUF).
    pub alloc_len: usize,
    /// DMA-BUF file descriptor, or `-1` when not backed by an fd.
    pub fd: i32,
    /// Whether `remote_register_buf_attr` was called and must be deregistered.
    pub registered: bool,
    /// Whether `fastrpc_mmap` persistent static mapping was created.
    pub mapped_persistent: bool,
    pub kind: TransportBufKind,
}

// Safety: Ownership of `TransportBuf` moves exclusively between threads; concurrent
// reads of immutable weight chunks are safe, and mutable activation slabs are owned
// exclusively by a single `HexagonOps` session.
unsafe impl Send for TransportBuf {}
unsafe impl Sync for TransportBuf {}

impl TransportBuf {
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        if self.len == 0 {
            return &[];
        }
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        if self.len == 0 {
            return &mut [];
        }
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

/// A single buffer pointer/length entry in a FastRPC `invoke` argument vector.
///
/// Mirrors Qualcomm's `remote_buf` on 64-bit Linux (`{ void *pv; size_t nLen; }`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct InvokeBuf {
    pub ptr: *mut u8,
    pub len: usize,
}

unsafe impl Send for InvokeBuf {}
unsafe impl Sync for InvokeBuf {}

/// Abstract FastRPC transport implemented by both [`LiveFastRpcTransport`]
/// (`dlopen("libcdsprpc.so")`) and [`crate::mock::MockTransport`] (in-process
/// software reference for CI and parity testing).
pub trait FastRpcTransport: Send + Sync {
    fn name(&self) -> &str;
    fn open_session(&self, skel_arch_hint: u32) -> Result<SessionHandle, EngineError>;
    fn close_session(&self, handle: u64);
    fn alloc_buffer(&self, len: usize, persistent: bool) -> Result<TransportBuf, EngineError>;
    fn free_buffer(&self, buf: TransportBuf);
    fn invoke(&self, handle: u64, sc: u32, args: &mut [InvokeBuf]) -> Result<(), EngineError>;
    fn live_buffers(&self) -> usize;
    fn live_bytes(&self) -> usize;
}

/// Real Linux FastRPC transport dynamically bound to `libcdsprpc.so(.1)`.
#[cfg(target_os = "linux")]
pub struct LiveFastRpcTransport {
    lib: &'static FastRpcLib,
    live_buffers: std::sync::atomic::AtomicUsize,
    live_bytes: std::sync::atomic::AtomicUsize,
}

#[cfg(target_os = "linux")]
struct FastRpcLib {
    soname: String,
    remote_handle64_open: unsafe extern "C" fn(*const std::ffi::c_char, *mut u64) -> i32,
    remote_handle64_invoke: unsafe extern "C" fn(u64, u32, *mut InvokeBuf) -> i32,
    remote_handle64_close: unsafe extern "C" fn(u64) -> i32,
    remote_session_control: Option<unsafe extern "C" fn(u32, *mut std::ffi::c_void, u32) -> i32>,
    remote_handle_control: Option<unsafe extern "C" fn(u32, *mut std::ffi::c_void, u32) -> i32>,
    remote_register_buf_attr: Option<unsafe extern "C" fn(*mut std::ffi::c_void, i32, i32, i32)>,
    fastrpc_mmap:
        Option<unsafe extern "C" fn(i32, i32, *mut std::ffi::c_void, i32, usize, i32) -> i32>,
    fastrpc_munmap: Option<unsafe extern "C" fn(i32, i32, *mut std::ffi::c_void, usize) -> i32>,
    rpcmem_alloc2: Option<unsafe extern "C" fn(i32, u32, usize) -> *mut std::ffi::c_void>,
    rpcmem_alloc: Option<unsafe extern "C" fn(i32, u32, i32) -> *mut std::ffi::c_void>,
    rpcmem_free: Option<unsafe extern "C" fn(*mut std::ffi::c_void)>,
    rpcmem_to_fd: Option<unsafe extern "C" fn(*mut std::ffi::c_void) -> i32>,
}

#[cfg(target_os = "linux")]
unsafe impl Send for FastRpcLib {}
#[cfg(target_os = "linux")]
unsafe impl Sync for FastRpcLib {}

#[cfg(target_os = "linux")]
impl FastRpcLib {
    fn load() -> Result<&'static FastRpcLib, EngineError> {
        use std::ffi::{c_char, c_int, c_void};
        use std::sync::OnceLock;

        static LIB: OnceLock<Result<FastRpcLib, String>> = OnceLock::new();

        #[link(name = "dl")]
        extern "C" {
            fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
            fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
            fn dlclose(handle: *mut c_void) -> c_int;
            fn dlerror() -> *const c_char;
        }

        const RTLD_NOW: c_int = 0x00002;
        const RTLD_LOCAL: c_int = 0x00000;

        let res = LIB.get_or_init(|| {
            let mut last_err = String::from("libcdsprpc.so not found");
            for &soname in &CANDIDATE_SONAMES {
                unsafe {
                    let _ = dlerror();
                }
                let h = unsafe { dlopen(soname.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
                if h.is_null() {
                    let e = unsafe { dlerror() };
                    if !e.is_null() {
                        last_err = unsafe { CStr::from_ptr(e) }.to_string_lossy().into_owned();
                    }
                    continue;
                }
                let sym = |name: &CStr| -> *mut c_void { unsafe { dlsym(h, name.as_ptr()) } };
                let p_open = sym(c"remote_handle64_open");
                let p_invoke = sym(c"remote_handle64_invoke");
                let p_close = sym(c"remote_handle64_close");
                if p_open.is_null() || p_invoke.is_null() || p_close.is_null() {
                    unsafe {
                        dlclose(h);
                    }
                    last_err = format!(
                        "{} is missing required remote_handle64_* FastRPC symbols",
                        soname.to_string_lossy()
                    );
                    continue;
                }
                // Intentionally keep `h` loaded for the lifetime of the process:
                // Qualcomm's libcdsprpc owns process-global fdlist/domain state.
                #[allow(clippy::missing_transmute_annotations)]
                let lib = FastRpcLib {
                    soname: soname.to_string_lossy().into_owned(),
                    remote_handle64_open: unsafe { std::mem::transmute(p_open) },
                    remote_handle64_invoke: unsafe { std::mem::transmute(p_invoke) },
                    remote_handle64_close: unsafe { std::mem::transmute(p_close) },
                    remote_session_control: {
                        let p = sym(c"remote_session_control");
                        if p.is_null() {
                            None
                        } else {
                            Some(unsafe { std::mem::transmute(p) })
                        }
                    },
                    remote_handle_control: {
                        let p = sym(c"remote_handle_control");
                        if p.is_null() {
                            None
                        } else {
                            Some(unsafe { std::mem::transmute(p) })
                        }
                    },
                    remote_register_buf_attr: {
                        let p = sym(c"remote_register_buf_attr");
                        if p.is_null() {
                            None
                        } else {
                            Some(unsafe { std::mem::transmute(p) })
                        }
                    },
                    fastrpc_mmap: {
                        let p = sym(c"fastrpc_mmap");
                        if p.is_null() {
                            None
                        } else {
                            Some(unsafe { std::mem::transmute(p) })
                        }
                    },
                    fastrpc_munmap: {
                        let p = sym(c"fastrpc_munmap");
                        if p.is_null() {
                            None
                        } else {
                            Some(unsafe { std::mem::transmute(p) })
                        }
                    },
                    rpcmem_alloc2: {
                        let p = sym(c"rpcmem_alloc2");
                        if p.is_null() {
                            None
                        } else {
                            Some(unsafe { std::mem::transmute(p) })
                        }
                    },
                    rpcmem_alloc: {
                        let p = sym(c"rpcmem_alloc");
                        if p.is_null() {
                            None
                        } else {
                            Some(unsafe { std::mem::transmute(p) })
                        }
                    },
                    rpcmem_free: {
                        let p = sym(c"rpcmem_free");
                        if p.is_null() {
                            None
                        } else {
                            Some(unsafe { std::mem::transmute(p) })
                        }
                    },
                    rpcmem_to_fd: {
                        let p = sym(c"rpcmem_to_fd");
                        if p.is_null() {
                            None
                        } else {
                            Some(unsafe { std::mem::transmute(p) })
                        }
                    },
                };
                return Ok(lib);
            }
            Err(last_err)
        });

        match res {
            Ok(lib) => Ok(lib),
            Err(e) => Err(EngineError::Failed(format!("FastRPC dlopen failed: {}", e))),
        }
    }
}

#[cfg(target_os = "linux")]
impl LiveFastRpcTransport {
    pub fn load() -> Result<Self, EngineError> {
        let lib = FastRpcLib::load()?;
        Ok(Self {
            lib,
            live_buffers: std::sync::atomic::AtomicUsize::new(0),
            live_bytes: std::sync::atomic::AtomicUsize::new(0),
        })
    }

    fn alloc_via_dma_heap(
        &self,
        len: usize,
        alloc_len: usize,
        persistent: bool,
    ) -> Result<TransportBuf, EngineError> {
        use std::ffi::{c_char, c_int, c_ulong, c_void};

        #[repr(C)]
        struct DmaHeapAllocData {
            len: u64,
            fd: u32,
            fd_flags: u32,
            heap_flags: u64,
        }

        const O_RDWR: c_int = 2;
        const O_CLOEXEC: c_int = 0x80000;
        const PROT_READ: c_int = 1;
        const PROT_WRITE: c_int = 2;
        const MAP_SHARED: c_int = 1;
        // _IOWR('H', 0x0, struct dma_heap_allocation_data) (24 bytes)
        const DMA_HEAP_IOCTL_ALLOC: c_ulong = 0xc018_4800;

        extern "C" {
            fn open(path: *const c_char, oflag: c_int, ...) -> c_int;
            fn close(fd: c_int) -> c_int;
            fn ioctl(fd: c_int, request: c_ulong, ...) -> c_int;
            fn mmap(
                addr: *mut c_void,
                length: usize,
                prot: c_int,
                flags: c_int,
                fd: c_int,
                offset: isize,
            ) -> *mut c_void;
        }

        let mut heap_fd = -1;
        for cand in [c"/dev/dma_heap/system", c"/dev/dma_heap/qcom,system"] {
            let fd = unsafe { open(cand.as_ptr(), O_RDWR | O_CLOEXEC) };
            if fd >= 0 {
                heap_fd = fd;
                break;
            }
        }
        if heap_fd < 0 {
            return Err(EngineError::Failed(String::from(
                "cannot open /dev/dma_heap/system for Hexagon DMA-BUF allocation",
            )));
        }

        let mut data = DmaHeapAllocData {
            len: alloc_len as u64,
            fd: 0,
            fd_flags: (O_RDWR | O_CLOEXEC) as u32,
            heap_flags: 0,
        };
        let rc = unsafe { ioctl(heap_fd, DMA_HEAP_IOCTL_ALLOC, &mut data) };
        unsafe {
            close(heap_fd);
        }
        if rc < 0 {
            return Err(EngineError::OutOfDeviceMemory);
        }
        let buf_fd = data.fd as c_int;
        let mapped = unsafe {
            mmap(
                std::ptr::null_mut(),
                alloc_len,
                PROT_READ | PROT_WRITE,
                MAP_SHARED,
                buf_fd,
                0,
            )
        };
        if mapped.is_null() || mapped as usize == usize::MAX {
            unsafe {
                close(buf_fd);
            }
            return Err(EngineError::OutOfDeviceMemory);
        }

        let mut registered = false;
        if let Some(reg) = self.lib.remote_register_buf_attr {
            let attr = if persistent {
                FASTRPC_ATTR_KEEP_MAP
            } else {
                FASTRPC_ATTR_NONE
            };
            if let Ok(size_i32) = i32::try_from(alloc_len) {
                unsafe {
                    reg(mapped, size_i32, buf_fd, attr);
                }
                registered = true;
            }
        }
        let mut mapped_persistent = false;
        if persistent {
            if let Some(fmmap) = self.lib.fastrpc_mmap {
                if unsafe {
                    fmmap(
                        CDSP_DOMAIN_ID,
                        buf_fd,
                        mapped,
                        0,
                        alloc_len,
                        FASTRPC_MAP_STATIC,
                    )
                } == 0
                {
                    mapped_persistent = true;
                }
            }
        }

        Ok(TransportBuf {
            ptr: mapped as *mut u8,
            len,
            alloc_len,
            fd: buf_fd,
            registered,
            mapped_persistent,
            kind: TransportBufKind::DmaHeap,
        })
    }
}

#[cfg(target_os = "linux")]
impl FastRpcTransport for LiveFastRpcTransport {
    fn name(&self) -> &str {
        &self.lib.soname
    }

    fn open_session(&self, skel_arch_hint: u32) -> Result<SessionHandle, EngineError> {
        use std::ffi::{c_void, CString};

        // 1. Enable unsigned PD on the cDSP domain before opening any module handle.
        #[repr(C)]
        struct UnsignedModuleReq {
            domain: i32,
            enable: i32,
        }
        if let Some(ctrl) = self.lib.remote_session_control {
            let mut req = UnsignedModuleReq {
                domain: CDSP_DOMAIN_ID,
                enable: 1,
            };
            let rc = unsafe {
                ctrl(
                    DSPRPC_CONTROL_UNSIGNED_MODULE,
                    (&mut req as *mut UnsignedModuleReq).cast::<c_void>(),
                    std::mem::size_of::<UnsignedModuleReq>() as u32,
                )
            };
            if rc != 0 {
                return Err(EngineError::Failed(format!(
                    "FastRPC unsigned PD setup failed (rc=0x{:x}); verify cDSP unsigned shell firmware",
                    rc
                )));
            }

            // 2. Request a 128 KiB DSP worker stack so HVX tile scratch fits comfortably.
            #[repr(C)]
            struct ThreadParamsReq {
                domain: i32,
                prio: i32,
                stack_size: i32,
            }
            let mut tparams = ThreadParamsReq {
                domain: CDSP_DOMAIN_ID,
                prio: -1,
                stack_size: 128 * 1024,
            };
            let _ = unsafe {
                ctrl(
                    FASTRPC_THREAD_PARAMS,
                    (&mut tparams as *mut ThreadParamsReq).cast::<c_void>(),
                    std::mem::size_of::<ThreadParamsReq>() as u32,
                )
            };
        }

        // 3. Query the live cDSP architecture version if supported.
        let mut dsp_arch = abi::select_skel_arch(skel_arch_hint);
        if let Some(hctrl) = self.lib.remote_handle_control {
            #[repr(C)]
            struct DspCap {
                domain: u32,
                attribute_id: u32,
                capability: u32,
            }
            let mut cap = DspCap {
                domain: CDSP_DOMAIN_ID as u32,
                attribute_id: DSP_ATTR_ARCH_VER,
                capability: 0,
            };
            let rc = unsafe {
                hctrl(
                    DSPRPC_GET_DSP_INFO,
                    (&mut cap as *mut DspCap).cast::<c_void>(),
                    std::mem::size_of::<DspCap>() as u32,
                )
            };
            if rc == 0 && cap.capability != 0 {
                let decoded = decode_dsp_arch_bcd(cap.capability);
                if decoded >= 68 {
                    dsp_arch = decoded;
                }
            }
        }

        // 4. Resolve an installed or materialized DSP skeleton matching `dsp_arch`.
        let (skel_path, _materialized) = abi::resolve_or_materialize_skel(dsp_arch)
            .map_err(|e| EngineError::Failed(format!("Hexagon DSP skeleton unavailable: {}", e)))?;

        // Ensure the skeleton directory is visible in `ADSP_LIBRARY_PATH` when libcdsprpc
        // searches by basename (standard Qualcomm shell lookup behavior).
        let filename = abi::skel_filename(dsp_arch);
        let skel_str = skel_path.to_string_lossy();
        let uris = [
            (
                format!(
                    "file:///{}?voxasr_htp_skel_invoke&_dom=cdsp",
                    skel_str.trim_start_matches('/')
                ),
                false,
            ),
            (
                format!("file:///{}?voxasr_htp_skel_invoke&_dom=cdsp", filename),
                false,
            ),
            (
                format!(
                    "file:///{}?voxasr_htp_skel_handle_invoke&_modver=1.0&_dom=cdsp",
                    skel_str.trim_start_matches('/')
                ),
                true,
            ),
            (
                format!(
                    "file:///{}?voxasr_htp_skel_handle_invoke&_modver=1.0&_dom=cdsp",
                    filename
                ),
                true,
            ),
        ];

        let mut last_rc = -1i32;
        for (uri, uses_handle_uri) in &uris {
            let Ok(c_uri) = CString::new(uri.as_str()) else {
                continue;
            };
            let mut handle: u64 = 0;
            let rc = unsafe { (self.lib.remote_handle64_open)(c_uri.as_ptr(), &mut handle) };
            if rc == 0 && handle != 0 {
                return Ok(SessionHandle {
                    handle,
                    dsp_arch,
                    uses_handle_uri: *uses_handle_uri,
                    skel_path: Some(skel_path),
                });
            }
            last_rc = rc;
        }

        Err(EngineError::Failed(format!(
            "remote_handle64_open failed for {} (rc=0x{:x}); ensure ADSP_LIBRARY_PATH includes {} or install libvoxasr_htp_v{}.so in /usr/lib/voxtype",
            skel_path.display(),
            last_rc,
            skel_path.parent().map(|p| p.display().to_string()).unwrap_or_default(),
            abi::select_skel_arch(dsp_arch)
        )))
    }

    fn close_session(&self, handle: u64) {
        if handle != 0 {
            let _ = unsafe { (self.lib.remote_handle64_close)(handle) };
        }
    }

    fn alloc_buffer(&self, len: usize, persistent: bool) -> Result<TransportBuf, EngineError> {
        use std::sync::atomic::Ordering;

        let req_len = len.max(abi::HVX_ALIGN);
        let alloc_len = (req_len + 4095) & !4095;

        // Primary path: Qualcomm `rpcmem_alloc2` / `rpcmem_alloc` (auto-tracks fdlist).
        let rpc_ptr = if let Some(a2) = self.lib.rpcmem_alloc2 {
            unsafe { a2(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, alloc_len) }
        } else if let Some(a1) = self.lib.rpcmem_alloc {
            if let Ok(sz) = i32::try_from(alloc_len) {
                unsafe { a1(RPCMEM_HEAP_ID_SYSTEM, RPCMEM_DEFAULT_FLAGS, sz) }
            } else {
                std::ptr::null_mut()
            }
        } else {
            std::ptr::null_mut()
        };

        let buf = if !rpc_ptr.is_null() {
            let fd = self
                .lib
                .rpcmem_to_fd
                .map(|f| unsafe { f(rpc_ptr) })
                .unwrap_or(-1);
            let mut mapped_persistent = false;
            if persistent && fd >= 0 {
                if let Some(fmmap) = self.lib.fastrpc_mmap {
                    if unsafe {
                        fmmap(
                            CDSP_DOMAIN_ID,
                            fd,
                            rpc_ptr,
                            0,
                            alloc_len,
                            FASTRPC_MAP_STATIC,
                        )
                    } == 0
                    {
                        mapped_persistent = true;
                    }
                }
            }
            TransportBuf {
                ptr: rpc_ptr as *mut u8,
                len,
                alloc_len,
                fd,
                registered: false,
                mapped_persistent,
                kind: TransportBufKind::RpcMem,
            }
        } else {
            self.alloc_via_dma_heap(len, alloc_len, persistent)?
        };

        self.live_buffers.fetch_add(1, Ordering::Relaxed);
        self.live_bytes.fetch_add(buf.alloc_len, Ordering::Relaxed);
        Ok(buf)
    }

    fn free_buffer(&self, buf: TransportBuf) {
        use std::ffi::{c_int, c_void};
        use std::sync::atomic::Ordering;

        extern "C" {
            fn close(fd: c_int) -> c_int;
            fn munmap(addr: *mut c_void, length: usize) -> c_int;
        }

        if buf.mapped_persistent && buf.fd >= 0 {
            if let Some(fmunmap) = self.lib.fastrpc_munmap {
                let _ = unsafe {
                    fmunmap(
                        CDSP_DOMAIN_ID,
                        buf.fd,
                        buf.ptr as *mut c_void,
                        buf.alloc_len,
                    )
                };
            }
        }
        if buf.registered {
            if let Some(reg) = self.lib.remote_register_buf_attr {
                if let Ok(sz) = i32::try_from(buf.alloc_len) {
                    unsafe {
                        reg(buf.ptr as *mut c_void, sz, -1, 0);
                    }
                }
            }
        }
        match buf.kind {
            TransportBufKind::RpcMem => {
                if let Some(free) = self.lib.rpcmem_free {
                    unsafe {
                        free(buf.ptr as *mut c_void);
                    }
                }
            }
            TransportBufKind::DmaHeap => unsafe {
                munmap(buf.ptr as *mut c_void, buf.alloc_len);
                if buf.fd >= 0 {
                    close(buf.fd);
                }
            },
            TransportBufKind::MockHeap => {}
        }

        self.live_buffers.fetch_sub(1, Ordering::Relaxed);
        self.live_bytes.fetch_sub(buf.alloc_len, Ordering::Relaxed);
    }

    fn invoke(&self, handle: u64, sc: u32, args: &mut [InvokeBuf]) -> Result<(), EngineError> {
        let rc = unsafe { (self.lib.remote_handle64_invoke)(handle, sc, args.as_mut_ptr()) };
        if rc == 0 {
            Ok(())
        } else if rc == -110 || rc == 0x2000_0007_u32 as i32 {
            Err(EngineError::Timeout)
        } else if rc == -19 || rc == -5 {
            Err(EngineError::DeviceLost)
        } else {
            Err(EngineError::Failed(format!(
                "remote_handle64_invoke failed (rc=0x{:x})",
                rc
            )))
        }
    }

    fn live_buffers(&self) -> usize {
        self.live_buffers.load(std::sync::atomic::Ordering::Relaxed)
    }

    fn live_bytes(&self) -> usize {
        self.live_bytes.load(std::sync::atomic::Ordering::Relaxed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_library_returns_clean_error() {
        let res = probe_sonames(&[c"libvoxasr_nonexistent_cdsprpc_probe.so"]);
        assert!(!res.loaded);
        assert!(res.soname.is_none());
        assert!(res.error.is_some());
    }

    #[test]
    fn remote_scalars_bit_packing_matches_qualcomm_abi() {
        let sc = remote_scalars_makex(0, 1, 5, 3, 0, 0);
        assert_eq!(remote_scalars_method(sc), 1);
        assert_eq!(remote_scalars_inbufs(sc), 5);
        assert_eq!(remote_scalars_outbufs(sc), 3);
        assert_eq!(sc, (1 << 24) | (5 << 16) | (3 << 8));
    }

    #[test]
    fn decode_dsp_arch_bcd_values() {
        assert_eq!(decode_dsp_arch_bcd(0x73), 73);
        assert_eq!(decode_dsp_arch_bcd(0x75), 75);
        assert_eq!(decode_dsp_arch_bcd(0x79), 79);
        assert_eq!(decode_dsp_arch_bcd(0x0000_0073), 73);
    }
}
