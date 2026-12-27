//! Dynamic (`dlopen`) probe for Apple's Metal framework on macOS.
//!
//! Never links against `-framework Metal` or `-framework Foundation` at build
//! time so binaries built with `voxasr-metal` compile cleanly with zero
//! external crates on Linux, Windows, and macOS alike. On macOS, it loads
//! `Metal.framework` and `libobjc.A.dylib` dynamically and queries the system
//! default `MTLDevice` via `MTLCreateSystemDefaultDevice` and `objc_msgSend`.

use std::ffi::CStr;

/// Candidate paths for Apple's Metal framework on macOS.
pub const CANDIDATE_FRAMEWORKS: [&CStr; 1] =
    [c"/System/Library/Frameworks/Metal.framework/Metal"];

/// Metal GPU family tier probed from `MTLDevice::supportsFamily:`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub enum MetalGpuFamily {
    #[default]
    Unknown,
    /// Intel / AMD Mac GPU (MTLGPUFamilyMac2 = 2002).
    Mac2,
    /// Apple Silicon M1 generation (MTLGPUFamilyApple7 = 1007).
    Apple7,
    /// Apple Silicon M2 generation (MTLGPUFamilyApple8 = 1008).
    Apple8,
    /// Apple Silicon M3 / M4+ generation (MTLGPUFamilyApple9 = 1009).
    Apple9,
}

impl MetalGpuFamily {
    pub fn as_str(self) -> &'static str {
        match self {
            MetalGpuFamily::Unknown => "unknown",
            MetalGpuFamily::Mac2 => "Mac2",
            MetalGpuFamily::Apple7 => "Apple7",
            MetalGpuFamily::Apple8 => "Apple8",
            MetalGpuFamily::Apple9 => "Apple9",
        }
    }

    /// Apple7+ (M1 and newer) supports `simdgroup_matrix` 8x8 MMA ops used
    /// for high-throughput quantized matmuls.
    pub fn supports_simdgroup_matrix(self) -> bool {
        matches!(
            self,
            MetalGpuFamily::Apple7 | MetalGpuFamily::Apple8 | MetalGpuFamily::Apple9
        )
    }
}

/// Result of dynamically probing Apple's Metal framework and system default
/// `MTLDevice`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MetalProbeResult {
    pub framework_loaded: bool,
    pub framework_path: Option<String>,
    pub framework_error: Option<String>,
    pub device_name: Option<String>,
    pub registry_id: Option<u64>,
    pub unified_memory: bool,
    pub low_power: bool,
    pub headless: bool,
    pub recommended_max_working_set_bytes: u64,
    pub gpu_family: MetalGpuFamily,
}

/// Probe Apple's Metal framework and query `MTLCreateSystemDefaultDevice()`
/// on macOS. Returns an empty/unloaded result on non-macOS hosts.
pub fn probe_metal() -> MetalProbeResult {
    probe_framework_paths(&CANDIDATE_FRAMEWORKS)
}

/// Probe an arbitrary list of Metal framework paths via `dlopen`.
pub fn probe_framework_paths(paths: &[&CStr]) -> MetalProbeResult {
    #[cfg(target_os = "macos")]
    {
        probe_macos_frameworks(paths)
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = paths;
        MetalProbeResult {
            framework_loaded: false,
            framework_path: None,
            framework_error: Some(String::from("Metal is only supported on macOS")),
            ..MetalProbeResult::default()
        }
    }
}

#[cfg(target_os = "macos")]
fn probe_macos_frameworks(paths: &[&CStr]) -> MetalProbeResult {
    use std::ffi::{c_char, c_int, c_void};
    use std::sync::Mutex;

    // MTLGPUFamily enum raw values (Metal/MTLDevice.h).
    const MTL_GPU_FAMILY_APPLE7: isize = 1007;
    const MTL_GPU_FAMILY_APPLE8: isize = 1008;
    const MTL_GPU_FAMILY_APPLE9: isize = 1009;
    const MTL_GPU_FAMILY_MAC2: isize = 2002;

    const RTLD_LAZY: c_int = 0x1;
    const RTLD_LOCAL: c_int = 0x4;

    extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        fn dlclose(handle: *mut c_void) -> c_int;
        fn dlerror() -> *const c_char;
    }

    static DL_LOCK: Mutex<()> = Mutex::new(());
    let _guard = match DL_LOCK.lock() {
        Ok(g) => g,
        Err(p) => p.into_inner(),
    };

    let mut metal_handle: *mut c_void = std::ptr::null_mut();
    let mut loaded_path: Option<String> = None;
    let mut last_err: Option<String> = None;

    for &path in paths {
        unsafe {
            let _ = dlerror();
        }
        let handle = unsafe { dlopen(path.as_ptr(), RTLD_LAZY | RTLD_LOCAL) };
        if !handle.is_null() {
            metal_handle = handle;
            loaded_path = Some(path.to_string_lossy().into_owned());
            break;
        }
        let err_ptr = unsafe { dlerror() };
        if !err_ptr.is_null() {
            last_err = Some(unsafe { CStr::from_ptr(err_ptr) }.to_string_lossy().into_owned());
        }
    }

    if metal_handle.is_null() {
        return MetalProbeResult {
            framework_loaded: false,
            framework_path: None,
            framework_error: last_err.or_else(|| Some(String::from("Metal.framework not found"))),
            ..MetalProbeResult::default()
        };
    }

    let create_sym = unsafe { dlsym(metal_handle, c"MTLCreateSystemDefaultDevice".as_ptr()) };
    if create_sym.is_null() {
        unsafe {
            dlclose(metal_handle);
        }
        return MetalProbeResult {
            framework_loaded: true,
            framework_path: loaded_path,
            framework_error: Some(String::from("MTLCreateSystemDefaultDevice symbol not found")),
            ..MetalProbeResult::default()
        };
    }

    let create_fn: extern "C" fn() -> *mut c_void = unsafe { std::mem::transmute(create_sym) };
    let device = create_fn();
    if device.is_null() {
        unsafe {
            dlclose(metal_handle);
        }
        return MetalProbeResult {
            framework_loaded: true,
            framework_path: loaded_path,
            framework_error: Some(String::from("MTLCreateSystemDefaultDevice returned null")),
            ..MetalProbeResult::default()
        };
    }

    let objc_handle = unsafe { dlopen(c"/usr/lib/libobjc.A.dylib".as_ptr(), RTLD_LAZY | RTLD_LOCAL) };
    if objc_handle.is_null() {
        unsafe {
            dlclose(metal_handle);
        }
        return MetalProbeResult {
            framework_loaded: true,
            framework_path: loaded_path,
            framework_error: Some(String::from("libobjc.A.dylib not found")),
            ..MetalProbeResult::default()
        };
    }

    let sel_reg_sym = unsafe { dlsym(objc_handle, c"sel_registerName".as_ptr()) };
    let msg_send_sym = unsafe { dlsym(objc_handle, c"objc_msgSend".as_ptr()) };

    let mut result = MetalProbeResult {
        framework_loaded: true,
        framework_path: loaded_path,
        ..MetalProbeResult::default()
    };

    if !sel_reg_sym.is_null() && !msg_send_sym.is_null() {
        let sel_register: extern "C" fn(*const c_char) -> *mut c_void =
            unsafe { std::mem::transmute(sel_reg_sym) };
        let msg_ptr: extern "C" fn(*mut c_void, *mut c_void) -> *mut c_void =
            unsafe { std::mem::transmute(msg_send_sym) };
        let msg_bool: extern "C" fn(*mut c_void, *mut c_void) -> bool =
            unsafe { std::mem::transmute(msg_send_sym) };
        let msg_u64: extern "C" fn(*mut c_void, *mut c_void) -> u64 =
            unsafe { std::mem::transmute(msg_send_sym) };
        let msg_supports_family: extern "C" fn(*mut c_void, *mut c_void, isize) -> bool =
            unsafe { std::mem::transmute(msg_send_sym) };
        let msg_void: extern "C" fn(*mut c_void, *mut c_void) =
            unsafe { std::mem::transmute(msg_send_sym) };

        let sel_name = sel_register(c"name".as_ptr());
        let sel_utf8 = sel_register(c"UTF8String".as_ptr());
        let ns_name = msg_ptr(device, sel_name);
        if !ns_name.is_null() {
            let cstr_ptr = msg_ptr(ns_name, sel_utf8) as *const c_char;
            if !cstr_ptr.is_null() {
                let s = unsafe { CStr::from_ptr(cstr_ptr) }.to_string_lossy().into_owned();
                if !s.is_empty() {
                    result.device_name = Some(s);
                }
            }
        }

        result.registry_id = Some(msg_u64(device, sel_register(c"registryID".as_ptr())));
        result.unified_memory = msg_bool(device, sel_register(c"hasUnifiedMemory".as_ptr()));
        result.low_power = msg_bool(device, sel_register(c"isLowPower".as_ptr()));
        result.headless = msg_bool(device, sel_register(c"isHeadless".as_ptr()));
        result.recommended_max_working_set_bytes =
            msg_u64(device, sel_register(c"recommendedMaxWorkingSetSize".as_ptr()));

        let sel_family = sel_register(c"supportsFamily:".as_ptr());
        result.gpu_family = if msg_supports_family(device, sel_family, MTL_GPU_FAMILY_APPLE9) {
            MetalGpuFamily::Apple9
        } else if msg_supports_family(device, sel_family, MTL_GPU_FAMILY_APPLE8) {
            MetalGpuFamily::Apple8
        } else if msg_supports_family(device, sel_family, MTL_GPU_FAMILY_APPLE7) {
            MetalGpuFamily::Apple7
        } else if msg_supports_family(device, sel_family, MTL_GPU_FAMILY_MAC2) {
            MetalGpuFamily::Mac2
        } else {
            MetalGpuFamily::Unknown
        };

        msg_void(device, sel_register(c"release".as_ptr()));
    }

    unsafe {
        dlclose(objc_handle);
        dlclose(metal_handle);
    }

    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn non_macos_probe_reports_clean_error() {
        #[cfg(not(target_os = "macos"))]
        {
            let res = probe_framework_paths(&[c"/nonexistent/Metal.framework/Metal"]);
            assert!(!res.framework_loaded);
            assert!(res.framework_path.is_none());
            assert!(res.framework_error.is_some());
        }
    }

    #[test]
    fn gpu_family_simdgroup_matrix_tiers() {
        assert!(!MetalGpuFamily::Unknown.supports_simdgroup_matrix());
        assert!(!MetalGpuFamily::Mac2.supports_simdgroup_matrix());
        assert!(MetalGpuFamily::Apple7.supports_simdgroup_matrix());
        assert!(MetalGpuFamily::Apple8.supports_simdgroup_matrix());
        assert!(MetalGpuFamily::Apple9.supports_simdgroup_matrix());
    }
}
