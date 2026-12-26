//! Dynamic (`dlopen`) probe for Qualcomm's FastRPC userspace library
//! (`libcdsprpc.so` / `libcdsprpc.so.1`).
//!
//! Never links against `libcdsprpc` at build time so binaries built with
//! `voxasr-hexagon` run cleanly on non-Snapdragon ARM64 hosts (Raspberry Pi,
//! AWS Graviton, NVIDIA DGX Spark, etc.) and x86-64 hosts alike.

use std::ffi::CStr;

/// Candidate shared library names for the Qualcomm cDSP FastRPC runtime.
pub const CANDIDATE_SONAMES: [&CStr; 2] = [c"libcdsprpc.so", c"libcdsprpc.so.1"];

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
            // Clear any prior dlerror state before calling dlopen.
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
                let msg = unsafe { CStr::from_ptr(err_ptr) }.to_string_lossy().into_owned();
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
            error: Some(String::from("libcdsprpc dynamic loading is only supported on Linux")),
        }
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
}
