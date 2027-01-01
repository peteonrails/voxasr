//! Freshness and host-ABI parity tests for the Hexagon DSP skeleton
//! (`dsp/voxasr_htp_skel.c` and prebuilt `dsp/libvoxasr_htp_v{73,75,79}.so`).

use std::process::Command;

#[test]
fn committed_dsp_skels_are_fresh() {
    let have_lld = Command::new("ld.lld")
        .arg("--version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false);
    let have_hexagon_clang = Command::new("clang")
        .args([
            "--target=hexagon-unknown-none-elf",
            "-mv73",
            "-mhvx",
            "-mhvx-length=128b",
            "-x",
            "c",
            "-fsyntax-only",
            "-",
        ])
        .stdin(std::process::Stdio::null())
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false);

    if !have_lld || !have_hexagon_clang {
        eprintln!("clang (hexagon target) or ld.lld not found: Hexagon DSP freshness not checked");
        return;
    }

    let script = concat!(env!("CARGO_MANIFEST_DIR"), "/build-dsp.sh");
    let out = Command::new("sh")
        .arg(script)
        .arg("--check")
        .output()
        .expect("run build-dsp.sh");
    assert!(
        out.status.success(),
        "stale Hexagon DSP skels:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
}

/// Compile `dsp/voxasr_htp_skel.c` as a host shared object and drive its real
/// `voxasr_htp_skel_invoke` C entrypoint through `HexagonContext` + `HexagonOps`
/// on the full `voxasr_core::selftest` parity suite against portable `CpuOps`.
#[cfg(target_os = "linux")]
#[test]
fn host_compiled_c_skel_matches_cpu_selftest() {
    use std::alloc::{alloc_zeroed, dealloc, Layout};
    use std::ffi::{c_char, c_int, c_void, CString};
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;
    use voxasr_core::cpu::{CpuLoader, CpuOps};
    use voxasr_core::kernels::PORTABLE;
    use voxasr_core::ops::EngineError;
    use voxasr_core::par::{Parallel, Scoped};
    use voxasr_core::selftest;
    use voxasr_hexagon::abi;
    use voxasr_hexagon::fastrpc::{
        FastRpcTransport, InvokeBuf, SessionHandle, TransportBuf, TransportBufKind,
    };
    use voxasr_hexagon::{HexagonContext, HexagonLoader, HexagonOps};

    let have_clang = Command::new("clang")
        .arg("--version")
        .output()
        .map(|o| o.status.success())
        .unwrap_or(false);
    if !have_clang {
        eprintln!("clang not found: host C skel parity not checked");
        return;
    }

    let so_path = PathBuf::from(format!(
        "{}/voxasr_htp_host_skel_{}.so",
        std::env::temp_dir().display(),
        std::process::id()
    ));
    let manifest = env!("CARGO_MANIFEST_DIR");
    let compile = Command::new("clang")
        .args([
            "-std=c11",
            "-O2",
            "-shared",
            "-fPIC",
            "-Wall",
            "-Wextra",
            "-Werror",
            &format!("-I{}/dsp", manifest),
            &format!("{}/dsp/voxasr_htp_skel.c", manifest),
            "-o",
            so_path.to_str().unwrap(),
        ])
        .output()
        .expect("compile host C skel");
    assert!(
        compile.status.success(),
        "host C skel compile failed:\n{}",
        String::from_utf8_lossy(&compile.stderr)
    );

    #[link(name = "dl")]
    extern "C" {
        fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        fn dlclose(handle: *mut c_void) -> c_int;
    }

    let c_path = CString::new(so_path.to_str().unwrap()).unwrap();
    let dl = unsafe { dlopen(c_path.as_ptr(), 2) };
    assert!(!dl.is_null(), "dlopen host C skel failed");
    let p_invoke = unsafe { dlsym(dl, c"voxasr_htp_skel_invoke".as_ptr()) };
    assert!(!p_invoke.is_null(), "missing voxasr_htp_skel_invoke");
    #[allow(clippy::missing_transmute_annotations)]
    let skel_invoke: unsafe extern "C" fn(u32, *mut InvokeBuf) -> i32 =
        unsafe { std::mem::transmute(p_invoke) };

    struct HostCSkelTransport {
        invoke_fn: unsafe extern "C" fn(u32, *mut InvokeBuf) -> i32,
        live_bufs: AtomicUsize,
        live_bytes: AtomicUsize,
    }
    unsafe impl Send for HostCSkelTransport {}
    unsafe impl Sync for HostCSkelTransport {}

    impl FastRpcTransport for HostCSkelTransport {
        fn name(&self) -> &str {
            "host-c-skel"
        }
        fn open_session(&self, arch: u32) -> Result<SessionHandle, EngineError> {
            Ok(SessionHandle {
                handle: 1,
                dsp_arch: arch,
                uses_handle_uri: false,
                skel_path: None,
            })
        }
        fn close_session(&self, _handle: u64) {}
        fn alloc_buffer(&self, len: usize, persistent: bool) -> Result<TransportBuf, EngineError> {
            let alloc_len = (len.max(abi::HVX_ALIGN) + 4095) & !4095;
            let layout = Layout::from_size_align(alloc_len, abi::HVX_ALIGN).unwrap();
            let ptr = unsafe { alloc_zeroed(layout) };
            self.live_bufs.fetch_add(1, Ordering::Relaxed);
            self.live_bytes.fetch_add(alloc_len, Ordering::Relaxed);
            Ok(TransportBuf {
                ptr,
                len,
                alloc_len,
                fd: -1,
                registered: false,
                mapped_persistent: persistent,
                kind: TransportBufKind::MockHeap,
            })
        }
        fn free_buffer(&self, buf: TransportBuf) {
            let layout = Layout::from_size_align(buf.alloc_len, abi::HVX_ALIGN).unwrap();
            unsafe { dealloc(buf.ptr, layout) };
            self.live_bufs.fetch_sub(1, Ordering::Relaxed);
            self.live_bytes.fetch_sub(buf.alloc_len, Ordering::Relaxed);
        }
        fn invoke(&self, _handle: u64, sc: u32, args: &mut [InvokeBuf]) -> Result<(), EngineError> {
            let rc = unsafe { (self.invoke_fn)(sc, args.as_mut_ptr()) };
            if rc == 0 {
                Ok(())
            } else {
                Err(EngineError::Failed(format!("C skel returned {}", rc)))
            }
        }
        fn live_buffers(&self) -> usize {
            self.live_bufs.load(Ordering::Relaxed)
        }
        fn live_bytes(&self) -> usize {
            self.live_bytes.load(Ordering::Relaxed)
        }
    }

    let par: Arc<dyn Parallel> = Arc::new(Scoped(2));
    let mut cpu_loader = CpuLoader::new(Arc::clone(&par));
    let cpu_tw = selftest::build_weights(&mut cpu_loader, true).unwrap();
    let mut cpu_ops = CpuOps::new(cpu_loader.finish(), &PORTABLE, Arc::clone(&par));
    let reference = selftest::run(&mut cpu_ops, &cpu_tw).unwrap();

    let transport = Arc::new(HostCSkelTransport {
        invoke_fn: skel_invoke,
        live_bufs: AtomicUsize::new(0),
        live_bytes: AtomicUsize::new(0),
    });
    let ctx = HexagonContext::open_with_transport(
        Arc::clone(&transport) as Arc<dyn FastRpcTransport>,
        "Host C Skel",
        73,
    )
    .expect("open host C skel");
    let mut loader = HexagonLoader::new(Arc::clone(&ctx));
    let tw = selftest::build_weights(&mut loader, true).unwrap();
    let weights = loader.finish().unwrap();
    let mut ops = HexagonOps::new(weights, &PORTABLE, par).unwrap();
    let got = selftest::run(&mut ops, &tw).unwrap();

    let mut failures = Vec::new();
    for (name, err, tol) in selftest::compare(&reference, &got) {
        if err > tol || err.is_nan() {
            failures.push(format!("{}: rel_err={:.3e} > tol={:.3e}", name, err, tol));
        }
    }
    assert!(
        failures.is_empty(),
        "Host C skel parity failures:\n{}",
        failures.join("\n")
    );

    drop(ops);
    drop(ctx);
    assert_eq!(transport.live_buffers(), 0);
    assert_eq!(transport.live_bytes(), 0);

    unsafe {
        dlclose(dl);
    }
    let _ = std::fs::remove_file(&so_path);
}
