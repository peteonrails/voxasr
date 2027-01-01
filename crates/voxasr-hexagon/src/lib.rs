//! Qualcomm Hexagon NPU (cDSP / FastRPC) discovery and HVX execution backend.
//!
//! On `aarch64-linux` Snapdragon X laptops (X Elite, X Plus, X), the Linux
//! kernel exposes the Hexagon compute DSP through:
//! - `/dev/fastrpc-cdsp` (or `/dev/fastrpc-cdsp-secure`)
//! - `/dev/dma_heap/system` (standard Linux DMA-BUF heap)
//! - `/sys/class/remoteproc/remoteproc*/name` (and `firmware`/`state`)
//! - `/sys/devices/soc0/{family,machine,soc_id}`
//!
//! Userspace submits batched HVX workloads via Qualcomm's `libcdsprpc.so` /
//! `libcdsprpc.so.1`, loaded dynamically via `dlopen` (zero link-time
//! dependency, zero `libcdsprpc` in `DT_NEEDED`). Non-Snapdragon ARM64 hosts
//! (Raspberry Pi, AWS Graviton, NVIDIA DGX Spark) and non-ARM64 hosts cleanly
//! report `None`.
//!
//! Auto-selection (`Choice::Auto`) stays on CPU (`neon-i8mm`) by default until
//! Snapdragon X hardware evaluation gates pass (`auto_eligible()`), while
//! explicit selection (`Choice::Hexagon` / `--device hexagon` / `device = "hexagon"`)
//! runs directly on the Hexagon cDSP whenever the driver stack is usable.

pub mod abi;
pub mod ctx;
pub mod fastrpc;
pub mod mock;
pub mod ops;

pub use ctx::{DspHandshake, HexagonBuffer, HexagonContext};
pub use fastrpc::{FastRpcTransport, LibProbeResult};
pub use ops::{HexagonLoader, HexagonOps, HexagonSessionStats, HexagonWeights};

use std::fs::{self, OpenOptions};
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

/// Filesystem roots probed during Hexagon discovery.
///
/// Injectable so detection logic can be unit-tested on any host architecture
/// (including `x86_64` CI) without touching `/dev` or `/sys`.
#[derive(Clone, Debug)]
pub struct ProbePaths {
    pub dev_dir: PathBuf,
    pub remoteproc_dir: PathBuf,
    pub soc0_dir: PathBuf,
}

impl ProbePaths {
    /// Standard Linux kernel device and sysfs roots.
    pub fn system() -> Self {
        Self {
            dev_dir: PathBuf::from("/dev"),
            remoteproc_dir: PathBuf::from("/sys/class/remoteproc"),
            soc0_dir: PathBuf::from("/sys/devices/soc0"),
        }
    }
}

/// Probed kernel, device-node, DSP skeleton, and userspace-runtime capabilities
/// for a Qualcomm Hexagon cDSP.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct HexagonCaps {
    /// `/sys/devices/soc0/family` (e.g. `"Snapdragon"`).
    pub soc_family: Option<String>,
    /// `/sys/devices/soc0/machine` (e.g. `"X1E80100"`, `"X1P42100"`).
    pub soc_machine: Option<String>,
    /// `/sys/devices/soc0/soc_id` (e.g. `"605"`).
    pub soc_id: Option<String>,
    /// Matching `/sys/class/remoteproc/remoteproc*/name` entry for cDSP/Hexagon.
    pub remoteproc_name: Option<String>,
    /// `/sys/class/remoteproc/remoteproc*/state` (e.g. `"running"`, `"offline"`).
    pub remoteproc_state: Option<String>,
    /// FastRPC device node (`/dev/fastrpc-cdsp` or `/dev/fastrpc-cdsp-secure`).
    pub fastrpc_node: Option<PathBuf>,
    /// True when the FastRPC node exists and can be opened read/write.
    pub fastrpc_accessible: bool,
    /// Error encountered when opening the FastRPC node (e.g. permission denied).
    pub fastrpc_error: Option<String>,
    /// DMA-BUF heap device node (`/dev/dma_heap/system`), if present.
    pub dma_heap_node: Option<PathBuf>,
    /// True when the DMA-BUF heap node can be opened read/write.
    pub dma_heap_accessible: bool,
    /// Error encountered when opening the DMA-BUF heap node, if any.
    pub dma_heap_error: Option<String>,
    /// True when `libcdsprpc.so` or `libcdsprpc.so.1` could be `dlopen`'d.
    pub libcdsprpc_loaded: bool,
    /// Which `libcdsprpc` soname loaded, if any.
    pub libcdsprpc_soname: Option<String>,
    /// Error from `dlopen` when `libcdsprpc` could not be loaded.
    pub libcdsprpc_error: Option<String>,
    /// Target Hexagon cDSP ISA version (`73`, `75`, or `79`).
    pub dsp_arch: Option<u32>,
    /// True when a valid Hexagon HVX DSP skeleton `.so` is available (on-disk or embedded).
    pub skel_available: bool,
    /// Installed on-disk path of the DSP skeleton, if found outside the embedded copy.
    pub skel_path: Option<PathBuf>,
    /// True when HVX execution kernels are built into this crate.
    pub kernels_implemented: bool,
    /// Whether `Choice::Auto` may select Hexagon automatically without explicit opt-in.
    /// Kept `false` until Snapdragon X hardware evaluation gates confirm a speedup
    /// over `voxasr-arm` (`neon-i8mm`); override with `VOXASR_HEXAGON_AUTO=1`.
    pub auto_eligible: bool,
}

/// A discovered Qualcomm Hexagon NPU / cDSP device.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HexagonDevice {
    /// Human-readable device name.
    pub name: String,
    /// Classified Snapdragon SoC label, if identified from `soc0`.
    pub soc: Option<String>,
    /// Probed driver, permission, and library capabilities.
    pub caps: HexagonCaps,
    /// Why voxasr cannot execute on this NPU yet (mirrors `DeviceDesc::missing`).
    pub missing: Option<String>,
}

impl HexagonDevice {
    /// True when both the FastRPC kernel node (accessible R/W) and
    /// `libcdsprpc` userspace library are ready.
    pub fn driver_ready(&self) -> bool {
        self.caps.fastrpc_node.is_some()
            && self.caps.fastrpc_accessible
            && self.caps.libcdsprpc_loaded
    }

    /// True when voxasr can execute models on this device (when explicitly
    /// requested via `Choice::Hexagon`, or automatically if `auto_eligible()`).
    pub fn is_usable(&self) -> bool {
        self.missing.is_none()
    }

    /// True when `Choice::Auto` is permitted to select this device without
    /// explicit `device = "hexagon"` opt-in.
    pub fn auto_eligible(&self) -> bool {
        self.is_usable()
            && (self.caps.auto_eligible
                || std::env::var("VOXASR_HEXAGON_AUTO").is_ok_and(|v| v == "1"))
    }

    /// Concise diagnostic summary for `voxasr --list-devices` and
    /// `voxtype info accel`.
    pub fn status_summary(&self) -> String {
        let mut parts: Vec<String> = Vec::new();
        match &self.caps.fastrpc_node {
            Some(node) if self.caps.fastrpc_accessible => {
                parts.push(format!("fastrpc: {} (ok)", node.display()));
            }
            Some(node) => {
                parts.push(format!("fastrpc: {} (inaccessible)", node.display()));
            }
            None => {
                parts.push(String::from("fastrpc: missing"));
            }
        }
        if let Some(heap) = &self.caps.dma_heap_node {
            if self.caps.dma_heap_accessible {
                parts.push(format!("dma_heap: {} (ok)", heap.display()));
            } else {
                parts.push(format!("dma_heap: {} (inaccessible)", heap.display()));
            }
        }
        if let Some(soname) = &self.caps.libcdsprpc_soname {
            parts.push(format!("libcdsprpc: {}", soname));
        } else {
            parts.push(String::from("libcdsprpc: missing"));
        }
        if let Some(arch) = self.caps.dsp_arch {
            let skel_desc = match &self.caps.skel_path {
                Some(p) => format!("v{} skel: {}", arch, p.display()),
                None if self.caps.skel_available => format!("v{} skel: embedded", arch),
                None => format!("v{} skel: missing", arch),
            };
            parts.push(skel_desc);
        }
        if let Some(rproc) = &self.caps.remoteproc_name {
            match &self.caps.remoteproc_state {
                Some(state) => parts.push(format!("remoteproc: {} ({})", rproc, state)),
                None => parts.push(format!("remoteproc: {}", rproc)),
            }
        }
        if let Some(soc_id) = &self.caps.soc_id {
            parts.push(format!("soc_id: {}", soc_id));
        }
        parts.join(", ")
    }
}

/// Detect a Qualcomm Hexagon NPU on the running system.
///
/// Only probes on `aarch64-linux`; returns `None` on all other targets.
/// Never links against `libcdsprpc` at build time and returns `None` on
/// non-Snapdragon ARM64 machines (Raspberry Pi, AWS Graviton, DGX Spark).
pub fn detect() -> Option<HexagonDevice> {
    #[cfg(all(target_os = "linux", target_arch = "aarch64"))]
    {
        probe_with(&ProbePaths::system(), fastrpc::probe_libcdsprpc)
    }
    #[cfg(not(all(target_os = "linux", target_arch = "aarch64")))]
    {
        None
    }
}

/// Probe for a Hexagon NPU using custom filesystem roots and library probe.
///
/// Returns `None` when no Hexagon hardware indicators are present (no FastRPC
/// node, no `cdsp`/`hexagon` remoteproc, and no Snapdragon SoC in `soc0`).
pub fn probe_with<F>(paths: &ProbePaths, lib_probe: F) -> Option<HexagonDevice>
where
    F: FnOnce() -> LibProbeResult,
{
    let soc_family = read_trimmed(&paths.soc0_dir.join("family"));
    let soc_machine = read_trimmed(&paths.soc0_dir.join("machine"));
    let soc_id = read_trimmed(&paths.soc0_dir.join("soc_id"));
    let soc = classify_snapdragon_soc(soc_family.as_deref(), soc_machine.as_deref());

    let (remoteproc_name, remoteproc_state) = find_cdsp_remoteproc(&paths.remoteproc_dir);
    let (fastrpc_node, fastrpc_accessible, fastrpc_error) = probe_fastrpc(&paths.dev_dir);

    let hardware_present = fastrpc_node.is_some() || remoteproc_name.is_some() || soc.is_some();
    if !hardware_present {
        return None;
    }

    let (dma_heap_node, dma_heap_accessible, dma_heap_error) =
        fastrpc::probe_dma_heap(&paths.dev_dir);
    let lib = lib_probe();
    let dsp_arch = abi::infer_dsp_arch(soc_machine.as_deref());
    let skel_path = abi::find_skel_on_disk(dsp_arch);
    let skel_available = skel_path.is_some()
        || abi::validate_skel_elf(abi::embedded_skel(dsp_arch), dsp_arch).is_ok();

    let caps = HexagonCaps {
        soc_family,
        soc_machine,
        soc_id,
        remoteproc_name,
        remoteproc_state,
        fastrpc_node,
        fastrpc_accessible,
        fastrpc_error,
        dma_heap_node,
        dma_heap_accessible,
        dma_heap_error,
        libcdsprpc_loaded: lib.loaded,
        libcdsprpc_soname: lib.soname,
        libcdsprpc_error: lib.error,
        dsp_arch: Some(dsp_arch),
        skel_available,
        skel_path,
        kernels_implemented: true,
        auto_eligible: false,
    };

    let missing = missing_reason(&caps);
    let name = match &soc {
        Some(label) => format!("Qualcomm Hexagon NPU ({})", label),
        None => String::from("Qualcomm Hexagon cDSP"),
    };

    Some(HexagonDevice {
        name,
        soc,
        caps,
        missing,
    })
}

fn missing_reason(caps: &HexagonCaps) -> Option<String> {
    if caps.fastrpc_node.is_none() {
        return Some(String::from(
            "no /dev/fastrpc-cdsp device node (missing qcom_fastrpc kernel driver)",
        ));
    }
    if !caps.fastrpc_accessible {
        return Some(
            caps.fastrpc_error
                .clone()
                .unwrap_or_else(|| String::from("cannot open FastRPC device node")),
        );
    }
    if matches!(caps.remoteproc_state.as_deref(), Some("offline")) {
        return Some(String::from("Hexagon cDSP remoteproc is offline"));
    }
    if !caps.libcdsprpc_loaded {
        return Some(String::from(
            "libcdsprpc.so not found (install Qualcomm FastRPC userspace runtime)",
        ));
    }
    if !caps.skel_available {
        return Some(String::from("Hexagon HVX DSP skeleton library unavailable"));
    }
    if !caps.kernels_implemented {
        return Some(String::from(
            "Hexagon HVX/HTP kernels not yet implemented; falling back to CPU (neon-i8mm)",
        ));
    }
    None
}

/// Classify a Qualcomm Snapdragon SoC from `/sys/devices/soc0/{family,machine}`.
pub fn classify_snapdragon_soc(family: Option<&str>, machine: Option<&str>) -> Option<String> {
    let machine_trim = machine.map(str::trim).filter(|s| !s.is_empty());
    let family_trim = family.map(str::trim).filter(|s| !s.is_empty());

    if let Some(m) = machine_trim {
        let upper = m.to_ascii_uppercase();
        if upper.starts_with("X1E") {
            return Some(format!("Snapdragon X Elite ({})", m));
        }
        if upper.starts_with("X1P") {
            return Some(format!("Snapdragon X Plus ({})", m));
        }
        if upper.starts_with("X1-") || upper.starts_with("X12") {
            return Some(format!("Snapdragon X ({})", m));
        }
        if upper.starts_with("X2E") {
            return Some(format!("Snapdragon X2 Elite ({})", m));
        }
        if upper.starts_with("X2P") {
            return Some(format!("Snapdragon X2 Plus ({})", m));
        }
        if upper.starts_with("SC8280") {
            return Some(format!("Snapdragon 8cx Gen 3 ({})", m));
        }
    }

    if let Some(f) = family_trim {
        let lower = f.to_ascii_lowercase();
        if lower.contains("snapdragon") || lower.contains("qualcomm") {
            return Some(match machine_trim {
                Some(m) => format!("{} ({})", f, m),
                None => f.to_string(),
            });
        }
    }

    None
}

fn read_trimmed(path: &Path) -> Option<String> {
    let text = fs::read_to_string(path).ok()?;
    let trimmed = text.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

fn is_cdsp_token(s: &str) -> bool {
    let lower = s.to_ascii_lowercase();
    lower.contains("cdsp") || lower.contains("hexagon")
}

fn find_cdsp_remoteproc(remoteproc_dir: &Path) -> (Option<String>, Option<String>) {
    let Ok(entries) = fs::read_dir(remoteproc_dir) else {
        return (None, None);
    };
    let mut dirs: Vec<PathBuf> = entries
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("remoteproc"))
        })
        .collect();
    dirs.sort();

    for dir in dirs {
        let name = read_trimmed(&dir.join("name"));
        let firmware = read_trimmed(&dir.join("firmware"));
        let matched = name.as_deref().is_some_and(is_cdsp_token)
            || firmware.as_deref().is_some_and(is_cdsp_token);
        if matched {
            let label = name.or(firmware);
            let state = read_trimmed(&dir.join("state"));
            return (label, state);
        }
    }
    (None, None)
}

fn probe_fastrpc(dev_dir: &Path) -> (Option<PathBuf>, bool, Option<String>) {
    const NODES: [&str; 2] = ["fastrpc-cdsp", "fastrpc-cdsp-secure"];
    for node_name in NODES {
        let path = dev_dir.join(node_name);
        if !path.exists() {
            continue;
        }
        match OpenOptions::new().read(true).write(true).open(&path) {
            Ok(_) => return (Some(path), true, None),
            Err(e) if e.kind() == ErrorKind::PermissionDenied => {
                let msg = format!(
                    "permission denied on {} (add user to fastrpc/video/render group or install udev rule)",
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

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

    struct TempTree {
        root: PathBuf,
        paths: ProbePaths,
    }

    impl TempTree {
        fn new(label: &str) -> Self {
            let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
            let root = std::env::temp_dir().join(format!(
                "voxasr-hexagon-test-{}-{}-{}",
                std::process::id(),
                id,
                label
            ));
            let dev_dir = root.join("dev");
            let remoteproc_dir = root.join("sys/class/remoteproc");
            let soc0_dir = root.join("sys/devices/soc0");
            fs::create_dir_all(&dev_dir).unwrap();
            fs::create_dir_all(&remoteproc_dir).unwrap();
            fs::create_dir_all(&soc0_dir).unwrap();
            Self {
                root,
                paths: ProbePaths {
                    dev_dir,
                    remoteproc_dir,
                    soc0_dir,
                },
            }
        }

        fn write_soc(&self, family: Option<&str>, machine: Option<&str>, soc_id: Option<&str>) {
            if let Some(v) = family {
                fs::write(self.paths.soc0_dir.join("family"), format!("{}\n", v)).unwrap();
            }
            if let Some(v) = machine {
                fs::write(self.paths.soc0_dir.join("machine"), format!("{}\n", v)).unwrap();
            }
            if let Some(v) = soc_id {
                fs::write(self.paths.soc0_dir.join("soc_id"), format!("{}\n", v)).unwrap();
            }
        }

        fn add_remoteproc(
            &self,
            idx: usize,
            name: &str,
            state: Option<&str>,
            firmware: Option<&str>,
        ) {
            let dir = self.paths.remoteproc_dir.join(format!("remoteproc{}", idx));
            fs::create_dir_all(&dir).unwrap();
            fs::write(dir.join("name"), format!("{}\n", name)).unwrap();
            if let Some(s) = state {
                fs::write(dir.join("state"), format!("{}\n", s)).unwrap();
            }
            if let Some(fw) = firmware {
                fs::write(dir.join("firmware"), format!("{}\n", fw)).unwrap();
            }
        }

        fn add_fastrpc_node(&self, name: &str) -> PathBuf {
            let p = self.paths.dev_dir.join(name);
            fs::write(&p, b"").unwrap();
            p
        }

        fn add_dma_heap(&self, name: &str) -> PathBuf {
            let dir = self.paths.dev_dir.join("dma_heap");
            fs::create_dir_all(&dir).unwrap();
            let p = dir.join(name);
            fs::write(&p, b"").unwrap();
            p
        }
    }

    impl Drop for TempTree {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.root);
        }
    }

    fn lib_ok() -> LibProbeResult {
        LibProbeResult {
            loaded: true,
            soname: Some(String::from("libcdsprpc.so")),
            error: None,
        }
    }

    fn lib_missing() -> LibProbeResult {
        LibProbeResult {
            loaded: false,
            soname: None,
            error: Some(String::from(
                "libcdsprpc.so: cannot open shared object file",
            )),
        }
    }

    #[test]
    fn non_snapdragon_hosts_return_none_without_probing_lib() {
        let tree = TempTree::new("pi");
        tree.write_soc(Some("Broadcom"), Some("BCM2712"), Some("0"));
        tree.add_remoteproc(0, "v3d-dsp", Some("running"), None);

        let mut probed_lib = false;
        let dev = probe_with(&tree.paths, || {
            probed_lib = true;
            lib_ok()
        });
        assert!(dev.is_none());
        assert!(!probed_lib, "non-Snapdragon hosts should not invoke dlopen");
    }

    #[test]
    fn snapdragon_x_elite_full_stack_is_usable_and_opt_in_until_benchmarked() {
        let tree = TempTree::new("x1e-ready");
        tree.write_soc(Some("Snapdragon"), Some("X1E80100"), Some("605"));
        tree.add_remoteproc(
            0,
            "30000000.remoteproc",
            Some("running"),
            Some("qcom/x1e80100/adsp.mbn"),
        );
        tree.add_remoteproc(
            1,
            "qcom,x1e80100-cdsp-pas",
            Some("running"),
            Some("qcom/x1e80100/qccdsp8380.mbn"),
        );
        let node = tree.add_fastrpc_node("fastrpc-cdsp");
        let heap = tree.add_dma_heap("system");

        let dev =
            probe_with(&tree.paths, lib_ok).expect("should detect Snapdragon X Elite Hexagon");
        assert_eq!(dev.soc.as_deref(), Some("Snapdragon X Elite (X1E80100)"));
        assert!(dev.name.contains("Snapdragon X Elite (X1E80100)"));
        assert_eq!(dev.caps.soc_id.as_deref(), Some("605"));
        assert_eq!(dev.caps.dsp_arch, Some(73));
        assert!(dev.caps.skel_available);
        assert!(dev.caps.kernels_implemented);
        assert_eq!(
            dev.caps.remoteproc_name.as_deref(),
            Some("qcom,x1e80100-cdsp-pas")
        );
        assert_eq!(dev.caps.remoteproc_state.as_deref(), Some("running"));
        assert_eq!(dev.caps.fastrpc_node.as_deref(), Some(node.as_path()));
        assert_eq!(dev.caps.dma_heap_node.as_deref(), Some(heap.as_path()));
        assert!(dev.caps.fastrpc_accessible);
        assert!(dev.caps.dma_heap_accessible);
        assert!(dev.caps.libcdsprpc_loaded);
        assert!(dev.driver_ready());
        assert!(dev.is_usable(), "missing: {:?}", dev.missing);
        assert!(
            !dev.caps.auto_eligible,
            "auto stays gated until hardware benchmark verification"
        );
        let summary = dev.status_summary();
        assert!(summary.contains("fastrpc-cdsp (ok)"), "{}", summary);
        assert!(summary.contains("dma_heap:"), "{}", summary);
        assert!(summary.contains("libcdsprpc: libcdsprpc.so"), "{}", summary);
        assert!(summary.contains("v73 skel:"), "{}", summary);
    }

    #[test]
    fn snapdragon_x_plus_secure_fastrpc_and_missing_libcdsprpc() {
        let tree = TempTree::new("x1p-nolib");
        tree.write_soc(Some("Snapdragon"), Some("X1P42100"), Some("642"));
        tree.add_remoteproc(0, "hexagon-cdsp", Some("running"), None);
        tree.add_fastrpc_node("fastrpc-cdsp-secure");

        let dev = probe_with(&tree.paths, lib_missing).expect("should detect Snapdragon X Plus");
        assert_eq!(dev.soc.as_deref(), Some("Snapdragon X Plus (X1P42100)"));
        assert!(dev
            .caps
            .fastrpc_node
            .as_ref()
            .unwrap()
            .ends_with("fastrpc-cdsp-secure"));
        assert!(dev.caps.fastrpc_accessible);
        assert!(!dev.driver_ready());
        assert!(!dev.is_usable());
        let missing = dev.missing.as_deref().unwrap();
        assert!(missing.contains("libcdsprpc.so"), "{}", missing);
    }

    #[test]
    fn snapdragon_without_fastrpc_node_reports_missing_kernel_driver() {
        let tree = TempTree::new("x1e-nokernel");
        tree.write_soc(Some("Snapdragon"), Some("X1E78100"), Some("605"));

        let dev = probe_with(&tree.paths, lib_missing).expect("should detect Snapdragon SoC");
        assert!(dev.caps.fastrpc_node.is_none());
        assert!(!dev.driver_ready());
        let missing = dev.missing.as_deref().unwrap();
        assert!(missing.contains("fastrpc-cdsp"), "{}", missing);
    }

    #[test]
    fn fastrpc_permission_denied_is_reported_clearly() {
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;

            let tree = TempTree::new("perm-denied");
            tree.write_soc(Some("Snapdragon"), Some("X1E80100"), None);
            let node = tree.add_fastrpc_node("fastrpc-cdsp");
            fs::set_permissions(&node, fs::Permissions::from_mode(0o000)).unwrap();

            let denied = OpenOptions::new()
                .read(true)
                .write(true)
                .open(&node)
                .is_err();
            let dev = probe_with(&tree.paths, lib_ok).expect("should detect Hexagon");

            fs::set_permissions(&node, fs::Permissions::from_mode(0o600)).unwrap();

            if denied {
                assert!(!dev.caps.fastrpc_accessible);
                assert!(!dev.driver_ready());
                let missing = dev.missing.as_deref().unwrap();
                assert!(missing.contains("permission denied"), "{}", missing);
                assert!(dev.status_summary().contains("inaccessible"));
            }
        }
    }

    #[test]
    fn offline_remoteproc_is_reported() {
        let tree = TempTree::new("offline");
        tree.write_soc(Some("Snapdragon"), Some("X1E80100"), None);
        tree.add_remoteproc(0, "cdsp", Some("offline"), None);
        tree.add_fastrpc_node("fastrpc-cdsp");

        let dev = probe_with(&tree.paths, lib_ok).expect("should detect Hexagon");
        assert_eq!(dev.caps.remoteproc_state.as_deref(), Some("offline"));
        assert!(dev.missing.as_deref().unwrap().contains("offline"));
    }

    #[test]
    fn remoteproc_firmware_fallback_matches_cdsp() {
        let tree = TempTree::new("fw-match");
        tree.add_remoteproc(
            0,
            "30000000.remoteproc",
            Some("running"),
            Some("qcom/x1e80100/qccdsp8380.mbn"),
        );
        tree.add_fastrpc_node("fastrpc-cdsp");

        let dev = probe_with(&tree.paths, lib_ok).expect("should detect via remoteproc firmware");
        assert_eq!(dev.name, "Qualcomm Hexagon cDSP");
        assert_eq!(
            dev.caps.remoteproc_name.as_deref(),
            Some("30000000.remoteproc")
        );
    }

    #[test]
    fn classify_snapdragon_variants() {
        assert_eq!(
            classify_snapdragon_soc(Some("Snapdragon"), Some("X1E80100")).as_deref(),
            Some("Snapdragon X Elite (X1E80100)")
        );
        assert_eq!(
            classify_snapdragon_soc(Some("Snapdragon"), Some("X1P64100")).as_deref(),
            Some("Snapdragon X Plus (X1P64100)")
        );
        assert_eq!(
            classify_snapdragon_soc(Some("Snapdragon"), Some("X1-26-100")).as_deref(),
            Some("Snapdragon X (X1-26-100)")
        );
        assert_eq!(
            classify_snapdragon_soc(Some("Qualcomm"), Some("QCS8550")).as_deref(),
            Some("Qualcomm (QCS8550)")
        );
        assert_eq!(
            classify_snapdragon_soc(Some("NVIDIA"), Some("Tegra234")),
            None
        );
        assert_eq!(classify_snapdragon_soc(None, None), None);
    }

    #[cfg(not(all(target_os = "linux", target_arch = "aarch64")))]
    #[test]
    fn detect_returns_none_on_non_aarch64_linux() {
        assert!(detect().is_none());
    }
}
