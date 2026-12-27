//! Apple Metal GPU discovery and backend scaffold for `voxasr` on macOS.
//!
//! On macOS (Apple Silicon and Intel Macs), `voxasr-metal` dynamically probes
//! `/System/Library/Frameworks/Metal.framework/Metal` via `dlopen` (zero
//! link-time framework dependency, zero external crates) and queries the
//! system default `MTLDevice` for name, unified memory, working-set budget,
//! and `MTLGPUFamily` (Apple7/8/9, Mac2).
//!
//! Until MSL compute kernels (`MetalOps`) are implemented, discovered Metal
//! devices report a `missing` reason so `voxasr` falls back cleanly to CPU
//! SIMD (`voxasr-arm` NEON/i8mm on Apple Silicon or `voxasr-x86` on Intel Mac)
//! in `auto` mode while still surfacing GPU capabilities in device listings.

pub mod framework;

pub use framework::{MetalGpuFamily, MetalProbeResult};

/// Probed framework and hardware capabilities for an Apple Metal GPU.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MetalCaps {
    /// True when `Metal.framework` could be `dlopen`'d.
    pub framework_loaded: bool,
    /// Path of the loaded Metal framework, if any.
    pub framework_path: Option<String>,
    /// Error from `dlopen` or device creation when probing failed.
    pub framework_error: Option<String>,
    /// Registry ID reported by `MTLDevice.registryID`.
    pub registry_id: Option<u64>,
    /// True on Apple Silicon unified-memory GPUs (`hasUnifiedMemory`).
    pub unified_memory: bool,
    /// True for integrated / low-power GPUs (`isLowPower`).
    pub low_power: bool,
    /// True when no display is attached (`isHeadless`).
    pub headless: bool,
    /// Recommended maximum GPU memory budget in bytes (`recommendedMaxWorkingSetSize`).
    pub recommended_max_working_set_bytes: u64,
    /// Highest supported `MTLGPUFamily` tier.
    pub gpu_family: MetalGpuFamily,
    /// True when `simdgroup_matrix` 8x8 MMA ops are supported (Apple7+ / M1+).
    pub simdgroup_matrix: bool,
    /// True once MSL compute kernels and `MetalOps` are implemented.
    pub kernels_implemented: bool,
}

/// A discovered Apple Metal GPU device.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MetalDevice {
    /// Human-readable GPU name (e.g. `"Apple M3 Max"`).
    pub name: String,
    /// Classified Apple Silicon / Mac GPU family label, if recognized.
    pub family: Option<String>,
    /// Probed framework and hardware capabilities.
    pub caps: MetalCaps,
    /// Why voxasr cannot execute on this GPU yet (mirrors `DeviceDesc::missing`).
    pub missing: Option<String>,
}

impl MetalDevice {
    /// True when `Metal.framework` loaded and a valid `MTLDevice` was found.
    pub fn driver_ready(&self) -> bool {
        self.caps.framework_loaded && self.caps.framework_error.is_none()
    }

    /// True when voxasr can execute models on this device.
    pub fn is_usable(&self) -> bool {
        self.missing.is_none()
    }

    /// Concise diagnostic summary for `voxasr --list-devices` and
    /// `voxtype info accel`.
    pub fn status_summary(&self) -> String {
        let mut parts: Vec<String> = Vec::new();
        if self.caps.gpu_family != MetalGpuFamily::Unknown {
            parts.push(format!("family: {}", self.caps.gpu_family.as_str()));
        }
        if self.caps.unified_memory {
            parts.push(String::from("unified memory"));
        } else if self.caps.low_power {
            parts.push(String::from("integrated"));
        } else {
            parts.push(String::from("discrete"));
        }
        if self.caps.recommended_max_working_set_bytes > 0 {
            parts.push(format!(
                "{} MiB working set",
                self.caps.recommended_max_working_set_bytes >> 20
            ));
        }
        if self.caps.simdgroup_matrix {
            parts.push(String::from("simdgroup_matrix"));
        }
        parts.join(", ")
    }
}

/// Detect the system default Apple Metal GPU on the running host.
///
/// Only probes on `target_os = "macos"`; returns `None` on Linux and Windows.
pub fn detect() -> Option<MetalDevice> {
    #[cfg(target_os = "macos")]
    {
        probe_with(framework::probe_metal)
    }
    #[cfg(not(target_os = "macos"))]
    {
        None
    }
}

/// Probe for a Metal GPU using an injectable probe function.
///
/// Returns `None` when `Metal.framework` is unavailable and no device name was
/// discovered (non-macOS or headless VM without Metal).
pub fn probe_with<F>(probe_fn: F) -> Option<MetalDevice>
where
    F: FnOnce() -> MetalProbeResult,
{
    let raw = probe_fn();
    if !raw.framework_loaded && raw.device_name.is_none() {
        return None;
    }

    let simdgroup_matrix = raw.gpu_family.supports_simdgroup_matrix();
    let caps = MetalCaps {
        framework_loaded: raw.framework_loaded,
        framework_path: raw.framework_path,
        framework_error: raw.framework_error,
        registry_id: raw.registry_id,
        unified_memory: raw.unified_memory,
        low_power: raw.low_power,
        headless: raw.headless,
        recommended_max_working_set_bytes: raw.recommended_max_working_set_bytes,
        gpu_family: raw.gpu_family,
        simdgroup_matrix,
        kernels_implemented: false,
    };

    let name = raw
        .device_name
        .unwrap_or_else(|| String::from("Apple Metal GPU"));
    let family = classify_metal_gpu(&name, caps.gpu_family);
    let missing = missing_reason(&caps);

    Some(MetalDevice {
        name,
        family,
        caps,
        missing,
    })
}

fn missing_reason(caps: &MetalCaps) -> Option<String> {
    if !caps.framework_loaded {
        return Some(
            caps.framework_error
                .clone()
                .unwrap_or_else(|| String::from("Metal.framework not available")),
        );
    }
    if let Some(err) = &caps.framework_error {
        return Some(err.clone());
    }
    if !caps.kernels_implemented {
        return Some(String::from(
            "Metal MSL compute kernels not yet implemented; falling back to CPU",
        ));
    }
    None
}

/// Classify a macOS Metal GPU name and family into a concise label.
pub fn classify_metal_gpu(name: &str, family: MetalGpuFamily) -> Option<String> {
    let trimmed = name.trim();
    if trimmed.is_empty() {
        return None;
    }
    if trimmed.starts_with("Apple M") {
        return Some(match family {
            MetalGpuFamily::Unknown => format!("Apple Silicon ({})", trimmed),
            f => format!("Apple Silicon ({}, {})", trimmed, f.as_str()),
        });
    }
    if family != MetalGpuFamily::Unknown {
        return Some(format!("{} ({})", trimmed, family.as_str()));
    }
    Some(trimmed.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unavailable_framework_returns_none() {
        let dev = probe_with(|| MetalProbeResult {
            framework_loaded: false,
            framework_error: Some(String::from("Metal is only supported on macOS")),
            ..MetalProbeResult::default()
        });
        assert!(dev.is_none());
    }

    #[test]
    fn apple_silicon_m3_max_reports_driver_ready_and_kernel_scaffold_fallback() {
        let dev = probe_with(|| MetalProbeResult {
            framework_loaded: true,
            framework_path: Some(String::from(
                "/System/Library/Frameworks/Metal.framework/Metal",
            )),
            framework_error: None,
            device_name: Some(String::from("Apple M3 Max")),
            registry_id: Some(0x1000_0042),
            unified_memory: true,
            low_power: false,
            headless: false,
            recommended_max_working_set_bytes: 24 << 30,
            gpu_family: MetalGpuFamily::Apple9,
        })
        .expect("should detect Apple M3 Max");

        assert_eq!(dev.name, "Apple M3 Max");
        assert_eq!(
            dev.family.as_deref(),
            Some("Apple Silicon (Apple M3 Max, Apple9)")
        );
        assert!(dev.caps.unified_memory);
        assert!(dev.caps.simdgroup_matrix);
        assert!(dev.driver_ready());
        assert!(!dev.is_usable());
        assert!(dev
            .missing
            .as_deref()
            .unwrap()
            .contains("Metal MSL compute kernels not yet implemented"));
        let summary = dev.status_summary();
        assert!(summary.contains("family: Apple9"), "{}", summary);
        assert!(summary.contains("unified memory"), "{}", summary);
        assert!(summary.contains("24576 MiB working set"), "{}", summary);
        assert!(summary.contains("simdgroup_matrix"), "{}", summary);
    }

    #[test]
    fn intel_mac_discrete_gpu_reports_mac2_without_simdgroup_matrix() {
        let dev = probe_with(|| MetalProbeResult {
            framework_loaded: true,
            framework_path: Some(String::from(
                "/System/Library/Frameworks/Metal.framework/Metal",
            )),
            framework_error: None,
            device_name: Some(String::from("AMD Radeon Pro 5500M")),
            registry_id: Some(0x2000_0001),
            unified_memory: false,
            low_power: false,
            headless: false,
            recommended_max_working_set_bytes: 4 << 30,
            gpu_family: MetalGpuFamily::Mac2,
        })
        .expect("should detect discrete Mac GPU");

        assert!(!dev.caps.unified_memory);
        assert!(!dev.caps.simdgroup_matrix);
        assert!(dev.driver_ready());
        let summary = dev.status_summary();
        assert!(summary.contains("family: Mac2"), "{}", summary);
        assert!(summary.contains("discrete"), "{}", summary);
        assert!(!summary.contains("simdgroup_matrix"), "{}", summary);
    }

    #[test]
    fn null_default_device_surfaces_error() {
        let dev = probe_with(|| MetalProbeResult {
            framework_loaded: true,
            framework_path: Some(String::from(
                "/System/Library/Frameworks/Metal.framework/Metal",
            )),
            framework_error: Some(String::from("MTLCreateSystemDefaultDevice returned null")),
            ..MetalProbeResult::default()
        })
        .expect("framework loaded even though device was null");

        assert!(!dev.driver_ready());
        assert!(!dev.is_usable());
        assert!(dev
            .missing
            .as_deref()
            .unwrap()
            .contains("MTLCreateSystemDefaultDevice returned null"));
    }

    #[cfg(not(target_os = "macos"))]
    #[test]
    fn detect_returns_none_on_non_macos() {
        assert!(detect().is_none());
    }
}
