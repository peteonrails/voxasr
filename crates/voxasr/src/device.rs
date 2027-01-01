//! Device choice and selection.
//!
//! `auto`: Vulkan physical devices, minus CPU-type ones (llvmpipe,
//! lavapipe) and those that lack what voxasr needs (`DeviceDesc::missing`,
//! see `voxasr_vk::caps`), ranked discrete > integrated > virtual, ties
//! broken by device-local memory; no usable GPU (or no Vulkan loader) means
//! the CPU.

pub use voxasr_hexagon::{HexagonCaps, HexagonDevice};
pub use voxasr_metal::{MetalCaps, MetalDevice, MetalGpuFamily};
pub use voxasr_vk::DeviceDesc;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Choice {
    Auto,
    Cpu,
    Vulkan(Option<u32>),
    Hexagon,
    Metal,
}

#[allow(clippy::large_enum_variant)]
#[derive(Clone, Debug)]
pub enum Selected {
    Cpu,
    Vulkan(DeviceDesc),
    Hexagon(HexagonDevice),
    Metal(MetalDevice),
}

pub fn parse_choice(s: &str) -> Result<Choice, String> {
    match s {
        "auto" => return Ok(Choice::Auto),
        "cpu" => return Ok(Choice::Cpu),
        "vulkan" | "gpu" => return Ok(Choice::Vulkan(None)),
        "hexagon" | "npu" => return Ok(Choice::Hexagon),
        "metal" => return Ok(Choice::Metal),
        _ => {}
    }
    if let Some(rest) = s.strip_prefix("vulkan:") {
        return match rest.parse::<u32>() {
            Ok(n) => Ok(Choice::Vulkan(Some(n))),
            Err(_) => Err(format!("bad device index in '{}'", s)),
        };
    }
    Err(format!("unknown device '{}' (use auto, cpu, vulkan, vulkan:N, metal, or hexagon/npu)", s))
}

pub fn kind_name(kind: u32) -> &'static str {
    match kind {
        1 => "integrated GPU",
        2 => "discrete GPU",
        3 => "virtual GPU",
        4 => "CPU (software)",
        _ => "other",
    }
}

pub fn vendor_name(v: u32) -> &'static str {
    match v {
        0x1002 => "AMD",
        0x10de => "NVIDIA",
        0x8086 => "Intel",
        0x10005 => "Mesa",
        0x13b5 => "ARM",
        0x5143 => "Qualcomm",
        _ => "unknown",
    }
}

fn rank(kind: u32) -> u32 {
    match kind {
        2 => 3,
        1 => 2,
        3 => 1,
        _ => 0,
    }
}

/// Integrated Qualcomm Adreno GPUs without hardware 4x8-bit int dot products
/// (e.g. Adreno X1-45 on Snapdragon X, UX3480QA) measured 4-5x slower than the
/// Oryon CPU's neon-i8mm kernels. Keep `auto` on CPU; explicit `vulkan` still
/// selects them.
fn skip_in_auto(d: &DeviceDesc) -> bool {
    d.vendor == VENDOR_QUALCOMM && d.kind == 1 && !d.int_dot_accel
}

/// Pick a device from `devs` (the Vulkan devices; empty without a loader).
pub fn select(choice: &Choice, devs: &[DeviceDesc]) -> Result<Selected, String> {
    select_with_accelerators(choice, devs, None, None)
}

/// Pick a device from Vulkan devices `devs` and an optional Qualcomm Hexagon
/// NPU `hexagon`.
pub fn select_with_hexagon(choice: &Choice, devs: &[DeviceDesc], hexagon: Option<&HexagonDevice>) -> Result<Selected, String> {
    select_with_accelerators(choice, devs, hexagon, None)
}

/// Pick a device from Vulkan devices `devs`, an optional Qualcomm Hexagon NPU
/// `hexagon`, and an optional Apple Metal GPU `metal`.
pub fn select_with_accelerators(
    choice: &Choice,
    devs: &[DeviceDesc],
    hexagon: Option<&HexagonDevice>,
    metal: Option<&MetalDevice>,
) -> Result<Selected, String> {
    match choice {
        Choice::Cpu => Ok(Selected::Cpu),
        Choice::Hexagon => match hexagon {
            Some(h) => match &h.missing {
                Some(m) => Err(format!("hexagon ({}): {}", h.name, m)),
                None => Ok(Selected::Hexagon(h.clone())),
            },
            None => Err(String::from("no Qualcomm Hexagon NPU found")),
        },
        Choice::Metal => match metal {
            Some(m_dev) => match &m_dev.missing {
                Some(m) => Err(format!("metal ({}): {}", m_dev.name, m)),
                None => Ok(Selected::Metal(m_dev.clone())),
            },
            None => Err(String::from("no Apple Metal GPU found")),
        },
        Choice::Vulkan(Some(i)) => match devs.iter().find(|d| d.index == *i) {
            Some(d) => match &d.missing {
                Some(m) => Err(format!("vulkan:{} ({}): {}", i, d.name, m)),
                None => Ok(Selected::Vulkan(d.clone())),
            },
            None => Err(format!("no Vulkan device {}", i)),
        },
        Choice::Vulkan(None) | Choice::Auto => {
            if *choice == Choice::Auto {
                if let Some(m_dev) = metal.filter(|m| m.missing.is_none()) {
                    return Ok(Selected::Metal(m_dev.clone()));
                }
            }
            let mut best: Option<&DeviceDesc> = None;
            for d in devs {
                if rank(d.kind) == 0 || d.missing.is_some() {
                    continue;
                }
                if *choice == Choice::Auto && skip_in_auto(d) {
                    continue;
                }
                let better = match best {
                    None => true,
                    Some(b) => rank(d.kind) > rank(b.kind) || (rank(d.kind) == rank(b.kind) && d.local_bytes > b.local_bytes),
                };
                if better {
                    best = Some(d);
                }
            }
            match best {
                Some(b) => Ok(Selected::Vulkan(b.clone())),
                None if *choice == Choice::Auto => {
                    if let Some(h) = hexagon.filter(|h| h.auto_eligible()) {
                        return Ok(Selected::Hexagon(h.clone()));
                    }
                    Ok(Selected::Cpu)
                }
                None => Err(String::from("no Vulkan GPU found")),
            }
        }
    }
}

pub use voxasr_vk::GgmlFacts;

// whisper.cpp's `gpu_device`, translated. Its N counts the Vulkan devices
// ggml-vulkan lists, in ggml's order, which is not the loader's: ggml keeps
// only discrete and integrated GPUs with 16-bit storage buffers, keeps one
// physical device per GPU when two drivers expose it, and honours
// GGML_VK_VISIBLE_DEVICES. Translated from ggml-vulkan.cpp's
// `ggml_vk_instance_init` (ggml as vendored by whisper.cpp 1.8.3, MIT).

const VENDOR_AMD: u32 = 0x1002;
const VENDOR_INTEL: u32 = 0x8086;
const VENDOR_NVIDIA: u32 = 0x10de;
const VENDOR_QUALCOMM: u32 = 0x5143;
// VkDriverId values.
const DRIVER_AMD_PROPRIETARY: u32 = 1;
const DRIVER_AMD_OPEN_SOURCE: u32 = 2;
const DRIVER_MESA_RADV: u32 = 3;
const DRIVER_NVIDIA_PROPRIETARY: u32 = 4;
const DRIVER_INTEL_PROPRIETARY_WINDOWS: u32 = 5;
const DRIVER_INTEL_OPEN_SOURCE_MESA: u32 = 6;
const DRIVER_MESA_DOZEN: u32 = 23;
const DRIVER_MESA_NVK: u32 = 24;

/// Smaller is preferred; `None` is ggml's `INT_MAX`.
fn driver_priority(vendor: u32, driver: u32) -> Option<u32> {
    if driver == DRIVER_MESA_DOZEN {
        return Some(100);
    }
    match (vendor, driver) {
        (VENDOR_AMD, DRIVER_MESA_RADV) => Some(1),
        (VENDOR_AMD, DRIVER_AMD_OPEN_SOURCE) => Some(2),
        (VENDOR_AMD, DRIVER_AMD_PROPRIETARY) => Some(3),
        (VENDOR_INTEL, DRIVER_INTEL_OPEN_SOURCE_MESA) => Some(1),
        (VENDOR_INTEL, DRIVER_INTEL_PROPRIETARY_WINDOWS) => Some(2),
        (VENDOR_NVIDIA, DRIVER_NVIDIA_PROPRIETARY) => Some(1),
        (VENDOR_NVIDIA, DRIVER_MESA_NVK) => Some(2),
        _ => None,
    }
}

/// The physical-device indices ggml-vulkan uses, in its order. `visible` is
/// GGML_VK_VISIBLE_DEVICES. An index it names that does not exist makes
/// ggml throw while registering its Vulkan backend, which it then leaves
/// out altogether: no devices (whisper.cpp runs on the CPU).
pub fn ggml_vulkan_order(devs: &[GgmlFacts], visible: Option<&str>) -> Vec<u32> {
    let mut order: Vec<u32> = Vec::new();
    if let Some(v) = visible {
        // `std::stringstream >> size_t` over the list with commas made spaces:
        // skip whitespace, an optional sign, digits; reading stops at the
        // first thing that is not a number. A negative number wraps to a
        // huge index, which is invalid.
        let v = v.replace(',', " ");
        let b = v.as_bytes();
        let mut i = 0;
        loop {
            while i < b.len() && b[i].is_ascii_whitespace() {
                i += 1;
            }
            let neg = i < b.len() && b[i] == b'-';
            if i < b.len() && (b[i] == b'-' || b[i] == b'+') {
                i += 1;
            }
            let start = i;
            while i < b.len() && b[i].is_ascii_digit() {
                i += 1;
            }
            if i == start {
                break;
            }
            match v[start..i].parse::<u64>() {
                Ok(k) if !neg && k < devs.len() as u64 => order.push(k as u32),
                _ => return Vec::new(),
            }
        }
        return order;
    }
    if devs.is_empty() {
        return order;
    }
    let same_gpu = |a: &GgmlFacts, b: &GgmlFacts| a.uuid == b.uuid || matches!((a.luid, b.luid), (Some(x), Some(y)) if x == y);
    for (i, d) in devs.iter().enumerate() {
        if !matches!(d.kind, 1 | 2) || !d.storage16 {
            continue;
        }
        match order.iter().position(|&k| same_gpu(&devs[k as usize], d)) {
            None => order.push(i as u32),
            Some(pos) => {
                let old = &devs[order[pos] as usize];
                let old_p = driver_priority(old.vendor, old.driver_id).unwrap_or(u32::MAX);
                let new_p = driver_priority(old.vendor, d.driver_id).unwrap_or(u32::MAX);
                if new_p < old_p {
                    order.remove(pos);
                    order.push(i as u32);
                }
            }
        }
    }
    if order.is_empty() {
        if let Some(i) = devs.iter().position(|d| d.kind != 4) {
            order.push(i as u32);
        }
    }
    order
}

/// The device whisper.cpp's `gpu_device = n` runs on: `Ok(Some(index))`
/// for a Vulkan physical device, `Ok(None)` when ggml lists no GPU at `n`
/// (whisper.cpp then runs on the CPU), `Err` when this engine cannot give
/// the same answer (the device is one it cannot open).
pub fn whisper_cpp_gpu(devs: &[GgmlFacts], visible: Option<&str>, n: i32) -> Result<Option<u32>, String> {
    let order = ggml_vulkan_order(devs, visible);
    let Some(&index) = usize::try_from(n).ok().and_then(|n| order.get(n)) else { return Ok(None) };
    let d = &devs[index as usize];
    match &d.unusable {
        Some(why) => Err(format!("whisper.cpp's GPU {n} is {} (Vulkan device {index}), which the native engine cannot use: {why}", d.name)),
        None => Ok(Some(index)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dev(index: u32, kind: u32, local: u64, missing: Option<&str>) -> DeviceDesc {
        DeviceDesc {
            index,
            name: format!("gpu{}", index),
            kind,
            vendor: VENDOR_AMD,
            device_id: 0,
            local_bytes: local,
            api: 0,
            driver_version: 0,
            uuid: [0; 16],
            missing: missing.map(String::from),
            int_dot_accel: true,
        }
    }

    #[test]
    fn adreno_without_int_dot_stays_on_cpu_in_auto_but_allows_explicit_vulkan() {
        let mut adreno = dev(0, 1, 11 << 30, None);
        adreno.vendor = VENDOR_QUALCOMM;
        adreno.name = String::from("Adreno X1-45");
        adreno.int_dot_accel = false;
        assert!(matches!(select(&Choice::Auto, &[adreno.clone()]), Ok(Selected::Cpu)));
        assert!(matches!(select(&Choice::Vulkan(None), &[adreno.clone()]), Ok(Selected::Vulkan(d)) if d.index == 0));
        assert!(matches!(select(&Choice::Vulkan(Some(0)), &[adreno.clone()]), Ok(Selected::Vulkan(d)) if d.index == 0));

        // With hardware int dot (e.g. future X2 / a8xx), auto may pick it.
        adreno.int_dot_accel = true;
        assert!(matches!(select(&Choice::Auto, &[adreno]), Ok(Selected::Vulkan(d)) if d.index == 0));
    }

    #[test]
    fn hexagon_choice_and_auto_fallback() {
        assert_eq!(parse_choice("hexagon"), Ok(Choice::Hexagon));
        assert_eq!(parse_choice("npu"), Ok(Choice::Hexagon));

        // No Hexagon present: explicit fails, auto falls back to CPU.
        assert!(select_with_hexagon(&Choice::Hexagon, &[], None).is_err());
        assert!(matches!(select_with_hexagon(&Choice::Auto, &[], None), Ok(Selected::Cpu)));

        // Present but unready (scaffold without HVX/HTP kernels): auto falls back to CPU,
        // explicit reports the missing reason.
        let unready = HexagonDevice {
            name: String::from("Qualcomm Hexagon NPU (Snapdragon X Elite (X1E80100))"),
            soc: Some(String::from("Snapdragon X Elite (X1E80100)")),
            caps: HexagonCaps::default(),
            missing: Some(String::from("Hexagon HVX/HTP kernels not yet implemented; falling back to CPU (neon-i8mm)")),
        };
        assert!(matches!(select_with_hexagon(&Choice::Auto, &[], Some(&unready)), Ok(Selected::Cpu)));
        let err = select_with_hexagon(&Choice::Hexagon, &[], Some(&unready)).unwrap_err();
        assert!(err.contains("neon-i8mm"), "{}", err);

        // Once usable (missing == None) but not yet auto_eligible, explicit picks it
        // while auto stays on CPU (until Snapdragon X hardware evaluation gates pass).
        let mut ready = unready;
        ready.missing = None;
        ready.caps.auto_eligible = false;
        assert!(matches!(select_with_hexagon(&Choice::Hexagon, &[], Some(&ready)), Ok(Selected::Hexagon(_))));
        assert!(matches!(select_with_hexagon(&Choice::Auto, &[], Some(&ready)), Ok(Selected::Cpu)));

        // Once auto_eligible is enabled, both explicit and auto (when no usable GPU) pick it.
        ready.caps.auto_eligible = true;
        assert!(matches!(select_with_hexagon(&Choice::Hexagon, &[], Some(&ready)), Ok(Selected::Hexagon(_))));
        assert!(matches!(select_with_hexagon(&Choice::Auto, &[], Some(&ready)), Ok(Selected::Hexagon(_))));
    }

    #[test]
    fn metal_choice_and_auto_fallback() {
        assert_eq!(parse_choice("metal"), Ok(Choice::Metal));

        // No Metal GPU present: explicit fails, auto falls back to CPU.
        assert!(select_with_accelerators(&Choice::Metal, &[], None, None).is_err());
        assert!(matches!(select_with_accelerators(&Choice::Auto, &[], None, None), Ok(Selected::Cpu)));

        // Present but unready (scaffold without MSL kernels): auto falls back to CPU,
        // explicit reports the missing reason.
        let unready = MetalDevice {
            name: String::from("Apple M3 Max"),
            family: Some(String::from("Apple Silicon (Apple M3 Max, Apple9)")),
            caps: MetalCaps::default(),
            missing: Some(String::from("Metal MSL compute kernels not yet implemented; falling back to CPU")),
        };
        assert!(matches!(select_with_accelerators(&Choice::Auto, &[], None, Some(&unready)), Ok(Selected::Cpu)));
        let err = select_with_accelerators(&Choice::Metal, &[], None, Some(&unready)).unwrap_err();
        assert!(err.contains("Metal MSL compute kernels"), "{}", err);

        // Once usable (missing == None), both explicit and auto pick it.
        let mut ready = unready;
        ready.missing = None;
        assert!(matches!(select_with_accelerators(&Choice::Metal, &[], None, Some(&ready)), Ok(Selected::Metal(_))));
        assert!(matches!(select_with_accelerators(&Choice::Auto, &[], None, Some(&ready)), Ok(Selected::Metal(_))));
    }

    /// A device that lacks what voxasr needs is never picked by `auto`
    /// (the CPU is, when nothing else is left), and naming it says why.
    #[test]
    fn unusable_devices_fall_back() {
        let devs = [dev(0, 1, 1 << 30, Some("device lacks bufferDeviceAddress"))];
        assert!(matches!(select(&Choice::Auto, &devs), Ok(Selected::Cpu)));
        assert!(select(&Choice::Vulkan(None), &devs).is_err());
        let e = select(&Choice::Vulkan(Some(0)), &devs).unwrap_err();
        assert!(e.contains("bufferDeviceAddress"), "{}", e);
        let devs = [dev(0, 2, 8 << 30, Some("device lacks subgroups")), dev(1, 1, 1 << 30, None)];
        assert!(matches!(select(&Choice::Auto, &devs), Ok(Selected::Vulkan(d)) if d.index == 1));
    }

    fn facts(index: u32, kind: u32, uuid: u8, driver: u32) -> GgmlFacts {
        GgmlFacts { index, name: format!("dev{index}"), kind, vendor: VENDOR_AMD, driver_id: driver, uuid: [uuid; 16], luid: None, storage16: true, unusable: None }
    }

    #[test]
    fn ggml_keeps_gpus_in_loader_order_and_drops_software() {
        let devs = [facts(0, 4, 9, 0), facts(1, 2, 1, DRIVER_MESA_RADV), facts(2, 1, 2, DRIVER_MESA_RADV)];
        assert_eq!(ggml_vulkan_order(&devs, None), vec![1, 2]);
        assert_eq!(whisper_cpp_gpu(&devs, None, 1).unwrap(), Some(2));
        assert_eq!(whisper_cpp_gpu(&devs, None, 2).unwrap(), None);
        assert_eq!(whisper_cpp_gpu(&devs, None, -1).unwrap(), None);
    }

    #[test]
    fn ggml_keeps_the_preferred_driver_of_a_gpu_and_moves_it_last() {
        // One GPU under AMDVLK (2) then RADV (3): RADV wins and goes to the end.
        let devs = [facts(0, 2, 1, DRIVER_AMD_OPEN_SOURCE), facts(1, 1, 2, DRIVER_MESA_RADV), facts(2, 2, 1, DRIVER_MESA_RADV)];
        assert_eq!(ggml_vulkan_order(&devs, None), vec![1, 2]);
        // The other way round keeps the first.
        let devs = [facts(0, 2, 1, DRIVER_MESA_RADV), facts(1, 2, 1, DRIVER_AMD_OPEN_SOURCE)];
        assert_eq!(ggml_vulkan_order(&devs, None), vec![0]);
    }

    #[test]
    fn ggml_skips_gpus_without_16_bit_storage_and_falls_back_to_a_non_cpu_device() {
        let mut old = facts(1, 2, 1, DRIVER_MESA_RADV);
        old.storage16 = false;
        // No GPU passes: ggml takes the first device that is not a CPU,
        // whatever its type or 16-bit support.
        let devs = [facts(0, 4, 9, 0), old, facts(2, 3, 3, 0)];
        assert_eq!(ggml_vulkan_order(&devs, None), vec![1]);
        assert_eq!(ggml_vulkan_order(&[facts(0, 4, 9, 0)], None), Vec::<u32>::new());
    }

    #[test]
    fn ggml_visible_devices_list_raw_indices_in_the_given_order() {
        let devs = [facts(0, 4, 9, 0), facts(1, 2, 1, DRIVER_MESA_RADV), facts(2, 1, 2, DRIVER_MESA_RADV)];
        assert_eq!(ggml_vulkan_order(&devs, Some("2,0")), vec![2, 0]);
        assert_eq!(ggml_vulkan_order(&devs, Some("1 x 2")), vec![1]);
        assert_eq!(ggml_vulkan_order(&devs, Some("2x0")), vec![2]);
        assert_eq!(ggml_vulkan_order(&devs, Some("1-2")), Vec::<u32>::new());
        assert_eq!(ggml_vulkan_order(&devs, Some("")), Vec::<u32>::new());
        // A device that does not exist: ggml registers no Vulkan devices.
        assert_eq!(ggml_vulkan_order(&devs, Some("1,3")), Vec::<u32>::new());
        assert_eq!(ggml_vulkan_order(&devs, Some("-1")), Vec::<u32>::new());
        assert_eq!(whisper_cpp_gpu(&devs, Some("5"), 0).unwrap(), None);
        let mut bad = devs.clone();
        bad[2].unusable = Some(String::from("device lacks bufferDeviceAddress"));
        assert!(whisper_cpp_gpu(&bad, Some("2"), 0).is_err());
        assert_eq!(whisper_cpp_gpu(&bad, Some("2"), 1).unwrap(), None);
    }
}
