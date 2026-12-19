//! Device choice and selection.
//!
//! `auto`: Vulkan physical devices, minus CPU-type ones (llvmpipe,
//! lavapipe), ranked discrete > integrated > virtual, ties broken by
//! device-local memory; no GPU (or no Vulkan loader) means the CPU.

pub use voxasr_vk::DeviceDesc;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Choice {
    Auto,
    Cpu,
    Vulkan(Option<u32>),
}

#[derive(Clone, Debug)]
pub enum Selected {
    Cpu,
    Vulkan(DeviceDesc),
}

pub fn parse_choice(s: &str) -> Result<Choice, String> {
    match s {
        "auto" => return Ok(Choice::Auto),
        "cpu" => return Ok(Choice::Cpu),
        "vulkan" | "gpu" => return Ok(Choice::Vulkan(None)),
        _ => {}
    }
    if let Some(rest) = s.strip_prefix("vulkan:") {
        return match rest.parse::<u32>() {
            Ok(n) => Ok(Choice::Vulkan(Some(n))),
            Err(_) => Err(format!("bad device index in '{}'", s)),
        };
    }
    Err(format!("unknown device '{}' (use auto, cpu, vulkan or vulkan:N)", s))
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

/// Pick a device from `devs` (the Vulkan devices; empty without a loader).
pub fn select(choice: &Choice, devs: &[DeviceDesc]) -> Result<Selected, String> {
    match choice {
        Choice::Cpu => Ok(Selected::Cpu),
        Choice::Vulkan(Some(i)) => match devs.iter().find(|d| d.index == *i) {
            Some(d) => Ok(Selected::Vulkan(d.clone())),
            None => Err(format!("no Vulkan device {}", i)),
        },
        Choice::Vulkan(None) | Choice::Auto => {
            let mut best: Option<&DeviceDesc> = None;
            for d in devs {
                if rank(d.kind) == 0 {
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
                None if *choice == Choice::Auto => Ok(Selected::Cpu),
                None => Err(String::from("no Vulkan GPU found")),
            }
        }
    }
}
