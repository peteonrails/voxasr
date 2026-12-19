//! Device discovery and selection.
//!
//! `auto`: Vulkan physical devices, minus CPU-type ones (llvmpipe,
//! lavapipe), ranked discrete > integrated > virtual, ties broken by
//! device-local memory; no GPU means the CPU backend.

use voxasr_vk::vkffi;

pub enum Choice {
    Auto,
    Cpu,
    Vulkan(Option<u32>),
}

pub enum Selected {
    Cpu,
    Vulkan(u32, String),
}

pub struct DeviceDesc {
    pub index: u32,
    pub name: String,
    pub kind: u64,
    pub vendor: u64,
    pub device_id: u64,
    pub local_bytes: u64,
}

pub fn parse_choice(s: &str) -> Result<Choice, String> {
    if s == "auto" {
        return Ok(Choice::Auto);
    }
    if s == "cpu" {
        return Ok(Choice::Cpu);
    }
    if s == "vulkan" || s == "gpu" {
        return Ok(Choice::Vulkan(None));
    }
    if let Some(rest) = s.strip_prefix("vulkan:") {
        return match rest.parse::<u32>() {
            Ok(n) => Ok(Choice::Vulkan(Some(n))),
            Err(_) => Err(format!("bad device index in '{}'", s)),
        };
    }
    Err(format!("unknown device '{}' (use auto, cpu, vulkan or vulkan:N)", s))
}

pub fn kind_name(kind: u64) -> &'static str {
    match kind {
        1 => "integrated GPU",
        2 => "discrete GPU",
        3 => "virtual GPU",
        4 => "CPU (software)",
        _ => "other",
    }
}

pub fn vendor_name(v: u64) -> &'static str {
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

pub fn list() -> Vec<DeviceDesc> {
    let n = vkffi::device_count();
    let mut out: Vec<DeviceDesc> = Vec::new();
    let mut i: u32 = 0;
    while i < n {
        let mut name = vec![0u8; 256];
        let mut props = vec![0u64; 5];
        if vkffi::device_info(i, &mut name, &mut props) == 0 {
            let mut len = 0;
            while len < name.len() && name[len] != 0 {
                len += 1;
            }
            name.truncate(len);
            let name = match String::from_utf8(name) {
                Ok(s) => s,
                Err(_) => String::from("?"),
            };
            out.push(DeviceDesc { index: i, name, kind: props[0], vendor: props[1], device_id: props[2], local_bytes: props[3] });
        }
        i += 1;
    }
    out
}

fn rank(kind: u64) -> u32 {
    match kind {
        2 => 3,
        1 => 2,
        3 => 1,
        _ => 0,
    }
}

pub fn select(choice: &Choice) -> Result<Selected, String> {
    match choice {
        Choice::Cpu => Ok(Selected::Cpu),
        Choice::Vulkan(Some(i)) => {
            let devs = list();
            for d in devs {
                if d.index == *i {
                    return Ok(Selected::Vulkan(d.index, d.name));
                }
            }
            Err(format!("no Vulkan device {}", i))
        }
        Choice::Vulkan(None) | Choice::Auto => {
            let devs = list();
            let mut best: Option<DeviceDesc> = None;
            for d in devs {
                if rank(d.kind) == 0 {
                    continue;
                }
                let better = match &best {
                    None => true,
                    Some(b) => rank(d.kind) > rank(b.kind) || (rank(d.kind) == rank(b.kind) && d.local_bytes > b.local_bytes),
                };
                if better {
                    best = Some(d);
                }
            }
            match best {
                Some(b) => Ok(Selected::Vulkan(b.index, b.name)),
                None => match choice {
                    Choice::Auto => Ok(Selected::Cpu),
                    _ => Err(String::from("no Vulkan GPU found")),
                },
            }
        }
    }
}
