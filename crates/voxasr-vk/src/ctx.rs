//! The Vulkan layer under VkOps, on ash with libvulkan loaded at run time.
//!
//! - [`Instance`]: one `VkInstance` (`Arc`); destroyed when the last device
//!   context and listing that use it are gone.
//! - [`DeviceCtx`]: one logical device (`Arc`): queue, pipelines, a lost
//!   flag. The last drop waits for the device and destroys it.
//! - [`Buffer`]: a buffer and its memory, freed on drop. Shaders reach it by
//!   its device address, passed in push constants, so there are no
//!   descriptor sets.
//! - [`Stream`]: what one session records into: a command buffer, a fence
//!   and a host-visible staging buffer. `submit` waits on the fence with a
//!   finite timeout and maps Vulkan errors to [`EngineError`].
//!
//! Every dispatch is followed by a full compute-to-compute memory barrier.
//!
//! Fault injection: `VOXASR_FAULT=device_lost@N` or `fence_timeout@N`
//! (comma-separated for several) makes the Nth compute submission on a
//! device fail as if the device were lost, or as if its fence never
//! signalled. Transfers (weight loads, synchronous reads and writes) are not
//! counted.

use ash::vk;
use std::ffi::CStr;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use voxasr_core::ops::EngineError;

/// Kernels that need packed int8 dot products (built only with them).
pub const INT_DOT_KERNELS: [u32; 2] = [49, 50];
/// Kernels on cooperative matrices (f16 x f16 -> f32, 16x16x16, subgroup
/// scope; built only when the device has them).
pub const COOPMAT_KERNELS: [u32; 3] = [60, 61, 62];

// The profiler keeps per-kernel sums in arrays of PROF_KERNELS.
const PROF_KERNELS: usize = 128;
const _: () = assert!(KERNEL_NAMES.len() <= PROF_KERNELS);

pub const KERNEL_NAMES: [&str; 80] = [
    "gemm_f16",
    "gemm_f32",
    "layernorm",
    "glu",
    "dwconv1d",
    "attention",
    "conv2d_s2",
    "dwconv2d_s2",
    "gemm_reduce",
    "attention_long",
    "gemv_f16",
    "dec_step",
    "argmax",
    "gemm_small16",
    "gemm_small32",
    "gemm_small64",
    "attention_flash",
    "gemm_big4",
    "gemm_big8",
    "gemm_q8",
    "gemm_small16_q8",
    "gemm_small32_q8",
    "gemm_small64_q8",
    "gemm_big4_q8",
    "gemv_q8",
    "quant_q8",
    "attention_plain",
    "act",
    "attention_flash64",
    "attention_plain_flash",
    "repack_q8",
    "gemm_q4k",
    "gemm_small16_q4k",
    "gemm_small32_q4k",
    "gemm_small64_q4k",
    "gemm_big4_q4k",
    "gemm_q6k",
    "gemm_small16_q6k",
    "gemm_small32_q6k",
    "gemm_small64_q6k",
    "gemm_big4_q6k",
    "quant_q8k",
    "mha",
    "mha_combine",
    "attention_flash160",
    "gemv1_q8",
    "gemv1_q4k",
    "gemv1_q6k",
    "quant_q8i",
    "gemm_big4_q8i",
    "gemm_big4_q4ki",
    "dwconv1d_plain",
    "unfold1d",
    "rope",
    "copy_cols",
    "add_to",
    "add",
    "im2col3",
    "attention_rows64",
    "gemv1_f16",
    "gemm_cm_f16",
    "gemm_cm_q8",
    "gemm_cm_q4k",
    "rmsnorm",
    "rope_interleaved",
    "scale_add",
    "gated_mul",
    "temporal_mean_add",
    "unfold2d",
    "dwconv2d_k3",
    "transpose_last2",
    "swiglu",
    "mul",
    "gemm_q5k",
    "gemm_small16_q5k",
    "gemm_small32_q5k",
    "gemm_small64_q5k",
    "gemm_big4_q5k",
    "gemv1_q5k",
    "attention_window",
];

const SPIRV: [&[u8]; 80] = [
    include_bytes!("../spv/gemm_f16.spv"),
    include_bytes!("../spv/gemm_f32.spv"),
    include_bytes!("../spv/layernorm.spv"),
    include_bytes!("../spv/glu.spv"),
    include_bytes!("../spv/dwconv1d.spv"),
    include_bytes!("../spv/attention.spv"),
    include_bytes!("../spv/conv2d_s2.spv"),
    include_bytes!("../spv/dwconv2d_s2.spv"),
    include_bytes!("../spv/gemm_reduce.spv"),
    include_bytes!("../spv/attention_long.spv"),
    include_bytes!("../spv/gemv_f16.spv"),
    include_bytes!("../spv/dec_step.spv"),
    include_bytes!("../spv/argmax.spv"),
    include_bytes!("../spv/gemm_small16.spv"),
    include_bytes!("../spv/gemm_small32.spv"),
    include_bytes!("../spv/gemm_small64.spv"),
    include_bytes!("../spv/attention_flash.spv"),
    include_bytes!("../spv/gemm_big4.spv"),
    include_bytes!("../spv/gemm_big8.spv"),
    include_bytes!("../spv/gemm_q8.spv"),
    include_bytes!("../spv/gemm_small16_q8.spv"),
    include_bytes!("../spv/gemm_small32_q8.spv"),
    include_bytes!("../spv/gemm_small64_q8.spv"),
    include_bytes!("../spv/gemm_big4_q8.spv"),
    include_bytes!("../spv/gemv_q8.spv"),
    include_bytes!("../spv/quant_q8.spv"),
    include_bytes!("../spv/attention_plain.spv"),
    include_bytes!("../spv/act.spv"),
    include_bytes!("../spv/attention_flash64.spv"),
    include_bytes!("../spv/attention_plain_flash.spv"),
    include_bytes!("../spv/repack_q8.spv"),
    include_bytes!("../spv/gemm_q4k.spv"),
    include_bytes!("../spv/gemm_small16_q4k.spv"),
    include_bytes!("../spv/gemm_small32_q4k.spv"),
    include_bytes!("../spv/gemm_small64_q4k.spv"),
    include_bytes!("../spv/gemm_big4_q4k.spv"),
    include_bytes!("../spv/gemm_q6k.spv"),
    include_bytes!("../spv/gemm_small16_q6k.spv"),
    include_bytes!("../spv/gemm_small32_q6k.spv"),
    include_bytes!("../spv/gemm_small64_q6k.spv"),
    include_bytes!("../spv/gemm_big4_q6k.spv"),
    include_bytes!("../spv/quant_q8k.spv"),
    include_bytes!("../spv/mha.spv"),
    include_bytes!("../spv/mha_combine.spv"),
    include_bytes!("../spv/attention_flash160.spv"),
    include_bytes!("../spv/gemv1_q8.spv"),
    include_bytes!("../spv/gemv1_q4k.spv"),
    include_bytes!("../spv/gemv1_q6k.spv"),
    include_bytes!("../spv/quant_q8i.spv"),
    include_bytes!("../spv/gemm_big4_q8i.spv"),
    include_bytes!("../spv/gemm_big4_q4ki.spv"),
    include_bytes!("../spv/dwconv1d_plain.spv"),
    include_bytes!("../spv/unfold1d.spv"),
    include_bytes!("../spv/rope.spv"),
    include_bytes!("../spv/copy_cols.spv"),
    include_bytes!("../spv/add_to.spv"),
    include_bytes!("../spv/add.spv"),
    include_bytes!("../spv/im2col3.spv"),
    include_bytes!("../spv/attention_rows64.spv"),
    include_bytes!("../spv/gemv1_f16.spv"),
    include_bytes!("../spv/gemm_cm_f16.spv"),
    include_bytes!("../spv/gemm_cm_q8.spv"),
    include_bytes!("../spv/gemm_cm_q4k.spv"),
    include_bytes!("../spv/rmsnorm.spv"),
    include_bytes!("../spv/rope_interleaved.spv"),
    include_bytes!("../spv/scale_add.spv"),
    include_bytes!("../spv/gated_mul.spv"),
    include_bytes!("../spv/temporal_mean_add.spv"),
    include_bytes!("../spv/unfold2d.spv"),
    include_bytes!("../spv/dwconv2d_k3.spv"),
    include_bytes!("../spv/transpose_last2.spv"),
    include_bytes!("../spv/swiglu.spv"),
    include_bytes!("../spv/mul.spv"),
    include_bytes!("../spv/gemm_q5k.spv"),
    include_bytes!("../spv/gemm_small16_q5k.spv"),
    include_bytes!("../spv/gemm_small32_q5k.spv"),
    include_bytes!("../spv/gemm_small64_q5k.spv"),
    include_bytes!("../spv/gemm_big4_q5k.spv"),
    include_bytes!("../spv/gemv1_q5k.spv"),
    include_bytes!("../spv/attention_window.spv"),
];

/// The committed SPIR-V of every kernel, in `KERNEL_NAMES` order.
pub(crate) fn spirv_modules() -> &'static [&'static [u8]] {
    &SPIRV
}

const PUSH_BYTES: u32 = 128;
const PROF_SLOTS: u32 = 8192;
/// The shortest fence wait before a submission counts as hung.
const MIN_TIMEOUT_NS: u64 = 2_000_000_000;
/// How long a drop waits for work a timed-out submission may still be running.
const DROP_WAIT_NS: u64 = 2_000_000_000;

/// Map a Vulkan error to the engine's error, marking the device lost when it is.
fn engine_err(ctx: &DeviceCtx, what: &str, e: vk::Result) -> EngineError {
    match e {
        vk::Result::ERROR_DEVICE_LOST => {
            ctx.mark_lost();
            EngineError::DeviceLost
        }
        vk::Result::ERROR_OUT_OF_DEVICE_MEMORY | vk::Result::ERROR_OUT_OF_HOST_MEMORY => EngineError::OutOfDeviceMemory,
        vk::Result::TIMEOUT => EngineError::Timeout,
        _ => EngineError::Failed(format!("{}: {:?}", what, e)),
    }
}

// ---------------------------------------------------------------- instance

pub struct Instance {
    _entry: ash::Entry,
    raw: ash::Instance,
}

impl Instance {
    pub fn new() -> Result<Arc<Instance>, String> {
        let entry = unsafe { ash::Entry::load() }.map_err(|e| format!("cannot load libvulkan: {:?}", e))?;
        let name = c"voxasr";
        let app = vk::ApplicationInfo::default().application_name(name).engine_name(name).api_version(vk::API_VERSION_1_2);
        let info = vk::InstanceCreateInfo::default().application_info(&app);
        let raw = unsafe { entry.create_instance(&info, None) }.map_err(|e| format!("vkCreateInstance: {:?}", e))?;
        Ok(Arc::new(Instance { _entry: entry, raw }))
    }

    /// `caps::report` for every device: JSON for hardware reports.
    pub fn caps_report(&self) -> String {
        crate::caps::report(&self._entry, &self.raw)
    }

    /// Every physical device, in the loader's order (that order is the index).
    pub fn devices(&self) -> Vec<DeviceDesc> {
        let mut out = Vec::new();
        let Ok(pdevs) = (unsafe { self.raw.enumerate_physical_devices() }) else { return out };
        for (index, pd) in pdevs.into_iter().enumerate() {
            let mut idp = vk::PhysicalDeviceIDProperties::default();
            let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut idp);
            unsafe { self.raw.get_physical_device_properties2(pd, &mut p2) };
            let props = p2.properties;
            let mem = unsafe { self.raw.get_physical_device_memory_properties(pd) };
            let mut local: u64 = 0;
            for h in 0..mem.memory_heap_count as usize {
                if mem.memory_heaps[h].flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL) {
                    local += mem.memory_heaps[h].size;
                }
            }
            let name = unsafe { CStr::from_ptr(props.device_name.as_ptr()) }.to_string_lossy().into_owned();
            let kind = match props.device_type {
                vk::PhysicalDeviceType::INTEGRATED_GPU => 1,
                vk::PhysicalDeviceType::DISCRETE_GPU => 2,
                vk::PhysicalDeviceType::VIRTUAL_GPU => 3,
                vk::PhysicalDeviceType::CPU => 4,
                _ => 0,
            };
            let caps = crate::caps::Caps::probe(&self._entry, &self.raw, pd);
            let missing = caps.missing();
            out.push(DeviceDesc {
                missing,
                int_dot_accel: caps.int_dot_accel,
                index: index as u32,
                name,
                kind,
                vendor: props.vendor_id,
                device_id: props.device_id,
                local_bytes: local,
                api: props.api_version,
                driver_version: props.driver_version,
                uuid: idp.device_uuid,
            });
        }
        out
    }
}

/// What ggml-vulkan's device listing looks at, per physical device, and
/// whether this engine can open the device (see `voxasr::device`).
#[derive(Clone, Debug)]
pub struct GgmlFacts {
    pub index: u32,
    pub name: String,
    /// As `DeviceDesc::kind`.
    pub kind: u32,
    pub vendor: u32,
    /// `VkDriverId`.
    pub driver_id: u32,
    pub uuid: [u8; 16],
    pub luid: Option<[u8; 8]>,
    /// `storageBuffer16BitAccess`, ggml's `ggml_vk_device_is_supported`.
    pub storage16: bool,
    /// Why `DeviceCtx::open` would refuse it, if it would.
    pub unusable: Option<String>,
}

impl Instance {
    /// `GgmlFacts` for every physical device, in enumeration order.
    pub fn ggml_facts(&self) -> Vec<GgmlFacts> {
        let mut out = Vec::new();
        let Ok(pdevs) = (unsafe { self.raw.enumerate_physical_devices() }) else { return out };
        for (index, pd) in pdevs.into_iter().enumerate() {
            let mut idp = vk::PhysicalDeviceIDProperties::default();
            let mut drv = vk::PhysicalDeviceDriverProperties::default();
            let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut idp).push_next(&mut drv);
            unsafe { self.raw.get_physical_device_properties2(pd, &mut p2) };
            let props = p2.properties;
            let mut f11 = vk::PhysicalDeviceVulkan11Features::default();
            let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
            let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut f11).push_next(&mut f12);
            unsafe { self.raw.get_physical_device_features2(pd, &mut f2) };
            let qfs = unsafe { self.raw.get_physical_device_queue_family_properties(pd) };
            let unusable = if !qfs.iter().any(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE)) {
                Some(String::from("no compute queue"))
            } else {
                crate::caps::Caps::probe(&self._entry, &self.raw, pd).missing()
            };
            let kind = match props.device_type {
                vk::PhysicalDeviceType::INTEGRATED_GPU => 1,
                vk::PhysicalDeviceType::DISCRETE_GPU => 2,
                vk::PhysicalDeviceType::VIRTUAL_GPU => 3,
                vk::PhysicalDeviceType::CPU => 4,
                _ => 0,
            };
            out.push(GgmlFacts {
                index: index as u32,
                name: unsafe { CStr::from_ptr(props.device_name.as_ptr()) }.to_string_lossy().into_owned(),
                kind,
                vendor: props.vendor_id,
                driver_id: drv.driver_id.as_raw() as u32,
                uuid: idp.device_uuid,
                luid: if idp.device_luid_valid == vk::TRUE { Some(idp.device_luid) } else { None },
                storage16: f11.storage_buffer16_bit_access == vk::TRUE,
                unusable,
            });
        }
        out
    }
}

impl Drop for Instance {
    fn drop(&mut self) {
        unsafe { self.raw.destroy_instance(None) };
    }
}

#[derive(Clone, Debug)]
pub struct DeviceDesc {
    pub index: u32,
    pub name: String,
    /// 0 other, 1 integrated, 2 discrete, 3 virtual, 4 CPU (software).
    pub kind: u32,
    pub vendor: u32,
    pub device_id: u32,
    pub local_bytes: u64,
    pub api: u32,
    pub driver_version: u32,
    pub uuid: [u8; 16],
    /// Why voxasr cannot run on this device (see `caps`), if it cannot:
    /// `auto` skips it.
    pub missing: Option<String>,
    /// Packed 4x8-bit signed integer dot products are hardware-accelerated.
    pub int_dot_accel: bool,
}

// ---------------------------------------------------------------- faults

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FaultKind {
    DeviceLost,
    FenceTimeout,
}

/// Parse `VOXASR_FAULT`: `kind@N[,kind@N...]`.
pub fn parse_faults(s: &str) -> Result<Vec<(FaultKind, u64)>, String> {
    let mut out = Vec::new();
    for part in s.split(',').map(|p| p.trim()).filter(|p| !p.is_empty()) {
        let Some((kind, n)) = part.split_once('@') else { return Err(format!("VOXASR_FAULT: '{}' is not kind@N", part)) };
        let kind = match kind {
            "device_lost" => FaultKind::DeviceLost,
            "fence_timeout" => FaultKind::FenceTimeout,
            _ => return Err(format!("VOXASR_FAULT: unknown fault '{}' (device_lost, fence_timeout)", kind)),
        };
        let n: u64 = n.parse().map_err(|_| format!("VOXASR_FAULT: bad count in '{}'", part))?;
        if n == 0 {
            return Err(String::from("VOXASR_FAULT: counts start at 1"));
        }
        out.push((kind, n));
    }
    Ok(out)
}

// ---------------------------------------------------------------- device

pub struct DeviceCtx {
    pub desc: DeviceDesc,
    device: ash::Device,
    queue: Mutex<vk::Queue>,
    family: u32,
    layout: vk::PipelineLayout,
    pipelines: Vec<vk::Pipeline>,
    /// Packed int8 dot products are enabled (the INT_DOT_KERNELS pipelines exist).
    pub int_dot: bool,
    /// Cooperative matrices are enabled (the COOPMAT_KERNELS pipelines exist).
    pub coopmat: bool,
    mem_props: vk::PhysicalDeviceMemoryProperties,
    ts_period: f64,
    ts_valid: bool,
    lost: AtomicBool,
    /// A fence wait timed out: work may still be running, so drops wait for
    /// it (briefly) and leak what they can't safely free.
    hung: AtomicBool,
    /// Set when a hung stream could not be waited out: nothing more is freed.
    leak: AtomicBool,
    submits: AtomicU64,
    faults: Vec<(FaultKind, u64)>,
    prof: bool,
    submit_trace: bool,
    // Last, so it is dropped after the device.
    _instance: Arc<Instance>,
}

impl DeviceCtx {
    /// Open physical device `index` of `instance`.
    pub fn open(instance: Arc<Instance>, index: u32) -> Result<Arc<DeviceCtx>, String> {
        let faults = match std::env::var("VOXASR_FAULT") {
            Ok(s) => parse_faults(&s)?,
            Err(_) => Vec::new(),
        };
        let desc = match instance.devices().into_iter().find(|d| d.index == index) {
            Some(d) => d,
            None => return Err(format!("no Vulkan device {}", index)),
        };
        let raw = &instance.raw;
        let pdevs = unsafe { raw.enumerate_physical_devices() }.map_err(|e| format!("{:?}", e))?;
        let pd = pdevs[index as usize];
        let props = unsafe { raw.get_physical_device_properties(pd) };
        let qfs = unsafe { raw.get_physical_device_queue_family_properties(pd) };
        // The first family with compute (on AMD the graphics queue, which gets
        // the whole GPU); VOXVK_ASYNC_COMPUTE=1 picks a compute-only family.
        let mut family = None;
        let want_async = std::env::var("VOXVK_ASYNC_COMPUTE").map(|v| v == "1").unwrap_or(false);
        for (i, q) in qfs.iter().enumerate() {
            if want_async && q.queue_flags.contains(vk::QueueFlags::COMPUTE) && !q.queue_flags.contains(vk::QueueFlags::GRAPHICS) {
                family = Some(i as u32);
                break;
            }
        }
        if family.is_none() {
            family = qfs.iter().position(|q| q.queue_flags.contains(vk::QueueFlags::COMPUTE)).map(|i| i as u32);
        }
        let Some(family) = family else { return Err(String::from("no compute queue")) };
        let ts_valid = qfs[family as usize].timestamp_valid_bits > 0 && props.limits.timestamp_compute_and_graphics == vk::TRUE;

        let caps = crate::caps::Caps::probe(&instance._entry, raw, pd);
        if let Some(m) = caps.missing() {
            return Err(m);
        }
        let usable = caps.kernels()?;
        // Packed int8 dot products (VK_KHR_shader_integer_dot_product), for
        // the integer Q8_0 GEMM; without them its pipelines are not built.
        let int_dot = caps.int_dot;
        // Cooperative matrices (VK_KHR_cooperative_matrix) for the f16 GEMM,
        // when the device has the shape the kernel uses (see `Caps`) and
        // the kernel fits.
        let coopmat = caps.coopmat && COOPMAT_KERNELS.iter().all(|&k| usable[k as usize]);
        let prio = [1.0f32];
        let qinfo = [vk::DeviceQueueCreateInfo::default().queue_family_index(family).queue_priorities(&prio)];
        let wanted = |k: usize| usable[k] && (coopmat || !COOPMAT_KERNELS.contains(&(k as u32)));
        let req_sg: Vec<Option<u32>> = (0..SPIRV.len())
            .map(|k| if wanted(k) { caps.required_subgroup_size(k).unwrap_or(None) } else { None })
            .collect();
        let need_sgc = req_sg.iter().any(|s| s.is_some());
        let mut f12 = vk::PhysicalDeviceVulkan12Features::default().buffer_device_address(true).shader_float16(coopmat);
        let mut sgc_on = vk::PhysicalDeviceSubgroupSizeControlFeatures::default().subgroup_size_control(true);
        let mut dot_on = vk::PhysicalDeviceShaderIntegerDotProductFeatures::default().shader_integer_dot_product(true);
        let mut cm_on = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default().cooperative_matrix(true);
        let mut ext_names = Vec::new();
        let mut dinfo = vk::DeviceCreateInfo::default().queue_create_infos(&qinfo).push_next(&mut f12);
        if need_sgc {
            ext_names.push(vk::EXT_SUBGROUP_SIZE_CONTROL_NAME.as_ptr());
            dinfo = dinfo.push_next(&mut sgc_on);
        }
        if int_dot {
            ext_names.push(vk::KHR_SHADER_INTEGER_DOT_PRODUCT_NAME.as_ptr());
            dinfo = dinfo.push_next(&mut dot_on);
        }
        if coopmat {
            ext_names.push(vk::KHR_COOPERATIVE_MATRIX_NAME.as_ptr());
            dinfo = dinfo.push_next(&mut cm_on);
        }
        dinfo = dinfo.enabled_extension_names(&ext_names);
        let device = unsafe { raw.create_device(pd, &dinfo, None) }.map_err(|e| format!("vkCreateDevice: {:?}", e))?;
        let queue = unsafe { device.get_device_queue(family, 0) };
        let range = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).offset(0).size(PUSH_BYTES)];
        let layout = match unsafe { device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&range), None) } {
            Ok(l) => l,
            Err(e) => {
                unsafe { device.destroy_device(None) };
                return Err(format!("vkCreatePipelineLayout: {:?}", e));
            }
        };
        // Compiled on several threads: with a cold driver cache (first run,
        // or after a driver update) one at a time takes over a second.
        // Kernels this device cannot run (and that have a fallback) are left
        // null; `has` reports them.
        let workers = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).clamp(1, 8);
        // Largest modules first (a fair proxy for compile time), so the few
        // slow ones start together instead of finishing last.
        let mut order: Vec<usize> = (0..SPIRV.len()).collect();
        order.sort_by_key(|&k| std::cmp::Reverse(SPIRV[k].len()));
        let next = AtomicU64::new(0);
        let built: Vec<Vec<(usize, Result<vk::Pipeline, String>)>> = std::thread::scope(|s| {
            let handles: Vec<_> = (0..workers)
                .map(|_| {
                    s.spawn(|| {
                        let mut mine = Vec::new();
                        loop {
                            let i = next.fetch_add(1, Ordering::Relaxed) as usize;
                            let Some(&k) = order.get(i) else { break };
                            mine.push((k, if wanted(k) { make_pipeline(&device, layout, SPIRV[k], req_sg[k]) } else { Ok(vk::Pipeline::null()) }));
                        }
                        mine
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap_or_default()).collect()
        });
        let mut pipelines = vec![vk::Pipeline::null(); SPIRV.len()];
        let mut done = 0usize;
        let mut failed = None;
        for (k, r) in built.into_iter().flatten() {
            done += 1;
            match r {
                Ok(p) => pipelines[k] = p,
                Err(e) => failed = Some(e),
            }
        }
        if failed.is_none() && done != SPIRV.len() {
            failed = Some(String::from("pipeline: a compile thread panicked"));
        }
        if let Some(e) = failed {
            unsafe {
                for p in &pipelines {
                    device.destroy_pipeline(*p, None);
                }
                device.destroy_pipeline_layout(layout, None);
                device.destroy_device(None);
            }
            return Err(e);
        }
        let mem_props = unsafe { raw.get_physical_device_memory_properties(pd) };
        Ok(Arc::new(DeviceCtx {
            desc,
            device,
            queue: Mutex::new(queue),
            family,
            layout,
            pipelines,
            int_dot,
            coopmat,
            mem_props,
            ts_period: props.limits.timestamp_period as f64,
            ts_valid,
            lost: AtomicBool::new(false),
            hung: AtomicBool::new(false),
            leak: AtomicBool::new(false),
            submits: AtomicU64::new(0),
            faults,
            prof: std::env::var("VOXVK_PROFILE").map(|v| v == "1").unwrap_or(false),
            submit_trace: std::env::var("VOXVK_SUBMIT_TRACE").map(|v| v == "1").unwrap_or(false),
            _instance: instance,
        }))
    }

    /// Whether `kernel`'s pipeline exists on this device.
    pub fn has(&self, kernel: u32) -> bool {
        self.pipelines.get(kernel as usize).map(|p| *p != vk::Pipeline::null()).unwrap_or(false)
    }

    pub fn is_lost(&self) -> bool {
        self.lost.load(Ordering::Acquire)
    }

    pub fn mark_lost(&self) {
        self.lost.store(true, Ordering::Release);
    }

    fn check(&self) -> Result<(), EngineError> {
        if self.is_lost() {
            Err(EngineError::DeviceLost)
        } else {
            Ok(())
        }
    }

    /// A device-local buffer (`host` false) or a mapped host-visible one.
    pub fn buffer(self: &Arc<Self>, size: u64, host: bool) -> Result<Buffer, EngineError> {
        self.check()?;
        let d = &self.device;
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST;
        let info = vk::BufferCreateInfo::default().size(size.max(16)).usage(usage).sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buf = unsafe { d.create_buffer(&info, None) }.map_err(|e| engine_err(self, "vkCreateBuffer", e))?;
        let req = unsafe { d.get_buffer_memory_requirements(buf) };
        let (want, prefer) = if host {
            (vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT, vk::MemoryPropertyFlags::HOST_CACHED)
        } else {
            (vk::MemoryPropertyFlags::DEVICE_LOCAL, vk::MemoryPropertyFlags::DEVICE_LOCAL)
        };
        let Some(ty) = find_memory(&self.mem_props, req.memory_type_bits, want, prefer) else {
            unsafe { d.destroy_buffer(buf, None) };
            return Err(EngineError::Unsupported(String::from("no suitable memory type")));
        };
        let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let alloc = vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ty).push_next(&mut flags);
        let mem = match unsafe { d.allocate_memory(&alloc, None) } {
            Ok(m) => m,
            Err(e) => {
                unsafe { d.destroy_buffer(buf, None) };
                return Err(engine_err(self, "vkAllocateMemory", e));
            }
        };
        if let Err(e) = unsafe { d.bind_buffer_memory(buf, mem, 0) } {
            unsafe {
                d.destroy_buffer(buf, None);
                d.free_memory(mem, None);
            }
            return Err(engine_err(self, "vkBindBufferMemory", e));
        }
        let addr = unsafe { d.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buf)) };
        let mut map = std::ptr::null_mut();
        if host {
            match unsafe { d.map_memory(mem, 0, size.max(16), vk::MemoryMapFlags::empty()) } {
                Ok(p) => map = p as *mut u8,
                Err(e) => {
                    unsafe {
                        d.destroy_buffer(buf, None);
                        d.free_memory(mem, None);
                    }
                    return Err(engine_err(self, "vkMapMemory", e));
                }
            }
        }
        Ok(Buffer { ctx: self.clone(), buf, mem, size, addr, map })
    }

    /// Which fault, if any, the submission just counted should fake.
    fn fault_for_next_submit(&self) -> Option<FaultKind> {
        let n = self.submits.fetch_add(1, Ordering::AcqRel) + 1;
        self.faults.iter().find(|f| f.1 == n).map(|f| f.0)
    }
}

fn make_pipeline(
    device: &ash::Device,
    layout: vk::PipelineLayout,
    code: &[u8],
    required_subgroup_size: Option<u32>,
) -> Result<vk::Pipeline, String> {
    let words = ash::util::read_spv(&mut std::io::Cursor::new(code)).map_err(|e| format!("spirv: {:?}", e))?;
    let module = unsafe { device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None) }.map_err(|e| format!("{:?}", e))?;
    let mut req_sg = vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo::default()
        .required_subgroup_size(required_subgroup_size.unwrap_or(0));
    let mut stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
    if required_subgroup_size.is_some() {
        stage = stage.push_next(&mut req_sg);
    }
    let info = [vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)];
    let p = unsafe { device.create_compute_pipelines(vk::PipelineCache::null(), &info, None) };
    unsafe { device.destroy_shader_module(module, None) };
    match p {
        Ok(p) => Ok(p[0]),
        Err((_, e)) => Err(format!("pipeline: {:?}", e)),
    }
}

impl Drop for DeviceCtx {
    fn drop(&mut self) {
        if self.leak.load(Ordering::Acquire) {
            // A submission never finished: destroying the device under it is
            // not safe. Its memory goes back when the process exits.
            return;
        }
        unsafe {
            let _ = self.device.device_wait_idle();
            for p in &self.pipelines {
                self.device.destroy_pipeline(*p, None);
            }
            self.device.destroy_pipeline_layout(self.layout, None);
            self.device.destroy_device(None);
        }
    }
}

fn find_memory(props: &vk::PhysicalDeviceMemoryProperties, bits: u32, want: vk::MemoryPropertyFlags, prefer: vk::MemoryPropertyFlags) -> Option<u32> {
    let mut fallback = None;
    for i in 0..props.memory_type_count {
        let flags = props.memory_types[i as usize].property_flags;
        if bits & (1 << i) != 0 && flags.contains(want) {
            if flags.contains(prefer) {
                return Some(i);
            }
            if fallback.is_none() {
                fallback = Some(i);
            }
        }
    }
    fallback
}

// ---------------------------------------------------------------- buffer

pub struct Buffer {
    ctx: Arc<DeviceCtx>,
    buf: vk::Buffer,
    mem: vk::DeviceMemory,
    pub size: u64,
    pub addr: u64,
    /// Host mapping, or null for device-local memory.
    map: *mut u8,
}

// The mapping is only written through `&mut self`, and read through `&self`
// only for bytes no submission is writing (the callers' protocol).
unsafe impl Send for Buffer {}
unsafe impl Sync for Buffer {}

impl Buffer {
    /// Copy `data` into the mapped buffer at byte `offset`.
    pub fn host_write(&mut self, offset: u64, data: &[u8]) -> Result<(), EngineError> {
        if self.map.is_null() || !voxasr_core::extents::range_fits(self.size, offset, data.len() as u64) {
            return Err(EngineError::Failed(String::from("host_write: not mapped or out of range")));
        }
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), self.map.add(offset as usize), data.len()) };
        Ok(())
    }

    /// Copy bytes out of the mapped buffer at `offset`.
    pub fn host_read(&self, offset: u64, out: &mut [u8]) -> Result<(), EngineError> {
        if self.map.is_null() || !voxasr_core::extents::range_fits(self.size, offset, out.len() as u64) {
            return Err(EngineError::Failed(String::from("host_read: not mapped or out of range")));
        }
        unsafe { std::ptr::copy_nonoverlapping(self.map.add(offset as usize), out.as_mut_ptr(), out.len()) };
        Ok(())
    }

    /// The mapped bytes `[offset, offset + len)`, for filling in place.
    fn host_slice(&mut self, offset: usize, len: usize) -> Result<&mut [u8], String> {
        if self.map.is_null() || !voxasr_core::extents::range_fits(self.size, offset as u64, len as u64) {
            return Err(String::from("host_slice: not mapped or out of range"));
        }
        Ok(unsafe { std::slice::from_raw_parts_mut(self.map.add(offset), len) })
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        if self.ctx.leak.load(Ordering::Acquire) {
            return;
        }
        unsafe {
            if !self.map.is_null() {
                self.ctx.device.unmap_memory(self.mem);
            }
            self.ctx.device.destroy_buffer(self.buf, None);
            self.ctx.device.free_memory(self.mem, None);
        }
    }
}

pub fn f32_bytes(v: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, v.len() * 4) }
}

pub fn f32_bytes_mut(v: &mut [f32]) -> &mut [u8] {
    unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, v.len() * 4) }
}

// ---------------------------------------------------------------- stream

/// Rates the timeout assumes before a device has been measured, in
/// multiply-adds per nanosecond (so GMAC/s).
fn prior_rate(kind: u32) -> f64 {
    match kind {
        2 => 1000.0,
        1 => 150.0,
        4 => 10.0,
        _ => 50.0,
    }
}

/// Timing and size of one compute submission.
#[derive(Clone, Copy, Debug, Default)]
pub struct SubmitTiming {
    pub gpu_ns: i64,
    pub wall_ns: u64,
    pub dispatches: u64,
    pub macs: f64,
    pub timeout_ns: u64,
}

pub struct Stream {
    pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    xfer: vk::CommandBuffer,
    fence: vk::Fence,
    /// The fence has a submission that hasn't been waited out.
    pending: bool,
    pub staging: Buffer,
    queries: vk::QueryPool,
    prof_pool: vk::QueryPool,
    prof_kernels: Vec<u32>,
    prof_ns: [u64; PROF_KERNELS],
    prof_calls: [u64; PROF_KERNELS],
    recording: bool,
    /// Work recorded in the open batch, for the fence timeout.
    batch_macs: f64,
    batch_dispatches: u64,
    /// Measured device rate (MAC/ns), the slowest seen on a large batch.
    rate: f64,
    pub last_timeout_ns: u64,
    pub last_submit: SubmitTiming,
    /// Copies written into staging and not yet submitted (`stage`):
    /// destination buffer and region, and the staging bytes in use.
    staged: Vec<(vk::Buffer, vk::BufferCopy)>,
    staged_at: u64,
    // Last, so it is dropped after the handles above.
    ctx: Arc<DeviceCtx>,
}

impl Stream {
    pub fn new(ctx: &Arc<DeviceCtx>, staging_bytes: u64) -> Result<Stream, EngineError> {
        ctx.check()?;
        let d = &ctx.device;
        let pool = unsafe {
            d.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(ctx.family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER), None)
        }
        .map_err(|e| engine_err(ctx, "vkCreateCommandPool", e))?;
        let staging = match ctx.buffer(staging_bytes, true) {
            Ok(b) => b,
            Err(e) => {
                unsafe { d.destroy_command_pool(pool, None) };
                return Err(e);
            }
        };
        // From here on, Stream's drop frees what was made.
        let mut s = Stream {
            pool,
            cmd: vk::CommandBuffer::null(),
            xfer: vk::CommandBuffer::null(),
            fence: vk::Fence::null(),
            pending: false,
            staging,
            queries: vk::QueryPool::null(),
            prof_pool: vk::QueryPool::null(),
            prof_kernels: Vec::new(),
            prof_ns: [0; PROF_KERNELS],
            prof_calls: [0; PROF_KERNELS],
            recording: false,
            batch_macs: 0.0,
            batch_dispatches: 0,
            rate: prior_rate(ctx.desc.kind),
            last_timeout_ns: 0,
            last_submit: SubmitTiming::default(),
            staged: Vec::new(),
            staged_at: 0,
            ctx: ctx.clone(),
        };
        let cbs = unsafe { d.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(2)) }
            .map_err(|e| engine_err(ctx, "vkAllocateCommandBuffers", e))?;
        s.cmd = cbs[0];
        s.xfer = cbs[1];
        s.fence = unsafe { d.create_fence(&vk::FenceCreateInfo::default(), None) }.map_err(|e| engine_err(ctx, "vkCreateFence", e))?;
        s.queries = unsafe { d.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(2), None) }
            .map_err(|e| engine_err(ctx, "vkCreateQueryPool", e))?;
        if ctx.prof && ctx.ts_valid {
            s.prof_pool = unsafe { d.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(PROF_SLOTS), None) }
                .map_err(|e| engine_err(ctx, "vkCreateQueryPool", e))?;
        }
        Ok(s)
    }

    pub fn ctx(&self) -> &Arc<DeviceCtx> {
        &self.ctx
    }

    pub fn recording(&self) -> bool {
        self.recording
    }

    pub fn batch_macs(&self) -> f64 {
        self.batch_macs
    }

    pub fn batch_dispatches(&self) -> u64 {
        self.batch_dispatches
    }

    pub fn profiling(&self) -> bool {
        self.prof_pool != vk::QueryPool::null()
    }

    /// Grow the staging buffer to at least `bytes` (not while recording).
    pub fn ensure_staging(&mut self, bytes: u64) -> Result<(), EngineError> {
        if self.staging.size >= bytes {
            return Ok(());
        }
        if self.recording {
            return Err(EngineError::Failed(String::from("staging grown while recording")));
        }
        let mut size = self.staging.size.max(1 << 20);
        while size < bytes {
            size *= 2;
        }
        self.staging = self.ctx.buffer(size, true)?;
        Ok(())
    }

    /// Wait for the fence of the last submission and reset it.
    fn wait(&mut self, timeout_ns: u64) -> Result<(), EngineError> {
        let d = &self.ctx.device;
        match unsafe { d.wait_for_fences(&[self.fence], true, timeout_ns) } {
            Ok(()) => {}
            Err(vk::Result::TIMEOUT) => {
                // The queue may still be running it: the device is no longer
                // trusted, and drops will wait for it before freeing.
                self.ctx.hung.store(true, Ordering::Release);
                self.ctx.mark_lost();
                return Err(EngineError::Timeout);
            }
            Err(e) => return Err(engine_err(&self.ctx, "vkWaitForFences", e)),
        }
        self.pending = false;
        unsafe { d.reset_fences(&[self.fence]) }.map_err(|e| engine_err(&self.ctx, "vkResetFences", e))
    }

    fn submit_raw(&mut self, cb: vk::CommandBuffer) -> Result<(), EngineError> {
        let cmds = [cb];
        let submit = vk::SubmitInfo::default().command_buffers(&cmds);
        let q = match self.ctx.queue.lock() {
            Ok(q) => q,
            Err(p) => p.into_inner(),
        };
        unsafe { self.ctx.device.queue_submit(*q, &[submit], self.fence) }.map_err(|e| engine_err(&self.ctx, "vkQueueSubmit", e))?;
        self.pending = true;
        Ok(())
    }

    /// Record `f` into the transfer command buffer, submit it and wait.
    fn run_xfer(&mut self, f: impl FnOnce(&ash::Device, vk::CommandBuffer)) -> Result<(), EngineError> {
        self.ctx.check()?;
        let d = self.ctx.device.clone();
        unsafe {
            d.reset_command_buffer(self.xfer, vk::CommandBufferResetFlags::empty()).map_err(|e| engine_err(&self.ctx, "reset", e))?;
            d.begin_command_buffer(self.xfer, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))
                .map_err(|e| engine_err(&self.ctx, "begin", e))?;
            f(&d, self.xfer);
            d.end_command_buffer(self.xfer).map_err(|e| engine_err(&self.ctx, "end", e))?;
        }
        self.submit_raw(self.xfer)?;
        // A transfer of at most the staging buffer: seconds mean a hang.
        self.wait(MIN_TIMEOUT_NS * 5)
    }

    /// Queue a copy of `len` bytes into `dst` at `offset`: `fill` writes
    /// them straight into staging, and the copies go in one submission when
    /// staging is full or at `flush_staged` (loading ~200 tensors with a
    /// submit-and-wait each cost a round trip per tensor). `dst` must live
    /// until the flush.
    pub fn stage(&mut self, dst: &Buffer, offset: u64, len: usize, fill: &mut dyn FnMut(&mut [u8])) -> Result<(), EngineError> {
        if !voxasr_core::extents::range_fits(dst.size, offset, len as u64) {
            return Err(EngineError::Failed(String::from("stage: out of range")));
        }
        if len as u64 > self.staging.size {
            let mut v = vec![0u8; len];
            fill(&mut v);
            return self.write(dst, offset, &v);
        }
        if self.staged_at + len as u64 > self.staging.size {
            self.flush_staged()?;
        }
        let at = self.staged_at;
        fill(self.staging.host_slice(at as usize, len).map_err(EngineError::Failed)?);
        self.staged.push((dst.buf, vk::BufferCopy { src_offset: at, dst_offset: offset, size: len as u64 }));
        self.staged_at = (at + len as u64).div_ceil(16) * 16;
        Ok(())
    }

    /// Submit the staged copies and wait for them.
    pub fn flush_staged(&mut self) -> Result<(), EngineError> {
        if self.staged.is_empty() {
            return Ok(());
        }
        let regions = std::mem::take(&mut self.staged);
        self.staged_at = 0;
        let src = self.staging.buf;
        self.run_xfer(|d, cb| unsafe {
            for (dst, r) in &regions {
                d.cmd_copy_buffer(cb, src, *dst, std::slice::from_ref(r));
            }
        })
    }

    /// Copy `data` into `dst` at byte `offset`, through staging (synchronous).
    pub fn write(&mut self, dst: &Buffer, offset: u64, data: &[u8]) -> Result<(), EngineError> {
        if !voxasr_core::extents::range_fits(dst.size, offset, data.len() as u64) {
            return Err(EngineError::Failed(String::from("write: out of range")));
        }
        self.flush_staged()?;
        let mut done: usize = 0;
        let chunk = self.staging.size as usize;
        while done < data.len() {
            let n = (data.len() - done).min(chunk);
            self.staging.host_write(0, &data[done..done + n])?;
            let (src, dstb) = (self.staging.buf, dst.buf);
            let at = offset + done as u64;
            self.run_xfer(|d, cb| unsafe {
                let region = vk::BufferCopy { src_offset: 0, dst_offset: at, size: n as u64 };
                d.cmd_copy_buffer(cb, src, dstb, &[region]);
            })?;
            done += n;
        }
        Ok(())
    }

    /// Copy bytes of `src` at `offset` into `out`, through staging (synchronous).
    pub fn read(&mut self, src: &Buffer, offset: u64, out: &mut [u8]) -> Result<(), EngineError> {
        if !voxasr_core::extents::range_fits(src.size, offset, out.len() as u64) {
            return Err(EngineError::Failed(String::from("read: out of range")));
        }
        self.flush_staged()?;
        let mut done: usize = 0;
        let chunk = self.staging.size as usize;
        while done < out.len() {
            let n = (out.len() - done).min(chunk);
            let (srcb, dst) = (src.buf, self.staging.buf);
            let at = offset + done as u64;
            self.run_xfer(|d, cb| unsafe {
                let before = vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::TRANSFER_READ);
                d.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[before], &[], &[]);
                let region = vk::BufferCopy { src_offset: at, dst_offset: 0, size: n as u64 };
                d.cmd_copy_buffer(cb, srcb, dst, &[region]);
                let after = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::HOST_READ);
                d.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST, vk::DependencyFlags::empty(), &[after], &[], &[]);
            })?;
            self.staging.host_read(0, &mut out[done..done + n])?;
            done += n;
        }
        Ok(())
    }

    /// Start recording a batch.
    pub fn begin(&mut self) -> Result<(), EngineError> {
        self.ctx.check()?;
        if self.recording {
            return Ok(());
        }
        let d = &self.ctx.device;
        unsafe {
            d.reset_command_buffer(self.cmd, vk::CommandBufferResetFlags::empty()).map_err(|e| engine_err(&self.ctx, "reset", e))?;
            d.begin_command_buffer(self.cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))
                .map_err(|e| engine_err(&self.ctx, "vkBeginCommandBuffer", e))?;
            // Make earlier transfers visible to the shaders.
            let b = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE | vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE);
            d.cmd_pipeline_barrier(self.cmd, vk::PipelineStageFlags::TRANSFER | vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::COMPUTE_SHADER, vk::DependencyFlags::empty(), &[b], &[], &[]);
            if self.ctx.ts_valid {
                d.cmd_reset_query_pool(self.cmd, self.queries, 0, 2);
                d.cmd_write_timestamp(self.cmd, vk::PipelineStageFlags::TOP_OF_PIPE, self.queries, 0);
            }
            if self.profiling() {
                d.cmd_reset_query_pool(self.cmd, self.prof_pool, 0, PROF_SLOTS);
                d.cmd_write_timestamp(self.cmd, vk::PipelineStageFlags::BOTTOM_OF_PIPE, self.prof_pool, 0);
                self.prof_kernels.clear();
            }
        }
        self.recording = true;
        self.batch_macs = 0.0;
        self.batch_dispatches = 0;
        Ok(())
    }

    /// Record one dispatch of `kernel` with `push` (up to 32 words) as push
    /// constants, followed by a compute-to-compute barrier. `macs` is the
    /// work it does (for the fence timeout).
    pub fn dispatch(&mut self, kernel: u32, push: &[u32], groups: [u32; 3], macs: f64) -> Result<(), EngineError> {
        if !self.recording {
            self.begin()?;
        }
        if kernel as usize >= self.ctx.pipelines.len() || push.len() * 4 > PUSH_BYTES as usize {
            return Err(EngineError::Failed(String::from("dispatch: bad kernel or push constants")));
        }
        if !self.ctx.has(kernel) {
            return Err(EngineError::Unsupported(format!("kernel {} is not available on this device", KERNEL_NAMES[kernel as usize])));
        }
        let mut words = [0u32; (PUSH_BYTES / 4) as usize];
        words[..push.len()].copy_from_slice(push);
        let bytes = unsafe { std::slice::from_raw_parts(words.as_ptr() as *const u8, PUSH_BYTES as usize) };
        let d = &self.ctx.device;
        unsafe {
            d.cmd_bind_pipeline(self.cmd, vk::PipelineBindPoint::COMPUTE, self.ctx.pipelines[kernel as usize]);
            d.cmd_push_constants(self.cmd, self.ctx.layout, vk::ShaderStageFlags::COMPUTE, 0, bytes);
            d.cmd_dispatch(self.cmd, groups[0], groups[1], groups[2]);
            let b = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::SHADER_WRITE).dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE);
            d.cmd_pipeline_barrier(self.cmd, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::COMPUTE_SHADER, vk::DependencyFlags::empty(), &[b], &[], &[]);
            if self.profiling() && (self.prof_kernels.len() as u32) + 1 < PROF_SLOTS {
                self.prof_kernels.push(kernel);
                d.cmd_write_timestamp(self.cmd, vk::PipelineStageFlags::BOTTOM_OF_PIPE, self.prof_pool, self.prof_kernels.len() as u32);
            }
        }
        self.batch_macs += macs;
        self.batch_dispatches += 1;
        Ok(())
    }

    /// Record a copy of `bytes` between `buf` at `offset` and staging at
    /// `staging_offset` (`to_host`: buffer to staging). Barriers order it
    /// after earlier shader writes and before later reads.
    pub fn copy(&mut self, to_host: bool, buf: &Buffer, offset: u64, staging_offset: u64, bytes: u64) -> Result<(), EngineError> {
        if !self.recording {
            self.begin()?;
        }
        if !voxasr_core::extents::range_fits(buf.size, offset, bytes) || !voxasr_core::extents::range_fits(self.staging.size, staging_offset, bytes) {
            return Err(EngineError::Failed(String::from("copy: out of range")));
        }
        let d = &self.ctx.device;
        unsafe {
            let before = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE | vk::AccessFlags::HOST_WRITE)
                .dst_access_mask(vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE);
            d.cmd_pipeline_barrier(self.cmd, vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER | vk::PipelineStageFlags::HOST, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[before], &[], &[]);
            if to_host {
                let region = vk::BufferCopy { src_offset: offset, dst_offset: staging_offset, size: bytes };
                d.cmd_copy_buffer(self.cmd, buf.buf, self.staging.buf, &[region]);
            } else {
                let region = vk::BufferCopy { src_offset: staging_offset, dst_offset: offset, size: bytes };
                d.cmd_copy_buffer(self.cmd, self.staging.buf, buf.buf, &[region]);
            }
            let after = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::HOST_READ);
            d.cmd_pipeline_barrier(self.cmd, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::HOST, vk::DependencyFlags::empty(), &[after], &[], &[]);
        }
        Ok(())
    }

    /// The fence timeout for the open batch: 20 times the time it should
    /// take at the slowest rate seen (or a prior for the device type), and
    /// never less than 2 s.
    fn timeout_ns(&self) -> u64 {
        let expected = self.batch_macs / self.rate + (self.batch_dispatches as f64) * 20_000.0;
        let t = 20.0 * expected;
        if t > MIN_TIMEOUT_NS as f64 {
            t as u64
        } else {
            MIN_TIMEOUT_NS
        }
    }

    /// Submit the recorded batch without waiting, outside the session
    /// accounting: no fault injection, timing or profile (load-time work such
    /// as `repack_q8_file`).
    fn submit_load(&mut self) -> Result<(), EngineError> {
        self.recording = false;
        self.ctx.check()?;
        unsafe { self.ctx.device.end_command_buffer(self.cmd) }.map_err(|e| engine_err(&self.ctx, "vkEndCommandBuffer", e))?;
        self.submit_raw(self.cmd)?;
        self.batch_macs = 0.0;
        self.batch_dispatches = 0;
        self.prof_kernels.clear();
        Ok(())
    }

    /// Submit the recorded batch and wait for it. Returns the GPU time in
    /// nanoseconds (0 when the queue has no timestamps).
    pub fn submit(&mut self) -> Result<i64, EngineError> {
        if !self.recording {
            self.last_submit = SubmitTiming::default();
            return Ok(0);
        }
        self.recording = false;
        self.ctx.check()?;
        let d = self.ctx.device.clone();
        unsafe {
            if self.ctx.ts_valid {
                d.cmd_write_timestamp(self.cmd, vk::PipelineStageFlags::BOTTOM_OF_PIPE, self.queries, 1);
            }
            d.end_command_buffer(self.cmd).map_err(|e| engine_err(&self.ctx, "vkEndCommandBuffer", e))?;
        }
        let fault = self.ctx.fault_for_next_submit();
        if fault == Some(FaultKind::DeviceLost) {
            self.ctx.mark_lost();
            return Err(EngineError::DeviceLost);
        }
        let wall0 = std::time::Instant::now();
        self.submit_raw(self.cmd)?;
        if fault == Some(FaultKind::FenceTimeout) {
            // Report a timeout whatever the fence says; drops then wait for
            // the work as they would after a real one.
            self.last_timeout_ns = 0;
            self.ctx.hung.store(true, Ordering::Release);
            self.ctx.mark_lost();
            return Err(EngineError::Timeout);
        }
        let timeout = self.timeout_ns();
        self.last_timeout_ns = timeout;
        self.wait(timeout)?;
        let wall_ns = wall0.elapsed().as_nanos() as u64;
        if self.profiling() && !self.prof_kernels.is_empty() {
            let n = self.prof_kernels.len() + 1;
            let mut ts = vec![0u64; n];
            if unsafe { d.get_query_pool_results(self.prof_pool, 0, &mut ts, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT) }.is_ok() {
                for (i, k) in self.prof_kernels.iter().enumerate() {
                    let dt = (ts[i + 1].wrapping_sub(ts[i]) as f64 * self.ctx.ts_period) as u64;
                    self.prof_ns[*k as usize & 127] += dt;
                    self.prof_calls[*k as usize & 127] += 1;
                }
            }
        }
        let mut ns = 0i64;
        if self.ctx.ts_valid {
            let mut ts = [0u64; 2];
            if unsafe { d.get_query_pool_results(self.queries, 0, &mut ts, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT) }.is_ok() {
                ns = ((ts[1].wrapping_sub(ts[0])) as f64 * self.ctx.ts_period) as i64;
            }
        }
        // Learn the device's rate from batches big enough to measure it.
        if ns > 1_000_000 && self.batch_macs > 1e8 {
            let r = self.batch_macs / ns as f64;
            if r < self.rate {
                self.rate = r;
            }
        }
        self.last_submit = SubmitTiming {
            gpu_ns: ns,
            wall_ns,
            dispatches: self.batch_dispatches,
            macs: self.batch_macs,
            timeout_ns: timeout,
        };
        if self.ctx.submit_trace {
            let seq = self.ctx.submits.load(Ordering::Relaxed);
            eprintln!(
                "submit #{}: gpu {:.2} ms wall {:.2} ms dispatches {} macs {:.2}G timeout {:.2} s",
                seq,
                ns as f64 / 1e6,
                wall_ns as f64 / 1e6,
                self.batch_dispatches,
                self.batch_macs / 1e9,
                timeout as f64 / 1e9
            );
        }
        Ok(ns)
    }

    /// Read `bytes` of the file at `path` from `file_offset` into `dst` at
    /// `offset`: the staging buffer in two halves, four parallel `pread`s
    /// per half, the device copying one half while the next is read.
    pub fn file_to_buffer(&mut self, path: &str, file_offset: u64, bytes: u64, dst: &Buffer, offset: u64) -> Result<(), String> {
        if !voxasr_core::extents::range_fits(dst.size, offset, bytes) {
            return Err(String::from("file_to_buffer: out of range"));
        }
        self.flush_staged().map_err(|e| e.to_string())?;
        let file = std::fs::File::open(path).map_err(|e| format!("{}: {}", path, e))?;
        let half = self.staging.size / 2;
        let mut done: u64 = 0;
        let mut slot: u64 = 0;
        while done < bytes {
            let n = (bytes - done).min(half);
            let base = (slot * half) as usize;
            {
                let stage = self.staging.host_slice(base, n as usize)?;
                read_parallel(&file, stage, file_offset + done).map_err(|e| format!("{}: {}", path, e))?;
            }
            if self.pending {
                self.wait(MIN_TIMEOUT_NS * 5).map_err(|e| e.to_string())?;
            }
            let d = self.ctx.device.clone();
            let (src, dstb) = (self.staging.buf, dst.buf);
            unsafe {
                d.reset_command_buffer(self.xfer, vk::CommandBufferResetFlags::empty()).map_err(|e| format!("{:?}", e))?;
                d.begin_command_buffer(self.xfer, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).map_err(|e| format!("{:?}", e))?;
                let region = vk::BufferCopy { src_offset: base as u64, dst_offset: offset + done, size: n };
                d.cmd_copy_buffer(self.xfer, src, dstb, &[region]);
                d.end_command_buffer(self.xfer).map_err(|e| format!("{:?}", e))?;
            }
            self.submit_raw(self.xfer).map_err(|e| e.to_string())?;
            done += n;
            slot ^= 1;
        }
        if self.pending {
            self.wait(MIN_TIMEOUT_NS * 5).map_err(|e| e.to_string())?;
        }
        Ok(())
    }

    /// Repack Q8_0 weights, `(offset in the file at path, destination,
    /// blocks)`, on the device. The raw blocks pass through a device buffer
    /// half the size of staging, since shaders read host memory slowly on
    /// some cards. As in `file_to_buffer`, one half is read while the device
    /// works on the other.
    pub fn repack_q8_file(&mut self, path: &str, mut weights: Vec<(u64, u64, usize)>) -> Result<(), EngineError> {
        weights.retain(|w| w.2 > 0);
        if weights.is_empty() {
            return Ok(());
        }
        weights.sort_unstable();
        // 16 bytes of slack: repack_q8 may read one word past an odd block.
        let raw = self.ctx.buffer(self.staging.size / 2 + 16, false)?;
        let done = self.repack_q8_pieces(path, &weights, &raw);
        // `raw` must outlive the last submission, also after an error.
        let idle = if self.pending { self.wait(MIN_TIMEOUT_NS * 5) } else { Ok(()) };
        done.and(idle)
    }

    fn repack_q8_pieces(&mut self, path: &str, weights: &[(u64, u64, usize)], raw: &Buffer) -> Result<(), EngineError> {
        let fail = |e: std::io::Error| EngineError::Failed(format!("{}: {}", path, e));
        let file = std::fs::File::open(path).map_err(fail)?;
        let half = self.staging.size / 2;
        let (mut next, mut block, mut slot) = (0, 0, 0);
        while next < weights.len() {
            // The blocks in the next `half` bytes of the file, as push constants.
            let start = weights[next].0 + block as u64 * 34;
            let mut end = start;
            let mut pieces: Vec<[u32; 7]> = Vec::new();
            while let Some(&(offset, dst, blocks)) = weights.get(next) {
                // Before `start` when two weights share a tensor.
                let Some(at) = (offset + block as u64 * 34).checked_sub(start) else { break };
                // Whole pairs: the shader writes two scales at a time.
                let n = (blocks - block).min((half.saturating_sub(at) / 68 * 2) as usize);
                if n == 0 {
                    break;
                }
                let (src, vals, scales) = (raw.addr + at, dst + block as u64 * 32, dst + blocks as u64 * 32 + block as u64 * 2);
                pieces.push([src as u32, (src >> 32) as u32, vals as u32, (vals >> 32) as u32, scales as u32, (scales >> 32) as u32, n as u32]);
                end = end.max(start + at + n as u64 * 34);
                block += n;
                if block == blocks {
                    next += 1;
                    block = 0;
                }
            }
            let stage = self.staging.host_slice((slot * half) as usize, (end - start) as usize).map_err(EngineError::Failed)?;
            read_parallel(&file, stage, start).map_err(fail)?;
            if self.pending {
                self.wait(MIN_TIMEOUT_NS * 5)?;
            }
            self.copy(false, raw, 0, slot * half, end - start)?;
            for p in &pieces {
                self.dispatch(crate::vk::K_REPACK_Q8, p, [p[6].div_ceil(2).div_ceil(256), 1, 1], 0.0)?;
            }
            self.submit_load()?;
            slot ^= 1;
        }
        Ok(())
    }

    /// Per-kernel GPU ns and calls since the last call (VOXVK_PROFILE=1).
    pub fn take_kernel_times(&mut self) -> Option<([u64; PROF_KERNELS], [u64; PROF_KERNELS])> {
        if !self.profiling() {
            return None;
        }
        let r = (self.prof_ns, self.prof_calls);
        self.prof_ns = [0; PROF_KERNELS];
        self.prof_calls = [0; PROF_KERNELS];
        Some(r)
    }
}

/// Fill `out` from `file` at `offset`, with four parallel `pread`s.
fn read_parallel(file: &std::fs::File, out: &mut [u8], offset: u64) -> std::io::Result<()> {
    use std::os::unix::fs::FileExt;
    let quarter = out.len().div_ceil(4).max(1);
    std::thread::scope(|s| {
        let handles: Vec<_> = out.chunks_mut(quarter).enumerate().map(|(i, part)| s.spawn(move || file.read_exact_at(part, offset + (i * quarter) as u64))).collect();
        handles.into_iter().map(|h| h.join().unwrap_or_else(|_| Err(std::io::Error::other("reader panicked")))).collect()
    })
}

impl Drop for Stream {
    fn drop(&mut self) {
        let ctx = self.ctx.clone();
        if ctx.leak.load(Ordering::Acquire) {
            return;
        }
        if self.pending {
            // A submission timed out (or was abandoned): give it a moment to
            // finish before freeing what it uses.
            let ok = unsafe { ctx.device.wait_for_fences(&[self.fence], true, DROP_WAIT_NS) }.is_ok();
            if !ok && ctx.hung.load(Ordering::Acquire) {
                ctx.leak.store(true, Ordering::Release);
                return;
            }
        }
        let d = &ctx.device;
        unsafe {
            if self.prof_pool != vk::QueryPool::null() {
                d.destroy_query_pool(self.prof_pool, None);
            }
            if self.queries != vk::QueryPool::null() {
                d.destroy_query_pool(self.queries, None);
            }
            if self.fence != vk::Fence::null() {
                d.destroy_fence(self.fence, None);
            }
            d.destroy_command_pool(self.pool, None);
        }
    }
}
