//! What a device must have to run voxasr, probed before a device is opened.
//!
//! Required (without them the device is not used and `auto` picks the CPU):
//! Vulkan 1.2, `bufferDeviceAddress` (every buffer is reached by address),
//! and compute-stage subgroups of at least 16 invocations with the basic,
//! arithmetic and clustered operations (reductions use clusters of 8 and
//! 16). Per kernel, its workgroup memory and size must fit the device's
//! limits: a kernel that does not fit is left out when another kernel can
//! do its work ([`OPTIONAL`]), and otherwise the device is not used.
//!
//! Optional: `shaderIntegerDotProduct` with signed 4x8-bit packed dot
//! products reported as accelerated (the int8 GEMMs; the f32 GEMMs run
//! otherwise). Cooperative matrices (`VK_KHR_cooperative_matrix` with a
//! 16x16x16 f16 x f16 -> f32 subgroup shape, `shaderFloat16`, subgroups of
//! 32 or 64) for Whisper's large f16 GEMM (the regular GEMMs otherwise;
//! turnip has no cooperative matrices, and Adreno X1's 128-wide subgroups
//! would not fit the kernel's split either). Mesa's turnip exposes the extension on Adreno but reports
//! signed packed products as not accelerated (it emulates them), so there
//! the f32 GEMMs are the default; `VOXVK_INT_DOT=1` uses the int8 GEMMs
//! anyway.
//!
//! Each kernel's workgroup memory and local size are read from its SPIR-V
//! (the `Workgroup` variables and the `LocalSize` execution mode), so the
//! checks follow the shaders as they change.
//!
//! To exercise the fallbacks on a device that has everything:
//! - `VOXVK_DENY=int_dot,coopmat,subgroup,bda` (any of them): treat the
//!   device as lacking those (`VOXVK_INT_DOT=0` and `VOXVK_COOPMAT=0` still
//!   turn int8 and cooperative matrices off too).
//! - `VOXVK_MAX_SHARED=<bytes>`, `VOXVK_MAX_WG=<invocations>`: lower the
//!   device's limits to these.
//! - `VOXVK_DENY_KERNELS=<name>,...`: leave these kernels out (only
//!   [`OPTIONAL`] ones may be left out; others make the device unusable).

use ash::vk;
use std::sync::OnceLock;

/// Kernels with a fallback in `VkOps` when they are missing: the large-M
/// GEMMs (the 64x64 tiled GEMM instead), the flash attentions (the
/// row-per-workgroup attention instead), the int8 GEMMs (f32 GEMMs),
/// Whisper's cooperative-matrix GEMM (the regular f16 GEMMs) and its
/// one-row f16 product (the f16 GEMV). `attention_rows64` is required: it
/// is what runs a long head-width-64 attention (Whisper's 1500 frames) when
/// the plain flash attention is left out, and it needs no more workgroup
/// memory than other required kernels.
pub const OPTIONAL: [&str; 17] = [
    "gemm_big4",
    "gemm_big8",
    "gemm_big4_q8",
    "gemm_big4_q4k",
    "gemm_big4_q5k",
    "gemm_big4_q6k",
    "attention_flash",
    "attention_flash64",
    "attention_flash160",
    "attention_plain_flash",
    "quant_q8i",
    "gemm_big4_q8i",
    "gemm_big4_q4ki",
    "gemm_cm_f16",
    "gemm_cm_q8",
    "gemm_cm_q4k",
    "gemv1_f16",
];

/// Smallest subgroup the shaders' clustered reductions allow.
pub const MIN_SUBGROUP: u32 = 16;

/// A kernel's static needs, from its SPIR-V.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KernelNeeds {
    /// Bytes of `Workgroup` variables (natural sizes, vec3 as 16 bytes).
    pub shared: u32,
    /// `LocalSize` x, y, z (0 when the module sets none).
    pub local: [u32; 3],
}

/// Read a module's workgroup memory and local size.
pub fn needs(code: &[u8]) -> KernelNeeds {
    use std::collections::HashMap;
    let w: Vec<u32> = code.as_chunks::<4>().0.iter().map(|c| u32::from_le_bytes(*c)).collect();
    let mut sizes: HashMap<u32, u64> = HashMap::new();
    let mut consts: HashMap<u32, u64> = HashMap::new();
    let mut ptrs: HashMap<u32, (u32, u32)> = HashMap::new();
    let mut out = KernelNeeds::default();
    let mut shared: u64 = 0;
    let mut i = 5;
    while i < w.len() {
        let n = (w[i] >> 16) as usize;
        let op = w[i] & 0xffff;
        if n == 0 || i + n > w.len() {
            break;
        }
        let a = &w[i + 1..i + n];
        match op {
            // OpExecutionMode %entry LocalSize x y z
            16 if a.len() >= 5 && a[1] == 17 => out.local = [a[2], a[3], a[4]],
            // OpTypeBool, OpTypeInt, OpTypeFloat
            20 => {
                sizes.insert(a[0], 4);
            }
            21 | 22 => {
                sizes.insert(a[0], (a[1] as u64).div_ceil(8));
            }
            // OpTypeVector, OpTypeMatrix: count of the component type.
            23 | 24 => {
                let c = if a[2] == 3 { 4 } else { a[2] as u64 };
                sizes.insert(a[0], sizes.get(&a[1]).copied().unwrap_or(4) * c);
            }
            // OpTypeArray %elem %length_id
            28 => {
                let len = consts.get(&a[2]).copied().unwrap_or(1);
                sizes.insert(a[0], sizes.get(&a[1]).copied().unwrap_or(4) * len);
            }
            // OpTypeStruct members...
            30 => {
                let s = a[1..].iter().map(|m| sizes.get(m).copied().unwrap_or(4)).sum();
                sizes.insert(a[0], s);
            }
            // OpTypePointer %result StorageClass %type
            32 => {
                ptrs.insert(a[0], (a[1], a[2]));
            }
            // OpConstant %type %result value
            43 if a.len() >= 3 => {
                consts.insert(a[1], a[2] as u64);
            }
            // OpVariable %ptr_type %result StorageClass (4 = Workgroup)
            59 if a.len() >= 3 && a[2] == 4 => {
                if let Some(&(_, t)) = ptrs.get(&a[0]) {
                    shared += sizes.get(&t).copied().unwrap_or(0);
                }
            }
            _ => {}
        }
        i += n;
    }
    out.shared = shared.min(u32::MAX as u64) as u32;
    out
}

/// Every kernel's needs, read once.
pub fn kernel_needs() -> &'static [KernelNeeds] {
    static N: OnceLock<Vec<KernelNeeds>> = OnceLock::new();
    N.get_or_init(|| crate::ctx::spirv_modules().iter().map(|c| needs(c)).collect())
}

/// What a physical device offers, with the `VOXVK_*` overrides applied.
#[derive(Clone, Debug, Default)]
pub struct Caps {
    pub api: u32,
    pub bda: bool,
    /// `shaderIntegerDotProduct` and the extension.
    pub int_dot: bool,
    /// Packed 4x8-bit signed dot products are hardware-accelerated.
    pub int_dot_accel: bool,
    /// Cooperative matrices in the shape `gemm_cm_f16` uses, with
    /// `shaderFloat16` and subgroups of 32 or 64.
    pub coopmat: bool,
    pub subgroup_size: u32,
    /// Smallest and largest subgroup sizes the driver may pick for compute
    /// shaders (from `VK_EXT_subgroup_size_control`, or `subgroup_size` when
    /// absent). When `subgroup_min < MIN_SUBGROUP` (e.g. Intel ANV SIMD8),
    /// pipelines must pin `requiredSubgroupSize >= MIN_SUBGROUP` so
    /// `subgroupClustered*(..., 16u)` stays valid.
    pub subgroup_min: u32,
    pub subgroup_max: u32,
    pub max_compute_workgroup_subgroups: u32,
    pub subgroup_size_control: bool,
    pub subgroup_compute: bool,
    pub subgroup_basic: bool,
    pub subgroup_arith: bool,
    pub subgroup_clustered: bool,
    pub max_shared: u32,
    pub max_wg_invocations: u32,
    pub max_wg_size: [u32; 3],
    pub deny_kernels: Vec<String>,
}

fn env_list(name: &str) -> Vec<String> {
    std::env::var(name).map(|v| v.split(',').map(|s| s.trim().to_string()).filter(|s| !s.is_empty()).collect()).unwrap_or_default()
}

fn env_u32(name: &str) -> Option<u32> {
    std::env::var(name).ok().and_then(|v| v.parse().ok())
}

impl Caps {
    /// Probe `pd`. Chains 1.2 structures only when the device has 1.2.
    pub fn probe(entry: &ash::Entry, instance: &ash::Instance, pd: vk::PhysicalDevice) -> Caps {
        let props = unsafe { instance.get_physical_device_properties(pd) };
        let mut c = Caps {
            api: props.api_version,
            max_shared: props.limits.max_compute_shared_memory_size,
            max_wg_invocations: props.limits.max_compute_work_group_invocations,
            max_wg_size: props.limits.max_compute_work_group_size,
            ..Caps::default()
        };
        if vk::api_version_major(c.api) == 1 && vk::api_version_minor(c.api) < 2 {
            return c.overridden();
        }
        let mut sg = vk::PhysicalDeviceSubgroupProperties::default();
        let mut sgc = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
        let mut dotp = vk::PhysicalDeviceShaderIntegerDotProductProperties::default();
        let exts = unsafe { instance.enumerate_device_extension_properties(pd) }.unwrap_or_default();
        let has_ext = |n: &std::ffi::CStr| exts.iter().any(|e| e.extension_name_as_c_str() == Ok(n));
        let dot_ext = has_ext(vk::KHR_SHADER_INTEGER_DOT_PRODUCT_NAME);
        let cm_ext = has_ext(vk::KHR_COOPERATIVE_MATRIX_NAME);
        let sgc_ext = has_ext(vk::EXT_SUBGROUP_SIZE_CONTROL_NAME);
        {
            let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut sg);
            if sgc_ext {
                p2 = p2.push_next(&mut sgc);
            }
            if dot_ext {
                p2 = p2.push_next(&mut dotp);
            }
            unsafe { instance.get_physical_device_properties2(pd, &mut p2) };
        }
        let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut sgcf = vk::PhysicalDeviceSubgroupSizeControlFeatures::default();
        let mut dotf = vk::PhysicalDeviceShaderIntegerDotProductFeatures::default();
        let mut cmf = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default();
        {
            let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut f12);
            if sgc_ext {
                f2 = f2.push_next(&mut sgcf);
            }
            if dot_ext {
                f2 = f2.push_next(&mut dotf);
            }
            if cm_ext {
                f2 = f2.push_next(&mut cmf);
            }
            unsafe { instance.get_physical_device_features2(pd, &mut f2) };
        }
        // The kernel's shape: 16x16x16, f16 inputs, f32 accumulator and
        // result, subgroup scope.
        let cm_shape = cm_ext && {
            let cm = ash::khr::cooperative_matrix::Instance::new(entry, instance);
            unsafe { cm.get_physical_device_cooperative_matrix_properties(pd) }
                .map(|v| {
                    v.iter().any(|c| {
                        c.m_size == 16
                            && c.n_size == 16
                            && c.k_size == 16
                            && c.a_type == vk::ComponentTypeKHR::FLOAT16
                            && c.b_type == vk::ComponentTypeKHR::FLOAT16
                            && c.c_type == vk::ComponentTypeKHR::FLOAT32
                            && c.result_type == vk::ComponentTypeKHR::FLOAT32
                            && c.scope == vk::ScopeKHR::SUBGROUP
                    })
                })
                .unwrap_or(false)
        };
        c.bda = f12.buffer_device_address == vk::TRUE;
        c.int_dot = dot_ext && dotf.shader_integer_dot_product == vk::TRUE;
        c.int_dot_accel = c.int_dot && dotp.integer_dot_product4x8_bit_packed_signed_accelerated == vk::TRUE;
        c.subgroup_size = sg.subgroup_size;
        c.subgroup_min = if sgc_ext && sgc.min_subgroup_size > 0 { sgc.min_subgroup_size } else { sg.subgroup_size };
        c.subgroup_max = if sgc_ext && sgc.max_subgroup_size > 0 { sgc.max_subgroup_size } else { sg.subgroup_size };
        c.max_compute_workgroup_subgroups = if sgc_ext { sgc.max_compute_workgroup_subgroups } else { 0 };
        c.subgroup_size_control =
            sgc_ext && sgcf.subgroup_size_control == vk::TRUE && sgc.required_subgroup_size_stages.contains(vk::ShaderStageFlags::COMPUTE);
        // The kernel splits its tile between 4 or 8 subgroups.
        c.coopmat = cm_shape && cmf.cooperative_matrix == vk::TRUE && f12.shader_float16 == vk::TRUE && matches!(sg.subgroup_size, 32 | 64);
        c.subgroup_compute = sg.supported_stages.contains(vk::ShaderStageFlags::COMPUTE);
        c.subgroup_basic = sg.supported_operations.contains(vk::SubgroupFeatureFlags::BASIC);
        c.subgroup_arith = sg.supported_operations.contains(vk::SubgroupFeatureFlags::ARITHMETIC);
        c.subgroup_clustered = sg.supported_operations.contains(vk::SubgroupFeatureFlags::CLUSTERED);
        c.overridden()
    }

    fn overridden(mut self) -> Caps {
        for f in env_list("VOXVK_DENY") {
            match f.as_str() {
                "int_dot" => self.int_dot = false,
                "coopmat" => self.coopmat = false,
                "subgroup" => self.subgroup_clustered = false,
                "bda" => self.bda = false,
                _ => {}
            }
        }
        match std::env::var("VOXVK_INT_DOT").as_deref() {
            Ok("0") => self.int_dot = false,
            Ok("1") => {}
            _ => self.int_dot &= self.int_dot_accel,
        }
        if std::env::var("VOXVK_COOPMAT").as_deref() == Ok("0") {
            self.coopmat = false;
        }
        if let Some(s) = env_u32("VOXVK_MAX_SHARED") {
            self.max_shared = self.max_shared.min(s);
        }
        if let Some(s) = env_u32("VOXVK_MAX_WG") {
            self.max_wg_invocations = self.max_wg_invocations.min(s);
            for d in &mut self.max_wg_size {
                *d = (*d).min(s);
            }
        }
        self.deny_kernels = env_list("VOXVK_DENY_KERNELS");
        self
    }

    /// Why the device cannot run voxasr, if it cannot.
    pub fn missing(&self) -> Option<String> {
        let mut m: Vec<String> = Vec::new();
        if vk::api_version_major(self.api) == 1 && vk::api_version_minor(self.api) < 2 {
            m.push(format!("Vulkan 1.2 (has {}.{})", vk::api_version_major(self.api), vk::api_version_minor(self.api)));
        }
        if !self.bda {
            m.push(String::from("bufferDeviceAddress"));
        }
        if !(self.subgroup_compute && self.subgroup_basic && self.subgroup_arith && self.subgroup_clustered) {
            m.push(String::from("compute subgroups with basic, arithmetic and clustered operations"));
        }
        if self.subgroup_size < MIN_SUBGROUP {
            m.push(format!("subgroups of at least {} (has {})", MIN_SUBGROUP, self.subgroup_size));
        } else if self.subgroup_min > 0 && self.subgroup_min < MIN_SUBGROUP && !self.subgroup_size_control {
            m.push(format!(
                "subgroupSizeControl (driver minSubgroupSize {} is below {})",
                self.subgroup_min, MIN_SUBGROUP
            ));
        }
        if let Err(e) = self.kernels() {
            m.push(e);
        }
        if m.is_empty() {
            None
        } else {
            Some(format!("device lacks {}", m.join("; ")))
        }
    }

    /// Required compute subgroup size for kernel `k`, or `None` when the
    /// device's minimum subgroup size already guarantees the kernel's minimum.
    ///
    /// Regular kernels use `subgroupClustered*(..., 16u)` and need at least 16;
    /// cooperative-matrix kernels divide 8 row bands across `gl_NumSubgroups`
    /// with 256 invocations and need 32 or 64.
    pub fn required_subgroup_size(&self, k: usize) -> Result<Option<u32>, String> {
        let is_coopmat = crate::ctx::COOPMAT_KERNELS.contains(&(k as u32));
        let min_req = if is_coopmat { 32 } else { MIN_SUBGROUP };
        let min_sg = if self.subgroup_min > 0 { self.subgroup_min } else { self.subgroup_size };
        if min_sg >= min_req {
            return Ok(None);
        }
        if !self.subgroup_size_control {
            return Err(format!(
                "subgroupSizeControl for kernel {} (minSubgroupSize {} < {})",
                crate::ctx::KERNEL_NAMES[k], min_sg, min_req
            ));
        }
        let n = kernel_needs()[k];
        let inv = n.local[0].max(1) * n.local[1].max(1) * n.local[2].max(1);
        let max_sg = self.subgroup_max.max(self.subgroup_size);
        let mut s = min_req.next_power_of_two();
        while s <= max_sg {
            let valid_for_kernel = !is_coopmat || matches!(s, 32 | 64);
            let fits_subgroups = self.max_compute_workgroup_subgroups == 0
                || inv.div_ceil(s) <= self.max_compute_workgroup_subgroups;
            if s >= min_sg && valid_for_kernel && fits_subgroups {
                return Ok(Some(s));
            }
            match s.checked_mul(2) {
                Some(next) => s = next,
                None => break,
            }
        }
        Err(format!(
            "a valid requiredSubgroupSize >= {} for kernel {} (min={}, max={}, maxComputeWorkgroupSubgroups={})",
            min_req, crate::ctx::KERNEL_NAMES[k], min_sg, max_sg, self.max_compute_workgroup_subgroups
        ))
    }

    /// Which kernels this device runs (`true` per kernel), or why a kernel
    /// with no fallback does not fit.
    pub fn kernels(&self) -> Result<Vec<bool>, String> {
        let names = crate::ctx::KERNEL_NAMES;
        let mut ok = Vec::with_capacity(names.len());
        for (k, n) in kernel_needs().iter().enumerate() {
            let name = names[k];
            let inv = n.local[0].max(1) * n.local[1].max(1) * n.local[2].max(1);
            let fits = n.shared <= self.max_shared
                && inv <= self.max_wg_invocations
                && n.local[0] <= self.max_wg_size[0]
                && n.local[1] <= self.max_wg_size[1]
                && n.local[2] <= self.max_wg_size[2];
            let int_dot_ok = self.int_dot || !crate::ctx::INT_DOT_KERNELS.contains(&(k as u32));
            let coopmat_ok = self.coopmat || !crate::ctx::COOPMAT_KERNELS.contains(&(k as u32));
            let sg_ok = self.required_subgroup_size(k).is_ok();
            let denied = self.deny_kernels.iter().any(|d| d == name);
            let usable = fits && int_dot_ok && coopmat_ok && sg_ok && !denied;
            if !usable && !OPTIONAL.contains(&name) {
                return Err(if denied {
                    format!("kernel {} (denied, and it has no fallback)", name)
                } else if !sg_ok {
                    self.required_subgroup_size(k).unwrap_err()
                } else {
                    format!("room for kernel {} ({} bytes of workgroup memory, {} invocations; the device has {} and {})", name, n.shared, inv, self.max_shared, self.max_wg_invocations)
                });
            }
            ok.push(usable);
        }
        Ok(ok)
    }
}

// ---------------------------------------------------------------- report

fn js(s: &str) -> String {
    let mut o = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)),
            c => o.push(c),
        }
    }
    o.push('"');
    o
}

fn cstr(b: &[std::ffi::c_char]) -> String {
    unsafe { std::ffi::CStr::from_ptr(b.as_ptr()) }.to_string_lossy().into_owned()
}

fn version(v: u32) -> String {
    format!("{}.{}.{}", vk::api_version_major(v), vk::api_version_minor(v), vk::api_version_patch(v))
}

fn flag_names<T: Copy>(v: T, names: &[(T, &str)], has: impl Fn(T, T) -> bool) -> String {
    let n: Vec<String> = names.iter().filter(|(f, _)| has(v, *f)).map(|(_, s)| js(s)).collect();
    format!("[{}]", n.join(", "))
}

/// Everything about each device that bears on voxasr, as JSON: identity
/// and driver, the limits and features the kernels depend on, cooperative
/// matrix shapes, and voxasr's own verdict (with any `VOXVK_*` overrides).
/// For hardware reports (`voxasr --vk-caps`).
pub fn report(entry: &ash::Entry, instance: &ash::Instance) -> String {
    let pdevs = unsafe { instance.enumerate_physical_devices() }.unwrap_or_default();
    let mut devs = Vec::new();
    for (index, &pd) in pdevs.iter().enumerate() {
        let base = unsafe { instance.get_physical_device_properties(pd) };
        let exts = unsafe { instance.enumerate_device_extension_properties(pd) }.unwrap_or_default();
        let ext_names: Vec<String> = exts.iter().map(|e| cstr(&e.extension_name)).collect();
        let has_ext = |n: &std::ffi::CStr| ext_names.iter().any(|e| e.as_bytes() == n.to_bytes());
        let v12 = !(vk::api_version_major(base.api_version) == 1 && vk::api_version_minor(base.api_version) < 2);
        let mut o: Vec<String> = Vec::new();
        o.push(format!("\"index\": {}", index));
        o.push(format!("\"name\": {}", js(&cstr(&base.device_name))));
        o.push(format!("\"type\": {}", base.device_type.as_raw()));
        o.push(format!("\"vendor_id\": \"0x{:04x}\", \"device_id\": \"0x{:04x}\"", base.vendor_id, base.device_id));
        o.push(format!("\"api_version\": {}, \"driver_version_raw\": \"0x{:x}\"", js(&version(base.api_version)), base.driver_version));
        let l = &base.limits;
        o.push(format!(
            "\"limits\": {{\"maxComputeSharedMemorySize\": {}, \"maxComputeWorkGroupInvocations\": {}, \"maxComputeWorkGroupSize\": [{}, {}, {}], \"maxComputeWorkGroupCount\": [{}, {}, {}], \"maxStorageBufferRange\": {}, \"maxPushConstantsSize\": {}, \"timestampPeriod\": {}, \"timestampComputeAndGraphics\": {}}}",
            l.max_compute_shared_memory_size,
            l.max_compute_work_group_invocations,
            l.max_compute_work_group_size[0],
            l.max_compute_work_group_size[1],
            l.max_compute_work_group_size[2],
            l.max_compute_work_group_count[0],
            l.max_compute_work_group_count[1],
            l.max_compute_work_group_count[2],
            l.max_storage_buffer_range,
            l.max_push_constants_size,
            l.timestamp_period,
            l.timestamp_compute_and_graphics == vk::TRUE
        ));
        if v12 {
            let mut drv = vk::PhysicalDeviceDriverProperties::default();
            let mut sg = vk::PhysicalDeviceSubgroupProperties::default();
            let mut sgc = vk::PhysicalDeviceSubgroupSizeControlProperties::default();
            let mut m3 = vk::PhysicalDeviceMaintenance3Properties::default();
            let mut m4 = vk::PhysicalDeviceMaintenance4Properties::default();
            let mut dot = vk::PhysicalDeviceShaderIntegerDotProductProperties::default();
            {
                let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut drv).push_next(&mut sg).push_next(&mut sgc).push_next(&mut m3).push_next(&mut m4).push_next(&mut dot);
                unsafe { instance.get_physical_device_properties2(pd, &mut p2) };
            }
            o.push(format!(
                "\"driver\": {{\"id\": {}, \"name\": {}, \"info\": {}, \"conformance\": {}}}",
                drv.driver_id.as_raw(),
                js(&cstr(&drv.driver_name)),
                js(&cstr(&drv.driver_info)),
                js(&format!("{}.{}.{}.{}", drv.conformance_version.major, drv.conformance_version.minor, drv.conformance_version.subminor, drv.conformance_version.patch))
            ));
            let ops = [
                (vk::SubgroupFeatureFlags::BASIC, "basic"),
                (vk::SubgroupFeatureFlags::VOTE, "vote"),
                (vk::SubgroupFeatureFlags::ARITHMETIC, "arithmetic"),
                (vk::SubgroupFeatureFlags::BALLOT, "ballot"),
                (vk::SubgroupFeatureFlags::SHUFFLE, "shuffle"),
                (vk::SubgroupFeatureFlags::SHUFFLE_RELATIVE, "shuffle_relative"),
                (vk::SubgroupFeatureFlags::CLUSTERED, "clustered"),
                (vk::SubgroupFeatureFlags::QUAD, "quad"),
            ];
            let stages = [(vk::ShaderStageFlags::COMPUTE, "compute"), (vk::ShaderStageFlags::FRAGMENT, "fragment"), (vk::ShaderStageFlags::VERTEX, "vertex")];
            o.push(format!(
                "\"subgroup\": {{\"size\": {}, \"min\": {}, \"max\": {}, \"max_compute_workgroup_subgroups\": {}, \"required_size_stages\": {}, \"stages\": {}, \"operations\": {}}}",
                sg.subgroup_size,
                sgc.min_subgroup_size,
                sgc.max_subgroup_size,
                sgc.max_compute_workgroup_subgroups,
                flag_names(sgc.required_subgroup_size_stages, &stages, |a, b| a.contains(b)),
                flag_names(sg.supported_stages, &stages, |a, b| a.contains(b)),
                flag_names(sg.supported_operations, &ops, |a, b| a.contains(b))
            ));
            o.push(format!("\"maxMemoryAllocationSize\": {}, \"maxBufferSize\": {}", m3.max_memory_allocation_size, m4.max_buffer_size));
            let b = |v: vk::Bool32| v == vk::TRUE;
            o.push(format!(
                "\"integer_dot_product\": {{\"extension\": {}, \"4x8BitPackedSignedAccelerated\": {}, \"4x8BitPackedUnsignedAccelerated\": {}, \"4x8BitPackedMixedSignednessAccelerated\": {}, \"8BitSignedAccelerated\": {}, \"AccumulatingSaturating4x8BitPackedSignedAccelerated\": {}}}",
                has_ext(vk::KHR_SHADER_INTEGER_DOT_PRODUCT_NAME),
                b(dot.integer_dot_product4x8_bit_packed_signed_accelerated),
                b(dot.integer_dot_product4x8_bit_packed_unsigned_accelerated),
                b(dot.integer_dot_product4x8_bit_packed_mixed_signedness_accelerated),
                b(dot.integer_dot_product8_bit_signed_accelerated),
                b(dot.integer_dot_product_accumulating_saturating4x8_bit_packed_signed_accelerated)
            ));
            let mut f11 = vk::PhysicalDeviceVulkan11Features::default();
            let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
            let mut fdot = vk::PhysicalDeviceShaderIntegerDotProductFeatures::default();
            let mut fcm = vk::PhysicalDeviceCooperativeMatrixFeaturesKHR::default();
            let f = {
                let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut f11).push_next(&mut f12).push_next(&mut fdot);
                if has_ext(vk::KHR_COOPERATIVE_MATRIX_NAME) {
                    f2 = f2.push_next(&mut fcm);
                }
                unsafe { instance.get_physical_device_features2(pd, &mut f2) };
                f2.features
            };
            o.push(format!(
                "\"features\": {{\"bufferDeviceAddress\": {}, \"shaderFloat16\": {}, \"shaderInt8\": {}, \"shaderInt16\": {}, \"shaderInt64\": {}, \"shaderFloat64\": {}, \"storageBuffer8BitAccess\": {}, \"storageBuffer16BitAccess\": {}, \"shaderIntegerDotProduct\": {}, \"subgroupSizeControl_ext\": {}}}",
                b(f12.buffer_device_address),
                b(f12.shader_float16),
                b(f12.shader_int8),
                b(f.shader_int16),
                b(f.shader_int64),
                b(f.shader_float64),
                b(f12.storage_buffer8_bit_access),
                b(f11.storage_buffer16_bit_access),
                b(fdot.shader_integer_dot_product),
                has_ext(vk::EXT_SUBGROUP_SIZE_CONTROL_NAME)
            ));
            let mut shapes = Vec::new();
            if has_ext(vk::KHR_COOPERATIVE_MATRIX_NAME) {
                let cm = ash::khr::cooperative_matrix::Instance::new(entry, instance);
                for c in unsafe { cm.get_physical_device_cooperative_matrix_properties(pd) }.unwrap_or_default() {
                    shapes.push(format!(
                        "{{\"m\": {}, \"n\": {}, \"k\": {}, \"a\": {}, \"b\": {}, \"c\": {}, \"result\": {}, \"scope\": {}}}",
                        c.m_size,
                        c.n_size,
                        c.k_size,
                        c.a_type.as_raw(),
                        c.b_type.as_raw(),
                        c.c_type.as_raw(),
                        c.result_type.as_raw(),
                        c.scope.as_raw()
                    ));
                }
            }
            o.push(format!(
                "\"cooperative_matrix\": {{\"extension\": {}, \"feature\": {}, \"shapes\": [{}]}}",
                has_ext(vk::KHR_COOPERATIVE_MATRIX_NAME),
                b(fcm.cooperative_matrix),
                shapes.join(", ")
            ));
        }
        let qfs = unsafe { instance.get_physical_device_queue_family_properties(pd) };
        let q: Vec<String> = qfs.iter().map(|q| format!("{{\"flags\": {}, \"count\": {}, \"timestampValidBits\": {}}}", flag_names(q.queue_flags, &[(vk::QueueFlags::GRAPHICS, "graphics"), (vk::QueueFlags::COMPUTE, "compute"), (vk::QueueFlags::TRANSFER, "transfer")], |a, b| a.contains(b)), q.queue_count, q.timestamp_valid_bits)).collect();
        o.push(format!("\"queue_families\": [{}]", q.join(", ")));
        let mem = unsafe { instance.get_physical_device_memory_properties(pd) };
        let heaps: Vec<String> = (0..mem.memory_heap_count as usize).map(|h| format!("{{\"size\": {}, \"flags\": {}}}", mem.memory_heaps[h].size, flag_names(mem.memory_heaps[h].flags, &[(vk::MemoryHeapFlags::DEVICE_LOCAL, "device_local")], |a, b| a.contains(b)))).collect();
        o.push(format!("\"memory_heaps\": [{}]", heaps.join(", ")));
        let caps = Caps::probe(entry, instance, pd);
        let left_out: Vec<String> = match caps.kernels() {
            Ok(k) => crate::ctx::KERNEL_NAMES.iter().zip(&k).filter(|(_, &u)| !u).map(|(n, _)| js(n)).collect(),
            Err(_) => Vec::new(),
        };
        o.push(format!(
            "\"voxasr\": {{\"usable\": {}, \"missing\": {}, \"int8_gemms\": {}, \"coopmat_gemm\": {}, \"kernels_left_out\": [{}]}}",
            caps.missing().is_none(),
            caps.missing().map(|m| js(&m)).unwrap_or_else(|| String::from("null")),
            caps.int_dot,
            caps.coopmat,
            left_out.join(", ")
        ));
        o.push(format!("\"extensions\": [{}]", ext_names.iter().map(|e| js(e)).collect::<Vec<_>>().join(", ")));
        devs.push(format!("{{{}}}", o.join(", ")));
    }
    format!("{{\"devices\": [{}]}}\n", devs.join(",\n"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn needs_are_read_from_every_kernel() {
        let n = kernel_needs();
        assert_eq!(n.len(), crate::ctx::KERNEL_NAMES.len());
        for (k, v) in n.iter().enumerate() {
            assert!(v.local[0] >= 32 && v.local[0] <= 256, "{}: local size {:?}", crate::ctx::KERNEL_NAMES[k], v.local);
        }
        let by = |name: &str| n[crate::ctx::KERNEL_NAMES.iter().position(|k| *k == name).unwrap()];
        // From the GLSL: gemm_big8's tiles take 32 KB, gemm_f16's 16 KB,
        // dwconv1d none.
        assert_eq!(by("gemm_big8").shared, 32768);
        assert_eq!(by("gemm_f16").shared, 16384);
        assert_eq!(by("dwconv1d").shared, 0);
        assert_eq!(by("mha").local, [128, 1, 1]);
        if std::env::var("VOXVK_PRINT_NEEDS").is_ok() {
            for (k, v) in n.iter().enumerate() {
                eprintln!("{:24} {:6} B  {:?}", crate::ctx::KERNEL_NAMES[k], v.shared, v.local);
            }
        }
    }

    #[test]
    fn a_small_device_falls_back_or_is_refused() {
        let full = Caps {
            api: vk::make_api_version(0, 1, 3, 0),
            bda: true,
            int_dot: true,
            coopmat: true,
            subgroup_size: 64,
            subgroup_compute: true,
            subgroup_basic: true,
            subgroup_arith: true,
            subgroup_clustered: true,
            max_shared: 32768,
            max_wg_invocations: 1024,
            max_wg_size: [1024, 1024, 64],
            ..Caps::default()
        };
        assert!(full.missing().is_none());
        assert!(full.kernels().unwrap().iter().all(|&k| k));
        // 28 KB: gemm_big8 and the plain flash attention drop out.
        let mut c = full.clone();
        c.max_shared = 28 * 1024;
        let k = c.kernels().unwrap();
        let off: Vec<&str> = crate::ctx::KERNEL_NAMES.iter().zip(&k).filter(|(_, &u)| !u).map(|(n, _)| *n).collect();
        assert_eq!(off, ["gemm_big8", "attention_plain_flash"]);
        // The Vulkan minimum, 16 KB: long attention and the decoder's GEMVs
        // do not fit, and they have no fallback.
        c.max_shared = 16384;
        let m = c.missing().unwrap();
        assert!(m.contains("attention_long") && m.contains("workgroup memory"), "{}", m);
        let mut c = full.clone();
        c.subgroup_size = 8;
        assert!(c.missing().is_some());
        let mut c = full.clone();
        c.int_dot = false;
        assert!(c.missing().is_none());
        assert!(!c.kernels().unwrap()[49]);
        // No cooperative matrices (turnip): only their GEMMs drop out.
        let mut c = full.clone();
        c.coopmat = false;
        assert!(c.missing().is_none());
        let k = c.kernels().unwrap();
        let off: Vec<&str> = crate::ctx::KERNEL_NAMES.iter().zip(&k).filter(|(_, &u)| !u).map(|(n, _)| *n).collect();
        assert_eq!(off, ["gemm_cm_f16", "gemm_cm_q8", "gemm_cm_q4k"]);
        // Intel Iris Xe (ANV): subgroupSize=32, min=8, max=32, subgroupSizeControl=true.
        // Regular kernels pin requiredSubgroupSize=16 (avoiding SIMD8 UB on
        // subgroupClusteredAdd(..., 16u)); coopmat kernels pin 32.
        let mut intel = full.clone();
        intel.subgroup_size = 32;
        intel.subgroup_min = 8;
        intel.subgroup_max = 32;
        intel.max_compute_workgroup_subgroups = 64;
        intel.subgroup_size_control = true;
        assert!(intel.missing().is_none());
        let gemm_small = crate::ctx::KERNEL_NAMES.iter().position(|&n| n == "gemm_small16_q8").unwrap();
        assert_eq!(intel.required_subgroup_size(gemm_small).unwrap(), Some(16));
        assert_eq!(intel.required_subgroup_size(crate::ctx::COOPMAT_KERNELS[0] as usize).unwrap(), Some(32));
        // Tight maxComputeWorkgroupSubgroups=8 on a 256-thread kernel bumps 16 -> 32.
        let mut tight = intel.clone();
        tight.max_compute_workgroup_subgroups = 8;
        let big = crate::ctx::KERNEL_NAMES.iter().position(|&n| n == "gemm_f16").unwrap();
        assert_eq!(tight.required_subgroup_size(big).unwrap(), Some(32));
        // Without subgroupSizeControl, min=8 is refused so we fall back to CPU.
        let mut no_sgc = intel.clone();
        no_sgc.subgroup_size_control = false;
        assert!(no_sgc.missing().unwrap().contains("subgroupSizeControl"));
    }
}
