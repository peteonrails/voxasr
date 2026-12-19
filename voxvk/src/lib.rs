//! voxvk: the trusted Vulkan layer under voxasr.
//!
//! A narrow C ABI over ash. The engine (Rattle) only ever sees integers,
//! byte/float slices and opaque handles:
//!
//! - device enumeration: `vx_device_count`, `vx_device_info`
//! - a context per device: `vx_open`, `vx_close`, `vx_error`
//! - buffers: `vx_alloc`, `vx_address` (buffer device address), and
//!   synchronous transfers `vx_write`, `vx_write_f32`, `vx_read_f32`
//! - compute: `vx_begin`, `vx_dispatch(kernel id, push constants, grid)`,
//!   `vx_submit` (waits, returns GPU time in ns)
//!
//! Shaders reach buffers through device addresses passed in push constants,
//! so there are no descriptor sets. Every dispatch is followed by a full
//! compute-to-compute memory barrier. Slices arrive as (pointer, length)
//! pairs, which is how Rattle passes a slice to C.

use ash::vk;
use std::ffi::CStr;
use std::sync::Mutex;

const SPIRV: [&[u8]; 19] = [
    include_bytes!(concat!(env!("OUT_DIR"), "/gemm_f16.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/gemm_f32.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/layernorm.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/glu.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/dwconv1d.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/attention.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/conv2d_s2.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/dwconv2d_s2.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/gemm_reduce.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/attention_long.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/gemv_f16.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/dec_step.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/argmax.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/gemm_small16.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/gemm_small32.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/gemm_small64.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/attention_flash.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/gemm_big4.spv")),
    include_bytes!(concat!(env!("OUT_DIR"), "/gemm_big8.spv")),
];

const PUSH_BYTES: u32 = 128;
const STAGING_BYTES: u64 = 64 << 20;
const PROF_SLOTS: u32 = 8192;

struct DeviceDesc {
    name: String,
    kind: u64,
    vendor: u64,
    device: u64,
    local_bytes: u64,
    api: u64,
}

struct Buffer {
    buf: vk::Buffer,
    mem: vk::DeviceMemory,
    size: u64,
    addr: u64,
}

struct Ctx {
    _entry: ash::Entry,
    _instance: ash::Instance,
    device: ash::Device,
    queue: vk::Queue,
    pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
    xfer: vk::CommandBuffer,
    fence: vk::Fence,
    layout: vk::PipelineLayout,
    pipelines: Vec<vk::Pipeline>,
    mem_props: vk::PhysicalDeviceMemoryProperties,
    buffers: Vec<Option<Buffer>>,
    staging: Buffer,
    staging_ptr: *mut u8,
    queries: vk::QueryPool,
    ts_period: f64,
    ts_valid: bool,
    recording: bool,
    error: String,
    /// Per-dispatch timestamps (VOXVK_PROFILE=1): kernel of each slot, and totals.
    prof: bool,
    prof_pool: vk::QueryPool,
    prof_kernels: Vec<u32>,
    prof_ns: [u64; 32],
    prof_calls: [u64; 32],
}

// A context is only used under the CTXS lock.
unsafe impl Send for Ctx {}

static CTXS: Mutex<Vec<Option<Box<Ctx>>>> = Mutex::new(Vec::new());
static DEVICES: Mutex<Option<Vec<DeviceDesc>>> = Mutex::new(None);

fn new_instance(entry: &ash::Entry) -> Result<ash::Instance, String> {
    let name = c"voxasr";
    let app = vk::ApplicationInfo::default()
        .application_name(name)
        .engine_name(name)
        .api_version(vk::API_VERSION_1_2);
    let info = vk::InstanceCreateInfo::default().application_info(&app);
    unsafe { entry.create_instance(&info, None) }.map_err(|e| format!("vkCreateInstance: {:?}", e))
}

/// One Vulkan instance per process, shared by enumeration and every
/// context (creating one costs tens of milliseconds).
static INSTANCE: Mutex<Option<(ash::Entry, ash::Instance)>> = Mutex::new(None);

fn shared_instance() -> Result<(ash::Entry, ash::Instance), String> {
    let mut g = INSTANCE.lock().unwrap();
    if g.is_none() {
        let entry = unsafe { ash::Entry::load() }.map_err(|e| format!("cannot load libvulkan: {:?}", e))?;
        let instance = new_instance(&entry)?;
        *g = Some((entry, instance));
    }
    let (e, i) = g.as_ref().unwrap();
    Ok((e.clone(), i.clone()))
}

fn enumerate() -> Vec<DeviceDesc> {
    let mut out = Vec::new();
    let instance = match shared_instance() {
        Ok((_, i)) => i,
        Err(_) => return out,
    };
    if let Ok(pdevs) = unsafe { instance.enumerate_physical_devices() } {
        for pd in pdevs {
            let props = unsafe { instance.get_physical_device_properties(pd) };
            let mem = unsafe { instance.get_physical_device_memory_properties(pd) };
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
            out.push(DeviceDesc {
                name,
                kind,
                vendor: props.vendor_id as u64,
                device: props.device_id as u64,
                local_bytes: local,
                api: props.api_version as u64,
            });
        }
    }
    out
}

fn with_devices<R>(f: impl FnOnce(&Vec<DeviceDesc>) -> R) -> R {
    let mut g = DEVICES.lock().unwrap();
    if g.is_none() {
        *g = Some(enumerate());
    }
    f(g.as_ref().unwrap())
}

#[no_mangle]
pub extern "C" fn vx_device_count() -> u32 {
    with_devices(|d| d.len() as u32)
}

/// Fills `name` (NUL-terminated, truncated) and `props`:
/// [kind (0 other, 1 integrated, 2 discrete, 3 virtual, 4 cpu), vendor id,
/// device id, device-local bytes, api version]. Returns 0, or -1 if `index`
/// is out of range.
#[no_mangle]
pub extern "C" fn vx_device_info(index: u32, name_ptr: *mut u8, name_len: usize, props_ptr: *mut u64, props_len: usize) -> i32 {
    with_devices(|d| {
        let Some(dev) = d.get(index as usize) else { return -1 };
        if !name_ptr.is_null() && name_len > 0 {
            let name = unsafe { std::slice::from_raw_parts_mut(name_ptr, name_len) };
            let bytes = dev.name.as_bytes();
            let n = bytes.len().min(name_len - 1);
            name[..n].copy_from_slice(&bytes[..n]);
            name[n] = 0;
        }
        if !props_ptr.is_null() {
            let props = unsafe { std::slice::from_raw_parts_mut(props_ptr, props_len) };
            let vals = [dev.kind, dev.vendor, dev.device, dev.local_bytes, dev.api];
            for (i, v) in vals.iter().enumerate() {
                if i < props.len() {
                    props[i] = *v;
                }
            }
        }
        0
    })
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

impl Ctx {
    fn make_buffer(&self, size: u64, host: bool) -> Result<Buffer, String> {
        let usage = vk::BufferUsageFlags::STORAGE_BUFFER
            | vk::BufferUsageFlags::SHADER_DEVICE_ADDRESS
            | vk::BufferUsageFlags::TRANSFER_SRC
            | vk::BufferUsageFlags::TRANSFER_DST;
        let info = vk::BufferCreateInfo::default().size(size.max(16)).usage(usage).sharing_mode(vk::SharingMode::EXCLUSIVE);
        let buf = unsafe { self.device.create_buffer(&info, None) }.map_err(|e| format!("vkCreateBuffer({}): {:?}", size, e))?;
        let req = unsafe { self.device.get_buffer_memory_requirements(buf) };
        let (want, prefer) = if host {
            (vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT, vk::MemoryPropertyFlags::HOST_CACHED)
        } else {
            (vk::MemoryPropertyFlags::DEVICE_LOCAL, vk::MemoryPropertyFlags::DEVICE_LOCAL)
        };
        let Some(ty) = find_memory(&self.mem_props, req.memory_type_bits, want, prefer) else {
            unsafe { self.device.destroy_buffer(buf, None) };
            return Err(String::from("no suitable memory type"));
        };
        let mut flags = vk::MemoryAllocateFlagsInfo::default().flags(vk::MemoryAllocateFlags::DEVICE_ADDRESS);
        let alloc = vk::MemoryAllocateInfo::default().allocation_size(req.size).memory_type_index(ty).push_next(&mut flags);
        let mem = match unsafe { self.device.allocate_memory(&alloc, None) } {
            Ok(m) => m,
            Err(e) => {
                unsafe { self.device.destroy_buffer(buf, None) };
                return Err(format!("vkAllocateMemory({} bytes): {:?}", req.size, e));
            }
        };
        unsafe { self.device.bind_buffer_memory(buf, mem, 0) }.map_err(|e| format!("vkBindBufferMemory: {:?}", e))?;
        let addr = unsafe { self.device.get_buffer_device_address(&vk::BufferDeviceAddressInfo::default().buffer(buf)) };
        Ok(Buffer { buf, mem, size, addr })
    }

    fn run_xfer(&mut self, record: impl FnOnce(&ash::Device, vk::CommandBuffer)) -> Result<(), String> {
        let d = &self.device;
        unsafe {
            d.reset_command_buffer(self.xfer, vk::CommandBufferResetFlags::empty()).map_err(|e| format!("{:?}", e))?;
            d.begin_command_buffer(self.xfer, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))
                .map_err(|e| format!("{:?}", e))?;
            record(d, self.xfer);
            d.end_command_buffer(self.xfer).map_err(|e| format!("{:?}", e))?;
            let cmds = [self.xfer];
            let submit = vk::SubmitInfo::default().command_buffers(&cmds);
            d.queue_submit(self.queue, &[submit], self.fence).map_err(|e| format!("vkQueueSubmit: {:?}", e))?;
            d.wait_for_fences(&[self.fence], true, u64::MAX).map_err(|e| format!("vkWaitForFences: {:?}", e))?;
            d.reset_fences(&[self.fence]).map_err(|e| format!("{:?}", e))?;
        }
        Ok(())
    }

    fn write(&mut self, id: u32, offset: u64, data: &[u8]) -> Result<(), String> {
        let (dst, size) = match self.buffers.get(id as usize) {
            Some(Some(b)) => (b.buf, b.size),
            _ => return Err(format!("write: bad buffer {}", id)),
        };
        if offset > size || data.len() as u64 > size - offset {
            return Err(String::from("write: out of range"));
        }
        let mut done: usize = 0;
        while done < data.len() {
            let n = (data.len() - done).min(STAGING_BYTES as usize);
            unsafe { std::ptr::copy_nonoverlapping(data.as_ptr().add(done), self.staging_ptr, n) };
            let src = self.staging.buf;
            let at = offset + done as u64;
            self.run_xfer(|d, cb| unsafe {
                let region = vk::BufferCopy { src_offset: 0, dst_offset: at, size: n as u64 };
                d.cmd_copy_buffer(cb, src, dst, &[region]);
            })?;
            done += n;
        }
        Ok(())
    }

    fn read(&mut self, id: u32, offset: u64, out: &mut [u8]) -> Result<(), String> {
        let (src, size) = match self.buffers.get(id as usize) {
            Some(Some(b)) => (b.buf, b.size),
            _ => return Err(format!("read: bad buffer {}", id)),
        };
        if offset > size || out.len() as u64 > size - offset {
            return Err(String::from("read: out of range"));
        }
        let mut done: usize = 0;
        while done < out.len() {
            let n = (out.len() - done).min(STAGING_BYTES as usize);
            let dst = self.staging.buf;
            let at = offset + done as u64;
            self.run_xfer(|d, cb| unsafe {
                let before = vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::TRANSFER_READ);
                d.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[before], &[], &[]);
                let region = vk::BufferCopy { src_offset: at, dst_offset: 0, size: n as u64 };
                d.cmd_copy_buffer(cb, src, dst, &[region]);
                let after = vk::MemoryBarrier::default().src_access_mask(vk::AccessFlags::TRANSFER_WRITE).dst_access_mask(vk::AccessFlags::HOST_READ);
                d.cmd_pipeline_barrier(cb, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::HOST, vk::DependencyFlags::empty(), &[after], &[], &[]);
            })?;
            unsafe { std::ptr::copy_nonoverlapping(self.staging_ptr, out.as_mut_ptr().add(done), n) };
            done += n;
        }
        Ok(())
    }
}

fn open(index: u32) -> Result<Ctx, String> {
    let (entry, instance) = shared_instance()?;
    let pdevs = unsafe { instance.enumerate_physical_devices() }.map_err(|e| format!("{:?}", e))?;
    let Some(&pd) = pdevs.get(index as usize) else { return Err(format!("no Vulkan device {}", index)) };
    let props = unsafe { instance.get_physical_device_properties(pd) };
    let qfs = unsafe { instance.get_physical_device_queue_family_properties(pd) };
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
        for (i, q) in qfs.iter().enumerate() {
            if q.queue_flags.contains(vk::QueueFlags::COMPUTE) {
                family = Some(i as u32);
                break;
            }
        }
    }
    let Some(family) = family else { return Err(String::from("no compute queue")) };
    let ts_valid = qfs[family as usize].timestamp_valid_bits > 0 && props.limits.timestamp_compute_and_graphics == vk::TRUE;

    let mut f12_query = vk::PhysicalDeviceVulkan12Features::default();
    let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut f12_query);
    unsafe { instance.get_physical_device_features2(pd, &mut f2) };
    if f12_query.buffer_device_address != vk::TRUE {
        return Err(String::from("device lacks bufferDeviceAddress"));
    }
    let prio = [1.0f32];
    let qinfo = [vk::DeviceQueueCreateInfo::default().queue_family_index(family).queue_priorities(&prio)];
    let mut f12 = vk::PhysicalDeviceVulkan12Features::default().buffer_device_address(true);
    let dinfo = vk::DeviceCreateInfo::default().queue_create_infos(&qinfo).push_next(&mut f12);
    let device = unsafe { instance.create_device(pd, &dinfo, None) }.map_err(|e| format!("vkCreateDevice: {:?}", e))?;
    let queue = unsafe { device.get_device_queue(family, 0) };
    let pool = unsafe {
        device.create_command_pool(
            &vk::CommandPoolCreateInfo::default().queue_family_index(family).flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
            None,
        )
    }
    .map_err(|e| format!("{:?}", e))?;
    let cbs = unsafe {
        device.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(pool).level(vk::CommandBufferLevel::PRIMARY).command_buffer_count(2))
    }
    .map_err(|e| format!("{:?}", e))?;
    let fence = unsafe { device.create_fence(&vk::FenceCreateInfo::default(), None) }.map_err(|e| format!("{:?}", e))?;
    let range = [vk::PushConstantRange::default().stage_flags(vk::ShaderStageFlags::COMPUTE).offset(0).size(PUSH_BYTES)];
    let layout = unsafe { device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&range), None) }
        .map_err(|e| format!("{:?}", e))?;
    let mut pipelines = Vec::new();
    for code in SPIRV.iter() {
        let words = ash::util::read_spv(&mut std::io::Cursor::new(code)).map_err(|e| format!("spirv: {:?}", e))?;
        let module = unsafe { device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words), None) }
            .map_err(|e| format!("{:?}", e))?;
        let stage = vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::COMPUTE).module(module).name(c"main");
        let info = [vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)];
        let p = unsafe { device.create_compute_pipelines(vk::PipelineCache::null(), &info, None) }.map_err(|(_, e)| format!("pipeline: {:?}", e))?;
        unsafe { device.destroy_shader_module(module, None) };
        pipelines.push(p[0]);
    }
    let queries = unsafe { device.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(2), None) }
        .map_err(|e| format!("{:?}", e))?;
    let mem_props = unsafe { instance.get_physical_device_memory_properties(pd) };
    let mut ctx = Ctx {
        _entry: entry,
        _instance: instance,
        device,
        queue,
        pool,
        cmd: cbs[0],
        xfer: cbs[1],
        fence,
        layout,
        pipelines,
        mem_props,
        buffers: vec![None],
        staging: Buffer { buf: vk::Buffer::null(), mem: vk::DeviceMemory::null(), size: 0, addr: 0 },
        staging_ptr: std::ptr::null_mut(),
        queries,
        ts_period: props.limits.timestamp_period as f64,
        ts_valid,
        recording: false,
        error: String::new(),
        prof: std::env::var("VOXVK_PROFILE").map(|v| v == "1").unwrap_or(false),
        prof_pool: vk::QueryPool::null(),
        prof_kernels: Vec::new(),
        prof_ns: [0; 32],
        prof_calls: [0; 32],
    };
    if ctx.prof && ctx.ts_valid {
        ctx.prof_pool = unsafe { ctx.device.create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(PROF_SLOTS), None) }
            .map_err(|e| format!("{:?}", e))?;
    } else {
        ctx.prof = false;
    }
    let staging = ctx.make_buffer(STAGING_BYTES, true)?;
    let ptr = unsafe { ctx.device.map_memory(staging.mem, 0, STAGING_BYTES, vk::MemoryMapFlags::empty()) }.map_err(|e| format!("{:?}", e))?;
    ctx.staging = staging;
    ctx.staging_ptr = ptr as *mut u8;
    Ok(ctx)
}

fn with_ctx<R>(h: u64, fail: R, f: impl FnOnce(&mut Ctx) -> R) -> R {
    let mut g = CTXS.lock().unwrap();
    match g.get_mut((h as usize).wrapping_sub(1)) {
        Some(Some(c)) => f(c),
        _ => fail,
    }
}

/// Open device `index`. Returns a handle, or 0 on failure (see vx_open_error).
#[no_mangle]
pub extern "C" fn vx_open(index: u32) -> u64 {
    match open(index) {
        Ok(ctx) => {
            let mut g = CTXS.lock().unwrap();
            g.push(Some(Box::new(ctx)));
            g.len() as u64
        }
        Err(e) => {
            *OPEN_ERROR.lock().unwrap() = e;
            0
        }
    }
}

static OPEN_ERROR: Mutex<String> = Mutex::new(String::new());

fn copy_str(s: &str, ptr: *mut u8, len: usize) -> usize {
    if ptr.is_null() || len == 0 {
        return 0;
    }
    let out = unsafe { std::slice::from_raw_parts_mut(ptr, len) };
    let n = s.len().min(len);
    out[..n].copy_from_slice(&s.as_bytes()[..n]);
    n
}

#[no_mangle]
pub extern "C" fn vx_open_error(ptr: *mut u8, len: usize) -> usize {
    let e = OPEN_ERROR.lock().unwrap();
    copy_str(&e, ptr, len)
}

#[no_mangle]
pub extern "C" fn vx_error(h: u64, ptr: *mut u8, len: usize) -> usize {
    with_ctx(h, 0, |c| copy_str(&c.error, ptr, len))
}

#[no_mangle]
pub extern "C" fn vx_close(h: u64) {
    let mut g = CTXS.lock().unwrap();
    let Some(slot) = g.get_mut((h as usize).wrapping_sub(1)) else { return };
    if let Some(c) = slot.take() {
        unsafe {
            let _ = c.device.device_wait_idle();
            for b in c.buffers.iter().flatten() {
                c.device.destroy_buffer(b.buf, None);
                c.device.free_memory(b.mem, None);
            }
            c.device.unmap_memory(c.staging.mem);
            c.device.destroy_buffer(c.staging.buf, None);
            c.device.free_memory(c.staging.mem, None);
            for p in &c.pipelines {
                c.device.destroy_pipeline(*p, None);
            }
            c.device.destroy_pipeline_layout(c.layout, None);
            c.device.destroy_query_pool(c.queries, None);
            c.device.destroy_fence(c.fence, None);
            c.device.destroy_command_pool(c.pool, None);
            c.device.destroy_device(None);
        }
    }
}

/// Allocate a device-local buffer. Returns its id (> 0), or 0 on failure.
#[no_mangle]
pub extern "C" fn vx_alloc(h: u64, bytes: u64) -> u32 {
    with_ctx(h, 0, |c| match c.make_buffer(bytes, false) {
        Ok(b) => {
            c.buffers.push(Some(b));
            (c.buffers.len() - 1) as u32
        }
        Err(e) => {
            c.error = e;
            0
        }
    })
}

#[no_mangle]
pub extern "C" fn vx_address(h: u64, id: u32) -> u64 {
    with_ctx(h, 0, |c| match c.buffers.get(id as usize) {
        Some(Some(b)) => b.addr,
        _ => 0,
    })
}

#[no_mangle]
pub extern "C" fn vx_write(h: u64, id: u32, offset: u64, ptr: *const u8, len: usize) -> i32 {
    let data: &[u8] = if len == 0 { &[] } else { unsafe { std::slice::from_raw_parts(ptr, len) } };
    with_ctx(h, -1, |c| match c.write(id, offset, data) {
        Ok(()) => 0,
        Err(e) => {
            c.error = e;
            -1
        }
    })
}

#[no_mangle]
pub extern "C" fn vx_write_f32(h: u64, id: u32, offset: u64, ptr: *const f32, len: usize) -> i32 {
    vx_write(h, id, offset, ptr as *const u8, len * 4)
}

#[no_mangle]
pub extern "C" fn vx_read_f32(h: u64, id: u32, offset: u64, ptr: *mut f32, len: usize) -> i32 {
    let out: &mut [u8] = if len == 0 { &mut [] } else { unsafe { std::slice::from_raw_parts_mut(ptr as *mut u8, len * 4) } };
    with_ctx(h, -1, |c| match c.read(id, offset, out) {
        Ok(()) => 0,
        Err(e) => {
            c.error = e;
            -1
        }
    })
}

/// Start recording a batch of dispatches.
#[no_mangle]
pub extern "C" fn vx_begin(h: u64) -> i32 {
    with_ctx(h, -1, |c| unsafe {
        let d = &c.device;
        if d.reset_command_buffer(c.cmd, vk::CommandBufferResetFlags::empty()).is_err()
            || d.begin_command_buffer(c.cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)).is_err()
        {
            c.error = String::from("vkBeginCommandBuffer failed");
            return -1;
        }
        // Make earlier transfers visible to the shaders.
        let b = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE | vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE);
        d.cmd_pipeline_barrier(c.cmd, vk::PipelineStageFlags::TRANSFER | vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::COMPUTE_SHADER, vk::DependencyFlags::empty(), &[b], &[], &[]);
        if c.ts_valid {
            d.cmd_reset_query_pool(c.cmd, c.queries, 0, 2);
            d.cmd_write_timestamp(c.cmd, vk::PipelineStageFlags::TOP_OF_PIPE, c.queries, 0);
        }
        if c.prof {
            d.cmd_reset_query_pool(c.cmd, c.prof_pool, 0, PROF_SLOTS);
            d.cmd_write_timestamp(c.cmd, vk::PipelineStageFlags::BOTTOM_OF_PIPE, c.prof_pool, 0);
            c.prof_kernels.clear();
        }
        c.recording = true;
        0
    })
}

/// Record one dispatch of `kernel` with `push` (up to 32 words) as push
/// constants, followed by a compute-to-compute barrier.
#[no_mangle]
pub extern "C" fn vx_dispatch(h: u64, kernel: u32, push_ptr: *const u32, push_len: usize, gx: u32, gy: u32, gz: u32) -> i32 {
    let push: &[u32] = if push_len == 0 { &[] } else { unsafe { std::slice::from_raw_parts(push_ptr, push_len) } };
    with_ctx(h, -1, |c| unsafe {
        if !c.recording || kernel as usize >= c.pipelines.len() || push.len() * 4 > PUSH_BYTES as usize {
            c.error = String::from("vx_dispatch: bad call");
            return -1;
        }
        let mut words = [0u32; (PUSH_BYTES / 4) as usize];
        words[..push.len()].copy_from_slice(push);
        let bytes = std::slice::from_raw_parts(words.as_ptr() as *const u8, PUSH_BYTES as usize);
        let d = &c.device;
        d.cmd_bind_pipeline(c.cmd, vk::PipelineBindPoint::COMPUTE, c.pipelines[kernel as usize]);
        d.cmd_push_constants(c.cmd, c.layout, vk::ShaderStageFlags::COMPUTE, 0, bytes);
        d.cmd_dispatch(c.cmd, gx, gy, gz);
        let b = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE);
        d.cmd_pipeline_barrier(c.cmd, vk::PipelineStageFlags::COMPUTE_SHADER, vk::PipelineStageFlags::COMPUTE_SHADER, vk::DependencyFlags::empty(), &[b], &[], &[]);
        if c.prof && (c.prof_kernels.len() as u32) + 1 < PROF_SLOTS {
            c.prof_kernels.push(kernel);
            d.cmd_write_timestamp(c.cmd, vk::PipelineStageFlags::BOTTOM_OF_PIPE, c.prof_pool, c.prof_kernels.len() as u32);
        }
        0
    })
}

/// Per-kernel GPU nanoseconds and call counts since the last call
/// (VOXVK_PROFILE=1 only): out[2*k] = ns, out[2*k+1] = calls.
#[no_mangle]
pub extern "C" fn vx_kernel_times(h: u64, ptr: *mut u64, len: usize) -> i32 {
    with_ctx(h, -1, |c| {
        if !c.prof {
            return -1;
        }
        let out = unsafe { std::slice::from_raw_parts_mut(ptr, len) };
        for k in 0..32 {
            if 2 * k + 1 < out.len() {
                out[2 * k] = c.prof_ns[k];
                out[2 * k + 1] = c.prof_calls[k];
            }
        }
        c.prof_ns = [0; 32];
        c.prof_calls = [0; 32];
        0
    })
}

/// Submit the recorded batch and wait for it. Returns the GPU time in
/// nanoseconds (0 if the queue has no timestamps), or -1 on error.
#[no_mangle]
pub extern "C" fn vx_submit(h: u64) -> i64 {
    with_ctx(h, -1, |c| unsafe {
        if !c.recording {
            c.error = String::from("vx_submit without vx_begin");
            return -1;
        }
        c.recording = false;
        let d = &c.device;
        if c.ts_valid {
            d.cmd_write_timestamp(c.cmd, vk::PipelineStageFlags::BOTTOM_OF_PIPE, c.queries, 1);
        }
        if let Err(e) = d.end_command_buffer(c.cmd) {
            c.error = format!("vkEndCommandBuffer: {:?}", e);
            return -1;
        }
        let cmds = [c.cmd];
        let submit = vk::SubmitInfo::default().command_buffers(&cmds);
        if let Err(e) = d.queue_submit(c.queue, &[submit], c.fence) {
            c.error = format!("vkQueueSubmit: {:?}", e);
            return -1;
        }
        if let Err(e) = d.wait_for_fences(&[c.fence], true, u64::MAX) {
            c.error = format!("vkWaitForFences: {:?}", e);
            return -1;
        }
        let _ = d.reset_fences(&[c.fence]);
        if c.prof && !c.prof_kernels.is_empty() {
            let n = c.prof_kernels.len() + 1;
            let mut ts = vec![0u64; n];
            if d.get_query_pool_results(c.prof_pool, 0, &mut ts, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT).is_ok() {
                for (i, k) in c.prof_kernels.iter().enumerate() {
                    let dt = (ts[i + 1].wrapping_sub(ts[i]) as f64 * c.ts_period) as u64;
                    c.prof_ns[*k as usize & 31] += dt;
                    c.prof_calls[*k as usize & 31] += 1;
                }
            }
        }
        if c.ts_valid {
            let mut ts = [0u64; 2];
            if d.get_query_pool_results(c.queries, 0, &mut ts, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT).is_ok() {
                return ((ts[1].wrapping_sub(ts[0])) as f64 * c.ts_period) as i64;
            }
        }
        0
    })
}

/// Copy `len` floats from `data` into the staging buffer at byte offset
/// `offset` (host side only; pair with vx_copy in a batch).
#[no_mangle]
pub extern "C" fn vx_stage_write(h: u64, offset: u64, ptr: *const f32, len: usize) -> i32 {
    let data: &[f32] = if len == 0 { &[] } else { unsafe { std::slice::from_raw_parts(ptr, len) } };
    with_ctx(h, -1, |c| {
        let bytes = (data.len() * 4) as u64;
        if offset > STAGING_BYTES || bytes > STAGING_BYTES - offset {
            c.error = String::from("vx_stage_write: out of range");
            return -1;
        }
        unsafe { std::ptr::copy_nonoverlapping(data.as_ptr() as *const u8, c.staging_ptr.add(offset as usize), bytes as usize) };
        0
    })
}

/// Copy `len` floats out of the staging buffer at byte offset `offset`
/// (host side only; valid after the batch that filled it was submitted).
#[no_mangle]
pub extern "C" fn vx_stage_read(h: u64, offset: u64, ptr: *mut f32, len: usize) -> i32 {
    let out: &mut [f32] = if len == 0 { &mut [] } else { unsafe { std::slice::from_raw_parts_mut(ptr, len) } };
    with_ctx(h, -1, |c| {
        let bytes = (out.len() * 4) as u64;
        if offset > STAGING_BYTES || bytes > STAGING_BYTES - offset {
            c.error = String::from("vx_stage_read: out of range");
            return -1;
        }
        unsafe { std::ptr::copy_nonoverlapping(c.staging_ptr.add(offset as usize), out.as_mut_ptr() as *mut u8, bytes as usize) };
        0
    })
}

/// Record, in the current batch, a copy of `bytes` between buffer `id` at
/// `offset` and the staging buffer at `staging_offset`: `to_host` 0 copies
/// staging -> buffer, 1 copies buffer -> staging. Barriers order it after
/// earlier shader writes and before later shader reads.
#[no_mangle]
pub extern "C" fn vx_copy(h: u64, to_host: u32, id: u32, offset: u64, staging_offset: u64, bytes: u64) -> i32 {
    with_ctx(h, -1, |c| unsafe {
        let (buf, size) = match c.buffers.get(id as usize) {
            Some(Some(b)) => (b.buf, b.size),
            _ => {
                c.error = String::from("vx_copy: bad buffer");
                return -1;
            }
        };
        if !c.recording || offset > size || bytes > size - offset || staging_offset > STAGING_BYTES || bytes > STAGING_BYTES - staging_offset {
            c.error = String::from("vx_copy: bad call");
            return -1;
        }
        let d = &c.device;
        let before = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::TRANSFER_WRITE | vk::AccessFlags::HOST_WRITE)
            .dst_access_mask(vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE);
        d.cmd_pipeline_barrier(c.cmd, vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::TRANSFER | vk::PipelineStageFlags::HOST, vk::PipelineStageFlags::TRANSFER, vk::DependencyFlags::empty(), &[before], &[], &[]);
        if to_host == 0 {
            let region = vk::BufferCopy { src_offset: staging_offset, dst_offset: offset, size: bytes };
            d.cmd_copy_buffer(c.cmd, c.staging.buf, buf, &[region]);
        } else {
            let region = vk::BufferCopy { src_offset: offset, dst_offset: staging_offset, size: bytes };
            d.cmd_copy_buffer(c.cmd, buf, c.staging.buf, &[region]);
        }
        let after = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE | vk::AccessFlags::HOST_READ);
        d.cmd_pipeline_barrier(c.cmd, vk::PipelineStageFlags::TRANSFER, vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::HOST, vk::DependencyFlags::empty(), &[after], &[], &[]);
        0
    })
}

impl Ctx {
    /// Read `bytes` of the file at `file_offset` straight into the staging
    /// buffer (32 MB halves, four reader threads per half) and copy each
    /// half to buffer `id` at `offset`, reading the next half while the GPU
    /// copies the last.
    fn file_to_buffer(&mut self, path: &str, file_offset: u64, bytes: u64, id: u32, offset: u64) -> Result<(), String> {
        use std::os::unix::fs::FileExt;
        let (dst, size) = match self.buffers.get(id as usize) {
            Some(Some(b)) => (b.buf, b.size),
            _ => return Err(format!("bad buffer {}", id)),
        };
        if offset > size || bytes > size - offset {
            return Err(String::from("file_to_buffer: out of range"));
        }
        let file = std::fs::File::open(path).map_err(|e| format!("{}: {}", path, e))?;
        let half = STAGING_BYTES / 2;
        let mut done: u64 = 0;
        let mut slot: u64 = 0;
        let mut pending = false;
        while done < bytes {
            let n = (bytes - done).min(half);
            let base = (slot * half) as usize;
            // Fill this half with four parallel reads.
            {
                let stage = unsafe { std::slice::from_raw_parts_mut(self.staging_ptr.add(base), n as usize) };
                let quarter = ((n as usize) + 3) / 4;
                let file = &file;
                let errors: Vec<std::io::Result<()>> = std::thread::scope(|s| {
                    let mut handles = Vec::new();
                    for (i, part) in stage.chunks_mut(quarter.max(1)).enumerate() {
                        let at = file_offset + done + (i * quarter) as u64;
                        handles.push(s.spawn(move || file.read_exact_at(part, at)));
                    }
                    handles.into_iter().map(|h| h.join().unwrap()).collect()
                });
                for e in errors {
                    e.map_err(|e| format!("{}: {}", path, e))?;
                }
            }
            let d = &self.device;
            unsafe {
                if pending {
                    d.wait_for_fences(&[self.fence], true, u64::MAX).map_err(|e| format!("{:?}", e))?;
                    d.reset_fences(&[self.fence]).map_err(|e| format!("{:?}", e))?;
                }
                d.reset_command_buffer(self.xfer, vk::CommandBufferResetFlags::empty()).map_err(|e| format!("{:?}", e))?;
                d.begin_command_buffer(self.xfer, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))
                    .map_err(|e| format!("{:?}", e))?;
                let region = vk::BufferCopy { src_offset: base as u64, dst_offset: offset + done, size: n };
                d.cmd_copy_buffer(self.xfer, self.staging.buf, dst, &[region]);
                d.end_command_buffer(self.xfer).map_err(|e| format!("{:?}", e))?;
                let cmds = [self.xfer];
                let submit = vk::SubmitInfo::default().command_buffers(&cmds);
                d.queue_submit(self.queue, &[submit], self.fence).map_err(|e| format!("vkQueueSubmit: {:?}", e))?;
            }
            pending = true;
            done += n;
            slot ^= 1;
        }
        if pending {
            unsafe {
                self.device.wait_for_fences(&[self.fence], true, u64::MAX).map_err(|e| format!("{:?}", e))?;
                self.device.reset_fences(&[self.fence]).map_err(|e| format!("{:?}", e))?;
            }
        }
        Ok(())
    }
}

/// Load `bytes` of the file named by `path` (UTF-8, no NUL), starting at
/// `file_offset`, into buffer `id` at `offset`. Returns 0 or -1.
#[no_mangle]
pub extern "C" fn vx_file_to_buffer(h: u64, path_ptr: *const u8, path_len: usize, file_offset: u64, bytes: u64, id: u32, offset: u64) -> i32 {
    let path_bytes: &[u8] = if path_len == 0 { &[] } else { unsafe { std::slice::from_raw_parts(path_ptr, path_len) } };
    let path = match std::str::from_utf8(path_bytes) {
        Ok(p) => p.to_string(),
        Err(_) => return -1,
    };
    with_ctx(h, -1, |c| match c.file_to_buffer(&path, file_offset, bytes, id, offset) {
        Ok(()) => 0,
        Err(e) => {
            c.error = e;
            -1
        }
    })
}
