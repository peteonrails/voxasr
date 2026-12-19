//! The voxvk C ABI as Rattle imports. Rattle passes each slice as C's
//! (address, length) pair, which is what voxvk's exports take. These
//! contracts are axioms: Rattle trusts that voxvk only touches the slices
//! it is given, and only within their lengths.

unsafe extern "C" {
    safe fn vx_device_count() -> u32;
    safe fn vx_device_info(index: u32, name: &mut [u8], props: &mut [u64]) -> i32;
    safe fn vx_open(index: u32) -> u64;
    safe fn vx_open_error(buf: &mut [u8]) -> usize;
    safe fn vx_error(h: u64, buf: &mut [u8]) -> usize;
    safe fn vx_close(h: u64);
    safe fn vx_alloc(h: u64, bytes: u64) -> u32;
    safe fn vx_address(h: u64, id: u32) -> u64;
    safe fn vx_write(h: u64, id: u32, offset: u64, data: &[u8]) -> i32;
    safe fn vx_write_f32(h: u64, id: u32, offset: u64, data: &[f32]) -> i32;
    safe fn vx_read_f32(h: u64, id: u32, offset: u64, out: &mut [f32]) -> i32;
    safe fn vx_begin(h: u64) -> i32;
    safe fn vx_dispatch(h: u64, kernel: u32, push: &[u32], gx: u32, gy: u32, gz: u32) -> i32;
    safe fn vx_submit(h: u64) -> i64;
    safe fn vx_file_to_buffer(h: u64, path: &[u8], file_offset: u64, bytes: u64, id: u32, offset: u64) -> i32;
    safe fn vx_stage_write(h: u64, offset: u64, data: &[f32]) -> i32;
    safe fn vx_stage_read(h: u64, offset: u64, out: &mut [f32]) -> i32;
    safe fn vx_copy(h: u64, to_host: u32, id: u32, offset: u64, staging_offset: u64, bytes: u64) -> i32;
    safe fn vx_kernel_times(h: u64, out: &mut [u64]) -> i32;
}

pub fn device_count() -> u32 {
    vx_device_count()
}
pub fn device_info(index: u32, name: &mut [u8], props: &mut [u64]) -> i32 {
    vx_device_info(index, name, props)
}
pub fn open(index: u32) -> u64 {
    vx_open(index)
}
pub fn open_error(buf: &mut [u8]) -> usize {
    vx_open_error(buf)
}
pub fn error(h: u64, buf: &mut [u8]) -> usize {
    vx_error(h, buf)
}
pub fn close(h: u64) {
    vx_close(h)
}
pub fn alloc(h: u64, bytes: u64) -> u32 {
    vx_alloc(h, bytes)
}
pub fn address(h: u64, id: u32) -> u64 {
    vx_address(h, id)
}
pub fn write(h: u64, id: u32, offset: u64, data: &[u8]) -> i32 {
    vx_write(h, id, offset, data)
}
pub fn write_f32(h: u64, id: u32, offset: u64, data: &[f32]) -> i32 {
    vx_write_f32(h, id, offset, data)
}
pub fn read_f32(h: u64, id: u32, offset: u64, out: &mut [f32]) -> i32 {
    vx_read_f32(h, id, offset, out)
}
pub fn begin(h: u64) -> i32 {
    vx_begin(h)
}
pub fn dispatch(h: u64, kernel: u32, push: &[u32], gx: u32, gy: u32, gz: u32) -> i32 {
    vx_dispatch(h, kernel, push, gx, gy, gz)
}
pub fn submit(h: u64) -> i64 {
    vx_submit(h)
}
pub fn kernel_times(h: u64, out: &mut [u64]) -> i32 {
    vx_kernel_times(h, out)
}
pub fn stage_write(h: u64, offset: u64, data: &[f32]) -> i32 {
    vx_stage_write(h, offset, data)
}
pub fn stage_read(h: u64, offset: u64, out: &mut [f32]) -> i32 {
    vx_stage_read(h, offset, out)
}
pub fn copy(h: u64, to_host: u32, id: u32, offset: u64, staging_offset: u64, bytes: u64) -> i32 {
    vx_copy(h, to_host, id, offset, staging_offset, bytes)
}
pub fn file_to_buffer(h: u64, path: &[u8], file_offset: u64, bytes: u64, id: u32, offset: u64) -> i32 {
    vx_file_to_buffer(h, path, file_offset, bytes, id, offset)
}
