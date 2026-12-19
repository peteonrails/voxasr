//! The voxvk C ABI for the plain-Rust twin: raw (pointer, length) pairs,
//! wrapped in the same safe functions that `vkffi_rattle.rs` provides.

use voxvk as _; // link the trusted layer into the twin

extern "C" {
    fn vx_device_count() -> u32;
    fn vx_device_info(index: u32, name: *mut u8, name_len: usize, props: *mut u64, props_len: usize) -> i32;
    fn vx_open(index: u32) -> u64;
    fn vx_open_error(buf: *mut u8, len: usize) -> usize;
    fn vx_error(h: u64, buf: *mut u8, len: usize) -> usize;
    fn vx_close(h: u64);
    fn vx_alloc(h: u64, bytes: u64) -> u32;
    fn vx_address(h: u64, id: u32) -> u64;
    fn vx_write(h: u64, id: u32, offset: u64, data: *const u8, len: usize) -> i32;
    fn vx_write_f32(h: u64, id: u32, offset: u64, data: *const f32, len: usize) -> i32;
    fn vx_read_f32(h: u64, id: u32, offset: u64, out: *mut f32, len: usize) -> i32;
    fn vx_begin(h: u64) -> i32;
    fn vx_dispatch(h: u64, kernel: u32, push: *const u32, push_len: usize, gx: u32, gy: u32, gz: u32) -> i32;
    fn vx_submit(h: u64) -> i64;
    fn vx_file_to_buffer(h: u64, path: *const u8, path_len: usize, file_offset: u64, bytes: u64, id: u32, offset: u64) -> i32;
    fn vx_stage_write(h: u64, offset: u64, data: *const f32, len: usize) -> i32;
    fn vx_stage_read(h: u64, offset: u64, out: *mut f32, len: usize) -> i32;
    fn vx_copy(h: u64, to_host: u32, id: u32, offset: u64, staging_offset: u64, bytes: u64) -> i32;
    fn vx_kernel_times(h: u64, out: *mut u64, len: usize) -> i32;
}

pub fn device_count() -> u32 {
    unsafe { vx_device_count() }
}
pub fn device_info(index: u32, name: &mut [u8], props: &mut [u64]) -> i32 {
    unsafe { vx_device_info(index, name.as_mut_ptr(), name.len(), props.as_mut_ptr(), props.len()) }
}
pub fn open(index: u32) -> u64 {
    unsafe { vx_open(index) }
}
pub fn open_error(buf: &mut [u8]) -> usize {
    unsafe { vx_open_error(buf.as_mut_ptr(), buf.len()) }
}
pub fn error(h: u64, buf: &mut [u8]) -> usize {
    unsafe { vx_error(h, buf.as_mut_ptr(), buf.len()) }
}
pub fn close(h: u64) {
    unsafe { vx_close(h) }
}
pub fn alloc(h: u64, bytes: u64) -> u32 {
    unsafe { vx_alloc(h, bytes) }
}
pub fn address(h: u64, id: u32) -> u64 {
    unsafe { vx_address(h, id) }
}
pub fn write(h: u64, id: u32, offset: u64, data: &[u8]) -> i32 {
    unsafe { vx_write(h, id, offset, data.as_ptr(), data.len()) }
}
pub fn write_f32(h: u64, id: u32, offset: u64, data: &[f32]) -> i32 {
    unsafe { vx_write_f32(h, id, offset, data.as_ptr(), data.len()) }
}
pub fn read_f32(h: u64, id: u32, offset: u64, out: &mut [f32]) -> i32 {
    unsafe { vx_read_f32(h, id, offset, out.as_mut_ptr(), out.len()) }
}
pub fn begin(h: u64) -> i32 {
    unsafe { vx_begin(h) }
}
pub fn dispatch(h: u64, kernel: u32, push: &[u32], gx: u32, gy: u32, gz: u32) -> i32 {
    unsafe { vx_dispatch(h, kernel, push.as_ptr(), push.len(), gx, gy, gz) }
}
pub fn submit(h: u64) -> i64 {
    unsafe { vx_submit(h) }
}
pub fn kernel_times(h: u64, out: &mut [u64]) -> i32 {
    unsafe { vx_kernel_times(h, out.as_mut_ptr(), out.len()) }
}
pub fn stage_write(h: u64, offset: u64, data: &[f32]) -> i32 {
    unsafe { vx_stage_write(h, offset, data.as_ptr(), data.len()) }
}
pub fn stage_read(h: u64, offset: u64, out: &mut [f32]) -> i32 {
    unsafe { vx_stage_read(h, offset, out.as_mut_ptr(), out.len()) }
}
pub fn copy(h: u64, to_host: u32, id: u32, offset: u64, staging_offset: u64, bytes: u64) -> i32 {
    unsafe { vx_copy(h, to_host, id, offset, staging_offset, bytes) }
}
pub fn file_to_buffer(h: u64, path: &[u8], file_offset: u64, bytes: u64, id: u32, offset: u64) -> i32 {
    unsafe { vx_file_to_buffer(h, path.as_ptr(), path.len(), file_offset, bytes, id, offset) }
}
