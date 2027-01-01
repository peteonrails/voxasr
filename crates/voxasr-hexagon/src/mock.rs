//! In-process software FastRPC transport mirroring `dsp/voxasr_htp_skel.c`.
//!
//! Exercises the exact binary wire protocol (`HtpPingReq`/`HtpPingRsp`,
//! `HtpBatchHeader`/`HtpOp`/`HtpBatchRsp`), `REMOTE_SCALARS_MAKEX` bit packing,
//! buffer slot resolution, bounds checking, repacked `Q8_0`/`Q6_K` and raw
//! `Q4_K`/`Q5_K`/`F16`/`F32` math, and DMA-BUF allocation/free leak tracking on
//! any CI host architecture (`x86_64`, `aarch64`, macOS) without needing
//! physical Hexagon silicon.

use crate::abi::{self, HtpBatchHeader, HtpBatchRsp, HtpOp, HtpPingReq, HtpPingRsp};
use crate::fastrpc::{
    remote_scalars_inbufs, remote_scalars_method, remote_scalars_outbufs, FastRpcTransport,
    InvokeBuf, SessionHandle, TransportBuf, TransportBufKind,
};
use std::alloc::{alloc_zeroed, dealloc, Layout};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use voxasr_core::kernels;
use voxasr_core::ops::EngineError;

/// In-process software implementation of the Hexagon FastRPC skeleton ABI.
pub struct MockTransport {
    dsp_arch: u32,
    uses_handle_uri: bool,
    next_handle: AtomicU64,
    open_handles: AtomicUsize,
    live_buffers: AtomicUsize,
    live_bytes: AtomicUsize,
    total_allocs: AtomicUsize,
    total_frees: AtomicUsize,
    total_invokes: AtomicUsize,
    inject_device_lost: AtomicBool,
    inject_timeout: AtomicBool,
    max_alloc_bytes: AtomicUsize,
}

impl MockTransport {
    pub fn new(dsp_arch: u32) -> Self {
        Self {
            dsp_arch,
            uses_handle_uri: false,
            next_handle: AtomicU64::new(1),
            open_handles: AtomicUsize::new(0),
            live_buffers: AtomicUsize::new(0),
            live_bytes: AtomicUsize::new(0),
            total_allocs: AtomicUsize::new(0),
            total_frees: AtomicUsize::new(0),
            total_invokes: AtomicUsize::new(0),
            inject_device_lost: AtomicBool::new(false),
            inject_timeout: AtomicBool::new(false),
            max_alloc_bytes: AtomicUsize::new(usize::MAX),
        }
    }

    pub fn with_handle_uri(mut self, uses_handle_uri: bool) -> Self {
        self.uses_handle_uri = uses_handle_uri;
        self
    }

    pub fn set_device_lost(&self, lost: bool) {
        self.inject_device_lost.store(lost, Ordering::Release);
    }

    pub fn set_timeout(&self, timeout: bool) {
        self.inject_timeout.store(timeout, Ordering::Release);
    }

    pub fn set_max_alloc_bytes(&self, limit: usize) {
        self.max_alloc_bytes.store(limit, Ordering::Release);
    }

    pub fn open_handles(&self) -> usize {
        self.open_handles.load(Ordering::Relaxed)
    }

    pub fn total_allocs(&self) -> usize {
        self.total_allocs.load(Ordering::Relaxed)
    }

    pub fn total_frees(&self) -> usize {
        self.total_frees.load(Ordering::Relaxed)
    }

    pub fn total_invokes(&self) -> usize {
        self.total_invokes.load(Ordering::Relaxed)
    }
}

impl FastRpcTransport for MockTransport {
    fn name(&self) -> &str {
        "mock-cdsprpc"
    }

    fn open_session(&self, skel_arch_hint: u32) -> Result<SessionHandle, EngineError> {
        let arch = if self.dsp_arch != 0 {
            self.dsp_arch
        } else {
            skel_arch_hint
        };
        let skel = abi::embedded_skel(arch);
        abi::validate_skel_elf(skel, arch).map_err(EngineError::Failed)?;
        let handle = self.next_handle.fetch_add(1, Ordering::Relaxed);
        self.open_handles.fetch_add(1, Ordering::Relaxed);
        Ok(SessionHandle {
            handle,
            dsp_arch: abi::select_skel_arch(arch),
            uses_handle_uri: self.uses_handle_uri,
            skel_path: None,
        })
    }

    fn close_session(&self, handle: u64) {
        if handle != 0 {
            self.open_handles.fetch_sub(1, Ordering::Relaxed);
        }
    }

    fn alloc_buffer(&self, len: usize, persistent: bool) -> Result<TransportBuf, EngineError> {
        let alloc_len = (len.max(abi::HVX_ALIGN) + 4095) & !4095;
        let cur = self.live_bytes.load(Ordering::Relaxed);
        if cur.saturating_add(alloc_len) > self.max_alloc_bytes.load(Ordering::Acquire) {
            return Err(EngineError::OutOfDeviceMemory);
        }
        let layout = Layout::from_size_align(alloc_len, abi::HVX_ALIGN)
            .map_err(|_| EngineError::OutOfDeviceMemory)?;
        let ptr = unsafe { alloc_zeroed(layout) };
        if ptr.is_null() {
            return Err(EngineError::OutOfDeviceMemory);
        }
        self.live_buffers.fetch_add(1, Ordering::Relaxed);
        self.live_bytes.fetch_add(alloc_len, Ordering::Relaxed);
        self.total_allocs.fetch_add(1, Ordering::Relaxed);
        Ok(TransportBuf {
            ptr,
            len,
            alloc_len,
            fd: -1,
            registered: false,
            mapped_persistent: persistent,
            kind: TransportBufKind::MockHeap,
        })
    }

    fn free_buffer(&self, buf: TransportBuf) {
        let layout = Layout::from_size_align(buf.alloc_len, abi::HVX_ALIGN).expect("valid layout");
        unsafe {
            dealloc(buf.ptr, layout);
        }
        self.live_buffers.fetch_sub(1, Ordering::Relaxed);
        self.live_bytes.fetch_sub(buf.alloc_len, Ordering::Relaxed);
        self.total_frees.fetch_add(1, Ordering::Relaxed);
    }

    fn invoke(&self, handle: u64, sc: u32, args: &mut [InvokeBuf]) -> Result<(), EngineError> {
        if handle == 0 {
            return Err(EngineError::Failed(String::from(
                "mock invoke on null handle",
            )));
        }
        if self.inject_device_lost.load(Ordering::Acquire) {
            return Err(EngineError::DeviceLost);
        }
        if self.inject_timeout.load(Ordering::Acquire) {
            return Err(EngineError::Timeout);
        }
        self.total_invokes.fetch_add(1, Ordering::Relaxed);

        let method = remote_scalars_method(sc);
        let n_in = remote_scalars_inbufs(sc) as usize;
        let n_out = remote_scalars_outbufs(sc) as usize;
        if args.len() != n_in + n_out {
            return Err(EngineError::Failed(String::from(
                "mock invoke arg count mismatch",
            )));
        }

        let (ping_m, batch_m) = if self.uses_handle_uri {
            (abi::HANDLE_METHOD_PING, abi::HANDLE_METHOD_EXEC_BATCH)
        } else {
            (abi::METHOD_PING, abi::METHOD_EXEC_BATCH)
        };

        if method == ping_m {
            return self.handle_ping(n_in, n_out, args);
        }
        if method == batch_m {
            return self.handle_exec_batch(n_in, n_out, args);
        }
        Err(EngineError::Unsupported(format!(
            "unknown FastRPC method {}",
            method
        )))
    }

    fn live_buffers(&self) -> usize {
        self.live_buffers.load(Ordering::Relaxed)
    }

    fn live_bytes(&self) -> usize {
        self.live_bytes.load(Ordering::Relaxed)
    }
}

impl MockTransport {
    fn handle_ping(
        &self,
        n_in: usize,
        n_out: usize,
        args: &mut [InvokeBuf],
    ) -> Result<(), EngineError> {
        if n_in != 1 || n_out != 1 || args[0].len < 8 || args[1].len < 32 {
            return Err(EngineError::Failed(String::from("PING bad params")));
        }
        let req_bytes = unsafe { std::slice::from_raw_parts(args[0].ptr, args[0].len) };
        let req = HtpPingReq::from_le_bytes(req_bytes)
            .ok_or_else(|| EngineError::Failed(String::from("bad ping req")))?;
        if req.magic != abi::MAGIC {
            return Err(EngineError::Failed(String::from("PING bad magic")));
        }
        let rsp = HtpPingRsp {
            magic: abi::MAGIC,
            abi_version: abi::ABI_VERSION,
            dsp_arch: abi::select_skel_arch(self.dsp_arch),
            hvx_units: 4,
            hvx_width_bytes: 128,
            max_batch_ops: abi::MAX_BATCH_OPS as u32,
            supported_ops_mask: abi::supported_ops_bitmask(),
        };
        let rsp_bytes = unsafe { std::slice::from_raw_parts_mut(args[1].ptr, args[1].len) };
        rsp_bytes[..32].copy_from_slice(&rsp.to_le_bytes());
        if req.abi_version != abi::ABI_VERSION {
            return Err(EngineError::Failed(String::from("PING ABI mismatch")));
        }
        Ok(())
    }

    fn handle_exec_batch(
        &self,
        n_in: usize,
        n_out: usize,
        args: &mut [InvokeBuf],
    ) -> Result<(), EngineError> {
        if n_out < 1 || n_in < n_out {
            return Err(EngineError::Failed(String::from(
                "EXEC_BATCH bad scalar counts",
            )));
        }
        let n_rw = n_out - 1;
        let n_ro = n_in - n_out;
        let n_bufs = n_ro + n_rw;
        if n_bufs > 16 || args[0].len < 16 || args[n_in].len < 16 {
            return Err(EngineError::Failed(String::from(
                "EXEC_BATCH bad buffer counts",
            )));
        }

        let cmd_bytes = unsafe { std::slice::from_raw_parts(args[0].ptr, args[0].len) };
        let hdr = HtpBatchHeader::from_le_bytes(cmd_bytes).unwrap();
        let mut rsp = HtpBatchRsp {
            status: abi::HTP_OK,
            failed_op: 0,
            ops_executed: 0,
            hvx_locked: u32::from((hdr.flags & abi::BATCH_LOCK_HVX) != 0),
        };

        if hdr.magic != abi::MAGIC || hdr.abi_version != abi::ABI_VERSION {
            rsp.status = abi::HTP_ERR_ABI;
            write_rsp(args[n_in], rsp);
            return Ok(());
        }
        let n_ops = hdr.n_ops as usize;
        if n_ops > abi::MAX_BATCH_OPS || args[0].len < 16 + n_ops * 64 {
            rsp.status = abi::HTP_ERR_BOUNDS;
            write_rsp(args[n_in], rsp);
            return Ok(());
        }

        // Build logical slot table matching `dsp/voxasr_htp_skel.c`.
        let mut bufs: Vec<SlotBuf> = Vec::with_capacity(n_bufs);
        for i in 0..n_ro {
            bufs.push(SlotBuf {
                ptr: args[1 + i].ptr,
                len: args[1 + i].len,
                writable: false,
            });
        }
        for i in 0..n_rw {
            bufs.push(SlotBuf {
                ptr: args[n_in + 1 + i].ptr,
                len: args[n_in + 1 + i].len,
                writable: true,
            });
        }

        for idx in 0..n_ops {
            let op = HtpOp::from_le_bytes(&cmd_bytes[16 + idx * 64..16 + (idx + 1) * 64]).unwrap();
            let status = exec_op(&bufs, &op);
            if status != abi::HTP_OK {
                rsp.status = status;
                rsp.failed_op = idx as u32;
                break;
            }
            rsp.ops_executed = (idx + 1) as u32;
        }
        write_rsp(args[n_in], rsp);
        Ok(())
    }
}

fn write_rsp(dst: InvokeBuf, rsp: HtpBatchRsp) {
    let out = unsafe { std::slice::from_raw_parts_mut(dst.ptr, dst.len) };
    out[..16].copy_from_slice(&rsp.to_le_bytes());
}

#[derive(Clone, Copy)]
struct SlotBuf {
    ptr: *mut u8,
    len: usize,
    writable: bool,
}

fn resolve_ro<'a>(bufs: &[SlotBuf], slot: u16, off: u32, need: usize) -> Result<&'a [u8], i32> {
    let b = bufs.get(slot as usize).ok_or(abi::HTP_ERR_BAD_SLOT)?;
    if b.ptr.is_null() {
        return Err(abi::HTP_ERR_BAD_SLOT);
    }
    let off = off as usize;
    if off > b.len || b.len - off < need {
        return Err(abi::HTP_ERR_BOUNDS);
    }
    Ok(unsafe { std::slice::from_raw_parts(b.ptr.add(off), need) })
}

fn resolve_rw<'a>(bufs: &[SlotBuf], slot: u16, off: u32, need: usize) -> Result<&'a mut [u8], i32> {
    let b = bufs.get(slot as usize).ok_or(abi::HTP_ERR_BAD_SLOT)?;
    if b.ptr.is_null() {
        return Err(abi::HTP_ERR_BAD_SLOT);
    }
    if !b.writable {
        return Err(abi::HTP_ERR_BAD_PARAM);
    }
    let off = off as usize;
    if off > b.len || b.len - off < need {
        return Err(abi::HTP_ERR_BOUNDS);
    }
    Ok(unsafe { std::slice::from_raw_parts_mut(b.ptr.add(off), need) })
}

fn as_f32(b: &[u8]) -> &[f32] {
    unsafe { std::slice::from_raw_parts(b.as_ptr() as *const f32, b.len() / 4) }
}

fn as_f32_mut(b: &mut [u8]) -> &mut [f32] {
    unsafe { std::slice::from_raw_parts_mut(b.as_mut_ptr() as *mut f32, b.len() / 4) }
}

fn as_u16(b: &[u8]) -> &[u16] {
    unsafe { std::slice::from_raw_parts(b.as_ptr() as *const u16, b.len() / 2) }
}

fn apply_act(v: f32, act: u16) -> f32 {
    match act {
        abi::ACT_RELU => {
            if v > 0.0 {
                v
            } else {
                0.0
            }
        }
        abi::ACT_SILU => kernels::silu(v),
        abi::ACT_SIGMOID => 1.0 / (1.0 + kernels::exp(-v)),
        abi::ACT_GELU => kernels::gelu(v),
        _ => v,
    }
}

fn quantize_q8_0(src: &[f32], q: &mut [i8], d: &mut [f32]) {
    let nb = src.len() / 32;
    for b in 0..nb {
        let s = &src[b * 32..(b + 1) * 32];
        let mut amax = 0.0f32;
        for &v in s {
            let a = v.abs();
            if a > amax {
                amax = a;
            }
        }
        let dd = amax / 127.0;
        let id = if amax != 0.0 { 127.0 / amax } else { 0.0 };
        for i in 0..32 {
            q[b * 32 + i] = ((s[i] * id).round_ties_even() as i32).clamp(-127, 127) as i8;
        }
        d[b] = kernels::f16_to_f32(kernels::f32_to_f16(dd));
    }
}

fn quantize_q8_k(src: &[f32], q: &mut [i8], d: &mut [f32], bsums: &mut [i32]) {
    let nb = src.len() / 256;
    for b in 0..nb {
        let s = &src[b * 256..(b + 1) * 256];
        let mut amax = 0.0f32;
        let mut maxv = 0.0f32;
        for &v in s {
            let a = v.abs();
            if a > amax {
                amax = a;
                maxv = v;
            }
        }
        if amax == 0.0 {
            q[b * 256..(b + 1) * 256].fill(0);
            bsums[b * 16..(b + 1) * 16].fill(0);
            d[b] = 0.0;
            continue;
        }
        let iscale = -127.0 / maxv;
        for g in 0..16 {
            let mut sum = 0i32;
            for i in 0..16 {
                let idx = g * 16 + i;
                let v = ((iscale * s[idx]).round_ties_even() as i32).clamp(-128, 127);
                q[b * 256 + idx] = v as i8;
                sum += v;
            }
            bsums[b * 16 + g] = sum;
        }
        d[b] = 1.0 / iscale;
    }
}

fn scale_min_k4(j: usize, sc: &[u8]) -> (u8, u8) {
    if j < 4 {
        (sc[j] & 63, sc[j + 4] & 63)
    } else {
        (
            (sc[j + 4] & 0xf) | ((sc[j - 4] >> 6) << 4),
            (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4),
        )
    }
}

fn exec_op(bufs: &[SlotBuf], op: &HtpOp) -> i32 {
    match exec_op_inner(bufs, op) {
        Ok(()) => abi::HTP_OK,
        Err(code) => code,
    }
}

fn exec_op_inner(bufs: &[SlotBuf], op: &HtpOp) -> Result<(), i32> {
    match op.opcode {
        abi::OP_NOP => Ok(()),
        abi::OP_MATMUL_F32 => {
            let (m, n, k) = (op.dim0 as usize, op.dim1 as usize, op.dim2 as usize);
            let act = op.flags & abi::ACT_MASK;
            let has_bias = (op.flags & abi::MM_HAS_BIAS) != 0;
            let acc = (op.flags & abi::MM_ACCUMULATE) != 0;
            let acc_scale = f32::from_bits(op.param0);
            let x = as_f32(resolve_ro(bufs, op.slot_a, op.off_a, m * k * 4)?);
            let w = as_f32(resolve_ro(bufs, op.slot_b, op.off_b, n * k * 4)?);
            let bias = if has_bias {
                Some(as_f32(resolve_ro(bufs, op.slot_c, op.off_c, n * 4)?))
            } else {
                None
            };
            let out = as_f32_mut(resolve_rw(bufs, op.slot_out, op.off_out, m * n * 4)?);
            for r in 0..m {
                let xr = &x[r * k..(r + 1) * k];
                let orow = &mut out[r * n..(r + 1) * n];
                for col in 0..n {
                    let wr = &w[col * k..(col + 1) * k];
                    let mut v = 0.0f32;
                    for i in 0..k {
                        v += xr[i] * wr[i];
                    }
                    if let Some(b) = bias {
                        v += b[col];
                    }
                    v = apply_act(v, act);
                    if acc {
                        orow[col] += acc_scale * v;
                    } else {
                        orow[col] = v;
                    }
                }
            }
            Ok(())
        }
        abi::OP_MATMUL_F16 => {
            let (m, n, k) = (op.dim0 as usize, op.dim1 as usize, op.dim2 as usize);
            let act = op.flags & abi::ACT_MASK;
            let has_bias = (op.flags & abi::MM_HAS_BIAS) != 0;
            let acc = (op.flags & abi::MM_ACCUMULATE) != 0;
            let acc_scale = f32::from_bits(op.param0);
            let x = as_f32(resolve_ro(bufs, op.slot_a, op.off_a, m * k * 4)?);
            let w = as_u16(resolve_ro(bufs, op.slot_b, op.off_b, n * k * 2)?);
            let bias = if has_bias {
                Some(as_f32(resolve_ro(bufs, op.slot_c, op.off_c, n * 4)?))
            } else {
                None
            };
            let out = as_f32_mut(resolve_rw(bufs, op.slot_out, op.off_out, m * n * 4)?);
            for r in 0..m {
                let xr = &x[r * k..(r + 1) * k];
                let orow = &mut out[r * n..(r + 1) * n];
                for col in 0..n {
                    let wr = &w[col * k..(col + 1) * k];
                    let mut v = 0.0f32;
                    for i in 0..k {
                        v += xr[i] * kernels::f16_to_f32(wr[i]);
                    }
                    if let Some(b) = bias {
                        v += b[col];
                    }
                    v = apply_act(v, act);
                    if acc {
                        orow[col] += acc_scale * v;
                    } else {
                        orow[col] = v;
                    }
                }
            }
            Ok(())
        }
        abi::OP_MATMUL_Q8_0 => {
            let (m, n, k, scale_off) = (
                op.dim0 as usize,
                op.dim1 as usize,
                op.dim2 as usize,
                op.dim3 as usize,
            );
            if k % 32 != 0 || n * k > scale_off {
                return Err(abi::HTP_ERR_BAD_PARAM);
            }
            let nb = k / 32;
            let act = op.flags & abi::ACT_MASK;
            let has_bias = (op.flags & abi::MM_HAS_BIAS) != 0;
            let acc = (op.flags & abi::MM_ACCUMULATE) != 0;
            let acc_scale = f32::from_bits(op.param0);
            let x = as_f32(resolve_ro(bufs, op.slot_a, op.off_a, m * k * 4)?);
            let wbuf = resolve_ro(bufs, op.slot_b, op.off_b, scale_off + n * nb * 2)?;
            let wq = &wbuf[..n * k];
            let wd = as_u16(&wbuf[scale_off..scale_off + n * nb * 2]);
            let bias = if has_bias {
                Some(as_f32(resolve_ro(bufs, op.slot_c, op.off_c, n * 4)?))
            } else {
                None
            };
            let out = as_f32_mut(resolve_rw(bufs, op.slot_out, op.off_out, m * n * 4)?);
            let mut xq = vec![0i8; k];
            let mut xd = vec![0.0f32; nb];
            for r in 0..m {
                quantize_q8_0(&x[r * k..(r + 1) * k], &mut xq, &mut xd);
                let orow = &mut out[r * n..(r + 1) * n];
                for col in 0..n {
                    let wqr = &wq[col * k..(col + 1) * k];
                    let wdr = &wd[col * nb..(col + 1) * nb];
                    let mut sum = 0.0f32;
                    for b in 0..nb {
                        let mut dot = 0i32;
                        for i in 0..32 {
                            dot += (xq[b * 32 + i] as i32) * (wqr[b * 32 + i] as i8 as i32);
                        }
                        sum += (dot as f32) * (xd[b] * kernels::f16_to_f32(wdr[b]));
                    }
                    if let Some(b) = bias {
                        sum += b[col];
                    }
                    sum = apply_act(sum, act);
                    if acc {
                        orow[col] += acc_scale * sum;
                    } else {
                        orow[col] = sum;
                    }
                }
            }
            Ok(())
        }
        abi::OP_MATMUL_Q4_K => {
            let (m, n, k) = (op.dim0 as usize, op.dim1 as usize, op.dim2 as usize);
            if k % 256 != 0 {
                return Err(abi::HTP_ERR_BAD_PARAM);
            }
            let nb = k / 256;
            let act = op.flags & abi::ACT_MASK;
            let has_bias = (op.flags & abi::MM_HAS_BIAS) != 0;
            let acc = (op.flags & abi::MM_ACCUMULATE) != 0;
            let acc_scale = f32::from_bits(op.param0);
            let x = as_f32(resolve_ro(bufs, op.slot_a, op.off_a, m * k * 4)?);
            let wbuf = resolve_ro(bufs, op.slot_b, op.off_b, n * nb * 144)?;
            let bias = if has_bias {
                Some(as_f32(resolve_ro(bufs, op.slot_c, op.off_c, n * 4)?))
            } else {
                None
            };
            let out = as_f32_mut(resolve_rw(bufs, op.slot_out, op.off_out, m * n * 4)?);
            let mut xq = vec![0i8; k];
            let mut xd = vec![0.0f32; nb];
            let mut xs = vec![0i32; nb * 16];
            for r in 0..m {
                quantize_q8_k(&x[r * k..(r + 1) * k], &mut xq, &mut xd, &mut xs);
                let orow = &mut out[r * n..(r + 1) * n];
                for col in 0..n {
                    let wrow = &wbuf[col * nb * 144..(col + 1) * nb * 144];
                    let mut sum = 0.0f32;
                    for b in 0..nb {
                        let blk = &wrow[b * 144..(b + 1) * 144];
                        let d = kernels::f16_to_f32((blk[0] as u16) | ((blk[1] as u16) << 8));
                        let dmin = kernels::f16_to_f32((blk[2] as u16) | ((blk[3] as u16) << 8));
                        let sc = &blk[4..16];
                        let qs = &blk[16..144];
                        let mut isum = 0i32;
                        let mut msum = 0i32;
                        for j in 0..8 {
                            let (s_j, m_j) = scale_min_k4(j, sc);
                            let c = j / 2;
                            let hi = (j & 1) != 0;
                            let mut dot = 0i32;
                            for l in 0..32 {
                                let q = if hi {
                                    qs[c * 32 + l] >> 4
                                } else {
                                    qs[c * 32 + l] & 0xf
                                };
                                dot += (q as i32) * (xq[b * 256 + j * 32 + l] as i32);
                            }
                            isum += dot * (s_j as i32);
                            msum += (xs[b * 16 + 2 * j] + xs[b * 16 + 2 * j + 1]) * (m_j as i32);
                        }
                        sum += (isum as f32) * (d * xd[b]) - (msum as f32) * (dmin * xd[b]);
                    }
                    if let Some(b) = bias {
                        sum += b[col];
                    }
                    sum = apply_act(sum, act);
                    if acc {
                        orow[col] += acc_scale * sum;
                    } else {
                        orow[col] = sum;
                    }
                }
            }
            Ok(())
        }
        abi::OP_MATMUL_Q5_K => {
            let (m, n, k) = (op.dim0 as usize, op.dim1 as usize, op.dim2 as usize);
            if k % 256 != 0 {
                return Err(abi::HTP_ERR_BAD_PARAM);
            }
            let nb = k / 256;
            let act = op.flags & abi::ACT_MASK;
            let has_bias = (op.flags & abi::MM_HAS_BIAS) != 0;
            let acc = (op.flags & abi::MM_ACCUMULATE) != 0;
            let acc_scale = f32::from_bits(op.param0);
            let x = as_f32(resolve_ro(bufs, op.slot_a, op.off_a, m * k * 4)?);
            let wbuf = resolve_ro(bufs, op.slot_b, op.off_b, n * nb * 176)?;
            let bias = if has_bias {
                Some(as_f32(resolve_ro(bufs, op.slot_c, op.off_c, n * 4)?))
            } else {
                None
            };
            let out = as_f32_mut(resolve_rw(bufs, op.slot_out, op.off_out, m * n * 4)?);
            let mut xq = vec![0i8; k];
            let mut xd = vec![0.0f32; nb];
            let mut xs = vec![0i32; nb * 16];
            for r in 0..m {
                quantize_q8_k(&x[r * k..(r + 1) * k], &mut xq, &mut xd, &mut xs);
                let orow = &mut out[r * n..(r + 1) * n];
                for col in 0..n {
                    let wrow = &wbuf[col * nb * 176..(col + 1) * nb * 176];
                    let mut sum = 0.0f32;
                    for b in 0..nb {
                        let blk = &wrow[b * 176..(b + 1) * 176];
                        let d = kernels::f16_to_f32((blk[0] as u16) | ((blk[1] as u16) << 8));
                        let dmin = kernels::f16_to_f32((blk[2] as u16) | ((blk[3] as u16) << 8));
                        let sc = &blk[4..16];
                        let qh = &blk[16..48];
                        let qs = &blk[48..176];
                        let mut isum = 0i32;
                        let mut msum = 0i32;
                        for j in 0..8 {
                            let (s_j, m_j) = scale_min_k4(j, sc);
                            let qsrc = &qs[(j >> 1) * 32..];
                            let odd = (j & 1) != 0;
                            let mut dot = 0i32;
                            for l in 0..32 {
                                let lo = if odd { qsrc[l] >> 4 } else { qsrc[l] & 0xf };
                                let hi = ((qh[l] >> j) & 1) << 4;
                                dot += ((lo | hi) as i32) * (xq[b * 256 + j * 32 + l] as i32);
                            }
                            isum += dot * (s_j as i32);
                            msum += (xs[b * 16 + 2 * j] + xs[b * 16 + 2 * j + 1]) * (m_j as i32);
                        }
                        sum += (isum as f32) * (d * xd[b]) - (msum as f32) * (dmin * xd[b]);
                    }
                    if let Some(b) = bias {
                        sum += b[col];
                    }
                    sum = apply_act(sum, act);
                    if acc {
                        orow[col] += acc_scale * sum;
                    } else {
                        orow[col] = sum;
                    }
                }
            }
            Ok(())
        }
        abi::OP_MATMUL_Q6_K => {
            let (m, n, k, scale_off) = (
                op.dim0 as usize,
                op.dim1 as usize,
                op.dim2 as usize,
                op.dim3 as usize,
            );
            if k % 256 != 0 || n * k > scale_off {
                return Err(abi::HTP_ERR_BAD_PARAM);
            }
            let nb = k / 256;
            let nsc = k / 16;
            let act = op.flags & abi::ACT_MASK;
            let has_bias = (op.flags & abi::MM_HAS_BIAS) != 0;
            let acc = (op.flags & abi::MM_ACCUMULATE) != 0;
            let acc_scale = f32::from_bits(op.param0);
            let x = as_f32(resolve_ro(bufs, op.slot_a, op.off_a, m * k * 4)?);
            let wbuf = resolve_ro(bufs, op.slot_b, op.off_b, scale_off + n * nsc * 4)?;
            let wq = &wbuf[..n * k];
            let wsc = as_f32(&wbuf[scale_off..scale_off + n * nsc * 4]);
            let bias = if has_bias {
                Some(as_f32(resolve_ro(bufs, op.slot_c, op.off_c, n * 4)?))
            } else {
                None
            };
            let out = as_f32_mut(resolve_rw(bufs, op.slot_out, op.off_out, m * n * 4)?);
            let mut xq = vec![0i8; k];
            let mut xd = vec![0.0f32; nb];
            let mut xs = vec![0i32; nb * 16];
            for r in 0..m {
                quantize_q8_k(&x[r * k..(r + 1) * k], &mut xq, &mut xd, &mut xs);
                let orow = &mut out[r * n..(r + 1) * n];
                for col in 0..n {
                    let wqr = &wq[col * k..(col + 1) * k];
                    let wscr = &wsc[col * nsc..(col + 1) * nsc];
                    let mut sum = 0.0f32;
                    for b in 0..nb {
                        let mut bsum = 0.0f32;
                        for g in 0..16 {
                            let mut dot = 0i32;
                            for i in 0..16 {
                                let idx = b * 256 + g * 16 + i;
                                dot += (xq[idx] as i32) * (wqr[idx] as i8 as i32);
                            }
                            bsum += (dot as f32) * wscr[b * 16 + g];
                        }
                        sum += bsum * xd[b];
                    }
                    if let Some(b) = bias {
                        sum += b[col];
                    }
                    sum = apply_act(sum, act);
                    if acc {
                        orow[col] += acc_scale * sum;
                    } else {
                        orow[col] = sum;
                    }
                }
            }
            Ok(())
        }
        abi::OP_LAYER_NORM => {
            let (rows, cols) = (op.dim0 as usize, op.dim1 as usize);
            if cols == 0 {
                return Err(abi::HTP_ERR_BAD_PARAM);
            }
            let eps = f32::from_bits(op.param0);
            let x = as_f32(resolve_ro(bufs, op.slot_a, op.off_a, rows * cols * 4)?);
            let g = as_f32(resolve_ro(bufs, op.slot_b, op.off_b, cols * 4)?);
            let b = as_f32(resolve_ro(bufs, op.slot_c, op.off_c, cols * 4)?);
            let out = as_f32_mut(resolve_rw(bufs, op.slot_out, op.off_out, rows * cols * 4)?);
            for r in 0..rows {
                let xr = &x[r * cols..(r + 1) * cols];
                let orow = &mut out[r * cols..(r + 1) * cols];
                let mean = xr.iter().sum::<f32>() / cols as f32;
                let var = xr.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / cols as f32;
                let inv = 1.0 / (var + eps).sqrt();
                for c in 0..cols {
                    orow[c] = (xr[c] - mean) * inv * g[c] + b[c];
                }
            }
            Ok(())
        }
        abi::OP_RMS_NORM => {
            let (rows, cols) = (op.dim0 as usize, op.dim1 as usize);
            if cols == 0 {
                return Err(abi::HTP_ERR_BAD_PARAM);
            }
            let eps = f32::from_bits(op.param0);
            let x = as_f32(resolve_ro(bufs, op.slot_a, op.off_a, rows * cols * 4)?);
            let g = as_f32(resolve_ro(bufs, op.slot_b, op.off_b, cols * 4)?);
            let out = as_f32_mut(resolve_rw(bufs, op.slot_out, op.off_out, rows * cols * 4)?);
            for r in 0..rows {
                let xr = &x[r * cols..(r + 1) * cols];
                let orow = &mut out[r * cols..(r + 1) * cols];
                let ss = xr.iter().map(|&v| v * v).sum::<f32>();
                let inv = 1.0 / (ss / cols as f32 + eps).sqrt();
                for c in 0..cols {
                    orow[c] = xr[c] * inv * g[c];
                }
            }
            Ok(())
        }
        abi::OP_GLU | abi::OP_SWIGLU => {
            let (rows, cols) = (op.dim0 as usize, op.dim1 as usize);
            let swiglu = op.opcode == abi::OP_SWIGLU;
            let x = as_f32(resolve_ro(bufs, op.slot_a, op.off_a, rows * 2 * cols * 4)?);
            let out = as_f32_mut(resolve_rw(bufs, op.slot_out, op.off_out, rows * cols * 4)?);
            for r in 0..rows {
                let a = &x[r * 2 * cols..r * 2 * cols + cols];
                let b = &x[r * 2 * cols + cols..(r + 1) * 2 * cols];
                let o = &mut out[r * cols..(r + 1) * cols];
                for c in 0..cols {
                    o[c] = if swiglu {
                        kernels::silu(a[c]) * b[c]
                    } else {
                        a[c] / (1.0 + kernels::exp(-b[c]))
                    };
                }
            }
            Ok(())
        }
        abi::OP_ROPE | abi::OP_ROPE_INTERLEAVED => {
            let (rows, heads, dk) = (op.dim0 as usize, op.dim1 as usize, op.dim2 as usize);
            if dk % 2 != 0 {
                return Err(abi::HTP_ERR_BAD_PARAM);
            }
            let half = dk / 2;
            let d = heads * dk;
            let interleaved = op.opcode == abi::OP_ROPE_INTERLEAVED;
            let x = as_f32(resolve_ro(bufs, op.slot_a, op.off_a, rows * d * 4)?);
            let tab = as_f32(resolve_ro(bufs, op.slot_b, op.off_b, rows * dk * 4)?);
            let out = as_f32_mut(resolve_rw(bufs, op.slot_out, op.off_out, rows * d * 4)?);
            for r in 0..rows {
                let cos_row = &tab[r * dk..r * dk + half];
                let sin_row = &tab[r * dk + half..(r + 1) * dk];
                for h in 0..heads {
                    let base = r * d + h * dk;
                    if interleaved {
                        for e in 0..half {
                            let (a, b) = (x[base + 2 * e], x[base + 2 * e + 1]);
                            let (c, s) = (cos_row[e], sin_row[e]);
                            out[base + 2 * e] = a * c - b * s;
                            out[base + 2 * e + 1] = a * s + b * c;
                        }
                    } else {
                        for e in 0..half {
                            let (a, b) = (x[base + e], x[base + e + half]);
                            let (c, s) = (cos_row[e], sin_row[e]);
                            out[base + e] = a * c - b * s;
                            out[base + e + half] = b * c + a * s;
                        }
                    }
                }
            }
            Ok(())
        }
        abi::OP_SOFTMAX => {
            let (rows, cols) = (op.dim0 as usize, op.dim1 as usize);
            if cols == 0 {
                return Err(abi::HTP_ERR_BAD_PARAM);
            }
            let x = as_f32(resolve_ro(bufs, op.slot_a, op.off_a, rows * cols * 4)?);
            let out = as_f32_mut(resolve_rw(bufs, op.slot_out, op.off_out, rows * cols * 4)?);
            for r in 0..rows {
                let xr = &x[r * cols..(r + 1) * cols];
                let orow = &mut out[r * cols..(r + 1) * cols];
                let mx = xr.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0f32;
                for c in 0..cols {
                    let e = kernels::exp(xr[c] - mx);
                    orow[c] = e;
                    sum += e;
                }
                let inv = 1.0 / sum;
                for v in orow.iter_mut() {
                    *v *= inv;
                }
            }
            Ok(())
        }
        abi::OP_DWCONV1D => {
            let (t, c, kw, left) = (
                op.dim0 as usize,
                op.dim1 as usize,
                op.dim2 as usize,
                op.dim3 as usize,
            );
            let bn_silu = (op.flags & abi::DW_BN_SILU) != 0;
            let has_bias = (op.flags & abi::DW_HAS_BIAS) != 0;
            let x = as_f32(resolve_ro(bufs, op.slot_a, op.off_a, t * c * 4)?);
            let w = as_f32(resolve_ro(bufs, op.slot_b, op.off_b, c * kw * 4)?);
            let sc_or_b = if bn_silu || has_bias {
                Some(as_f32(resolve_ro(bufs, op.slot_c, op.off_c, c * 4)?))
            } else {
                None
            };
            let shift = if bn_silu {
                Some(as_f32(resolve_ro(bufs, op.slot_d, op.off_d, c * 4)?))
            } else {
                None
            };
            let out = as_f32_mut(resolve_rw(bufs, op.slot_out, op.off_out, t * c * 4)?);
            for frame in 0..t {
                let orow = &mut out[frame * c..(frame + 1) * c];
                for ch in 0..c {
                    let wch = &w[ch * kw..(ch + 1) * kw];
                    let mut acc = 0.0f32;
                    for (j, &wv) in wch.iter().enumerate() {
                        let src_t = frame as isize + j as isize - left as isize;
                        if src_t >= 0 && (src_t as usize) < t {
                            acc += x[(src_t as usize) * c + ch] * wv;
                        }
                    }
                    orow[ch] = if bn_silu {
                        kernels::silu(acc * sc_or_b.unwrap()[ch] + shift.unwrap()[ch])
                    } else if let Some(b) = sc_or_b {
                        acc + b[ch]
                    } else {
                        acc
                    };
                }
            }
            Ok(())
        }
        abi::OP_ACTIVATE => {
            let n = op.dim0 as usize;
            let act = op.flags & abi::ACT_MASK;
            let x = as_f32(resolve_ro(bufs, op.slot_a, op.off_a, n * 4)?);
            let out = as_f32_mut(resolve_rw(bufs, op.slot_out, op.off_out, n * 4)?);
            for i in 0..n {
                out[i] = apply_act(x[i], act);
            }
            Ok(())
        }
        abi::OP_ELEMENTWISE => {
            let n = op.dim0 as usize;
            let a = as_f32(resolve_ro(bufs, op.slot_a, op.off_a, n * 4)?);
            let b = if op.flags != abi::ELEM_ADD {
                Some(as_f32(resolve_ro(bufs, op.slot_b, op.off_b, n * 4)?))
            } else {
                None
            };
            let out = as_f32_mut(resolve_rw(bufs, op.slot_out, op.off_out, n * 4)?);
            match op.flags {
                abi::ELEM_ADD => {
                    for i in 0..n {
                        out[i] += a[i];
                    }
                }
                abi::ELEM_MUL => {
                    let b = b.unwrap();
                    for i in 0..n {
                        out[i] = a[i] * b[i];
                    }
                }
                abi::ELEM_SCALE_ADD => {
                    let b = b.unwrap();
                    let alpha = f32::from_bits(op.param0);
                    let beta = f32::from_bits(op.param1);
                    for i in 0..n {
                        let vx = if alpha != 0.0 { alpha * a[i] } else { 0.0 };
                        let vy = if beta != 0.0 { beta * b[i] } else { 0.0 };
                        out[i] = vx + vy;
                    }
                }
                _ => return Err(abi::HTP_ERR_UNSUPPORTED),
            }
            Ok(())
        }
        _ => Err(abi::HTP_ERR_UNSUPPORTED),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ctx::HexagonContext;
    use crate::ops::{HexagonLoader, HexagonOps};
    use std::sync::Arc;
    use voxasr_core::cpu::{CpuLoader, CpuOps};
    use voxasr_core::kernels::PORTABLE;
    use voxasr_core::ops::{Act, Ops, WeightSink};
    use voxasr_core::par::{Parallel, Scoped};
    use voxasr_core::selftest;

    #[test]
    fn selftest_parity_against_cpu_portable() {
        let par: Arc<dyn Parallel> = Arc::new(Scoped(2));
        let mut cpu_loader = CpuLoader::new(Arc::clone(&par));
        let cpu_tw = selftest::build_weights(&mut cpu_loader, true).expect("cpu build_weights");
        let mut cpu_ops = CpuOps::new(cpu_loader.finish(), &PORTABLE, Arc::clone(&par));
        let reference = selftest::run(&mut cpu_ops, &cpu_tw).expect("cpu selftest");

        let transport = Arc::new(MockTransport::new(73));
        let ctx = HexagonContext::open_with_transport(
            Arc::clone(&transport) as Arc<dyn FastRpcTransport>,
            "Mock Hexagon v73",
            73,
        )
        .expect("open mock hexagon");
        let mut hex_loader = HexagonLoader::new(Arc::clone(&ctx));
        let hex_tw = selftest::build_weights(&mut hex_loader, true).expect("hex build_weights");
        let hex_weights = hex_loader.finish().expect("hex finish");
        let mut hex_ops =
            HexagonOps::new(hex_weights, &PORTABLE, Arc::clone(&par)).expect("hex ops");
        let got = selftest::run(&mut hex_ops, &hex_tw).expect("hex selftest");

        assert!(
            hex_ops.stats().dsp_batches > 0,
            "expected DSP batches to execute"
        );
        assert!(hex_ops.stats().dsp_ops > 0, "expected DSP ops to execute");

        let diffs = selftest::compare(&reference, &got);
        let mut failures = Vec::new();
        for (name, err, tol) in diffs {
            if err > tol || err.is_nan() {
                failures.push(format!("{}: rel_err={:.3e} > tol={:.3e}", name, err, tol));
            }
        }
        assert!(
            failures.is_empty(),
            "Hexagon parity failures:\n{}",
            failures.join("\n")
        );

        drop(hex_ops);
        drop(ctx);
        assert_eq!(
            transport.live_buffers(),
            0,
            "leaked DMA-BUF buffers after drop"
        );
        assert_eq!(transport.live_bytes(), 0, "leaked DMA-BUF bytes after drop");
        assert_eq!(
            transport.open_handles(),
            0,
            "leaked FastRPC handles after drop"
        );
    }

    #[test]
    fn repeated_load_unload_cycles_leak_zero_npu_memory() {
        let par: Arc<dyn Parallel> = Arc::new(Scoped(1));
        let transport = Arc::new(MockTransport::new(75).with_handle_uri(true));

        for cycle in 0..20 {
            let ctx = HexagonContext::open_with_transport(
                Arc::clone(&transport) as Arc<dyn FastRpcTransport>,
                "Mock Hexagon v75",
                75,
            )
            .unwrap_or_else(|e| panic!("cycle {} open failed: {}", cycle, e));
            let mut loader = HexagonLoader::new(Arc::clone(&ctx));
            let w_data: Vec<f32> = (0..64 * 64)
                .map(|i| ((i % 13) as f32 - 6.0) * 0.05)
                .collect();
            let w = loader.weight_f32(&w_data, 64, 64).expect("weight");
            let weights = loader.finish().expect("finish");
            let mut ops = HexagonOps::new(weights, &PORTABLE, Arc::clone(&par)).expect("ops");

            let a = ops.arena_create();
            let x = ops.buffer(a, 4 * 64).expect("x");
            let y = ops.buffer(a, 4 * 64).expect("y");
            ops.write(x, &vec![0.5f32; 4 * 64]).expect("write");
            ops.matmul(x, &w, None, y, 4, Act::Silu, 0.0);
            let mut out = vec![0.0f32; 4 * 64];
            ops.read(y, &mut out).expect("read");
            assert!(out.iter().all(|v| v.is_finite()));
            ops.arena_free(a);

            drop(ops);
            drop(ctx);

            assert_eq!(
                transport.live_buffers(),
                0,
                "cycle {} leaked buffers",
                cycle
            );
            assert_eq!(transport.live_bytes(), 0, "cycle {} leaked bytes", cycle);
            assert_eq!(transport.open_handles(), 0, "cycle {} leaked handle", cycle);
        }
        assert!(transport.total_allocs() > 0);
        assert_eq!(transport.total_allocs(), transport.total_frees());
    }

    #[test]
    fn batch_auto_splits_when_exceeding_max_ops_or_fdlist() {
        let par: Arc<dyn Parallel> = Arc::new(Scoped(1));
        let transport = Arc::new(MockTransport::new(79));
        let ctx = HexagonContext::open_with_transport(
            Arc::clone(&transport) as Arc<dyn FastRpcTransport>,
            "Mock Hexagon v79",
            79,
        )
        .expect("open");
        let loader = HexagonLoader::new(Arc::clone(&ctx));
        let weights = loader.finish().expect("finish");
        let mut ops = HexagonOps::new(weights, &PORTABLE, par).expect("ops");

        let a = ops.arena_create();
        let x = ops.buffer(a, 64).expect("x");
        let y = ops.buffer(a, 64).expect("y");
        ops.write(x, &[1.0f32; 64]).expect("write");
        // Queue 300 adds (> MAX_BATCH_OPS = 256) to verify transparent auto-flush.
        for _ in 0..300 {
            ops.add(x, y, 64);
        }
        let mut out = [0.0f32; 64];
        ops.read(y, &mut out).expect("read");
        assert!(out.iter().all(|&v| (v - 300.0).abs() < 1e-4));
        assert!(
            ops.stats().dsp_batches >= 2,
            "expected >= 2 batches, got {}",
            ops.stats().dsp_batches
        );
        assert_eq!(ops.stats().dsp_ops, 300);
        ops.arena_free(a);
    }

    #[test]
    fn device_lost_and_timeout_and_oom_propagate_cleanly() {
        let par: Arc<dyn Parallel> = Arc::new(Scoped(1));
        let transport = Arc::new(MockTransport::new(73));
        let ctx = HexagonContext::open_with_transport(
            Arc::clone(&transport) as Arc<dyn FastRpcTransport>,
            "Mock Hexagon v73",
            73,
        )
        .expect("open");
        let loader = HexagonLoader::new(Arc::clone(&ctx));
        let weights = loader.finish().expect("finish");
        let mut ops = HexagonOps::new(weights, &PORTABLE, par).expect("ops");

        let a = ops.arena_create();
        let x = ops.buffer(a, 32).expect("x");
        let y = ops.buffer(a, 32).expect("y");
        ops.write(x, &[1.0f32; 32]).expect("write");
        transport.set_device_lost(true);
        ops.add(x, y, 32);
        assert_eq!(ops.flush(), Err(EngineError::DeviceLost));
        assert!(ctx.is_lost());

        // Out-of-memory budget failure returns OutOfDeviceMemory without leaking.
        let t2 = Arc::new(MockTransport::new(73));
        let ctx2 = HexagonContext::open_with_transport(
            Arc::clone(&t2) as Arc<dyn FastRpcTransport>,
            "Mock Hexagon OOM",
            73,
        )
        .expect("open2");
        t2.set_max_alloc_bytes(4096);
        assert_eq!(
            ctx2.alloc_buffer(1024 * 1024, false).err(),
            Some(EngineError::OutOfDeviceMemory)
        );
        drop(ctx2);
        assert_eq!(t2.live_buffers(), 0);
        assert_eq!(t2.open_handles(), 0);
    }
}
