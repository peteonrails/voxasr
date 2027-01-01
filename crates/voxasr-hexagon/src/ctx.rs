//! Hexagon cDSP context and RAII DMA-BUF / FastRPC shared buffer lifecycle.
//!
//! [`HexagonContext`] owns an open FastRPC handle to the cDSP skeleton and
//! tracks device-loss state, 32-bit IOVA memory budget, and optional test fault
//! injection (`VOXASR_FAULT`).
//!
//! Every [`HexagonBuffer`] holds an `Arc<HexagonContext>`, so Rust's drop order
//! guarantees that every weight chunk and activation slab is unmapped and freed
//! before `HexagonContext::drop` closes the FastRPC session handle.

use crate::abi::{self, HtpBatchHeader, HtpBatchRsp, HtpOp, HtpPingReq, HtpPingRsp};
use crate::fastrpc::{
    remote_scalars_makex, FastRpcTransport, InvokeBuf, SessionHandle, TransportBuf,
};
use crate::HexagonDevice;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use voxasr_core::ops::EngineError;

/// Default 32-bit IOVA budget ceiling (3072 MiB) to stay safely inside the
/// 4 GiB FastRPC IOVA window on Snapdragon X / SM8550 cDSPs.
const DEFAULT_MAX_IOVA_MB: usize = 3072;

/// Parsed fault-injection trigger (`VOXASR_FAULT=device_lost@N` or `timeout@N`).
#[derive(Clone, Copy, Debug)]
enum FaultKind {
    DeviceLost(usize),
    Timeout(usize),
}

fn parse_fault_env() -> Option<FaultKind> {
    let val = std::env::var("VOXASR_FAULT").ok()?;
    let (kind, count) = val.split_once('@')?;
    let n: usize = count.parse().ok()?;
    match kind {
        "device_lost" => Some(FaultKind::DeviceLost(n)),
        "timeout" => Some(FaultKind::Timeout(n)),
        _ => None,
    }
}

/// Capabilities confirmed by the live DSP `PING` handshake.
#[derive(Clone, Debug)]
pub struct DspHandshake {
    pub dsp_arch: u32,
    pub hvx_units: u32,
    pub hvx_width_bytes: u32,
    pub max_batch_ops: usize,
    pub supported_ops_mask: u64,
    pub skel_path: Option<PathBuf>,
}

/// Active connection to the Qualcomm Hexagon cDSP FastRPC skeleton.
pub struct HexagonContext {
    transport: Arc<dyn FastRpcTransport>,
    session: SessionHandle,
    handshake: DspHandshake,
    device_name: String,
    lost: AtomicBool,
    iova_budget_bytes: usize,
    allocated_bytes: AtomicUsize,
    submissions: AtomicUsize,
    fault: Option<FaultKind>,
}

impl HexagonContext {
    /// Open a live cDSP session on `desc` using `dlopen("libcdsprpc.so")`.
    pub fn open(desc: &HexagonDevice) -> Result<Arc<Self>, EngineError> {
        #[cfg(target_os = "linux")]
        {
            let transport = Arc::new(crate::fastrpc::LiveFastRpcTransport::load()?);
            let arch_hint = desc.caps.dsp_arch.unwrap_or(73);
            Self::open_with_transport(transport, &desc.name, arch_hint)
        }
        #[cfg(not(target_os = "linux"))]
        {
            let _ = desc;
            Err(EngineError::Unsupported(String::from(
                "Hexagon FastRPC is only supported on Linux",
            )))
        }
    }

    /// Open a context over any [`FastRpcTransport`] (live or mock).
    pub fn open_with_transport(
        transport: Arc<dyn FastRpcTransport>,
        device_name: &str,
        skel_arch_hint: u32,
    ) -> Result<Arc<Self>, EngineError> {
        let session = transport.open_session(skel_arch_hint)?;
        let max_mb = std::env::var("VOXASR_HEXAGON_MAX_MB")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&v| v > 0)
            .unwrap_or(DEFAULT_MAX_IOVA_MB);

        let handshake = match Self::run_ping(transport.as_ref(), &session) {
            Ok(h) => h,
            Err(e) => {
                transport.close_session(session.handle);
                return Err(e);
            }
        };

        Ok(Arc::new(Self {
            transport,
            session,
            handshake,
            device_name: device_name.to_string(),
            lost: AtomicBool::new(false),
            iova_budget_bytes: max_mb.saturating_mul(1024 * 1024),
            allocated_bytes: AtomicUsize::new(0),
            submissions: AtomicUsize::new(0),
            fault: parse_fault_env(),
        }))
    }

    fn run_ping(
        transport: &dyn FastRpcTransport,
        session: &SessionHandle,
    ) -> Result<DspHandshake, EngineError> {
        let req = HtpPingReq {
            magic: abi::MAGIC,
            abi_version: abi::ABI_VERSION,
        };
        let mut req_buf = transport.alloc_buffer(std::mem::size_of::<HtpPingReq>(), false)?;
        let mut rsp_buf = match transport.alloc_buffer(std::mem::size_of::<HtpPingRsp>(), false) {
            Ok(b) => b,
            Err(e) => {
                transport.free_buffer(req_buf);
                return Err(e);
            }
        };
        req_buf.as_mut_slice()[..8].copy_from_slice(&req.to_le_bytes());
        rsp_buf.as_mut_slice()[..32].fill(0);

        let method = if session.uses_handle_uri {
            abi::HANDLE_METHOD_PING
        } else {
            abi::METHOD_PING
        };
        let sc = remote_scalars_makex(0, method, 1, 1, 0, 0);
        let mut args = [
            InvokeBuf {
                ptr: req_buf.ptr,
                len: 8,
            },
            InvokeBuf {
                ptr: rsp_buf.ptr,
                len: 32,
            },
        ];
        let invoke_res = transport.invoke(session.handle, sc, &mut args);
        let rsp_opt = HtpPingRsp::from_le_bytes(&rsp_buf.as_slice()[..32]);

        transport.free_buffer(rsp_buf);
        transport.free_buffer(req_buf);

        invoke_res?;
        let rsp = rsp_opt
            .ok_or_else(|| EngineError::Failed(String::from("Hexagon PING short response")))?;
        if rsp.magic != abi::MAGIC {
            return Err(EngineError::Failed(format!(
                "Hexagon PING bad magic 0x{:08x}",
                rsp.magic
            )));
        }
        if rsp.abi_version != abi::ABI_VERSION {
            return Err(EngineError::Failed(format!(
                "Hexagon DSP skeleton ABI mismatch: got {}, expected {}",
                rsp.abi_version,
                abi::ABI_VERSION
            )));
        }
        if rsp.hvx_width_bytes != 128 {
            return Err(EngineError::Failed(format!(
                "Hexagon DSP reported unexpected HVX width {} bytes",
                rsp.hvx_width_bytes
            )));
        }

        Ok(DspHandshake {
            dsp_arch: if rsp.dsp_arch != 0 {
                rsp.dsp_arch
            } else {
                session.dsp_arch
            },
            hvx_units: rsp.hvx_units.max(1),
            hvx_width_bytes: rsp.hvx_width_bytes,
            max_batch_ops: (rsp.max_batch_ops as usize).clamp(1, abi::MAX_BATCH_OPS),
            supported_ops_mask: rsp.supported_ops_mask,
            skel_path: session.skel_path.clone(),
        })
    }

    pub fn device_name(&self) -> &str {
        &self.device_name
    }

    pub fn transport(&self) -> &Arc<dyn FastRpcTransport> {
        &self.transport
    }

    pub fn handshake(&self) -> &DspHandshake {
        &self.handshake
    }

    pub fn is_lost(&self) -> bool {
        self.lost.load(Ordering::Acquire)
    }

    pub fn mark_lost(&self) {
        self.lost.store(true, Ordering::Release);
    }

    pub fn allocated_bytes(&self) -> usize {
        self.allocated_bytes.load(Ordering::Relaxed)
    }

    pub fn iova_budget_bytes(&self) -> usize {
        self.iova_budget_bytes
    }

    /// Allocate a zero-initialized DMA-BUF / FastRPC shared buffer governed by
    /// this context's 32-bit IOVA budget.
    pub fn alloc_buffer(
        self: &Arc<Self>,
        len: usize,
        persistent: bool,
    ) -> Result<HexagonBuffer, EngineError> {
        if self.is_lost() {
            return Err(EngineError::DeviceLost);
        }
        let charge = len.max(abi::HVX_ALIGN);
        let prev = self.allocated_bytes.fetch_add(charge, Ordering::Relaxed);
        if prev.saturating_add(charge) > self.iova_budget_bytes {
            self.allocated_bytes.fetch_sub(charge, Ordering::Relaxed);
            return Err(EngineError::OutOfDeviceMemory);
        }
        let mut buf = match self.transport.alloc_buffer(len, persistent) {
            Ok(b) => b,
            Err(e) => {
                self.allocated_bytes.fetch_sub(charge, Ordering::Relaxed);
                return Err(e);
            }
        };
        buf.as_mut_slice().fill(0);
        Ok(HexagonBuffer {
            ctx: Arc::clone(self),
            buf: Some(buf),
            charged_bytes: charge,
        })
    }

    /// Submit a batch of HVX ops over FastRPC using pre-allocated command and
    /// response buffers plus the active RO (weight) and RW (activation) buffers.
    pub fn exec_batch(
        &self,
        cmd_buf: &mut HexagonBuffer,
        rsp_buf: &mut HexagonBuffer,
        ops: &[HtpOp],
        ro_bufs: &[InvokeBuf],
        rw_bufs: &[InvokeBuf],
    ) -> Result<HtpBatchRsp, EngineError> {
        if self.is_lost() {
            return Err(EngineError::DeviceLost);
        }
        if ops.is_empty() {
            return Ok(HtpBatchRsp {
                status: abi::HTP_OK,
                failed_op: 0,
                ops_executed: 0,
                hvx_locked: 0,
            });
        }
        let sub_idx = self.submissions.fetch_add(1, Ordering::Relaxed) + 1;
        if let Some(fault) = self.fault {
            match fault {
                FaultKind::DeviceLost(at) if sub_idx >= at => {
                    self.mark_lost();
                    return Err(EngineError::DeviceLost);
                }
                FaultKind::Timeout(at) if sub_idx >= at => {
                    self.mark_lost();
                    return Err(EngineError::Timeout);
                }
                _ => {}
            }
        }
        if ops.len() > self.handshake.max_batch_ops {
            return Err(EngineError::Failed(format!(
                "Hexagon batch size {} exceeds max {}",
                ops.len(),
                self.handshake.max_batch_ops
            )));
        }

        let cmd_bytes = std::mem::size_of::<HtpBatchHeader>() + std::mem::size_of_val(ops);
        if cmd_buf.len() < cmd_bytes || rsp_buf.len() < std::mem::size_of::<HtpBatchRsp>() {
            return Err(EngineError::Failed(String::from(
                "Hexagon command/response buffer too small",
            )));
        }

        let hdr = HtpBatchHeader {
            magic: abi::MAGIC,
            abi_version: abi::ABI_VERSION,
            n_ops: ops.len() as u32,
            flags: abi::BATCH_LOCK_HVX,
        };
        let cmd_slice = cmd_buf.as_mut_slice();
        cmd_slice[..16].copy_from_slice(&hdr.to_le_bytes());
        for (i, op) in ops.iter().enumerate() {
            let off = 16 + i * 64;
            cmd_slice[off..off + 64].copy_from_slice(&op.to_le_bytes());
        }
        rsp_buf.as_mut_slice()[..16].fill(0);

        let n_in = 1 + ro_bufs.len() + rw_bufs.len();
        let n_out = 1 + rw_bufs.len();
        let mut args = Vec::with_capacity(n_in + n_out);
        // FastRPC inputs: [cmd, ro..., rw...]
        args.push(InvokeBuf {
            ptr: cmd_buf.as_mut_ptr(),
            len: cmd_bytes,
        });
        args.extend_from_slice(ro_bufs);
        args.extend_from_slice(rw_bufs);
        // FastRPC outputs: [rsp, rw...] (passing rw in both in and out handles cache flush+invalidate)
        args.push(InvokeBuf {
            ptr: rsp_buf.as_mut_ptr(),
            len: 16,
        });
        args.extend_from_slice(rw_bufs);

        let method = if self.session.uses_handle_uri {
            abi::HANDLE_METHOD_EXEC_BATCH
        } else {
            abi::METHOD_EXEC_BATCH
        };
        let sc = remote_scalars_makex(0, method, n_in as u32, n_out as u32, 0, 0);
        let res = self.transport.invoke(self.session.handle, sc, &mut args);
        let rsp = HtpBatchRsp::from_le_bytes(&rsp_buf.as_slice()[..16]).unwrap_or(HtpBatchRsp {
            status: abi::HTP_ERR_BAD_PARAM,
            failed_op: 0,
            ops_executed: 0,
            hvx_locked: 0,
        });

        match res {
            Ok(()) if rsp.status == abi::HTP_OK => Ok(rsp),
            Err(EngineError::DeviceLost) => {
                self.mark_lost();
                Err(EngineError::DeviceLost)
            }
            Err(EngineError::Timeout) => {
                self.mark_lost();
                Err(EngineError::Timeout)
            }
            Err(e) => Err(e),
            Ok(()) => Err(EngineError::Failed(format!(
                "Hexagon DSP batch failed at op {} (status={})",
                rsp.failed_op, rsp.status
            ))),
        }
    }
}

impl Drop for HexagonContext {
    fn drop(&mut self) {
        self.transport.close_session(self.session.handle);
    }
}

/// RAII handle to a CPU-accessible FastRPC / DMA-BUF shared buffer.
pub struct HexagonBuffer {
    ctx: Arc<HexagonContext>,
    buf: Option<TransportBuf>,
    charged_bytes: usize,
}

impl HexagonBuffer {
    #[inline]
    pub fn len(&self) -> usize {
        self.buf.as_ref().map_or(0, |b| b.len)
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    #[inline]
    pub fn as_ptr(&self) -> *const u8 {
        self.buf.as_ref().map_or(std::ptr::null(), |b| b.ptr)
    }

    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut u8 {
        self.buf.as_mut().map_or(std::ptr::null_mut(), |b| b.ptr)
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        self.buf.as_ref().map_or(&[], |b| b.as_slice())
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        self.buf.as_mut().map_or(&mut [], |b| b.as_mut_slice())
    }

    #[inline]
    pub fn as_invoke_buf(&self) -> InvokeBuf {
        match &self.buf {
            Some(b) => InvokeBuf {
                ptr: b.ptr,
                len: b.len,
            },
            None => InvokeBuf {
                ptr: std::ptr::null_mut(),
                len: 0,
            },
        }
    }

    #[inline]
    pub fn as_f32_slice(&self, byte_off: usize, count: usize) -> &[f32] {
        if count == 0 {
            return &[];
        }
        let s = self.as_slice();
        debug_assert!(byte_off % 4 == 0);
        debug_assert!(byte_off + count * 4 <= s.len());
        unsafe { std::slice::from_raw_parts(s.as_ptr().add(byte_off) as *const f32, count) }
    }

    #[inline]
    pub fn as_f32_slice_mut(&mut self, byte_off: usize, count: usize) -> &mut [f32] {
        if count == 0 {
            return &mut [];
        }
        let s = self.as_mut_slice();
        debug_assert!(byte_off % 4 == 0);
        debug_assert!(byte_off + count * 4 <= s.len());
        unsafe { std::slice::from_raw_parts_mut(s.as_mut_ptr().add(byte_off) as *mut f32, count) }
    }
}

impl Drop for HexagonBuffer {
    fn drop(&mut self) {
        if let Some(buf) = self.buf.take() {
            self.ctx.transport.free_buffer(buf);
            self.ctx
                .allocated_bytes
                .fetch_sub(self.charged_bytes, Ordering::Relaxed);
        }
    }
}
