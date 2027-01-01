//! Shared FastRPC wire ABI and Hexagon DSP skeleton management.
//!
//! Layout and constants here mirror `dsp/voxasr_htp_abi.h` byte-for-byte.
//! The prebuilt freestanding HVX shared objects (`dsp/libvoxasr_htp_v{73,75,79}.so`)
//! are embedded into the crate so single-binary distributions work out of the
//! box even when the package manager did not install them into `/usr/lib/voxtype`,
//! while installed copies in `VOXASR_HEXAGON_SKEL_DIR`, `ADSP_LIBRARY_PATH`, or
//! `/usr/lib/voxtype` take precedence when present.

use std::fs;
use std::path::{Path, PathBuf};

pub const MAGIC: u32 = 0x5648_5450; // "VHTP"
pub const ABI_VERSION: u32 = 1;
pub const MAX_BATCH_OPS: usize = 256;
pub const SLOT_NONE: u16 = 0xFFFF;
pub const HVX_ALIGN: usize = 128;

// FastRPC method indices on `voxasr_htp_skel_invoke` (stateless URI).
pub const METHOD_PING: u32 = 0;
pub const METHOD_EXEC_BATCH: u32 = 1;

// FastRPC method indices on `voxasr_htp_skel_handle_invoke` (`_modver=1.0` URI).
pub const HANDLE_METHOD_OPEN: u32 = 0;
pub const HANDLE_METHOD_CLOSE: u32 = 1;
pub const HANDLE_METHOD_PING: u32 = 2;
pub const HANDLE_METHOD_EXEC_BATCH: u32 = 3;

// Status codes returned in `HtpBatchRsp.status` and `skel_invoke`.
pub const HTP_OK: i32 = 0;
pub const HTP_ERR_BAD_PARAM: i32 = -1;
pub const HTP_ERR_ABI: i32 = -2;
pub const HTP_ERR_UNSUPPORTED: i32 = -3;
pub const HTP_ERR_BAD_SLOT: i32 = -4;
pub const HTP_ERR_BOUNDS: i32 = -5;

// Op codes executed natively on Hexagon HVX.
pub const OP_NOP: u16 = 0;
pub const OP_MATMUL_F32: u16 = 1;
pub const OP_MATMUL_F16: u16 = 2;
pub const OP_MATMUL_Q8_0: u16 = 3;
pub const OP_MATMUL_Q4_K: u16 = 4;
pub const OP_MATMUL_Q5_K: u16 = 5;
pub const OP_MATMUL_Q6_K: u16 = 6;
pub const OP_LAYER_NORM: u16 = 7;
pub const OP_RMS_NORM: u16 = 8;
pub const OP_GLU: u16 = 9;
pub const OP_SWIGLU: u16 = 10;
pub const OP_ROPE: u16 = 11;
pub const OP_ROPE_INTERLEAVED: u16 = 12;
pub const OP_SOFTMAX: u16 = 13;
pub const OP_DWCONV1D: u16 = 14;
pub const OP_ACTIVATE: u16 = 15;
pub const OP_ELEMENTWISE: u16 = 16;

// Activation enum stored in `op.flags` bits 0..2.
pub const ACT_NONE: u16 = 0;
pub const ACT_RELU: u16 = 1;
pub const ACT_SILU: u16 = 2;
pub const ACT_SIGMOID: u16 = 3;
pub const ACT_GELU: u16 = 4;
pub const ACT_MASK: u16 = 0x7;

// Matmul flag bits.
pub const MM_HAS_BIAS: u16 = 1 << 3;
pub const MM_ACCUMULATE: u16 = 1 << 4;

// DWConv1d flag bits.
pub const DW_BN_SILU: u16 = 1 << 0;
pub const DW_HAS_BIAS: u16 = 1 << 1;

// Elementwise sub-opcodes (`op.flags`).
pub const ELEM_ADD: u16 = 0;
pub const ELEM_SCALE_ADD: u16 = 1;
pub const ELEM_MUL: u16 = 2;

// Batch header flags.
pub const BATCH_LOCK_HVX: u32 = 1 << 0;

/// Embedded prebuilt Hexagon HVX 128B DSP skeleton shared objects.
pub const SKEL_V73: &[u8] = include_bytes!("../dsp/libvoxasr_htp_v73.so");
pub const SKEL_V75: &[u8] = include_bytes!("../dsp/libvoxasr_htp_v75.so");
pub const SKEL_V79: &[u8] = include_bytes!("../dsp/libvoxasr_htp_v79.so");

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HtpPingReq {
    pub magic: u32,
    pub abi_version: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HtpPingRsp {
    pub magic: u32,
    pub abi_version: u32,
    pub dsp_arch: u32,
    pub hvx_units: u32,
    pub hvx_width_bytes: u32,
    pub max_batch_ops: u32,
    pub supported_ops_mask: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HtpBatchHeader {
    pub magic: u32,
    pub abi_version: u32,
    pub n_ops: u32,
    pub flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HtpBatchRsp {
    pub status: i32,
    pub failed_op: u32,
    pub ops_executed: u32,
    pub hvx_locked: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HtpOp {
    pub opcode: u16,
    pub flags: u16,
    pub slot_a: u16,
    pub slot_b: u16,
    pub slot_c: u16,
    pub slot_d: u16,
    pub slot_out: u16,
    pub reserved0: u16,
    pub off_a: u32,
    pub off_b: u32,
    pub off_c: u32,
    pub off_d: u32,
    pub off_out: u32,
    pub dim0: u32,
    pub dim1: u32,
    pub dim2: u32,
    pub dim3: u32,
    pub param0: u32,
    pub param1: u32,
    pub reserved1: u32,
}

impl Default for HtpOp {
    fn default() -> Self {
        Self {
            opcode: OP_NOP,
            flags: 0,
            slot_a: SLOT_NONE,
            slot_b: SLOT_NONE,
            slot_c: SLOT_NONE,
            slot_d: SLOT_NONE,
            slot_out: SLOT_NONE,
            reserved0: 0,
            off_a: 0,
            off_b: 0,
            off_c: 0,
            off_d: 0,
            off_out: 0,
            dim0: 0,
            dim1: 0,
            dim2: 0,
            dim3: 0,
            param0: 0,
            param1: 0,
            reserved1: 0,
        }
    }
}

const _: () = {
    assert!(std::mem::size_of::<HtpPingReq>() == 8);
    assert!(std::mem::size_of::<HtpPingRsp>() == 32);
    assert!(std::mem::size_of::<HtpBatchHeader>() == 16);
    assert!(std::mem::size_of::<HtpBatchRsp>() == 16);
    assert!(std::mem::size_of::<HtpOp>() == 64);
};

impl HtpPingReq {
    pub fn to_le_bytes(self) -> [u8; 8] {
        let mut out = [0u8; 8];
        out[0..4].copy_from_slice(&self.magic.to_le_bytes());
        out[4..8].copy_from_slice(&self.abi_version.to_le_bytes());
        out
    }

    pub fn from_le_bytes(b: &[u8]) -> Option<Self> {
        if b.len() < 8 {
            return None;
        }
        Some(Self {
            magic: u32::from_le_bytes(b[0..4].try_into().ok()?),
            abi_version: u32::from_le_bytes(b[4..8].try_into().ok()?),
        })
    }
}

impl HtpPingRsp {
    pub fn to_le_bytes(self) -> [u8; 32] {
        let mut out = [0u8; 32];
        out[0..4].copy_from_slice(&self.magic.to_le_bytes());
        out[4..8].copy_from_slice(&self.abi_version.to_le_bytes());
        out[8..12].copy_from_slice(&self.dsp_arch.to_le_bytes());
        out[12..16].copy_from_slice(&self.hvx_units.to_le_bytes());
        out[16..20].copy_from_slice(&self.hvx_width_bytes.to_le_bytes());
        out[20..24].copy_from_slice(&self.max_batch_ops.to_le_bytes());
        out[24..32].copy_from_slice(&self.supported_ops_mask.to_le_bytes());
        out
    }

    pub fn from_le_bytes(b: &[u8]) -> Option<Self> {
        if b.len() < 32 {
            return None;
        }
        Some(Self {
            magic: u32::from_le_bytes(b[0..4].try_into().ok()?),
            abi_version: u32::from_le_bytes(b[4..8].try_into().ok()?),
            dsp_arch: u32::from_le_bytes(b[8..12].try_into().ok()?),
            hvx_units: u32::from_le_bytes(b[12..16].try_into().ok()?),
            hvx_width_bytes: u32::from_le_bytes(b[16..20].try_into().ok()?),
            max_batch_ops: u32::from_le_bytes(b[20..24].try_into().ok()?),
            supported_ops_mask: u64::from_le_bytes(b[24..32].try_into().ok()?),
        })
    }
}

impl HtpBatchHeader {
    pub fn to_le_bytes(self) -> [u8; 16] {
        let mut out = [0u8; 16];
        out[0..4].copy_from_slice(&self.magic.to_le_bytes());
        out[4..8].copy_from_slice(&self.abi_version.to_le_bytes());
        out[8..12].copy_from_slice(&self.n_ops.to_le_bytes());
        out[12..16].copy_from_slice(&self.flags.to_le_bytes());
        out
    }

    pub fn from_le_bytes(b: &[u8]) -> Option<Self> {
        if b.len() < 16 {
            return None;
        }
        Some(Self {
            magic: u32::from_le_bytes(b[0..4].try_into().ok()?),
            abi_version: u32::from_le_bytes(b[4..8].try_into().ok()?),
            n_ops: u32::from_le_bytes(b[8..12].try_into().ok()?),
            flags: u32::from_le_bytes(b[12..16].try_into().ok()?),
        })
    }
}

impl HtpBatchRsp {
    pub fn to_le_bytes(self) -> [u8; 16] {
        let mut out = [0u8; 16];
        out[0..4].copy_from_slice(&self.status.to_le_bytes());
        out[4..8].copy_from_slice(&self.failed_op.to_le_bytes());
        out[8..12].copy_from_slice(&self.ops_executed.to_le_bytes());
        out[12..16].copy_from_slice(&self.hvx_locked.to_le_bytes());
        out
    }

    pub fn from_le_bytes(b: &[u8]) -> Option<Self> {
        if b.len() < 16 {
            return None;
        }
        Some(Self {
            status: i32::from_le_bytes(b[0..4].try_into().ok()?),
            failed_op: u32::from_le_bytes(b[4..8].try_into().ok()?),
            ops_executed: u32::from_le_bytes(b[8..12].try_into().ok()?),
            hvx_locked: u32::from_le_bytes(b[12..16].try_into().ok()?),
        })
    }
}

impl HtpOp {
    pub fn to_le_bytes(self) -> [u8; 64] {
        let mut out = [0u8; 64];
        out[0..2].copy_from_slice(&self.opcode.to_le_bytes());
        out[2..4].copy_from_slice(&self.flags.to_le_bytes());
        out[4..6].copy_from_slice(&self.slot_a.to_le_bytes());
        out[6..8].copy_from_slice(&self.slot_b.to_le_bytes());
        out[8..10].copy_from_slice(&self.slot_c.to_le_bytes());
        out[10..12].copy_from_slice(&self.slot_d.to_le_bytes());
        out[12..14].copy_from_slice(&self.slot_out.to_le_bytes());
        out[14..16].copy_from_slice(&self.reserved0.to_le_bytes());
        out[16..20].copy_from_slice(&self.off_a.to_le_bytes());
        out[20..24].copy_from_slice(&self.off_b.to_le_bytes());
        out[24..28].copy_from_slice(&self.off_c.to_le_bytes());
        out[28..32].copy_from_slice(&self.off_d.to_le_bytes());
        out[32..36].copy_from_slice(&self.off_out.to_le_bytes());
        out[36..40].copy_from_slice(&self.dim0.to_le_bytes());
        out[40..44].copy_from_slice(&self.dim1.to_le_bytes());
        out[44..48].copy_from_slice(&self.dim2.to_le_bytes());
        out[48..52].copy_from_slice(&self.dim3.to_le_bytes());
        out[52..56].copy_from_slice(&self.param0.to_le_bytes());
        out[56..60].copy_from_slice(&self.param1.to_le_bytes());
        out[60..64].copy_from_slice(&self.reserved1.to_le_bytes());
        out
    }

    pub fn from_le_bytes(b: &[u8]) -> Option<Self> {
        if b.len() < 64 {
            return None;
        }
        Some(Self {
            opcode: u16::from_le_bytes(b[0..2].try_into().ok()?),
            flags: u16::from_le_bytes(b[2..4].try_into().ok()?),
            slot_a: u16::from_le_bytes(b[4..6].try_into().ok()?),
            slot_b: u16::from_le_bytes(b[6..8].try_into().ok()?),
            slot_c: u16::from_le_bytes(b[8..10].try_into().ok()?),
            slot_d: u16::from_le_bytes(b[10..12].try_into().ok()?),
            slot_out: u16::from_le_bytes(b[12..14].try_into().ok()?),
            reserved0: u16::from_le_bytes(b[14..16].try_into().ok()?),
            off_a: u32::from_le_bytes(b[16..20].try_into().ok()?),
            off_b: u32::from_le_bytes(b[20..24].try_into().ok()?),
            off_c: u32::from_le_bytes(b[24..28].try_into().ok()?),
            off_d: u32::from_le_bytes(b[28..32].try_into().ok()?),
            off_out: u32::from_le_bytes(b[32..36].try_into().ok()?),
            dim0: u32::from_le_bytes(b[36..40].try_into().ok()?),
            dim1: u32::from_le_bytes(b[40..44].try_into().ok()?),
            dim2: u32::from_le_bytes(b[44..48].try_into().ok()?),
            dim3: u32::from_le_bytes(b[48..52].try_into().ok()?),
            param0: u32::from_le_bytes(b[52..56].try_into().ok()?),
            param1: u32::from_le_bytes(b[56..60].try_into().ok()?),
            reserved1: u32::from_le_bytes(b[60..64].try_into().ok()?),
        })
    }
}

/// Bitmask of all opcodes implemented by the ABI v1 HVX DSP skeleton.
pub const fn supported_ops_bitmask() -> u64 {
    (1u64 << OP_NOP)
        | (1u64 << OP_MATMUL_F32)
        | (1u64 << OP_MATMUL_F16)
        | (1u64 << OP_MATMUL_Q8_0)
        | (1u64 << OP_MATMUL_Q4_K)
        | (1u64 << OP_MATMUL_Q5_K)
        | (1u64 << OP_MATMUL_Q6_K)
        | (1u64 << OP_LAYER_NORM)
        | (1u64 << OP_RMS_NORM)
        | (1u64 << OP_GLU)
        | (1u64 << OP_SWIGLU)
        | (1u64 << OP_ROPE)
        | (1u64 << OP_ROPE_INTERLEAVED)
        | (1u64 << OP_SOFTMAX)
        | (1u64 << OP_DWCONV1D)
        | (1u64 << OP_ACTIVATE)
        | (1u64 << OP_ELEMENTWISE)
}

/// Select the best built-in Hexagon skeleton architecture (`73`, `75`, or `79`)
/// for a detected cDSP architecture number.
pub const fn select_skel_arch(dsp_arch: u32) -> u32 {
    if dsp_arch >= 79 {
        79
    } else if dsp_arch >= 75 {
        75
    } else {
        73
    }
}

/// File name of the Hexagon DSP skeleton for `dsp_arch`.
pub fn skel_filename(dsp_arch: u32) -> String {
    format!("libvoxasr_htp_v{}.so", select_skel_arch(dsp_arch))
}

/// Embedded prebuilt ELF bytes for `dsp_arch`.
pub const fn embedded_skel(dsp_arch: u32) -> &'static [u8] {
    match select_skel_arch(dsp_arch) {
        79 => SKEL_V79,
        75 => SKEL_V75,
        _ => SKEL_V73,
    }
}

/// Infer the expected Hexagon cDSP ISA version from `/sys/devices/soc0/machine`.
pub fn infer_dsp_arch(soc_machine: Option<&str>) -> u32 {
    let Some(m) = soc_machine.map(str::trim).filter(|s| !s.is_empty()) else {
        return 73;
    };
    let upper = m.to_ascii_uppercase();
    if upper.starts_with("X2E")
        || upper.starts_with("X2P")
        || upper.starts_with("SM8750")
        || upper.starts_with("QCS8750")
    {
        return 79;
    }
    if upper.starts_with("SM8650") || upper.starts_with("QCS8650") {
        return 75;
    }
    // Snapdragon X Elite/Plus/X (X1E80100, X1P42100, X1-26-100) and SM8550 use Hexagon v73.
    73
}

/// Validate a compiled Hexagon ELF32 shared object skeleton.
///
/// Checks ELF32 little-endian `ET_DYN` + `EM_QDSP6` (164), architecture flags
/// matching `expected_arch`, presence of exported `voxasr_htp_skel_invoke` and
/// `voxasr_htp_skel_handle_invoke`, and that no non-weak undefined dynamic
/// symbols remain (zero libc/libm/compiler-rt dependencies).
pub fn validate_skel_elf(bytes: &[u8], expected_arch: u32) -> Result<(), String> {
    const ELF_MAGIC: [u8; 4] = [0x7f, b'E', b'L', b'F'];
    const ELFCLASS32: u8 = 1;
    const ELFDATA2LSB: u8 = 1;
    const ET_DYN: u16 = 3;
    const EM_QDSP6: u16 = 164;
    const SHT_NOBITS: u32 = 8;
    const SHT_DYNSYM: u32 = 11;
    const STB_GLOBAL: u8 = 1;
    const STB_WEAK: u8 = 2;
    const STT_FUNC: u8 = 2;

    if bytes.len() < 52 {
        return Err(String::from("Hexagon skel ELF truncated (< 52 bytes)"));
    }
    if bytes[0..4] != ELF_MAGIC {
        return Err(String::from("Hexagon skel is not an ELF file"));
    }
    if bytes[4] != ELFCLASS32 || bytes[5] != ELFDATA2LSB {
        return Err(String::from("Hexagon skel must be ELF32 little-endian"));
    }
    let e_type = u16::from_le_bytes([bytes[16], bytes[17]]);
    let e_machine = u16::from_le_bytes([bytes[18], bytes[19]]);
    let e_shoff = u32::from_le_bytes([bytes[32], bytes[33], bytes[34], bytes[35]]) as usize;
    let e_flags = u32::from_le_bytes([bytes[36], bytes[37], bytes[38], bytes[39]]);
    let e_shentsize = u16::from_le_bytes([bytes[46], bytes[47]]) as usize;
    let e_shnum = u16::from_le_bytes([bytes[48], bytes[49]]) as usize;

    if e_type != ET_DYN {
        return Err(format!(
            "Hexagon skel e_type={} (expected ET_DYN={})",
            e_type, ET_DYN
        ));
    }
    if e_machine != EM_QDSP6 {
        return Err(format!(
            "Hexagon skel e_machine={} (expected EM_QDSP6={})",
            e_machine, EM_QDSP6
        ));
    }
    let expected_arch_norm = select_skel_arch(expected_arch);
    // LLVM/Hexagon ELF e_flags stores EF_HEXAGON_MACH_V* in BCD (0x73, 0x75, 0x79).
    let expected_flags = match expected_arch_norm {
        79 => 0x79,
        75 => 0x75,
        _ => 0x73,
    };
    if (e_flags & 0xff) != expected_flags {
        return Err(format!(
            "Hexagon skel e_flags=0x{:x} does not match expected v{} (0x{:x})",
            e_flags, expected_arch_norm, expected_flags
        ));
    }
    if e_shentsize < 40 || e_shnum == 0 {
        return Err(String::from("Hexagon skel has no section header table"));
    }
    let sh_end = e_shoff
        .checked_add(
            e_shentsize
                .checked_mul(e_shnum)
                .ok_or("section table overflow")?,
        )
        .ok_or("section table overflow")?;
    if sh_end > bytes.len() {
        return Err(String::from(
            "Hexagon skel section header table out of bounds",
        ));
    }

    let read_sh = |idx: usize| -> Result<(u32, usize, usize, usize), String> {
        if idx >= e_shnum {
            return Err(String::from("section index out of range"));
        }
        let off = e_shoff + idx * e_shentsize;
        let sh_type = u32::from_le_bytes(bytes[off + 4..off + 8].try_into().unwrap());
        let sh_offset = u32::from_le_bytes(bytes[off + 16..off + 20].try_into().unwrap()) as usize;
        let sh_size = u32::from_le_bytes(bytes[off + 20..off + 24].try_into().unwrap()) as usize;
        let sh_link = u32::from_le_bytes(bytes[off + 24..off + 28].try_into().unwrap()) as usize;
        if sh_type != SHT_NOBITS
            && sh_offset
                .checked_add(sh_size)
                .is_none_or(|e| e > bytes.len())
        {
            return Err(String::from("section data out of bounds"));
        }
        Ok((sh_type, sh_offset, sh_size, sh_link))
    };

    let mut found_invoke = false;
    let mut found_handle_invoke = false;
    for idx in 0..e_shnum {
        let (sh_type, sym_off, sym_size, str_idx) = read_sh(idx)?;
        if sh_type != SHT_DYNSYM {
            continue;
        }
        let (_, str_off, str_size, _) = read_sh(str_idx)?;
        let strtab = &bytes[str_off..str_off + str_size];
        let count = sym_size / 16;
        for s in 1..count {
            let base = sym_off + s * 16;
            let st_name = u32::from_le_bytes(bytes[base..base + 4].try_into().unwrap()) as usize;
            let st_info = bytes[base + 12];
            let st_shndx = u16::from_le_bytes([bytes[base + 14], bytes[base + 15]]);
            let bind = st_info >> 4;
            let typ = st_info & 0xf;
            let name = strtab
                .get(st_name..)
                .and_then(|tail| {
                    let end = tail.iter().position(|&b| b == 0)?;
                    std::str::from_utf8(&tail[..end]).ok()
                })
                .unwrap_or("");
            if st_shndx == 0 {
                if bind != STB_WEAK {
                    return Err(format!(
                        "Hexagon skel has non-weak undefined symbol '{}'",
                        name
                    ));
                }
                continue;
            }
            if bind == STB_GLOBAL && typ == STT_FUNC {
                if name == "voxasr_htp_skel_invoke" {
                    found_invoke = true;
                } else if name == "voxasr_htp_skel_handle_invoke" {
                    found_handle_invoke = true;
                }
            }
        }
    }

    if !found_invoke || !found_handle_invoke {
        return Err(String::from(
            "Hexagon skel missing exported voxasr_htp_skel_invoke or voxasr_htp_skel_handle_invoke",
        ));
    }
    Ok(())
}

/// Ordered list of directories checked for an installed Hexagon DSP skeleton.
pub fn skel_search_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Ok(dir) = std::env::var("VOXASR_HEXAGON_SKEL_DIR") {
        if !dir.trim().is_empty() {
            dirs.push(PathBuf::from(dir.trim()));
        }
    }
    if let Ok(adsp_path) = std::env::var("ADSP_LIBRARY_PATH") {
        for part in adsp_path.split([';', ':']) {
            let trimmed = part.trim();
            if !trimmed.is_empty() {
                dirs.push(PathBuf::from(trimmed));
            }
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(exe_dir) = exe.parent() {
            dirs.push(exe_dir.to_path_buf());
            dirs.push(exe_dir.join("../lib/voxtype"));
            dirs.push(exe_dir.join("../lib"));
        }
    }
    for fixed in [
        "/usr/lib/voxtype",
        "/usr/local/lib/voxtype",
        "/usr/lib/aarch64-linux-gnu/voxtype",
        "/usr/lib/rfsa/adsp",
        "/usr/share/voxtype/hexagon",
    ] {
        dirs.push(PathBuf::from(fixed));
    }
    dirs
}

/// Locate an installed, ELF-valid Hexagon DSP skeleton on disk.
pub fn find_skel_on_disk(dsp_arch: u32) -> Option<PathBuf> {
    let arch = select_skel_arch(dsp_arch);
    let filename = skel_filename(arch);
    for dir in skel_search_dirs() {
        let cand = dir.join(&filename);
        if let Ok(bytes) = fs::read(&cand) {
            if validate_skel_elf(&bytes, arch).is_ok() {
                return Some(cand);
            }
        }
    }
    None
}

/// Resolve the DSP skeleton path for `dsp_arch`, preferring an installed copy
/// on disk and otherwise materializing the embedded `.so` atomically into a
/// runtime cache directory (`$XDG_RUNTIME_DIR/voxasr/hexagon` or `/tmp`).
///
/// Returns `(path, materialized_from_embedded)`.
pub fn resolve_or_materialize_skel(dsp_arch: u32) -> Result<(PathBuf, bool), String> {
    let arch = select_skel_arch(dsp_arch);
    if let Some(existing) = find_skel_on_disk(arch) {
        return Ok((existing, false));
    }
    let bytes = embedded_skel(arch);
    validate_skel_elf(bytes, arch)?;
    let dir = runtime_skel_dir();
    fs::create_dir_all(&dir)
        .map_err(|e| format!("create Hexagon skel cache {}: {}", dir.display(), e))?;
    let target = dir.join(skel_filename(arch));
    if let Ok(current) = fs::read(&target) {
        if current == bytes {
            return Ok((target, true));
        }
    }
    let tmp = dir.join(format!(
        ".{}.tmp.{}",
        skel_filename(arch),
        std::process::id()
    ));
    fs::write(&tmp, bytes).map_err(|e| format!("write Hexagon skel {}: {}", tmp.display(), e))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(&tmp, fs::Permissions::from_mode(0o755));
    }
    fs::rename(&tmp, &target).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        format!("install Hexagon skel {}: {}", target.display(), e)
    })?;
    Ok((target, true))
}

fn runtime_skel_dir() -> PathBuf {
    if let Ok(xdg) = std::env::var("XDG_RUNTIME_DIR") {
        if !xdg.trim().is_empty() {
            return Path::new(xdg.trim()).join("voxasr").join("hexagon");
        }
    }
    #[cfg(target_os = "linux")]
    let uid = unsafe {
        extern "C" {
            fn getuid() -> u32;
        }
        getuid()
    };
    #[cfg(not(target_os = "linux"))]
    let uid = 0u32;
    std::env::temp_dir().join(format!("voxasr-hexagon-{}", uid))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_skels_pass_elf_validation() {
        for (arch, bytes) in [(73u32, SKEL_V73), (75, SKEL_V75), (79, SKEL_V79)] {
            validate_skel_elf(bytes, arch)
                .unwrap_or_else(|e| panic!("embedded v{} skel failed ELF validation: {}", arch, e));
        }
    }

    #[test]
    fn elf_validation_rejects_wrong_arch_and_bad_bytes() {
        assert!(validate_skel_elf(SKEL_V73, 79).is_err());
        assert!(validate_skel_elf(b"not an elf", 73).is_err());
    }

    #[test]
    fn wire_struct_roundtrip() {
        let req = HtpPingReq {
            magic: MAGIC,
            abi_version: ABI_VERSION,
        };
        assert_eq!(HtpPingReq::from_le_bytes(&req.to_le_bytes()), Some(req));

        let rsp = HtpPingRsp {
            magic: MAGIC,
            abi_version: ABI_VERSION,
            dsp_arch: 73,
            hvx_units: 4,
            hvx_width_bytes: 128,
            max_batch_ops: MAX_BATCH_OPS as u32,
            supported_ops_mask: supported_ops_bitmask(),
        };
        assert_eq!(HtpPingRsp::from_le_bytes(&rsp.to_le_bytes()), Some(rsp));

        let hdr = HtpBatchHeader {
            magic: MAGIC,
            abi_version: ABI_VERSION,
            n_ops: 3,
            flags: BATCH_LOCK_HVX,
        };
        assert_eq!(HtpBatchHeader::from_le_bytes(&hdr.to_le_bytes()), Some(hdr));

        let brsp = HtpBatchRsp {
            status: HTP_OK,
            failed_op: 0,
            ops_executed: 3,
            hvx_locked: 1,
        };
        assert_eq!(HtpBatchRsp::from_le_bytes(&brsp.to_le_bytes()), Some(brsp));

        let op = HtpOp {
            opcode: OP_MATMUL_Q8_0,
            flags: ACT_SILU | MM_HAS_BIAS,
            slot_a: 2,
            slot_b: 0,
            slot_c: 1,
            slot_d: SLOT_NONE,
            slot_out: 3,
            reserved0: 0,
            off_a: 128,
            off_b: 256,
            off_c: 512,
            off_d: 0,
            off_out: 1024,
            dim0: 16,
            dim1: 512,
            dim2: 1024,
            dim3: 524288,
            param0: 0.5f32.to_bits(),
            param1: 0,
            reserved1: 0,
        };
        assert_eq!(HtpOp::from_le_bytes(&op.to_le_bytes()), Some(op));
    }

    #[test]
    fn infer_dsp_arch_maps_snapdragon_socs() {
        assert_eq!(infer_dsp_arch(Some("X1E80100")), 73);
        assert_eq!(infer_dsp_arch(Some("X1P42100")), 73);
        assert_eq!(infer_dsp_arch(Some("SM8550")), 73);
        assert_eq!(infer_dsp_arch(Some("SM8650")), 75);
        assert_eq!(infer_dsp_arch(Some("SM8750")), 79);
        assert_eq!(infer_dsp_arch(Some("X2E90100")), 79);
        assert_eq!(infer_dsp_arch(None), 73);
    }

    #[test]
    fn materialize_embedded_skel_succeeds_and_validates() {
        let (path, _materialized) = resolve_or_materialize_skel(73).expect("materialize v73");
        let bytes = fs::read(&path).expect("read materialized skel");
        validate_skel_elf(&bytes, 73).expect("validate materialized skel");
    }
}
