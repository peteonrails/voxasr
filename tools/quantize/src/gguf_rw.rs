//! Lossless GGUF v3 metadata reader and GGUF v3 file writer.
//!
//! Preserves exact wire value types (`0..=12`, including nested arrays) so
//! metadata round-trips bit-for-bit, and aligns the data section and every
//! tensor to `general.alignment` (default 32 bytes).

use std::io::Write;
use voxasr_core::gguf::TensorSource;

pub const DEFAULT_ALIGNMENT: u64 = 32;

#[derive(Clone, Debug, PartialEq)]
pub enum MetaValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    Arr { elem_type: u32, items: Vec<MetaValue> },
    U64(u64),
    I64(i64),
    F64(f64),
}

impl MetaValue {
    pub fn wire_type(&self) -> u32 {
        match self {
            MetaValue::U8(_) => 0,
            MetaValue::I8(_) => 1,
            MetaValue::U16(_) => 2,
            MetaValue::I16(_) => 3,
            MetaValue::U32(_) => 4,
            MetaValue::I32(_) => 5,
            MetaValue::F32(_) => 6,
            MetaValue::Bool(_) => 7,
            MetaValue::Str(_) => 8,
            MetaValue::Arr { .. } => 9,
            MetaValue::U64(_) => 10,
            MetaValue::I64(_) => 11,
            MetaValue::F64(_) => 12,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            MetaValue::U8(v) => Some(v as u64),
            MetaValue::U16(v) => Some(v as u64),
            MetaValue::U32(v) => Some(v as u64),
            MetaValue::U64(v) => Some(v),
            _ => None,
        }
    }

    fn write_payload<W: Write>(&self, w: &mut W) -> Result<u64, String> {
        let mut n = 0u64;
        match self {
            MetaValue::U8(v) => {
                write_all(w, &[*v])?;
                n += 1;
            }
            MetaValue::I8(v) => {
                write_all(w, &[*v as u8])?;
                n += 1;
            }
            MetaValue::U16(v) => {
                write_all(w, &v.to_le_bytes())?;
                n += 2;
            }
            MetaValue::I16(v) => {
                write_all(w, &v.to_le_bytes())?;
                n += 2;
            }
            MetaValue::U32(v) => {
                write_all(w, &v.to_le_bytes())?;
                n += 4;
            }
            MetaValue::I32(v) => {
                write_all(w, &v.to_le_bytes())?;
                n += 4;
            }
            MetaValue::F32(v) => {
                write_all(w, &v.to_bits().to_le_bytes())?;
                n += 4;
            }
            MetaValue::Bool(v) => {
                write_all(w, &[u8::from(*v)])?;
                n += 1;
            }
            MetaValue::Str(s) => {
                n += write_str(w, s)?;
            }
            MetaValue::Arr { elem_type, items } => {
                write_all(w, &elem_type.to_le_bytes())?;
                write_all(w, &(items.len() as u64).to_le_bytes())?;
                n += 12;
                for item in items {
                    n += item.write_payload(w)?;
                }
            }
            MetaValue::U64(v) => {
                write_all(w, &v.to_le_bytes())?;
                n += 8;
            }
            MetaValue::I64(v) => {
                write_all(w, &v.to_le_bytes())?;
                n += 8;
            }
            MetaValue::F64(v) => {
                write_all(w, &v.to_bits().to_le_bytes())?;
                n += 8;
            }
        }
        Ok(n)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct MetaKv {
    pub key: String,
    pub value: MetaValue,
}

pub struct OutTensor {
    pub name: String,
    pub dims: Vec<u64>,
    pub dtype: u32,
    pub data: Vec<u8>,
}

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        if n > self.buf.len() || self.pos > self.buf.len() - n {
            return Err(format!("gguf metadata truncated at byte {}", self.pos));
        }
        let start = self.pos;
        self.pos += n;
        Ok(&self.buf[start..start + n])
    }

    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }

    fn u16(&mut self) -> Result<u16, String> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]))
    }

    fn u32(&mut self) -> Result<u32, String> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn u64(&mut self) -> Result<u64, String> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]))
    }

    fn string(&mut self) -> Result<String, String> {
        let n = self.u64()?;
        if n > (1u64 << 24) {
            return Err(String::from("gguf metadata string too long"));
        }
        let b = self.take(n as usize)?;
        String::from_utf8(b.to_vec()).map_err(|_| String::from("gguf metadata string is not UTF-8"))
    }

    fn value(&mut self, ty: u32, depth: u32) -> Result<MetaValue, String> {
        match ty {
            0 => Ok(MetaValue::U8(self.u8()?)),
            1 => Ok(MetaValue::I8(self.u8()? as i8)),
            2 => Ok(MetaValue::U16(self.u16()?)),
            3 => Ok(MetaValue::I16(self.u16()? as i16)),
            4 => Ok(MetaValue::U32(self.u32()?)),
            5 => Ok(MetaValue::I32(self.u32()? as i32)),
            6 => Ok(MetaValue::F32(f32::from_bits(self.u32()?))),
            7 => Ok(MetaValue::Bool(self.u8()? != 0)),
            8 => Ok(MetaValue::Str(self.string()?)),
            9 => {
                if depth > 4 {
                    return Err(String::from("gguf metadata arrays nested too deeply"));
                }
                let elem_type = self.u32()?;
                let n = self.u64()?;
                if n > (1u64 << 24) {
                    return Err(String::from("gguf metadata array too long"));
                }
                let mut items = Vec::with_capacity(n as usize);
                for _ in 0..n {
                    items.push(self.value(elem_type, depth + 1)?);
                }
                Ok(MetaValue::Arr { elem_type, items })
            }
            10 => Ok(MetaValue::U64(self.u64()?)),
            11 => Ok(MetaValue::I64(self.u64()? as i64)),
            12 => Ok(MetaValue::F64(f64::from_bits(self.u64()?))),
            _ => Err(format!("gguf metadata unknown value type {}", ty)),
        }
    }
}

/// Read all metadata KV pairs from the first `header_bytes` of `src`,
/// preserving exact wire types.
pub fn read_metadata(src: &dyn TensorSource, header_bytes: usize) -> Result<Vec<MetaKv>, String> {
    let mut buf = vec![0u8; header_bytes];
    src.read_at(0, &mut buf)?;
    parse_metadata(&buf)
}

pub fn parse_metadata(buf: &[u8]) -> Result<Vec<MetaKv>, String> {
    let mut c = Cursor { buf, pos: 0 };
    let magic = c.take(4)?;
    if magic != b"GGUF" {
        return Err(String::from("not a GGUF file"));
    }
    let version = c.u32()?;
    if version != 3 {
        return Err(format!("unsupported GGUF version {}", version));
    }
    let _n_tensors = c.u64()?;
    let n_kv = c.u64()?;
    if n_kv > 100_000 {
        return Err(String::from("gguf metadata implausible kv count"));
    }
    let mut kvs = Vec::with_capacity(n_kv as usize);
    for _ in 0..n_kv {
        let key = c.string()?;
        let ty = c.u32()?;
        let value = c.value(ty, 0)?;
        kvs.push(MetaKv { key, value });
    }
    Ok(kvs)
}

pub fn alignment_of(kvs: &[MetaKv]) -> Result<u64, String> {
    let mut alignment = DEFAULT_ALIGNMENT;
    for kv in kvs {
        if kv.key == "general.alignment" {
            if let Some(a) = kv.value.as_u64() {
                alignment = a;
            }
        }
    }
    if alignment == 0 || alignment > 4096 {
        return Err(format!("invalid general.alignment {}", alignment));
    }
    Ok(alignment)
}

#[inline]
pub fn align_up(v: u64, align: u64) -> u64 {
    v.div_ceil(align) * align
}

fn write_all<W: Write>(w: &mut W, bytes: &[u8]) -> Result<(), String> {
    w.write_all(bytes).map_err(|e| format!("write error: {}", e))
}

fn write_str<W: Write>(w: &mut W, s: &str) -> Result<u64, String> {
    let b = s.as_bytes();
    write_all(w, &(b.len() as u64).to_le_bytes())?;
    write_all(w, b)?;
    Ok(8 + b.len() as u64)
}

fn write_zeros<W: Write>(w: &mut W, mut count: u64) -> Result<(), String> {
    const ZEROS: [u8; 4096] = [0u8; 4096];
    while count > 0 {
        let chunk = (count as usize).min(ZEROS.len());
        write_all(w, &ZEROS[..chunk])?;
        count -= chunk as u64;
    }
    Ok(())
}

/// Write a complete GGUF v3 file to `w`, returning the total bytes written.
pub fn write_gguf<W: Write>(w: &mut W, kvs: &[MetaKv], tensors: &[OutTensor]) -> Result<u64, String> {
    let alignment = alignment_of(kvs)?;

    // Compute relative tensor data offsets (each aligned to `alignment`).
    let mut offsets = Vec::with_capacity(tensors.len());
    let mut cur_off = 0u64;
    for t in tensors {
        cur_off = align_up(cur_off, alignment);
        offsets.push(cur_off);
        cur_off = cur_off
            .checked_add(t.data.len() as u64)
            .ok_or_else(|| String::from("gguf output size overflow"))?;
    }

    let mut written = 0u64;
    write_all(w, b"GGUF")?;
    write_all(w, &3u32.to_le_bytes())?;
    write_all(w, &(tensors.len() as u64).to_le_bytes())?;
    write_all(w, &(kvs.len() as u64).to_le_bytes())?;
    written += 24;

    for kv in kvs {
        written += write_str(w, &kv.key)?;
        write_all(w, &kv.value.wire_type().to_le_bytes())?;
        written += 4;
        written += kv.value.write_payload(w)?;
    }

    for (t, &off) in tensors.iter().zip(&offsets) {
        written += write_str(w, &t.name)?;
        write_all(w, &(t.dims.len() as u32).to_le_bytes())?;
        written += 4;
        for &d in &t.dims {
            write_all(w, &d.to_le_bytes())?;
            written += 8;
        }
        write_all(w, &t.dtype.to_le_bytes())?;
        write_all(w, &off.to_le_bytes())?;
        written += 12;
    }

    let data_start = align_up(written, alignment);
    write_zeros(w, data_start - written)?;
    written = data_start;

    let mut data_written = 0u64;
    for (t, &off) in tensors.iter().zip(&offsets) {
        let pad = off - data_written;
        if pad > 0 {
            write_zeros(w, pad)?;
            data_written += pad;
            written += pad;
        }
        write_all(w, &t.data)?;
        let len = t.data.len() as u64;
        data_written += len;
        written += len;
    }

    Ok(written)
}
