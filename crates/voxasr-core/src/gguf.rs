//! GGUF reader. Written from the GGUF format description in ggml's docs
//! (docs/gguf.md): a header, key/value metadata, tensor infos, then an
//! aligned data section.
//!
//! The parser sees only the header. Tensor bytes come from a
//! [`TensorSource`] (a file read with `pread`, a memory map, or bytes in
//! memory), so the core never maps or owns the file.
//!
//! Every header read goes through `Cursor`, which checks the remaining length
//! before it takes bytes, and `parse` checks that each tensor's byte range
//! lies inside the file before returning it (`extents::range_fits`). Nothing
//! downstream reads tensor data except through those checked ranges.

pub const TYPE_F32: u32 = 0;
pub const TYPE_F16: u32 = 1;
pub const TYPE_Q4_0: u32 = 2;
pub const TYPE_Q4_1: u32 = 3;
pub const TYPE_Q5_0: u32 = 6;
pub const TYPE_Q5_1: u32 = 7;
pub const TYPE_Q8_0: u32 = 8;
pub const TYPE_Q2_K: u32 = 10;
pub const TYPE_Q3_K: u32 = 11;
pub const TYPE_Q4_K: u32 = 12;
pub const TYPE_Q5_K: u32 = 13;
pub const TYPE_Q6_K: u32 = 14;
pub const TYPE_BF16: u32 = 30;

pub enum Value {
    UInt(u64),
    Int(i64),
    Float(f64),
    Bool(bool),
    Str(String),
    Arr(Vec<Value>),
    /// Flat 1-D GGUF array kept as raw bytes until requested by a typed getter,
    /// avoiding eager per-element allocations for large unused metadata arrays
    /// (e.g. `tokenizer.ggml.precompiled_charsmap`, `merges`, unused vocabs).
    RawArr { elem_type: u32, count: usize, raw: Vec<u8> },
}

pub struct TensorInfo {
    pub name: String,
    /// ggml order: dims[0] is the fastest-varying (contiguous) axis.
    pub dims: Vec<u64>,
    pub dtype: u32,
    /// Absolute byte offset in the file.
    pub start: usize,
    pub nbytes: usize,
}

impl TensorInfo {
    pub fn n_elements(&self) -> usize {
        let mut n: usize = 1;
        let mut i = 0;
        while i < self.dims.len() {
            n = n * (self.dims[i] as usize);
            i += 1;
        }
        n
    }
}

/// Where tensor bytes come from. Implementations must be safe to read from
/// several threads at once.
pub trait TensorSource: Sync {
    /// Total length in bytes.
    fn len(&self) -> u64;
    /// Fill `out` with the bytes at `offset`. Fails if the range runs past the end.
    fn read_at(&self, offset: u64, out: &mut [u8]) -> Result<(), String>;
    /// The bytes at `offset`, borrowed, when the source holds them in memory
    /// (a memory map or a buffer). Callers fall back to `read_at`.
    fn bytes(&self, _offset: u64, _len: usize) -> Option<&[u8]> {
        None
    }
    /// Shared zero-copy byte backing for `[offset, offset + len)`, if the
    /// source supports reference-counted read-only views (e.g. a lazy `mmap`).
    /// Returns `(backing, start_offset_in_backing)`.
    fn shared_bytes(&self, _offset: u64, _len: usize) -> Option<(std::sync::Arc<dyn AsRef<[u8]> + Send + Sync>, usize)> {
        None
    }
    /// The file behind the source, if any (the Vulkan loader streams it itself).
    fn path(&self) -> Option<&str> {
        None
    }
}

/// A source over bytes in memory (tests, small files, fuzzing).
pub struct MemSource(pub Vec<u8>);

impl TensorSource for MemSource {
    fn len(&self) -> u64 {
        self.0.len() as u64
    }
    fn read_at(&self, offset: u64, out: &mut [u8]) -> Result<(), String> {
        let o = offset as usize;
        if offset > self.0.len() as u64 || out.len() > self.0.len() - o {
            return Err(String::from("read past the end"));
        }
        out.copy_from_slice(&self.0[o..o + out.len()]);
        Ok(())
    }
    fn bytes(&self, offset: u64, len: usize) -> Option<&[u8]> {
        let o = offset as usize;
        if offset > self.0.len() as u64 || len > self.0.len() - o {
            return None;
        }
        Some(&self.0[o..o + len])
    }
}

/// A source over a file read with positioned reads (no memory map).
pub struct FileSource {
    file: std::fs::File,
    len: u64,
    path: String,
}

impl FileSource {
    pub fn open(path: &str) -> Result<FileSource, String> {
        let file = match std::fs::File::open(path) {
            Ok(f) => f,
            Err(e) => return Err(format!("cannot open {}: {}", path, e)),
        };
        let len = match file.metadata() {
            Ok(m) => m.len(),
            Err(e) => return Err(format!("cannot stat {}: {}", path, e)),
        };
        Ok(FileSource { file, len, path: String::from(path) })
    }
}

impl TensorSource for FileSource {
    fn len(&self) -> u64 {
        self.len
    }
    fn read_at(&self, offset: u64, out: &mut [u8]) -> Result<(), String> {
        use std::os::unix::fs::FileExt;
        if !crate::extents::range_fits(self.len, offset, out.len() as u64) {
            return Err(format!("{}: read past the end", self.path));
        }
        match self.file.read_exact_at(out, offset) {
            Ok(()) => Ok(()),
            Err(e) => Err(format!("{}: {}", self.path, e)),
        }
    }
    fn path(&self) -> Option<&str> {
        Some(&self.path)
    }
}

pub struct Gguf {
    pub file_len: usize,
    /// Byte offset of the tensor data section.
    pub data_start: usize,
    pub keys: Vec<String>,
    pub values: Vec<Value>,
    pub tensors: Vec<TensorInfo>,
}

struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        if n > self.buf.len() || self.pos > self.buf.len() - n {
            return Err(format!("gguf: truncated at byte {}", self.pos));
        }
        let start = self.pos;
        self.pos = start + n;
        let (_, rest) = self.buf.split_at(start);
        let (taken, _) = rest.split_at(n);
        Ok(taken)
    }

    fn u8(&mut self) -> Result<u8, String> {
        let b = self.take(1)?;
        Ok(b[0])
    }

    fn u16(&mut self) -> Result<u16, String> {
        let b = self.take(2)?;
        Ok((b[0] as u16) | ((b[1] as u16) << 8))
    }

    fn u32(&mut self) -> Result<u32, String> {
        let b = self.take(4)?;
        Ok((b[0] as u32) | ((b[1] as u32) << 8) | ((b[2] as u32) << 16) | ((b[3] as u32) << 24))
    }

    fn u64(&mut self) -> Result<u64, String> {
        let lo = self.u32()? as u64;
        let hi = self.u32()? as u64;
        Ok(lo | (hi << 32))
    }

    fn string(&mut self) -> Result<String, String> {
        let n = self.u64()?;
        if n > (1u64 << 24) {
            return Err(String::from("gguf: string too long"));
        }
        let b = self.take(n as usize)?;
        let mut v: Vec<u8> = Vec::with_capacity(b.len());
        for &x in b {
            v.push(x);
        }
        match String::from_utf8(v) {
            Ok(s) => Ok(s),
            Err(_) => Err(String::from("gguf: string is not UTF-8")),
        }
    }

    fn value(&mut self, ty: u32, depth: u32) -> Result<Value, String> {
        match ty {
            0 => Ok(Value::UInt(self.u8()? as u64)),
            1 => Ok(Value::Int((self.u8()? as i8) as i64)),
            2 => Ok(Value::UInt(self.u16()? as u64)),
            3 => Ok(Value::Int((self.u16()? as i16) as i64)),
            4 => Ok(Value::UInt(self.u32()? as u64)),
            5 => Ok(Value::Int((self.u32()? as i32) as i64)),
            6 => Ok(Value::Float(f32::from_bits(self.u32()?) as f64)),
            7 => Ok(Value::Bool(self.u8()? != 0)),
            8 => Ok(Value::Str(self.string()?)),
            9 => {
                if depth > 2 {
                    return Err(String::from("gguf: arrays nested too deeply"));
                }
                let et = self.u32()?;
                let n = self.u64()?;
                if n > (1u64 << 24) {
                    return Err(String::from("gguf: array too long"));
                }
                let count = n as usize;
                let fixed_size: Option<usize> = match et {
                    0 | 1 | 7 => Some(1),
                    2 | 3 => Some(2),
                    4 | 5 | 6 => Some(4),
                    10 | 11 | 12 => Some(8),
                    _ => None,
                };
                if let Some(es) = fixed_size {
                    let bytes = count.checked_mul(es).ok_or_else(|| String::from("gguf: array too long"))?;
                    let raw = self.take(bytes)?.to_vec();
                    return Ok(Value::RawArr { elem_type: et, count, raw });
                }
                if et == 8 {
                    let start = self.pos;
                    let mut i = 0;
                    while i < count {
                        let slen = self.u64()?;
                        if slen > (1u64 << 24) {
                            return Err(String::from("gguf: string too long"));
                        }
                        self.take(slen as usize)?;
                        i += 1;
                    }
                    let raw = self.buf[start..self.pos].to_vec();
                    return Ok(Value::RawArr { elem_type: et, count, raw });
                }
                let mut items: Vec<Value> = Vec::with_capacity(count);
                let mut i: u64 = 0;
                while i < n {
                    items.push(self.value(et, depth + 1)?);
                    i += 1;
                }
                Ok(Value::Arr(items))
            }
            10 => Ok(Value::UInt(self.u64()?)),
            11 => Ok(Value::Int(self.u64()? as i64)),
            12 => Ok(Value::Float(f64::from_bits(self.u64()?))),
            _ => Err(format!("gguf: unknown value type {}", ty)),
        }
    }
}

/// Block geometry `(values_per_block, bytes_per_block)` for supported ggml
/// types, verified against `ggml-common.h`.
pub fn block_info(dtype: u32) -> Option<(usize, usize)> {
    match dtype {
        TYPE_F32 => Some((1, 4)),
        TYPE_F16 | TYPE_BF16 => Some((1, 2)),
        TYPE_Q4_0 => Some((32, 18)),
        TYPE_Q4_1 => Some((32, 20)),
        TYPE_Q5_0 => Some((32, 22)),
        TYPE_Q5_1 => Some((32, 24)),
        TYPE_Q8_0 => Some((32, 34)),
        TYPE_Q2_K => Some((256, 84)),
        TYPE_Q3_K => Some((256, 110)),
        TYPE_Q4_K => Some((256, 144)),
        TYPE_Q5_K => Some((256, 176)),
        TYPE_Q6_K => Some((256, 210)),
        _ => None,
    }
}

/// Whether `dtype` is a legacy or low-bit K-quant converted to Q8_0 at load
/// time when `cols % 32 == 0`.
pub fn is_q8_convertible(dtype: u32) -> bool {
    matches!(dtype, TYPE_Q4_0 | TYPE_Q4_1 | TYPE_Q5_0 | TYPE_Q5_1 | TYPE_Q2_K | TYPE_Q3_K)
}

/// Bytes taken by `n` elements of `dtype`, or None if unsupported/overflow.
pub fn type_size(dtype: u32, n: u64) -> Option<u64> {
    let (qk, bs) = block_info(dtype)?;
    let qk = qk as u64;
    if n % qk != 0 {
        None
    } else {
        (n / qk).checked_mul(bs as u64)
    }
}

/// Parse a whole GGUF file held in memory (header only; the bytes stay with the caller).
pub fn parse(data: &[u8]) -> Result<Gguf, String> {
    parse_header(data, data.len())
}

/// Read and parse the header of the GGUF in `src`, growing the prefix it
/// reads until the header fits.
pub fn read_header(src: &dyn TensorSource) -> Result<Gguf, String> {
    let file_len = src.len() as usize;
    if let Some(all) = src.bytes(0, file_len) {
        return parse_header(all, file_len);
    }
    let mut want: usize = 2 << 20;
    let mut buf: Vec<u8> = Vec::new();
    loop {
        if want > file_len {
            want = file_len;
        }
        let have = buf.len();
        buf.resize(want, 0);
        src.read_at(have as u64, &mut buf[have..want])?;
        match parse_header(&buf, file_len) {
            Ok(g) => return Ok(g),
            Err(e) => {
                if want == file_len || !e.contains("truncated") {
                    return Err(e);
                }
                want *= 4;
            }
        }
    }
}

/// Parse a header from `data`, a prefix of a file of `file_len_total` bytes.
pub fn parse_header(data: &[u8], file_len_total: usize) -> Result<Gguf, String> {
    let mut keys: Vec<String> = Vec::new();
    let mut values: Vec<Value> = Vec::new();
    let mut infos: Vec<TensorInfo> = Vec::new();
    let mut alignment: u64 = 32;
    let header_end;
    let data_start_out: usize;
    {
        let mut c = Cursor { buf: data, pos: 0 };
        let magic = c.take(4)?;
        if magic[0] != b'G' || magic[1] != b'G' || magic[2] != b'U' || magic[3] != b'F' {
            return Err(String::from("not a GGUF file"));
        }
        let version = c.u32()?;
        if version != 3 {
            return Err(format!("unsupported GGUF version {}", version));
        }
        let n_tensors = c.u64()?;
        let n_kv = c.u64()?;
        if n_tensors > 100000 || n_kv > 100000 {
            return Err(String::from("gguf: implausible counts"));
        }
        let mut i: u64 = 0;
        while i < n_kv {
            let key = c.string()?;
            let ty = c.u32()?;
            let v = c.value(ty, 0)?;
            if key == "general.alignment" {
                if let Value::UInt(a) = v {
                    alignment = a;
                }
            }
            keys.push(key);
            values.push(v);
            i += 1;
        }
        let mut raw: Vec<(String, Vec<u64>, u32, u64)> = Vec::new();
        let mut t: u64 = 0;
        while t < n_tensors {
            let name = c.string()?;
            let nd = c.u32()?;
            if nd == 0 || nd > 4 {
                return Err(format!("gguf: tensor {} has {} dims", name, nd));
            }
            let mut dims: Vec<u64> = Vec::new();
            let mut d = 0;
            while d < nd {
                dims.push(c.u64()?);
                d += 1;
            }
            let dtype = c.u32()?;
            let off = c.u64()?;
            raw.push((name, dims, dtype, off));
            t += 1;
        }
        header_end = c.pos as u64;
        if alignment == 0 || alignment > 4096 {
            return Err(String::from("gguf: bad alignment"));
        }
        let data_start = (header_end + alignment - 1) / alignment * alignment;
        data_start_out = data_start as usize;
        let file_len = file_len_total as u64;
        for (name, dims, dtype, off) in raw {
            let mut n: u64 = 1;
            for &d in &dims {
                n = match n.checked_mul(d) {
                    Some(v) => v,
                    None => return Err(format!("gguf: tensor {} too large", name)),
                };
            }
            let nbytes = match type_size(dtype, n) {
                Some(b) => b,
                None => return Err(format!("gguf: tensor {} has unsupported type {}", name, dtype)),
            };
            let start = match data_start.checked_add(off) {
                Some(s) => s,
                None => return Err(format!("gguf: tensor {} offset overflows", name)),
            };
            if !crate::extents::range_fits(file_len, start, nbytes) {
                return Err(format!("gguf: tensor {} lies outside the file", name));
            }
            infos.push(TensorInfo { name, dims, dtype, start: start as usize, nbytes: nbytes as usize });
        }
    }
    let _ = header_end;
    Ok(Gguf { file_len: file_len_total, data_start: data_start_out, keys, values, tensors: infos })
}

impl Gguf {
    pub fn get(&self, key: &str) -> Option<&Value> {
        let mut i = 0;
        while i < self.keys.len() {
            if self.keys[i] == key {
                return Some(&self.values[i]);
            }
            i += 1;
        }
        None
    }

    pub fn get_u64(&self, key: &str) -> Result<u64, String> {
        match self.get(key) {
            Some(Value::UInt(v)) => Ok(*v),
            Some(Value::Int(v)) => {
                if *v >= 0 {
                    Ok(*v as u64)
                } else {
                    Err(format!("key {} is negative", key))
                }
            }
            _ => Err(format!("missing integer key {}", key)),
        }
    }

    pub fn get_i64(&self, key: &str) -> Result<i64, String> {
        match self.get(key) {
            Some(Value::UInt(v)) => Ok(*v as i64),
            Some(Value::Int(v)) => Ok(*v),
            _ => Err(format!("missing integer key {}", key)),
        }
    }

    pub fn get_f64(&self, key: &str) -> Result<f64, String> {
        match self.get(key) {
            Some(Value::Float(v)) => Ok(*v),
            Some(Value::UInt(v)) => Ok(*v as f64),
            Some(Value::Int(v)) => Ok(*v as f64),
            _ => Err(format!("missing float key {}", key)),
        }
    }

    pub fn get_bool(&self, key: &str) -> Result<bool, String> {
        match self.get(key) {
            Some(Value::Bool(v)) => Ok(*v),
            _ => Err(format!("missing bool key {}", key)),
        }
    }

    pub fn get_str(&self, key: &str) -> Result<&str, String> {
        match self.get(key) {
            Some(Value::Str(v)) => Ok(v.as_str()),
            _ => Err(format!("missing string key {}", key)),
        }
    }

    pub fn get_strings(&self, key: &str) -> Result<Vec<String>, String> {
        match self.get(key) {
            Some(Value::Arr(items)) => {
                let mut out: Vec<String> = Vec::with_capacity(items.len());
                for it in items {
                    match it {
                        Value::Str(s) => out.push(s.clone()),
                        _ => return Err(format!("key {} holds a non-string", key)),
                    }
                }
                Ok(out)
            }
            Some(Value::RawArr { elem_type: 8, count, raw }) => {
                let mut c = Cursor { buf: raw, pos: 0 };
                let mut out: Vec<String> = Vec::with_capacity(*count);
                let mut i = 0;
                while i < *count {
                    out.push(c.string()?);
                    i += 1;
                }
                Ok(out)
            }
            Some(Value::RawArr { .. }) => Err(format!("key {} holds a non-string", key)),
            _ => Err(format!("missing string array {}", key)),
        }
    }

    pub fn get_ints(&self, key: &str) -> Result<Vec<i64>, String> {
        match self.get(key) {
            Some(Value::Arr(items)) => {
                let mut out: Vec<i64> = Vec::with_capacity(items.len());
                for it in items {
                    match it {
                        Value::UInt(v) => out.push(*v as i64),
                        Value::Int(v) => out.push(*v),
                        _ => return Err(format!("key {} holds a non-integer", key)),
                    }
                }
                Ok(out)
            }
            Some(Value::RawArr { elem_type, count, raw }) => {
                let mut c = Cursor { buf: raw, pos: 0 };
                let mut out: Vec<i64> = Vec::with_capacity(*count);
                let mut i = 0;
                while i < *count {
                    let v = match *elem_type {
                        0 => c.u8()? as i64,
                        1 => (c.u8()? as i8) as i64,
                        2 => c.u16()? as i64,
                        3 => (c.u16()? as i16) as i64,
                        4 => c.u32()? as i64,
                        5 => (c.u32()? as i32) as i64,
                        10 => c.u64()? as i64,
                        11 => c.u64()? as i64,
                        _ => return Err(format!("key {} holds a non-integer", key)),
                    };
                    out.push(v);
                    i += 1;
                }
                Ok(out)
            }
            _ => Err(format!("missing integer array {}", key)),
        }
    }

    pub fn get_floats(&self, key: &str) -> Result<Vec<f64>, String> {
        match self.get(key) {
            Some(Value::Arr(items)) => {
                let mut out: Vec<f64> = Vec::with_capacity(items.len());
                for it in items {
                    match it {
                        Value::Float(v) => out.push(*v),
                        Value::UInt(v) => out.push(*v as f64),
                        Value::Int(v) => out.push(*v as f64),
                        _ => return Err(format!("key {} holds a non-number", key)),
                    }
                }
                Ok(out)
            }
            Some(Value::RawArr { elem_type, count, raw }) => {
                let mut c = Cursor { buf: raw, pos: 0 };
                let mut out: Vec<f64> = Vec::with_capacity(*count);
                let mut i = 0;
                while i < *count {
                    let v = match *elem_type {
                        0 => c.u8()? as f64,
                        1 => (c.u8()? as i8) as f64,
                        2 => c.u16()? as f64,
                        3 => (c.u16()? as i16) as f64,
                        4 => c.u32()? as f64,
                        5 => (c.u32()? as i32) as f64,
                        6 => f32::from_bits(c.u32()?) as f64,
                        10 => c.u64()? as f64,
                        11 => (c.u64()? as i64) as f64,
                        12 => f64::from_bits(c.u64()?),
                        _ => return Err(format!("key {} holds a non-number", key)),
                    };
                    out.push(v);
                    i += 1;
                }
                Ok(out)
            }
            _ => Err(format!("missing float array {}", key)),
        }
    }

    pub fn find(&self, name: &str) -> Result<usize, String> {
        let mut i = 0;
        while i < self.tensors.len() {
            if self.tensors[i].name == name {
                return Ok(i);
            }
            i += 1;
        }
        Err(format!("missing tensor {}", name))
    }

    /// The tensor's bytes, copied out of `src`. The range was checked in `parse`.
    pub fn tensor_vec(&self, src: &dyn TensorSource, index: usize) -> Result<Vec<u8>, String> {
        let t = &self.tensors[index];
        if let Some(b) = src.bytes(t.start as u64, t.nbytes) {
            return Ok(b.to_vec());
        }
        let mut v = vec![0u8; t.nbytes];
        src.read_at(t.start as u64, &mut v)?;
        Ok(v)
    }

    /// Check a tensor's shape (ggml order) and return its index.
    pub fn expect(&self, name: &str, dims: &[u64]) -> Result<usize, String> {
        let i = self.find(name)?;
        let t = &self.tensors[i];
        let mut same = t.dims.len() == dims.len();
        if same {
            let mut d = 0;
            while d < dims.len() {
                if t.dims[d] != dims[d] {
                    same = false;
                }
                d += 1;
            }
        }
        if !same {
            return Err(format!("tensor {} has shape {:?}, expected {:?}", name, t.dims, dims));
        }
        Ok(i)
    }
}

/// IEEE half to single, exact for every input (normals, subnormals, inf, NaN).
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h as u32) >> 10) & 0x1f;
    let man = (h as u32) & 0x3ff;
    if exp == 0 {
        if man == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal: value = man * 2^-24.
        let v = (man as f32) * (1.0 / 16777216.0);
        if sign != 0 {
            return -v;
        }
        return v;
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7f80_0000 | (man << 13));
    }
    f32::from_bits(sign | ((exp + 112) << 23) | (man << 13))
}

/// Brain floating-point (bfloat16) to single, matching `ggml_compute_bf16_to_fp32`.
pub fn bf16_to_f32(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}

/// Dequantize one ggml `block_q4_0` (18 bytes -> 32 f32), matching `dequantize_row_q4_0`.
pub fn dequant_q4_0(blk: &[u8], out: &mut [f32]) {
    let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
    let qs = &blk[2..18];
    for j in 0..16 {
        let x0 = (qs[j] & 0x0f) as i32 - 8;
        let x1 = (qs[j] >> 4) as i32 - 8;
        out[j] = (x0 as f32) * d;
        out[j + 16] = (x1 as f32) * d;
    }
}

/// Dequantize one ggml `block_q4_1` (20 bytes -> 32 f32), matching `dequantize_row_q4_1`.
pub fn dequant_q4_1(blk: &[u8], out: &mut [f32]) {
    let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
    let m = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
    let qs = &blk[4..20];
    for j in 0..16 {
        let x0 = (qs[j] & 0x0f) as i32;
        let x1 = (qs[j] >> 4) as i32;
        out[j] = (x0 as f32) * d + m;
        out[j + 16] = (x1 as f32) * d + m;
    }
}

/// Dequantize one ggml `block_q5_0` (22 bytes -> 32 f32), matching `dequantize_row_q5_0`.
pub fn dequant_q5_0(blk: &[u8], out: &mut [f32]) {
    let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
    let qh = u32::from_le_bytes([blk[2], blk[3], blk[4], blk[5]]);
    let qs = &blk[6..22];
    for j in 0..16 {
        let xh_0 = (((qh >> j) << 4) & 0x10) as u8;
        let xh_1 = ((qh >> (j + 12)) & 0x10) as u8;
        let x0 = ((qs[j] & 0x0f) | xh_0) as i32 - 16;
        let x1 = ((qs[j] >> 4) | xh_1) as i32 - 16;
        out[j] = (x0 as f32) * d;
        out[j + 16] = (x1 as f32) * d;
    }
}

/// Dequantize one ggml `block_q5_1` (24 bytes -> 32 f32), matching `dequantize_row_q5_1`.
pub fn dequant_q5_1(blk: &[u8], out: &mut [f32]) {
    let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
    let m = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
    let qh = u32::from_le_bytes([blk[4], blk[5], blk[6], blk[7]]);
    let qs = &blk[8..24];
    for j in 0..16 {
        let xh_0 = (((qh >> j) << 4) & 0x10) as u8;
        let xh_1 = ((qh >> (j + 12)) & 0x10) as u8;
        let x0 = ((qs[j] & 0x0f) | xh_0) as i32;
        let x1 = ((qs[j] >> 4) | xh_1) as i32;
        out[j] = (x0 as f32) * d + m;
        out[j + 16] = (x1 as f32) * d + m;
    }
}

/// Dequantize one ggml `block_q2_K` (84 bytes -> 256 f32), matching `dequantize_row_q2_K`.
pub fn dequant_q2k(blk: &[u8], out: &mut [f32]) {
    let scales = &blk[0..16];
    let qs = &blk[16..80];
    let d = f16_to_f32(u16::from_le_bytes([blk[80], blk[81]]));
    let min = f16_to_f32(u16::from_le_bytes([blk[82], blk[83]]));
    let mut is = 0usize;
    let mut y = 0usize;
    for n in 0..2 {
        let q = &qs[n * 32..(n + 1) * 32];
        let mut shift = 0u32;
        for _ in 0..4 {
            let sc = scales[is];
            is += 1;
            let dl = d * (sc & 0x0f) as f32;
            let ml = min * (sc >> 4) as f32;
            for l in 0..16 {
                out[y] = dl * (((q[l] >> shift) & 3) as i8 as f32) - ml;
                y += 1;
            }
            let sc = scales[is];
            is += 1;
            let dl = d * (sc & 0x0f) as f32;
            let ml = min * (sc >> 4) as f32;
            for l in 0..16 {
                out[y] = dl * (((q[l + 16] >> shift) & 3) as i8 as f32) - ml;
                y += 1;
            }
            shift += 2;
        }
    }
}

/// Dequantize one ggml `block_q3_K` (110 bytes -> 256 f32), matching `dequantize_row_q3_K`.
pub fn dequant_q3k(blk: &[u8], out: &mut [f32]) {
    let hm = &blk[0..32];
    let qs = &blk[32..96];
    let sc_bytes = &blk[96..108];
    let d_all = f16_to_f32(u16::from_le_bytes([blk[108], blk[109]]));

    const KMASK1: u32 = 0x0303_0303;
    const KMASK2: u32 = 0x0f0f_0f0f;
    let a0 = u32::from_le_bytes([sc_bytes[0], sc_bytes[1], sc_bytes[2], sc_bytes[3]]);
    let a1 = u32::from_le_bytes([sc_bytes[4], sc_bytes[5], sc_bytes[6], sc_bytes[7]]);
    let tmp = u32::from_le_bytes([sc_bytes[8], sc_bytes[9], sc_bytes[10], sc_bytes[11]]);
    let aux = [
        (a0 & KMASK2) | ((tmp & KMASK1) << 4),
        (a1 & KMASK2) | (((tmp >> 2) & KMASK1) << 4),
        ((a0 >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4),
        ((a1 >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4),
    ];
    let mut scales = [0i8; 16];
    for (k, &w) in aux.iter().enumerate() {
        let b = w.to_le_bytes();
        for i in 0..4 {
            scales[4 * k + i] = b[i] as i8;
        }
    }

    let mut m: u8 = 1;
    let mut is = 0usize;
    let mut y = 0usize;
    for n in 0..2 {
        let q = &qs[n * 32..(n + 1) * 32];
        let mut shift = 0u32;
        for _ in 0..4 {
            let dl = d_all * (scales[is] as i32 - 32) as f32;
            is += 1;
            for l in 0..16 {
                let qv = ((q[l] >> shift) & 3) as i8 - if (hm[l] & m) != 0 { 0 } else { 4 };
                out[y] = dl * (qv as f32);
                y += 1;
            }
            let dl = d_all * (scales[is] as i32 - 32) as f32;
            is += 1;
            for l in 0..16 {
                let qv = ((q[l + 16] >> shift) & 3) as i8 - if (hm[l + 16] & m) != 0 { 0 } else { 4 };
                out[y] = dl * (qv as f32);
                y += 1;
            }
            shift += 2;
            m = m.wrapping_shl(1);
        }
    }
}

/// Dequantize `bytes` of `dtype` into `out` (whose length must be a multiple
/// of the type's block size and match `bytes.len()`).
pub fn dequant_slice(dtype: u32, bytes: &[u8], out: &mut [f32]) -> Result<(), String> {
    let (qk, bs) = block_info(dtype).ok_or_else(|| format!("type {} not supported", dtype))?;
    let n = out.len();
    if n % qk != 0 || bytes.len() != (n / qk) * bs {
        return Err(format!("dequant_slice: size mismatch for type {}", dtype));
    }
    match dtype {
        TYPE_F32 => {
            for (i, c) in bytes.chunks_exact(4).enumerate() {
                out[i] = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
            }
        }
        TYPE_F16 => {
            for (i, c) in bytes.chunks_exact(2).enumerate() {
                out[i] = f16_to_f32(u16::from_le_bytes([c[0], c[1]]));
            }
        }
        TYPE_BF16 => {
            for (i, c) in bytes.chunks_exact(2).enumerate() {
                out[i] = bf16_to_f32(u16::from_le_bytes([c[0], c[1]]));
            }
        }
        TYPE_Q4_0 => {
            for (blk, dst) in bytes.chunks_exact(18).zip(out.chunks_exact_mut(32)) {
                dequant_q4_0(blk, dst);
            }
        }
        TYPE_Q4_1 => {
            for (blk, dst) in bytes.chunks_exact(20).zip(out.chunks_exact_mut(32)) {
                dequant_q4_1(blk, dst);
            }
        }
        TYPE_Q5_0 => {
            for (blk, dst) in bytes.chunks_exact(22).zip(out.chunks_exact_mut(32)) {
                dequant_q5_0(blk, dst);
            }
        }
        TYPE_Q5_1 => {
            for (blk, dst) in bytes.chunks_exact(24).zip(out.chunks_exact_mut(32)) {
                dequant_q5_1(blk, dst);
            }
        }
        TYPE_Q8_0 => {
            for (blk, dst) in bytes.chunks_exact(34).zip(out.chunks_exact_mut(32)) {
                let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
                for i in 0..32 {
                    dst[i] = d * ((blk[2 + i] as i8) as f32);
                }
            }
        }
        TYPE_Q2_K => {
            for (blk, dst) in bytes.chunks_exact(84).zip(out.chunks_exact_mut(256)) {
                dequant_q2k(blk, dst);
            }
        }
        TYPE_Q3_K => {
            for (blk, dst) in bytes.chunks_exact(110).zip(out.chunks_exact_mut(256)) {
                dequant_q3k(blk, dst);
            }
        }
        TYPE_Q4_K => {
            for (blk, dst) in bytes.chunks_exact(144).zip(out.chunks_exact_mut(256)) {
                crate::kquant::dequant_q4k(blk, dst);
            }
        }
        TYPE_Q5_K => {
            for (blk, dst) in bytes.chunks_exact(176).zip(out.chunks_exact_mut(256)) {
                crate::kquant::dequant_q5k(blk, dst);
            }
        }
        TYPE_Q6_K => {
            for (blk, dst) in bytes.chunks_exact(210).zip(out.chunks_exact_mut(256)) {
                crate::kquant::dequant_q6k(blk, dst);
            }
        }
        _ => return Err(format!("type {} not supported", dtype)),
    }
    Ok(())
}

/// Pack 32 f32 values into one 34-byte ggml `block_q8_0`.
pub fn pack_q8_0_block(vals: &[f32; 32], out: &mut [u8; 34]) {
    let mut amax = 0.0f32;
    for &v in vals {
        let a = v.abs();
        if a > amax {
            amax = a;
        }
    }
    let d_bits = crate::kernels::f32_to_f16(amax / 127.0);
    out[0..2].copy_from_slice(&d_bits.to_le_bytes());
    let d = f16_to_f32(d_bits);
    if d == 0.0 || !d.is_finite() {
        out[2..34].fill(0);
        return;
    }
    let id = 1.0 / d;
    for i in 0..32 {
        out[2 + i] = ((vals[i] * id).round() as i32).clamp(-127, 127) as i8 as u8;
    }
}

/// Append `bytes` of `BF16` converted to `F16` into `out`.
pub fn convert_bf16_to_f16(bytes: &[u8], out: &mut Vec<u8>) {
    out.reserve(bytes.len());
    for c in bytes.chunks_exact(2) {
        let f = bf16_to_f32(u16::from_le_bytes([c[0], c[1]]));
        out.extend_from_slice(&crate::kernels::f32_to_f16(f).to_le_bytes());
    }
}

/// Convert raw `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q2_K`, or `Q3_K` blocks into
/// ggml `Q8_0` blocks (34 bytes per 32 values), appending into `out`.
///
/// `Q4_0` and `Q5_0` preserve their exact f16 scale and integer quants with
/// zero rounding loss. `Q4_1`, `Q5_1`, `Q2_K`, and `Q3_K` dequantize per block
/// on the stack and re-pack each 32-value slice into a Q8_0 block.
pub fn convert_to_q8_0(dtype: u32, bytes: &[u8], out: &mut Vec<u8>) -> Result<(), String> {
    match dtype {
        TYPE_Q4_0 => {
            if bytes.len() % 18 != 0 {
                return Err(String::from("convert_to_q8_0: misaligned Q4_0 bytes"));
            }
            out.reserve((bytes.len() / 18) * 34);
            let mut q8 = [0u8; 34];
            for blk in bytes.chunks_exact(18) {
                q8[0] = blk[0];
                q8[1] = blk[1];
                let qs = &blk[2..18];
                for j in 0..16 {
                    q8[2 + j] = ((qs[j] & 0x0f) as i8 - 8) as u8;
                    q8[2 + j + 16] = ((qs[j] >> 4) as i8 - 8) as u8;
                }
                out.extend_from_slice(&q8);
            }
        }
        TYPE_Q5_0 => {
            if bytes.len() % 22 != 0 {
                return Err(String::from("convert_to_q8_0: misaligned Q5_0 bytes"));
            }
            out.reserve((bytes.len() / 22) * 34);
            let mut q8 = [0u8; 34];
            for blk in bytes.chunks_exact(22) {
                q8[0] = blk[0];
                q8[1] = blk[1];
                let qh = u32::from_le_bytes([blk[2], blk[3], blk[4], blk[5]]);
                let qs = &blk[6..22];
                for j in 0..16 {
                    let xh_0 = (((qh >> j) << 4) & 0x10) as u8;
                    let xh_1 = ((qh >> (j + 12)) & 0x10) as u8;
                    q8[2 + j] = (((qs[j] & 0x0f) | xh_0) as i8 - 16) as u8;
                    q8[2 + j + 16] = (((qs[j] >> 4) | xh_1) as i8 - 16) as u8;
                }
                out.extend_from_slice(&q8);
            }
        }
        TYPE_Q4_1 => {
            if bytes.len() % 20 != 0 {
                return Err(String::from("convert_to_q8_0: misaligned Q4_1 bytes"));
            }
            out.reserve((bytes.len() / 20) * 34);
            let mut tmp = [0.0f32; 32];
            let mut q8 = [0u8; 34];
            for blk in bytes.chunks_exact(20) {
                dequant_q4_1(blk, &mut tmp);
                pack_q8_0_block(&tmp, &mut q8);
                out.extend_from_slice(&q8);
            }
        }
        TYPE_Q5_1 => {
            if bytes.len() % 24 != 0 {
                return Err(String::from("convert_to_q8_0: misaligned Q5_1 bytes"));
            }
            out.reserve((bytes.len() / 24) * 34);
            let mut tmp = [0.0f32; 32];
            let mut q8 = [0u8; 34];
            for blk in bytes.chunks_exact(24) {
                dequant_q5_1(blk, &mut tmp);
                pack_q8_0_block(&tmp, &mut q8);
                out.extend_from_slice(&q8);
            }
        }
        TYPE_Q2_K | TYPE_Q3_K => {
            let bs = if dtype == TYPE_Q2_K { 84 } else { 110 };
            if bytes.len() % bs != 0 {
                return Err(format!("convert_to_q8_0: misaligned type {} bytes", dtype));
            }
            out.reserve((bytes.len() / bs) * 8 * 34);
            let mut tmp = [0.0f32; 256];
            let mut q8 = [0u8; 34];
            let mut sub = [0.0f32; 32];
            for blk in bytes.chunks_exact(bs) {
                if dtype == TYPE_Q2_K {
                    dequant_q2k(blk, &mut tmp);
                } else {
                    dequant_q3k(blk, &mut tmp);
                }
                for g in 0..8 {
                    sub.copy_from_slice(&tmp[g * 32..(g + 1) * 32]);
                    pack_q8_0_block(&sub, &mut q8);
                    out.extend_from_slice(&q8);
                }
            }
        }
        _ => return Err(format!("convert_to_q8_0: unsupported type {}", dtype)),
    }
    Ok(())
}

/// Decode any supported GGUF tensor type into f32 values.
pub fn to_f32(g: &Gguf, src: &dyn TensorSource, index: usize) -> Result<Vec<f32>, String> {
    let t = &g.tensors[index];
    let owned: Vec<u8>;
    let bytes: &[u8] = match src.bytes(t.start as u64, t.nbytes) {
        Some(b) => b,
        None => {
            owned = g.tensor_vec(src, index)?;
            &owned
        }
    };
    let n = t.n_elements();
    let mut out = vec![0.0f32; n];
    dequant_slice(t.dtype, bytes, &mut out).map_err(|_| format!("tensor {}: type {} not supported here", t.name, t.dtype))?;
    Ok(out)
}

/// A 64-bit identity for a model file, for tying saved state to the model
/// that made it: FNV-1a over the header (metadata and tensor table, so the
/// architecture, shapes and types) and 64 samples of 4 KiB spread over the
/// tensor data (so files that differ only in their values differ too).
/// Reads 256 KiB at most.
pub fn model_id(g: &Gguf, src: &dyn TensorSource) -> Result<u64, String> {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut eat = |b: &[u8]| {
        for &x in b {
            h ^= x as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    let mut head = vec![0u8; g.data_start];
    src.read_at(0, &mut head)?;
    eat(&head);
    let data = (g.file_len - g.data_start) as u64;
    let mut buf = vec![0u8; 4096];
    let samples = 64u64;
    let mut i = 0;
    while i < samples && data > 0 {
        let len = (buf.len() as u64).min(data) as usize;
        let off = g.data_start as u64 + (data - len as u64) * i / (samples - 1);
        src.read_at(off, &mut buf[..len])?;
        eat(&buf[..len]);
        i += 1;
    }
    Ok(h)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn halves() {
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xc000), -2.0);
        assert_eq!(f16_to_f32(0x0001), 2f32.powi(-24));
        assert_eq!(f16_to_f32(0x7bff), 65504.0);
        assert!(f16_to_f32(0x7c00).is_infinite());
        assert!(f16_to_f32(0x7e00).is_nan());
    }

    #[test]
    fn rejects_truncated_and_out_of_range() {
        assert!(parse(b"GGUF").is_err());
        // Header with one tensor whose data lies past the end of the file.
        let mut f: Vec<u8> = Vec::new();
        f.extend_from_slice(b"GGUF");
        f.extend_from_slice(&3u32.to_le_bytes());
        f.extend_from_slice(&1u64.to_le_bytes());
        f.extend_from_slice(&0u64.to_le_bytes());
        f.extend_from_slice(&1u64.to_le_bytes());
        f.push(b't');
        f.extend_from_slice(&1u32.to_le_bytes());
        f.extend_from_slice(&1000u64.to_le_bytes());
        f.extend_from_slice(&0u32.to_le_bytes());
        f.extend_from_slice(&0u64.to_le_bytes());
        while f.len() % 32 != 0 {
            f.push(0);
        }
        f.extend_from_slice(&[0u8; 64]);
        let e = parse(&f).err().unwrap();
        assert!(e.contains("outside"), "{}", e);
    }

    #[test]
    fn q5k_gguf_parse_dequant_and_cpu_load() {
        use crate::cpu::{CpuLoader, CpuOps};
        use crate::kernels::{f32_to_f16, PORTABLE};
        use crate::kquant::{dequant_q5k, Q5K_BLOCK, QK_K};
        use crate::load::mat_from;
        use crate::ops::{Act, DType, Ops};
        use crate::par::Serial;
        use std::sync::Arc;

        let (rows, cols) = (64usize, 512usize);
        let nb = rows * cols / QK_K;
        let mut s = 0x5a5a_1234u32;
        let mut next = || {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            s >> 8
        };
        let mut q5_bytes = Vec::with_capacity(nb * Q5K_BLOCK);
        for _ in 0..nb {
            q5_bytes.extend_from_slice(&f32_to_f16((next() % 1000) as f32 * 1e-5 + 1e-5).to_le_bytes());
            q5_bytes.extend_from_slice(&f32_to_f16((next() % 1000) as f32 * 1e-5).to_le_bytes());
            for _ in 0..172 {
                q5_bytes.push((next() & 0xff) as u8);
            }
        }
        assert_eq!(q5_bytes.len(), nb * Q5K_BLOCK);

        // Build a valid GGUF v3 buffer with one TYPE_Q5_K tensor.
        let mut f = Vec::new();
        f.extend_from_slice(b"GGUF");
        f.extend_from_slice(&3u32.to_le_bytes());
        f.extend_from_slice(&1u64.to_le_bytes());
        f.extend_from_slice(&0u64.to_le_bytes());
        let name = b"w.q5k";
        f.extend_from_slice(&(name.len() as u64).to_le_bytes());
        f.extend_from_slice(name);
        f.extend_from_slice(&2u32.to_le_bytes());
        f.extend_from_slice(&(cols as u64).to_le_bytes());
        f.extend_from_slice(&(rows as u64).to_le_bytes());
        f.extend_from_slice(&TYPE_Q5_K.to_le_bytes());
        f.extend_from_slice(&0u64.to_le_bytes());
        while f.len() % 32 != 0 {
            f.push(0);
        }
        f.extend_from_slice(&q5_bytes);

        let g = parse(&f).expect("parse GGUF with Q5_K");
        assert_eq!(g.tensors.len(), 1);
        assert_eq!(g.tensors[0].dtype, TYPE_Q5_K);
        assert_eq!(g.tensors[0].nbytes, nb * Q5K_BLOCK);

        let src = MemSource(f);
        let deq = to_f32(&g, &src, 0).expect("to_f32 Q5_K");
        let mut direct = vec![0.0f32; rows * cols];
        for (i, blk) in q5_bytes.chunks(Q5K_BLOCK).enumerate() {
            dequant_q5k(blk, &mut direct[i * QK_K..(i + 1) * QK_K]);
        }
        assert!(deq.iter().zip(&direct).all(|(a, b)| a.to_bits() == b.to_bits()));

        let par: Arc<dyn crate::par::Parallel> = Arc::new(Serial);
        let mut loader = CpuLoader::new(par.clone());
        let w = mat_from(&g, &src, &mut loader, "w.q5k", &[0], rows, cols).expect("load Q5_K");
        assert_eq!(w.dtype, DType::Q5K);
        let mut ops = CpuOps::new(loader.finish(), &PORTABLE, par);
        let a = ops.arena_create();
        let x: Vec<f32> = (0..2 * cols).map(|i| ((i * 19 % 97) as f32 - 48.0) * 0.02).collect();
        let xb = ops.buffer(a, x.len()).unwrap();
        let ob = ops.buffer(a, 2 * rows).unwrap();
        ops.write(xb, &x).unwrap();
        ops.matmul(xb, &w, None, ob, 2, Act::None, 0.0);
        let mut got = vec![0.0f32; 2 * rows];
        ops.read(ob, &mut got).unwrap();
        ops.arena_free(a);
        // Check tight match against Q8_K-quantized activations x dequantized weights,
        // and overall relative error against unquantized f32 activations.
        let nb_k = cols / QK_K;
        let (mut xq, mut xd, mut xs) = (vec![0u8; nb_k * 2 * QK_K], vec![0.0f32; nb_k * 2], vec![0i32; nb_k * 2 * 16]);
        crate::kquant::quantize_rows_q8k(&x, 2, cols, 2, 0, &mut xq, &mut xd, &mut xs);
        let mut want_f32 = vec![0.0f32; 2 * rows];
        for r in 0..2 {
            for o in 0..rows {
                let mut want_q8 = 0.0f64;
                let mut wf = 0.0f64;
                for c in 0..cols {
                    let xv = (xq[((c / QK_K) * 2 + r) * QK_K + c % QK_K] as i8 as f64) * xd[(c / QK_K) * 2 + r] as f64;
                    want_q8 += xv * direct[o * cols + c] as f64;
                    wf += x[r * cols + c] as f64 * direct[o * cols + c] as f64;
                }
                want_f32[r * rows + o] = wf as f32;
                let gval = got[r * rows + o] as f64;
                assert!((gval - want_q8).abs() <= 1e-4 * (1.0 + want_q8.abs()), "r={} o={}: {} vs {}", r, o, gval, want_q8);
            }
        }
        let err = crate::selftest::rel_err(&want_f32, &got);
        assert!(err < 1e-2, "Q5_K vs f32 rel_err too high: {}", err);
    }

    fn fnv1a_floats(vals: &[f32]) -> u64 {
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for &v in vals {
            for b in v.to_bits().to_le_bytes() {
                h ^= b as u64;
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
        h
    }

    #[test]
    fn extra_quants_match_ggml_c_bit_for_bit() {
        // BF16 exact bit checks matching ggml_compute_bf16_to_fp32.
        assert_eq!(bf16_to_f32(0x0000).to_bits(), 0x0000_0000);
        assert_eq!(bf16_to_f32(0x8000).to_bits(), 0x8000_0000);
        assert_eq!(bf16_to_f32(0x3f80), 1.0);
        assert_eq!(bf16_to_f32(0xc000), -2.0);
        assert_eq!(bf16_to_f32(0x0001).to_bits(), 0x0001_0000);
        assert!(bf16_to_f32(0x7f80).is_infinite() && bf16_to_f32(0x7f80).is_sign_positive());
        assert!(bf16_to_f32(0xff80).is_infinite() && bf16_to_f32(0xff80).is_sign_negative());
        assert!(bf16_to_f32(0x7fc0).is_nan());

        // Exact reference vectors generated by ggml's C dequantize_row_* compiled
        // with -fno-fast-math -ffp-contract=off against ggml-common.h.
        let mut rng_state: u32 = 0x1357_9bdf;
        let mut next_u8 = || -> u8 {
            rng_state = rng_state.wrapping_mul(1664525).wrapping_add(1013904223);
            (rng_state >> 24) as u8
        };
        let scales16: [u16; 8] = [0x3555, 0xb800, 0x2c00, 0x3c00, 0x3100, 0xbc00, 0x2400, 0x0000];
        let mins16: [u16; 8] = [0xb200, 0x3400, 0x0000, 0xb600, 0x2800, 0x3800, 0xb100, 0x2000];

        // Q4_0: 4 blocks (128 floats)
        let mut b40 = Vec::with_capacity(4 * 18);
        for i in 0..4 {
            b40.extend_from_slice(&scales16[i].to_le_bytes());
            for _ in 0..16 {
                b40.push(next_u8());
            }
        }
        let mut y128 = vec![0.0f32; 128];
        dequant_slice(TYPE_Q4_0, &b40, &mut y128).unwrap();
        assert_eq!(fnv1a_floats(&y128), 0x510d_b170_80b4_2049);
        assert_eq!(y128[0].to_bits(), 0x0000_0000);
        assert_eq!(y128[16].to_bits(), 0xbf7f_f000);
        assert_eq!(y128[127].to_bits(), 0x0000_0000);
        // Lossless Q4_0 -> Q8_0 roundtrip (including negative d).
        let mut q8 = Vec::new();
        convert_to_q8_0(TYPE_Q4_0, &b40, &mut q8).unwrap();
        let mut y_q8 = vec![0.0f32; 128];
        dequant_slice(TYPE_Q8_0, &q8, &mut y_q8).unwrap();
        assert!(y128.iter().zip(&y_q8).all(|(a, b)| a.to_bits() == b.to_bits()));

        // Q4_1: 4 blocks (128 floats)
        let mut b41 = Vec::with_capacity(4 * 20);
        for i in 0..4 {
            b41.extend_from_slice(&scales16[i].to_le_bytes());
            b41.extend_from_slice(&mins16[i].to_le_bytes());
            for _ in 0..16 {
                b41.push(next_u8());
            }
        }
        dequant_slice(TYPE_Q4_1, &b41, &mut y128).unwrap();
        assert_eq!(fnv1a_floats(&y128), 0xd546_0bb9_3e9a_9829);
        assert_eq!(y128[0].to_bits(), 0x3f4f_f000);
        assert_eq!(y128[16].to_bits(), 0x4099_f600);
        assert_eq!(y128[127].to_bits(), 0x3fd0_0000);

        // Q5_0: 4 blocks (128 floats)
        let mut b50 = Vec::with_capacity(4 * 22);
        for i in 0..4 {
            b50.extend_from_slice(&scales16[i].to_le_bytes());
            for _ in 0..20 {
                b50.push(next_u8());
            }
        }
        dequant_slice(TYPE_Q5_0, &b50, &mut y128).unwrap();
        assert_eq!(fnv1a_floats(&y128), 0x49bb_d159_744d_ca89);
        assert_eq!(y128[0].to_bits(), 0xc03f_f400);
        assert_eq!(y128[16].to_bits(), 0x402a_a000);
        assert_eq!(y128[127].to_bits(), 0x0000_0000);
        // Lossless Q5_0 -> Q8_0 roundtrip (including negative d).
        q8.clear();
        convert_to_q8_0(TYPE_Q5_0, &b50, &mut q8).unwrap();
        dequant_slice(TYPE_Q8_0, &q8, &mut y_q8).unwrap();
        assert!(y128.iter().zip(&y_q8).all(|(a, b)| a.to_bits() == b.to_bits()));

        // Q5_1: 4 blocks (128 floats)
        let mut b51 = Vec::with_capacity(4 * 24);
        for i in 0..4 {
            b51.extend_from_slice(&scales16[i].to_le_bytes());
            b51.extend_from_slice(&mins16[i].to_le_bytes());
            for _ in 0..20 {
                b51.push(next_u8());
            }
        }
        dequant_slice(TYPE_Q5_1, &b51, &mut y128).unwrap();
        assert_eq!(fnv1a_floats(&y128), 0x7bb8_04d9_e0e5_24ae);
        assert_eq!(y128[0].to_bits(), 0x40b9_f400);
        assert_eq!(y128[16].to_bits(), 0x4099_f600);
        assert_eq!(y128[127].to_bits(), 0x414a_0000);

        // Q2_K: 2 super-blocks (512 floats)
        let mut b2k = Vec::with_capacity(2 * 84);
        for i in 0..2 {
            for _ in 0..80 {
                b2k.push(next_u8());
            }
            b2k.extend_from_slice(&scales16[i].to_le_bytes());
            b2k.extend_from_slice(&mins16[i].to_le_bytes());
        }
        let mut y512 = vec![0.0f32; 512];
        dequant_slice(TYPE_Q2_K, &b2k, &mut y512).unwrap();
        assert_eq!(fnv1a_floats(&y512), 0x09c2_974d_c3ce_29ad);
        assert_eq!(y512[0].to_bits(), 0x3fff_f000);
        assert_eq!(y512[128].to_bits(), 0x4028_0000);
        assert_eq!(y512[511].to_bits(), 0xc17c_0000);

        // Q3_K: 2 super-blocks (512 floats)
        let mut b3k = Vec::with_capacity(2 * 110);
        for i in 0..2 {
            for _ in 0..108 {
                b3k.push(next_u8());
            }
            b3k.extend_from_slice(&scales16[i].to_le_bytes());
        }
        dequant_slice(TYPE_Q3_K, &b3k, &mut y512).unwrap();
        assert_eq!(fnv1a_floats(&y512), 0xb3f7_5363_bdbf_3eaa);
        assert_eq!(y512[0].to_bits(), 0x411f_f600);
        assert_eq!(y512[128].to_bits(), 0xc0d5_4800);
        assert_eq!(y512[511].to_bits(), 0x8000_0000);
    }

    fn build_gguf(tensors: &[(&str, &[u64], u32, &[u8])]) -> Vec<u8> {
        let mut f = Vec::new();
        f.extend_from_slice(b"GGUF");
        f.extend_from_slice(&3u32.to_le_bytes());
        f.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        f.extend_from_slice(&0u64.to_le_bytes());
        let mut off = 0u64;
        for (name, dims, dtype, data) in tensors {
            let nb = name.as_bytes();
            f.extend_from_slice(&(nb.len() as u64).to_le_bytes());
            f.extend_from_slice(nb);
            f.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in *dims {
                f.extend_from_slice(&d.to_le_bytes());
            }
            f.extend_from_slice(&dtype.to_le_bytes());
            f.extend_from_slice(&off.to_le_bytes());
            let padded = (data.len() as u64 + 31) / 32 * 32;
            off += padded;
        }
        while f.len() % 32 != 0 {
            f.push(0);
        }
        for (_, _, _, data) in tensors {
            f.extend_from_slice(data);
            while f.len() % 32 != 0 {
                f.push(0);
            }
        }
        f
    }

    fn make_quant_bytes(dtype: u32, n: usize, seed: u32) -> Vec<u8> {
        use crate::kernels::f32_to_f16;
        let mut s = seed;
        let mut next = || -> u32 {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            s >> 8
        };
        let mut bytes = Vec::new();
        match dtype {
            TYPE_BF16 => {
                for _ in 0..n {
                    let v = ((next() % 2001) as f32 - 1000.0) * 1e-3;
                    let bf = (v.to_bits() >> 16) as u16;
                    bytes.extend_from_slice(&bf.to_le_bytes());
                }
            }
            TYPE_Q4_0 => {
                for _ in 0..n / 32 {
                    let d = ((next() % 200) as f32 - 100.0) * 5e-4;
                    bytes.extend_from_slice(&f32_to_f16(d).to_le_bytes());
                    for _ in 0..16 {
                        bytes.push((next() & 0xff) as u8);
                    }
                }
            }
            TYPE_Q4_1 => {
                for _ in 0..n / 32 {
                    let d = (next() % 100) as f32 * 5e-4 + 1e-4;
                    let m = ((next() % 200) as f32 - 100.0) * 1e-3;
                    bytes.extend_from_slice(&f32_to_f16(d).to_le_bytes());
                    bytes.extend_from_slice(&f32_to_f16(m).to_le_bytes());
                    for _ in 0..16 {
                        bytes.push((next() & 0xff) as u8);
                    }
                }
            }
            TYPE_Q5_0 => {
                for _ in 0..n / 32 {
                    let d = ((next() % 200) as f32 - 100.0) * 2.5e-4;
                    bytes.extend_from_slice(&f32_to_f16(d).to_le_bytes());
                    for _ in 0..20 {
                        bytes.push((next() & 0xff) as u8);
                    }
                }
            }
            TYPE_Q5_1 => {
                for _ in 0..n / 32 {
                    let d = (next() % 100) as f32 * 2.5e-4 + 1e-4;
                    let m = ((next() % 200) as f32 - 100.0) * 1e-3;
                    bytes.extend_from_slice(&f32_to_f16(d).to_le_bytes());
                    bytes.extend_from_slice(&f32_to_f16(m).to_le_bytes());
                    for _ in 0..20 {
                        bytes.push((next() & 0xff) as u8);
                    }
                }
            }
            TYPE_Q2_K => {
                for _ in 0..n / 256 {
                    for _ in 0..80 {
                        bytes.push((next() & 0xff) as u8);
                    }
                    let d = (next() % 100) as f32 * 1e-4 + 1e-4;
                    let dm = (next() % 100) as f32 * 1e-4;
                    bytes.extend_from_slice(&f32_to_f16(d).to_le_bytes());
                    bytes.extend_from_slice(&f32_to_f16(dm).to_le_bytes());
                }
            }
            TYPE_Q3_K => {
                for _ in 0..n / 256 {
                    for _ in 0..108 {
                        bytes.push((next() & 0xff) as u8);
                    }
                    let d = (next() % 100) as f32 * 5e-5 + 5e-5;
                    bytes.extend_from_slice(&f32_to_f16(d).to_le_bytes());
                }
            }
            _ => unreachable!(),
        }
        bytes
    }

    #[test]
    fn extra_quants_load_and_fallbacks() {
        use crate::cohere::HostRows;
        use crate::cpu::{CpuLoader, CpuOps};
        use crate::kernels::PORTABLE;
        use crate::load::{host, mat, mat_from, vecw};
        use crate::ops::{Act, DType, Ops};
        use crate::par::Serial;
        use std::sync::Arc;

        let types = [
            (TYPE_BF16, DType::F16, 1e-3f32),
            (TYPE_Q4_0, DType::Q8_0, 1.5e-2),
            (TYPE_Q4_1, DType::Q8_0, 2e-2),
            (TYPE_Q5_0, DType::Q8_0, 1.5e-2),
            (TYPE_Q5_1, DType::Q8_0, 2e-2),
            (TYPE_Q2_K, DType::Q8_0, 2e-2),
            (TYPE_Q3_K, DType::Q8_0, 2e-2),
        ];

        for (ti, &(dtype, want_dt, tol)) in types.iter().enumerate() {
            let (rows, cols) = (64usize, 256usize);
            let w_bytes = make_quant_bytes(dtype, rows * cols, 0x1000 + ti as u32 * 97);
            let q_bytes = make_quant_bytes(dtype, 32 * cols, 0x2000 + ti as u32 * 97);
            let k_bytes = make_quant_bytes(dtype, 32 * cols, 0x3000 + ti as u32 * 97);
            let v_bytes = make_quant_bytes(dtype, 32 * cols, 0x4000 + ti as u32 * 97);
            let b_bytes = make_quant_bytes(dtype, 256, 0x5000 + ti as u32 * 97);
            // Odd/non-multiple-of-32 matrix to exercise F32 fallback.
            let (fb_rows, fb_cols) = if dtype == TYPE_BF16 { (16usize, 9usize) } else { (32usize, 16usize) };
            let fb_bytes = make_quant_bytes(dtype, fb_rows * fb_cols, 0x6000 + ti as u32 * 97);

            let raw = build_gguf(&[
                ("w", &[cols as u64, rows as u64], dtype, &w_bytes),
                ("q", &[cols as u64, 32], dtype, &q_bytes),
                ("k", &[cols as u64, 32], dtype, &k_bytes),
                ("v", &[cols as u64, 32], dtype, &v_bytes),
                ("b", &[256], dtype, &b_bytes),
                ("fb", &[fb_cols as u64, fb_rows as u64], dtype, &fb_bytes),
            ]);
            let g = parse(&raw).unwrap();
            let src = MemSource(raw);

            // vecw, host, HostRows
            let h = host(&g, &src, "b", &[256]).unwrap();
            assert_eq!(h.len(), 256);
            let hr = HostRows::from_gguf(&g, &src, "w", rows, cols).unwrap();
            let w_f32 = to_f32(&g, &src, 0).unwrap();
            let mut row_buf = vec![0.0f32; cols];
            hr.row(7, &mut row_buf);
            assert!(row_buf.iter().zip(&w_f32[7 * cols..8 * cols]).all(|(a, b)| a.to_bits() == b.to_bits()));

            // Also verify HostRows when cols is not a multiple of block size (Q2_K/Q3_K with cols=16)
            let hr_fb = HostRows::from_gguf(&g, &src, "fb", fb_rows, fb_cols).unwrap();
            let fb_f32 = to_f32(&g, &src, 5).unwrap();
            let mut fb_row = vec![0.0f32; fb_cols];
            hr_fb.row(3, &mut fb_row);
            assert!(fb_row.iter().zip(&fb_f32[3 * fb_cols..4 * fb_cols]).all(|(a, b)| a.to_bits() == b.to_bits()));

            let par: Arc<dyn crate::par::Parallel> = Arc::new(Serial);
            let mut loader = CpuLoader::new(par.clone());
            let w = mat(&g, &src, &mut loader, "w", &[cols as u64, rows as u64], rows, cols).unwrap();
            assert_eq!(w.dtype, want_dt, "dtype {} loaded as {:?}", dtype, w.dtype);
            let qkv = mat_from(&g, &src, &mut loader, "qkv", &[1, 2, 3], 96, cols).unwrap();
            assert_eq!(qkv.dtype, want_dt);
            let _vb = vecw(&g, &src, &mut loader, "b", 256).unwrap();
            let fb = mat(&g, &src, &mut loader, "fb", &[fb_cols as u64, fb_rows as u64], fb_rows, fb_cols).unwrap();
            assert_eq!(fb.dtype, DType::F32, "fallback dtype {} loaded as {:?}", dtype, fb.dtype);

            let mut ops = CpuOps::new(loader.finish(), &PORTABLE, par);
            let a = ops.arena_create();
            let m = 4usize;
            let x: Vec<f32> = (0..m * cols).map(|i| ((i * 23 % 97) as f32 - 48.0) * 0.02).collect();
            let xb = ops.buffer(a, x.len()).unwrap();
            let ob = ops.buffer(a, m * rows).unwrap();
            ops.write(xb, &x).unwrap();
            ops.matmul(xb, &w, None, ob, m, Act::None, 0.0);
            let mut got = vec![0.0f32; m * rows];
            ops.read(ob, &mut got).unwrap();

            let mut want = vec![0.0f32; m * rows];
            for r in 0..m {
                for o in 0..rows {
                    let mut sum = 0.0f64;
                    for c in 0..cols {
                        sum += x[r * cols + c] as f64 * w_f32[o * cols + c] as f64;
                    }
                    want[r * rows + o] = sum as f32;
                }
            }
            let err = crate::selftest::rel_err(&want, &got);
            assert!(err < tol, "dtype {} CPU matmul rel_err {} >= {}", dtype, err, tol);

            // Check stacked QKV matmul too.
            let qkv_ob = ops.buffer(a, m * 96).unwrap();
            ops.matmul(xb, &qkv, None, qkv_ob, m, Act::None, 0.0);
            let mut qkv_got = vec![0.0f32; m * 96];
            ops.read(qkv_ob, &mut qkv_got).unwrap();
            let mut qkv_w = to_f32(&g, &src, 1).unwrap();
            qkv_w.extend_from_slice(&to_f32(&g, &src, 2).unwrap());
            qkv_w.extend_from_slice(&to_f32(&g, &src, 3).unwrap());
            let mut qkv_want = vec![0.0f32; m * 96];
            for r in 0..m {
                for o in 0..96 {
                    let mut sum = 0.0f64;
                    for c in 0..cols {
                        sum += x[r * cols + c] as f64 * qkv_w[o * cols + c] as f64;
                    }
                    qkv_want[r * 96 + o] = sum as f32;
                }
            }
            let qkv_err = crate::selftest::rel_err(&qkv_want, &qkv_got);
            assert!(qkv_err < tol, "dtype {} stacked QKV rel_err {} >= {}", dtype, qkv_err, tol);

            // Check F32 fallback matmul.
            let xfb: Vec<f32> = (0..m * fb_cols).map(|i| ((i * 13 % 41) as f32 - 20.0) * 0.05).collect();
            let xfbb = ops.buffer(a, xfb.len()).unwrap();
            let ofbb = ops.buffer(a, m * fb_rows).unwrap();
            ops.write(xfbb, &xfb).unwrap();
            ops.matmul(xfbb, &fb, None, ofbb, m, Act::None, 0.0);
            let mut fb_got = vec![0.0f32; m * fb_rows];
            ops.read(ofbb, &mut fb_got).unwrap();
            let mut fb_want = vec![0.0f32; m * fb_rows];
            for r in 0..m {
                for o in 0..fb_rows {
                    let mut sum = 0.0f64;
                    for c in 0..fb_cols {
                        sum += xfb[r * fb_cols + c] as f64 * fb_f32[o * fb_cols + c] as f64;
                    }
                    fb_want[r * fb_rows + o] = sum as f32;
                }
            }
            let fb_err = crate::selftest::rel_err(&fb_want, &fb_got);
            assert!(fb_err < 1e-5, "dtype {} fallback rel_err {} >= 1e-5", dtype, fb_err);
            ops.arena_free(a);
        }
    }
}
