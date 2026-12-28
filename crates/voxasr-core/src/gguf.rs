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
pub const TYPE_Q8_0: u32 = 8;
pub const TYPE_Q4_K: u32 = 12;
pub const TYPE_Q5_K: u32 = 13;
pub const TYPE_Q6_K: u32 = 14;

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

/// Bytes taken by `n` elements of `dtype`, or None if unsupported/overflow.
pub fn type_size(dtype: u32, n: u64) -> Option<u64> {
    match dtype {
        TYPE_F32 => n.checked_mul(4),
        TYPE_F16 => n.checked_mul(2),
        TYPE_Q8_0 => {
            if n % 32 != 0 {
                None
            } else {
                (n / 32).checked_mul(34)
            }
        }
        TYPE_Q4_K | TYPE_Q5_K | TYPE_Q6_K => {
            if n % 256 != 0 {
                None
            } else {
                let bs = match dtype {
                    TYPE_Q4_K => 144,
                    TYPE_Q5_K => 176,
                    _ => 210,
                };
                (n / 256).checked_mul(bs)
            }
        }
        _ => None,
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

/// Decode a tensor of F32, F16, Q8_0, Q4_K, Q5_K or Q6_K into f32 values.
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
    let mut out: Vec<f32> = Vec::with_capacity(n);
    if t.dtype == TYPE_F32 {
        let mut i = 0;
        while i < n {
            let b = 4 * i;
            let bits = (bytes[b] as u32)
                | ((bytes[b + 1] as u32) << 8)
                | ((bytes[b + 2] as u32) << 16)
                | ((bytes[b + 3] as u32) << 24);
            out.push(f32::from_bits(bits));
            i += 1;
        }
    } else if t.dtype == TYPE_F16 {
        let mut i = 0;
        while i < n {
            let b = 2 * i;
            out.push(f16_to_f32((bytes[b] as u16) | ((bytes[b + 1] as u16) << 8)));
            i += 1;
        }
    } else if t.dtype == TYPE_Q8_0 {
        let mut blk = 0;
        while blk < n / 32 {
            let b = 34 * blk;
            let d = f16_to_f32((bytes[b] as u16) | ((bytes[b + 1] as u16) << 8));
            let mut i = 0;
            while i < 32 {
                out.push(d * ((bytes[b + 2 + i] as i8) as f32));
                i += 1;
            }
            blk += 1;
        }
    } else if t.dtype == TYPE_Q4_K || t.dtype == TYPE_Q5_K || t.dtype == TYPE_Q6_K {
        let bs = match t.dtype {
            TYPE_Q4_K => 144,
            TYPE_Q5_K => 176,
            _ => 210,
        };
        out.resize(n, 0.0);
        let mut blk = 0;
        while blk < n / 256 {
            let src = &bytes[bs * blk..bs * (blk + 1)];
            let dst = &mut out[256 * blk..256 * (blk + 1)];
            match t.dtype {
                TYPE_Q4_K => crate::kquant::dequant_q4k(src, dst),
                TYPE_Q5_K => crate::kquant::dequant_q5k(src, dst),
                _ => crate::kquant::dequant_q6k(src, dst),
            }
            blk += 1;
        }
    } else {
        return Err(format!("tensor {}: type {} not supported here", t.name, t.dtype));
    }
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
}
