//! GGUF reader. Written from the GGUF format description in ggml's docs
//! (docs/gguf.md): a header, key/value metadata, tensor infos, then an
//! aligned data section.
//!
//! Every read goes through `Cursor`, which checks the remaining length before
//! it takes bytes, and `parse` checks that each tensor's byte range lies
//! inside the file before returning it. Nothing downstream reads tensor data
//! except through `Gguf::tensor_bytes`, which slices with those checked
//! ranges.

pub const TYPE_F32: u32 = 0;
pub const TYPE_F16: u32 = 1;
pub const TYPE_Q8_0: u32 = 8;

pub enum Value {
    UInt(u64),
    Int(i64),
    Float(f64),
    Bool(bool),
    Str(String),
    Arr(Vec<Value>),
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

pub struct Gguf {
    /// The whole file, or (when `lazy`) only a prefix that holds the header.
    pub data: Vec<u8>,
    pub lazy: bool,
    pub path: String,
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
                let mut items: Vec<Value> = Vec::with_capacity(n as usize);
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
        _ => None,
    }
}

/// Parse `data`, which is the whole file of `file_len` bytes or a prefix of
/// it that holds the header (then reads go to `path`).
pub fn parse_prefix(data: Vec<u8>, file_len: usize, path: &str) -> Result<Gguf, String> {
    let lazy = data.len() < file_len;
    let mut g = parse_inner(data, file_len)?;
    g.lazy = lazy;
    g.path = String::from(path);
    Ok(g)
}

pub fn parse(data: Vec<u8>) -> Result<Gguf, String> {
    let n = data.len();
    parse_inner(data, n)
}

/// Open a GGUF file reading only its header; tensor data is read on demand.
pub fn open(path: &str) -> Result<Gguf, String> {
    use std::io::Read;
    let mut f = match std::fs::File::open(path) {
        Ok(f) => f,
        Err(e) => return Err(format!("cannot open {}: {}", path, e)),
    };
    let file_len = match f.metadata() {
        Ok(m) => m.len() as usize,
        Err(e) => return Err(format!("cannot stat {}: {}", path, e)),
    };
    let mut want: usize = 1 << 20;
    let mut buf: Vec<u8> = Vec::new();
    loop {
        if want > file_len {
            want = file_len;
        }
        let have = buf.len();
        buf.resize(want, 0);
        if let Err(e) = f.read_exact(&mut buf[have..want]) {
            return Err(format!("cannot read {}: {}", path, e));
        }
        match parse_prefix(buf.clone(), file_len, path) {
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

fn parse_inner(data: Vec<u8>, file_len_total: usize) -> Result<Gguf, String> {
    let mut keys: Vec<String> = Vec::new();
    let mut values: Vec<Value> = Vec::new();
    let mut infos: Vec<TensorInfo> = Vec::new();
    let mut alignment: u64 = 32;
    let header_end;
    let data_start_out: usize;
    {
        let mut c = Cursor { buf: &data, pos: 0 };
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
    Ok(Gguf { data, lazy: false, path: String::new(), file_len: file_len_total, data_start: data_start_out, keys, values, tensors: infos })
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
            _ => Err(format!("missing integer array {}", key)),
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

    /// The tensor's bytes, from memory or (lazy) from the file. The range
    /// was checked against the file in `parse`.
    pub fn tensor_vec(&self, index: usize) -> Result<Vec<u8>, String> {
        if !self.lazy {
            let b = self.tensor_bytes(index);
            let mut v: Vec<u8> = Vec::with_capacity(b.len());
            for &x in b {
                v.push(x);
            }
            return Ok(v);
        }
        use std::io::{Read, Seek, SeekFrom};
        let t = &self.tensors[index];
        let mut f = match std::fs::File::open(&self.path) {
            Ok(f) => f,
            Err(e) => return Err(format!("cannot open {}: {}", self.path, e)),
        };
        if let Err(e) = f.seek(SeekFrom::Start(t.start as u64)) {
            return Err(format!("seek: {}", e));
        }
        let mut v = vec![0u8; t.nbytes];
        if let Err(e) = f.read_exact(&mut v) {
            return Err(format!("read: {}", e));
        }
        Ok(v)
    }

    /// The tensor's bytes in memory (not lazy). The range was checked in `parse`.
    pub fn tensor_bytes(&self, index: usize) -> &[u8] {
        let t = &self.tensors[index];
        let (_, rest) = self.data.split_at(t.start);
        let (bytes, _) = rest.split_at(t.nbytes);
        bytes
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

/// Decode a tensor of F32 or F16 into f32 values.
pub fn to_f32(g: &Gguf, index: usize) -> Result<Vec<f32>, String> {
    let t = &g.tensors[index];
    let owned: Vec<u8> = if g.lazy { g.tensor_vec(index)? } else { Vec::new() };
    let bytes: &[u8] = if g.lazy { &owned } else { g.tensor_bytes(index) };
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
    } else {
        return Err(format!("tensor {}: type {} not supported here", t.name, t.dtype));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn halves() {
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xc000), -2.0);
        assert_eq!(f16_to_f32(0x0001), 5.960464477539063e-8);
        assert_eq!(f16_to_f32(0x7bff), 65504.0);
        assert!(f16_to_f32(0x7c00).is_infinite());
        assert!(f16_to_f32(0x7e00).is_nan());
    }

    #[test]
    fn rejects_truncated_and_out_of_range() {
        assert!(parse(b"GGUF".to_vec()).is_err());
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
        let e = parse(f).err().unwrap();
        assert!(e.contains("outside"), "{}", e);
    }
}
