//! RIFF/WAVE reader for 16 kHz mono 16-bit PCM. Walks chunks in any order
//! (ffmpeg writes a LIST chunk before data) and clamps a data size that runs
//! past the end of the file, as an unfinalized recording leaves.

fn le16(b: &[u8], at: usize) -> u32 {
    (b[at] as u32) | ((b[at + 1] as u32) << 8)
}

fn le32(b: &[u8], at: usize) -> u32 {
    le16(b, at) | (le16(b, at + 2) << 16)
}

pub fn parse(bytes: &[u8]) -> Result<Vec<f32>, String> {
    if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(String::from("not a RIFF/WAVE file"));
    }
    let mut pos: usize = 12;
    let mut fmt_ok = false;
    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = le32(bytes, pos + 4) as usize;
        let body = pos + 8;
        if id == b"fmt " {
            if size < 16 || body + 16 > bytes.len() {
                return Err(String::from("short fmt chunk"));
            }
            let format = le16(bytes, body);
            let channels = le16(bytes, body + 2);
            let rate = le32(bytes, body + 4);
            let bits = le16(bytes, body + 14);
            if format != 1 || channels != 1 || rate != 16000 || bits != 16 {
                return Err(format!(
                    "need 16 kHz mono 16-bit PCM, got format {} channels {} rate {} bits {}",
                    format, channels, rate, bits
                ));
            }
            fmt_ok = true;
        } else if id == b"data" {
            if !fmt_ok {
                return Err(String::from("data chunk before fmt chunk"));
            }
            let avail = bytes.len() - body;
            let mut n = size;
            if n > avail {
                n = avail;
            }
            let count = n / 2;
            let mut out: Vec<f32> = Vec::with_capacity(count);
            let mut i = 0;
            while i < count {
                let v = le16(bytes, body + 2 * i) as u16 as i16;
                out.push((v as f32) / 32768.0);
                i += 1;
            }
            return Ok(out);
        }
        let step = 8 + size + (size & 1);
        if step > bytes.len() - pos {
            break;
        }
        pos += step;
    }
    Err(String::from("no data chunk"))
}
