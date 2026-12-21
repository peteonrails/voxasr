//! OpenAI Whisper from whisper.cpp's legacy ggml `.bin` files: the file
//! reader, the vocabulary and its special tokens, the model definition
//! (encoder and decoder written against [`Ops`]) and its buffer plans.
//! The decoding (whisper.cpp's `whisper_full`) is in `whisper_decode`, the
//! log-mel frontend in `whisper_mel`.
//!
//! File layout, tensor names and special-token numbering follow
//! `whisper_model_load` in whisper.cpp v1.8.3 (MIT, ggml-org); the graphs
//! follow its `whisper_build_graph_conv/encoder/cross/decoder`:
//!
//! ```text
//! encoder: x = gelu(conv1(mel)); x = gelu(conv2_stride2(x)) + P_enc
//!          per layer: x += Attn(LN x); x += W2 gelu(W1 LN x)
//!          out = LN_post x;   per decoder layer: K|V = [Wk; Wv] out + [0; bv]
//! decoder: x = E[tok] + P_dec[pos]
//!          per layer: x += SelfAttn(LN x)   (causal, K|V cached)
//!                     x += CrossAttn(LN x)  (over the encoder's K|V)
//!                     x += W2 gelu(W1 LN x)
//!          logits = E . LN x                (the head is the token embedding)
//! ```
//!
//! Keys carry no bias; attention scores are scaled by 1/sqrt(64) (whisper.cpp
//! scales the queries and keys by 64^-1/4 each); LayerNorm eps is 1e-5;
//! GELU is the tanh approximation.

use crate::conformer::Norm;
use crate::gguf::{self, Gguf, TensorInfo, TensorSource, Value};
use crate::load::{mat_from, vecw};
use crate::ops::{Act, ArenaId, Buf, EngineError, Ops, Weight, WeightSink};
use std::collections::HashMap;

/// "ggml" as whisper.cpp writes it (a little-endian u32).
pub const GGML_FILE_MAGIC: u32 = 0x6767_6d6c;
const EPS: f32 = 1e-5;
/// The longest dimension or count the reader accepts, so no size overflows.
const MAX_DIM: u64 = 1 << 24;

/// Whether a file starting with `head` is a legacy ggml model.
pub fn is_ggml_bin(head: &[u8]) -> bool {
    head.len() >= 4 && u32::from_le_bytes([head[0], head[1], head[2], head[3]]) == GGML_FILE_MAGIC
}

#[derive(Clone, Copy, Debug)]
pub struct Hparams {
    pub n_vocab: usize,
    pub n_audio_ctx: usize,
    pub n_audio_state: usize,
    pub n_audio_head: usize,
    pub n_audio_layer: usize,
    pub n_text_ctx: usize,
    pub n_text_state: usize,
    pub n_text_head: usize,
    pub n_text_layer: usize,
    pub n_mels: usize,
    /// The file's weight type (ggml ftype, quantization version removed).
    pub ftype: usize,
}

/// What the file holds besides tensor data.
pub struct Header {
    pub hp: Hparams,
    /// The mel filterbank, `[n_mel][n_fft]` with n_fft = 201.
    pub filters: Vec<f32>,
    pub filter_n_mel: usize,
    pub filter_n_fft: usize,
    /// The tokens the file lists, as bytes.
    pub file_vocab: Vec<Vec<u8>>,
    /// The tensor table (and a few keys), shaped like a GGUF header so the
    /// shared loaders and `gguf::model_id` work on it.
    pub g: Gguf,
}

struct Cur<'a> {
    b: &'a [u8],
    pos: usize,
}

impl<'a> Cur<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        if n > self.b.len() || self.pos > self.b.len() - n {
            return Err(format!("whisper: truncated at byte {}", self.pos));
        }
        let s = self.pos;
        self.pos += n;
        Ok(&self.b[s..s + n])
    }
    fn i32(&mut self) -> Result<i32, String> {
        let b = self.take(4)?;
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }
    fn count(&mut self, what: &str) -> Result<usize, String> {
        let v = self.i32()?;
        if v < 0 || v as u64 > MAX_DIM {
            return Err(format!("whisper: {} out of range: {}", what, v));
        }
        Ok(v as usize)
    }
}

/// ggml type ids, block size in values and in bytes.
fn ggml_type(t: i32) -> Option<(u32, usize, usize)> {
    match t {
        0 => Some((gguf::TYPE_F32, 1, 4)),
        1 => Some((gguf::TYPE_F16, 1, 2)),
        2 => Some((2, 32, 18)),
        3 => Some((3, 32, 20)),
        6 => Some((6, 32, 22)),
        7 => Some((7, 32, 24)),
        8 => Some((gguf::TYPE_Q8_0, 32, 34)),
        _ => None,
    }
}

fn header_part(b: &[u8]) -> Result<(Hparams, Vec<f32>, usize, usize, Vec<Vec<u8>>, usize), String> {
    let mut c = Cur { b, pos: 0 };
    let magic = c.take(4)?;
    if !is_ggml_bin(magic) {
        return Err(String::from("not a ggml model file (bad magic)"));
    }
    let n_vocab = c.count("n_vocab")?;
    let n_audio_ctx = c.count("n_audio_ctx")?;
    let n_audio_state = c.count("n_audio_state")?;
    let n_audio_head = c.count("n_audio_head")?;
    let n_audio_layer = c.count("n_audio_layer")?;
    let n_text_ctx = c.count("n_text_ctx")?;
    let n_text_state = c.count("n_text_state")?;
    let n_text_head = c.count("n_text_head")?;
    let n_text_layer = c.count("n_text_layer")?;
    let n_mels = c.count("n_mels")?;
    let ftype = c.count("ftype")? % 1000;
    let hp = Hparams { n_vocab, n_audio_ctx, n_audio_state, n_audio_head, n_audio_layer, n_text_ctx, n_text_state, n_text_head, n_text_layer, n_mels, ftype };
    if n_audio_head == 0 || n_text_head == 0 || n_audio_state % n_audio_head != 0 || n_text_state % n_text_head != 0 || n_audio_state != n_text_state {
        return Err(String::from("whisper: bad hyperparameters"));
    }
    if n_audio_layer == 0 || n_text_layer == 0 || n_audio_layer > 1024 || n_text_layer > 1024 || n_vocab < 51864 {
        return Err(String::from("whisper: bad hyperparameters"));
    }
    let fm = c.count("filter n_mel")?;
    let ff = c.count("filter n_fft")?;
    if fm != n_mels || ff != crate::whisper_mel::N_FFT / 2 + 1 {
        return Err(String::from("whisper: unexpected mel filter shape"));
    }
    let raw = c.take(fm * ff * 4)?;
    let mut filters = Vec::with_capacity(fm * ff);
    for q in raw.as_chunks::<4>().0 {
        filters.push(f32::from_le_bytes(*q));
    }
    let nv = c.count("vocabulary size")?;
    let mut file_vocab = Vec::with_capacity(nv);
    for _ in 0..nv {
        let len = c.count("token length")?;
        file_vocab.push(c.take(len)?.to_vec());
    }
    Ok((hp, filters, fm, ff, file_vocab, c.pos))
}

/// Read a legacy ggml model's header, vocabulary and tensor table.
pub fn read_header(src: &dyn TensorSource) -> Result<Header, String> {
    let file_len = src.len() as usize;
    let mut want = (1usize << 20).min(file_len);
    let mut buf: Vec<u8> = Vec::new();
    let (hp, filters, fm, ff, file_vocab, data_start) = loop {
        let have = buf.len();
        buf.resize(want, 0);
        src.read_at(have as u64, &mut buf[have..want])?;
        match header_part(&buf) {
            Ok(r) => break r,
            Err(e) => {
                if want == file_len || !e.contains("truncated") {
                    return Err(e);
                }
                want = (want * 2).min(file_len);
            }
        }
    };
    // The tensor table: each entry's header, then its data, to the end.
    let mut tensors: Vec<TensorInfo> = Vec::new();
    let mut pos = data_start;
    let mut head = [0u8; 12 + 16];
    while pos < file_len {
        if file_len - pos < 12 {
            return Err(format!("whisper: truncated tensor header at byte {}", pos));
        }
        src.read_at(pos as u64, &mut head[..12])?;
        let mut c = Cur { b: &head[..12], pos: 0 };
        let n_dims = c.i32()?;
        let name_len = c.i32()?;
        let ttype = c.i32()?;
        if !(1..=4).contains(&n_dims) || !(1..=256).contains(&name_len) {
            return Err(format!("whisper: bad tensor header at byte {}", pos));
        }
        let (n_dims, name_len) = (n_dims as usize, name_len as usize);
        let Some((dtype, blk, blk_bytes)) = ggml_type(ttype) else {
            return Err(format!("whisper: unsupported tensor type {} at byte {}", ttype, pos));
        };
        let rest = 4 * n_dims + name_len;
        if file_len - pos - 12 < rest {
            return Err(format!("whisper: truncated tensor header at byte {}", pos));
        }
        let mut tail = vec![0u8; rest];
        src.read_at((pos + 12) as u64, &mut tail)?;
        let mut c = Cur { b: &tail, pos: 0 };
        let mut dims: Vec<u64> = Vec::with_capacity(n_dims);
        let mut n: u64 = 1;
        for _ in 0..n_dims {
            let d = c.i32()?;
            if d <= 0 || d as u64 > MAX_DIM {
                return Err(format!("whisper: bad tensor dimension at byte {}", pos));
            }
            n = n.saturating_mul(d as u64);
            dims.push(d as u64);
        }
        let name = String::from_utf8(c.take(name_len)?.to_vec()).map_err(|_| String::from("whisper: tensor name is not UTF-8"))?;
        if n > (1u64 << 34) || dims[0] % blk as u64 != 0 {
            return Err(format!("whisper: tensor {} has a bad shape", name));
        }
        let nbytes = (n / blk as u64 * blk_bytes as u64) as usize;
        let start = pos + 12 + rest;
        if !crate::extents::range_fits(file_len as u64, start as u64, nbytes as u64) {
            return Err(format!("whisper: tensor {} runs past the end of the file", name));
        }
        tensors.push(TensorInfo { name, dims, dtype, start, nbytes });
        pos = start + nbytes;
    }
    let keys = vec![
        String::from("general.architecture"),
        String::from("whisper.n_vocab"),
        String::from("whisper.n_audio_layer"),
        String::from("whisper.n_text_layer"),
        String::from("whisper.n_state"),
        String::from("whisper.n_mels"),
    ];
    let values = vec![
        Value::Str(String::from("whisper")),
        Value::UInt(hp.n_vocab as u64),
        Value::UInt(hp.n_audio_layer as u64),
        Value::UInt(hp.n_text_layer as u64),
        Value::UInt(hp.n_audio_state as u64),
        Value::UInt(hp.n_mels as u64),
    ];
    let g = Gguf { file_len, data_start, keys, values, tensors };
    Ok(Header { hp, filters, filter_n_mel: fm, filter_n_fft: ff, file_vocab, g })
}

/// The language table of whisper.cpp (`g_lang`): code, id, name. Kept in
/// whisper.cpp's map order (by code), which language detection iterates.
pub const LANGUAGES: [(&str, usize, &str); 100] = {
    let mut t: [(&str, usize, &str); 100] = [("", 0, ""); 100];
    let by_id: [(&str, &str); 100] = [
        ("en", "english"),
        ("zh", "chinese"),
        ("de", "german"),
        ("es", "spanish"),
        ("ru", "russian"),
        ("ko", "korean"),
        ("fr", "french"),
        ("ja", "japanese"),
        ("pt", "portuguese"),
        ("tr", "turkish"),
        ("pl", "polish"),
        ("ca", "catalan"),
        ("nl", "dutch"),
        ("ar", "arabic"),
        ("sv", "swedish"),
        ("it", "italian"),
        ("id", "indonesian"),
        ("hi", "hindi"),
        ("fi", "finnish"),
        ("vi", "vietnamese"),
        ("he", "hebrew"),
        ("uk", "ukrainian"),
        ("el", "greek"),
        ("ms", "malay"),
        ("cs", "czech"),
        ("ro", "romanian"),
        ("da", "danish"),
        ("hu", "hungarian"),
        ("ta", "tamil"),
        ("no", "norwegian"),
        ("th", "thai"),
        ("ur", "urdu"),
        ("hr", "croatian"),
        ("bg", "bulgarian"),
        ("lt", "lithuanian"),
        ("la", "latin"),
        ("mi", "maori"),
        ("ml", "malayalam"),
        ("cy", "welsh"),
        ("sk", "slovak"),
        ("te", "telugu"),
        ("fa", "persian"),
        ("lv", "latvian"),
        ("bn", "bengali"),
        ("sr", "serbian"),
        ("az", "azerbaijani"),
        ("sl", "slovenian"),
        ("kn", "kannada"),
        ("et", "estonian"),
        ("mk", "macedonian"),
        ("br", "breton"),
        ("eu", "basque"),
        ("is", "icelandic"),
        ("hy", "armenian"),
        ("ne", "nepali"),
        ("mn", "mongolian"),
        ("bs", "bosnian"),
        ("kk", "kazakh"),
        ("sq", "albanian"),
        ("sw", "swahili"),
        ("gl", "galician"),
        ("mr", "marathi"),
        ("pa", "punjabi"),
        ("si", "sinhala"),
        ("km", "khmer"),
        ("sn", "shona"),
        ("yo", "yoruba"),
        ("so", "somali"),
        ("af", "afrikaans"),
        ("oc", "occitan"),
        ("ka", "georgian"),
        ("be", "belarusian"),
        ("tg", "tajik"),
        ("sd", "sindhi"),
        ("gu", "gujarati"),
        ("am", "amharic"),
        ("yi", "yiddish"),
        ("lo", "lao"),
        ("uz", "uzbek"),
        ("fo", "faroese"),
        ("ht", "haitian creole"),
        ("ps", "pashto"),
        ("tk", "turkmen"),
        ("nn", "nynorsk"),
        ("mt", "maltese"),
        ("sa", "sanskrit"),
        ("lb", "luxembourgish"),
        ("my", "myanmar"),
        ("bo", "tibetan"),
        ("tl", "tagalog"),
        ("mg", "malagasy"),
        ("as", "assamese"),
        ("tt", "tatar"),
        ("haw", "hawaiian"),
        ("ln", "lingala"),
        ("ha", "hausa"),
        ("ba", "bashkir"),
        ("jw", "javanese"),
        ("su", "sundanese"),
        ("yue", "cantonese"),
    ];
    let mut i = 0;
    while i < 100 {
        t[i] = (by_id[i].0, i, by_id[i].1);
        i += 1;
    }
    // Insertion sort by code, as std::map orders std::string keys (bytes).
    let mut a = 1;
    while a < 100 {
        let mut b = a;
        while b > 0 && str_lt(t[b].0, t[b - 1].0) {
            let tmp = t[b];
            t[b] = t[b - 1];
            t[b - 1] = tmp;
            b -= 1;
        }
        a += 1;
    }
    t
};

const fn str_lt(a: &str, b: &str) -> bool {
    let (x, y) = (a.as_bytes(), b.as_bytes());
    let mut i = 0;
    while i < x.len() && i < y.len() {
        if x[i] != y[i] {
            return x[i] < y[i];
        }
        i += 1;
    }
    x.len() < y.len()
}

/// whisper.cpp's `whisper_lang_id`: a code or a full name to an id.
pub fn lang_id(lang: &str) -> Option<usize> {
    for &(code, id, _) in LANGUAGES.iter() {
        if code == lang {
            return Some(id);
        }
    }
    for &(_, id, name) in LANGUAGES.iter() {
        if name == lang {
            return Some(id);
        }
    }
    None
}

/// whisper.cpp's `whisper_lang_str`: an id to its code.
pub fn lang_str(id: usize) -> Option<&'static str> {
    for &(code, i, _) in LANGUAGES.iter() {
        if i == id {
            return Some(code);
        }
    }
    None
}

/// The vocabulary with whisper.cpp's special-token numbering.
pub struct Vocab {
    pub n_vocab: usize,
    /// Every token's bytes, `n_vocab` of them (whisper.cpp names the ones
    /// the file leaves out, e.g. `[_TT_42]`).
    pub tokens: Vec<Vec<u8>>,
    /// Bytes to id; a later id wins over an earlier one with the same bytes.
    pub map: HashMap<Vec<u8>, usize>,
    pub eot: usize,
    pub sot: usize,
    pub translate: usize,
    pub transcribe: usize,
    pub solm: usize,
    pub prev: usize,
    pub nosp: usize,
    pub not: usize,
    pub beg: usize,
}

impl Vocab {
    pub fn new(file_vocab: &[Vec<u8>], n_vocab: usize) -> Vocab {
        let mut tokens: Vec<Vec<u8>> = Vec::with_capacity(n_vocab.max(file_vocab.len()));
        let mut map: HashMap<Vec<u8>, usize> = HashMap::new();
        for (i, w) in file_vocab.iter().enumerate() {
            map.insert(w.clone(), i);
            tokens.push(w.clone());
        }
        let mut v = Vocab { n_vocab, tokens, map, eot: 50256, sot: 50257, translate: 50357, transcribe: 50358, solm: 50359, prev: 50360, nosp: 50361, not: 50362, beg: 50363 };
        if v.is_multilingual() {
            v.eot += 1;
            v.sot += 1;
            let dt = v.num_languages() - 98;
            v.translate += dt;
            v.transcribe += dt;
            v.solm += dt;
            v.prev += dt;
            v.nosp += dt;
            v.not += dt;
            v.beg += dt;
        }
        for i in file_vocab.len()..n_vocab {
            let word: String = if i > v.beg {
                format!("[_TT_{}]", i - v.beg)
            } else if i == v.eot {
                String::from("[_EOT_]")
            } else if i == v.sot {
                String::from("[_SOT_]")
            } else if i == v.translate {
                String::from("[_TRANSLATE_]")
            } else if i == v.transcribe {
                String::from("[_TRANSCRIBE_]")
            } else if i == v.solm {
                String::from("[_SOLM_]")
            } else if i == v.prev {
                String::from("[_PREV_]")
            } else if i == v.nosp {
                String::from("[_NOSP_]")
            } else if i == v.not {
                String::from("[_NOT_]")
            } else if i == v.beg {
                String::from("[_BEG_]")
            } else if i > v.sot && i <= v.sot + v.num_languages() {
                format!("[_LANG_{}]", lang_str(i - v.sot - 1).unwrap_or(""))
            } else {
                format!("[_extra_token_{}]", i)
            };
            v.map.insert(word.as_bytes().to_vec(), i);
            v.tokens.push(word.into_bytes());
        }
        // A file that lists more tokens than n_vocab: whisper.cpp keeps them
        // in its maps; ids past n_vocab are never produced.
        v
    }

    pub fn is_multilingual(&self) -> bool {
        self.n_vocab >= 51865
    }

    pub fn num_languages(&self) -> usize {
        self.n_vocab - 51765 - self.is_multilingual() as usize
    }

    /// The token of language `id` (whisper.cpp's `whisper_token_lang`).
    pub fn lang_token(&self, id: usize) -> usize {
        self.sot + 1 + id
    }

    pub fn id(&self, bytes: &[u8]) -> Option<usize> {
        self.map.get(bytes).copied()
    }
}

/// whisper.cpp's `tokenize`: split the text as its regex
/// `'s|'t|'re|'ve|'m|'ll|'d| ?[[:alpha:]]+| ?[[:digit:]]+|
/// ?[^\s[:alpha:][:digit:]]+|\s+(?!\S)|\s+` does (ECMAScript, "C" locale:
/// ASCII classes, other bytes are neither letters, digits nor spaces), then
/// cover each piece with the longest tokens from the left. Bytes no token
/// covers are skipped, as whisper.cpp skips them.
pub fn tokenize(vocab: &Vocab, text: &[u8]) -> Vec<usize> {
    let alpha = |c: u8| c.is_ascii_alphabetic();
    let digit = |c: u8| c.is_ascii_digit();
    let space = |c: u8| matches!(c, b' ' | b'\t' | b'\n' | 0x0b | 0x0c | b'\r');
    let other = |c: u8| !alpha(c) && !digit(c) && !space(c);
    let mut words: Vec<&[u8]> = Vec::new();
    let mut i = 0;
    let n = text.len();
    while i < n {
        let rest = &text[i..];
        let mut len = 0;
        for c in [&b"'s"[..], b"'t", b"'re", b"'ve", b"'m", b"'ll", b"'d"] {
            if rest.starts_with(c) {
                len = c.len();
                break;
            }
        }
        if len == 0 {
            // ` ?class+` for the three classes, in order.
            let classes: [&dyn Fn(u8) -> bool; 3] = [&alpha, &digit, &other];
            for class in classes {
                let lead = (rest[0] == b' ') as usize;
                let mut j = lead;
                while j < rest.len() && class(rest[j]) {
                    j += 1;
                }
                if j > lead {
                    len = j;
                    break;
                }
                if lead == 1 {
                    // Without the optional space: the first byte is a space,
                    // which none of the classes holds.
                }
            }
        }
        if len == 0 {
            // `\s+(?!\S)`, then `\s+`.
            let mut j = 0;
            while j < rest.len() && space(rest[j]) {
                j += 1;
            }
            if j == rest.len() || j == 1 {
                len = j;
            } else {
                len = j - 1;
            }
        }
        words.push(&rest[..len]);
        i += len;
    }
    let mut out = Vec::new();
    for w in words {
        let mut a = 0;
        while a < w.len() {
            let mut b = w.len();
            let mut found = false;
            while b > a {
                if let Some(id) = vocab.id(&w[a..b]) {
                    out.push(id);
                    a = b;
                    found = true;
                    break;
                }
                b -= 1;
            }
            if !found {
                a += 1;
            }
        }
    }
    out
}

/// A matrix's rows on the host, for embedding lookups (F32, F16 or Q8_0).
pub struct EmbedRows {
    bytes: Vec<u8>,
    dtype: u32,
    cols: usize,
}

impl EmbedRows {
    pub fn row(&self, r: usize, out: &mut [f32]) {
        let c = self.cols;
        match self.dtype {
            gguf::TYPE_F32 => {
                for i in 0..c {
                    let b = 4 * (r * c + i);
                    out[i] = f32::from_le_bytes([self.bytes[b], self.bytes[b + 1], self.bytes[b + 2], self.bytes[b + 3]]);
                }
            }
            gguf::TYPE_F16 => {
                for i in 0..c {
                    let b = 2 * (r * c + i);
                    out[i] = gguf::f16_to_f32((self.bytes[b] as u16) | ((self.bytes[b + 1] as u16) << 8));
                }
            }
            _ => {
                let row = &self.bytes[r * c / 32 * 34..(r + 1) * c / 32 * 34];
                for (bi, blk) in row.chunks(34).enumerate() {
                    let d = gguf::f16_to_f32((blk[0] as u16) | ((blk[1] as u16) << 8));
                    for i in 0..32 {
                        out[bi * 32 + i] = d * (blk[2 + i] as i8 as f32);
                    }
                }
            }
        }
    }
}

pub struct EncLayer {
    pub ln_attn: Norm,
    /// Queries, keys and values stacked: [3d][d], bias [q, 0, v].
    pub qkv: Weight,
    pub qkv_b: Weight,
    pub out: Weight,
    pub out_b: Weight,
    pub ln_mlp: Norm,
    pub ff_in: Weight,
    pub ff_in_b: Weight,
    pub ff_out: Weight,
    pub ff_out_b: Weight,
}

pub struct DecLayer {
    pub ln_attn: Norm,
    /// Self-attention queries, keys and values stacked: [3d][d], bias
    /// [q, 0, v]. One product writes a token's row of the cache.
    pub qkv: Weight,
    pub qkv_b: Weight,
    pub out: Weight,
    pub out_b: Weight,
    pub ln_cross: Norm,
    pub cross_q: Weight,
    pub cross_q_b: Weight,
    /// Cross-attention keys and values stacked: [2d][d], bias [0, v].
    pub cross_kv: Weight,
    pub cross_kv_b: Weight,
    pub cross_out: Weight,
    pub cross_out_b: Weight,
    pub ln_mlp: Norm,
    pub ff_in: Weight,
    pub ff_in_b: Weight,
    pub ff_out: Weight,
    pub ff_out_b: Weight,
}

pub struct Whisper {
    pub hp: Hparams,
    pub vocab: Vocab,
    /// `[n_mels][201]`.
    pub filters: Vec<f32>,
    pub d: usize,
    /// conv1 as [d][n_mels * 3] (per output: channel-major, then tap).
    pub conv1: Weight,
    pub conv1_b: Weight,
    /// conv2 as [d][d * 3].
    pub conv2: Weight,
    pub conv2_b: Weight,
    /// Encoder positions [n_audio_ctx][d].
    pub enc_pos: Vec<f32>,
    pub enc: Vec<EncLayer>,
    pub ln_post: Norm,
    /// Decoder positions [n_text_ctx][d].
    pub dec_pos: Vec<f32>,
    pub embed: EmbedRows,
    /// The token embedding as the head: [n_vocab][d].
    pub head: Weight,
    pub dec: Vec<DecLayer>,
    pub ln_dec: Norm,
}

fn tensor(g: &Gguf, name: &str, n: usize) -> Result<usize, String> {
    let i = g.find(name)?;
    if g.tensors[i].n_elements() != n {
        return Err(format!("{}: {} values, expected {}", name, g.tensors[i].n_elements(), n));
    }
    Ok(i)
}

fn vec_of(g: &Gguf, src: &dyn TensorSource, name: &str, n: usize) -> Result<Vec<f32>, String> {
    let i = tensor(g, name, n)?;
    gguf::to_f32(g, src, i)
}

fn bias(sink: &mut dyn WeightSink, parts: &[&[f32]], name: &str) -> Result<Weight, String> {
    let mut all: Vec<f32> = Vec::new();
    for p in parts {
        all.extend_from_slice(p);
    }
    sink.weight_f32(&all, 1, all.len()).map_err(|e| format!("{}: {}", name, e))
}

fn mat(g: &Gguf, src: &dyn TensorSource, sink: &mut dyn WeightSink, names: &[String], rows_each: usize, cols: usize) -> Result<Weight, String> {
    let mut idx = Vec::with_capacity(names.len());
    for n in names {
        idx.push(tensor(g, n, rows_each * cols)?);
    }
    mat_from(g, src, sink, &names[0], &idx, rows_each * names.len(), cols)
}

fn norm(g: &Gguf, src: &dyn TensorSource, sink: &mut dyn WeightSink, prefix: &str, d: usize) -> Result<Norm, String> {
    Ok(Norm { gamma: vecw1(g, src, sink, &format!("{}.weight", prefix), d)?, beta: vecw1(g, src, sink, &format!("{}.bias", prefix), d)? })
}

/// A vector weight whatever its stored shape ([d] or [1, d]).
fn vecw1(g: &Gguf, src: &dyn TensorSource, sink: &mut dyn WeightSink, name: &str, n: usize) -> Result<Weight, String> {
    let i = tensor(g, name, n)?;
    if g.tensors[i].dims.len() == 1 {
        return vecw(g, src, sink, name, n);
    }
    let v = gguf::to_f32(g, src, i)?;
    sink.weight_f32(&v, 1, n).map_err(|e| format!("{}: {}", name, e))
}

/// Load a Whisper model's weights into `sink`.
pub fn load(h: &Header, src: &dyn TensorSource, sink: &mut dyn WeightSink) -> Result<Whisper, String> {
    let hp = h.hp;
    let g = &h.g;
    let d = hp.n_audio_state;
    let s = |p: &str, l: usize, t: &str| format!("{}.blocks.{}.{}", p, l, t);
    let conv1 = mat(g, src, sink, &[String::from("encoder.conv1.weight")], d, hp.n_mels * 3)?;
    let conv1_b = vecw1(g, src, sink, "encoder.conv1.bias", d)?;
    let conv2 = mat(g, src, sink, &[String::from("encoder.conv2.weight")], d, d * 3)?;
    let conv2_b = vecw1(g, src, sink, "encoder.conv2.bias", d)?;
    let enc_pos = vec_of(g, src, "encoder.positional_embedding", hp.n_audio_ctx * d)?;
    let zeros = vec![0.0f32; d];
    let mut enc = Vec::with_capacity(hp.n_audio_layer);
    for l in 0..hp.n_audio_layer {
        let qb = vec_of(g, src, &s("encoder", l, "attn.query.bias"), d)?;
        let vb = vec_of(g, src, &s("encoder", l, "attn.value.bias"), d)?;
        enc.push(EncLayer {
            ln_attn: norm(g, src, sink, &s("encoder", l, "attn_ln"), d)?,
            qkv: mat(g, src, sink, &[s("encoder", l, "attn.query.weight"), s("encoder", l, "attn.key.weight"), s("encoder", l, "attn.value.weight")], d, d)?,
            qkv_b: bias(sink, &[&qb, &zeros, &vb], "encoder qkv bias")?,
            out: mat(g, src, sink, &[s("encoder", l, "attn.out.weight")], d, d)?,
            out_b: vecw1(g, src, sink, &s("encoder", l, "attn.out.bias"), d)?,
            ln_mlp: norm(g, src, sink, &s("encoder", l, "mlp_ln"), d)?,
            ff_in: mat(g, src, sink, &[s("encoder", l, "mlp.0.weight")], 4 * d, d)?,
            ff_in_b: vecw1(g, src, sink, &s("encoder", l, "mlp.0.bias"), 4 * d)?,
            ff_out: mat(g, src, sink, &[s("encoder", l, "mlp.2.weight")], d, 4 * d)?,
            ff_out_b: vecw1(g, src, sink, &s("encoder", l, "mlp.2.bias"), d)?,
        });
    }
    let ln_post = norm(g, src, sink, "encoder.ln_post", d)?;
    let dec_pos = vec_of(g, src, "decoder.positional_embedding", hp.n_text_ctx * d)?;
    let ti = tensor(g, "decoder.token_embedding.weight", hp.n_vocab * d)?;
    let et = g.tensors[ti].dtype;
    if !matches!(et, gguf::TYPE_F32 | gguf::TYPE_F16 | gguf::TYPE_Q8_0) {
        return Err(String::from("decoder.token_embedding.weight: unsupported type"));
    }
    let embed = EmbedRows { bytes: g.tensor_vec(src, ti)?, dtype: et, cols: d };
    let head = mat(g, src, sink, &[String::from("decoder.token_embedding.weight")], hp.n_vocab, d)?;
    let mut dec = Vec::with_capacity(hp.n_text_layer);
    for l in 0..hp.n_text_layer {
        let p = |t: &str| s("decoder", l, t);
        let qb = vec_of(g, src, &p("attn.query.bias"), d)?;
        let vb = vec_of(g, src, &p("attn.value.bias"), d)?;
        let cvb = vec_of(g, src, &p("cross_attn.value.bias"), d)?;
        dec.push(DecLayer {
            ln_attn: norm(g, src, sink, &p("attn_ln"), d)?,
            qkv: mat(g, src, sink, &[p("attn.query.weight"), p("attn.key.weight"), p("attn.value.weight")], d, d)?,
            qkv_b: bias(sink, &[&qb, &zeros, &vb], "decoder qkv bias")?,
            out: mat(g, src, sink, &[p("attn.out.weight")], d, d)?,
            out_b: vecw1(g, src, sink, &p("attn.out.bias"), d)?,
            ln_cross: norm(g, src, sink, &p("cross_attn_ln"), d)?,
            cross_q: mat(g, src, sink, &[p("cross_attn.query.weight")], d, d)?,
            cross_q_b: vecw1(g, src, sink, &p("cross_attn.query.bias"), d)?,
            cross_kv: mat(g, src, sink, &[p("cross_attn.key.weight"), p("cross_attn.value.weight")], d, d)?,
            cross_kv_b: bias(sink, &[&zeros, &cvb], "decoder cross kv bias")?,
            cross_out: mat(g, src, sink, &[p("cross_attn.out.weight")], d, d)?,
            cross_out_b: vecw1(g, src, sink, &p("cross_attn.out.bias"), d)?,
            ln_mlp: norm(g, src, sink, &p("mlp_ln"), d)?,
            ff_in: mat(g, src, sink, &[p("mlp.0.weight")], 4 * d, d)?,
            ff_in_b: vecw1(g, src, sink, &p("mlp.0.bias"), 4 * d)?,
            ff_out: mat(g, src, sink, &[p("mlp.2.weight")], d, 4 * d)?,
            ff_out_b: vecw1(g, src, sink, &p("mlp.2.bias"), d)?,
        });
    }
    let ln_dec = norm(g, src, sink, "decoder.ln", d)?;
    // Every tensor whisper.cpp loads is used here; an unexpected one means a
    // file this reader does not understand.
    let expected = 11 + 15 * hp.n_audio_layer + 24 * hp.n_text_layer;
    if g.tensors.len() != expected {
        return Err(format!("whisper: {} tensors, expected {}", g.tensors.len(), expected));
    }
    let vocab = Vocab::new(&h.file_vocab, hp.n_vocab);
    Ok(Whisper { hp, vocab, filters: h.filters.clone(), d, conv1, conv1_b, conv2, conv2_b, enc_pos, enc, ln_post, dec_pos, embed, head, dec, ln_dec })
}

/// The encoder's buffers, for `n_audio_ctx` frames (the most a window has).
pub struct EncPlan {
    pub arena: ArenaId,
    pub cap: usize,
    /// conv1's input, im2col'd on the host: [2 cap][n_mels * 3].
    pub col1: Buf,
    pub c1: Buf,
    /// conv2's input, im2col'd with stride 2: [cap][3d].
    pub col2: Buf,
    pub x: Buf,
    pub h: Buf,
    pub qkv: Buf,
    pub att: Buf,
    pub ff: Buf,
    /// The encoder positions, written once.
    pub pos: Buf,
    /// Per decoder layer: cross-attention keys and values [cap][2d].
    pub cross: Vec<Buf>,
}

/// The decoder's buffers: activations for up to `cap_rows` tokens a pass,
/// and the self-attention caches (sets of one buffer per layer).
pub struct DecPlan {
    pub cap_rows: usize,
    pub x: Buf,
    pub h: Buf,
    pub q: Buf,
    pub att: Buf,
    pub ff: Buf,
    pub logits: Buf,
    /// The logits of one other row of a pass (`queue_decoder`'s `also`).
    pub row_logits: Buf,
    /// Self-attention caches: `sets[s][layer]` is [n_text_ctx][3d], each
    /// row a token's query, key and value (the query is kept with them so
    /// one product writes the row).
    pub sets: Vec<Vec<Buf>>,
    /// Arenas of the sets added after the plan (freed with the plan).
    pub set_arenas: Vec<ArenaId>,
}

impl Whisper {
    pub fn d_head(&self) -> usize {
        self.d / self.hp.n_audio_head
    }

    pub fn plan_encoder(&self, ops: &mut dyn Ops) -> Result<EncPlan, EngineError> {
        let arena = ops.arena_create();
        let r = (|| -> Result<EncPlan, EngineError> {
            let cap = self.hp.n_audio_ctx;
            let d = self.d;
            let mut cross = Vec::with_capacity(self.dec.len());
            for _ in 0..self.dec.len() {
                cross.push(ops.buffer(arena, cap * 2 * d)?);
            }
            let p = EncPlan {
                arena,
                cap,
                col1: ops.buffer(arena, 2 * cap * self.hp.n_mels * 3)?,
                c1: ops.buffer(arena, 2 * cap * d)?,
                col2: ops.buffer(arena, cap * 3 * d)?,
                x: ops.buffer(arena, cap * d)?,
                h: ops.buffer(arena, cap * d)?,
                qkv: ops.buffer(arena, cap * 3 * d)?,
                att: ops.buffer(arena, cap * d)?,
                ff: ops.buffer(arena, cap * 4 * d)?,
                pos: ops.buffer(arena, cap * d)?,
                cross,
            };
            ops.write(p.pos, &self.enc_pos)?;
            Ok(p)
        })();
        if r.is_err() {
            ops.arena_free(arena);
        }
        r
    }

    /// Decoder activations in `arena` and one KV set.
    pub fn plan_decoder(&self, ops: &mut dyn Ops, arena: ArenaId) -> Result<DecPlan, EngineError> {
        let d = self.d;
        let rows = self.hp.n_text_ctx;
        let mut p = DecPlan {
            cap_rows: rows,
            x: ops.buffer(arena, rows * d)?,
            h: ops.buffer(arena, rows * d)?,
            q: ops.buffer(arena, rows * d)?,
            att: ops.buffer(arena, rows * d)?,
            ff: ops.buffer(arena, rows * 4 * d)?,
            logits: ops.buffer(arena, self.hp.n_vocab + 1)?,
            row_logits: ops.buffer(arena, self.hp.n_vocab + 1)?,
            sets: Vec::new(),
            set_arenas: Vec::new(),
        };
        let mut set = Vec::with_capacity(self.dec.len());
        for _ in 0..self.dec.len() {
            set.push(ops.buffer(arena, self.hp.n_text_ctx * 3 * d)?);
        }
        p.sets.push(set);
        Ok(p)
    }

    /// Grow the plan to `n` KV sets (beam search), in an arena of their own.
    pub fn ensure_sets(&self, ops: &mut dyn Ops, p: &mut DecPlan, n: usize) -> Result<(), EngineError> {
        if p.sets.len() >= n {
            return Ok(());
        }
        let arena = ops.arena_create();
        p.set_arenas.push(arena);
        while p.sets.len() < n {
            let mut set = Vec::with_capacity(self.dec.len());
            for _ in 0..self.dec.len() {
                set.push(ops.buffer(arena, self.hp.n_text_ctx * 3 * self.d)?);
            }
            p.sets.push(set);
        }
        Ok(())
    }

    /// conv1's input for mel frames `[seek, seek + 2 n_ctx)`, im2col'd:
    /// row t is `mel[c][t + k - 1]` for each channel c and tap k (frames
    /// outside the spectrogram are 0, as whisper.cpp zero-fills them).
    pub fn conv1_input(&self, mel: &crate::whisper_mel::Mel, seek: usize, n_ctx: usize, out: &mut Vec<f32>) {
        let nm = self.hp.n_mels;
        let t_len = 2 * n_ctx;
        out.clear();
        out.resize(t_len * nm * 3, 0.0);
        let i0 = seek.min(mel.n_len);
        let i1 = (seek + t_len).min(mel.n_len);
        let avail = i1 - i0;
        for c in 0..nm {
            let row = &mel.data[c * mel.n_len + i0..c * mel.n_len + i1];
            for t in 0..t_len {
                for k in 0..3 {
                    // Input frame t + k - 1 of the window.
                    if t + k >= 1 && t + k - 1 < avail {
                        out[t * nm * 3 + c * 3 + k] = row[t + k - 1];
                    }
                }
            }
        }
    }

    /// Queue the encoder over `n_ctx` frames whose conv1 input is in
    /// `p.col1`, then every decoder layer's cross-attention keys and values.
    pub fn queue_encoder(&self, ops: &mut dyn Ops, p: &EncPlan, n_ctx: usize) {
        let d = self.d;
        let heads = self.hp.n_audio_head;
        let dk = d / heads;
        ops.matmul(p.col1, &self.conv1, Some(&self.conv1_b), p.c1, 2 * n_ctx, Act::Gelu, 0.0);
        ops.im2col_k3(p.c1, p.col2, 2 * n_ctx, d, 2);
        ops.matmul(p.col2, &self.conv2, Some(&self.conv2_b), p.x, n_ctx, Act::Gelu, 0.0);
        ops.add(p.pos, p.x, n_ctx * d);
        for l in &self.enc {
            ops.layer_norm(p.x, p.h, n_ctx, d, &l.ln_attn.gamma, &l.ln_attn.beta, EPS);
            ops.matmul(p.h, &l.qkv, Some(&l.qkv_b), p.qkv, n_ctx, Act::None, 0.0);
            ops.attention(p.qkv, p.att, n_ctx, heads, dk, None);
            ops.matmul(p.att, &l.out, Some(&l.out_b), p.x, n_ctx, Act::None, 1.0);
            ops.layer_norm(p.x, p.h, n_ctx, d, &l.ln_mlp.gamma, &l.ln_mlp.beta, EPS);
            ops.matmul(p.h, &l.ff_in, Some(&l.ff_in_b), p.ff, n_ctx, Act::Gelu, 0.0);
            ops.matmul(p.ff, &l.ff_out, Some(&l.ff_out_b), p.x, n_ctx, Act::None, 1.0);
        }
        ops.layer_norm(p.x, p.h, n_ctx, d, &self.ln_post.gamma, &self.ln_post.beta, EPS);
        for (l, c) in self.dec.iter().zip(p.cross.iter()) {
            ops.matmul(p.h, &l.cross_kv, Some(&l.cross_kv_b), *c, n_ctx, Act::None, 0.0);
        }
    }

    /// `out[r] = E[tokens[r]] + P[p0 + r]`.
    pub fn embed(&self, tokens: &[usize], p0: usize, out: &mut [f32]) {
        let d = self.d;
        for (r, &tok) in tokens.iter().enumerate() {
            let o = &mut out[r * d..(r + 1) * d];
            self.embed.row(tok.min(self.hp.n_vocab - 1), o);
            let p = &self.dec_pos[(p0 + r) * d..(p0 + r + 1) * d];
            for i in 0..d {
                o[i] += p[i];
            }
        }
    }

    /// Queue the decoder over `rows` tokens at positions `p0..` whose
    /// embeddings are in `p.x`, with KV set `set`, against `n_ctx` encoder
    /// frames (in `enc.cross`), writing the last row's logits to `p.logits`
    /// and, with `also`, that row's logits to `p.row_logits`.
    #[allow(clippy::too_many_arguments)]
    pub fn queue_decoder(&self, ops: &mut dyn Ops, enc: &EncPlan, p: &DecPlan, set: usize, rows: usize, p0: usize, n_ctx: usize, also: Option<usize>) {
        let d = self.d;
        let heads = self.hp.n_text_head;
        let dk = d / heads;
        for (li, l) in self.dec.iter().enumerate() {
            let c = p.sets[set][li];
            ops.layer_norm(p.x, p.h, rows, d, &l.ln_attn.gamma, &l.ln_attn.beta, EPS);
            ops.matmul(p.h, &l.qkv, Some(&l.qkv_b), c.view(p0 * 3 * d), rows, Act::None, 0.0);
            ops.mha(c.view(p0 * 3 * d), 3 * d, c.view(d), c.view(2 * d), 3 * d, p.att, rows, p0 + rows, heads, dk, Some(p0));
            ops.matmul(p.att, &l.out, Some(&l.out_b), p.x, rows, Act::None, 1.0);
            ops.layer_norm(p.x, p.h, rows, d, &l.ln_cross.gamma, &l.ln_cross.beta, EPS);
            ops.matmul(p.h, &l.cross_q, Some(&l.cross_q_b), p.q, rows, Act::None, 0.0);
            let c = enc.cross[li];
            ops.mha(p.q, d, c, c.view(d), 2 * d, p.att, rows, n_ctx, heads, dk, None);
            ops.matmul(p.att, &l.cross_out, Some(&l.cross_out_b), p.x, rows, Act::None, 1.0);
            ops.layer_norm(p.x, p.h, rows, d, &l.ln_mlp.gamma, &l.ln_mlp.beta, EPS);
            ops.matmul(p.h, &l.ff_in, Some(&l.ff_in_b), p.ff, rows, Act::Gelu, 0.0);
            ops.matmul(p.ff, &l.ff_out, Some(&l.ff_out_b), p.x, rows, Act::None, 1.0);
        }
        let last = p.x.view((rows - 1) * d);
        ops.layer_norm(last, p.h, 1, d, &self.ln_dec.gamma, &self.ln_dec.beta, EPS);
        ops.matmul(p.h, &self.head, None, p.logits, 1, Act::None, 0.0);
        if let Some(r) = also {
            // A separate one-row product, so the last row's logits come from
            // the same kernels whether or not another row is asked for. `q`
            // is free once the layers are done (outputs start at offset 0:
            // not every backend honours an output view's offset).
            ops.layer_norm(p.x.view(r * d), p.q, 1, d, &self.ln_dec.gamma, &self.ln_dec.beta, EPS);
            ops.matmul(p.q, &self.head, None, p.row_logits, 1, Act::None, 0.0);
        }
    }

    /// Copy the first `n` positions of KV set `from` into set `to`.
    pub fn copy_set(&self, ops: &mut dyn Ops, p: &DecPlan, from: usize, to: usize, n: usize) -> Result<(), EngineError> {
        if from == to || n == 0 {
            return Ok(());
        }
        for l in 0..self.dec.len() {
            ops.copy(p.sets[from][l], p.sets[to][l], n * 3 * self.d)?;
        }
        Ok(())
    }
}

/// The model on a backend, as `whisper_decode` drives it.
pub struct Runner<'a> {
    pub model: &'a Whisper,
    pub ops: &'a mut dyn Ops,
    pub enc: &'a EncPlan,
    pub dec: &'a mut DecPlan,
    /// Audio positions of the last encode.
    pub n_ctx: usize,
    /// Host scratch for conv1's input and the token embeddings.
    pub host: &'a mut Vec<f32>,
    /// Milliseconds spent queueing and running the encoder and decoder.
    pub encode_ms: f64,
    pub decode_ms: f64,
    pub decode_calls: usize,
}

impl Runner<'_> {
    fn decode_rows(&mut self, set: usize, tokens: &[usize], n_past: usize, logits: &mut [f32], also: Option<(usize, &mut [f32])>) -> Result<(), EngineError> {
        let t = std::time::Instant::now();
        let rows = tokens.len();
        let d = self.model.d;
        if rows == 0 || rows > self.dec.cap_rows || n_past + rows > self.model.hp.n_text_ctx || set >= self.dec.sets.len() {
            return Err(EngineError::Failed(String::from("decode: tokens do not fit the plan")));
        }
        self.host.resize(rows * d, 0.0);
        self.model.embed(tokens, n_past, &mut self.host[..rows * d]);
        self.ops.upload(self.dec.x, &self.host[..rows * d])?;
        self.model.queue_decoder(self.ops, self.enc, self.dec, set, rows, n_past, self.n_ctx, also.as_ref().map(|a| a.0));
        let n = self.model.hp.n_vocab;
        self.ops.read(self.dec.logits, &mut logits[..n])?;
        if let Some((_, out)) = also {
            self.ops.read(self.dec.row_logits, &mut out[..n])?;
        }
        self.decode_ms += t.elapsed().as_secs_f64() * 1000.0;
        self.decode_calls += 1;
        Ok(())
    }
}

impl crate::whisper_decode::Runner for Runner<'_> {
    fn encode(&mut self, mel: &crate::whisper_mel::Mel, seek: usize, n_ctx: usize) -> Result<(), EngineError> {
        let t = std::time::Instant::now();
        if n_ctx == 0 || n_ctx > self.enc.cap {
            return Err(EngineError::Failed(format!("audio_ctx {} outside 1..={}", n_ctx, self.enc.cap)));
        }
        self.model.conv1_input(mel, seek, n_ctx, self.host);
        self.ops.upload(self.enc.col1, self.host)?;
        self.model.queue_encoder(self.ops, self.enc, n_ctx);
        self.ops.flush()?;
        self.n_ctx = n_ctx;
        self.encode_ms += t.elapsed().as_secs_f64() * 1000.0;
        Ok(())
    }

    fn decode(&mut self, set: usize, tokens: &[usize], n_past: usize, logits: &mut [f32]) -> Result<(), EngineError> {
        self.decode_rows(set, tokens, n_past, logits, None)
    }

    fn decode_also(&mut self, set: usize, tokens: &[usize], n_past: usize, logits: &mut [f32], row: usize, row_logits: &mut [f32]) -> Result<(), EngineError> {
        if row >= tokens.len() {
            return Err(EngineError::Failed(String::from("decode: row outside the tokens")));
        }
        self.decode_rows(set, tokens, n_past, logits, Some((row, row_logits)))
    }

    fn ensure_sets(&mut self, n: usize) -> Result<(), EngineError> {
        self.model.ensure_sets(self.ops, self.dec, n)
    }

    fn copy_set(&mut self, from: usize, to: usize, n: usize) -> Result<(), EngineError> {
        self.model.copy_set(self.ops, self.dec, from, to, n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn languages_sorted_like_std_map() {
        assert_eq!(LANGUAGES[0].0, "af");
        assert_eq!(lang_id("en"), Some(0));
        assert_eq!(lang_id("yue"), Some(99));
        assert_eq!(lang_id("german"), Some(2));
        assert_eq!(lang_str(93), Some("haw"));
        for w in LANGUAGES.windows(2) {
            assert!(w[0].0 < w[1].0);
        }
    }

    fn vocab(words: &[&str]) -> Vocab {
        let v: Vec<Vec<u8>> = words.iter().map(|w| w.as_bytes().to_vec()).collect();
        let mut voc = Vocab::new(&v, 51864);
        voc.tokens.truncate(words.len());
        voc
    }

    #[test]
    fn tokenizes_like_whisper_cpp() {
        let v = vocab(&["Hello", " world", "'s", " it", "!", " ", "  ", "He", "llo", "1", "23", " 4"]);
        assert_eq!(tokenize(&v, b"Hello world"), vec![0, 1]);
        // "it" has no token without its space: its bytes are skipped.
        assert_eq!(tokenize(&v, b"it's!"), vec![2, 4]);
        assert_eq!(tokenize(&v, b" it's!"), vec![3, 2, 4]);
        // "   world": `\s+(?!\S)` leaves the last space for " world".
        assert_eq!(tokenize(&v, b"   world"), vec![6, 1]);
        assert_eq!(tokenize(&v, b"123 4"), vec![9, 10, 11]);
    }
}
