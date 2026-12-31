//! Native Telegram TinyASR (INT4 Zipformer/Zapformer, 75 languages) and
//! TinyLID spoken language identification facade.
//!
//! Powered by `voxasr-tinyasr` (adapted from `dkaraush/tinyasr`, Apache-2.0)
//! with zero external dependencies and optional integration with
//! `voxasr_core::silero_vad::SileroVad`.

use crate::runtime::{ms, Error, Timings};
use std::collections::HashMap;
use std::io::Read;
use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::Instant;
use voxasr_core::parakeet::Word;
use voxasr_core::silero_vad::{SileroState, SileroVad, WINDOW_SAMPLES};
use voxasr_tinyasr::par::{Exec, Pool};
use voxasr_tinyasr::{Event, Models, Options, Session, Transcription, VadFactory, VadInstance};

/// Expected sample rate for all TinyASR and TinyLID audio (16 kHz mono f32 in `[-1, 1]`).
pub const SAMPLE_RATE: u32 = voxasr_tinyasr::SAMPLE_RATE;

/// Default beam width for full-context TinyASR decoding.
pub const DEFAULT_BEAM_SIZE: usize = voxasr_tinyasr::DEFAULT_BEAM;

/// Returns `true` if `bytes` begins with a supported TinyASR `.tzf` magic header (`TZF1`..=`TZF7`).
pub fn is_tzf_bytes(bytes: &[u8]) -> bool {
    voxasr_tinyasr::is_tzf_magic(bytes)
}

/// Returns `true` if the file at `path` begins with a supported TinyASR `.tzf` magic header (`TZF1`..=`TZF7`).
pub fn is_tzf(path: &Path) -> bool {
    let mut head = [0u8; 4];
    match std::fs::File::open(path) {
        Ok(mut f) => f.read_exact(&mut head).is_ok() && is_tzf_bytes(&head),
        Err(_) => false,
    }
}

/// Returns `true` if `bytes` begins with the TinyLID magic header (`TLID`).
pub fn is_tlid_bytes(bytes: &[u8]) -> bool {
    bytes.len() >= 4 && &bytes[..4] == b"TLID"
}

/// Returns `true` if the file at `path` begins with the TinyLID magic header (`TLID`).
pub fn is_tlid(path: &Path) -> bool {
    let mut head = [0u8; 4];
    match std::fs::File::open(path) {
        Ok(mut f) => f.read_exact(&mut head).is_ok() && is_tlid_bytes(&head),
        Err(_) => false,
    }
}

fn validate_tzf_header(head: &[u8]) -> Result<(), Error> {
    if head.len() >= 2 && head[0] == 0x1f && head[1] == 0x8b {
        return Err(Error::Model(String::from(
            "tinyasr: compressed .tzf.gz file given; decompress to .tzf before loading",
        )));
    }
    if !is_tzf_bytes(head) {
        return Err(Error::Model(String::from(
            "tinyasr: invalid model header (expected uncompressed TZF1..TZF7 .tzf file)",
        )));
    }
    Ok(())
}

fn validate_tlid_header(head: &[u8]) -> Result<(), Error> {
    if head.len() >= 2 && head[0] == 0x1f && head[1] == 0x8b {
        return Err(Error::Model(String::from(
            "tinylid: compressed .bin.gz file given; decompress to tinylid.bin before loading",
        )));
    }
    if !is_tlid_bytes(head) {
        return Err(Error::Model(String::from(
            "tinylid: invalid model header (expected uncompressed TLID tinylid.bin file)",
        )));
    }
    Ok(())
}

/// Bridge from `voxasr_core::silero_vad::SileroVad` into `voxasr_tinyasr::VadFactory`.
struct SileroVadAdapter(Arc<SileroVad>);

struct SileroVadState {
    vad: Arc<SileroVad>,
    state: SileroState,
}

impl VadInstance for SileroVadState {
    fn chunk(&mut self, samples: &[f32]) -> f32 {
        let mut buf = [0.0f32; WINDOW_SAMPLES];
        let n = samples.len().min(WINDOW_SAMPLES);
        buf[..n].copy_from_slice(&samples[..n]);
        self.vad.step(&mut self.state, &buf)
    }
}

impl VadFactory for SileroVadAdapter {
    fn create(&self) -> Box<dyn VadInstance> {
        Box::new(SileroVadState {
            vad: Arc::clone(&self.0),
            state: SileroState::new(),
        })
    }
}

/// Resolve a caller-supplied language code against a pack's available `codes`.
///
/// Performs case-insensitive matching with `-` and `_` treated equivalently
/// (so `"sr-Latn"` matches `"sr_latn"`, `"uz_cyrl"` matches `"uz-Cyrl"`),
/// handles common BCP-47 region/script aliases (`"zh-CN"` -> `"zh-Hans"`,
/// `"zh-TW"` -> `"zh-Hant"`, `"nb-NO"` -> `"no-Bokmål"`, `"nn-NO"` -> `"no-Nynorsk"`,
/// `"ckb"` -> `"ku-Sorani"`, `"kmr"` -> `"ku-Kurmanji"`), and falls back to
/// base-subtag matching (`"pt-BR"` -> `"pt"`, `"en-US"` -> `"en"`, `"uz"` -> `"uz-Latn"`).
pub fn normalize_language_code(codes: &[&str], lang: &str) -> Option<String> {
    let trimmed = lang.trim();
    if trimmed.is_empty()
        || trimmed.eq_ignore_ascii_case("auto")
        || trimmed.contains([',', ';', ' ', '|', '+'])
    {
        return None;
    }

    let same = |a: &str, b: &str| -> bool {
        a.len() == b.len()
            && a.bytes().zip(b.bytes()).all(|(x, y)| {
                x.eq_ignore_ascii_case(&y) || (matches!(x, b'-' | b'_') && matches!(y, b'-' | b'_'))
            })
    };

    let find_exact = |target: &str| -> Option<String> {
        codes
            .iter()
            .find(|&&c| same(c, target))
            .map(|&c| String::from(c))
    };

    // 1. Exact match (case-insensitive, '-' and '_' equivalent).
    if let Some(found) = find_exact(trimmed) {
        return Some(found);
    }

    // 2. Common BCP-47 script / region / macrolanguage aliases.
    let canonical = trimmed.to_ascii_lowercase().replace('_', "-");
    let alias_target: Option<&str> = match canonical.as_str() {
        "zh-cn" | "zh-sg" | "zh-hans-cn" | "zh-hans-sg" => Some("zh-Hans"),
        "zh-tw" | "zh-hk" | "zh-mo" | "zh-hant-tw" | "zh-hant-hk" | "zh-hant-mo" => Some("zh-Hant"),
        "nb" | "nb-no" | "no-nb" | "no-bokmal" => Some("no-Bokmål"),
        "nn" | "nn-no" | "no-nn" | "no-nynorsk" => Some("no-Nynorsk"),
        "ckb" | "ckb-iq" | "ckb-ir" => Some("ku-Sorani"),
        "kmr" | "kmr-tr" => Some("ku-Kurmanji"),
        "iw" | "iw-il" => Some("he"),
        "in" | "in-id" => Some("id"),
        _ => None,
    };
    if let Some(target) = alias_target {
        if let Some(found) = find_exact(target) {
            return Some(found);
        }
    }

    // 3. Input base subtag matches a pack code exactly (e.g. "pt-BR" -> "pt", "sr-Cyrl" -> "sr").
    let input_base = canonical.split('-').next().unwrap_or(&canonical);
    if let Some(found) = find_exact(input_base) {
        return Some(found);
    }

    // 4. Input base subtag matches a pack code's base subtag (first variant in pack order,
    //    e.g. "uz" -> "uz-Latn", "zh" -> "zh-Hans", "no" -> "no-Bokmål").
    codes
        .iter()
        .find(|&&c| {
            c.split(['-', '_'])
                .next()
                .is_some_and(|b| b.eq_ignore_ascii_case(input_base))
        })
        .map(|&c| String::from(c))
}

fn default_threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(4)
}

fn cached_exec(pools: &Mutex<HashMap<usize, Arc<Exec>>>, threads: usize) -> Option<Arc<Exec>> {
    let n = if threads == 0 {
        default_threads()
    } else {
        threads
    };
    if n <= 1 {
        return None;
    }
    let mut guard = pools.lock().unwrap_or_else(|e| e.into_inner());
    Some(
        guard
            .entry(n)
            .or_insert_with(|| Arc::new(Exec::Pool(Pool::new(n))))
            .clone(),
    )
}

fn join_tinyasr_words(words: &[voxasr_tinyasr::Word]) -> String {
    let mut out = String::new();
    for w in words {
        if !w.join && !out.is_empty() && !out.ends_with([' ', '\n']) {
            out.push(' ');
        }
        out.push_str(&w.text);
    }
    out
}

fn to_voxasr_words(words: &[voxasr_tinyasr::Word]) -> Vec<Word> {
    words
        .iter()
        .map(|w| Word {
            text: w.text.clone(),
            t0_ms: (w.start * 1000.0).round() as i64,
            t1_ms: (w.end * 1000.0).round() as i64,
        })
        .collect()
}

/// Options controlling TinyASR offline transcription and live streaming.
#[derive(Clone, Debug)]
pub struct TinyAsrOptions {
    /// Language code to transcribe in (e.g. `"en"`, `"sr-Latn"`, `"zh-CN"`).
    /// `None` (or `"auto"`) selects the pack's primary language.
    pub language: Option<String>,
    /// Optional initial prompt / context biasing text (rare words, names, jargon).
    pub context: Option<String>,
    /// Worker thread count (`0` = automatic, up to 4 cores).
    pub threads: usize,
    /// Beam width for full-context decoding (default [`DEFAULT_BEAM_SIZE`] = 4; `1` = greedy).
    pub beam_size: usize,
}

impl Default for TinyAsrOptions {
    fn default() -> Self {
        Self {
            language: None,
            context: None,
            threads: 0,
            beam_size: DEFAULT_BEAM_SIZE,
        }
    }
}

/// Result of offline TinyASR transcription or a finalized [`TinyAsrStream`].
#[derive(Clone, Debug)]
pub struct TinyAsrTranscript {
    /// Full punctuated and capitalized transcript text.
    pub text: String,
    /// Resolved pack language code used for decoding (e.g. `"en"`, `"sr_latn"`).
    pub language: String,
    /// Word-level timestamps in milliseconds.
    pub words: Vec<Word>,
    /// Execution timings.
    pub timings: Timings,
}

/// Incremental update returned by [`TinyAsrStream::push_audio`].
#[derive(Clone, Debug, Default)]
pub struct TinyAsrStreamUpdate {
    /// Newly finalized text committed during this call.
    pub newly_committed: String,
    /// Cumulative finalized text so far (never changes once committed).
    pub committed_text: String,
    /// Current unstable (in-progress) text after `committed_text`.
    pub partial_text: String,
    /// Full display text (`committed_text` + `partial_text`).
    pub full_text: String,
    /// Newly committed timed words from this call.
    pub newly_committed_words: Vec<Word>,
    /// Whether `full_text` or committed words changed on this call.
    pub changed: bool,
    /// End-of-turn probability if the model evaluated a pause during this call.
    pub eou_probability: Option<f32>,
}

/// Loaded TinyASR recognizer pack (`.tzf`). Immutable and cheaply cloneable (`Arc`-backed).
#[derive(Clone)]
pub struct TinyAsrModel {
    models: Arc<Models>,
    pools: Arc<Mutex<HashMap<usize, Arc<Exec>>>>,
}

impl std::fmt::Debug for TinyAsrModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TinyAsrModel")
            .field("languages", &self.languages())
            .field("chunk_ms", &self.chunk_ms())
            .field("has_end_of_turn_head", &self.has_end_of_turn_head())
            .finish()
    }
}

impl TinyAsrModel {
    /// Load a `.tzf` recognizer pack directly from disk, streaming tensors one at a time.
    pub fn from_file(path: &Path) -> Result<Self, Error> {
        let mut head = [0u8; 4];
        {
            let mut f = std::fs::File::open(path).map_err(|e| {
                Error::Model(format!("tinyasr: cannot open {}: {e}", path.display()))
            })?;
            f.read_exact(&mut head).map_err(|e| {
                Error::Model(format!("tinyasr: cannot read {}: {e}", path.display()))
            })?;
        }
        validate_tzf_header(&head)?;
        let models = Models::from_file(path).map_err(|e| Error::Model(format!("tinyasr: {e}")))?;
        Ok(Self {
            models: Arc::new(models),
            pools: Arc::new(Mutex::new(HashMap::new())),
        })
    }

    /// Load a `.tzf` recognizer pack from uncompressed bytes in memory.
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self, Error> {
        validate_tzf_header(&bytes)?;
        let models =
            Models::from_bytes(&bytes).map_err(|e| Error::Model(format!("tinyasr: {e}")))?;
        Ok(Self {
            models: Arc::new(models),
            pools: Arc::new(Mutex::new(HashMap::new())),
        })
    }

    /// Return a shallow clone sharing the loaded weights with `voxasr_core`'s native Silero VAD attached.
    pub fn with_silero_vad(&self, vad: Arc<SileroVad>) -> Self {
        let models = self.models.with_vad(Some(Arc::new(SileroVadAdapter(vad))));
        Self {
            models: Arc::new(models),
            pools: Arc::clone(&self.pools),
        }
    }

    /// Languages contained in the loaded `.tzf` pack, in pack order.
    pub fn languages(&self) -> Vec<String> {
        self.models.langs().into_iter().map(String::from).collect()
    }

    /// Normalize a caller-supplied language code against this pack's languages
    /// (case-insensitive `-`/`_` normalization plus BCP-47 alias/base resolution).
    pub fn normalize_language(&self, lang: &str) -> Option<String> {
        let langs = self.models.langs();
        normalize_language_code(&langs, lang)
    }

    /// Streaming chunk duration in milliseconds.
    pub fn chunk_ms(&self) -> u32 {
        self.models.chunk_ms()
    }

    /// Whether this pack includes an end-of-turn head.
    pub fn has_end_of_turn_head(&self) -> bool {
        self.models.has_head()
    }

    fn resolve_language(&self, requested: Option<&str>) -> Result<String, Error> {
        let langs = self.models.langs();
        if langs.is_empty() {
            return Err(Error::Model(String::from(
                "tinyasr: model pack defines no languages",
            )));
        }
        match requested.map(str::trim) {
            None | Some("") => Ok(String::from(langs[0])),
            Some(l) if l.eq_ignore_ascii_case("auto") => Ok(String::from(langs[0])),
            Some(l) => normalize_language_code(&langs, l).ok_or_else(|| {
                Error::Model(format!(
                    "tinyasr: language '{l}' is not supported by this pack (available: {})",
                    langs.join(", ")
                ))
            }),
        }
    }

    /// Run offline full-context transcription on 16 kHz mono f32 PCM samples in `[-1, 1]`.
    pub fn transcribe(
        &self,
        pcm_16k: &[f32],
        opts: &TinyAsrOptions,
    ) -> Result<TinyAsrTranscript, Error> {
        let t0 = Instant::now();
        let lang = self.resolve_language(opts.language.as_deref())?;
        if pcm_16k.is_empty() {
            return Ok(TinyAsrTranscript {
                text: String::new(),
                language: lang,
                words: Vec::new(),
                timings: Timings {
                    total_ms: ms(t0),
                    ..Timings::default()
                },
            });
        }
        let beam = opts.beam_size.max(1);
        let exec = cached_exec(&self.pools, opts.threads);
        let mut tr = Transcription::new_with_exec(Arc::clone(&self.models), &lang, beam, exec)
            .map_err(Error::Model)?;
        if let Some(ctx) = opts
            .context
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            tr.set_context(&[(ctx, 2.0)], 0.0);
        }
        tr.push(pcm_16k);
        tr.finish();
        let mut all_words: Vec<voxasr_tinyasr::Word> = Vec::new();
        for piece in tr {
            all_words.extend(piece);
        }
        let text = join_tinyasr_words(&all_words);
        let words = to_voxasr_words(&all_words);
        Ok(TinyAsrTranscript {
            text,
            language: lang,
            words,
            timings: Timings {
                total_ms: ms(t0),
                ..Timings::default()
            },
        })
    }

    /// Start a stateful live streaming session on this model pack.
    pub fn start_stream(&self, opts: &TinyAsrOptions) -> Result<TinyAsrStream, Error> {
        let lang = self.resolve_language(opts.language.as_deref())?;
        let beam = opts.beam_size.max(1);
        let exec = cached_exec(&self.pools, opts.threads);
        let session_opts = Options {
            beam,
            ..Options::default()
        };
        let mut session =
            Session::new_with_exec(Arc::clone(&self.models), &lang, session_opts, exec)
                .map_err(Error::Model)?;
        if let Some(ctx) = opts
            .context
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            session.set_context(&[(ctx, 2.0)], 0.0);
        }
        Ok(TinyAsrStream {
            session,
            language: lang,
            committed: Vec::new(),
            open: Vec::new(),
            tail: Vec::new(),
            total_ms: 0.0,
        })
    }
}

/// Stateful live streaming TinyASR session (`Send + 'static`).
pub struct TinyAsrStream {
    session: Session,
    language: String,
    committed: Vec<voxasr_tinyasr::Word>,
    open: Vec<voxasr_tinyasr::Word>,
    tail: Vec<voxasr_tinyasr::Word>,
    total_ms: f64,
}

impl std::fmt::Debug for TinyAsrStream {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TinyAsrStream")
            .field("language", &self.language)
            .field("committed_words", &self.committed.len())
            .field("total_ms", &self.total_ms)
            .finish()
    }
}

impl TinyAsrStream {
    /// Resolved language code this stream is decoding in.
    pub fn language(&self) -> &str {
        &self.language
    }

    /// Feed a chunk of 16 kHz mono f32 PCM samples (e.g. 160 ms–320 ms chunks) and return incremental updates.
    pub fn push_audio(&mut self, pcm: &[f32]) -> Result<TinyAsrStreamUpdate, Error> {
        let t0 = Instant::now();
        let events = self.session.push(pcm);
        self.total_ms += ms(t0);

        let mut newly_committed_raw: Vec<voxasr_tinyasr::Word> = Vec::new();
        let mut changed = false;
        let mut eou_probability = None;

        for ev in events {
            match ev {
                Event::Commit(ws) => {
                    if !ws.is_empty() {
                        changed = true;
                        newly_committed_raw.extend(ws.iter().cloned());
                        self.committed.extend(ws);
                    }
                }
                Event::Replace(ws) => {
                    changed = true;
                    self.committed = ws;
                }
                Event::Partial { open, tail } => {
                    changed = true;
                    self.open = open;
                    self.tail = tail;
                }
                Event::Eou { p, .. } => {
                    eou_probability = Some(p);
                }
            }
        }

        let newly_committed = join_tinyasr_words(&newly_committed_raw);
        let committed_text = join_tinyasr_words(&self.committed);
        let mut partial_words = Vec::with_capacity(self.open.len() + self.tail.len());
        partial_words.extend_from_slice(&self.open);
        partial_words.extend_from_slice(&self.tail);
        let partial_text = join_tinyasr_words(&partial_words);

        let mut all_words = Vec::with_capacity(self.committed.len() + partial_words.len());
        all_words.extend_from_slice(&self.committed);
        all_words.extend_from_slice(&partial_words);
        let full_text = join_tinyasr_words(&all_words);

        Ok(TinyAsrStreamUpdate {
            newly_committed,
            committed_text,
            partial_text,
            full_text,
            newly_committed_words: to_voxasr_words(&newly_committed_raw),
            changed,
            eou_probability,
        })
    }

    /// Finalize the stream, flush trailing audio with full-context re-decoding, and return the final transcript.
    pub fn finish(mut self) -> Result<TinyAsrTranscript, Error> {
        let t0 = Instant::now();
        let events = self.session.finish();
        self.total_ms += ms(t0);

        for ev in events {
            match ev {
                Event::Commit(ws) => self.committed.extend(ws),
                Event::Replace(ws) => self.committed = ws,
                Event::Partial { .. } | Event::Eou { .. } => {}
            }
        }

        let text = join_tinyasr_words(&self.committed);
        let words = to_voxasr_words(&self.committed);
        Ok(TinyAsrTranscript {
            text,
            language: self.language,
            words,
            timings: Timings {
                total_ms: self.total_ms,
                ..Timings::default()
            },
        })
    }
}

/// Loaded TinyLID spoken language identification model (`tinylid.bin`, 78 languages).
#[derive(Clone)]
pub struct TinyLidModel {
    model: Arc<voxasr_tinyasr::lid::Model>,
    pools: Arc<Mutex<HashMap<usize, Arc<Exec>>>>,
}

impl std::fmt::Debug for TinyLidModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TinyLidModel")
            .field("n_languages", &self.model.languages().len())
            .finish()
    }
}

impl TinyLidModel {
    /// Load `tinylid.bin` from disk.
    pub fn from_file(path: &Path) -> Result<Self, Error> {
        let bytes = std::fs::read(path)
            .map_err(|e| Error::Model(format!("tinylid: cannot read {}: {e}", path.display())))?;
        Self::from_bytes(bytes)
    }

    /// Load `tinylid.bin` from uncompressed bytes in memory.
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self, Error> {
        validate_tlid_header(&bytes)?;
        let model = voxasr_tinyasr::lid::Model::from_bytes(&bytes)
            .map_err(|e| Error::Model(format!("tinylid: {e}")))?;
        Ok(Self {
            model: Arc::new(model),
            pools: Arc::new(Mutex::new(HashMap::new())),
        })
    }

    /// Load `tinylid.bin` from disk with `voxasr_core`'s native Silero VAD attached
    /// so non-speech segments (music, silence, noise) are excluded before detection.
    pub fn from_file_with_silero_vad(path: &Path, vad: Arc<SileroVad>) -> Result<Self, Error> {
        let bytes = std::fs::read(path)
            .map_err(|e| Error::Model(format!("tinylid: cannot read {}: {e}", path.display())))?;
        Self::from_bytes_with_silero_vad(bytes, vad)
    }

    /// Load `tinylid.bin` from bytes with `voxasr_core`'s native Silero VAD attached.
    pub fn from_bytes_with_silero_vad(bytes: Vec<u8>, vad: Arc<SileroVad>) -> Result<Self, Error> {
        validate_tlid_header(&bytes)?;
        let mut model = voxasr_tinyasr::lid::Model::from_bytes(&bytes)
            .map_err(|e| Error::Model(format!("tinylid: {e}")))?;
        model.set_vad(Some(Arc::new(SileroVadAdapter(vad))));
        Ok(Self {
            model: Arc::new(model),
            pools: Arc::new(Mutex::new(HashMap::new())),
        })
    }

    /// Language codes recognized by this `tinylid.bin` file.
    pub fn languages(&self) -> Vec<String> {
        self.model.languages().to_vec()
    }

    /// Detect the most likely spoken language in 16 kHz mono PCM among `candidates`
    /// (treating `-` and `_` equivalently, case-insensitively).
    ///
    /// Pass an empty `candidates` slice to search across all languages in `tinylid.bin`.
    /// Returns `Some((language_code, probability))` or `None` if no speech / no known candidate.
    pub fn detect(&self, pcm_16k: &[f32], candidates: &[&str]) -> Option<(String, f32)> {
        self.detect_with_threads(pcm_16k, candidates, 0)
    }

    /// Like [`Self::detect`], explicitly specifying worker thread count (`0` = automatic).
    pub fn detect_with_threads(
        &self,
        pcm_16k: &[f32],
        candidates: &[&str],
        threads: usize,
    ) -> Option<(String, f32)> {
        if pcm_16k.is_empty() {
            return None;
        }
        let exec = cached_exec(&self.pools, threads);
        self.model
            .detect_with_exec(pcm_16k, candidates, exec.as_ref())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_send_sync<T: Send + Sync>() {}
    fn assert_send<T: Send>() {}

    #[test]
    fn thread_safety_traits() {
        assert_send_sync::<TinyAsrModel>();
        assert_send_sync::<TinyLidModel>();
        assert_send::<TinyAsrStream>();
    }

    #[test]
    fn header_validation() {
        assert!(is_tzf_bytes(b"TZF7xxxx"));
        assert!(is_tzf_bytes(b"TZF3xxxx"));
        assert!(!is_tzf_bytes(b"GGUFxxxx"));
        assert!(!is_tzf_bytes(b"TZF"));

        assert!(is_tlid_bytes(b"TLID\x01\x00\x00\x00"));
        assert!(!is_tlid_bytes(b"TZF7"));

        let gz_err = TinyAsrModel::from_bytes(vec![0x1f, 0x8b, 0x08, 0x00]).unwrap_err();
        assert!(gz_err.to_string().contains("decompress"), "{gz_err}");

        let lid_gz_err = TinyLidModel::from_bytes(vec![0x1f, 0x8b, 0x08, 0x00]).unwrap_err();
        assert!(
            lid_gz_err.to_string().contains("decompress"),
            "{lid_gz_err}"
        );
    }

    #[test]
    fn normalize_language_codes() {
        let balkans = ["bg", "sr", "sr_latn", "hr", "bs", "sl", "mk"];
        assert_eq!(
            normalize_language_code(&balkans, "sr-Latn").as_deref(),
            Some("sr_latn")
        );
        assert_eq!(
            normalize_language_code(&balkans, "SR_LATN").as_deref(),
            Some("sr_latn")
        );
        assert_eq!(
            normalize_language_code(&balkans, "sr-Cyrl").as_deref(),
            Some("sr")
        );
        assert_eq!(
            normalize_language_code(&balkans, "sr").as_deref(),
            Some("sr")
        );
        assert_eq!(normalize_language_code(&balkans, "en"), None);

        let romance = ["en", "es", "it", "pt"];
        assert_eq!(
            normalize_language_code(&romance, "pt-BR").as_deref(),
            Some("pt")
        );
        assert_eq!(
            normalize_language_code(&romance, "pt_BR").as_deref(),
            Some("pt")
        );
        assert_eq!(
            normalize_language_code(&romance, "en-US").as_deref(),
            Some("en")
        );
        assert_eq!(
            normalize_language_code(&romance, "es-MX").as_deref(),
            Some("es")
        );

        let chinese = ["zh-Hans", "zh-Hant"];
        assert_eq!(
            normalize_language_code(&chinese, "zh-CN").as_deref(),
            Some("zh-Hans")
        );
        assert_eq!(
            normalize_language_code(&chinese, "zh_CN").as_deref(),
            Some("zh-Hans")
        );
        assert_eq!(
            normalize_language_code(&chinese, "zh-TW").as_deref(),
            Some("zh-Hant")
        );
        assert_eq!(
            normalize_language_code(&chinese, "zh_HK").as_deref(),
            Some("zh-Hant")
        );
        assert_eq!(
            normalize_language_code(&chinese, "zh").as_deref(),
            Some("zh-Hans")
        );

        let nordic = ["nl", "sv", "no-Bokmål", "no-Nynorsk", "da", "is", "af"];
        assert_eq!(
            normalize_language_code(&nordic, "nb").as_deref(),
            Some("no-Bokmål")
        );
        assert_eq!(
            normalize_language_code(&nordic, "nb-NO").as_deref(),
            Some("no-Bokmål")
        );
        assert_eq!(
            normalize_language_code(&nordic, "nn-NO").as_deref(),
            Some("no-Nynorsk")
        );
        assert_eq!(
            normalize_language_code(&nordic, "no-Bokmal").as_deref(),
            Some("no-Bokmål")
        );
        assert_eq!(
            normalize_language_code(&nordic, "no").as_deref(),
            Some("no-Bokmål")
        );

        let uz = ["uz-Latn", "uz-Latin-Russian", "uz-Cyrl"];
        assert_eq!(
            normalize_language_code(&uz, "uz_cyrl").as_deref(),
            Some("uz-Cyrl")
        );
        assert_eq!(
            normalize_language_code(&uz, "uz").as_deref(),
            Some("uz-Latn")
        );

        let ku = ["ku-Kurmanji", "ku-Sorani"];
        assert_eq!(
            normalize_language_code(&ku, "ckb").as_deref(),
            Some("ku-Sorani")
        );
        assert_eq!(
            normalize_language_code(&ku, "kmr").as_deref(),
            Some("ku-Kurmanji")
        );
        assert_eq!(
            normalize_language_code(&ku, "ku_sorani").as_deref(),
            Some("ku-Sorani")
        );

        assert_eq!(normalize_language_code(&romance, ""), None);
        assert_eq!(normalize_language_code(&romance, "auto"), None);
        assert_eq!(normalize_language_code(&romance, "en,es"), None);
    }

    #[test]
    fn join_words_respects_join_flag() {
        let ws = vec![
            voxasr_tinyasr::Word {
                text: "Hello".into(),
                start: 0.0,
                end: 0.4,
                join: false,
            },
            voxasr_tinyasr::Word {
                text: "world.".into(),
                start: 0.4,
                end: 0.8,
                join: false,
            },
        ];
        assert_eq!(join_tinyasr_words(&ws), "Hello world.");

        let cjk = vec![
            voxasr_tinyasr::Word {
                text: "你".into(),
                start: 0.0,
                end: 0.2,
                join: false,
            },
            voxasr_tinyasr::Word {
                text: "好。".into(),
                start: 0.2,
                end: 0.5,
                join: true,
            },
        ];
        assert_eq!(join_tinyasr_words(&cjk), "你好。");
    }
}
