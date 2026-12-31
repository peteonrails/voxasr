//! Whole on-device speech recognition with no external dependencies: microphone audio in, words with times out.
//!
//! Adapted from Telegram TinyASR (`dkaraush/tinyasr`, Apache-2.0):
//!
//! - [`Session`]: live audio. A streaming pass (Zipformer2 / Zapformer transducer) gives text as you speak; the open
//!   sentence is re-decoded with full context at pauses; an optional pluggable VAD ([`VadFactory`], e.g. backed by
//!   `voxasr_core::silero_vad::SileroVad`) tells speech from silence, and the model's end-of-turn head detects when
//!   the speaker has finished.
//! - [`Transcription`]: a finished recording. Only the full-context pass, over sentence-sized pieces cut at pauses;
//!   words come out piece by piece as they are decoded (an iterator).
//! - [`lid`]: spoken language identification (`tinylid`, 78 languages, ~4 MiB quantized Whisper-tiny encoder).

#![cfg_attr(all(not(feature = "std"), not(test)), no_std)]
#![deny(unsafe_code)]
// Preserve upstream Telegram TinyASR SIMD kernels and inference code with minimal diff.
#![allow(
    clippy::chunks_exact_to_as_chunks,
    clippy::collapsible_if,
    clippy::excessive_precision,
    clippy::manual_checked_ops,
    clippy::manual_is_multiple_of,
    clippy::manual_memcpy,
    clippy::manual_pattern_char_comparison,
    clippy::manual_range_contains,
    clippy::needless_range_loop,
    clippy::ptr_arg,
    clippy::too_many_arguments,
    clippy::type_complexity,
    clippy::unnecessary_to_owned
)]

#[macro_use] // vec! in every module, also without std
extern crate alloc;

mod compat;
mod context;
mod fbank;
mod file;
mod kernels;
pub mod lid;
mod model;
pub mod par;
mod pool;
mod session;
mod text;
mod tinypar;
mod zapformer;

use alloc::boxed::Box;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;

pub use context::DEFAULT_CONTEXT_SCORE;
pub use file::Transcription;
pub use session::Session;

/// Sample rate of all audio in and out (mono f32 in [-1, 1]).
pub const SAMPLE_RATE: u32 = 16_000;

/// Samples per VAD analysis window (32 ms at 16 kHz, matching Silero VAD).
pub const VAD_CHUNK: usize = 512;

/// Beam width of the full-context pass unless the host sets one ([`Options::beam`], [`Transcription::new`]); 1 is greedy.
pub const DEFAULT_BEAM: usize = 4;

/// Version of the library (API and TZF format support).
pub fn version() -> u32 {
    10
}

/// Per-stream voice-activity detector producing speech probabilities in `[0.0, 1.0]`.
pub trait VadInstance: Send {
    /// Speech probability for the next [`VAD_CHUNK`] (512) mono 16 kHz samples.
    fn chunk(&mut self, samples: &[f32]) -> f32;
}

/// Read-only, thread-safe factory creating independent [`VadInstance`] streams.
pub trait VadFactory: Send + Sync {
    /// Allocate a fresh per-stream VAD state.
    fn create(&self) -> Box<dyn VadInstance>;
}

/// Conservative RMS voice-activity fallback used when no neural VAD is attached.
///
/// The -66 dBFS (`0.0005`) floor rejects digital silence and quiet pauses while keeping
/// even very quiet speech voiced.
pub(crate) fn frame_is_voiced(frame: &[f32]) -> bool {
    if frame.is_empty() {
        return false;
    }
    let energy: f32 = frame.iter().map(|&s| s * s).sum::<f32>() / frame.len() as f32;
    energy > 0.0005 * 0.0005
}

/// Supported `.tzf` magic headers (`TZF1`..=`TZF7`).
pub fn is_tzf_magic(head: &[u8]) -> bool {
    head.len() >= 4
        && matches!(
            &head[..4],
            b"TZF1" | b"TZF2" | b"TZF3" | b"TZF4" | b"TZF5" | b"TZF6" | b"TZF7"
        )
}

/// The place of the one language to recognize in among a model's `codes`. `lang` is one of the codes (any case, `_` or
/// `-`), or a plain language whose variants the model has ("uz": the first of "uz-Latn", "uz-Cyrl"; what tinylid says
/// for them). Anything else is an error that says what to do: no language (even if the model has a single one), or a
/// list of them.
pub(crate) fn one_lang(codes: &[&str], lang: &str) -> Result<usize, String> {
    let lang = lang.trim();
    let same = |a: &str, b: &str| {
        a.len() == b.len()
            && a.bytes().zip(b.bytes()).all(|(a, b)| {
                a.eq_ignore_ascii_case(&b) || (matches!(a, b'-' | b'_') && matches!(b, b'-' | b'_'))
            })
    };
    let what = if lang.is_empty() {
        "no language given: "
    } else if lang.contains([',', ';', ' ', '|', '+']) {
        "several languages given: "
    } else if let Some(k) = codes.iter().position(|c| same(c, lang)) {
        return Ok(k);
    } else if let Some(k) = codes
        .iter()
        .position(|c| c.split(['-', '_']).next().is_some_and(|b| same(b, lang)))
    {
        return Ok(k);
    } else {
        "this model does not have the language given: "
    };
    let mut e = String::from(what);
    e.push_str("tinyasr recognizes in exactly one, of this model's: ");
    e.push_str(&codes.join(", "));
    e.push_str(
        ". To choose among several, run tinylid first (lid::Model::detect) and pass its answer",
    );
    Err(e)
}

/// A recognized word: its text (with punctuation) and times (s from the start of the audio). `join`: written without a
/// space before it (Khmer: a word is cut into syllables, Chinese into characters, each with its own times).
#[derive(Clone, Debug, PartialEq)]
pub struct Word {
    pub text: String,
    pub start: f32,
    pub end: f32,
    pub join: bool,
}

/// What recognition reports, in order.
#[derive(Clone, Debug, PartialEq)]
pub enum Event {
    /// Final words, after all earlier ones; they never change.
    Commit(Vec<Word>),
    /// Replaces all committed words of the session (emitted at `finish` when `tinypar` is loaded, formatted with full context).
    Replace(Vec<Word>),
    /// The words not final yet, replacing the previous `Partial`: `open` from the full-context re-decode, `tail` from
    /// the streaming pass after it (newest, least sure).
    Partial { open: Vec<Word>, tail: Vec<Word> },
    /// Diagnostics: the end-of-turn head at a pause (time s, P(the speaker has finished)).
    Eou { at: f32, p: f32 },
}

/// The loaded recognizer model; read-only, so one `Arc<Models>` can serve several sessions concurrently.
pub struct Models {
    pub(crate) asr: Arc<model::Model>,
    pub(crate) vad: Option<Arc<dyn VadFactory>>,
    pub(crate) para: Option<Arc<tinypar::TinyPar>>,
    #[cfg(feature = "std")]
    exec: Option<Arc<par::Exec>>,
}

impl Models {
    /// Load a `.tzf` recognizer from uncompressed bytes without a neural VAD.
    pub fn from_bytes(asr: &[u8]) -> Result<Models, &'static str> {
        Self::load(asr, None)
    }

    /// Load a `.tzf` recognizer from uncompressed bytes with an optional pluggable VAD.
    pub fn load(asr: &[u8], vad: Option<Arc<dyn VadFactory>>) -> Result<Models, &'static str> {
        Ok(Models {
            asr: Arc::new(crate::model::Model::from_bytes(asr)?),
            vad,
            para: None,
            #[cfg(feature = "std")]
            exec: None,
        })
    }

    /// Load a `.tzf` recognizer directly from a disk path without a neural VAD.
    /// Streams one tensor at a time so the full raw file is never held in RAM alongside the packed model.
    #[cfg(feature = "std")]
    pub fn from_file(asr: impl AsRef<std::path::Path>) -> Result<Models, &'static str> {
        Self::load_file(asr, None)
    }

    /// Load a `.tzf` recognizer directly from a disk path with an optional pluggable VAD.
    #[cfg(feature = "std")]
    pub fn load_file(
        asr: impl AsRef<std::path::Path>,
        vad: Option<Arc<dyn VadFactory>>,
    ) -> Result<Models, &'static str> {
        Ok(Models {
            asr: Arc::new(crate::model::Model::from_file(asr.as_ref())?),
            vad,
            para: None,
            exec: None,
        })
    }

    /// Attach or clear an optional pluggable VAD factory. Call before sharing.
    pub fn set_vad(&mut self, vad: Option<Arc<dyn VadFactory>>) {
        self.vad = vad;
    }

    /// Whether a pluggable neural VAD is attached.
    pub fn has_vad(&self) -> bool {
        self.vad.is_some()
    }

    /// Return a shallow clone sharing the loaded ASR weights (and optional paragrapher/executor)
    /// with a different VAD factory.
    pub fn with_vad(&self, vad: Option<Arc<dyn VadFactory>>) -> Models {
        Models {
            asr: Arc::clone(&self.asr),
            vad,
            para: self.para.clone(),
            #[cfg(feature = "std")]
            exec: self.exec.clone(),
        }
    }

    /// Bind an optional `tinypar` paragraph / line-break model (`.tpar`, uncompressed). `None` disables paragraphing.
    pub fn set_para(&mut self, para: Option<&[u8]>) -> Result<(), &'static str> {
        self.para = match para {
            Some(bytes) if !bytes.is_empty() => {
                Some(Arc::new(tinypar::TinyPar::from_bytes(bytes)?))
            }
            _ => None,
        };
        Ok(())
    }

    /// Bind an optional `tinypar` model from a file path. `None` disables paragraphing.
    #[cfg(feature = "std")]
    pub fn set_para_file(&mut self, para: Option<&std::path::Path>) -> Result<(), &'static str> {
        self.para = match para {
            Some(p) => {
                let bytes = std::fs::read(p).map_err(|_| "para file: cannot read")?;
                if bytes.is_empty() {
                    None
                } else {
                    Some(Arc::new(tinypar::TinyPar::from_bytes(&bytes)?))
                }
            }
            None => None,
        };
        Ok(())
    }

    /// Run the bigger steps on up to `threads` threads (1, the default: only the calling one).
    #[cfg(feature = "std")]
    pub fn set_threads(&mut self, threads: usize) {
        self.exec = (threads > 1).then(|| Arc::new(par::Exec::Pool(par::Pool::new(threads))));
    }

    /// Run the bigger steps through the host's parallel-for instead.
    #[cfg(feature = "std")]
    pub fn set_parallel_for(
        &mut self,
        threads: usize,
        f: impl Fn(usize, &(dyn Fn(usize) + Sync)) + Send + Sync + 'static,
    ) {
        self.exec = (threads > 1).then(|| Arc::new(par::Exec::Host(Box::new(f), threads)));
    }

    /// Runs `body` with the override executor if given, else this instance's threads.
    #[cfg(feature = "std")]
    pub(crate) fn with_exec<R>(
        &self,
        exec: Option<&Arc<par::Exec>>,
        body: impl FnOnce() -> R,
    ) -> R {
        let r = par::enter(exec.or(self.exec.as_ref()), body);
        pool::clear();
        r
    }

    #[cfg(not(feature = "std"))]
    pub(crate) fn with_exec<R>(&self, _exec: Option<&()>, body: impl FnOnce() -> R) -> R {
        let r = body();
        pool::clear();
        r
    }

    /// The languages of the recognizer: the codes its file names, in its order.
    pub fn langs(&self) -> Vec<&str> {
        self.asr.langs.iter().map(|l| l.code.as_str()).collect()
    }

    /// See [`one_lang`].
    pub(crate) fn one_lang(&self, lang: &str) -> Result<usize, String> {
        one_lang(&self.langs(), lang)
    }

    /// The code of the model's `k`-th language.
    pub(crate) fn code(&self, k: usize) -> &str {
        &self.asr.langs[k].code
    }

    /// Streaming chunk of the recognizer (ms).
    pub fn chunk_ms(&self) -> u32 {
        (self.asr.chunk * 20) as u32
    }

    /// Whether the loaded model carries an end-of-utterance head.
    pub fn has_head(&self) -> bool {
        self.asr.has_head()
    }

    /// P(the speaker has finished) at the end of `turn`; None without the head or for a turn too short to decode.
    pub(crate) fn eou(&self, turn: &[f32], lang: usize) -> Option<f32> {
        self.asr.full_head(turn, lang).1
    }
}

/// Session settings.
pub struct Options {
    /// A monotonic clock (s). Re-decodes are spaced by how long they took, to keep them under ~1/3 of real time on a
    /// slow device; without a clock their time is estimated as `decode_rtf` x the audio.
    pub clock: Option<Box<dyn Fn() -> f64 + Send>>,
    pub decode_rtf: f32,
    /// Beam width of the full-context pass (re-decodes of the open sentence); 1: greedy (fastest). Streaming text is
    /// always greedy.
    pub beam: usize,
    /// Save CPU in live sessions (for low/mid-range devices): run the end-of-turn head once per pause on a shorter
    /// window, count its time against the re-decode budget, and space out periodic re-decodes.
    pub low_cpu: bool,
}

impl Default for Options {
    fn default() -> Options {
        Options {
            clock: None,
            decode_rtf: 0.1,
            beam: DEFAULT_BEAM,
            low_cpu: false,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::one_lang;

    #[test]
    fn exactly_one_language() {
        let uz = ["en", "uz-Latn", "uz-Latin-Russian", "uz-Cyrl"];
        for (k, c) in uz.iter().enumerate() {
            assert_eq!(one_lang(&uz, c), Ok(k));
        }
        assert_eq!(one_lang(&uz, " UZ_cyrl "), Ok(3));
        assert_eq!(one_lang(&["bg", "sr", "sr_latn"], "sr"), Ok(1));
        assert_eq!(one_lang(&["bg", "sr", "sr_latn"], "sr-Latn"), Ok(2));
        assert_eq!(one_lang(&uz, "uz"), Ok(1));
        assert_eq!(one_lang(&["nl", "no-Bokmål", "no-Nynorsk"], "no"), Ok(1));
        assert_eq!(one_lang(&["fa"], "fa"), Ok(0));
        assert!(one_lang(&["fa"], "").is_err());
        assert!(one_lang(&["fa"], "en").is_err());
        assert!(one_lang(&["fa"], "fa,en").is_err());
    }

    #[test]
    fn several_or_none_point_to_tinylid() {
        let m = ["en", "ru", "uk"];
        for (lang, why) in [
            ("", "no language"),
            (" ", "no language"),
            ("en,ru", "several"),
            ("en ru", "several"),
            ("en,", "several"),
            ("de", "does not have"),
            ("e", "does not have"),
        ] {
            let e = one_lang(&m, lang).unwrap_err();
            assert!(
                e.contains(why) && e.contains("en, ru, uk") && e.contains("lid::Model::detect"),
                "{lang:?}: {e}"
            );
        }
    }
}
