//! Diarizer stream properties on real audio, on the CPU. Needs the
//! Sortformer GGUF and a WAV: VOXASR_SORTFORMER_MODEL and VOXASR_DIAR_WAV
//! (defaults: the research checkout's model and mix4 fixture). Skipped, with
//! a note, when either is missing.

use voxasr::device::Choice;
use voxasr::{DiarUpdate, DiarizeMode, DiarizeParams, Runtime, RuntimeOptions, Turn};

fn inputs() -> Option<(String, Vec<f32>)> {
    let home = std::env::var("HOME").unwrap_or_default();
    let model = std::env::var("VOXASR_SORTFORMER_MODEL").unwrap_or(format!("{}/Work/voxasr-research/models/diar_streaming_sortformer_4spk-v2.1-Q8_0.gguf", home));
    let wav = std::env::var("VOXASR_DIAR_WAV").unwrap_or(format!("{}/Work/voxasr-research/data/bench/mix4.wav", home));
    let (Ok(_), Ok(bytes)) = (std::fs::metadata(&model), std::fs::read(&wav)) else {
        eprintln!("skipped: no Sortformer model or audio (set VOXASR_SORTFORMER_MODEL, VOXASR_DIAR_WAV)");
        return None;
    };
    Some((model, voxasr::wav::parse(&bytes).expect("wav")))
}

/// Run the stream over `pcm` in `feed`-sample slices, flushing at the end.
fn run(d: &mut voxasr::DiarizeStream, pcm: &[f32], feed: usize) -> (Vec<f32>, Vec<Turn>) {
    let mut probs = Vec::new();
    let mut turns = Vec::new();
    let mut take = |u: DiarUpdate| {
        probs.extend(u.probs);
        turns.extend(u.turns);
    };
    for part in pcm.chunks(feed) {
        take(d.feed(part).unwrap());
    }
    take(d.flush().unwrap());
    (probs, whole(turns))
}

/// The latest report of each (slot, start).
fn whole(mut t: Vec<Turn>) -> Vec<Turn> {
    t.sort_by_key(|x| (x.slot, x.t0_ms, x.t1_ms));
    let mut out: Vec<Turn> = Vec::new();
    for x in t {
        match out.last_mut() {
            Some(l) if l.slot == x.slot && l.t0_ms == x.t0_ms => *l = x,
            _ => out.push(x),
        }
    }
    out
}

#[test]
fn fixed_grid_is_slice_and_snapshot_invariant() {
    let Some((path, pcm)) = inputs() else { return };
    let rt = Runtime::new(RuntimeOptions { threads: 4, ..Default::default() }).unwrap();
    let model = rt.load(&path, &Choice::Cpu).unwrap();
    let p = DiarizeParams { mode: DiarizeMode::FixedGrid, ..Default::default() };
    let mut d = model.diarizer(p).unwrap();
    let (whole_probs, whole_turns) = run(&mut d, &pcm, pcm.len());
    assert!(!whole_turns.is_empty() && whole_turns.iter().all(|t| !t.open && t.t1_ms > t.t0_ms));
    for secs in [7usize, 1] {
        d.reset();
        let (p2, t2) = run(&mut d, &pcm, secs * 16000);
        assert!(p2 == whole_probs, "{} s feeds changed the probabilities", secs);
        assert!(t2 == whole_turns, "{} s feeds changed the turns", secs);
    }
    // Half, snapshot, a new stream restores and finishes.
    d.reset();
    let half = pcm.len() / 2 / 16000 * 16000;
    let mut probs = Vec::new();
    let mut turns = Vec::new();
    for part in pcm[..half].chunks(16000) {
        let u = d.feed(part).unwrap();
        probs.extend(u.probs);
        turns.extend(u.turns);
    }
    let snap = d.snapshot();
    let mut e = model.diarizer(p).unwrap();
    e.restore(&snap).unwrap();
    assert_eq!(e.samples_fed() as usize, half);
    for part in pcm[half..].chunks(16000) {
        let u = e.feed(part).unwrap();
        probs.extend(u.probs);
        turns.extend(u.turns);
    }
    let u = e.flush().unwrap();
    probs.extend(u.probs);
    turns.extend(u.turns);
    assert!(probs == whole_probs, "restore changed the probabilities");
    assert!(whole(turns) == whole_turns, "restore changed the turns");
    // A snapshot from other settings is refused.
    let mut f = model.diarizer(DiarizeParams::default()).unwrap();
    assert!(f.restore(&snap).is_err());
}

#[test]
fn on_feed_commits_each_feed() {
    let Some((path, pcm)) = inputs() else { return };
    let rt = Runtime::new(RuntimeOptions { threads: 4, ..Default::default() }).unwrap();
    let model = rt.load(&path, &Choice::Cpu).unwrap();
    let mut d = model.diarizer(DiarizeParams { mode: DiarizeMode::OnFeed { min_chunk_ms: 0 }, ..Default::default() }).unwrap();
    let mut fed = 0usize;
    let mut last_committed = 0i64;
    for part in pcm.chunks(30 * 16000) {
        let u = d.feed(part).unwrap();
        fed += part.len();
        let fed_ms = (fed / 16) as i64;
        assert!(u.committed_ms >= last_committed && u.committed_ms <= fed_ms);
        if part.len() == 30 * 16000 {
            assert!(fed_ms - u.committed_ms <= 170, "mode A left {} ms pending", fed_ms - u.committed_ms);
        }
        // Open turns end exactly at the commit point.
        assert!(u.turns.iter().all(|t| !t.open || t.t1_ms == u.committed_ms));
        last_committed = u.committed_ms;
    }
    let u = d.flush().unwrap();
    assert!(u.turns.iter().all(|t| !t.open));
    assert_eq!(u.committed_ms, (pcm.len() / 160 + 7) as i64 / 8 * 80);
}

#[test]
fn stream_is_send() {
    fn send<T: Send>() {}
    send::<voxasr::DiarizeStream>();
    send::<std::sync::Arc<voxasr::Model>>();
}
