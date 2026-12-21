# The Whisper parity corpus and tools.
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
FIX=$HOME/Work/voxtype/tests/fixtures/vad
AUD=$ROOT/models-cache/audio
# Speech first, then the degenerate inputs (silence, noise, tones).
CLIPS="$FIX/speech_hello.wav $FIX/speech_long.wav $FIX/speech_quiet.wav $FIX/speech_padded.wav
$HOME/Work/rattle-src/fixtures/hello16k.wav $AUD/long30.wav $ROOT/bench/long35.wav $AUD/long55.wav
$(ls $AUD/corpus/*.wav | tr '\n' ' ')
$AUD/silence5.wav $FIX/silence_2s.wav $FIX/white_noise.wav $FIX/low_noise.wav $FIX/tone_440hz.wav $FIX/mixed_tones.wav"
MD=$HOME/.local/share/voxtype/models
NAT=${NAT:-$ROOT/target-dev/release/voxasr}
REFCPU=$ROOT/tools/whisperref/target-cpu/release/whisperref
REFVK=$ROOT/tools/whisperref/target-vk/release/whisperref
LOCK=/home/pete/Work/rattle-src/bench.lock
# Multilingual: LibriVox cuts (public domain; models-cache/audio/SOURCES.txt)
# in 7 languages, plus two English clips.
MLCLIPS="$(ls $AUD/ml/*.wav | tr '\n' ' ') $FIX/speech_long.wav $AUD/corpus/c1_IS1009a_300_14.wav"
[ "${CLIPSET:-en}" = ml ] && CLIPS=$MLCLIPS
# Inputs that fall back to sampling or beam search: silence, noise, tones,
# quiet speech.
DEGEN="$FIX/speech_quiet.wav $AUD/silence5.wav $FIX/silence_2s.wav $FIX/white_noise.wav $FIX/low_noise.wav $FIX/tone_440hz.wav $FIX/mixed_tones.wav $AUD/corpus/c1_IS1009a_300_14.wav"
[ "${CLIPSET:-en}" = degen ] && CLIPS=$DEGEN
# Before each new shared-lock job: let a queued exclusive waiter go first
# (flock has no FIFO; overlapping shared holders starve it).
yield_lock() { while grep -q -- '-> FLOCK  ADVISORY  WRITE .*:44742734 ' /proc/locks; do sleep 5; done; }
