# The parity corpus: the engine's bench clips plus public AMI/VoxConverse cuts.
FIX=$HOME/Work/voxtype/.worktrees/rattle-poc/tests/fixtures/vad
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
CLIPS="$FIX/speech_hello.wav $FIX/speech_long.wav $FIX/speech_quiet.wav $FIX/speech_padded.wav
$HOME/Work/rattle-src/fixtures/hello16k.wav $HOME/Work/rattle-src/transcribe-rt/fixtures/long30.wav $ROOT/bench/long35.wav
$(ls $ROOT/bench/corpus/*.wav | tr '\n' ' ')"
MD=$HOME/.local/share/voxtype/models
REFCPU=$HOME/Work/rattle-src/ref-native/target/release/transcribe-ref
REFVK=$HOME/Work/voxasr-engine/tools/reftool/target/release/reftool
LOCK=/home/pete/Work/rattle-src/bench.lock
