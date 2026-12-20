# Parakeet Ultra parity corpus: the engine's short bench clips, the 15-35 s
# AMI/VoxConverse cuts (bench/corpus), and 40-120 s public cuts made by
# make_long.sh into scratch/long (gitignored).
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
FIX=$HOME/Work/voxtype/.worktrees/rattle-poc/tests/fixtures/vad
CORPUS=${CORPUS:-$HOME/Work/voxasr-engine-wt/cohere/bench/corpus}
SHORT="$FIX/speech_hello.wav $FIX/speech_long.wav $FIX/speech_quiet.wav $FIX/speech_padded.wav
$HOME/Work/rattle-src/fixtures/hello16k.wav $HOME/Work/rattle-src/transcribe-rt/fixtures/long30.wav $ROOT/bench/long35.wav
$(ls $CORPUS/*.wav | tr '\n' ' ')"
LONG="$(ls $ROOT/scratch/long/*.wav | tr '\n' ' ')"
CLIPS="$SHORT $LONG"
MD=$HOME/.local/share/voxtype/models
REF=$HOME/Work/voxasr-engine/tools/reftool/target/release/reftool
LOCK=/home/pete/Work/rattle-src/bench.lock
