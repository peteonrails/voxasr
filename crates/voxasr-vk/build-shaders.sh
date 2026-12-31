#!/bin/sh
# Compile shaders/*.comp to spv/*.spv with glslc. The SPIR-V is committed so
# building voxasr needs no shader compiler.
#   build-shaders.sh          rebuild spv/
#   build-shaders.sh --check  fail if any committed .spv differs from a fresh build
set -e
cd "$(dirname "$0")"
KERNELS="gemm_f16 gemm_f32 layernorm glu dwconv1d attention conv2d_s2 dwconv2d_s2 gemm_reduce attention_long gemv_f16 dec_step argmax gemm_small16 gemm_small32 gemm_small64 attention_flash gemm_big4 gemm_big8 gemm_q8 gemm_small16_q8 gemm_small32_q8 gemm_small64_q8 gemm_big4_q8 gemv_q8 quant_q8 attention_plain act attention_flash64 attention_plain_flash repack_q8 gemm_q4k gemm_small16_q4k gemm_small32_q4k gemm_small64_q4k gemm_big4_q4k gemm_q6k gemm_small16_q6k gemm_small32_q6k gemm_small64_q6k gemm_big4_q6k quant_q8k mha mha_combine attention_flash160 gemv1_q8 gemv1_q4k gemv1_q6k quant_q8i gemm_big4_q8i gemm_big4_q4ki dwconv1d_plain unfold1d rope copy_cols add_to add im2col3 attention_rows64 gemv1_f16 gemm_cm_f16 gemm_cm_q8 gemm_cm_q4k rmsnorm rope_interleaved scale_add gated_mul temporal_mean_add unfold2d dwconv2d_k3 transpose_last2 swiglu mul gemm_q5k gemm_small16_q5k gemm_small32_q5k gemm_small64_q5k gemm_big4_q5k gemv1_q5k attention_window"
out=spv
if [ "$1" = "--check" ]; then
  out=$(mktemp -d)
  trap 'rm -rf "$out"' EXIT
fi
for k in $KERNELS; do
  glslc --target-env=vulkan1.2 -O -o "$out/$k.spv" "shaders/$k.comp"
done
if [ "$1" = "--check" ]; then
  stale=0
  for k in $KERNELS; do
    if ! cmp -s "$out/$k.spv" "spv/$k.spv"; then
      echo "stale: spv/$k.spv (run crates/voxasr-vk/build-shaders.sh)" >&2
      stale=1
    fi
  done
  for f in spv/*.spv; do
    k=$(basename "$f" .spv)
    case " $KERNELS " in *" $k "*) ;; *) echo "orphan: $f" >&2; stale=1 ;; esac
  done
  exit $stale
fi
