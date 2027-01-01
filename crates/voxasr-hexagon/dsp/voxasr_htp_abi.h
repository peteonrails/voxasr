/*
 * Shared FastRPC wire ABI between the voxasr-hexagon Rust host runtime and
 * the Hexagon cDSP HVX skeleton library (libvoxasr_htp_v{73,75,79}.so).
 *
 * Every structure here is fixed-width, little-endian, and explicitly padded
 * so its layout is identical on 64-bit AArch64/x86-64 hosts and 32-bit ILP32
 * Hexagon cDSP cores.
 */

#ifndef VOXASR_HTP_ABI_H
#define VOXASR_HTP_ABI_H

#include <stdint.h>

#define VOXASR_HTP_MAGIC            0x56485450u /* "VHTP" */
#define VOXASR_HTP_ABI_VERSION      1u
#define VOXASR_HTP_MAX_BATCH_OPS    256u
#define VOXASR_HTP_SLOT_NONE        0xFFFFu

/* FastRPC method indices on voxasr_htp_skel_invoke (stateless URI). */
#define VOXASR_HTP_METHOD_PING       0u
#define VOXASR_HTP_METHOD_EXEC_BATCH 1u

/*
 * FastRPC method indices on voxasr_htp_skel_handle_invoke (_modver=1.0 URI):
 *   method 0 = QAIC _open
 *   method 1 = QAIC _close
 *   method 2 = PING
 *   method 3 = EXEC_BATCH
 */
#define VOXASR_HTP_HANDLE_METHOD_OPEN       0u
#define VOXASR_HTP_HANDLE_METHOD_CLOSE      1u
#define VOXASR_HTP_HANDLE_METHOD_PING       2u
#define VOXASR_HTP_HANDLE_METHOD_EXEC_BATCH 3u

/* Status codes returned in VoxasrHtpBatchRsp.status and skel_invoke. */
#define VOXASR_HTP_OK               0
#define VOXASR_HTP_ERR_BAD_PARAM   -1
#define VOXASR_HTP_ERR_ABI         -2
#define VOXASR_HTP_ERR_UNSUPPORTED -3
#define VOXASR_HTP_ERR_BAD_SLOT    -4
#define VOXASR_HTP_ERR_BOUNDS      -5

/* Op codes executed natively on Hexagon HVX. */
#define VOXASR_HTP_OP_NOP               0u
#define VOXASR_HTP_OP_MATMUL_F32        1u
#define VOXASR_HTP_OP_MATMUL_F16        2u
#define VOXASR_HTP_OP_MATMUL_Q8_0       3u
#define VOXASR_HTP_OP_MATMUL_Q4_K       4u
#define VOXASR_HTP_OP_MATMUL_Q5_K       5u
#define VOXASR_HTP_OP_MATMUL_Q6_K       6u
#define VOXASR_HTP_OP_LAYER_NORM        7u
#define VOXASR_HTP_OP_RMS_NORM          8u
#define VOXASR_HTP_OP_GLU               9u
#define VOXASR_HTP_OP_SWIGLU            10u
#define VOXASR_HTP_OP_ROPE              11u
#define VOXASR_HTP_OP_ROPE_INTERLEAVED  12u
#define VOXASR_HTP_OP_SOFTMAX           13u
#define VOXASR_HTP_OP_DWCONV1D          14u
#define VOXASR_HTP_OP_ACTIVATE          15u
#define VOXASR_HTP_OP_ELEMENTWISE       16u

/* Activation enum matching voxasr_core::ops::Act (stored in op.flags bits 0..2). */
#define VOXASR_HTP_ACT_NONE     0u
#define VOXASR_HTP_ACT_RELU     1u
#define VOXASR_HTP_ACT_SILU     2u
#define VOXASR_HTP_ACT_SIGMOID  3u
#define VOXASR_HTP_ACT_GELU     4u
#define VOXASR_HTP_ACT_MASK     0x7u

/* Matmul flag bits. */
#define VOXASR_HTP_MM_HAS_BIAS   (1u << 3)
#define VOXASR_HTP_MM_ACCUMULATE (1u << 4)

/* DWConv1d flag bits. */
#define VOXASR_HTP_DW_BN_SILU    (1u << 0)
#define VOXASR_HTP_DW_HAS_BIAS   (1u << 1)

/* Elementwise sub-opcodes (stored in op.flags). */
#define VOXASR_HTP_ELEM_ADD       0u /* out[i] += a[i] */
#define VOXASR_HTP_ELEM_SCALE_ADD 1u /* out[i] = alpha * a[i] + beta * b[i] */
#define VOXASR_HTP_ELEM_MUL       2u /* out[i] = a[i] * b[i] */

/* Batch header flags. */
#define VOXASR_HTP_BATCH_LOCK_HVX (1u << 0)

/* FastRPC scalar unpacking macros (from Qualcomm remote.h). */
#define VOXASR_SCALARS_METHOD(sc)     (((sc) >> 24) & 0x1fu)
#define VOXASR_SCALARS_INBUFS(sc)     (((sc) >> 16) & 0xffu)
#define VOXASR_SCALARS_OUTBUFS(sc)    (((sc) >> 8) & 0xffu)
#define VOXASR_SCALARS_INHANDLES(sc)  (((sc) >> 4) & 0x0fu)
#define VOXASR_SCALARS_OUTHANDLES(sc) ((sc) & 0x0fu)

typedef struct {
    uint32_t magic;
    uint32_t abi_version;
} VoxasrHtpPingReq;

typedef struct {
    uint32_t magic;
    uint32_t abi_version;
    uint32_t dsp_arch;
    uint32_t hvx_units;
    uint32_t hvx_width_bytes;
    uint32_t max_batch_ops;
    uint64_t supported_ops_mask;
} VoxasrHtpPingRsp;

typedef struct {
    uint32_t magic;
    uint32_t abi_version;
    uint32_t n_ops;
    uint32_t flags;
} VoxasrHtpBatchHeader;

typedef struct {
    int32_t  status;
    uint32_t failed_op;
    uint32_t ops_executed;
    uint32_t hvx_locked;
} VoxasrHtpBatchRsp;

typedef struct {
    uint16_t opcode;
    uint16_t flags;
    uint16_t slot_a;
    uint16_t slot_b;
    uint16_t slot_c;
    uint16_t slot_d;
    uint16_t slot_out;
    uint16_t reserved0;
    uint32_t off_a;
    uint32_t off_b;
    uint32_t off_c;
    uint32_t off_d;
    uint32_t off_out;
    uint32_t dim0;
    uint32_t dim1;
    uint32_t dim2;
    uint32_t dim3;
    uint32_t param0;
    uint32_t param1;
    uint32_t reserved1;
} VoxasrHtpOp;

#if defined(__STDC_VERSION__) && __STDC_VERSION__ >= 201112L
_Static_assert(sizeof(VoxasrHtpPingReq) == 8, "VoxasrHtpPingReq size");
_Static_assert(sizeof(VoxasrHtpPingRsp) == 32, "VoxasrHtpPingRsp size");
_Static_assert(sizeof(VoxasrHtpBatchHeader) == 16, "VoxasrHtpBatchHeader size");
_Static_assert(sizeof(VoxasrHtpBatchRsp) == 16, "VoxasrHtpBatchRsp size");
_Static_assert(sizeof(VoxasrHtpOp) == 64, "VoxasrHtpOp size");
#endif

#endif /* VOXASR_HTP_ABI_H */
