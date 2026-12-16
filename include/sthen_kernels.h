#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* Software execution strategies. These are algorithm/reduction schedules, not
 * claims of seven independently supported CPU hardware architectures. */
typedef enum {
    STHEN_EXEC_AUTO = 0,
    STHEN_EXEC_SCALAR = 1,
    STHEN_EXEC_UNROLLED2 = 2,
    STHEN_EXEC_UNROLLED4 = 3,
    STHEN_EXEC_UNROLLED8 = 4,
    STHEN_EXEC_PACK5 = 5,
    STHEN_EXEC_CHUNKED3 = 6,
    STHEN_EXEC_ACCUMULATOR = 7
} sthen_exec_strategy_t;

typedef enum {
    STHEN_KERNEL_B158 = 0,
    STHEN_KERNEL_I2_S,
    STHEN_KERNEL_TL1,
    STHEN_KERNEL_TL2,
    STHEN_KERNEL_TQ1_0,
    STHEN_KERNEL_TQ2_0,
    STHEN_KERNEL_Q2_K,
    STHEN_KERNEL_Q3_K_S,
    STHEN_KERNEL_Q3_K_M,
    STHEN_KERNEL_Q3_K_L,
    STHEN_KERNEL_Q4_0,
    STHEN_KERNEL_Q4_1,
    STHEN_KERNEL_Q4_K_S,
    STHEN_KERNEL_Q4_K_M,
    STHEN_KERNEL_Q5_0,
    STHEN_KERNEL_Q5_1,
    STHEN_KERNEL_Q5_K_S,
    STHEN_KERNEL_Q5_K_M,
    STHEN_KERNEL_Q6_K,
    STHEN_KERNEL_Q8_0,
    STHEN_KERNEL_Q8_K,
    STHEN_KERNEL_IQ1_S,
    STHEN_KERNEL_IQ1_M,
    STHEN_KERNEL_IQ2_XXS,
    STHEN_KERNEL_IQ2_XS,
    STHEN_KERNEL_IQ2_S,
    STHEN_KERNEL_IQ2_M,
    STHEN_KERNEL_IQ3_XXS,
    STHEN_KERNEL_IQ3_S,
    STHEN_KERNEL_IQ3_M,
    STHEN_KERNEL_IQ4_NL,
    STHEN_KERNEL_IQ4_XS,
    STHEN_KERNEL_MXFP4,
    STHEN_KERNEL_MXFP6,
    STHEN_KERNEL_MXFP8,
    STHEN_KERNEL_NVFP4,
    STHEN_KERNEL_FP8,
    STHEN_KERNEL_F16,
    STHEN_KERNEL_BF16,
    STHEN_KERNEL_F32,
    STHEN_KERNEL_INT4,
    STHEN_KERNEL_INT8,
    STHEN_KERNEL_NF4,
    STHEN_KERNEL_GPTQ,
    STHEN_KERNEL_AWQ,
    STHEN_KERNEL_OPENBLAS,
    STHEN_KERNEL_MKL,
    STHEN_KERNEL_ACCELERATE,
    STHEN_KERNEL_ONEDNN,
    STHEN_KERNEL_XNNPACK,
    STHEN_KERNEL_KLEIDIAI,
    STHEN_KERNEL_TMAC,
    STHEN_KERNEL_COUNT
} sthen_kernel_kind_t;

typedef enum {
    STHEN_KERNEL_UNSUPPORTED = 0,
    STHEN_KERNEL_REFERENCE = 1,
    STHEN_KERNEL_NATIVE = 2
} sthen_kernel_support_t;

typedef struct {
    sthen_kernel_kind_t kind;
    const char* name;
    size_t block_size;
    size_t type_bytes;
    double bits_per_weight;
    int is_backend;
    int is_ternary;
} sthen_kernel_info_t;

void sthen_set_exec_strategy(sthen_exec_strategy_t strategy);
sthen_exec_strategy_t sthen_get_exec_strategy(void);
const char* sthen_exec_strategy_name(sthen_exec_strategy_t strategy);
int sthen_exec_strategy_from_name(const char* name, sthen_exec_strategy_t* out_strategy);

int sthen_kernel_info(sthen_kernel_kind_t kind, sthen_kernel_info_t* out_info);
const char* sthen_kernel_name(sthen_kernel_kind_t kind);
int sthen_kernel_from_name(const char* name, sthen_kernel_kind_t* out_kind);
size_t sthen_kernel_storage_bytes(sthen_kernel_kind_t kind, size_t count);

/* Every one of the 52 declared IDs has an explicit support status and an
 * implementation-family identifier. Declared != independently qualified. */
sthen_kernel_support_t sthen_kernel_support(sthen_kernel_kind_t kind);
const char* sthen_kernel_implementation(sthen_kernel_kind_t kind);
int sthen_kernel_is_qualified(sthen_kernel_kind_t kind);

intptr_t sthen_kernel_quantize(
    sthen_kernel_kind_t kind, const float* src, size_t count,
    uint8_t* dst_packed, size_t dst_capacity, size_t* out_bytes);
intptr_t sthen_kernel_dequantize(
    sthen_kernel_kind_t kind, const uint8_t* src_packed, size_t src_bytes,
    size_t count, float* dst, size_t dst_capacity);
intptr_t sthen_kernel_matvec(
    sthen_kernel_kind_t kind, sthen_exec_strategy_t strategy,
    const uint8_t* w_packed, size_t w_bytes, size_t rows, size_t cols,
    const double* x, double* out, size_t out_capacity);

intptr_t sthen_ternary_matvec_strategy_f64(
    sthen_exec_strategy_t strategy,
    const uint8_t* w_packed, size_t w_bytes, size_t rows, size_t cols,
    double scale, const double* x, double* out, size_t out_capacity);

double sthen_dot_f64(
    const double* a, const double* b, size_t n, sthen_exec_strategy_t strategy);

#ifdef __cplusplus
}
#endif
