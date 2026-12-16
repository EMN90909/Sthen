#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define STHEN_OK                 0
#define STHEN_ERR_INVALID       -1
#define STHEN_ERR_NONFINITE     -2
#define STHEN_ERR_ALLOC         -3
#define STHEN_ERR_IO            -4
#define STHEN_ERR_FORMAT        -5
#define STHEN_ERR_UNSUPPORTED   -6
#define STHEN_ERR_NOT_QUALIFIED -7

/* Canonical Sthen BitNet 1.58 storage is T5: five ternary weights per byte.
 * Each byte is a base-3 number whose five digits encode {-1,0,+1} as {0,1,2}.
 * Codes 243..255 are invalid; unused digits in the final byte must be 1 (zero).
 */
size_t sthen_b158_storage_bytes(size_t count);
intptr_t sthen_quantize_b158(
    const float* src, size_t count, uint8_t* dst_packed,
    size_t dst_capacity, double* out_scale);
intptr_t sthen_dequantize_b158(
    const uint8_t* src_packed, size_t src_bytes, size_t count,
    double scale, float* dst, size_t dst_capacity);

/* Explicit T5 names are aliases for the canonical b158 representation. */
size_t sthen_t5_storage_bytes(size_t count);
intptr_t sthen_validate_t5(const uint8_t* packed, size_t src_bytes, size_t count);
intptr_t sthen_quantize_t5(
    const float* src, size_t count, uint8_t* dst_packed,
    size_t dst_capacity, double* out_scale);
intptr_t sthen_dequantize_t5(
    const uint8_t* src_packed, size_t src_bytes, size_t count,
    double scale, float* dst, size_t dst_capacity);

/* Legacy four-2-bit-code storage is retained only for compatibility with old
 * I2/B158 artifacts. New models must use canonical T5. */
size_t sthen_i2_storage_bytes(size_t count);
intptr_t sthen_quantize_i2(
    const float* src, size_t count, uint8_t* dst_packed,
    size_t dst_capacity, double* out_scale);
intptr_t sthen_dequantize_i2(
    const uint8_t* src_packed, size_t src_bytes, size_t count,
    double scale, float* dst, size_t dst_capacity);

intptr_t sthen_ternary_matvec_f64(
    const uint8_t* w_packed, size_t w_bytes, size_t rows, size_t cols,
    double scale, const double* x, double* out, size_t out_capacity);
intptr_t sthen_ternary_gemm_f64(
    const uint8_t* w_packed, size_t w_bytes, size_t rows, size_t cols,
    double scale, const double* x, size_t batch, double* out, size_t out_capacity);

/* Explicit T5 spellings for callers that want to state the representation. */
intptr_t sthen_ternary_matvec_t5_f64(
    const uint8_t* w_packed, size_t w_bytes, size_t rows, size_t cols,
    double scale, const double* x, double* out, size_t out_capacity);
intptr_t sthen_ternary_gemm_t5_f64(
    const uint8_t* w_packed, size_t w_bytes, size_t rows, size_t cols,
    double scale, const double* x, size_t batch, double* out, size_t out_capacity);

struct NqnxGemm {
    const double* left;
    size_t rows;
    size_t inner;
    const double* right;
    size_t cols;
    double* out;
    size_t capacity;
};
intptr_t nqnx_gemm(const struct NqnxGemm* request);

struct NqnxSoftmax {
    const double* input;
    size_t rows;
    size_t cols;
    double* out;
    size_t capacity;
    uint32_t causal;
};
intptr_t nqnx_softmax(const struct NqnxSoftmax* request);

intptr_t sthen_compress_nqnx_file(const char* input_path, const char* output_path);
intptr_t sthen_compress_external_dir(const char* input_dir, const char* output_dir, int keep_norms_f32);
intptr_t sthen_run_nqnx_file(
    const char* model_path, const double* input_data, size_t input_len,
    double* output_data, size_t output_capacity, size_t* out_len);
intptr_t sthen_generate_transformer(
    const char* model_dir, const int32_t* prompt_tokens, size_t prompt_len,
    size_t new_tokens, int32_t* out_tokens, size_t out_capacity);

typedef struct {
    int64_t* i64_out;
    double* f64_out;
    float* f32_out;
    uint8_t* bool_out;
    uint8_t* validity_bits;
    uint32_t* dict_codes_out;
    char* str_arena;
    size_t str_arena_cap;
    size_t str_arena_used;
    uint32_t* str_offsets;
    uint32_t* str_lens;
} SthenColOut;

intptr_t sthen_parse_nqsvbe_to_buffers(
    const uint8_t* buf, size_t len, SthenColOut* cols_out, size_t max_cols,
    size_t* out_nrows, size_t* out_ncols, uint32_t* out_format_ver);
intptr_t sthen_parse_nqonle_to_tokens(
    const uint8_t* buf, size_t len, int64_t* out_tokens, size_t max_tokens,
    size_t* out_token_count, uint64_t* out_sample_offsets, size_t max_samples,
    size_t* out_sample_count, size_t* out_record_count, uint32_t* out_profile);

#ifdef __cplusplus
}
#endif
