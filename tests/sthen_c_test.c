/* SPDX-License-Identifier: MIT */
#include "sthen.h"
#include "sthen_kernels.h"

#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

extern int sthen_noqeri_validate_nqonl_line(const uint8_t* line, size_t len);

static void test_canonical_t5(void) {
    float w[10] = {1.2f, -0.9f, 0.0f, 1.5f, -1.1f, -0.8f, 0.0f, 0.95f, -1.3f, 0.1f};
    uint8_t packed[2] = {0};
    double scale = 0.0;

    assert(sthen_b158_storage_bytes(10) == 2);
    assert(sthen_b158_storage_bytes(10) == sthen_t5_storage_bytes(10));
    assert(sthen_quantize_b158(w, 10, packed, sizeof(packed), &scale) == STHEN_OK);
    assert(sthen_validate_t5(packed, sizeof(packed), 10) == STHEN_OK);

    float deq[10] = {0};
    assert(sthen_dequantize_b158(packed, sizeof(packed), 10, scale, deq, 10) == STHEN_OK);

    double x[5] = {1.0, -2.0, 0.5, 3.0, -1.5};
    double out[2] = {0};
    assert(sthen_ternary_matvec_f64(packed, sizeof(packed), 2, 5, scale, x, out, 2) == STHEN_OK);
    for (size_t r = 0; r < 2; ++r) {
        double ref = 0.0;
        for (size_t col = 0; col < 5; ++col) ref += (double)deq[r * 5 + col] * x[col];
        assert(fabs(out[r] - ref) < 1e-8);
    }

    uint8_t invalid_code[1] = {243};
    assert(sthen_validate_t5(invalid_code, 1, 5) != STHEN_OK);

    float one[1] = {1.0f};
    uint8_t one_packed[1] = {0};
    double one_scale = 0.0;
    assert(sthen_quantize_b158(one, 1, one_packed, 1, &one_scale) == STHEN_OK);
    one_packed[0] = 2; /* +1 in digit 0, but non-neutral zero padding digits */
    assert(sthen_validate_t5(one_packed, 1, 1) != STHEN_OK);
}

static void test_legacy_i2_is_explicit(void) {
    float w[4] = {1.0f, 0.0f, -1.0f, 1.0f};
    uint8_t packed[1] = {0};
    double scale = 0.0;
    assert(sthen_i2_storage_bytes(4) == 1);
    assert(sthen_quantize_i2(w, 4, packed, 1, &scale) == STHEN_OK);
    float out[4] = {0};
    assert(sthen_dequantize_i2(packed, 1, 4, scale, out, 4) == STHEN_OK);
}

static void test_execution_strategies(void) {
    double x[8] = {0.5, -1.0, 2.0, 1.5, -0.5, 3.0, -2.0, 1.0};
    const double expected = 21.75;
    const char* names[7] = {"scalar","unrolled2","unrolled4","unrolled8","pack5","chunked3","accumulator"};
    for (int i = 0; i < 7; ++i) {
        sthen_exec_strategy_t strategy;
        assert(sthen_exec_strategy_from_name(names[i], &strategy) == 0);
        assert(strategy == (sthen_exec_strategy_t)(i + 1));
        assert(fabs(sthen_dot_f64(x, x, 8, strategy) - expected) < 1e-12);
    }
}

static void test_nqonl_structure(void) {
    const char* valid = "record=model config={hidden=128 dims=[1 2 3]}";
    const char* bad_quote = "record=\"unterminated";
    const char* bad_nested = "record={value=[1 2 3}";
    const char* bad_line = "record=model\nnext=record";
    const char* bad_tail = "record=";

    assert(sthen_noqeri_validate_nqonl_line((const uint8_t*)valid, strlen(valid)) == 0);
    assert(sthen_noqeri_validate_nqonl_line((const uint8_t*)bad_quote, strlen(bad_quote)) != 0);
    assert(sthen_noqeri_validate_nqonl_line((const uint8_t*)bad_nested, strlen(bad_nested)) != 0);
    assert(sthen_noqeri_validate_nqonl_line((const uint8_t*)bad_line, strlen(bad_line)) != 0);
    assert(sthen_noqeri_validate_nqonl_line((const uint8_t*)bad_tail, strlen(bad_tail)) != 0);
}

static void test_backend_status(void) {
    assert(sthen_kernel_support(STHEN_KERNEL_OPENBLAS) == STHEN_KERNEL_UNSUPPORTED);
    assert(sthen_kernel_storage_bytes(STHEN_KERNEL_OPENBLAS, 64) == 0);
    float src[4] = {1,2,3,4};
    uint8_t dst[16] = {0};
    size_t out_bytes = 99;
    assert(sthen_kernel_quantize(STHEN_KERNEL_OPENBLAS, src, 4, dst, sizeof(dst), &out_bytes) == STHEN_ERR_UNSUPPORTED);
    assert(out_bytes == 0);
}

int main(void) {
    test_canonical_t5();
    test_legacy_i2_is_explicit();
    test_execution_strategies();
    test_nqonl_structure();
    test_backend_status();
    puts("Sthen C qualification smoke tests passed.");
    return 0;
}
