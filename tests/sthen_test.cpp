#include "sthen.h"
#include "sthen_kernels.h"

#include <cassert>
#include <cmath>
#include <cstring>
#include <iostream>
#include <vector>

static void test_registry_qualification() {
    const char* names[] = {
        "B158", "I2_S", "TL1", "TL2", "TQ1_0", "TQ2_0",
        "Q2_K", "Q3_K_S", "Q3_K_M", "Q3_K_L",
        "Q4_0", "Q4_1", "Q4_K_S", "Q4_K_M",
        "Q5_0", "Q5_1", "Q5_K_S", "Q5_K_M",
        "Q6_K", "Q8_0", "Q8_K",
        "IQ1_S", "IQ1_M", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ2_M",
        "IQ3_XXS", "IQ3_S", "IQ3_M", "IQ4_NL", "IQ4_XS",
        "MXFP4", "MXFP6", "MXFP8", "NVFP4", "FP8", "F16", "BF16", "F32",
        "INT4", "INT8", "NF4", "GPTQ", "AWQ",
        "OpenBLAS", "MKL", "Accelerate", "oneDNN", "XNNPACK", "KleidiAI", "T-MAC"
    };
    static_assert(sizeof(names) / sizeof(names[0]) == STHEN_KERNEL_COUNT, "all declared kernels must be classified");

    std::vector<float> w(64);
    std::vector<double> x(32, 0.5);
    for (size_t i = 0; i < w.size(); ++i) w[i] = static_cast<float>(std::sin(static_cast<double>(i) * 0.37));

    int native = 0, reference = 0, unsupported = 0;
    for (const char* name : names) {
        sthen_kernel_kind_t kind;
        assert(sthen_kernel_from_name(name, &kind) == 0);

        sthen_kernel_info_t info{};
        assert(sthen_kernel_info(kind, &info) == 0);
        assert(info.kind == kind);
        assert(sthen_kernel_implementation(kind) != nullptr);
        assert(std::strlen(sthen_kernel_implementation(kind)) > 0);

        const auto support = sthen_kernel_support(kind);
        if (support == STHEN_KERNEL_UNSUPPORTED) {
            ++unsupported;
            assert(sthen_kernel_is_qualified(kind) == 0);
            assert(sthen_kernel_storage_bytes(kind, w.size()) == 0);
            size_t out_bytes = 123;
            uint8_t dummy[8] = {0};
            assert(sthen_kernel_quantize(kind, w.data(), w.size(), dummy, sizeof(dummy), &out_bytes) == STHEN_ERR_UNSUPPORTED);
            assert(out_bytes == 0);
            continue;
        }

        if (support == STHEN_KERNEL_NATIVE) {
            ++native;
            assert(sthen_kernel_is_qualified(kind) == 1);
        } else {
            ++reference;
            assert(support == STHEN_KERNEL_REFERENCE);
            assert(sthen_kernel_is_qualified(kind) == 0);
        }

        const size_t cap = sthen_kernel_storage_bytes(kind, w.size());
        assert(cap > 0);
        std::vector<uint8_t> packed(cap);
        size_t out_bytes = 0;
        assert(sthen_kernel_quantize(kind, w.data(), w.size(), packed.data(), packed.size(), &out_bytes) == STHEN_OK);
        assert(out_bytes == cap);

        std::vector<float> deq(w.size());
        assert(sthen_kernel_dequantize(kind, packed.data(), packed.size(), w.size(), deq.data(), deq.size()) == STHEN_OK);
        for (float v : deq) assert(std::isfinite(v));

        double mv[2] = {0, 0};
        assert(sthen_kernel_matvec(kind, STHEN_EXEC_PACK5, packed.data(), packed.size(), 2, 32, x.data(), mv, 2) == STHEN_OK);
        assert(std::isfinite(mv[0]) && std::isfinite(mv[1]));
    }

    assert(native == 12);
    assert(reference == 33);
    assert(unsupported == 7);
}

static void test_t5_registry_representation() {
    std::vector<float> w = {1.2f,-0.9f,0.0f,1.5f,-1.1f,-0.8f,0.0f,0.95f,-1.3f,0.1f};
    const size_t cap = sthen_kernel_storage_bytes(STHEN_KERNEL_B158, w.size());
    assert(cap == sizeof(double) + sthen_t5_storage_bytes(w.size()));

    std::vector<uint8_t> packed(cap);
    size_t out_bytes = 0;
    assert(sthen_kernel_quantize(STHEN_KERNEL_B158, w.data(), w.size(), packed.data(), packed.size(), &out_bytes) == STHEN_OK);

    double scale = 0.0;
    std::memcpy(&scale, packed.data(), sizeof(scale));
    assert(scale > 0.0);
    assert(sthen_validate_t5(packed.data() + sizeof(double), packed.size() - sizeof(double), w.size()) == STHEN_OK);

    std::vector<double> x = {1.0,-2.0,0.5,3.0,-1.5};
    double out[2] = {0,0};
    assert(sthen_kernel_matvec(STHEN_KERNEL_B158, STHEN_EXEC_PACK5, packed.data(), packed.size(), 2, 5, x.data(), out, 2) == STHEN_OK);
}

int main() {
    test_registry_qualification();
    test_t5_registry_representation();
    std::cout << "Sthen registry qualification: 12 native, 33 reference-only, 7 unsupported; no unqualified backend is advertised as native.\n";
    return 0;
}
