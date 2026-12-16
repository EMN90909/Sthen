#include "sthen.h"
#include "sthen_kernels.h"

#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

extern "C" {
double sthen_noqeri_dot_f64(const double* a, const double* b, size_t n, int strategy);
intptr_t sthen_noqeri_ternary_matvec_f64(
    int strategy, const uint8_t* w_packed, size_t w_bytes,
    size_t rows, size_t cols, double scale, const double* x, double* out, size_t out_cap);
}

int main() {
    std::vector<float> w = {
        1.0f,-1.0f,0.0f,1.0f,-1.0f,0.0f,1.0f,-1.0f,
        -1.0f,1.0f,1.0f,0.0f,0.0f,-1.0f,1.0f,1.0f
    };
    std::vector<uint8_t> packed(sthen_b158_storage_bytes(w.size()));
    double scale = 0.0;
    assert(sthen_quantize_b158(w.data(), w.size(), packed.data(), packed.size(), &scale) == STHEN_OK);
    assert(sthen_validate_t5(packed.data(), packed.size(), w.size()) == STHEN_OK);

    std::vector<double> x = {0.5,-1.0,2.0,1.5,-0.5,3.0,-2.0,1.0};
    double ref[2] = {0,0};
    assert(sthen_ternary_matvec_t5_f64(packed.data(), packed.size(), 2, 8, scale, x.data(), ref, 2) == STHEN_OK);

    for (int strategy = 1; strategy <= 7; ++strategy) {
        double out[2] = {0,0};
        assert(sthen_noqeri_ternary_matvec_f64(strategy, packed.data(), packed.size(), 2, 8, scale, x.data(), out, 2) == STHEN_OK);
        assert(std::abs(out[0] - ref[0]) < 1e-12);
        assert(std::abs(out[1] - ref[1]) < 1e-12);

        const double d = sthen_noqeri_dot_f64(x.data(), x.data(), x.size(), strategy);
        assert(std::abs(d - 21.75) < 1e-12);
    }

    std::cout << "Noqeri T5 parity passed across all seven Sthen software execution strategies.\n";
    return 0;
}
