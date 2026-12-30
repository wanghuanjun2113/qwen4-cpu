#include "../simd.hpp"
#include <cassert>
#include <cstdio>
#include <random>

// In particular, -128 * -128 twice does not fit a signed 16-bit sum.
template <int lane> void check(const int8_t *a, const int8_t *b) {
    const auto x = vld1q_s8(a), y = vld1q_s8(b);
    auto initial = vdupq_n_s32(-17);
    auto z = dot_i8(initial, x, y);
    auto w = dot_lane<lane>(initial, x, y);
    for (int i = 0; i < 4; i++) {
        int acc = -17, selected = -17;
        for (int j = 0; j < 4; j++) {
            acc += a[i * 4 + j] * b[i * 4 + j];
            selected += a[i * 4 + j] * b[lane * 4 + j];
        }
        assert(z[i] == acc && w[i] == selected);
    }
}

int main() {
    std::mt19937 gen(83);
    int8_t a[16], b[16];
    for (int i = 0; i < 10000; i++) {
        for (int j = 0; j < 16; j++) {
            a[j] = i ? int(gen() % 256) - 128 : -128;
            b[j] = i ? int(gen() % 256) - 128 : -128;
        }
        check<0>(a, b);
        check<1>(a, b);
        check<2>(a, b);
        check<3>(a, b);
    }
    puts("Signed INT8 dot products and all four lanes match scalar sums");
}
