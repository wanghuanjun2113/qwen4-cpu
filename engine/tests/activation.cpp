#include "../activation.hpp"
#include <cmath>
#include <cstdio>
#include <algorithm>

int main() {
    double max_rel = 0, max_abs = 0, max_silu = 0;
    for (int i = -819200; i < 819200; i += 4) {
        float x[4], a[4], b[4], c[4];
        for (int j = 0; j < 4; j++)
            x[j] = (i + j) / 8192.f;
        auto v = vld1q_f32(x);
        vst1q_f32(a, exp4(v));
        vst1q_f32(b, sigmoid4(v));
        vst1q_f32(c, silu4(v));
        for (int j = 0; j < 4; j++) {
            double t = x[j], sig = 1 / (1 + exp(-t));
            if (fabs(t) <= 80) max_rel = std::max(max_rel, fabs(a[j] / exp(t) - 1));
            max_abs = std::max(max_abs, fabs(b[j] - sig));
            max_silu = std::max(max_silu, fabs(c[j] - sig * t));
        }
    }
    printf("exp_relative %.9g sigmoid_absolute %.9g silu_absolute %.9g\n", max_rel, max_abs, max_silu);
    return max_rel > 2.e-7 || max_abs > 2.e-7 || max_silu > 3.e-6;
}
