#include "../grid.hpp"
#include <random>
#include <cassert>
int main() {
    mt19937 g(71);
    normal_distribution<float> dist(0, .09f);
    u16 x[128] = {};
    assert(grid128(x, 0) > 0);
    double base = 0, fit = 0;
    int count = 0;
    for (int t = 0; t < 24000; t++) {
        float peak = 0;
        for (int i = 0; i < 128; i++) {
            float z = dist(g) * (i == 3 && t % 3 == 1 ? 4.f : 1.f);
            uint32_t u;
            memcpy(&u, &z, 4);
            x[i] = u >> 16;
            peak = max(peak, fabs(bf(x[i])));
        }
        float s = peak / 7;
        auto loss = [&](float s) {
            double v = 0;
            for (auto z : x) {
                float q = clamp(nearbyintf(bf(z) * (1.f / s)), -8.f, 7.f);
                double d = bf(z) - s * q;
                v += d * d;
            }
            return v;
        };
        for (int i = 0; i < 3; i++) {
            float a = 0, b = 0;
            for (auto z : x) {
                float q = clamp(nearbyintf(bf(z) * (1.f / s)), -8.f, 7.f);
                a += q * bf(z);
                b += q * q;
            }
            s = a / b;
        }
        auto g = grid128(x, peak);
        double error = loss(g), ref = loss(s);
        base += ref;
        fit += error;
        count += (error > ref + 1.e-6);
    }
    printf("average MSE ratio %.6f; groups with higher MSE by >1e-6 %d of 24000\n", fit / base, count);
    assert(fit < base);
}
