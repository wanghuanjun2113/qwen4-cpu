#pragma once
#include "state.hpp"

// A signed scale chooses which tail gets the extra level of an INT4 grid.
// For fixed codes q, <x,q>^2 / <q,q> is the recovered squared norm at
// the optimum scale. Keep the best projection across several clipping levels.
inline float grid128(const u16 *src, float peak) {
    if (peak == 0.f) return 1.e-20f;
    float best = 0, scale = peak / 7;
    float x[128];
    for (int i = 0; i < 128; i += 4)
        vst1q_f32(x + i, expand(vld1_u16(src + i)));
    for (float sign : {1.f, -1.f}) {
        for (float level : {7.f, 9.f, 11.f}) {
            float s = sign * (peak / level);
            for (int it = 0; it < 3; it++) {
                float32x4_t xy[4] = {}, yy[4] = {};
                float inv = 1.f / s;
                for (int i = 0; i < 128; i += 16) {
#pragma GCC unroll 4
                    for (int j = 0; j < 4; j++) {
                        auto v = vld1q_f32(x + i + 4 * j);
                        auto q = vrndnq_f32(vmulq_n_f32(v, inv));
                        q = vmaxq_f32(vdupq_n_f32(-8.f), vminq_f32(vdupq_n_f32(7.f), q));
                        xy[j] = vfmaq_f32(xy[j], v, q);
                        yy[j] = vfmaq_f32(yy[j], q, q);
                    }
                }
                auto total = [](const float32x4_t *v) {
                    return vaddvq_f32(vaddq_f32(vaddq_f32(v[0], v[1]), vaddq_f32(v[2], v[3])));
                };
                float a = total(xy), b = total(yy);
                if (!b) break;
                float next = a / b;
                if (a * next > best) {
                    best = a * next;
                    scale = next;
                }
                if (next == s) break;
                s = next;
            }
        }
    }
    return scale;
}
