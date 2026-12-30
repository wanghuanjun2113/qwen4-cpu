#pragma once
#include <arm_neon.h>

// Only for sigmoid and shifted softmax. Values outside [-80,80] are
// effectively saturated for these two operations. Range reduction keeps
// the polynomial input in [-log(2)/2,+log(2)/2] with a split ln(2).
inline float32x4_t exp4(float32x4_t x) {
    x = vmaxq_f32(vdupq_n_f32(-80.f), vminq_f32(vdupq_n_f32(80.f), x));
    auto k = vcvtnq_s32_f32(vmulq_n_f32(x, 1.4426950408889634f));
    auto n = vcvtq_f32_s32(k);
    auto r = vfmsq_n_f32(x, n, .693145751953125f);
    r = vfmsq_n_f32(r, n, 1.4286068203094172e-6f);
    auto r2 = vmulq_f32(r, r);
    auto a = vfmaq_n_f32(vdupq_n_f32(.5f), r, 1.f / 6);
    auto b = vfmaq_n_f32(vdupq_n_f32(1.f / 24), r, 1.f / 120);
    auto c = vfmaq_n_f32(vdupq_n_f32(1.f / 720), r, 1.f / 5040);
    auto tail = vfmaq_f32(a, r2, vfmaq_f32(b, r2, c));
    auto poly = vaddq_f32(vdupq_n_f32(1.f), vfmaq_f32(r, r2, tail));
    auto power = vshlq_n_s32(vaddq_s32(k, vdupq_n_s32(127)), 23);
    return vmulq_f32(vreinterpretq_f32_s32(power), poly);
}
inline float32x4_t sigmoid4(float32x4_t x) {
    auto one = vdupq_n_f32(1.f);
    return vdivq_f32(one, vaddq_f32(one, exp4(vnegq_f32(x))));
}
inline float32x4_t silu4(float32x4_t x) {
    return vmulq_f32(x, sigmoid4(x));
}
