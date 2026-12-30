#pragma once

// Only the ARM dot-product extension is optional on the native AArch64 path.
// Keep signed products wide until the four-byte reduction is complete.
#if defined(Q4_SDOT) || defined(Q4_NEON)
#include <arm_neon.h>
#else
#include "portable.hpp"
#endif

inline int32x4_t dot_i8(int32x4_t acc, int8x16_t a, int8x16_t b) {
#if defined(Q4_SDOT)
    return vdotq_s32(acc, a, b);
#elif defined(Q4_NEON)
    auto lo = vmull_s8(vget_low_s8(a), vget_low_s8(b));
    auto hi = vmull_s8(vget_high_s8(a), vget_high_s8(b));
    return vaddq_s32(acc, vpaddq_s32(vpaddlq_s16(lo), vpaddlq_s16(hi)));
#elif defined(Q4_AVX2)
    auto x = _mm256_cvtepi8_epi16((__m128i)a);
    auto y = _mm256_cvtepi8_epi16((__m128i)b);
    auto p = _mm256_madd_epi16(x, y);
    return acc + (int32x4_t)_mm_hadd_epi32(_mm256_castsi256_si128(p), _mm256_extracti128_si256(p, 1));
#else
    for (int i = 0; i < 16; i++)
        acc[i / 4] += int(a[i]) * b[i];
    return acc;
#endif
}

template <int Lane> inline int32x4_t dot_lane(int32x4_t acc, int8x16_t a, int8x16_t b) {
#if defined(Q4_SDOT)
    return vdotq_laneq_s32(acc, a, b, Lane);
#elif defined(Q4_NEON)
    auto broadcast = vdupq_laneq_s32(vreinterpretq_s32_s8(b), Lane);
    return dot_i8(acc, a, vreinterpretq_s8_s32(broadcast));
#else
    auto v = (int32x4_t)b;
    return dot_i8(acc, a, (int8x16_t)__builtin_shufflevector(v, v, Lane, Lane, Lane, Lane));
#endif
}
