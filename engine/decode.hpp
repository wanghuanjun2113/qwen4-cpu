#pragma once
#include "state.hpp"

// The tested Kunpeng 920 supports ASIMDDP. Build with -mcpu=tsv110+dotprod.
inline float abs_max(const float *x, int k) {
    float32x4_t a = {}, b = {}, c = {}, d = {};
    for (int j = 0; j < k; j += 16) {
        a = vmaxq_f32(a, vabsq_f32(vld1q_f32(x + j)));
        b = vmaxq_f32(b, vabsq_f32(vld1q_f32(x + j + 4)));
        c = vmaxq_f32(c, vabsq_f32(vld1q_f32(x + j + 8)));
        d = vmaxq_f32(d, vabsq_f32(vld1q_f32(x + j + 12)));
    }
    return max(1e-20f, vmaxvq_f32(vmaxq_f32(vmaxq_f32(a, b), vmaxq_f32(c, d))));
}
inline void encode8(const float *x, int k, int8_t *q, float scale) {
    float inv = 1 / scale;
    for (int j = 0; j < k; j += 16) {
        int16x8_t u = vcombine_s16(vmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(x + j), inv))),
                                   vmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(x + j + 4), inv))));
        int16x8_t v = vcombine_s16(vmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(x + j + 8), inv))),
                                   vmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(x + j + 12), inv))));
        vst1q_s8(q + j, vcombine_s8(vmovn_s16(u), vmovn_s16(v)));
    }
}
inline float q8(const float *x, int k, int8_t *q) {
    float scale = abs_max(x, k) / 127;
    encode8(x, k, q, scale);
    return scale;
}
inline int32x4_t reduce4(int32x4_t a, int32x4_t b, int32x4_t c, int32x4_t d) {
    return vpaddq_s32(vpaddq_s32(a, b), vpaddq_s32(c, d));
}
static inline void gemv8(const int8_t *w, const float *sc, const int8_t *x, float sx, float *y, int n,
                         int k) {
    for (int row = 0; row < n; row += 4) {
        int32x4_t a[4] = {}, b[4] = {};
        for (int i = 0; i < k; i += 32) {
            __builtin_prefetch((void *)((uintptr_t)w + i * 4 + 1536), 0, 2);
            __builtin_prefetch((void *)((uintptr_t)w + i * 4 + 1600), 0, 2);
            int8x16_t q0 = vld1q_s8(x + i), q1 = vld1q_s8(x + i + 16);
#pragma GCC unroll 4
            for (int j = 0; j < 4; j++) {
                auto r = w + i * 4 + j * 16;
                a[j] = vdotq_s32(a[j], q0, vld1q_s8(r));
                b[j] = vdotq_s32(b[j], q1, vld1q_s8(r + 64));
            }
        }
        for (int j = 0; j < 4; j++)
            a[j] = vaddq_s32(a[j], b[j]);
        auto sum = vcvtq_f32_s32(reduce4(a[0], a[1], a[2], a[3]));
        vst1q_f32(y + row, vmulq_f32(sum, vmulq_n_f32(vld1q_f32(sc + row), sx)));
        w += 4 * k;
    }
}
static inline void gemv4(const int8_t *w, const float *sc, const int8_t *x, const float *sx, float *y, int n,
                         int k) {
    int stride = k / 128;
    for (int row = 0; row < n; row += 4) {
        float32x4_t sum = {};
        for (int g = 0; g < stride; g++) {
            __builtin_prefetch((void *)((uintptr_t)(sc + row * stride + 4 * g) + 192), 0, 2);
            auto addr = (uintptr_t)(w + g * 256) + 1536;
            __builtin_prefetch((void *)addr, 0, 2);
            __builtin_prefetch((void *)(addr + 64), 0, 2);
            __builtin_prefetch((void *)(addr + 128), 0, 2);
            __builtin_prefetch((void *)(addr + 192), 0, 2);
            int32x4_t acc[4] = {};
            for (int i = 0; i < 128; i += 32) {
                auto l = vld1q_s8(x + 128 * g + i), h = vld1q_s8(x + 128 * g + i + 16);
#pragma GCC unroll 4
                for (int j = 0; j < 4; j++) {
                    auto u = vld1q_s8(w + g * 256 + i / 2 + j * 64);
                    auto a = vshlq_n_s8(u, 4);
                    auto b = vandq_s8(u, vdupq_n_s8(-16));
                    acc[j] = vdotq_s32(acc[j], a, l);
                    acc[j] = vdotq_s32(acc[j], b, h);
                }
            }
            auto v = reduce4(acc[0], acc[1], acc[2], acc[3]);
            auto scale = vld1q_f32(sc + row * stride + 4 * g);
            sum = vfmaq_f32(sum, vcvtq_n_f32_s32(v, 4), vmulq_n_f32(scale, sx[g]));
        }
        vst1q_f32(y + row, sum);
        w += 2 * k;
    }
}
struct Input8 {
    alignas(64) int8_t x[R];
    float scales[R / 128];
    void pack(const Matrix &m, const float *src) {
        int width = m.bits == 4 ? 128 : m.k;
        for (int i = 0; i < m.k; i += width)
            scales[i / width] = q8(src + i, width, x + i);
    }
    void project(const Matrix &m, int start, int rows, float *out) const {
        size_t offset = size_t(start) * m.k;
        auto w = (const int8_t *)m.compact.p;
        auto scale = (const float *)m.scales.p;
        if (m.bits == 8)
            gemv8(w + offset, scale + start, x, scales[0], out, rows, m.k);
        else
            gemv4(w + offset / 2, scale + offset / 128, x, scales, out, rows, m.k);
    }
};
