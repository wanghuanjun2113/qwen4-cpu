#pragma once
#include "kernels.hpp"
#include "activation.hpp"

struct Part {
    float maxv[8], total[8], out[8][256];
};
static constexpr int span = 64;
inline uint8_t *key(const Cache &c, int z, int t) {
    return (uint8_t *)((float *)c.context.p + size_t(z) * c.cap * (KV + IX) + size_t(t) * KV);
}
struct alignas(64) QueryKey8 {
    int8_t x[256];
    float scale;
    char zero[60];
    void pack(const float *v) {
        scale = q8(v, 256, x);
        memset(zero, 0, sizeof(zero));
    }
};
static_assert(4 * sizeof(QueryKey8) == 4 * KV);
static_assert(sizeof(QueryKey8) == 320);
inline QueryKey8 *key_heads(uint8_t *row) {
    return (QueryKey8 *)row;
}
inline QueryKey8 *value_heads(uint8_t *row) {
    return key_heads(row) + 2;
}
inline float *index_key(const Cache &c, int z, int t) {
    return (float *)key(c, z, c.cap) + size_t(t) * IX;
}
// Eight queries of one GQA group against two key vectors.
inline void qk2(const QueryKey8 *q, const QueryKey8 &x, const QueryKey8 &y, float *dst) {
    int32x4_t a[8] = {}, b[8] = {};
    for (int d = 0; d < 256; d += 16) {
        auto k0 = vld1q_s8(x.x + d), k1 = vld1q_s8(y.x + d);
#pragma GCC unroll 8
        for (int j = 0; j < 8; j++) {
            auto v = vld1q_s8(q[j].x + d);
            a[j] = vdotq_s32(a[j], v, k0);
            b[j] = vdotq_s32(b[j], v, k1);
        }
    }
#pragma GCC unroll 2
    for (int i = 0; i < 8; i += 4) {
        auto v = vcvtq_f32_s32(reduce4(a[i], a[i + 1], a[i + 2], a[i + 3]));
        auto w = vcvtq_f32_s32(reduce4(b[i], b[i + 1], b[i + 2], b[i + 3]));
        float32x4_t qs = {q[i].scale, q[i + 1].scale, q[i + 2].scale, q[i + 3].scale};
        vst1q_f32(dst + i, vmulq_f32(v, vmulq_n_f32(qs, x.scale / 16)));
        vst1q_f32(dst + 8 + i, vmulq_f32(w, vmulq_n_f32(qs, y.scale / 16)));
    }
}
// Dynamic per-head exponents are stored with two signed byte limbs. Value
// scales are folded into those coefficients before their integer product.
struct Transposed4 {
    int8x16_t pair[4];
};
inline Transposed4 interleave(int8x16_t a, int8x16_t b, int8x16_t c, int8x16_t d) {
    int16x8_t ab = vreinterpretq_s16_s8(vzip1q_s8(a, b)), cd = vreinterpretq_s16_s8(vzip1q_s8(c, d));
    int16x8_t ef = vreinterpretq_s16_s8(vzip2q_s8(a, b)), gh = vreinterpretq_s16_s8(vzip2q_s8(c, d));
    return {{vreinterpretq_s8_s16(vzip1q_s16(ab, cd)), vreinterpretq_s8_s16(vzip2q_s16(ab, cd)),
             vreinterpretq_s8_s16(vzip1q_s16(ef, gh)), vreinterpretq_s8_s16(vzip2q_s16(ef, gh))}};
}
inline void values_i8(Part &part, const QueryKey8 **values, float prob[span][8], int n) {
    constexpr int radix = 128, bound = 127 * radix;
    int groups = (n + 3) / 4;
    float32x4_t largest[2] = {};
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < 2; j++) {
            auto v = vmulq_n_f32(vld1q_f32(prob[i] + 4 * j), values[i]->scale);
            vst1q_f32(prob[i] + 4 * j, v);
            largest[j] = vmaxq_f32(largest[j], v);
        }
    }
    float scales[8];
    float32x4_t inv[2];
    for (int j = 0; j < 2; j++) {
        auto peak = vmaxq_f32(largest[j], vdupq_n_f32(1.e-30f));
        inv[j] = vdivq_f32(vdupq_n_f32(bound), peak);
        vst1q_f32(scales + j * 4, vmulq_n_f32(peak, 1.f / bound));
    }
    for (int i = n; i < groups * 4; i++) {
        values[i] = values[0];
        memset(prob[i], 0, 8 * sizeof(float));
    }
    int8x16_t weights[2][span / 4][2], matrix[64][span / 4];
    for (int g = 0; g < groups; g++) {
        int8x16_t coeff[4];
        for (int j = 0; j < 4; j++) {
            const float *x = prob[g * 4 + j];
            auto a = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x), inv[0]));
            auto b = vcvtnq_s32_f32(vmulq_f32(vld1q_f32(x + 4), inv[1]));
            auto q = vcombine_s16(vmovn_s32(a), vmovn_s32(b));
            auto high = vrshrq_n_s16(q, 7);
            auto low = vsubq_s16(q, vshlq_n_s16(high, 7));
            coeff[j] = vcombine_s8(vmovn_s16(high), vmovn_s16(low));
        }
        auto u = interleave(coeff[0], coeff[1], coeff[2], coeff[3]);
        for (int m = 0; m < 4; m++)
            weights[m / 2][g][m % 2] = u.pair[m];
        for (int d = 0; d < 256; d += 16) {
            auto v = interleave(vld1q_s8(values[g * 4]->x + d), vld1q_s8(values[g * 4 + 1]->x + d),
                                vld1q_s8(values[g * 4 + 2]->x + d), vld1q_s8(values[g * 4 + 3]->x + d));
            for (int j = 0; j < 4; j++)
                matrix[d / 4 + j][g] = v.pair[j];
        }
    }
    for (int d = 0; d < 64; d += 2) {
        int32x4_t a[8] = {}, b[8] = {};
        for (int limb = 0; limb < 2; limb++) {
            if (limb)
                for (int i = 0; i < 8; i++) {
                    a[i] = vshlq_n_s32(a[i], 7);
                    b[i] = vshlq_n_s32(b[i], 7);
                }
            for (int g = 0; g < groups; g++) {
                auto x = matrix[d][g], y = matrix[d + 1][g];
#define ACC(i, j, lane)                                                                                      \
    a[i] = vdotq_laneq_s32(a[i], x, weights[limb][g][j], lane);                                              \
    b[i] = vdotq_laneq_s32(b[i], y, weights[limb][g][j], lane)
                ACC(0, 0, 0);
                ACC(1, 0, 1);
                ACC(2, 0, 2);
                ACC(3, 0, 3);
                ACC(4, 1, 0);
                ACC(5, 1, 1);
                ACC(6, 1, 2);
                ACC(7, 1, 3);
#undef ACC
            }
        }
        for (int i = 0; i < 8; i++) {
            vst1q_f32(part.out[i] + 4 * d, vmulq_n_f32(vcvtq_f32_s32(a[i]), scales[i]));
            vst1q_f32(part.out[i] + 4 * d + 4, vmulq_n_f32(vcvtq_f32_s32(b[i]), scales[i]));
        }
    }
}

inline void attention_part(Part &part, const Cache &c, int z, int head, const QueryKey8 *q, const int *sel,
                           int groups, int from, int end) {
    const QueryKey8 *rows[span];
    const QueryKey8 *values[span];
    int n = end - from;
    for (int i = 0; i < n; i++) {
        int j = from + i;
        int t = groups <= 512 ? j : j >= 2048 ? 4 * groups + j - 2048 : sel[j / 4] * 4 + j % 4;
        auto row = key(c, z, t);
        rows[i] = key_heads(row) + head;
        values[i] = value_heads(row) + head;
    }
    float prob[span][8];
    for (int i = 0; i < n; i += 2)
        qk2(q, *rows[i], *rows[min(i + 1, n - 1)], prob[i]);
    fill_n(part.maxv, 8, -INFINITY);
    for (int j = 0; j < n; j++)
        for (int h = 0; h < 8; h++)
            part.maxv[h] = max(part.maxv[h], prob[j][h]);
    fill_n(part.total, 8, 0.f);
    for (int i = 0; i < n; i++)
        for (int h = 0; h < 8; h += 4) {
            auto f = exp4(vsubq_f32(vld1q_f32(prob[i] + h), vld1q_f32(part.maxv + h)));
            vst1q_f32(part.total + h, vaddq_f32(vld1q_f32(part.total + h), f));
            vst1q_f32(prob[i] + h, f);
        }
    values_i8(part, values, prob, n);
}
inline void merge_head(const Part *parts, int count, int h, const float *gate, float *y, int n,
                       int from = 0) {
    float mx = -INFINITY, den = 0;
    for (int i = 0; i < count; i++)
        mx = max(mx, parts[i].maxv[h]);
    fill_n(y, n, 0.f);
    for (int i = 0; i < count; i++) {
        float f = expf(parts[i].maxv[h] - mx);
        den += parts[i].total[h] * f;
        for (int j = 0; j < n; j++)
            y[j] += parts[i].out[h][j + from] * f;
    }
    for (int j = 0; j < n; j += 4) {
        auto v = vdivq_f32(sigmoid4(vld1q_f32(gate + j)), vdupq_n_f32(den));
        vst1q_f32(y + j, vmulq_f32(vld1q_f32(y + j), v));
    }
}
