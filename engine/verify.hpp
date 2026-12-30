#pragma once
#include "decode.hpp"

// One read of each packed row group, up to four causal inputs. Arithmetic
// along K is the same as the single-step decoder; rows need not be adjacent.
template <int B>
static void multi4(const int8_t *w, const float *scale, const Input8 *const *q, float *const *out, int n,
                   int k) {
    int stride = k / 128;
    for (int row = 0; row < n; row += 4) {
        float32x4_t sum[B] = {};
        for (int g = 0; g < stride; g++) {
            __builtin_prefetch((void *)((uintptr_t)(scale + row * stride + 4 * g) + 192), 0, 2);
            uintptr_t at = (uintptr_t)(w + 256 * g) + 1536;
            for (int j = 0; j < 256; j += 64)
                __builtin_prefetch((void *)(at + j), 0, 2);
            int32x4_t acc[B][4] = {};
            for (int r = 0; r < 128; r += 32) {
                int8x16_t lo[B], hi[B];
#pragma GCC unroll 4
                for (int i = 0; i < B; i++) {
                    lo[i] = vld1q_s8(q[i]->x + 128 * g + r);
                    hi[i] = vld1q_s8(q[i]->x + 128 * g + r + 16);
                }
#pragma GCC unroll 4
                for (int j = 0; j < 4; j++) {
                    auto packed = vld1q_s8(w + g * 256 + j * 64 + r / 2);
                    auto a = vshlq_n_s8(packed, 4), b = vandq_s8(packed, vdupq_n_s8(-16));
#pragma GCC unroll 4
                    for (int i = 0; i < B; i++) {
                        auto v = vdotq_s32(acc[i][j], a, lo[i]);
                        acc[i][j] = vdotq_s32(v, b, hi[i]);
                    }
                }
            }
            auto s = vld1q_f32(scale + row * stride + 4 * g);
#pragma GCC unroll 4
            for (int i = 0; i < B; i++) {
                auto v = reduce4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
                sum[i] = vfmaq_f32(sum[i], vcvtq_n_f32_s32(v, 4), vmulq_n_f32(s, q[i]->scales[g]));
            }
        }
        for (int i = 0; i < B; i++)
            vst1q_f32(out[i] + row, sum[i]);
        w += 2 * k;
    }
}

template <int B>
static void multi8(const int8_t *w, const float *scale, const Input8 *const *q, float *const *out, int n,
                   int k) {
    for (int row = 0; row < n; row += 4) {
        int32x4_t acc[B][4] = {};
        for (int d = 0; d < k; d += 16) {
            __builtin_prefetch((void *)((uintptr_t)w + d * 4 + 1536), 0, 2);
            int8x16_t v[B];
            for (int i = 0; i < B; i++)
                v[i] = vld1q_s8(q[i]->x + d);
#pragma GCC unroll 4
            for (int j = 0; j < 4; j++) {
                auto r = w + d * 4 + j * 16;
                auto data = vld1q_s8(r);
#pragma GCC unroll 4
                for (int i = 0; i < B; i++)
                    acc[i][j] = vdotq_s32(acc[i][j], v[i], data);
            }
        }
        for (int i = 0; i < B; i++) {
            auto v = reduce4(acc[i][0], acc[i][1], acc[i][2], acc[i][3]);
            auto s = vmulq_n_f32(vld1q_f32(scale + row), q[i]->scales[0]);
            vst1q_f32(out[i] + row, vmulq_f32(vcvtq_f32_s32(v), s));
        }
        w += 4 * k;
    }
}

inline void batch_mv(const Matrix &m, int start, int n, const Input8 *const *q, float *const *out, int rows) {
    if (rows == 1) {
        q[0]->project(m, start, n, out[0]);
        return;
    }
    size_t off = size_t(start) * m.k;
    auto w = (const int8_t *)m.compact.p;
    auto sc = (const float *)m.scales.p;
    auto apply = [&](auto width) {
        constexpr int B = decltype(width)::value;
        if (m.bits == 4)
            multi4<B>(w + off / 2, sc + off / 128, q, out, n, m.k);
        else
            multi8<B>(w + off, sc + start, q, out, n, m.k);
    };
    if (rows == 2)
        apply(integral_constant<int, 2>{});
    else if (rows == 3)
        apply(integral_constant<int, 3>{});
    else
        apply(integral_constant<int, 4>{});
}

inline void dense_batch(Team &p, const Matrix &m, const Input8 *inputs, float *dst, int rows) {
    int lo = 4 * p.lo(m.n / 4), hi = 4 * p.hi(m.n / 4);
    const Input8 *q[MAX_STEP] = {};
    float *out[MAX_STEP] = {};
    for (int i = 0; i < rows; i++) {
        q[i] = inputs + i;
        out[i] = dst + i * m.n + lo;
    }
    batch_mv(m, lo, hi - lo, q, out, rows);
}

inline void expert_batch(Team &p, const Matrix &m, const float *x, float *y, int rows, const Scratch &b,
                         bool up, const Input8 *shared = nullptr) {
    // Each distinct expert streams its weights once and reuses them
    // across all routed rows. Share the total cost across NUMA stripes.
    constexpr int bank_cost = 3;
    int workers = p.n / m.stripes, stripe = p.t / workers, rank = p.t % workers;
    int blocks = m.n / 4 / m.stripes, total = (bank_cost * b.jobs_used + rows * (TOP + 1)) * blocks;
    int lo = rank * total / workers, hi = (rank + 1) * total / workers;
    Input8 local[MAX_STEP];
    if (up && !shared)
        for (int t = 0; t < rows; t++)
            local[t].pack(m, x + t * m.k);
    int base = 0;
    for (int j = 0; j < b.jobs_used && base < hi; j++) {
        auto &job = b.jobs[j];
        int count = job.count;
        int work = bank_cost + count;
        int from = max(0, (lo - base) / work), to = min(blocks, (hi - base) / work);
        base += blocks * work;
        if (from >= to) continue;
        int col = (stripe * blocks + from) * 4;
        const Input8 *q[MAX_STEP] = {};
        float *out[MAX_STEP] = {};
        for (int t = 0; t < count; t++) {
            int row = job.row[t];
            if (!up && !shared) local[t].pack(m, x + row * m.k);
            q[t] = shared ? &shared[up ? row / (TOP + 1) : row] : &local[up ? row / (TOP + 1) : t];
            out[t] = y + row * m.n + col;
        }
        batch_mv(m, m.physical(job.expert * m.n + col), (to - from) * 4, q, out, count);
    }
    p.sync();
}
