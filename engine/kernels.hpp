#pragma once
#include "state.hpp"
#include "verify.hpp"
#include "sdot.hpp"

inline float dot(const float *a, const float *b, int n) {
    float32x4_t s0 = {}, s1 = {}, s2 = {}, s3 = {};
    for (int i = 0; i < n; i += 16) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
        s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
        s2 = vfmaq_f32(s2, vld1q_f32(a + i + 8), vld1q_f32(b + i + 8));
        s3 = vfmaq_f32(s3, vld1q_f32(a + i + 12), vld1q_f32(b + i + 12));
    }
    return vaddvq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)));
}
inline float sigmoid(float x) {
    return 1.f / (1.f + expf(-x));
}
inline float silu(float x) {
    return x * sigmoid(x);
}
inline void rms(const float *x, const float *w, float *y, int n) {
    float s = 1.f / sqrtf(dot(x, x, n) / n + 1e-6f);
    for (int i = 0; i < n; i++)
        y[i] = x[i] * s * w[i];
}
inline void rotate(float *x, const float *angle) {
    for (int i = 0; i < 32; i++) {
        float a = x[i], b = x[i + 32], c = angle[i], s = angle[i + 32];
        x[i] = a * c - b * s;
        x[i + 32] = b * c + a * s;
    }
}

template <bool Quant> inline void unpack(const u16 *w, float32x4_t &lo, float32x4_t &hi) {
    uint16x8_t h = vld1q_u16(w);
    if constexpr (Quant) {
        lo = vcvt_f32_f16(vreinterpret_f16_u16(vget_low_u16(h)));
        hi = vcvt_f32_f16(vreinterpret_f16_u16(vget_high_u16(h)));
    } else {
        lo = expand(vget_low_u16(h));
        hi = expand(vget_high_u16(h));
    }
}

template <int B, bool Quant> inline void tile(const float **x, const u16 *w, float *y, int k, int n) {
    float32x4_t a[B] = {}, b[B] = {};
    for (int d = 0; d < k; d++) {
        float32x4_t lo, hi;
        unpack<Quant>(w + 8 * d, lo, hi);
#pragma GCC unroll 8
        for (int j = 0; j < B; j++) {
            a[j] = vfmaq_n_f32(a[j], lo, x[j][d]);
            b[j] = vfmaq_n_f32(b[j], hi, x[j][d]);
        }
    }
    for (int j = 0; j < B; j++) {
        vst1q_f32(y + j * n, a[j]);
        vst1q_f32(y + j * n + 4, b[j]);
    }
}
template <bool Quant>
inline void panel(const Matrix &m, int off, int col, const float *x, float *y, int first, int end,
                  const int *order) {
    const u16 *w = m.data() + size_t(off + col) * m.k;
    const float *rows[8];
    for (int i = first; i < end;) {
        int num = min(end - i, 8);
        for (int j = 0; j < num; j++)
            rows[j] = x + (order ? order[i + j] : i + j) * m.k;
        float *dst = y + i * m.n + col;
        if (num == 8)
            tile<8, Quant>(rows, w, dst, m.k, m.n);
        else if (num >= 4) {
            tile<4, Quant>(rows, w, dst, m.k, m.n);
            num = 4;
        } else if (num == 3)
            tile<3, Quant>(rows, w, dst, m.k, m.n);
        else if (num == 2)
            tile<2, Quant>(rows, w, dst, m.k, m.n);
        else {
            tile<1, Quant>(rows, w, dst, m.k, m.n);
            num = 1;
        }
        i += num;
    }
}
inline void mat(Team &p, const Matrix &m, const float *x, float *y, int rows, float *work = nullptr,
                bool decode = true) {
    if (work && m.bits != 16 && !decode) return int8_mat(p, m, x, y, rows, work);
    if (decode && rows > 1 && m.bits != 16) {
        Input8 local[MAX_STEP];
        for (int i = 0; i < rows; i++)
            local[i].pack(m, x + i * m.k);
        dense_batch(p, m, local, y, rows);
        p.sync();
        return;
    }
    if (rows == 1 && m.bits != 16) {
        Input8 q;
        q.pack(m, x);
        int lo = 4 * p.lo(m.n / 4), hi = 4 * p.hi(m.n / 4);
        q.project(m, lo, hi - lo, y + lo);
        p.sync();
        return;
    }
    int blocks = m.n / 8;
    int parts = min((rows + 7) / 8, max(1, (p.n * 2) / blocks));
    for (int j = p.lo(blocks * parts); j < p.hi(blocks * parts); j++) {
        int col = (j % blocks) * 8, part = j / blocks;
        int first = part * ((rows + 7) / 8) / parts * 8;
        int end = min(rows, (part + 1) * ((rows + 7) / 8) / parts * 8);
        if (m.bits == 16)
            panel<false>(m, 0, col, x, y, first, end, nullptr);
        else
            panel<true>(m, 0, col, x, y, first, end, nullptr);
    }
    p.sync();
}
inline void grouped(Team &p, const Matrix &m, const float *x, float *y, int rows, const Scratch &b,
                    const int *order, bool decode, const Input8 *shared = nullptr) {
    if (decode && rows > 1 && m.bits != 16) {
        expert_batch(p, m, x, y, rows, b, order != nullptr, shared);
        return;
    }
    if (!decode && m.bits != 16) return int8_group(p, m, x, y, b, order, rows);
    int blocks = m.n / 8;
    if (rows == 1 && m.bits != 16) {
        Input8 q;
        int workers = p.n / m.stripes, stripe = p.t / workers, rank = p.t % workers;
        int blocks4 = m.n / m.stripes / 4, total = (TOP + 1) * blocks4;
        int stop = total * (rank + 1) / workers;
        if (order && !shared) q.pack(m, x);
        for (int a = total * rank / workers; a < stop;) {
            int r = a / blocks4, e = b.routes[0].id[r], off = (stripe * blocks4 + a % blocks4) * 4;
            int end = min(stop, (r + 1) * blocks4);
            int t = r;
            if (!order && !shared) q.pack(m, x + t * m.k);
            (shared ? shared[order ? 0 : t] : q)
                .project(m, m.physical(e * m.n + off), (end - a) * 4, y + t * m.n + off);
            a = end;
        }
        p.sync();
        return;
    }
    int num = rows == 1 ? TOP + 1 : E + 1;
    for (int j = p.t; j < num * blocks; j += p.n) {
        int r = j / blocks, col = j % blocks * 8;
        int e = rows == 1 ? b.routes[0].id[r] : r;
        int first = b.counts[e], end = b.counts[e + 1];
        if (first == end) continue;
        if (m.bits == 16)
            panel<false>(m, e * m.n, col, x, y, first, end, order);
        else
            panel<true>(m, e * m.n, col, x, y, first, end, order);
    }
    p.sync();
}
