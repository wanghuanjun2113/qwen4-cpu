#pragma once
#include "decode.hpp"

// 12 tokens x 8 channels. Each lane holds a four-element dot product.
// K<=8192, so the worst-case sum fits in a signed 32-bit accumulator.
static constexpr int MR = 12, NR = 8;
inline void prep_rows(const float *x, int k, int first, int end, const int *order, int8_t *dst, float *scales,
                      const int8_t *packed = nullptr, const float *input_scale = nullptr) {
    alignas(64) int8_t local[4][R];
    for (int t = 0; t < MR; t += 4) {
        const int8_t *tmp[4];
        for (int j = 0; j < 4; j++) {
            int row = min(first + t + j, end - 1);
            int id = order ? order[row] : row;
            if (packed) {
                tmp[j] = packed + size_t(id) * k;
                scales[t + j] = input_scale[id];
            } else {
                tmp[j] = local[j];
                scales[t + j] = q8(x + size_t(id) * k, k, local[j]);
            }
        }
        for (int d = 0; d < k; d += 16) {
            auto a = vreinterpretq_s32_s8(vld1q_s8(tmp[0] + d));
            auto b = vreinterpretq_s32_s8(vld1q_s8(tmp[1] + d));
            auto c = vreinterpretq_s32_s8(vld1q_s8(tmp[2] + d));
            auto e = vreinterpretq_s32_s8(vld1q_s8(tmp[3] + d));
            auto ab0 = vzip1q_s32(a, b), ab1 = vzip2q_s32(a, b);
            auto ce0 = vzip1q_s32(c, e), ce1 = vzip2q_s32(c, e);
            int8_t *q = dst + d * MR + t * 4;
            vst1q_s8(
                q, vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s32(ab0), vreinterpretq_s64_s32(ce0))));
            vst1q_s8(q + MR * 4, vreinterpretq_s8_s64(
                                     vzip2q_s64(vreinterpretq_s64_s32(ab0), vreinterpretq_s64_s32(ce0))));
            vst1q_s8(q + MR * 8, vreinterpretq_s8_s64(
                                     vzip1q_s64(vreinterpretq_s64_s32(ab1), vreinterpretq_s64_s32(ce1))));
            vst1q_s8(q + MR * 12, vreinterpretq_s8_s64(
                                      vzip2q_s64(vreinterpretq_s64_s32(ab1), vreinterpretq_s64_s32(ce1))));
        }
    }
}

// Double-buffer two consecutive four-byte dot products. q8..q31 keep
// the entire output tile live, q0..q7 alternate input panels. All model
// dimensions K are multiples of 8. A short token tail suppresses stores.
__attribute__((noinline)) static void tile12(const int8_t *x, const int8_t *w, float *out, int k, int n,
                                             int rows, const float *xs, const float *ws) {
#if defined(Q4_SDOT)
    register int32x4_t a0 asm("v8");
    register int32x4_t a1 asm("v9");
    register int32x4_t a2 asm("v10");
    register int32x4_t a3 asm("v11");
    register int32x4_t a4 asm("v12");
    register int32x4_t a5 asm("v13");
    register int32x4_t a6 asm("v14");
    register int32x4_t a7 asm("v15");
    register int32x4_t a8 asm("v16");
    register int32x4_t a9 asm("v17");
    register int32x4_t a10 asm("v18");
    register int32x4_t a11 asm("v19");
    register int32x4_t a12 asm("v20");
    register int32x4_t a13 asm("v21");
    register int32x4_t a14 asm("v22");
    register int32x4_t a15 asm("v23");
    register int32x4_t a16 asm("v24");
    register int32x4_t a17 asm("v25");
    register int32x4_t a18 asm("v26");
    register int32x4_t a19 asm("v27");
    register int32x4_t a20 asm("v28");
    register int32x4_t a21 asm("v29");
    register int32x4_t a22 asm("v30");
    register int32x4_t a23 asm("v31");
    int loop = k / 8;
    asm volatile("movi v8.4s,#0\n"
                 "movi v9.4s,#0\n"
                 "movi v10.4s,#0\n"
                 "movi v11.4s,#0\n"
                 "movi v12.4s,#0\n"
                 "movi v13.4s,#0\n"
                 "movi v14.4s,#0\n"
                 "movi v15.4s,#0\n"
                 "movi v16.4s,#0\n"
                 "movi v17.4s,#0\n"
                 "movi v18.4s,#0\n"
                 "movi v19.4s,#0\n"
                 "movi v20.4s,#0\n"
                 "movi v21.4s,#0\n"
                 "movi v22.4s,#0\n"
                 "movi v23.4s,#0\n"
                 "movi v24.4s,#0\n"
                 "movi v25.4s,#0\n"
                 "movi v26.4s,#0\n"
                 "movi v27.4s,#0\n"
                 "movi v28.4s,#0\n"
                 "movi v29.4s,#0\n"
                 "movi v30.4s,#0\n"
                 "movi v31.4s,#0\n"
                 ".p2align 5\n"
                 "1:\n"
                 "ldp q3,q4,[%[w],#0]\n"
                 "ldp q0,q1,[%[x],#0]\n"
                 "ldr q2,[%[x],#32]\n"
                 "sdot v8.4s,v3.16b,v0.4b[0]\n"
                 "sdot v9.4s,v4.16b,v0.4b[0]\n"
                 "sdot v10.4s,v3.16b,v0.4b[1]\n"
                 "sdot v11.4s,v4.16b,v0.4b[1]\n"
                 "prfm pldl1keep,[%[w],#1536]\n"
                 "sdot v12.4s,v3.16b,v0.4b[2]\n"
                 "sdot v13.4s,v4.16b,v0.4b[2]\n"
                 "sdot v14.4s,v3.16b,v0.4b[3]\n"
                 "sdot v15.4s,v4.16b,v0.4b[3]\n"
                 "ldp q5,q6,[%[w],#32]\n"
                 "sdot v16.4s,v3.16b,v1.4b[0]\n"
                 "sdot v17.4s,v4.16b,v1.4b[0]\n"
                 "sdot v18.4s,v3.16b,v1.4b[1]\n"
                 "sdot v19.4s,v4.16b,v1.4b[1]\n"
                 "prfm pldl1keep,[%[x],#2048]\n"
                 "sdot v20.4s,v3.16b,v1.4b[2]\n"
                 "sdot v21.4s,v4.16b,v1.4b[2]\n"
                 "ldr q7,[%[x],#48]\n"
                 "sdot v22.4s,v3.16b,v1.4b[3]\n"
                 "sdot v23.4s,v4.16b,v1.4b[3]\n"
                 "sdot v24.4s,v3.16b,v2.4b[0]\n"
                 "sdot v25.4s,v4.16b,v2.4b[0]\n"
                 "ldp q0,q1,[%[x],#64]\n"
                 "sdot v26.4s,v3.16b,v2.4b[1]\n"
                 "sdot v27.4s,v4.16b,v2.4b[1]\n"
                 "sdot v28.4s,v3.16b,v2.4b[2]\n"
                 "sdot v29.4s,v4.16b,v2.4b[2]\n"
                 "sdot v30.4s,v3.16b,v2.4b[3]\n"
                 "sdot v31.4s,v4.16b,v2.4b[3]\n"
                 "sdot v8.4s,v5.16b,v7.4b[0]\n"
                 "sdot v9.4s,v6.16b,v7.4b[0]\n"
                 "sdot v10.4s,v5.16b,v7.4b[1]\n"
                 "sdot v11.4s,v6.16b,v7.4b[1]\n"
                 "sdot v12.4s,v5.16b,v7.4b[2]\n"
                 "sdot v13.4s,v6.16b,v7.4b[2]\n"
                 "sdot v14.4s,v5.16b,v7.4b[3]\n"
                 "sdot v15.4s,v6.16b,v7.4b[3]\n"
                 "sdot v16.4s,v5.16b,v0.4b[0]\n"
                 "sdot v17.4s,v6.16b,v0.4b[0]\n"
                 "sdot v18.4s,v5.16b,v0.4b[1]\n"
                 "sdot v19.4s,v6.16b,v0.4b[1]\n"
                 "sdot v20.4s,v5.16b,v0.4b[2]\n"
                 "sdot v21.4s,v6.16b,v0.4b[2]\n"
                 "sdot v22.4s,v5.16b,v0.4b[3]\n"
                 "sdot v23.4s,v6.16b,v0.4b[3]\n"
                 "sdot v24.4s,v5.16b,v1.4b[0]\n"
                 "sdot v25.4s,v6.16b,v1.4b[0]\n"
                 "sdot v26.4s,v5.16b,v1.4b[1]\n"
                 "sdot v27.4s,v6.16b,v1.4b[1]\n"
                 "sdot v28.4s,v5.16b,v1.4b[2]\n"
                 "sdot v29.4s,v6.16b,v1.4b[2]\n"
                 "sdot v30.4s,v5.16b,v1.4b[3]\n"
                 "sdot v31.4s,v6.16b,v1.4b[3]\n"
                 "add %[w],%[w],#64\n"
                 "add %[x],%[x],#96\n"
                 "subs %w[loop],%w[loop],#1\n"
                 "b.ne 1b\n"
                 : "=w"(a0), "=w"(a1), "=w"(a2), "=w"(a3), "=w"(a4), "=w"(a5), "=w"(a6), "=w"(a7), "=w"(a8),
                   "=w"(a9), "=w"(a10), "=w"(a11), "=w"(a12), "=w"(a13), "=w"(a14), "=w"(a15), "=w"(a16),
                   "=w"(a17), "=w"(a18), "=w"(a19), "=w"(a20), "=w"(a21), "=w"(a22),
                   "=w"(a23), [x] "+r"(x), [w] "+r"(w), [loop] "+r"(loop)
                 :
                 : "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "cc", "memory");
    auto s0 = vld1q_f32(ws), s1 = vld1q_f32(ws + 4);

    vst1q_f32(out + 0 * n + 0, vmulq_f32(vcvtq_f32_s32(a0), vmulq_n_f32(s0, xs[0])));
    vst1q_f32(out + 0 * n + 4, vmulq_f32(vcvtq_f32_s32(a1), vmulq_n_f32(s1, xs[0])));
    if (rows <= 1) return;
    vst1q_f32(out + 1 * n + 0, vmulq_f32(vcvtq_f32_s32(a2), vmulq_n_f32(s0, xs[1])));
    vst1q_f32(out + 1 * n + 4, vmulq_f32(vcvtq_f32_s32(a3), vmulq_n_f32(s1, xs[1])));
    if (rows <= 2) return;
    vst1q_f32(out + 2 * n + 0, vmulq_f32(vcvtq_f32_s32(a4), vmulq_n_f32(s0, xs[2])));
    vst1q_f32(out + 2 * n + 4, vmulq_f32(vcvtq_f32_s32(a5), vmulq_n_f32(s1, xs[2])));
    if (rows <= 3) return;
    vst1q_f32(out + 3 * n + 0, vmulq_f32(vcvtq_f32_s32(a6), vmulq_n_f32(s0, xs[3])));
    vst1q_f32(out + 3 * n + 4, vmulq_f32(vcvtq_f32_s32(a7), vmulq_n_f32(s1, xs[3])));
    if (rows <= 4) return;
    vst1q_f32(out + 4 * n + 0, vmulq_f32(vcvtq_f32_s32(a8), vmulq_n_f32(s0, xs[4])));
    vst1q_f32(out + 4 * n + 4, vmulq_f32(vcvtq_f32_s32(a9), vmulq_n_f32(s1, xs[4])));
    if (rows <= 5) return;
    vst1q_f32(out + 5 * n + 0, vmulq_f32(vcvtq_f32_s32(a10), vmulq_n_f32(s0, xs[5])));
    vst1q_f32(out + 5 * n + 4, vmulq_f32(vcvtq_f32_s32(a11), vmulq_n_f32(s1, xs[5])));
    if (rows <= 6) return;
    vst1q_f32(out + 6 * n + 0, vmulq_f32(vcvtq_f32_s32(a12), vmulq_n_f32(s0, xs[6])));
    vst1q_f32(out + 6 * n + 4, vmulq_f32(vcvtq_f32_s32(a13), vmulq_n_f32(s1, xs[6])));
    if (rows <= 7) return;
    vst1q_f32(out + 7 * n + 0, vmulq_f32(vcvtq_f32_s32(a14), vmulq_n_f32(s0, xs[7])));
    vst1q_f32(out + 7 * n + 4, vmulq_f32(vcvtq_f32_s32(a15), vmulq_n_f32(s1, xs[7])));
    if (rows <= 8) return;
    vst1q_f32(out + 8 * n + 0, vmulq_f32(vcvtq_f32_s32(a16), vmulq_n_f32(s0, xs[8])));
    vst1q_f32(out + 8 * n + 4, vmulq_f32(vcvtq_f32_s32(a17), vmulq_n_f32(s1, xs[8])));
    if (rows <= 9) return;
    vst1q_f32(out + 9 * n + 0, vmulq_f32(vcvtq_f32_s32(a18), vmulq_n_f32(s0, xs[9])));
    vst1q_f32(out + 9 * n + 4, vmulq_f32(vcvtq_f32_s32(a19), vmulq_n_f32(s1, xs[9])));
    if (rows <= 10) return;
    vst1q_f32(out + 10 * n + 0, vmulq_f32(vcvtq_f32_s32(a20), vmulq_n_f32(s0, xs[10])));
    vst1q_f32(out + 10 * n + 4, vmulq_f32(vcvtq_f32_s32(a21), vmulq_n_f32(s1, xs[10])));
    if (rows <= 11) return;
    vst1q_f32(out + 11 * n + 0, vmulq_f32(vcvtq_f32_s32(a22), vmulq_n_f32(s0, xs[11])));
    vst1q_f32(out + 11 * n + 4, vmulq_f32(vcvtq_f32_s32(a23), vmulq_n_f32(s1, xs[11])));
#else
    // Same 12x8 packed panels. Each input lane contains four consecutive K bytes.
    for (int t = 0; t < rows; t++) {
        int32x4_t lo = {}, hi = {};
        for (int d = 0; d < k; d += 4) {
            int32_t word;
            memcpy(&word, x + d * MR + t * 4, sizeof(word));
            auto v = vreinterpretq_s8_s32(vdupq_n_s32(word));
            lo = dot_i8(lo, vld1q_s8(w + d * NR), v);
            hi = dot_i8(hi, vld1q_s8(w + d * NR + 16), v);
        }
        vst1q_f32(out + t * n, vmulq_f32(vcvtq_f32_s32(lo), vmulq_n_f32(vld1q_f32(ws), xs[t])));
        vst1q_f32(out + t * n + 4, vmulq_f32(vcvtq_f32_s32(hi), vmulq_n_f32(vld1q_f32(ws + 4), xs[t])));
    }
#endif
}

inline void project_rows(const Matrix &m, const int8_t *buf, const float *scales, float *y, int rows,
                         int base, int begin, int end) {
    int batches = (rows + MR - 1) / MR;
    int width = batches >= 8 ? 8 : 2;
    int area = batches * width;
    for (int j = begin; j < end;) {
        int block = j / area;
        int a = j % area;
        int last = min((block + 1) * area, end);
        for (int b = a; b < a + last - j; b++) {
            int row = b / width * MR, col = (block * width + b % width) * NR;
            auto w = static_cast<const int8_t *>(m.panel.p) + size_t(base + col) * m.k;
            auto ws = m.prefill_scale.p ? static_cast<const float *>(m.prefill_scale.p) + base + col
                                        : static_cast<const float *>(m.scales.p) + m.physical(base + col);
            tile12(buf + row * m.k, w, y + row * m.n + col, m.k, m.n, min(MR, rows - row), scales + row, ws);
        }
        j = last;
    }
}

inline void int8_mat(Team &p, const Matrix &m, const float *x, float *y, int rows, float *work) {
    int batches = (rows + MR - 1) / MR, tasks = batches * (m.n / NR);
    auto buf = reinterpret_cast<int8_t *>(work);
    auto scales = reinterpret_cast<float *>(buf + batches * MR * m.k);
    for (int i = p.lo(batches); i < p.hi(batches); i++)
        prep_rows(x, m.k, i * MR, rows, nullptr, buf + i * MR * m.k, scales + i * MR);
    p.sync();
    project_rows(m, buf, scales, y, rows, 0, p.lo(tasks), p.hi(tasks));
    p.sync();
}

inline void int8_group(Team &p, const Matrix &m, const float *x, float *y, const Scratch &b, const int *order,
                       int tokens) {
    auto buf = reinterpret_cast<int8_t *>(order ? b.branches : b.gu);
    int *offset = b.selection;
    auto *packed = order ? reinterpret_cast<int8_t *>(b.gdn) : nullptr;
    auto *input_scale = order ? reinterpret_cast<float *>(packed + size_t(tokens) * m.k) : nullptr;
    if (order) {
        for (int i = p.lo(tokens); i < p.hi(tokens); i++)
            input_scale[i] = q8(x + size_t(i) * m.k, m.k, packed + size_t(i) * m.k);
    }
    if (!p.t) {
        offset[0] = 0;
        for (int e = 0; e <= E; e++)
            offset[e + 1] = offset[e] + (b.counts[e + 1] - b.counts[e] + MR - 1) / MR;
    }
    p.sync();
    auto scales = reinterpret_cast<float *>(buf + offset[E + 1] * MR * m.k);
    for (int a = p.lo(offset[E + 1]); a < p.hi(offset[E + 1]); a++) {
        int e = upper_bound(offset, offset + E + 2, a) - offset - 1;
        prep_rows(x, m.k, b.counts[e] + (a - offset[e]) * MR, b.counts[e + 1], order, buf + a * MR * m.k,
                  scales + a * MR, packed, input_scale);
    }
    p.sync();
    int blocks = m.n / NR, tasks = blocks * offset[E + 1];
    for (int j = p.lo(tasks); j < p.hi(tasks);) {
        int e = upper_bound(offset, offset + E + 2, j / blocks) - offset - 1;
        int first = offset[e] * blocks, last = min(offset[e + 1] * blocks, p.hi(tasks));
        int r = b.counts[e], batch = offset[e] * MR;
        project_rows(m, buf + batch * m.k, scales + batch, y + r * m.n, b.counts[e + 1] - r, e * m.n,
                     j - first, last - first);
        j = last;
    }
    p.sync();
}
