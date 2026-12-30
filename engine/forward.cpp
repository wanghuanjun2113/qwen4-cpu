#include "attention.hpp"

struct Step {
    Runtime &s;
    Team p;
    Weights &w;
    Cache &c;
    Scratch &b;
    const int *ids;
    int pos, n;
    bool decode = false;
    bool speculative = false;
    double last = 0;
    Step(Runtime &s, const int *ids, int pos, int n)
        : s(s), p(s), w(s.w), c(s.c), b(s.b), ids(ids), pos(pos), n(n) {
        if (s.profile && !p.t) last = omp_get_wtime();
    }
    void mark(int phase) {
        if (!p.t && s.profile) {
            double now = omp_get_wtime();
            s.times[phase] += now - last;
            last = now;
        }
    }
    void embed() {
        if (!pos) {
            // First-touch the same value stripes that execute the recurrence.
            for (auto &state : c.r().s) {
                auto lo = p.lo(G * 4), hi = p.hi(G * 4);
                memset(state + lo, 0, (hi - lo) * sizeof(state[0]));
            }
            size_t left = sizeof(Recurrent) - sizeof(c.r().s);
            memset((char *)c.recur.p + sizeof(c.r().s) + p.lo(left), 0, p.hi(left) - p.lo(left));
            p.sync();
            if (!p.t) c.r().prev[0] = c.r().prev[1] = PAD;
            p.sync();
        }
        mark(15);
        for (int i = p.lo(n * 4); i < p.hi(n * 4); i++) {
            const u16 *in = w.embed + ids[i / 4] * H;
            for (int j = 0; j < H; j++)
                b.x[i * H + j] = bf(in[j]);
        }
        for (int i = p.lo(n * 16); i < p.hi(n * 16); i++) {
            int t = i / 16, h = i % 16;
            int prev = t ? ids[t - 1] : c.r().prev[1];
            int old = t > 1 ? ids[t - 2] : c.r().prev[t];
            int64_t hash = ids[t] * w.mul[0] ^ prev * w.mul[1];
            if (h >= 8) hash ^= (prev == PAD ? PAD : old) * w.mul[2];
            int z = hash % w.sizes[h] + w.offset[h];
            const u16 *src = w.tables[z / w.shard_rows] + z % w.shard_rows * 128;
            for (int j = 0; j < 128; j++)
                b.ple[128 * i + j] = bf(src[j]);
        }
        p.sync();
        if (!p.t) {
            if (speculative) {
                for (int t = 0; t < n; t++) {
                    auto &next = c.r(t + 1);
                    next.prev[0] = t ? ids[t - 1] : c.r().prev[1];
                    next.prev[1] = ids[t];
                }
            } else {
                c.r().prev[0] = n > 1 ? ids[n - 2] : c.r().prev[1];
                c.r().prev[1] = ids[n - 1];
                if (s.draft)
                    for (int t = 0; t < n; t++)
                        if (ids[t] < V - 512) c.r().histogram[ids[t] / BUCKET]++;
            }
        }
        mark(0);
    }
    void mix(const Mixer &m, const float *x, int count) {
        if (decode && m.low.bits != 16) {
            auto *q = (Input8 *)b.gdn;
            float *part = b.gdn + MAX_STEP * 4096, *maxima = part + MAX_STEP * 256;
            float *scale = maxima + MAX_STEP * 64;
            for (int row = p.lo(count * 4); row < p.hi(count * 4); row++) {
                auto a = x + row * H;
                scale[row] = 1.f / sqrtf(dot(a, a, H) / H + 1e-6f);
            }
            p.sync();
            mark(20);
            for (int i = p.lo(count * 64); i < p.hi(count * 64); i++) {
                int lane = i % 64;
                float *v = b.norm + 128 * i;
                auto gamma = m.norm.data() + 128 * lane;
                for (int j = 0; j < 128; j++)
                    v[j] = x[i * 128 + j] * scale[i / 16] * gamma[j];
                maxima[i] = abs_max(v, 128);
                if (!m.inject.empty())
                    for (int h = 0; h < 4; h++)
                        part[4 * i + h] = dot(v, m.inject.data() + h * R + 128 * lane, 128);
            }
            p.sync();
            for (int i = p.lo(count * 64); i < p.hi(count * 64); i++) {
                int t = i / 64, lane = i % 64;
                float a = (m.low.bits == 4 ? maxima[i] : abs_max(maxima + t * 64, 64)) / 127.f;
                if (m.low.bits == 4)
                    q[t].scales[lane] = a;
                else if (lane == 0)
                    q[t].scales[0] = a;
                encode8(b.norm + 128 * i, 128, q[t].x + 128 * lane, a);
            }
            p.sync();
            mark(21);
            if (!m.inject.empty())
                for (int z = p.t; z < count * 4; z += p.n) {
                    float r = 0;
                    for (int i = 0; i < 64; i++)
                        r += part[z / 4 * 256 + i * 4 + z % 4];
                    b.inject[z] = 2 * sigmoid(.25f * r);
                }
            dense_batch(p, m.low, q, b.low, count);
            for (int t = 0; t < count; t++)
                for (int j = 4 * p.lo(64); j < 4 * p.hi(64); j++)
                    b.low[t * 256 + j] = silu(.25f * b.low[t * 256 + j]);
        } else {
            for (int i = p.lo(count * 4); i < p.hi(count * 4); i++)
                rms(x + i * H, m.norm.data() + (i % 4) * H, b.norm + i * H, H);
            p.sync();
            mark(20);
            if (!m.inject.empty())
                for (int i = p.lo(count * 4); i < p.hi(count * 4); i++)
                    b.inject[i] = 2 * sigmoid(.25f * dot(b.norm + i / 4 * R, m.inject.data() + i % 4 * R, R));
            mat(p, m.low, b.norm, b.low, count, b.gdn, decode);
            for (int i = p.lo(count * 256); i < p.hi(count * 256); i++)
                b.low[i] = silu(.25f * b.low[i]);
        }
        p.sync();
        mark(22);
        if (decode && m.high.mix_gate) {
            Input8 inputs[MAX_STEP];
            const Input8 *packed[MAX_STEP] = {};
            float *out[MAX_STEP] = {};
            int begin = p.lo(H / 4), end = p.hi(H / 4);
            for (int t = 0; t < count; t++) {
                inputs[t].pack(m.high, b.low + 256 * t);
                packed[t] = inputs + t;
                out[t] = b.gate + t * R + begin * 16;
            }
            batch_mv(m.high, begin * 16, (end - begin) * 16, packed, out, count);
            for (int t = 0; t < count; t++) {
                for (int c = begin; c < end; c++) {
                    float32x4_t sum = {};
                    for (int h = 0; h < 4; h++) {
                        auto g = sigmoid4(vld1q_f32(b.gate + t * R + c * 16 + h * 4));
                        sum = vaddq_f32(sum, vmulq_f32(g, vld1q_f32(b.norm + t * R + h * H + c * 4)));
                    }
                    vst1q_f32(b.mixed + t * H + c * 4, vmulq_n_f32(sum, .25f));
                }
            }
            p.sync();
            return;
        }
        mat(p, m.high, b.low, b.gate, count, b.gdn, decode);
        for (int i = 4 * p.lo(count * H / 4); i < 4 * p.hi(count * H / 4); i += 4) {
            int base = i / H * R + i % H;
            float32x4_t sum = {};
            for (int j = 0; j < R; j += H) {
                auto factor = sigmoid4(vld1q_f32(b.gate + base + j));
                sum = vaddq_f32(sum, vmulq_f32(factor, vld1q_f32(b.norm + base + j)));
            }
            vst1q_f32(b.mixed + i, vmulq_n_f32(sum, .25f));
        }
        p.sync();
    }
    void inject(int t, int col, int len) {
        const float *y = b.y + t * H + col;
        for (int h = 0; h < 4; h++) {
            float *x = b.x + t * R + h * H + col;
            float factor = b.inject[t * 4 + h];
            for (int i = 0; i < len; i++)
                x[i] += factor * y[i];
        }
    }
    void attention_out(const Layer &l) {
        if (decode && l.out.bits != 16) {
            if (l.out.bits == 8) {
                auto maxima = b.gdn + MAX_STEP * 4096;
                for (int a = p.lo(n * G); a < p.hi(n * G); a++) {
                    auto &q = ((Input8 *)b.gdn)[a / G];
                    float scale = abs_max(maxima + a / G * G, G) / 127;
                    if (a % G == 0) q.scales[0] = scale;
                    encode8(b.att + a * A, A, q.x + (a % G) * A, scale);
                }
                p.sync();
            }
            dense_batch(p, l.out, (Input8 *)b.gdn, b.y, n);
            int lo = 4 * p.lo(H / 4), hi = 4 * p.hi(H / 4);
            for (int t = 0; t < n; t++)
                inject(t, lo, hi - lo);
            p.sync();
        } else {
            mat(p, l.out, b.att, b.y, n, b.gdn, decode);
            combine();
        }
    }
    void combine() {
        for (int i = p.lo(n * R / 64); i < p.hi(n * R / 64); i++) {
            int j = i * 64;
            float gate = b.inject[j / H];
            const float *src = b.y + j / R * H + j % H;
            for (int k = 0; k < 64; k++)
                b.x[j + k] += gate * src[k];
        }
        p.sync();
    }
    void ple() {
        mat(p, w.ple, b.ple, b.proj, n, b.gdn, decode);
        for (int i = p.lo(n * 4); i < p.hi(n * 4); i++) {
            int t = i / 4, h = i % 4;
            float *q = b.norm + i * H, *k = b.gate + i * H;
            const float *v = b.proj + t * (R + H) + R;
            rms(b.x + i * H, w.pnq.data() + h * H, q, H);
            rms(b.proj + t * (R + H) + h * H, w.pnk.data() + h * H, k, H);
            float z = dot(q, k, H) / sqrtf(H);
            float scale = sigmoid(copysignf(sqrtf(max(fabsf(z), 1e-6f)), z));
            for (int j = 0; j < H; j++)
                k[j] = scale * v[j];
            rms(k, w.pnc.data() + h * H, q, H);
        }
        p.sync();
        for (int j = 32 * p.lo(R / 32); j < 32 * p.hi(R / 32); j += 32) {
            for (int t = 0; t < n; t++) {
                const float *prev[3];
                for (int d = 0; d < 3; d++) {
                    int u = t - 9 + 3 * d;
                    prev[d] = u >= 0 ? b.norm + u * R + j : c.r().ple[(pos + u + 9) % 9] + j;
                }
                for (int r = 0; r < 32; r += 4) {
                    auto weights = vld4q_f32(w.pc.data() + 4 * (j + r));
                    int off = t * R + j + r;
                    auto v = vmulq_f32(weights.val[3], vld1q_f32(b.norm + off));
                    for (int d = 0; d < 3; d++)
                        v = vaddq_f32(v, vmulq_f32(weights.val[d], vld1q_f32(prev[d] + r)));
                    v = vaddq_f32(silu4(v), vld1q_f32(b.gate + off));
                    vst1q_f32(b.x + off, vaddq_f32(vld1q_f32(b.x + off), v));
                }
            }
            if (speculative) {
                for (int t = 0; t < n; t++)
                    for (int d = 0; d < 9; d++) {
                        int u = t - d, slot = (pos + u + 9) % 9;
                        memcpy(c.r(t + 1).ple[slot] + j, u < 0 ? c.r().ple[slot] + j : b.norm + u * R + j,
                               32 * 4);
                    }
            } else
                for (int t = max(n - 9, 0); t < n; t++)
                    memcpy(c.r().ple[(pos + t) % 9] + j, b.norm + t * R + j, 32 * 4);
        }
        p.sync();
        mark(12);
    }
    void gdn(const Layer &l, int z);
    void qsa(const Layer &l, int z, bool write_only = false);
    void draft_input(const float *hidden, const int *next, int count, bool history);
    void prime(const float *h, const int *next, int first, int count);
    int propose(const float *h, int token, int at);
    void winners(int count, int width = V);
    void moe(const Layer &l);
    // Keep the full W4 vocabulary pass, and rescore entire eight-row panels
    // near the winning logit with the prefill W8 coefficients. The threshold
    // is global, so the corrected vocabulary is independent of worker count.
    void refine_head() {
        if (w.head.bits != 4) return;
        constexpr float margin = 4.f;
        int begin = p.lo(V / 8), end = p.hi(V / 8);
        for (int t = 0; t < n; t++) {
            auto y = b.logits + t * V;
            auto a = vdupq_n_f32(-INFINITY), d = a;
            for (int i = begin; i < end; i++) {
                a = vmaxq_f32(a, vld1q_f32(y + i * 8));
                d = vmaxq_f32(d, vld1q_f32(y + i * 8 + 4));
            }
            b.gdn[t * p.n + p.t] = vmaxvq_f32(vmaxq_f32(a, d));
        }
        p.sync();
        for (int t = 0; t < n; t++) {
            auto peaks = b.gdn + t * p.n;
            float threshold = *max_element(peaks, peaks + p.n) - margin;
            if (peaks[p.t] < threshold) continue;
            alignas(64) int8_t x[H];
            float scale = q8(b.mixed + t * H, H, x);
            auto y = b.logits + t * V;
            for (int i = begin; i < end; i++) {
                auto lo = vld1q_f32(y + i * 8), hi = vld1q_f32(y + i * 8 + 4);
                if (vmaxvq_f32(vmaxq_f32(lo, hi)) < threshold) continue;
                auto src = (const int8_t *)w.head.panel.p + size_t(i) * 8 * H;
                auto sc = (const float *)w.head.prefill_scale.p + i * 8;
                int32x4_t u[4] = {}, v[4] = {};
                for (int d = 0; d < H; d += 16) {
                    auto q = vld1q_s8(x + d);
#define LOGITS(a)                                                                                            \
    u[a] = dot_lane<a>(u[a], vld1q_s8(src + 32 * a), q);                                              \
    v[a] = dot_lane<a>(v[a], vld1q_s8(src + 32 * a + 16), q)
                    LOGITS(0);
                    LOGITS(1);
                    LOGITS(2);
                    LOGITS(3);
#undef LOGITS
                    src += 128;
                }
                auto total = [](const int32x4_t *c) {
                    return vcvtq_f32_s32(vaddq_s32(vaddq_s32(c[0], c[1]), vaddq_s32(c[2], c[3])));
                };
                vst1q_f32(y + i * 8, vmulq_f32(total(u), vmulq_n_f32(vld1q_f32(sc), scale)));
                vst1q_f32(y + i * 8 + 4, vmulq_f32(total(v), vmulq_n_f32(vld1q_f32(sc + 4), scale)));
            }
        }
        p.sync();
    }
    void head() {
        mix(w.last, c.r().last, 1);
        mark(13);
        if (w.head.bits == 4)
            int8_mat(p, w.head, b.mixed, b.logits, 1, b.gdn);
        else
            mat(p, w.head, b.mixed, b.logits, 1);
        mark(14);
    }
    void run(int mode, bool primed = false) {
        if (mode == 3) {
            head();
            return;
        }
        decode = mode == 2;
        if (s.draft && decode && !primed && pos) prime(c.r().last, ids, pos - 1, 1);
        embed();
        for (int i = 0; i < L; i++) {
            if (i == 1) ple();
            auto &l = w.layer[i];
            mix(l.attn, b.x, n);
            mark(1);
            mat(p, l.in, b.mixed, b.proj, n, b.gdn, decode);
            mark(2);
            if (i % 4 == 3)
                qsa(l, i / 4);
            else
                gdn(l, i - i / 4);
            attention_out(l);
            mark(5);
            mix(l.mlp, b.x, n);
            mark(6);
            moe(l);
        }
        const float *src = b.x + (n - 1) * R;
        if (decode) {
            mix(w.last, b.x, n);
            mark(13);
            mat(p, w.head, b.mixed, b.logits, n);
            refine_head();
            if (s.draft && !speculative) {
                copy(src + p.lo(R), src + p.hi(R), c.r().last + p.lo(R));
                p.sync();
            }
            mark(14);
        } else {
            int first = pos ? pos - 1 : pos;
            int count = pos ? n : n - 1;
            if (s.draft && count > 0) {
                if (pos) copy(c.r().last + p.lo(R), c.r().last + p.hi(R), b.gu + p.lo(R));
                int length = (n - 1) * R;
                copy(b.x + p.lo(length), b.x + p.hi(length), b.gu + (pos ? R : 0) + p.lo(length));
                p.sync();
            }
            copy(src + p.lo(R), src + p.hi(R), c.r().last + p.lo(R));
            p.sync();
            if (s.draft && count > 0) {
                prime(b.gu, ids + (pos ? 0 : 1), first, count);
                mark(18);
            }
            // The next token for the final prompt row is not known yet.
            // Never serialize an unused proposal key from a previous request.
            if (s.draft && !p.t) {
                memset(key(c, 10, pos + n - 1), 0, KV * sizeof(float));
                memset(index_key(c, 10, pos + n - 1), 0, IX * sizeof(float));
            }
            if (mode) head();
        }
    }
};

template <int B> inline void router4(const u16 *w, const float *x, float *out) {
    float32x4_t acc[B] = {};
    for (int d = 0; d < H; d += 4) {
        auto x0 = expand(vld1_u16(w + 4 * d));
        auto x1 = expand(vld1_u16(w + 4 * d + 4));
        auto x2 = expand(vld1_u16(w + 4 * d + 8));
        auto x3 = expand(vld1_u16(w + 4 * d + 12));
#pragma GCC unroll 4
        for (int i = 0; i < B; i++) {
            auto v = vld1q_f32(x + i * H + d);
            auto sum = vfmaq_laneq_f32(acc[i], x0, v, 0);
            sum = vfmaq_laneq_f32(sum, x1, v, 1);
            sum = vfmaq_laneq_f32(sum, x2, v, 2);
            acc[i] = vfmaq_laneq_f32(sum, x3, v, 3);
        }
    }
    for (int i = 0; i < B; i++)
        vst1q_f32(out + i * 264, acc[i]);
}
inline int argmax256(const float *x) {
    auto a = vld1q_f32(x), b = vld1q_f32(x + 4), c = vld1q_f32(x + 8), d = vld1q_f32(x + 12);
    for (int i = 16; i < 256; i += 16) {
        a = vmaxq_f32(a, vld1q_f32(x + i));
        b = vmaxq_f32(b, vld1q_f32(x + i + 4));
        c = vmaxq_f32(c, vld1q_f32(x + i + 8));
        d = vmaxq_f32(d, vld1q_f32(x + i + 12));
    }
    auto best = vdupq_n_f32(vmaxvq_f32(vmaxq_f32(vmaxq_f32(a, b), vmaxq_f32(c, d))));
    for (int i = 0; i < 256; i += 4) {
        auto equal = vceqq_f32(best, vld1q_f32(x + i));
        auto mask = vget_lane_u64(vreinterpret_u64_u16(vmovn_u32(equal)), 0);
        if (mask) return i + __builtin_ctzll(mask) / 16;
    }
    return 0;
}

void Step::moe(const Layer &l) {
    if (decode) {
        for (int block = p.lo(66); block < p.hi(66); block++) {
            auto weights = (u16 *)l.router.compact.p + 4 * block * H;
            auto scores = b.router + 4 * block;
            switch (n) {
            case 1:
                router4<1>(weights, b.mixed, scores);
                break;
            case 2:
                router4<2>(weights, b.mixed, scores);
                break;
            case 3:
                router4<3>(weights, b.mixed, scores);
                break;
            case 4:
                router4<4>(weights, b.mixed, scores);
                break;
            }
        }
        p.sync();
    } else
        mat(p, l.router, b.mixed, b.router, n, b.gdn, false);
    auto *shared = (Input8 *)b.gdn;
    if (decode && l.gu.bits == 4)
        for (int i = p.lo(n * 16); i < p.hi(n * 16); i++)
            shared[i / 16].scales[i % 16] = q8(b.mixed + i * 128, 128, shared[i / 16].x + (i % 16) * 128);
    for (int i = p.lo(n); i < p.hi(n); i++) {
        auto &r = b.routes[i];
        float *logits = b.router + i * 264;
        for (int j = 0; j < TOP; j++) {
            int best = argmax256(logits);
            r.id[j] = best;
            r.prob[j] = logits[best];
            logits[best] = -INFINITY;
        }
        float mx = r.prob[0], sum = 0;
        for (int j = 0; j < TOP; j++)
            sum += (r.prob[j] = expf(r.prob[j] - mx));
        for (int j = 0; j < TOP; j++)
            r.prob[j] /= sum;
        r.id[TOP] = E;
        r.prob[TOP] = sigmoid(logits[E]);
    }
    if (!decode || n > 1 || l.gu.bits == 16) p.sync();
    if (decode && l.gu.bits != 16) {
        if (!p.t) {
            for (int j = 0; j < n * (TOP + 1); j++)
                b.positions[j] = j;
            if (n > 1) {
                fill_n(b.cursor, E + 1, -1);
                b.jobs_used = 0;
                for (int t = 0; t < n; t++)
                    for (int j = 0; j <= TOP; j++) {
                        int e = b.routes[t].id[j];
                        if (b.cursor[e] < 0) {
                            b.cursor[e] = b.jobs_used++;
                            auto &job = b.jobs[b.cursor[e]];
                            job.expert = e;
                            job.count = 0;
                        }
                        auto &job = b.jobs[b.cursor[e]];
                        job.row[job.count++] = t * (TOP + 1) + j;
                    }
            }
        }
    } else if (!p.t) {
        fill_n(b.counts, E + 2, 0);
        for (int i = 0; i < n; i++)
            for (int e : b.routes[i].id)
                b.counts[e + 1]++;
        for (int j = 0; j < E + 1; j++) {
            b.cursor[j] = b.counts[j];
            b.counts[j + 1] += b.counts[j];
        }
        for (int i = 0; i < n; i++)
            for (int j = 0; j <= TOP; j++) {
                int k = b.cursor[b.routes[i].id[j]]++;
                b.indices[k] = i;
                b.positions[i * (TOP + 1) + j] = k;
            }
    }
    p.sync();
    mark(7);
    grouped(p, l.gu, b.mixed, b.gu, n, b, b.indices, decode, decode && l.gu.bits == 4 ? shared : nullptr);
    mark(8);
    int rows = n * (TOP + 1);
    for (int t = p.lo(rows * 4); t < p.hi(rows * 4); t++) {
        int i = t * A, j = i / FF * 2 * FF + i % FF;
        for (int k = 0; k < A; k += 4)
            vst1q_f32(b.hidden + i + k,
                      vmulq_f32(silu4(vld1q_f32(b.gu + j + k)), vld1q_f32(b.gu + j + FF + k)));
        if (decode && l.down.bits == 4)
            shared[t / 4].scales[t % 4] = q8(b.hidden + i, A, shared[t / 4].x + (t % 4) * A);
    }
    p.sync();
    mark(9);
    grouped(p, l.down, b.hidden, b.branches, n, b, nullptr, decode,
            decode && l.down.bits == 4 ? shared : nullptr);
    mark(10);
    for (int i = p.lo(n * H / 32); i < p.hi(n * H / 32); i++) {
        int t = i * 32 / H, col = i * 32 % H;
        if (!decode) {
            float32x4_t out[8] = {};
            for (int j = 0; j <= TOP; j++) {
                const float *src = b.branches + b.positions[t * (TOP + 1) + j] * H + col;
                float factor = b.routes[t].prob[j];
#pragma GCC unroll 8
                for (int k = 0; k < 8; k++)
                    out[k] = vaddq_f32(out[k], vmulq_n_f32(vld1q_f32(src + k * 4), factor));
            }
            for (int h = 0; h < 4; h++) {
                float *dst = b.x + t * R + h * H + col;
                float a = b.inject[t * 4 + h];
#pragma GCC unroll 8
                for (int k = 0; k < 8; k++)
                    vst1q_f32(dst + k * 4, vaddq_f32(vld1q_f32(dst + k * 4), vmulq_n_f32(out[k], a)));
            }
            continue;
        }
        float *out = b.y + i * 32;
        fill_n(out, 32, 0.f);
        for (int j = 0; j <= TOP; j++) {
            const float *src = b.branches + b.positions[t * (TOP + 1) + j] * H + col;
            float factor = b.routes[t].prob[j];
            for (int k = 0; k < 32; k++)
                out[k] += factor * src[k];
        }
        inject(t, col, 32);
    }
    p.sync();
    mark(11);
}

// Consume one FP32 GDN transition, also accumulating the next key dot.
// Registers 0..7 hold the rank-one delta, 8..15 the output, 16..23 the
// next key product, 24..27 the scalars and 28..31 the current state.
static inline void transition(const float *in, float *after, const float *k, const float *q,
                              const float *next, float decay, const float32x4_t *delta, float32x4_t *acc,
                              float32x4_t *output) {
#if defined(Q4_SDOT) || defined(Q4_NEON)
    uint32_t bits;
    memcpy(&bits, &decay, 4);
    int count = A;
    asm volatile("ldp q0,q1,[%[delta],#0]\n"
                 "ldp q2,q3,[%[delta],#32]\n"
                 "ldp q4,q5,[%[delta],#64]\n"
                 "ldp q6,q7,[%[delta],#96]\n"
                 "movi v8.4s,#0\n"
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
                 "dup v24.4s,%w[bits]\n"
                 ".p2align 5\n"
                 "1:\n"
                 "ldr s25,[%[k]],#4\n"
                 "ldr s26,[%[q]],#4\n"
                 "ldr s27,[%[next]],#4\n"
                 "ldp q28,q29,[%[in],#0]\n"
                 "ldp q30,q31,[%[in],#32]\n"
                 "fmul v28.4s,v28.4s,v24.4s\n"
                 "fmul v29.4s,v29.4s,v24.4s\n"
                 "fmul v30.4s,v30.4s,v24.4s\n"
                 "fmul v31.4s,v31.4s,v24.4s\n"
                 "fmla v28.4s,v0.4s,v25.s[0]\n"
                 "fmla v29.4s,v1.4s,v25.s[0]\n"
                 "fmla v30.4s,v2.4s,v25.s[0]\n"
                 "fmla v31.4s,v3.4s,v25.s[0]\n"
                 "fmla v8.4s,v28.4s,v26.s[0]\n"
                 "fmla v16.4s,v28.4s,v27.s[0]\n"
                 "fmla v9.4s,v29.4s,v26.s[0]\n"
                 "fmla v17.4s,v29.4s,v27.s[0]\n"
                 "fmla v10.4s,v30.4s,v26.s[0]\n"
                 "fmla v18.4s,v30.4s,v27.s[0]\n"
                 "fmla v11.4s,v31.4s,v26.s[0]\n"
                 "fmla v19.4s,v31.4s,v27.s[0]\n"
                 "stp q28,q29,[%[after],#0]\n"
                 "stp q30,q31,[%[after],#32]\n"
                 "ldp q28,q29,[%[in],#64]\n"
                 "ldp q30,q31,[%[in],#96]\n"
                 "fmul v28.4s,v28.4s,v24.4s\n"
                 "fmul v29.4s,v29.4s,v24.4s\n"
                 "fmul v30.4s,v30.4s,v24.4s\n"
                 "fmul v31.4s,v31.4s,v24.4s\n"
                 "fmla v28.4s,v4.4s,v25.s[0]\n"
                 "fmla v29.4s,v5.4s,v25.s[0]\n"
                 "fmla v30.4s,v6.4s,v25.s[0]\n"
                 "fmla v31.4s,v7.4s,v25.s[0]\n"
                 "fmla v12.4s,v28.4s,v26.s[0]\n"
                 "fmla v20.4s,v28.4s,v27.s[0]\n"
                 "fmla v13.4s,v29.4s,v26.s[0]\n"
                 "fmla v21.4s,v29.4s,v27.s[0]\n"
                 "fmla v14.4s,v30.4s,v26.s[0]\n"
                 "fmla v22.4s,v30.4s,v27.s[0]\n"
                 "fmla v15.4s,v31.4s,v26.s[0]\n"
                 "fmla v23.4s,v31.4s,v27.s[0]\n"
                 "stp q28,q29,[%[after],#64]\n"
                 "stp q30,q31,[%[after],#96]\n"
                 "add %[in],%[in],#128\n"
                 "add %[after],%[after],#128\n"
                 "subs %w[n],%w[n],#1\n"
                 "b.ne 1b\n"
                 "stp q8,q9,[%[output],#0]\n"
                 "stp q10,q11,[%[output],#32]\n"
                 "stp q12,q13,[%[output],#64]\n"
                 "stp q14,q15,[%[output],#96]\n"
                 "stp q16,q17,[%[acc],#0]\n"
                 "stp q18,q19,[%[acc],#32]\n"
                 "stp q20,q21,[%[acc],#64]\n"
                 "stp q22,q23,[%[acc],#96]\n"
                 : [in] "+&r"(in), [after] "+&r"(after), [k] "+&r"(k), [q] "+&r"(q), [next] "+&r"(next),
                   [n] "+&r"(count)
                 : [bits] "r"(bits), [delta] "r"(delta), [output] "r"(output), [acc] "r"(acc)
                 : "cc", "memory", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10", "v11",
                   "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24",
                   "v25", "v26", "v27", "v28", "v29", "v30", "v31");
#else
    for (int d = 0; d < 8; d++) {
        float32x4_t y = {}, a = {};
        for (int j = 0; j < A; j++) {
            const int offset = j * 32 + 4 * d;
            auto v = vfmaq_n_f32(vmulq_n_f32(vld1q_f32(in + offset), decay), delta[d], k[j]);
            vst1q_f32(after + offset, v);
            y = vfmaq_n_f32(y, v, q[j]);
            a = vfmaq_n_f32(a, v, next[j]);
        }
        output[d] = y;
        acc[d] = a;
    }
#endif
}

void Step::gdn(const Layer &l, int z) {
    for (int a = p.lo(n * 64); a < p.hi(n * 64); a++) {
        int t = a / 64, col = a % 64 * A;
        // Each GQA group is a time-major run of Q, K and two V heads.
        int head = col < 4096 ? col % H / A : (col - 4096) / (2 * A);
        int field = col < 4096 ? col / H : 2 + (col / A) % 2;
        float *dst = b.gdn + ((head * n + t) * 4 + field) * A;
        const float *src = b.proj + t * P + col;
        const float *u = l.conv.data() + col * 4;
        const float *prev[3];
        for (int d = 0; d < 3; d++)
            prev[d] = t + d >= 3 ? src + (d - 3) * P : c.r().conv[z][(pos + t + d) % 3] + col;
        for (int i = 0; i < A; i += 4) {
            auto w = vld4q_f32(u + 4 * i);
            auto v = vmulq_f32(vld1q_f32(prev[0] + i), w.val[0]);
            for (int d = 1; d < 3; d++)
                v = vaddq_f32(v, vmulq_f32(vld1q_f32(prev[d] + i), w.val[d]));
            v = vaddq_f32(v, vmulq_f32(vld1q_f32(src + i), w.val[3]));
            vst1q_f32(dst + i, silu4(v));
        }
        if (col < 4096) {
            float inv = (col < H ? 1.f / sqrtf(A) : 1.f) / sqrtf(dot(dst, dst, A) + 1e-6f);
            for (int i = 0; i < A; i++)
                dst[i] *= inv;
        }
    }
    p.sync();
    if (speculative) {
        for (int t = 0; t < n; t++)
            for (int d = 0; d < 3; d++) {
                int u = t - d, slot = (pos + u + 3) % 3;
                const float *src = u < 0 ? c.r().conv[z][slot] : b.proj + u * P;
                copy(src + p.lo(R), src + p.hi(R), c.r(t + 1).conv[z][slot] + p.lo(R));
            }
    } else
        for (int t = max(0, n - 3); t < n; t++)
            copy(b.proj + t * P + p.lo(R), b.proj + t * P + p.hi(R), c.r().conv[z][(pos + t) % 3] + p.lo(R));
    mark(16);
    // Key-major state. A worker owns a value stripe for the entire time axis.
    constexpr int W = 32;
    for (int a = p.lo(G * A / W); a < p.hi(G * A / W); a++) {
        int h = a * W / A, v0 = a * W % A;
        float32x4_t acc[8] = {};
        const float *group = b.gdn + h / 2 * n * 4 * A;
        const float *k0 = group + A;
        const auto &initial = c.r().s[z][a];
        for (int j = 0; j < A; j++) {
#pragma GCC unroll 8
            for (int d = 0; d < 8; d++)
                acc[d] = vfmaq_n_f32(acc[d], vld1q_f32(initial[j] + d * 4), k0[j]);
        }
        for (int t = 0; t < n; t++) {
            auto &state = c.r(speculative && t ? n : 0).s[z][a];
            auto &after = c.r(speculative ? n : 0).s[z][a];
            const float *q = group + t * 4 * A, *k = q + A, *v = q + (2 + h % 2) * A + v0;
            const float *in = b.proj + t * P;
            float beta = sigmoid(in[12288 + h]);
            float alpha = in[12320 + h] + l.dt[h];
            float decay = expf(l.a_log[h] * (max(alpha, 0.f) + log1pf(expf(-fabsf(alpha)))));
            float32x4_t delta[8], out[8] = {};
            for (int d = 0; d < 8; d++)
                delta[d] = vmulq_n_f32(vfmsq_n_f32(vld1q_f32(v + 4 * d), acc[d], decay), beta);
            if (speculative && t + 1 < n) {
                auto &history = b.changes();
                memcpy(history.delta[t][z][h] + v0, delta, sizeof(delta));
                if (!v0) {
                    history.decay[t][z][h] = decay;
                    if (!(h % 2)) memcpy(history.k[t][z][h / 2], k, A * sizeof(float));
                }
            }
            // S_t is already in registers. Reuse it to start the next
            // key dot in the same reduction order as a separate pass.
            if (t + 1 < n)
                transition(state[0], after[0], k, q, k + 4 * A, decay, delta, acc, out);
            else {
                for (int j = 0; j < A; j++) {
                    float kj = k[j], qj = q[j];
#pragma GCC unroll 8
                    for (int d = 0; d < 8; d++) {
                        auto val = vfmaq_n_f32(vmulq_n_f32(vld1q_f32(state[j] + d * 4), decay), delta[d], kj);
                        vst1q_f32(after[j] + d * 4, val);
                        out[d] = vfmaq_n_f32(out[d], val, qj);
                    }
                }
            }
            memcpy(b.norm + (h * n + t) * A + v0, out, sizeof(out));
        }
    }
    p.sync();
    for (int a = p.lo(n * G); a < p.hi(n * G); a++) {
        float *x = b.att + a * A;
        const float *gate = b.proj + a / G * P + R + a % G * A;
        rms(b.norm + ((a % G) * n + a / G) * A, l.norm.data(), x, A);
        for (int i = 0; i < A; i += 4)
            vst1q_f32(x + i, vmulq_f32(vld1q_f32(x + i), sigmoid4(vld1q_f32(gate + i))));
        if (decode && l.out.bits == 4) {
            auto &q = ((Input8 *)b.gdn)[a / G];
            q.scales[a % G] = q8(x, A, q.x + (a % G) * A);
        } else if (decode && l.out.bits == 8) {
            b.gdn[MAX_STEP * 4096 + a] = abs_max(x, A);
        }
    }
    p.sync();
    mark(3);
}

// The full-block state is already materialized. On a rejection, use the
// committed anchor and the recorded rank-one updates in their original order.
static void recover_state(Team &p, Cache &c, const Scratch &b, int take, int layers = 30) {
    auto &history = b.changes();
    auto &before = c.r(c.slots - take);
    for (int a = p.lo(G * 4); a < p.hi(G * 4); a++) {
        int h = a / 4, offset = a % 4 * 32;
        for (int z = 0; z < layers; z++) {
            for (int j = 0; j < A; j++) {
                float32x4_t v[8];
                for (int d = 0; d < 8; d++)
                    v[d] = vld1q_f32(before.s[z][a][j] + d * 4);
                for (int t = 0; t < take; t++) {
                    float decay = history.decay[t][z][h], k = history.k[t][z][h / 2][j];
                    auto del = history.delta[t][z][h] + offset;
                    for (int d = 0; d < 8; d++)
                        v[d] = vfmaq_n_f32(vmulq_n_f32(v[d], decay), vld1q_f32(del + d * 4), k);
                }
                for (int d = 0; d < 8; d++)
                    vst1q_f32(c.r().s[z][a][j] + d * 4, v[d]);
            }
        }
    }
}

struct Score {
    float val;
    int index;
};
static void score_groups(const float *q, const Cache &c, int z, Score *scores, int lo, int hi) {
    for (int g = lo; g < hi; g++) {
        const float *ix = index_key(c, z, g * 4 + 3);
        float sum = 0;
        for (int j = 0; j < 4; j++)
            sum += max(0.f, dot(q + j * A, ix, A));
        scores[g] = {sum, g};
    }
}
static void select_groups(Score *scores, int groups, int *selected) {
    nth_element(scores, scores + 512, scores + groups,
                [](Score a, Score b) { return a.val == b.val ? a.index < b.index : a.val > b.val; });
    if (groups <= 4096) {
        uint64_t mask[64] = {};
        for (int i = 0; i < 512; i++) {
            int index = scores[i].index;
            mask[index / 64] |= 1ull << (index % 64);
        }
        for (int j = 0; j < (groups + 63) / 64; j++)
            for (auto m = mask[j]; m; m &= m - 1)
                *selected++ = j * 64 + __builtin_ctzll(m);
    } else {
        for (int i = 0; i < 512; i++)
            selected[i] = scores[i].index;
        sort(selected, selected + 512);
    }
}
void Step::qsa(const Layer &l, int z, bool write_only) {
    constexpr int N = 9856;
    int lanes = write_only ? 3 : 23;
    for (int i = p.lo(n * lanes); i < p.hi(n * lanes); i++) {
        int t = i / lanes, h = write_only ? (i % 3 == 2 ? 22 : 16 + i % 3) : i % 23;
        float *row = b.proj + t * (write_only ? 1152 : N);
        auto *kv = key(c, z, pos + t);
        const float *rope = b.rope + (pos + t) * 64;
        if (h < 16) {
            float *q = row + 512 * h;
            rms(q, l.qn.data(), q, 256);
            rotate(q, rope);
            ((QueryKey8 *)b.norm)[t * 16 + h].pack(q);
        } else if (h < 18) {
            int offset = (h - 16) * 256;
            float *k = row + (write_only ? 0 : 8192) + offset;
            rms(k, l.kn.data(), k, 256);
            rotate(k, rope);
            key_heads(kv)[h - 16].pack(k);
            value_heads(kv)[h - 16].pack(k + 512);
        } else if (h < 22) {
            float *q = row + 9216 + (h - 18) * A;
            rms(q, l.iqn.data(), q, A);
            rotate(q, rope);
        } else
            memcpy(index_key(c, z, pos + t), row + (write_only ? 1024 : 9728), A * 4);
    }
    p.sync();
    for (int t = p.lo(n); t < p.hi(n); t++) {
        int end = pos + t;
        if (end % 4 != 3) continue;
        float *k = index_key(c, z, end);
        for (int j = 0; j < A; j++)
            k[j] = .25f * (index_key(c, z, end - 3)[j] + index_key(c, z, end - 2)[j] +
                           index_key(c, z, end - 1)[j] + k[j]);
        rms(k, l.ikn.data(), k, A);
        rotate(k, b.rope + (end - 3) * 64);
    }
    p.sync();
    if (write_only) return;
    if (pos + n >= 2052) {
        if (n <= MAX_STEP) {
            int stride = (pos + n) / 4;
            auto *scores = (Score *)b.gu;
            for (int t = 0; t < n; t++) {
                int groups = (pos + t + 1) / 4;
                if (groups > 512)
                    score_groups(b.proj + t * N + 9216, c, z, scores + stride * t, p.lo(groups),
                                 p.hi(groups));
            }
            p.sync();
            for (int t = p.t; t < n; t += p.n) {
                int groups = (pos + t + 1) / 4;
                if (groups > 512) select_groups(scores + stride * t, groups, b.selection + 513 * t);
            }
        } else {
            vector<Score> scores((pos + n) / 4);
            for (int t = p.t; t < n; t += p.n) {
                int groups = (pos + t + 1) / 4;
                if (groups <= 512) continue;
                score_groups(b.proj + t * N + 9216, c, z, scores.data(), 0, groups);
                select_groups(scores.data(), groups, b.selection + t * 513);
            }
        }
        p.sync();
    }
    mark(17);
    constexpr int maxparts = 33;
    bool split = n <= MAX_STEP;
    int tasks = n * 2 * (split ? maxparts : 1);
    for (int task = p.t; task < tasks; task += p.n) {
        int index = split ? task / maxparts : task;
        int t = index / 2, head = index % 2;
        int length = pos + t + 1, groups = length / 4, count = min(groups, 512) * 4 + length % 4;
        int np = (count + span - 1) / span;
        Part local[maxparts];
        Part *parts = split ? (Part *)b.branches + index * maxparts : local;
        const auto *q = (const QueryKey8 *)b.norm + t * 16 + head * 8;
        for (int j = split ? task % maxparts : 0; j < (split ? min(task % maxparts + 1, np) : np); j++)
            attention_part(parts[j], c, z, head, q, b.selection + t * 513, groups, j * span,
                           min((j + 1) * span, count));
        if (!split)
            for (int j = 0; j < 8; j++)
                merge_head(parts, np, j, b.proj + t * N + (head * 8 + j) * 512 + 256,
                           b.att + t * 4096 + (head * 8 + j) * 256, 256);
    }
    if (split) {
        p.sync();
        for (int j = p.t; j < n * 32; j += p.n) {
            int t = j / 32, h = (j / 2) % 16, d = j % 2 * 128;
            int length = pos + t + 1, count = min(length / 4, 512) * 4 + length % 4;
            merge_head((Part *)b.branches + (2 * t + h / 8) * maxparts, (count + span - 1) / span, h % 8,
                       b.proj + t * N + h * 512 + 256 + d, b.att + t * 4096 + h * 256 + d, 128, d);
            if (decode && l.out.bits == 4) {
                auto &q = ((Input8 *)b.gdn)[t];
                q.scales[j % 32] = q8(b.att + j * A, A, q.x + (j % 32) * A);
            } else if (decode && l.out.bits == 8) {
                b.gdn[MAX_STEP * 4096 + j] = abs_max(b.att + j * A, A);
            }
        }
    }
    p.sync();
    mark(4);
}

API const char *forward_kernel() {
    return Q4_KERNEL;
}
API const char *forward_abi() {
    return ABI;
}
API int forward(Runtime *s, const int *ids, int pos, int n, int sample) {
    if (sample != 3 && (pos < 0 || n < 1 || n > s->b.max_chunk || pos > s->c.cap - n)) return -1;
    if (sample != 2 || !pos) s->c.slot = 0;
    int nt = s->cores.size();
#pragma omp parallel num_threads(nt)
    {
        Step step(*s, ids, pos, n);
        step.run(sample);
        auto &p = step.p;
        if (sample) {
            float *x = s->b.logits;
            s->b.positions[p.t] = max_element(x + p.lo(V), x + p.hi(V)) - x;
        }
        if (!p.t) s->generation = p.phase;
    }
    if (!sample) return 0;
    float *x = s->b.logits;
    int best = s->b.positions[0];
    for (int i = 1; i < nt; i++) {
        int candidate = s->b.positions[i];
        if (x[candidate] > x[best]) best = candidate;
    }
    return isfinite(x[best]) ? best : -2;
}

// Draft activations use the next-token embedding and the current target
// hidden state. The extra attention plane is separate from all target KV.
void Step::draft_input(const float *hidden, const int *next, int count, bool history) {
    for (int t = p.lo(count); t < p.hi(count); t++) {
        const u16 *in = w.embed + next[t] * H;
        float *e = b.ple + t * H;
        for (int i = 0; i < H; i++)
            e[i] = bf(in[i]);
        rms(e, w.en.data(), e, H);
        rms(hidden + t * R, w.hn.data(), b.norm + t * R, R);
    }
    p.sync();
    mat(p, w.fc_embedding, b.ple, b.y, count, b.gdn, !history);
    mat(p, w.fc_hidden, b.norm, b.x, count * 4, b.gdn, false);
    for (int j = p.lo(count * R / 32); j < p.hi(count * R / 32); j++)
        for (int i = j * 32; i < j * 32 + 32; i++)
            b.x[i] += b.y[i / R * H + i % H];
    p.sync();
    const Layer &l = w.layer[L];
    mix(l.attn, b.x, count);
    mat(p, history ? w.draft_kv : l.in, b.mixed, b.proj, count, b.gdn, !history);
    qsa(l, 10, history);
}

void Step::prime(const float *h, const int *next, int first, int count) {
    int save_n = n, save_pos = pos;
    bool save_decode = decode;
    pos = first;
    n = count;
    decode = false;
    draft_input(h, next, count, true);
    n = save_n;
    pos = save_pos;
    decode = save_decode;
}

void Step::winners(int count, int width) {
    for (int t = 0; t < count; t++) {
        auto x = b.logits + t * V;
        b.positions[t * p.n + p.t] = max_element(x + p.lo(width), x + p.hi(width)) - x;
    }
    p.sync();
    for (int t = p.t; t < count; t += p.n) {
        auto x = b.logits + t * V;
        const int *winners = b.positions + t * p.n;
        int best = winners[0];
        for (int i = 1; i < p.n; i++)
            if (x[winners[i]] > x[best]) best = winners[i];
        b.predictions[t] = isfinite(x[best]) ? best : -1;
    }
    p.sync();
}

static void choose_buckets(const int *count, int token, int *selected) {
    int order[VOCAB_BUCKETS];
    iota(order, order + VOCAB_BUCKETS, 0);
    // Include the frequent BPE prefix and the current token's region.
    // The remaining slots follow only the committed request history.
    auto score = [&](int i) { return (i < 4 || token / BUCKET == i) ? INT32_MAX : count[i]; };
    partial_sort(order, order + ACTIVE, order + VOCAB_BUCKETS,
                 [&](int a, int b) { return score(a) == score(b) ? a < b : score(a) > score(b); });
    copy_n(order, ACTIVE, selected);
}
static int vocab_id(const Scratch &b, int i) {
    if (i < 0) return -1;
    if (i >= DRAFT_V - 512) return i + V - DRAFT_V;
    return b.shortlist[i / BUCKET] * BUCKET + i % BUCKET;
}

static void project_draft(Team &p, const Matrix &m, Scratch &b) {
    Input8 q;
    q.pack(m, b.mixed);
    int workers = p.n / m.stripes, stripe = p.t / workers, rank = p.t % workers;
    int blocks = 512 / m.stripes / 4, total = DRAFT_V / m.stripes / 4;
    int stop = (rank + 1) * total / workers;
    for (int j = rank * total / workers; j < stop;) {
        int col = (j / blocks) * 512 + 4 * (stripe * blocks + j % blocks);
        int end = min(stop, (j / blocks + 1) * blocks);
        int start = m.physical(vocab_id(b, col));
        q.project(m, start, (end - j) * 4, b.logits + col);
        j = end;
    }
    p.sync();
}

int Step::propose(const float *h, int token, int at) {
    pos = at;
    n = 1;
    decode = true;
    const auto &l = w.layer[L];
    draft_input(h, &token, 1, false);
    attention_out(l);
    mix(l.mlp, b.x, 1);
    moe(l);
    mix(w.draft_last, b.x, 1);
    project_draft(p, w.draft_head, b);
    winners(1, DRAFT_V);
    int prediction = b.predictions[0];
    if (s.min_probability > 0) {
        float mx = prediction < 0 ? 0 : b.logits[prediction];
        float sum = 0;
        for (int i = p.lo(DRAFT_V); i < p.hi(DRAFT_V); i++)
            sum += expf(b.logits[i] - mx);
        b.gate[p.t] = sum;
        p.sync();
        if (!p.t) {
            sum = 0;
            for (int i = 0; i < p.n; i++)
                sum += b.gate[i];
            s.confidence = 1 / sum;
        }
        p.sync();
    }
    return vocab_id(b, prediction);
}

// One shared four-stream fit from 12 synthetic calibration prompts.
// Only adjusts MTP hidden inputs after the first proposal.
static constexpr float draft_fit[36] = {
    0.179514185f,   -0.18737936f,    -0.136228681f,   0.0198123194f,  0.00261620595f, 0.661689281f,
    0.0277750306f,  -0.00853729062f, 0.0838547945f,   0.143963784f,   0.683007896f,   -0.00112191145f,
    -0.0497367792f, -0.347105175f,   -0.212235212f,   0.228409588f,   0.0455903411f,  0.0505431369f,
    -0.0300138798f, 0.016346518f,    0.0225240383f,   0.0784092844f,  0.0241371803f,  0.0270098839f,
    0.0467005521f,  -0.0440021493f,  0.088763915f,    0.0342638008f,  0.0701844394f,  0.199118346f,
    0.124358013f,   0.139485866f,    -0.00176081096f, 0.00490203314f, 0.00482572336f, -2.84244416e-05f,
};
static void predict(Team &p, float *result, const float *prior, const float *draft, float *scratch) {
    for (int i = p.t; i < 2; i += p.n) {
        auto x = i ? draft : prior;
        scratch[i] = 1.f / sqrtf(dot(x, x, R) / R + 1.e-6f);
    }
    p.sync();
    for (int j = p.lo(H); j < p.hi(H); j++) {
        auto w = draft_fit;
        auto x = vld1q_f32(w + 8 * 4);
        for (int k = 0; k < 4; k++)
            x = vfmaq_n_f32(x, vld1q_f32(w + 4 * k), prior[k * H + j] * scratch[0]);
        for (int k = 0; k < 4; k++)
            x = vfmaq_n_f32(x, vld1q_f32(w + 16 + 4 * k), draft[k * H + j] * scratch[1]);
        result[j] = vgetq_lane_f32(x, 0);
        result[H + j] = vgetq_lane_f32(x, 1);
        result[2 * H + j] = vgetq_lane_f32(x, 2);
        result[3 * H + j] = vgetq_lane_f32(x, 3);
    }
    p.sync();
}

// The caller supplies one committed token and room for up to three proposals.
// Only full-vocabulary target winners are published. Rejected KV lies beyond
// the committed position and is overwritten before any future causal read.
API int verify(Runtime *s, int *inputs, int pos, int width, int *output, int generate, ProposalStats *stats) {
    if (width < 2 || width > s->draft + 1 || pos <= 0 || pos + width > s->c.cap) return -1;
    int nt = s->cores.size();
    auto &b = s->b;
    auto &c = s->c;
#pragma omp parallel num_threads(nt)
    {
        Step step(*s, inputs, pos, width);
        auto &p = step.p;
        int live = width, proposed = generate ? 0 : width - 1;
        if (generate) {
            if (!p.t) choose_buckets(c.r().histogram, inputs[0], b.shortlist);
            double begin = s->profile && !p.t ? omp_get_wtime() : 0;
            float joint = 1.f;
            for (int i = 1; i < width; i++) {
                proposed++;
                const float *prior = i == 1 ? c.r().last : c.r(1).last;
                int pred = step.propose(prior, inputs[i - 1], pos + i - 2);
                if (!p.t) inputs[i] = pred < 0 ? PAD : pred;
                p.sync();
                // A proposal only advances the request when its entire chain is accepted.
                if (s->min_probability > 0) joint *= s->confidence;
                if (pred < 0 || joint < s->min_probability * (i == 3 ? 1.25f : 1.f)) {
                    live = i;
                    break;
                }
                // If another row is unlikely to pay for its draft and verification
                // cost, stop after the current proposal without running another layer.
                if (i < width - 1 && joint < s->min_probability * (i == 2 ? 1.7f : 1.15f)) {
                    live = i + 1;
                    break;
                }
                if (i < width - 1) predict(p, c.r(1).last, prior, b.x, b.gate);
            }
            if (!p.t && s->profile) s->times[19] += omp_get_wtime() - begin;
        }
        // External proposals skip the draft layer, but not the committed
        // seed's MTP history, which the next normal proposal will consume.
        if (!generate) step.prime(c.r().last, inputs, pos - 1, 1);
        step.pos = pos;
        step.n = live;
        // A block that fell back to one live input has nothing to roll
        // back. Its draft KV is already current; commit the target in place.
        step.speculative = live > 1;
        step.run(2, true);
        step.winners(live);
        if (!p.t) {
            int take = 1;
            while (take < live && b.predictions[take - 1] == inputs[take])
                take++;
            for (int j = 0; j < take; j++)
                output[j] = b.predictions[j];
            b.take = take;
            *stats = {proposed, live - 1};
            if (live > 1) {
                auto dest = c.r(take).histogram;
                copy_n(c.r().histogram, VOCAB_BUCKETS, dest);
                for (int i = 0; i < take; i++)
                    if (inputs[i] < V - 512) dest[inputs[i] / BUCKET]++;
                c.slot = (c.slot + take) % c.slots;
            }
        }
        p.sync();
        if (live > 1) {
            if (b.take < live) recover_state(p, c, b, b.take);
            auto src = b.x + (b.take - 1) * R;
            copy(src + p.lo(R), src + p.hi(R), c.r().last + p.lo(R));
            p.sync();
            if (b.take > 1) step.prime(b.x, inputs + 1, pos, b.take - 1);
        }
        if (!p.t) s->generation = p.phase;
    }
    for (int i = 0; i < b.take; i++)
        if (output[i] < 0) return -2;
    return b.take;
}

API void draft_probability(Runtime *s, float threshold) {
    s->min_probability = threshold;
}
// Called in a disposable process before publishing a build. Inputs come from
// the caller so the selected machine instructions cannot be constant-folded.
API int kernel_probe(const int8_t *a, const int8_t *b) {
    auto v = dot_i8(vdupq_n_s32(0), vld1q_s8(a), vld1q_s8(b));
    for (int j = 0; j < 4; ++j) {
        int ref = 0;
        for (int i = 4*j; i < 4*j+4; ++i) ref += int(a[i])*b[i];
        if (v[j] != ref) return 0;
    }
    return 1;
}
