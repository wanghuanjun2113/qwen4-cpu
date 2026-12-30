#pragma once
#include "simd.hpp"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>
#include <omp.h>
#include <sched.h>
#include <sys/mman.h>

constexpr int H = 2048, R = 4 * H, V = 248320, E = 256, TOP = 8, L = 40, G = 32, A = 128;
// KV is the row stride in 32-bit words. Two signed byte keys with scales, two byte value heads.
constexpr int KV = 320, IX = 128, P = 12352, FF = 512, PAD = 248044;
using u16 = uint16_t;
using namespace std;

inline float bf(u16 x) {
    uint32_t u = uint32_t(x) << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}
inline float32x4_t expand(uint16x4_t x) {
    return vreinterpretq_f32_u32(vshll_n_u16(x, 16));
}

struct Region {
    void *p = nullptr;
    size_t len = 0;
    Region() = default;
    Region(const Region &) = delete;
    void alloc(size_t bytes, bool huge = false) {
        len = bytes;
        p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) throw runtime_error("anonymous mmap failed");
#ifdef MADV_HUGEPAGE
        madvise(p, bytes, huge ? MADV_HUGEPAGE : MADV_NOHUGEPAGE);
#else
        (void)huge;
#endif
    }
    ~Region() {
        if (p && p != MAP_FAILED) munmap(p, len);
    }
};

// Panels of eight output channels. A worker touches the same pages it later reads.
struct Matrix {
    int n = 0, k = 0, experts = 1, bits = 16, stripes = 1;
    bool mix_gate = false;
    int physical(int row) const {
        // Four normalized streams, each contributing four adjacent columns.
        if (mix_gate) return (row % H / 4) * 16 + (row / H) * 4 + row % 4;
        int width = n / stripes;
        return ((row % n) / width * experts + row / n) * width + row % width;
    }
    Region panel, compact, scales, prefill_scale; // Retain W8 output panel and signed W4 scales. W8 decoder
                                                  // groups four 16-byte row fragments.
    u16 *data() const { return static_cast<u16 *>(panel.p); }
};
struct Mixer {
    Matrix low, high;
    vector<float> norm, inject;
};
struct Layer {
    Mixer attn, mlp;
    Matrix in, out, router, gu, down; // BF16 router and at least 8-bit GDN output.
    vector<float> conv, a_log, dt, norm, qn, kn, iqn, ikn;
};
constexpr int MAX_STEP = 4, BUCKET = 2048, VOCAB_BUCKETS = (V - 512) / BUCKET, ACTIVE = 24;
constexpr int DRAFT_V = ACTIVE * BUCKET + 512;
static_assert(VOCAB_BUCKETS * BUCKET + 512 == V);
struct Weights {
    Layer layer[L + 1];
    Matrix fc_embedding, fc_hidden, draft_head, draft_kv;
    Mixer draft_last;
    vector<float> en, hn;
    Mixer last;
    Matrix head, ple;
    vector<float> pnq, pnk, pnc, pc;
    const u16 *embed = nullptr, *tables[128] = {};
    int64_t mul[3], sizes[16], offset[16];
    int shard_rows = 0;
    vector<unique_ptr<Region>> files;
};
struct Recurrent {
    float s[30][G * 4][A][32];
    float conv[30][3][R];
    float ple[9][R];
    int prev[2];
    int histogram[VOCAB_BUCKETS];
    float last[R];
};
struct Cache {
    Region recur, context;
    int cap = 0;
    int slots = 1, slot = 0;
    static constexpr size_t slot_bytes = (sizeof(Recurrent) + 4095) & ~size_t(4095);
    Recurrent &r(int offset = 0) const {
        return *reinterpret_cast<Recurrent *>((char *)recur.p + ((slot + offset) % slots) * slot_bytes);
    }
    // Layer-major KV and compact index planes. Four pooled-key positions
    // form a group, with the last slot holding the normalized group key.
    static constexpr int stride = 10 * (KV + IX);
};
struct Routes {
    int id[TOP + 1];
    float prob[TOP + 1];
};
struct ExpertBatch {
    int expert;
    int count;
    int row[MAX_STEP];
};
struct Updates {
    // Only needed when a speculative block rejects some, but not all, rows.
    float k[MAX_STEP][30][16][A], delta[MAX_STEP][30][G][A], decay[MAX_STEP][30][G];
};
struct Scratch {
    Region updates;
    Updates &changes() const { return *(Updates *)updates.p; }
    ExpertBatch jobs[MAX_STEP * (TOP + 1)];
    int jobs_used = 0;
    int shortlist[ACTIVE];
    int predictions[MAX_STEP], take = 0;
    Region storage;
    float *x, *norm, *low, *gate, *inject, *mixed, *proj, *att, *y, *router, *ple;
    float *gu, *hidden, *branches, *logits, *rope, *gdn;
    int *selection, *indices, *positions;
    int counts[E + 2], cursor[E + 1];
    Routes *routes;
    int max_chunk;
    void init(int n, int cap);
};
struct alignas(128) Signal {
    atomic<uint64_t> value{0};
};
// ABI for verify() reports attempts and submitted rows separately.
struct ProposalStats {
    int proposed, checked;
};
struct Runtime {
    Weights w;
    Cache c;
    Scratch b;
    vector<int> cores;
    unique_ptr<Signal[]> signal;
    uint64_t generation = 0;
    double times[32] = {};
    bool profile = false;
    int draft = 0;
    float min_probability = 0, confidence = 0;
};
struct Team {
    int t, n;
    Signal *sig;
    uint64_t phase;
    explicit Team(Runtime &s)
        : t(omp_get_thread_num()), n(omp_get_num_threads()), sig(s.signal.get()), phase(s.generation) {}
    int lo(int count) const { return int(int64_t(count) * t / n); }
    int hi(int count) const { return int(int64_t(count) * (t + 1) / n); }
    // Each local group publishes to its leader. Only leaders cross stripes.
    // Release stores plus acquire fences pass all preceding shard writes.
    void sync() {
        phase += 2;
        int w = n / gcd(n, 4), lead = t / w * w, local = lead + (t - lead) / 8 * 8;
        auto wait = [&](int i, uint64_t wanted) {
            while (sig[i].value.load(memory_order_relaxed) < wanted) {
            }
        };
        if (t != local) {
            sig[t].value.store(phase, memory_order_release);
            wait(local, phase);
            atomic_thread_fence(memory_order_acquire);
            return;
        }
        for (int i = local + 1; i < min(local + 8, lead + w); i++)
            wait(i, phase);
        atomic_thread_fence(memory_order_acquire);
        if (t != lead) {
            sig[t].value.store(phase - 1, memory_order_release);
            wait(lead, phase);
        } else {
            for (int i = lead + 8; i < lead + w; i += 8)
                wait(i, phase - 1);
            atomic_thread_fence(memory_order_acquire);
            sig[t].value.store(phase - 1, memory_order_release);
            for (int i = 0; i < n; i += w)
                if (i != lead) wait(i, phase - 1);
        }
        atomic_thread_fence(memory_order_acquire);
        sig[t].value.store(phase, memory_order_release);
    }
};
inline void pin(int cpu) {
#ifdef __linux__
    if (cpu < 0 || cpu >= CPU_SETSIZE) throw runtime_error("CPU id outside affinity mask");
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    if (sched_setaffinity(0, sizeof(set), &set)) throw runtime_error("CPU affinity failed");
#else
    (void)cpu; // macOS schedules the OpenMP workers.
#endif
}
#define API extern "C" __attribute__((visibility("default")))
