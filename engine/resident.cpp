#include "state.hpp"
#include "grid.hpp"
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <sstream>
#include <unordered_map>

struct Tensor {
    const u16 *p;
    size_t bytes;
};
struct Reader {
    unordered_map<string, Tensor> by_name;
    Reader(Weights &w, const string &root, const char *manifest) {
        istringstream in(manifest);
        string shard, name, last;
        size_t offset, size;
        const char *base = nullptr;
        while (in >> shard >> offset >> size >> name) {
            if (shard != last) {
                int fd = open((root + "/" + shard).c_str(), O_RDONLY);
                struct stat s;
                if (fd < 0 || fstat(fd, &s)) throw runtime_error("open failed: " + shard);
                auto f = make_unique<Region>();
                f->len = s.st_size;
                f->p = mmap(nullptr, f->len, PROT_READ, MAP_PRIVATE, fd, 0);
                close(fd);
                if (f->p == MAP_FAILED) throw runtime_error("mmap failed: " + shard);
                base = (const char *)f->p;
                w.files.emplace_back(move(f));
                last = shard;
            }
            if (offset + size > w.files.back()->len) throw runtime_error(name);
            by_name.emplace(name, Tensor{(const u16 *)(base + offset), size});
        }
    }
    const u16 *get(string name, size_t n) const {
        auto it = by_name.find(name);
        if (it == by_name.end() || it->second.bytes != 2 * n) throw runtime_error("bad tensor: " + name);
        return it->second.p;
    }
    vector<float> vec(string name, int n, float bias = 0) const {
        auto v = get(name, n);
        vector<float> a(n);
        for (int i = 0; i < n; i++)
            a[i] = bf(v[i]) + bias;
        return a;
    }
};

static void init_mat(Matrix &m, int n, int k, int bits, int experts = 1) {
    m.n = n;
    m.k = k;
    m.bits = bits;
    m.experts = experts;
    const size_t count = size_t(n) * k * experts;
    m.panel.alloc(count * (bits == 16 ? 2 : 1), count >= 64 * 1024 * 1024);
    if (bits != 16) {
        if (bits == 4 || m.mix_gate) m.prefill_scale.alloc(count / k * sizeof(float));
        m.compact.alloc(count * bits / 8, count >= 64 * 1024 * 1024);
        m.scales.alloc(count / (bits == 4 ? 128 : k) * sizeof(float));
        if (experts > 1) m.stripes = gcd(4, omp_get_max_threads());
        if (count >= 1024 * 1024) {
            // Pin the first fault in each contiguous DRAM stripe on its owner.
            for (Region *r : {&m.compact, &m.scales}) {
#pragma omp parallel for schedule(static)
                for (size_t off = 0; off < r->len; off += 4096)
                    ((char *)r->p)[off] = 0;
            }
        }
    }
}
// Both phases are packed directly from BF16. Prefill uses one INT8 panel;
// decode uses its own NUMA-striped INT4 or INT8 coefficients.
static void pack(Matrix &m, const u16 *source, int row, int rows) {
    int k = m.k;
#pragma omp parallel for schedule(static)
    for (int block = 0; block < rows / 8; block++) {
        size_t base = size_t(row + block * 8) * k;
        u16 *target = m.bits == 16 ? m.data() + base : nullptr;
        const u16 *src = source + size_t(block) * 8 * k;
        if (m.bits == 16) {
            for (int i = 0; i < k; i++)
                for (int j = 0; j < 8; j++)
                    target[i * 8 + j] = src[j * k + i];
            continue;
        }
        int group = m.bits == 4 ? 128 : k;
        for (int j = 0; j < 8; j++) {
            auto panel = (int8_t *)m.panel.p + base;
            if (m.bits == 4) {
                float peak = 1e-20f;
                for (int i = 0; i < k; i++)
                    peak = max(peak, fabsf(bf(src[j * k + i])));
                float scale = peak / 127.f;
                ((float *)m.prefill_scale.p)[row + 8 * block + j] = scale;
                float inv = 1 / scale;
                for (int i = 0; i < k; i++)
                    panel[i / 4 * 32 + j * 4 + i % 4] =
                        int8_t(clamp(lrintf(bf(src[j * k + i]) * inv), -127L, 127L));
            }
            for (int g = 0; g < k; g += group) {
                const u16 *x = src + j * k + g;
                float maxabs = 0;
                for (int i = 0; i < group; i++)
                    maxabs = max(maxabs, fabsf(bf(x[i])));
                float scale = max(maxabs, 1e-20f) / (m.bits == 4 ? 7 : 127);
                if (m.bits == 4) scale = grid128(x, maxabs);
                size_t r = m.physical(row + block * 8 + j);
                size_t at = (r / 4) * 4 * k + (r % 4) * 16;
                size_t qgroup = (r / 4) * (k / group) * 4 + (g / group) * 4 + r % 4;
                ((float *)m.scales.p)[qgroup] = scale;
                if (m.mix_gate && m.bits == 8) ((float *)m.prefill_scale.p)[row + 8 * block + j] = scale;
                float inv = 1 / scale;
                for (int i = 0; i < group; i++) {
                    int q = lrintf(bf(x[i]) * inv);
                    if (m.bits == 4) {
                        q = clamp(q, -8, 7);
                        auto &p = ((uint8_t *)m.compact.p)[qgroup * 64 + i / 32 * 16 + i % 16];
                        if (i % 32 < 16)
                            p = q & 15;
                        else
                            p |= (q & 15) << 4;
                    } else {
                        q = clamp(q, -127, 127);
                        ((int8_t *)m.compact.p)[at + (i / 16) * 64 + i % 16] = q;
                    }
                    if (m.bits == 8) panel[i / 4 * 32 + j * 4 + i % 4] = q;
                }
            }
        }
    }
}

static void load(Runtime &s, const char *root, const char *manifest, int bits, int dense, int hc,
                 bool touch) {
    auto &w = s.w;
    Reader r(w, root, manifest);
    const auto page_mask = uintptr_t(sysconf(_SC_PAGESIZE)) - 1;
    auto load_mat = [&](Matrix &m, int n, int k, int quant, const string &key) {
        init_mat(m, n, k, quant);
        pack(m, r.get(key, size_t(n) * k), 0, n);
    };
    auto mix = [&](Mixer &m, string path, bool last = false) {
        m.norm = r.vec(path + "hc_norm.weight", R, 1);
        load_mat(m.low, 256, R, hc, path + "input_mix_weight_down.weight");
        m.high.mix_gate = hc != 16;
        load_mat(m.high, R, 256, hc, path + "input_mix_weight_up.weight");
        if (!last) m.inject = r.vec(path + "block_inject_weight.weight", 4 * R);
    };
    const string p = "layers.1.ple.", emb = p + "ple_embedding.";
    w.embed = r.get("embed_tokens.weight", V * H);
    memcpy(w.mul, r.get(emb + "layer_multipliers", 12), sizeof(w.mul));
    memcpy(w.sizes, r.get(emb + "ngram_heads_vocab_sizes", 64), sizeof(w.sizes));
    memcpy(w.offset, r.get(emb + "ngram_heads_offsets", 64), sizeof(w.offset));
    w.shard_rows = 1250028;
    for (int j = 0; j < 128; j++)
        w.tables[j] = r.get(emb + "ngram_embedding.shard_" + to_string(j) + ".weight", w.shard_rows * 128);
    // A selectable hot DRAM working set. Lazy mapping avoids a mandatory 41 GB scan.
    if (touch) {
        uint64_t total = 0;
#pragma omp parallel for reduction(+ : total) schedule(dynamic, 1)
        for (int j = 0; j < 128; j++)
            for (int i = 0; i < w.shard_rows * 128; i += 2048)
                total += w.tables[j][i];
        fprintf(stderr, "PLE prefault %llu\n", (unsigned long long)total);
    }
    w.pnq = r.vec(p + "norm_query.weight", R, 1);
    w.pnk = r.vec(p + "norm_key.weight", R, 1);
    w.pnc = r.vec(p + "norm_conv.weight", R, 1);
    w.pc = r.vec(p + "conv1d.weight", 4 * R);
    init_mat(w.ple, R + H, H, dense);
    pack(w.ple, r.get(p + "key_proj.weight", R * H), 0, R);
    pack(w.ple, r.get(p + "value_proj.weight", H * H), R, H);
    mix(w.last, "hyper_connection_mixer.", true);
    load_mat(w.head, V, H, dense, "lm_head.weight");
    if (dense == 8) madvise(w.head.panel.p, w.head.panel.len, MADV_DONTNEED);
    if (s.draft) {
        // Stripe every 512-row region independently. A small selection can
        // use all four memory controllers regardless of the token distribution.
        init_mat(w.draft_head, 512, H, 4, V / 512);
        pack(w.draft_head, r.get("lm_head.weight", size_t(V) * H), 0, V);
        madvise(w.draft_head.panel.p, w.draft_head.panel.len, MADV_DONTNEED);
        mix(w.draft_last, "mtp.hyper_connection_mixer.", true);
        load_mat(w.fc_embedding, H, H, 8, "mtp.fc_embedding.weight");
        load_mat(w.fc_hidden, H, H, 8, "mtp.fc_hidden.weight");
        w.en = r.vec("mtp.pre_fc_norm_embedding.weight", H, 1);
        w.hn = r.vec("mtp.pre_fc_norm_hidden.weight", R, 1);
    }
    for (int i = 0; i < L + (s.draft > 0); i++) {
        auto &l = w.layer[i];
        string path = i == L ? "mtp.layers.0." : "layers." + to_string(i) + ".";
        mix(l.attn, path + "attn_hyper_connection.");
        mix(l.mlp, path + "mlp_hyper_connection.");
        bool full = i == L || i % 4 == 3;
        string a = path + (full ? "self_attn." : "linear_attn.");
        init_mat(l.in, full ? 9856 : P, H, dense);
        int offset = 0;
        auto add = [&](string key, int rows) {
            pack(l.in, r.get(a + key + ".weight", rows * H), offset, rows);
            offset += rows;
        };
        if (full) {
            add("q_proj", 8192);
            add("k_proj", 512);
            add("v_proj", 512);
            add("indexer.index_qk_proj", 640);
            if (i == L) {
                init_mat(w.draft_kv, 1152, H, dense);
                pack(w.draft_kv, r.get(a + "k_proj.weight", 512 * H), 0, 512);
                pack(w.draft_kv, r.get(a + "v_proj.weight", 512 * H), 512, 512);
                pack(w.draft_kv, r.get(a + "indexer.index_qk_proj.weight", 640 * H) + 512 * H, 1024, 128);
            }
            l.qn = r.vec(a + "q_norm.weight", 256, 1);
            l.kn = r.vec(a + "k_norm.weight", 256, 1);
            l.iqn = r.vec(a + "indexer.q_layernorm.weight", 128, 1);
            l.ikn = r.vec(a + "indexer.k_layernorm.weight", 128, 1);
        } else {
            add("in_proj_qkv", R);
            add("in_proj_z", 4096);
            add("in_proj_b", 32);
            add("in_proj_a", 32);
            l.conv = r.vec(a + "conv1d.weight", R * 4);
            l.norm = r.vec(a + "norm.weight", 128);
            l.a_log = r.vec(a + "A_log", G);
            for (float &v : l.a_log)
                v = -expf(v);
            l.dt = r.vec(a + "dt_bias", G);
        }
        load_mat(l.out, H, 4096, !full && dense == 4 ? 8 : dense,
                 a + (full ? "o_proj.weight" : "out_proj.weight"));
        string mlp = path + "mlp.";
        init_mat(l.router, 264, H, 16);
        pack(l.router, r.get(mlp + "gate.weight", 256 * H), 0, 256);
        vector<u16> padding(8 * H);
        memcpy(padding.data(), r.get(mlp + "shared_expert_gate.weight", H), 2 * H);
        pack(l.router, padding.data(), 256, 8);
        l.router.compact.alloc(264 * H * 2);
#pragma omp parallel
        {
            int rank = omp_get_thread_num(), nt = omp_get_num_threads();
            for (int b = rank * 66 / nt; b < (rank + 1) * 66 / nt; b++) {
                auto dest = (u16 *)l.router.compact.p + b * 4 * H;
                auto src = l.router.data() + (b / 2) * 8 * H + 4 * (b % 2);
                for (int j = 0; j < H; j++)
                    vst1_u16(dest + 4 * j, vld1_u16(src + 8 * j));
            }
        }
        init_mat(l.gu, 1024, H, bits, E + 1);
        init_mat(l.down, H, FF, bits, E + 1);
        // Drop this process's PTEs for the old checkpoint as soon as the two
        // large expert banks are packed. Never evict other tasks' file cache.
        auto bank = [&](Matrix &m, const string &key) {
            auto src = r.get(mlp + "experts." + key, size_t(E) * m.n * m.k);
            pack(m, src, 0, E * m.n);
            auto begin = ((uintptr_t)src + page_mask) & ~page_mask;
            auto end = ((uintptr_t)(src + size_t(E) * m.n * m.k)) & ~page_mask;
            madvise((void *)begin, end - begin, MADV_DONTNEED);
        };
        bank(l.gu, "gate_up_proj");
        bank(l.down, "down_proj");
        pack(l.gu, r.get(mlp + "shared_expert.gate_proj.weight", FF * H), E * 1024, FF);
        pack(l.gu, r.get(mlp + "shared_expert.up_proj.weight", FF * H), E * 1024 + FF, FF);
        pack(l.down, r.get(mlp + "shared_expert.down_proj.weight", H * FF), E * H, H);
        if (i % 5 == 4) fprintf(stderr, "packed %d/%d layers\n", i + 1, L);
    }
}

void Scratch::init(int n, int cap) {
    max_chunk = n;
    updates.alloc(sizeof(Updates));
    size_t h = 0;
    auto area = [&](auto &ptr, size_t count) {
        using T = remove_reference_t<decltype(*ptr)>;
        if (storage.p) ptr = (T *)((char *)storage.p + h);
        h = (h + sizeof(T) * count + 127) & ~size_t(127);
    };
    for (int pass = 0; pass < 2; pass++) {
        h = 0;
        area(x, n * R);
        area(norm, n * R);
        area(low, n * 256);
        area(gate, n * R);
        area(inject, n * 4);
        area(mixed, n * H);
        area(proj, n * P);
        area(att, n * 4096);
        area(y, n * H);
        area(router, n * 264);
        area(ple, n * H);
        area(gdn, n * R);
        int rows = n * (TOP + 1);
        area(gu, rows * 1024);
        area(hidden, rows * FF);
        area(branches, rows * H);
        area(routes, n);
        area(indices, rows);
        area(positions, rows);
        area(selection, n * 513);
        area(logits, MAX_STEP * V);
        area(rope, cap * 64);
        if (!pass) storage.alloc(h, true);
    }
    for (int i = 0; i < cap; i++)
        for (int j = 0; j < 32; j++) {
            double angle = i * pow(1e7, -j / 32.);
            rope[i * 64 + j] = cos(angle);
            rope[i * 64 + 32 + j] = sin(angle);
        }
}

API const char *resident_kernel() {
    return Q4_KERNEL;
}
API const char *resident_abi() {
    return ABI;
}
API Runtime *create(const char *root, const char *manifest, const int *cores, int nt, int cap, int chunk,
                    int bits, int dense, int hc, int touch, int draft, char *error) {
    try {
        auto s = make_unique<Runtime>();
        s->cores.assign(cores, cores + nt);
        s->signal = make_unique<Signal[]>(nt);
        omp_set_dynamic(0);
        omp_set_num_threads(nt);
        int failed = 0;
#pragma omp parallel reduction(+ : failed)
        {
            try {
                pin(cores[omp_get_thread_num()]);
            } catch (...) {
                failed++;
            }
            if (omp_get_num_threads() != nt) failed++;
        }
        if (failed) throw runtime_error("failed worker affinity");
        s->c.cap = cap;
        s->draft = draft;
        s->c.slots = draft ? draft + 2 : 1;
        s->c.recur.alloc(s->c.slots * Cache::slot_bytes);
        s->c.context.alloc(size_t(cap) * (10 + (draft > 0)) * (KV + IX) * 4);
        s->b.init(max(chunk, 256), cap);
        load(*s, root, manifest, bits, dense, hc, touch);
        // The mapping stays alive for the sparse table and embeddings. Release
        // our own page-table references to the packed source tensors.
        for (auto &file : s->w.files) {
            uintptr_t base = (uintptr_t)file->p;
            size_t off = 0;
            for (auto ptr : s->w.tables) {
                auto addr = (uintptr_t)ptr;
                if (addr >= base && addr < base + file->len)
                    off = max(off, addr - base + size_t(s->w.shard_rows) * 128 * 2);
            }
            const auto mask = size_t(sysconf(_SC_PAGESIZE)) - 1;
            off = (off + mask) & ~mask;
            if (off < file->len) madvise((char *)file->p + off, file->len - off, MADV_DONTNEED);
        }
        return s.release();
    } catch (const exception &e) {
        snprintf(error, 512, "%s", e.what());
        return nullptr;
    }
}
// Optional file backing for the live KV and index planes. Recurrent state
// and the current compute tiles stay anonymous. The caller reserves space.
API int back_context(Runtime *s, int fd) {
    auto &mem = s->c.context;
    void *address = mmap(nullptr, mem.len, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    if (address == MAP_FAILED) return -1;
    munmap(mem.p, mem.len);
    mem.p = address;
    return 0;
}
API void destroy(Runtime *s) {
    delete s;
}
API void *storage(Runtime *s, int which) {
    if (which == 0) return s->c.recur.p;
    if (which == 1) return s->c.context.p;
    return s->b.logits;
}
// Stripe each plane across the same pinned team used by the forward pass.
API void checkpoint_copy(Runtime *s, char *packed, char **planes, const size_t *sizes, int count, int save) {
    int nt = s->cores.size();
#pragma omp parallel num_threads(nt)
    {
        size_t rank = omp_get_thread_num(), threads = omp_get_num_threads();
        char *at = packed;
        for (int i = 0; i < count; ++i) {
            size_t lo = sizes[i] * rank / threads, hi = sizes[i] * (rank + 1) / threads;
            if (save)
                memcpy(at + lo, planes[i] + lo, hi - lo);
            else
                memcpy(planes[i] + lo, at + lo, hi - lo);
            at += sizes[i];
        }
    }
}
API size_t rec_bytes() {
    return sizeof(Recurrent);
}
API size_t kv_row_bytes() {
    return KV * sizeof(float);
}
API size_t index_bytes() {
    return IX * sizeof(float);
}
API size_t kv_bytes(int draft) {
    return (10 + (draft > 0)) * (KV + IX) * sizeof(float);
}
API void metrics(Runtime *s, double *out, int enabled) {
    memcpy(out, s->times, sizeof(s->times));
    memset(s->times, 0, sizeof(s->times));
    s->profile = enabled;
}
