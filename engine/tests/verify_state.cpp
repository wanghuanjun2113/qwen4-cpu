// Four-token verification versus four single steps, including a ring wrap.
#include "../forward.cpp"
#include <random>
#include <cassert>

int main() {
    Runtime s;
    int cap = 2304;
    s.b.init(256, cap);
    s.c.cap = cap;
    s.c.slots = 6;
    s.c.recur.alloc(6 * Cache::slot_bytes);
    s.c.context.alloc(size_t(cap) * Cache::stride * 4);
    s.signal = make_unique<Signal[]>(8);
    auto &l = s.w.layer[0];
    std::mt19937 gen(82);
    std::uniform_real_distribution<float> val(-.5f, .5f);
    auto randomize = [&](float *data, int n) {
        for (int i = 0; i < n; i++)
            data[i] = val(gen);
    };
    l.conv.resize(R * 4);
    randomize(l.conv.data(), R * 4);
    l.dt.assign(G, -.1f);
    l.a_log.assign(G, -.2f);
    l.norm.assign(A, .8f);
    l.qn.assign(256, 1.f);
    l.kn.assign(256, 1.f);
    l.iqn.assign(A, 1.f);
    l.ikn.assign(A, 1.f);
    auto run = [&](int start, int n, bool att, bool verify) {
#pragma omp parallel num_threads(8)
        {
            Step step(s, nullptr, start, n);
            step.speculative = verify;
            step.decode = true;
            if (att)
                step.qsa(l, 0);
            else
                step.gdn(l, 0);
            if (!step.p.t) s.generation = step.p.phase;
        }
    };
    vector<float> raw(4 * P), out(4 * 4096);
    for (int start : {1, 2, 3, 2046, 2049, 2050, 2083}) {
        randomize(raw.data(), raw.size());
        s.c.slot = 4;
        auto &initial = s.c.r();
        randomize(&initial.s[0][0][0][0], G * A * A);
        randomize(&initial.conv[0][0][0], 3 * R);
        auto &single = s.c.r(5);
        memcpy(single.s[0], initial.s[0], sizeof(initial.s[0]));
        memcpy(single.conv[0], initial.conv[0], sizeof(initial.conv[0]));
        copy(raw.begin(), raw.end(), s.b.proj);
        run(start, 4, false, true);
        copy_n(s.b.att, out.size(), out.data());
        for (int take = 1; take < 4; take++) {
            s.c.slot = (4 + take) % s.c.slots;
#pragma omp parallel num_threads(8)
            {
                Team p(s);
                recover_state(p, s.c, s.b, take, 1);
            }
        }
        s.c.slot = 3;
        for (int t = 0; t < 4; t++) {
            copy_n(raw.data() + t * P, P, s.b.proj);
            run(start + t, 1, false, false);
            auto &after = s.c.r(t + 2);
            assert(memcmp(single.s[0], after.s[0], sizeof(initial.s[0])) == 0);
            assert(memcmp(single.conv[0], after.conv[0], sizeof(initial.conv[0])) == 0);
            assert(memcmp(out.data() + t * 4096, s.b.att, 4096 * 4) == 0);
        }
        for (int i = 0; i < start; i++) {
            float rawkey[256];
            for (int h = 0; h < 2; h++) {
                randomize(rawkey, 256);
                key_heads(key(s.c, 0, i))[h].pack(rawkey);
                randomize(rawkey, 256);
                value_heads(key(s.c, 0, i))[h].pack(rawkey);
            }
            randomize(index_key(s.c, 0, i), IX);
        }
        copy(raw.begin(), raw.end(), s.b.proj);
        run(start, 4, true, true);
        copy_n(s.b.att, out.size(), out.data());
        vector<uint8_t> kv(16 * KV);
        vector<float> idx(4 * IX);
        for (int t = 0; t < 4; t++) {
            copy_n(key(s.c, 0, start + t), 4 * KV, kv.data() + t * 4 * KV);
            copy_n(index_key(s.c, 0, start + t), IX, idx.data() + t * IX);
        }
        for (int t = 0; t < 4; t++) {
            copy_n(raw.data() + t * 9856, 9856, s.b.proj);
            run(start + t, 1, true, false);
            assert(memcmp(out.data() + t * 4096, s.b.att, 4096 * 4) == 0);
        }
        for (int t = 0; t < 4; t++) {
            copy_n(raw.data() + t * 9856 + 8192, 1024, s.b.proj + t * 1152);
            copy_n(raw.data() + t * 9856 + 9728, 128, s.b.proj + t * 1152 + 1024);
            fill_n(key(s.c, 0, start + t), 4 * KV, 0.f);
            fill_n(index_key(s.c, 0, start + t), IX, 0.f);
        }
#pragma omp parallel num_threads(8)
        {
            Step step(s, nullptr, start, 4);
            step.qsa(l, 0, true);
            if (!step.p.t) s.generation = step.p.phase;
        }
        for (int t = 0; t < 4; t++) {
            assert(memcmp(key(s.c, 0, start + t), kv.data() + t * 4 * KV, KV * 4) == 0);
            assert(memcmp(index_key(s.c, 0, start + t), idx.data() + t * IX, IX * 4) == 0);
        }
    }
    puts("GDN states, conv ring, QSA and KV-only projection: 7 boundaries x 4 exact");
}
