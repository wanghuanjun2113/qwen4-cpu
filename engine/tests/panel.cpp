#include "../resident.cpp"
#include "../kernels.hpp"
#include <random>
#include <cassert>

int main() {
    Runtime s;
    constexpr int nt = 8;
    omp_set_num_threads(nt);
    s.signal = make_unique<Signal[]>(nt);
    s.b.init(257, 512);
    std::mt19937 gen(2711);
    std::normal_distribution<float> rnd(0, 0.1);
    for (int k : {256, 512, 2048, 4096, 8192}) {
        Matrix m;
        int n = 256;
        init_mat(m, n, k, 8);
        vector<u16> v(n * k);
        for (u16 &z : v) {
            auto x = rnd(gen);
            uint32_t i;
            memcpy(&i, &x, 4);
            z = i >> 16;
        }
        pack(m, v.data(), 0, n);
        vector<float> input(k * 257), out(n * 257), expected(n * 257);
        for (float &x : input)
            x = rnd(gen);
        fill(input.begin() + k * 2, input.begin() + k * 3, 0.f);
        for (int i = 0; i < 257; i++) {
            Input8 q;
            q.pack(m, input.data() + i * k);
            q.project(m, 0, n, expected.data() + i * n);
        }
        for (int rows : {1, 2, 3, 8, 11, 12, 13, 95, 96, 97, 257}) {
            fill(out.begin(), out.end(), -10000.f);
#pragma omp parallel
            {
                Team p(s);
                int8_mat(p, m, input.data(), out.data(), rows, s.b.gdn);
                if (!p.t) s.generation = p.phase;
            }
            assert(!memcmp(out.data(), expected.data(), 4 * rows * n));
            if (rows < 257) assert(out[rows * n] == -10000.f);
        }
    }
    puts("55 dense cases bit-exact against direct INT8 dot products");
    for (int n : {1024, 2048}) {
        int k = n == 1024 ? 2048 : 512;
        Matrix m;
        init_mat(m, n, k, 8, E + 1);
        vector<u16> weights(n * k);
        for (u16 &z : weights)
            z = 0x3c00 + int(gen() % 128);
        int selected[] = {0, 4, 32, 54, 222, 256}, sizes[] = {1, 3, 12, 21, 81, 111};
        int rows = 0;
        for (int e = 0; e <= E; e++) {
            s.b.counts[e] = rows;
            for (int j = 0; j < 6; j++)
                if (e == selected[j]) {
                    pack(m, weights.data(), n * e, n);
                    rows += sizes[j];
                }
        }
        s.b.counts[E + 1] = rows;
        vector<float> input(rows * k), out(rows * n), expected(rows * n);
        for (float &v : input)
            v = rnd(gen);
        for (int j = 0; j < rows; j++)
            s.b.indices[j] = rows - 1 - j;
        for (bool up : {n == 1024}) {
            for (int e : selected)
                for (int t = s.b.counts[e]; t < s.b.counts[e + 1]; t++) {
                    Input8 q;
                    q.pack(m, input.data() + (up ? s.b.indices[t] : t) * k);
                    int w = n / m.stripes;
                    for (int j = 0; j < n; j += w)
                        q.project(m, m.physical(e * n + j), w, expected.data() + t * n + j);
                }
#pragma omp parallel
            {
                Team p(s);
                int8_group(p, m, input.data(), out.data(), s.b, up ? s.b.indices : nullptr, rows);
                if (!p.t) s.generation = p.phase;
            }
            assert(out == expected);
        }
    }
    puts("Grouped projection with uneven experts and empty buckets: bit-exact");
}
