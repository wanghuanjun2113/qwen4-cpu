// Uneven expert overlap and boundaries where two NUMA workers divide one expert.
#include "../kernels.hpp"
#include <random>
#include <cassert>
int main() {
    std::mt19937 gen(819);
    Runtime s;
    s.signal = make_unique<Signal[]>(12);
    Scratch &b = s.b;
    b.init(256, 512);
    for (int bits : {4, 8})
        for (int width : {2, 3, 4})
            for (int common : {1, 4, 9})
                for (bool up : {false, true}) {
                    Matrix m;
                    m.k = up ? 2048 : 512;
                    m.n = up ? 1024 : 2048;
                    m.experts = 40;
                    m.bits = bits;
                    m.stripes = 4;
                    size_t size = size_t(m.experts) * m.n * m.k * bits / 8;
                    m.compact.alloc(size);
                    m.scales.alloc(m.experts * m.n * (bits == 4 ? m.k / 128 : 1) * 4);
                    for (size_t i = 0; i < size; i++)
                        ((int8_t *)m.compact.p)[i] = int(gen() % 255) - 127;
                    fill_n((float *)m.scales.p, m.scales.len / 4, .0025f);
                    vector<float> x((up ? width : 9 * width) * m.k);
                    vector<float> ref(width * 9 * m.n), out(ref.size());
                    for (float &v : x)
                        v = int(gen() % 512) * .001f - .24f;
                    b.jobs_used = 0;
                    fill_n(b.cursor, E + 1, -1);
                    for (int t = 0; t < width; t++)
                        for (int j = 0; j < 9; j++) {
                            int e = j < common ? j : 9 * t + j;
                            if (b.cursor[e] < 0) {
                                b.cursor[e] = b.jobs_used++;
                                b.jobs[b.cursor[e]] = {e, 0, {}};
                            }
                            auto &job = b.jobs[b.cursor[e]];
                            int r = t * 9 + j;
                            job.row[job.count++] = r;
                            Input8 q;
                            q.pack(m, x.data() + (up ? t : r) * m.k);
                            for (int k = 0; k < m.n; k += m.n / m.stripes)
                                q.project(m, m.physical(e * m.n + k), m.n / m.stripes,
                                          ref.data() + r * m.n + k);
                        }
                    // Exercise non-even distributions across threads as well as stripes.
                    for (int nt : {4, 8, 12}) {
                        fill(out.begin(), out.end(), -9999.f);
#pragma omp parallel num_threads(nt)
                        {
                            Team p(s);
                            expert_batch(p, m, x.data(), out.data(), width, b, up);
                            if (!p.t) s.generation = p.phase;
                        }
                        assert(out == ref);
                    }
                }
    puts("routed gate/up and down: exact at 2..4 rows, W4/W8, 1/4/9 shared experts");
}
