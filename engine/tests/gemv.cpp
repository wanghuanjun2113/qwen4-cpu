// Memory-resident microbenchmark with the same shape and NUMA sharding as decode.
#include "../kernels.hpp"
int main(int argc, char **argv) {
    if (argc != 3) return 1;
    int nt = atoi(argv[1]), bits = atoi(argv[2]);
    if (nt < 4 || nt > 96 || nt % 4 || (bits != 4 && bits != 8)) return 1;
    Runtime s;
    omp_set_num_threads(nt);
    s.signal = make_unique<Signal[]>(nt);
    for (auto pr : {pair<int, int>{256, 8192}, {8192, 256}, {12352, 2048}, {2048, 4096}, {248320, 2048}}) {
        int n = pr.first, k = pr.second;
        int count = max(1, 512 * 1024 * 1024 / (n * k));
        int iters = 6;
        size_t size = size_t(n) * k * count * bits / 8;
        Region data, sc;
        data.alloc(size, n * k >= 64 * 1024 * 1024);
        sc.alloc(size_t(n) * k * count * 4 / (bits == 4 ? 128 : k));
        vector<float> y(n), x(k, .2f);
#pragma omp parallel
        {
            Team p(s);
            pin(24 * (p.t / (nt / 4)) + p.t % (nt / 4));
            int lo = 4 * p.lo(n / 4), hi = 4 * p.hi(n / 4);
            for (int i = 0; i < count; i++) {
                memset((char *)data.p + (size_t(i) * n + lo) * k * bits / 8, 1,
                       size_t(hi - lo) * k * bits / 8);
                memset((char *)sc.p + (size_t(i) * n + lo) * k * 4 / (bits == 4 ? 128 : k), 1,
                       size_t(hi - lo) * k * 4 / (bits == 4 ? 128 : k));
            }
            p.sync();
            double t = omp_get_wtime();
            for (int i = 0; i < 5000; i++)
                p.sync();
            if (!p.t) printf("barrier %.3fus ", (omp_get_wtime() - t) * 200);
            for (int measure = 0; measure < 2; measure++) {
                p.sync();
                t = omp_get_wtime();
                Matrix m;
                m.n = n;
                m.k = k;
                m.bits = bits;
                for (int j = 0; j < iters; j++)
                    for (int i = 0; i < count; i++) {
                        m.compact.p = (char *)data.p + size_t(i) * k * n * bits / 8;
                        m.scales.p = (char *)sc.p + size_t(i) * k * n * 4 / (bits == 4 ? 128 : k);
                        mat(p, m, x.data(), y.data(), 1);
                    }
                m.compact.p = m.scales.p = nullptr;
                double elapsed = omp_get_wtime() - t;
                if (!p.t)
                    printf("%d x %d %.1fus %.1fGB/s ", n, k, elapsed * 1e6 / iters / count,
                           size * iters / 1e9 / elapsed);
            }
            if (!p.t) {
                s.generation = p.phase;
                puts("");
                fflush(stdout);
            }
        }
    }
}
