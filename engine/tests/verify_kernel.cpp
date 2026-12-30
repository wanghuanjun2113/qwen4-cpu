#include "../verify.hpp"
#include <random>
int main() {
    std::mt19937 rng(131);
    for (int bits : {4, 8})
        for (int k : {256, 512, 2048, 4096, 8192}) {
            Matrix m;
            m.k = k;
            m.n = 68;
            m.bits = bits;
            int size = m.n * k * bits / 8, scales = m.n * k / (bits == 4 ? 128 : k);
            m.compact.alloc(size);
            m.scales.alloc(scales * 4);
            for (int i = 0; i < size; i++)
                ((int8_t *)m.compact.p)[i] = int(rng() % 255) - 127;
            for (int i = 0; i < scales; i++)
                ((float *)m.scales.p)[i] = float(rng() % 2048 + 1) / 98304;
            Input8 q[4];
            const Input8 *inputs[4];
            float out[4][68], ref[4][68], *results[4];
            for (int t = 0; t < 4; t++) {
                float x[R];
                for (int j = 0; j < k; j++)
                    x[j] = (int(rng() % 2000) - 1000) * .023f;
                q[t].pack(m, x);
                inputs[t] = &q[t];
                results[t] = out[t];
                q[t].project(m, 4, m.n - 4, ref[t]);
            }
            for (int width = 2; width <= 4; width++) {
                batch_mv(m, 4, m.n - 4, inputs, results, width);
                for (int t = 0; t < width; t++)
                    if (memcmp(ref[t], out[t], (m.n - 4) * 4)) return 1;
            }
        }
    puts("W4/W8, 5 K dimensions, step widths 2 through 4: all identical");
}
