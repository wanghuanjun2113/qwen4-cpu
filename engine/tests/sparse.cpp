// Cross-check the production QSA selection and reduction against scalar attention.
// Compile as one test unit together with resident.cpp, with -DABI='"test"'.
#include "../forward.cpp"
#include <random>

int main() {
    Runtime s;
    int cap = 4256;
    s.b.init(256, cap);
    s.c.cap = cap;
    s.c.context.alloc(size_t(cap) * Cache::stride * 4);
    s.signal = make_unique<Signal[]>(8);
    Layer &l = s.w.layer[3];
    l.qn.assign(256, 1);
    l.kn.assign(256, 1);
    l.iqn.assign(128, 1);
    l.ikn.assign(128, 1);
    mt19937 gen(413);
    uniform_real_distribution<float> random(-1, 1);
    for (int length : {2047, 2048, 2049, 2051, 2052, 2053, 4096, 4135}) {
        for (int i = 0; i < length; i++) {
            for (int h = 0; h < 2; h++) {
                float rawkey[256];
                for (int a = 0; a < 256; a++)
                    rawkey[a] = random(gen);
                key_heads(key(s.c, 0, i))[h].pack(rawkey);
                for (int a = 0; a < 256; a++)
                    rawkey[a] = random(gen);
                value_heads(key(s.c, 0, i))[h].pack(rawkey);
            }
            for (int k = 0; k < IX; k++)
                index_key(s.c, 0, i)[k] = random(gen);
        }
        float *x = s.b.proj;
        for (int k = 0; k < 9856; k++)
            x[k] = random(gen);
#pragma omp parallel num_threads(8)
        {
            Step step(s, nullptr, length - 1, 1);
            step.qsa(l, 0);
            if (step.p.t == 0) s.generation = step.p.phase;
        }
        vector<pair<double, int>> scores;
        for (int g = 0; g < length / 4; g++) {
            double sum = 0;
            for (int j = 0; j < 4; j++) {
                double r = 0;
                for (int k = 0; k < 128; k++)
                    r += double(x[9216 + j * 128 + k]) * index_key(s.c, 0, g * 4 + 3)[k];
                sum += max(r, 0.);
            }
            scores.emplace_back(-sum, g);
        }
        sort(scores.begin(), scores.end());
        vector<int> selected;
        for (int a = 0; a < min(512, length / 4); a++)
            selected.push_back(scores[a].second);
        sort(selected.begin(), selected.end());
        if (length / 4 > 512 && !equal(selected.begin(), selected.end(), s.b.selection)) return 1;
        vector<int> rows;
        for (int g : selected)
            for (int j = 0; j < 4; j++)
                rows.push_back(g * 4 + j);
        for (int j = length / 4 * 4; j < length; j++)
            rows.push_back(j);
        double err = 0;
        for (int h = 0; h < 16; h++) {
            double out[256] = {}, d = 0;
            for (int t : rows) {
                auto &k = key_heads(key(s.c, 0, t))[h / 8];
                auto &val = value_heads(key(s.c, 0, t))[h / 8];
                auto &q = ((QueryKey8 *)s.b.norm)[h];
                int32_t a = 0;
                for (int j = 0; j < 256; j++)
                    a += k.x[j] * q.x[j];
                double weight = exp(double(a) * k.scale * q.scale / 16.);
                d += weight;
                for (int j = 0; j < 256; j++)
                    out[j] += weight * val.x[j] * val.scale;
            }
            for (int j = 0; j < 256; j++) {
                double y = out[j] / d / (1 + exp(-double(x[h * 512 + 256 + j])));
                err = max(err, abs(y - s.b.att[h * 256 + j]));
            }
        }
        printf("%d selected=%zu max_error=%.8g\n", length, rows.size(), err);
        if (err > 1.e-5) return 2;
    }
}
