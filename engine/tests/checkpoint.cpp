#include "../resident.cpp"
#include <cassert>

// Uneven plane lengths, an overlapping MTP row and an unaligned file payload.
int main() {
    Runtime s;
    size_t sizes[] = {sizeof(Recurrent), 1025 * KV * 4, 1025 * IX * 4, 1};
    constexpr int count = sizeof(sizes) / sizeof(sizes[0]);
    size_t total = accumulate(sizes, sizes + count, size_t(0));
    vector<char> packed(total + 57, 0);
    vector<char> storage[count];
    char *planes[count];
    for (int i = 0; i < count; ++i) {
        storage[i].resize(sizes[i] + 2, 0);
        planes[i] = storage[i].data() + 1;
    }
    for (int nt : {1, 3, 8}) {
        s.cores.resize(nt);
        fill(packed.begin(), packed.end(), 0);
        for (int i = 0; i < count; ++i) memset(planes[i], i + nt, sizes[i]);
        checkpoint_copy(&s, packed.data() + 56, planes, sizes, count, 1);
        assert(packed[55] == 0 && packed.back() == 0);
        for (int i = 0; i < count; ++i) memset(planes[i], 0, sizes[i]);
        checkpoint_copy(&s, packed.data() + 56, planes, sizes, count, 0);
        for (int i = 0; i < count; ++i) {
            assert(storage[i].front() == 0 && storage[i].back() == 0);
            assert(all_of(planes[i], planes[i] + sizes[i], [=](char x) { return x == i + nt; }));
        }
    }
    puts("Checkpoint gather and restore: 1, 3 and 8 threads, guards intact");
}
