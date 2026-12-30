#pragma once
// The subset of 128-bit vector operations used by CPU83, expressed in GCC/Clang
// vectors. Loads may be unaligned. No ARM or optional x86 instructions required.
#include <cmath>
#include <cstdint>
#include <cstring>
#ifdef Q4_AVX2
#include <immintrin.h>
#endif

using float32x4_t = float __attribute__((vector_size(16)));
using int8x16_t = int8_t __attribute__((vector_size(16)));
using int16x8_t = int16_t __attribute__((vector_size(16)));
using int32x4_t = int32_t __attribute__((vector_size(16)));
using int64x2_t = int64_t __attribute__((vector_size(16)));
using uint16x8_t = uint16_t __attribute__((vector_size(16)));
using uint32x4_t = uint32_t __attribute__((vector_size(16)));
using uint8x16_t = uint8_t __attribute__((vector_size(16)));
using uint16x4_t = uint16_t __attribute__((vector_size(8)));
using int16x4_t = int16_t __attribute__((vector_size(8)));
using int8x8_t = int8_t __attribute__((vector_size(8)));

template <class T> inline T load_vec(const void *p) {
    T x;
    std::memcpy(&x, p, sizeof x);
    return x;
}
inline auto vld1q_f32(const float *p) { return load_vec<float32x4_t>(p); }
inline auto vld1q_s8(const int8_t *p) { return load_vec<int8x16_t>(p); }
inline auto vld1q_u16(const uint16_t *p) { return load_vec<uint16x8_t>(p); }
inline auto vld1_u16(const uint16_t *p) { return load_vec<uint16x4_t>(p); }
inline void vst1q_f32(float *p, float32x4_t x) { std::memcpy(p, &x, 16); }
inline void vst1q_s8(int8_t *p, int8x16_t x) { std::memcpy(p, &x, 16); }
inline void vst1_u16(uint16_t *p, uint16x4_t x) { std::memcpy(p, &x, 8); }
struct Columns4 {
    float32x4_t val[4];
};
inline Columns4 vld4q_f32(const float *p) {
    Columns4 x;
    for (int i = 0; i < 4; i++)
        for (int j = 0; j < 4; j++)
            x.val[i][j] = p[4 * j + i];
    return x;
}

inline float32x4_t vdupq_n_f32(float x) { return float32x4_t{} + x; }
inline int32x4_t vdupq_n_s32(int x) { return int32x4_t{} + x; }
inline int8x16_t vdupq_n_s8(int8_t x) { return int8x16_t{} + x; }
inline auto vaddq_f32(float32x4_t x, float32x4_t y) { return x + y; }
inline auto vsubq_f32(float32x4_t x, float32x4_t y) { return x - y; }
inline auto vmulq_f32(float32x4_t x, float32x4_t y) { return x * y; }
inline auto vmulq_n_f32(float32x4_t x, float y) { return x * y; }
inline auto vdivq_f32(float32x4_t x, float32x4_t y) { return x / y; }
inline auto vnegq_f32(float32x4_t x) { return -x; }
inline auto vaddq_s32(int32x4_t x, int32x4_t y) { return x + y; }
inline auto vsubq_s16(int16x8_t x, int16x8_t y) { return x - y; }
inline auto vandq_s8(int8x16_t x, int8x16_t y) { return x & y; }
inline auto vceqq_f32(float32x4_t x, float32x4_t y) { return (uint32x4_t)(x == y); }
inline auto vabsq_f32(float32x4_t x) { return (float32x4_t)((uint32x4_t)x & 0x7fffffffu); }
inline auto vmaxq_f32(float32x4_t x, float32x4_t y) { return x > y ? x : y; }
inline auto vminq_f32(float32x4_t x, float32x4_t y) { return x < y ? x : y; }
inline float vmaxvq_f32(float32x4_t x) { return std::fmax(std::fmax(x[0], x[1]), std::fmax(x[2], x[3])); }
inline float vaddvq_f32(float32x4_t x) { return (x[0] + x[1]) + (x[2] + x[3]); }
inline float vgetq_lane_f32(float32x4_t v, int i) { return v[i]; }
inline auto vfmaq_f32(float32x4_t z, float32x4_t x, float32x4_t y) {
    for (int i = 0; i < 4; i++)
        z[i] = std::fma(x[i], y[i], z[i]);
    return z;
}
inline auto vfmaq_n_f32(float32x4_t z, float32x4_t x, float y) { return vfmaq_f32(z, x, vdupq_n_f32(y)); }
inline auto vfmsq_n_f32(float32x4_t z, float32x4_t x, float y) { return vfmaq_n_f32(z, x, -y); }
inline auto vfmaq_laneq_f32(float32x4_t z, float32x4_t x, float32x4_t y, int i) {
    return vfmaq_n_f32(z, x, y[i]);
}
inline auto vrndnq_f32(float32x4_t x) {
    for (int i = 0; i < 4; i++)
        x[i] = std::nearbyint(x[i]);
    return x;
}
inline auto vcvtnq_s32_f32(float32x4_t x) { return __builtin_convertvector(vrndnq_f32(x), int32x4_t); }
inline auto vcvtq_f32_s32(int32x4_t x) { return __builtin_convertvector(x, float32x4_t); }
inline auto vcvtq_n_f32_s32(int32x4_t x, int n) { return vcvtq_f32_s32(x) * std::ldexp(1.f, -n); }
inline auto vshlq_n_s8(int8x16_t x, int n) { return (int8x16_t)((uint8x16_t)x << n); }
inline auto vshlq_n_s16(int16x8_t x, int n) { return (int16x8_t)((uint16x8_t)x << n); }
inline auto vshlq_n_s32(int32x4_t x, int n) { return (int32x4_t)((uint32x4_t)x << n); }
inline auto vshll_n_u16(uint16x4_t x, int n) { return __builtin_convertvector(x, uint32x4_t) << n; }
inline auto vrshrq_n_s16(int16x8_t x, int n) {
    for (int i = 0; i < 8; i++)
        x[i] = (int(x[i]) + (1 << (n - 1))) >> n;
    return x;
}
inline auto vmovn_s16(int16x8_t x) { return __builtin_convertvector(x, int8x8_t); }
inline auto vmovn_s32(int32x4_t x) { return __builtin_convertvector(x, int16x4_t); }
inline auto vmovn_u32(uint32x4_t x) { return __builtin_convertvector(x, uint16x4_t); }
inline auto vcombine_s16(int16x4_t a, int16x4_t b) {
    return __builtin_shufflevector(a, b, 0, 1, 2, 3, 4, 5, 6, 7);
}
inline auto vcombine_s8(int8x8_t a, int8x8_t b) {
    return __builtin_shufflevector(a, b, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
}
inline auto vget_low_u16(uint16x8_t x) { return __builtin_shufflevector(x, x, 0, 1, 2, 3); }
inline auto vget_high_u16(uint16x8_t x) { return __builtin_shufflevector(x, x, 4, 5, 6, 7); }
inline auto vreinterpretq_f32_u32(uint32x4_t x) { return (float32x4_t)x; }
inline auto vreinterpretq_f32_s32(int32x4_t x) { return (float32x4_t)x; }
inline auto vreinterpretq_s32_s8(int8x16_t x) { return (int32x4_t)x; }
inline auto vreinterpretq_s8_s16(int16x8_t x) { return (int8x16_t)x; }
inline auto vreinterpretq_s16_s8(int8x16_t x) { return (int16x8_t)x; }
inline auto vreinterpretq_s8_s64(int64x2_t x) { return (int8x16_t)x; }
inline auto vreinterpretq_s64_s32(int32x4_t x) { return (int64x2_t)x; }
inline uint64_t vreinterpret_u64_u16(uint16x4_t x) { return load_vec<uint64_t>(&x); }
inline uint64_t vget_lane_u64(uint64_t x, int) { return x; }
inline int32x4_t vpaddq_s32(int32x4_t a, int32x4_t b) {
    return int32x4_t{a[0] + a[1], a[2] + a[3], b[0] + b[1], b[2] + b[3]};
}
inline auto vzip1q_s8(int8x16_t a, int8x16_t b) {
    return __builtin_shufflevector(a, b, 0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
}
inline auto vzip2q_s8(int8x16_t a, int8x16_t b) {
    return __builtin_shufflevector(a, b, 8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29, 14, 30, 15, 31);
}
inline auto vzip1q_s16(int16x8_t a, int16x8_t b) {
    return __builtin_shufflevector(a, b, 0, 8, 1, 9, 2, 10, 3, 11);
}
inline auto vzip2q_s16(int16x8_t a, int16x8_t b) {
    return __builtin_shufflevector(a, b, 4, 12, 5, 13, 6, 14, 7, 15);
}
inline auto vzip1q_s32(int32x4_t a, int32x4_t b) { return __builtin_shufflevector(a, b, 0, 4, 1, 5); }
inline auto vzip2q_s32(int32x4_t a, int32x4_t b) { return __builtin_shufflevector(a, b, 2, 6, 3, 7); }
inline auto vzip1q_s64(int64x2_t a, int64x2_t b) { return __builtin_shufflevector(a, b, 0, 2); }
inline auto vzip2q_s64(int64x2_t a, int64x2_t b) { return __builtin_shufflevector(a, b, 1, 3); }
using Half4 = _Float16 __attribute__((vector_size(8)));
inline auto vreinterpret_f16_u16(uint16x4_t x) { return (Half4)x; }
inline auto vcvt_f32_f16(Half4 x) { return __builtin_convertvector(x, float32x4_t); }
inline auto vreinterpretq_s8_s32(int32x4_t x) { return (int8x16_t)x; }
