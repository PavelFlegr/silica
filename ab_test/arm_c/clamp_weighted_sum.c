#include <stdint.h>
#include <immintrin.h>

static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 sum = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(sum);
    sum = _mm_add_ps(sum, shuf);
    shuf = _mm_movehl_ps(shuf, sum);
    sum = _mm_add_ss(sum, shuf);
    return _mm_cvtss_f32(sum);
}

#define CLAMP_STEP(acc, off) do { \
    __m256 p = _mm256_mul_ps(_mm256_load_ps(pa + (off)), _mm256_load_ps(pb + (off))); \
    acc = _mm256_add_ps(acc, _mm256_min_ps(_mm256_max_ps(p, vlo), vhi)); \
} while (0)

float clamp_weighted_sum(const float * restrict a, const float * restrict b, int64_t n, float lo, float hi) {
    const float *pa = (const float *)__builtin_assume_aligned(a, 64);
    const float *pb = (const float *)__builtin_assume_aligned(b, 64);
    const float *end64 = pa + (n & ~63LL);
    const float *end = pa + n;

    __m256 vlo = _mm256_set1_ps(lo);
    __m256 vhi = _mm256_set1_ps(hi);
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();
    __m256 acc4 = _mm256_setzero_ps();
    __m256 acc5 = _mm256_setzero_ps();
    __m256 acc6 = _mm256_setzero_ps();
    __m256 acc7 = _mm256_setzero_ps();

    for (; pa < end64; pa += 64, pb += 64) {
        CLAMP_STEP(acc0, 0);
        CLAMP_STEP(acc1, 8);
        CLAMP_STEP(acc2, 16);
        CLAMP_STEP(acc3, 24);
        CLAMP_STEP(acc4, 32);
        CLAMP_STEP(acc5, 40);
        CLAMP_STEP(acc6, 48);
        CLAMP_STEP(acc7, 56);
    }

    if (pa < end) {
        CLAMP_STEP(acc0, 0);
        CLAMP_STEP(acc1, 8);
        CLAMP_STEP(acc2, 16);
        CLAMP_STEP(acc3, 24);
    }

    __m256 s0 = _mm256_add_ps(_mm256_add_ps(acc0, acc4), _mm256_add_ps(acc1, acc5));
    __m256 s1 = _mm256_add_ps(_mm256_add_ps(acc2, acc6), _mm256_add_ps(acc3, acc7));
    return hsum256_ps(_mm256_add_ps(s0, s1));
}
