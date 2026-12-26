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

float dot_filtered(const float * restrict a, const float * restrict b, int64_t n, float thresh) {
    const float *pa = (const float *)__builtin_assume_aligned(a, 64);
    const float *pb = (const float *)__builtin_assume_aligned(b, 64);

    __m256 vthresh = _mm256_set1_ps(thresh);
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    __m256 acc2 = _mm256_setzero_ps();
    __m256 acc3 = _mm256_setzero_ps();

    for (int64_t i = 0; i < n; i += 32) {
        __m256 a0 = _mm256_load_ps(pa + i);
        __m256 a1 = _mm256_load_ps(pa + i + 8);
        __m256 a2 = _mm256_load_ps(pa + i + 16);
        __m256 a3 = _mm256_load_ps(pa + i + 24);

        __m256 b0 = _mm256_load_ps(pb + i);
        __m256 b1 = _mm256_load_ps(pb + i + 8);
        __m256 b2 = _mm256_load_ps(pb + i + 16);
        __m256 b3 = _mm256_load_ps(pb + i + 24);

        __m256 m0 = _mm256_cmp_ps(a0, vthresh, _CMP_GT_OQ);
        __m256 m1 = _mm256_cmp_ps(a1, vthresh, _CMP_GT_OQ);
        __m256 m2 = _mm256_cmp_ps(a2, vthresh, _CMP_GT_OQ);
        __m256 m3 = _mm256_cmp_ps(a3, vthresh, _CMP_GT_OQ);

        acc0 = _mm256_fmadd_ps(_mm256_and_ps(a0, m0), b0, acc0);
        acc1 = _mm256_fmadd_ps(_mm256_and_ps(a1, m1), b1, acc1);
        acc2 = _mm256_fmadd_ps(_mm256_and_ps(a2, m2), b2, acc2);
        acc3 = _mm256_fmadd_ps(_mm256_and_ps(a3, m3), b3, acc3);
    }

    __m256 sum01 = _mm256_add_ps(acc0, acc1);
    __m256 sum23 = _mm256_add_ps(acc2, acc3);
    return hsum256_ps(_mm256_add_ps(sum01, sum23));
}
