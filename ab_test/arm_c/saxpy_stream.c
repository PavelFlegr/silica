#include <stdint.h>
#include <immintrin.h>

void saxpy_stream(const float * restrict a, const float * restrict b, float * restrict out, int64_t n, float alpha) {
    const float *pa = (const float *)__builtin_assume_aligned(a, 64);
    const float *pb = (const float *)__builtin_assume_aligned(b, 64);
    float *pout = (float *)__builtin_assume_aligned(out, 64);
    const float *end64 = pa + (n & ~63LL);
    const float *end = pa + n;

    __m256 valpha = _mm256_set1_ps(alpha);

    for (; pa < end64; pa += 64, pb += 64, pout += 64) {
        __m256 r0 = _mm256_fmadd_ps(valpha, _mm256_load_ps(pa),      _mm256_load_ps(pb));
        __m256 r1 = _mm256_fmadd_ps(valpha, _mm256_load_ps(pa + 8),  _mm256_load_ps(pb + 8));
        __m256 r2 = _mm256_fmadd_ps(valpha, _mm256_load_ps(pa + 16), _mm256_load_ps(pb + 16));
        __m256 r3 = _mm256_fmadd_ps(valpha, _mm256_load_ps(pa + 24), _mm256_load_ps(pb + 24));
        __m256 r4 = _mm256_fmadd_ps(valpha, _mm256_load_ps(pa + 32), _mm256_load_ps(pb + 32));
        __m256 r5 = _mm256_fmadd_ps(valpha, _mm256_load_ps(pa + 40), _mm256_load_ps(pb + 40));
        __m256 r6 = _mm256_fmadd_ps(valpha, _mm256_load_ps(pa + 48), _mm256_load_ps(pb + 48));
        __m256 r7 = _mm256_fmadd_ps(valpha, _mm256_load_ps(pa + 56), _mm256_load_ps(pb + 56));

        _mm256_stream_ps(pout,      r0);
        _mm256_stream_ps(pout + 8,  r1);
        _mm256_stream_ps(pout + 16, r2);
        _mm256_stream_ps(pout + 24, r3);
        _mm256_stream_ps(pout + 32, r4);
        _mm256_stream_ps(pout + 40, r5);
        _mm256_stream_ps(pout + 48, r6);
        _mm256_stream_ps(pout + 56, r7);
    }

    if (pa < end) {
        __m256 r0 = _mm256_fmadd_ps(valpha, _mm256_load_ps(pa),      _mm256_load_ps(pb));
        __m256 r1 = _mm256_fmadd_ps(valpha, _mm256_load_ps(pa + 8),  _mm256_load_ps(pb + 8));
        __m256 r2 = _mm256_fmadd_ps(valpha, _mm256_load_ps(pa + 16), _mm256_load_ps(pb + 16));
        __m256 r3 = _mm256_fmadd_ps(valpha, _mm256_load_ps(pa + 24), _mm256_load_ps(pb + 24));
        _mm256_stream_ps(pout,      r0);
        _mm256_stream_ps(pout + 8,  r1);
        _mm256_stream_ps(pout + 16, r2);
        _mm256_stream_ps(pout + 24, r3);
    }
    _mm_sfence();
}
