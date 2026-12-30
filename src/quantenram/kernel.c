/* Matrix times vector for rounded weights: the only part of the runner that has to be fast.
 *
 * Experts: 4 bits per number, and for every 32 neighbours one lowest value and one step (5 bits in total).
 * Everything else: 8 bits per number and one step per 32 neighbours (9 bits in total).
 * All widths have to be multiples of 256. Built on first use, see run.py.
 */
#include <math.h>
#include <stdint.h>
#include <string.h>
#ifdef __AVX2__
#include <immintrin.h>
#endif

#define G 32

/* the incoming vector in 8 bits, one step and one sum per 32 numbers */
static void to_steps(const float *x, int n, int8_t *q, float *step, float *sum) {
    for (int g = 0; g < n / G; g++) {
        float big = 0;
        for (int i = 0; i < G; i++) big = fmaxf(big, fabsf(x[g * G + i]));
        float s = big / 127.0f, inv = s > 0 ? 1.0f / s : 0.0f;
        int total = 0;
        for (int i = 0; i < G; i++) {
            int v = (int)lrintf(x[g * G + i] * inv);
            q[g * G + i] = (int8_t)v;
            total += v;
        }
        step[g] = s;
        sum[g] = s * (float)total;
    }
}

#ifdef __AVX2__
/* unsigned times signed bytes, added up in groups of four */
static inline __m256i dot4(__m256i u, __m256i s) {
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
    return _mm256_dpbusd_epi32(_mm256_setzero_si256(), u, s);
#else
    return _mm256_madd_epi16(_mm256_maddubs_epi16(u, s), _mm256_set1_epi16(1));
#endif
}
/* eight vectors in, their eight sums out */
static inline __m256 sums(const __m256i *d) {
    __m256i a = _mm256_hadd_epi32(_mm256_hadd_epi32(d[0], d[1]), _mm256_hadd_epi32(d[2], d[3]));
    __m256i b = _mm256_hadd_epi32(_mm256_hadd_epi32(d[4], d[5]), _mm256_hadd_epi32(d[6], d[7]));
    return _mm256_cvtepi32_ps(_mm256_add_epi32(_mm256_permute2x128_si256(a, b, 0x20), _mm256_permute2x128_si256(a, b, 0x31)));
}
static inline float total(__m256 v) {
    __m128 a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    a = _mm_add_ps(a, _mm_movehl_ps(a, a));
    return _mm_cvtss_f32(_mm_add_ss(a, _mm_shuffle_ps(a, a, 1)));
}
#define HALF(p) _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(p)))
#else
static inline float half(uint16_t h) {
    int e = (h >> 10) & 31, m = h & 1023;
    float v = e ? ldexpf(1.0f + m / 1024.0f, e - 15) : ldexpf(m / 1024.0f, -14);
    return h >> 15 ? -v : v;
}
#endif

/* layout of a 4-bit matrix: steps (half floats), lowest values (half floats), numbers */
static size_t size4(int rows, int cols) { return (size_t)rows * cols / G * 4 + (size_t)rows * cols / 2; }

static void mul4(const uint8_t *m, int rows, int cols, const int8_t *x, const float *xs, const float *xt, float *y) {
    const int n = cols / G;
    const uint16_t *step = (const uint16_t *)m, *low = step + (size_t)rows * n;
    const uint8_t *num = (const uint8_t *)(low + (size_t)rows * n);
    for (int r = 0; r < rows; r++) {
        const uint16_t *st = step + (size_t)r * n, *lo = low + (size_t)r * n;
        const uint8_t *b = num + (size_t)r * cols / 2;
#ifdef __AVX2__
        const __m256i mask = _mm256_set1_epi8(15);
        __m256 acc = _mm256_setzero_ps();
        for (int g = 0; g < n; g += 8) {
            __m256i d[8];
            for (int j = 0; j < 8; j++) {
                __m128i raw = _mm_loadu_si128((const __m128i *)(b + (g + j) * 16));
                __m256i w = _mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(raw, 4), raw), mask);
                d[j] = dot4(w, _mm256_loadu_si256((const __m256i *)(x + (g + j) * G)));
            }
            acc = _mm256_fmadd_ps(sums(d), _mm256_mul_ps(HALF(st + g), _mm256_loadu_ps(xs + g)), acc);
            acc = _mm256_fmadd_ps(HALF(lo + g), _mm256_loadu_ps(xt + g), acc);
        }
        y[r] = total(acc);
#else
        float acc = 0;
        for (int g = 0; g < n; g++) {
            int d = 0;
            for (int i = 0; i < 16; i++) d += (b[g * 16 + i] & 15) * x[g * G + i] + (b[g * 16 + i] >> 4) * x[g * G + 16 + i];
            acc += (float)d * half(st[g]) * xs[g] + half(lo[g]) * xt[g];
        }
        y[r] = acc;
#endif
    }
}

/* y = W x for an 8-bit matrix, all cores together */
void mul8(const int8_t *w, const float *step, int rows, int cols, const float *in, float *y) {
    const int n = cols / G;
    int8_t x[cols];
    float xs[n], xt[n];
    to_steps(in, cols, x, xs, xt);
#pragma omp parallel for schedule(static)
    for (int r = 0; r < rows; r++) {
        const int8_t *a = w + (size_t)r * cols;
        const float *st = step + (size_t)r * n;
#ifdef __AVX2__
        __m256 acc = _mm256_setzero_ps();
        for (int g = 0; g < n; g += 8) {
            __m256i d[8];
            for (int j = 0; j < 8; j++) {
                __m256i v = _mm256_loadu_si256((const __m256i *)(a + (g + j) * G));
                d[j] = dot4(_mm256_abs_epi8(v), _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)(x + (g + j) * G)), v));
            }
            acc = _mm256_fmadd_ps(sums(d), _mm256_mul_ps(_mm256_loadu_ps(st + g), _mm256_loadu_ps(xs + g)), acc);
        }
        y[r] = total(acc);
#else
        float acc = 0;
        for (int g = 0; g < n; g++) {
            int d = 0;
            for (int i = 0; i < G; i++) d += a[g * G + i] * x[g * G + i];
            acc += (float)d * st[g] * xs[g];
        }
        y[r] = acc;
#endif
    }
}

/* out = sum over k experts of share * down(silu(gate x) * (up x)), one expert per core */
void experts(const uint8_t **block, const float *share, int k, const float *in, int hidden, int width, float *out) {
    int8_t x[hidden];
    float xs[hidden / G], xt[hidden / G];
    const size_t a = size4(width, hidden);
    to_steps(in, hidden, x, xs, xt);
    memset(out, 0, sizeof(float) * hidden);
#pragma omp parallel
    {
        float g[width], u[width], y[hidden], mine[hidden], hs[width / G], ht[width / G];
        int8_t h[width];
        memset(mine, 0, sizeof mine);
#pragma omp for schedule(dynamic, 1) nowait
        for (int e = 0; e < k; e++) {
            mul4(block[e], width, hidden, x, xs, xt, g);
            mul4(block[e] + a, width, hidden, x, xs, xt, u);
            for (int i = 0; i < width; i++) g[i] = g[i] / (1.0f + expf(-g[i])) * u[i];
            to_steps(g, width, h, hs, ht);
            mul4(block[e] + 2 * a, hidden, width, h, hs, ht, y);
            for (int i = 0; i < hidden; i++) mine[i] += share[e] * y[i];
        }
#pragma omp critical
        for (int i = 0; i < hidden; i++) out[i] += mine[i];
    }
}
