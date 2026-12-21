// Fast fused AVX2/F16C Q4_K x Q8_K batched CPU matmul with persistent thread pool.
// Reads raw GGUF Q4_K bytes zero-copy from mmap (no weight repacking) and amortizes every
// 144-byte Q4_K superblock across M tokens simultaneously (critical for DFlash 2 verify M=1..16).
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <pthread.h>
#include <unistd.h>
#include <immintrin.h>

typedef struct {
    float   d;
    int8_t  qs[256];
    int16_t bsums[16]; // sum of each 16-elem chunk
} Q8K_Block;

static inline float f16_to_f32(uint16_t h) {
    return _cvtsh_ss(h);
}

static void quantize_row_q8k(const float *x, Q8K_Block *y, uint32_t K) {
    uint32_t nb = K >> 8;
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    for (uint32_t b = 0; b < nb; b++) {
        const float *xb = x + (size_t)b * 256;
        __m256 vmax = _mm256_setzero_ps();
        for (int i = 0; i < 256; i += 8) {
            __m256 v = _mm256_andnot_ps(sign_mask, _mm256_loadu_ps(xb + i));
            vmax = _mm256_max_ps(vmax, v);
        }
        __m128 hi = _mm256_extractf128_ps(vmax, 1);
        __m128 lo = _mm256_castps256_ps128(vmax);
        __m128 m4 = _mm_max_ps(lo, hi);
        m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        m4 = _mm_max_ss(m4, _mm_shuffle_ps(m4, m4, 1));
        float amax = _mm_cvtss_f32(m4);
        float d = amax * (1.0f / 127.0f);
        float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        y[b].d = d;
        __m256 vid = _mm256_set1_ps(id);
        int8_t *qs = y[b].qs;
        int16_t *bsums = y[b].bsums;
        for (int c = 0; c < 16; c++) {
            __m256 f0 = _mm256_mul_ps(_mm256_loadu_ps(xb + c * 16), vid);
            __m256 f1 = _mm256_mul_ps(_mm256_loadu_ps(xb + c * 16 + 8), vid);
            __m256i i0 = _mm256_cvtps_epi32(f0);
            __m256i i1 = _mm256_cvtps_epi32(f1);
            // pack 16 int32 -> 16 int16 -> 16 int8
            __m128i lo0 = _mm256_castsi256_si128(i0);
            __m128i hi0 = _mm256_extracti128_si256(i0, 1);
            __m128i lo1 = _mm256_castsi256_si128(i1);
            __m128i hi1 = _mm256_extracti128_si256(i1, 1);
            __m128i s0 = _mm_packs_epi32(lo0, hi0);
            __m128i s1 = _mm_packs_epi32(lo1, hi1);
            __m128i b16 = _mm_packs_epi16(s0, s1);
            _mm_storeu_si128((__m128i *)(qs + c * 16), b16);
            // sum of 16 int8s via s0 + s1
            __m128i sum8 = _mm_add_epi16(s0, s1);
            sum8 = _mm_add_epi16(sum8, _mm_srli_si128(sum8, 8));
            sum8 = _mm_add_epi16(sum8, _mm_srli_si128(sum8, 4));
            sum8 = _mm_add_epi16(sum8, _mm_srli_si128(sum8, 2));
            bsums[c] = (int16_t)_mm_extract_epi16(sum8, 0);
        }
    }
}

static inline int32_t hsum_epi32_avx2(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_srli_si128(s, 8));
    s = _mm_add_epi32(s, _mm_srli_si128(s, 4));
    return _mm_cvtsi128_si32(s);
}

// Compute dot(W_q4k_row, X_q8k[t0..t0+nt-1]) for 1..16 tokens simultaneously in AVX2.
// Reads each 144-byte Q4_K superblock ONCE across all nt tokens (huge win for DFlash 2 M=16 verify).
static inline void q4k_q8k_row_batch(
    const uint8_t *row,
    const Q8K_Block *xq_base,
    uint32_t nb,
    uint32_t nt,
    float *out // out[0..nt-1]
) {
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    float acc[16];
    for (uint32_t t = 0; t < nt; t++) acc[t] = 0.0f;

    for (uint32_t b = 0; b < nb; b++) {
        if (b + 2 < nb) _mm_prefetch((const char *)(row + (size_t)(b + 2) * 144), _MM_HINT_T0);
        const uint8_t *p = row + (size_t)b * 144;
        uint16_t dh, dmh;
        memcpy(&dh, p, 2);
        memcpy(&dmh, p + 2, 2);
        float d = f16_to_f32(dh);
        float dmin = f16_to_f32(dmh);
        const uint8_t *scb = p + 4;
        const uint8_t *qs = p + 16;

        // Decode 8 scales and 8 mins once per superblock (amortized across all nt tokens)
        int32_t sc[8], mn[8];
        for (int sb = 0; sb < 4; sb++) {
            sc[sb] = scb[sb] & 63;
            mn[sb] = scb[sb + 4] & 63;
        }
        for (int sb = 4; sb < 8; sb++) {
            sc[sb] = (scb[sb + 4] & 15) | ((scb[sb - 4] >> 6) << 4);
            mn[sb] = (scb[sb + 4] >> 4) | ((scb[sb] >> 6) << 4);
        }

        // Unpack all 4 pairs of 32-byte nibbles and 16-bit scale vectors once
        __m256i qlo[4], qhi[4], vsc_lo[4], vsc_hi[4];
        for (int j = 0; j < 4; j++) {
            __m256i qb = _mm256_loadu_si256((const __m256i *)(qs + j * 32));
            qlo[j] = _mm256_and_si256(qb, m4);
            qhi[j] = _mm256_and_si256(_mm256_srli_epi16(qb, 4), m4);
            vsc_lo[j] = _mm256_set1_epi16((int16_t)sc[j * 2]);
            vsc_hi[j] = _mm256_set1_epi16((int16_t)sc[j * 2 + 1]);
        }

        // Pack 8 mins into __m128i for fast bsum dot product
        const int32_t m0 = mn[0], m1 = mn[1], m2 = mn[2], m3 = mn[3];
        const int32_t m4_ = mn[4], m5 = mn[5], m6 = mn[6], m7 = mn[7];

        for (uint32_t t = 0; t < nt; t++) {
            const Q8K_Block *xb = xq_base + (size_t)t * nb + b;
            const int8_t *xqs = xb->qs;
            const int16_t *bs = xb->bsums;
            __m256i sumi0 = _mm256_setzero_si256();
            __m256i sumi1 = _mm256_setzero_si256();

            for (int j = 0; j < 4; j++) {
                __m256i x0 = _mm256_loadu_si256((const __m256i *)(xqs + j * 64));
                __m256i x1 = _mm256_loadu_si256((const __m256i *)(xqs + j * 64 + 32));

                // p0, p1 in [-3810, 3810]; vsc in [0, 63]; madd_epi16 sums pairs -> exact i32 in 1 instruction!
                __m256i p0 = _mm256_maddubs_epi16(qlo[j], x0);
                __m256i p1 = _mm256_maddubs_epi16(qhi[j], x1);
                sumi0 = _mm256_add_epi32(sumi0, _mm256_madd_epi16(p0, vsc_lo[j]));
                sumi1 = _mm256_add_epi32(sumi1, _mm256_madd_epi16(p1, vsc_hi[j]));
            }
            int32_t sum_min =
                m0  * ((int32_t)bs[0]  + (int32_t)bs[1])  +
                m1  * ((int32_t)bs[2]  + (int32_t)bs[3])  +
                m2  * ((int32_t)bs[4]  + (int32_t)bs[5])  +
                m3  * ((int32_t)bs[6]  + (int32_t)bs[7])  +
                m4_ * ((int32_t)bs[8]  + (int32_t)bs[9])  +
                m5  * ((int32_t)bs[10] + (int32_t)bs[11]) +
                m6  * ((int32_t)bs[12] + (int32_t)bs[13]) +
                m7  * ((int32_t)bs[14] + (int32_t)bs[15]);
            float dx = xb->d;
            acc[t] += (d * (float)hsum_epi32_avx2(_mm256_add_epi32(sumi0, sumi1)) - dmin * (float)sum_min) * dx;
        }
    }
    for (uint32_t t = 0; t < nt; t++) out[t] = acc[t];
}

// Persistent thread pool (eliminates pthread_create/join overhead on 36*8=288 matmuls/step)
#define MAX_POOL_THREADS 32

typedef struct {
    const uint8_t   *W;
    const Q8K_Block *XQ;
    float           *Y;
    uint32_t         M, N, K, nb;
    size_t           rb;
    int              n_threads;
} MuseJob;

static pthread_t       g_threads[MAX_POOL_THREADS];
static int             g_pool_n = 0;
static pthread_mutex_t g_mtx = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t  g_cv_work = PTHREAD_COND_INITIALIZER;
static pthread_cond_t  g_cv_done = PTHREAD_COND_INITIALIZER;
static uint64_t        g_gen = 0;
static int             g_pending = 0;
static MuseJob         g_job;

static Q8K_Block      *g_xq_buf = NULL;
static size_t          g_xq_cap = 0;

static void muse_run_slice(int tid, const MuseJob *j) {
    uint32_t chunk = (j->N + (uint32_t)j->n_threads - 1) / (uint32_t)j->n_threads;
    uint32_t n0 = (uint32_t)tid * chunk;
    if (n0 >= j->N) return;
    uint32_t n1 = n0 + chunk;
    if (n1 > j->N) n1 = j->N;

    float tmp[16];
    for (uint32_t n = n0; n < n1; n++) {
        const uint8_t *row = j->W + (size_t)n * j->rb;
        for (uint32_t t0 = 0; t0 < j->M; t0 += 16) {
            uint32_t nt = (j->M - t0 < 16) ? (j->M - t0) : 16;
            q4k_q8k_row_batch(row, j->XQ + (size_t)t0 * j->nb, j->nb, nt, tmp);
            for (uint32_t k = 0; k < nt; k++) {
                j->Y[(size_t)(t0 + k) * j->N + n] = tmp[k];
            }
        }
    }
}

static void *muse_pool_worker(void *arg) {
    int tid = (int)(intptr_t)arg;
    uint64_t my_gen = 0;
    for (;;) {
        pthread_mutex_lock(&g_mtx);
        while (g_gen == my_gen) pthread_cond_wait(&g_cv_work, &g_mtx);
        my_gen = g_gen;
        MuseJob job = g_job;
        pthread_mutex_unlock(&g_mtx);

        if (tid < job.n_threads) muse_run_slice(tid, &job);

        pthread_mutex_lock(&g_mtx);
        g_pending--;
        if (g_pending == 0) pthread_cond_signal(&g_cv_done);
        pthread_mutex_unlock(&g_mtx);
    }
    return NULL;
}

static void muse_pool_ensure(int n_threads) {
    if (n_threads <= g_pool_n) return;
    if (n_threads > MAX_POOL_THREADS) n_threads = MAX_POOL_THREADS;
    for (int t = (g_pool_n == 0 ? 1 : g_pool_n); t < n_threads; t++) {
        pthread_create(&g_threads[t], NULL, muse_pool_worker, (void *)(intptr_t)t);
    }
    g_pool_n = n_threads;
}

void muse_cpu_q4k_mm(
    uint32_t M, uint32_t N, uint32_t K,
    const uint8_t *W, const float *X, float *Y,
    int n_threads
) {
    if (n_threads <= 0) {
        long nc = sysconf(_SC_NPROCESSORS_ONLN);
        // M==1 is RAM-bandwidth bound (physical cores); M>=2 is compute-bound (use all logical CPUs!)
        n_threads = (M >= 2) ? (int)nc : ((nc > 2) ? (int)(nc / 2) : 1);
    }
    if (n_threads > MAX_POOL_THREADS) n_threads = MAX_POOL_THREADS;
    if ((uint32_t)n_threads > N) n_threads = (int)N;

    uint32_t nb = K >> 8;
    size_t need = (size_t)M * nb;
    if (need > g_xq_cap) {
        free(g_xq_buf);
        g_xq_buf = (Q8K_Block *)aligned_alloc(64, (need * sizeof(Q8K_Block) + 63) & ~63);
        g_xq_cap = need;
    }
    for (uint32_t t = 0; t < M; t++) {
        quantize_row_q8k(X + (size_t)t * K, g_xq_buf + (size_t)t * nb, K);
    }

    MuseJob job = {W, g_xq_buf, Y, M, N, K, nb, (size_t)nb * 144, n_threads};
    if (n_threads <= 1) {
        muse_run_slice(0, &job);
        return;
    }

    muse_pool_ensure(n_threads);
    pthread_mutex_lock(&g_mtx);
    g_job = job;
    g_pending = g_pool_n - 1;
    g_gen++;
    pthread_cond_broadcast(&g_cv_work);
    pthread_mutex_unlock(&g_mtx);

    muse_run_slice(0, &job);

    pthread_mutex_lock(&g_mtx);
    while (g_pending > 0) pthread_cond_wait(&g_cv_done, &g_mtx);
    pthread_mutex_unlock(&g_mtx);
}
