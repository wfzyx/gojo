// CPU side of gojo's Hy4.1-flash (GGUF arch hy_v4_flash) backend.
//
//   1. hy_dequant_row / hy_row_bytes : exact ggml dequantisation of every GGUF type the model mixes
//      (F32 F16 BF16 Q4_0 Q4_1 Q5_0 Q5_1 Q8_0 Q2_K Q3_K Q4_K Q5_K Q6_K IQ2_XXS IQ2_XS IQ2_S IQ3_XXS IQ3_S IQ4_NL IQ4_XS).
//   2. hy_cpu_moe                    : routed latent experts computed in host RAM, straight from the mmap'd GGUF
//      (K = expert_latent_length, F = expert_feed_forward_length). Tokens are grouped by expert, so every selected
//      expert is read from RAM once per ubatch however many tokens picked it.
//        h = min(silu(gate x), lim) * clamp(up x, -lim, lim)        (lim <= 1e-6: plain SwiGLU)
//        y[t] += w * down h
//   3. hy_cpu_engram                 : Engram / PLE row gather. `per_layer_token_embd.weight` (35 GB) stays mmap'd on
//      NVMe; only the 16 rows a token hashes to are faulted in (madvise WILLNEED first, then parallel dequant).
//
// All work runs on a small persistent pthread pool; the calling thread is worker 0.
#define _GNU_SOURCE
#include <immintrin.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#include "hy_v4_flash_iq_tables.h" // ggml iq2xxs / iq2xs / iq2s / iq3xxs / iq3s grids + ksigns (verbatim ggml data)

enum {
    HY_F32 = 0, HY_F16 = 1, HY_Q4_0 = 2, HY_Q4_1 = 3, HY_Q5_0 = 6, HY_Q5_1 = 7, HY_Q8_0 = 8, HY_Q2_K = 10, HY_Q3_K = 11,
    HY_Q4_K = 12, HY_Q5_K = 13, HY_Q6_K = 14, HY_IQ2_XXS = 16, HY_IQ2_XS = 17, HY_IQ3_XXS = 18, HY_IQ4_NL = 20,
    HY_IQ3_S = 21, HY_IQ2_S = 22, HY_IQ4_XS = 23, HY_BF16 = 30,
};

static const int8_t hy_kvalues_iq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

static inline float hy_h2f(const uint8_t *p) {
    uint16_t h;
    memcpy(&h, p, 2);
    return _cvtsh_ss(h);
}

static inline float hy_sgn(uint32_t signs, int j) { return (signs >> j) & 1u ? -1.0f : 1.0f; }
static inline uint8_t hy_gb(const uint32_t *grid32, int idx, int j) { return (uint8_t)(grid32[idx] >> (8 * j)); }

// elements / bytes of one quantisation block
static int hy_blk_elems(uint32_t t) {
    switch (t) {
    case HY_F32: case HY_F16: case HY_BF16: return 1;
    case HY_Q4_0: case HY_Q4_1: case HY_Q5_0: case HY_Q5_1: case HY_Q8_0: case HY_IQ4_NL: return 32;
    default: return 256;
    }
}
static int hy_blk_bytes(uint32_t t) {
    switch (t) {
    case HY_F32: return 4;
    case HY_F16: case HY_BF16: return 2;
    case HY_Q4_0: case HY_IQ4_NL: return 18;
    case HY_Q4_1: return 20;
    case HY_Q5_0: return 22;
    case HY_Q5_1: return 24;
    case HY_Q8_0: return 34;
    case HY_Q2_K: return 84;
    case HY_Q3_K: case HY_IQ3_S: return 110;
    case HY_Q4_K: return 144;
    case HY_Q5_K: return 176;
    case HY_Q6_K: return 210;
    case HY_IQ2_XXS: return 66;
    case HY_IQ2_XS: return 74;
    case HY_IQ2_S: return 82;
    case HY_IQ3_XXS: return 98;
    case HY_IQ4_XS: return 136;
    default: return 0;
    }
}

// 1 when hy_dequant_row handles the type
int hy_type_supported(uint32_t t) { return hy_blk_bytes(t) != 0; }

// bytes of a row of n elements (n must be a multiple of the block size)
size_t hy_row_bytes(uint32_t t, int64_t n) { return (size_t)(n / hy_blk_elems(t)) * (size_t)hy_blk_bytes(t); }

static void hy_scale_min_k4(int j, const uint8_t *q, uint8_t *d, uint8_t *m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

// one 256-element super-block of a k-quant / iq type
static void hy_deq256(uint32_t t, const uint8_t *s, float *y) {
    switch (t) {
    case HY_Q2_K: { // scales[16], qs[64], d, dmin
        const float d = hy_h2f(s + 80), dmin = hy_h2f(s + 82);
        for (int n = 0; n < 2; n++)
            for (int jq = 0; jq < 4; jq++)
                for (int l = 0; l < 32; l++) {
                    const int sc = s[8 * n + 2 * jq + (l >> 4)];
                    y[128 * n + 32 * jq + l] = d * (sc & 15) * ((s[16 + 32 * n + l] >> (2 * jq)) & 3) - dmin * (sc >> 4);
                }
        break;
    }
    case HY_Q3_K: { // hmask[32], qs[64], scales[12], d
        const float d = hy_h2f(s + 108);
        for (int n = 0; n < 2; n++)
            for (int jq = 0; jq < 4; jq++)
                for (int l = 0; l < 32; l++) {
                    const int is = 8 * n + 2 * jq + (l >> 4), grp = is >> 2, i4 = is & 3;
                    const int lo = grp >= 2 ? s[96 + (grp & 1) * 4 + i4] >> 4 : s[96 + (grp & 1) * 4 + i4] & 15;
                    const int sc = (lo | (((s[104 + i4] >> (2 * grp)) & 3) << 4)) - 32;
                    const int q = ((s[32 + 32 * n + l] >> (2 * jq)) & 3) - (((s[l] >> (4 * n + jq)) & 1) ? 0 : 4);
                    y[128 * n + 32 * jq + l] = d * sc * q;
                }
        break;
    }
    case HY_Q4_K: { // d, dmin, scales[12], qs[128]
        const float d = hy_h2f(s), mn = hy_h2f(s + 2);
        const uint8_t *q = s + 16;
        int is = 0;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc, m;
            hy_scale_min_k4(is + 0, s + 4, &sc, &m);
            const float d1 = d * sc, m1 = mn * m;
            hy_scale_min_k4(is + 1, s + 4, &sc, &m);
            const float d2 = d * sc, m2 = mn * m;
            for (int l = 0; l < 32; l++) y[j + l] = d1 * (q[l] & 0xF) - m1;
            for (int l = 0; l < 32; l++) y[j + 32 + l] = d2 * (q[l] >> 4) - m2;
            q += 32;
            is += 2;
        }
        break;
    }
    case HY_Q5_K: { // d, dmin, scales[12], qh[32], qs[128]
        const float d = hy_h2f(s), mn = hy_h2f(s + 2);
        const uint8_t *qh = s + 16, *ql = s + 48;
        int is = 0;
        uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < 256; j += 64) {
            uint8_t sc, m;
            hy_scale_min_k4(is + 0, s + 4, &sc, &m);
            const float d1 = d * sc, m1 = mn * m;
            hy_scale_min_k4(is + 1, s + 4, &sc, &m);
            const float d2 = d * sc, m2 = mn * m;
            for (int l = 0; l < 32; l++) y[j + l] = d1 * ((ql[l] & 0xF) + (qh[l] & u1 ? 16 : 0)) - m1;
            for (int l = 0; l < 32; l++) y[j + 32 + l] = d2 * ((ql[l] >> 4) + (qh[l] & u2 ? 16 : 0)) - m2;
            ql += 32;
            is += 2;
            u1 <<= 2;
            u2 <<= 2;
        }
        break;
    }
    case HY_Q6_K: { // ql[128], qh[64], scales[16] (i8), d
        const float d = hy_h2f(s + 208);
        const uint8_t *ql = s, *qh = s + 128;
        const int8_t *sc = (const int8_t *)(s + 192);
        for (int n = 0; n < 256; n += 128) {
            for (int l = 0; l < 32; l++) {
                const int is = l / 16;
                const int q1 = (int8_t)((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                const int q2 = (int8_t)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                const int q3 = (int8_t)((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                const int q4 = (int8_t)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                y[l + 0] = d * sc[is + 0] * q1;
                y[l + 32] = d * sc[is + 2] * q2;
                y[l + 64] = d * sc[is + 4] * q3;
                y[l + 96] = d * sc[is + 6] * q4;
            }
            y += 128;
            ql += 64;
            qh += 32;
            sc += 8;
        }
        break;
    }
    case HY_IQ4_XS: { // d, scales_h (u16), scales_l[4], qs[128]
        const float d = hy_h2f(s);
        uint16_t sh;
        memcpy(&sh, s + 2, 2);
        const uint8_t *sl = s + 4, *qs = s + 8;
        for (int ib = 0; ib < 8; ib++) {
            const int ls = ((sl[ib / 2] >> (4 * (ib % 2))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4);
            const float dl = d * (ls - 32);
            for (int j = 0; j < 16; j++) {
                y[j] = dl * hy_kvalues_iq4nl[qs[j] & 0xF];
                y[j + 16] = dl * hy_kvalues_iq4nl[qs[j] >> 4];
            }
            y += 32;
            qs += 16;
        }
        break;
    }
    case HY_IQ2_XXS: { // d, then per 32 elements two u32: 4 grid indices | 4 x 7-bit signs + 4-bit scale
        const float d = hy_h2f(s);
        for (int ib = 0; ib < 8; ib++) {
            uint32_t a0, a1;
            memcpy(&a0, s + 2 + 8 * ib, 4);
            memcpy(&a1, s + 6 + 8 * ib, 4);
            const float db = d * (0.5f + (a1 >> 28)) * 0.25f;
            for (int l = 0; l < 4; l++) {
                const int gi = (a0 >> (8 * l)) & 255;
                const uint32_t sg = hy_ksigns_iq2xs[(a1 >> (7 * l)) & 127];
                for (int j = 0; j < 8; j++) y[32 * ib + 8 * l + j] = db * hy_gb(hy_iq2xxs_grid, 2 * gi + (j >> 2), j & 3) * hy_sgn(sg, j);
            }
        }
        break;
    }
    case HY_IQ2_XS: { // d, u16 qs[32] (9-bit grid index | 7-bit signs), scales[8]
        const float d = hy_h2f(s);
        for (int ib = 0; ib < 8; ib++)
            for (int l = 0; l < 4; l++) {
                uint16_t q;
                memcpy(&q, s + 2 + 2 * (4 * ib + l), 2);
                const float db = d * (0.5f + (l < 2 ? s[66 + ib] & 15 : s[66 + ib] >> 4)) * 0.25f;
                const uint32_t sg = hy_ksigns_iq2xs[q >> 9];
                for (int j = 0; j < 8; j++) y[32 * ib + 8 * l + j] = db * hy_gb(hy_iq2xs_grid, 2 * (q & 511) + (j >> 2), j & 3) * hy_sgn(sg, j);
            }
        break;
    }
    case HY_IQ2_S: { // d, qs[32], signs[32], qh[8], scales[8]
        const float d = hy_h2f(s);
        for (int ib = 0; ib < 8; ib++)
            for (int l = 0; l < 4; l++) {
                const float db = d * (0.5f + (l < 2 ? s[74 + ib] & 15 : s[74 + ib] >> 4)) * 0.25f;
                const int gi = s[2 + 4 * ib + l] | ((s[66 + ib] << (8 - 2 * l)) & 0x300);
                const uint32_t sg = s[34 + 4 * ib + l];
                for (int j = 0; j < 8; j++) y[32 * ib + 8 * l + j] = db * hy_gb(hy_iq2s_grid, 2 * gi + (j >> 2), j & 3) * hy_sgn(sg, j);
            }
        break;
    }
    case HY_IQ3_XXS: { // d, qs[64], u32 scales_and_signs[8]
        const float d = hy_h2f(s);
        for (int ib = 0; ib < 8; ib++) {
            uint32_t aux;
            memcpy(&aux, s + 66 + 4 * ib, 4);
            const float db = d * (0.5f + (aux >> 28)) * 0.5f;
            for (int l = 0; l < 4; l++) {
                const uint32_t sg = hy_ksigns_iq2xs[(aux >> (7 * l)) & 127];
                for (int j = 0; j < 8; j++) y[32 * ib + 8 * l + j] = db * hy_gb(hy_iq3xxs_grid, s[2 + 8 * ib + 2 * l + (j >> 2)], j & 3) * hy_sgn(sg, j);
            }
        }
        break;
    }
    default: { // HY_IQ3_S: d, qs[64], qh[8], signs[32], scales[4]
        const float d = hy_h2f(s);
        for (int ib = 0; ib < 8; ib++) {
            const int sc = ib & 1 ? s[106 + (ib >> 1)] >> 4 : s[106 + (ib >> 1)] & 15;
            const float db = d * (1 + 2 * sc);
            for (int l = 0; l < 4; l++) {
                const uint32_t sg = s[74 + 4 * ib + l];
                for (int j = 0; j < 8; j++) {
                    const int hf = j >> 2;
                    const int gi = s[2 + 8 * ib + 2 * l + hf] | ((s[66 + ib] << (8 - 2 * l - hf)) & 256);
                    y[32 * ib + 8 * l + j] = db * hy_gb(hy_iq3s_grid, gi, j & 3) * hy_sgn(sg, j);
                }
            }
        }
        break;
    }
    }
}

// one 32-element block of the small-block types
static void hy_deq32(uint32_t t, const uint8_t *s, float *y) {
    switch (t) {
    case HY_Q4_0: case HY_IQ4_NL: {
        const float d = hy_h2f(s);
        for (int j = 0; j < 16; j++) {
            const int lo = s[2 + j] & 0xF, hi = s[2 + j] >> 4;
            y[j] = t == HY_Q4_0 ? d * (lo - 8) : d * hy_kvalues_iq4nl[lo];
            y[16 + j] = t == HY_Q4_0 ? d * (hi - 8) : d * hy_kvalues_iq4nl[hi];
        }
        break;
    }
    case HY_Q4_1: {
        const float d = hy_h2f(s), m = hy_h2f(s + 2);
        for (int j = 0; j < 16; j++) {
            y[j] = (s[4 + j] & 0xF) * d + m;
            y[16 + j] = (s[4 + j] >> 4) * d + m;
        }
        break;
    }
    case HY_Q5_0: {
        const float d = hy_h2f(s);
        uint32_t qh;
        memcpy(&qh, s + 2, 4);
        for (int j = 0; j < 16; j++) {
            y[j] = (float)((int)((s[6 + j] & 0xF) | (((qh >> j) << 4) & 0x10)) - 16) * d;
            y[16 + j] = (float)((int)((s[6 + j] >> 4) | ((qh >> (j + 12)) & 0x10)) - 16) * d;
        }
        break;
    }
    case HY_Q5_1: {
        const float d = hy_h2f(s), m = hy_h2f(s + 2);
        uint32_t qh;
        memcpy(&qh, s + 4, 4);
        for (int j = 0; j < 16; j++) {
            y[j] = (float)((s[8 + j] & 0xF) | (((qh >> j) << 4) & 0x10)) * d + m;
            y[16 + j] = (float)((s[8 + j] >> 4) | ((qh >> (j + 12)) & 0x10)) * d + m;
        }
        break;
    }
    default: { // HY_Q8_0
        const float d = hy_h2f(s);
        for (int j = 0; j < 32; j++) y[j] = d * (float)(int8_t)s[2 + j];
        break;
    }
    }
}

// Dequantise n elements (a multiple of the block size) of a row.
void hy_dequant_row(uint32_t t, const uint8_t *src, float *y, int64_t n) {
    switch (t) {
    case HY_F32: memcpy(y, src, (size_t)n * 4); return;
    case HY_F16:
        for (int64_t i = 0; i < n; i++) y[i] = hy_h2f(src + 2 * i);
        return;
    case HY_BF16:
        for (int64_t i = 0; i < n; i++) {
            uint16_t h;
            memcpy(&h, src + 2 * i, 2);
            const uint32_t u = (uint32_t)h << 16;
            memcpy(y + i, &u, 4);
        }
        return;
    default: break;
    }
    const int be = hy_blk_elems(t), bb = hy_blk_bytes(t);
    for (int64_t b = 0; b < n / be; b++) {
        if (be == 256) hy_deq256(t, src + (size_t)b * bb, y + b * 256);
        else hy_deq32(t, src + (size_t)b * bb, y + b * 32);
    }
}

// ------------------------------------------------------------------------------------------------ thread pool

#define HY_MAXT 64

typedef void (*hy_job_fn)(int tid, void *arg);

static pthread_t hy_th[HY_MAXT];
static int hy_nthr = 1;
static pthread_mutex_t hy_mu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t hy_cv_go = PTHREAD_COND_INITIALIZER, hy_cv_done = PTHREAD_COND_INITIALIZER;
static hy_job_fn hy_fn;
static void *hy_arg;
static uint64_t hy_gen;
static int hy_pending;
static int hy_quit;

static void *hy_worker(void *p) {
    const int tid = (int)(intptr_t)p;
    uint64_t seen = 0;
    for (;;) {
        pthread_mutex_lock(&hy_mu);
        while (hy_gen == seen && !hy_quit) pthread_cond_wait(&hy_cv_go, &hy_mu);
        if (hy_quit) {
            pthread_mutex_unlock(&hy_mu);
            return NULL;
        }
        seen = hy_gen;
        hy_job_fn fn = hy_fn;
        void *arg = hy_arg;
        pthread_mutex_unlock(&hy_mu);
        fn(tid, arg);
        pthread_mutex_lock(&hy_mu);
        if (--hy_pending == 0) pthread_cond_signal(&hy_cv_done);
        pthread_mutex_unlock(&hy_mu);
    }
}

// n <= 0: one worker per online CPU
int hy_cpu_start(int n) {
    if (hy_nthr > 1 || hy_th[1]) return hy_nthr;
    if (n <= 0) n = (int)sysconf(_SC_NPROCESSORS_ONLN);
    if (n > HY_MAXT) n = HY_MAXT;
    if (n < 1) n = 1;
    hy_quit = 0;
    hy_nthr = n;
    for (int i = 1; i < n; i++) pthread_create(&hy_th[i], NULL, hy_worker, (void *)(intptr_t)i);
    return n;
}

void hy_cpu_stop(void) {
    pthread_mutex_lock(&hy_mu);
    hy_quit = 1;
    pthread_cond_broadcast(&hy_cv_go);
    pthread_mutex_unlock(&hy_mu);
    for (int i = 1; i < hy_nthr; i++) pthread_join(hy_th[i], NULL);
    memset(hy_th, 0, sizeof hy_th);
    hy_nthr = 1;
}

static void hy_parallel(hy_job_fn fn, void *arg) {
    if (hy_nthr <= 1) {
        fn(0, arg);
        return;
    }
    pthread_mutex_lock(&hy_mu);
    hy_fn = fn;
    hy_arg = arg;
    hy_pending = hy_nthr - 1;
    hy_gen++;
    pthread_cond_broadcast(&hy_cv_go);
    pthread_mutex_unlock(&hy_mu);
    fn(0, arg);
    pthread_mutex_lock(&hy_mu);
    while (hy_pending > 0) pthread_cond_wait(&hy_cv_done, &hy_mu);
    pthread_mutex_unlock(&hy_mu);
}

// ------------------------------------------------------------------------------------------------ routed experts

typedef struct {
    const uint8_t *gate, *up, *down; // expert-stacked tensors (mmap'd GGUF data)
    uint32_t gt, ut, dt;             // ggml types
    uint64_t g_exp, u_exp, d_exp;    // bytes per expert
    int32_t K, F, ne, topk;          // latent width, expert ff width, experts, experts per token
    float limit;                     // swiglu clamp (<= 1e-6: off)
} hy_moe_layer;

static inline float hy_dot(const float *a, const float *b, int n) {
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), acc1);
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(acc0), _mm256_extractf128_ps(acc0, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    float r = _mm_cvtss_f32(s);
    for (; i < n; i++) r += a[i] * b[i];
    return r;
}

typedef struct {
    const hy_moe_layer *L;
    int T;
    const float *x, *wts;
    float *y, *h;
    int n_act;
    const int32_t *act;                    // active experts
    const int32_t *eoff;                   // [ne + 1] CSR offsets into pair arrays (by expert)
    const int32_t *ptok;                   // token of each pair
    const float *pw;                       // router weight of each pair
    _Atomic int next;
    int phase;                             // 1: gate/up, 2: down
    int rows_per_task;
} hy_moe_job;

#define HY_ROWBLK 8

static void hy_moe_run(int tid, void *argp) {
    (void)tid;
    hy_moe_job *J = (hy_moe_job *)argp;
    const hy_moe_layer *L = J->L;
    const int K = L->K, F = L->F;
    float *rowg = aligned_alloc(32, (size_t)(K > F ? K : F) * 4 + 64);
    float *rowu = aligned_alloc(32, (size_t)K * 4 + 64);
    const int clamp_on = L->limit > 1e-6f;
    if (J->phase == 1) {
        const int nblk = (F + HY_ROWBLK - 1) / HY_ROWBLK;
        const size_t grb = hy_row_bytes(L->gt, K), urb = hy_row_bytes(L->ut, K);
        for (;;) {
            const int task = atomic_fetch_add(&J->next, 1);
            if (task >= J->n_act * nblk) break;
            const int a = task / nblk, rb = task % nblk;
            const int e = J->act[a];
            const int p0 = J->eoff[e], p1 = J->eoff[e + 1];
            const int r1 = (rb + 1) * HY_ROWBLK < F ? (rb + 1) * HY_ROWBLK : F;
            for (int r = rb * HY_ROWBLK; r < r1; r++) {
                hy_dequant_row(L->gt, L->gate + (size_t)e * L->g_exp + (size_t)r * grb, rowg, K);
                hy_dequant_row(L->ut, L->up + (size_t)e * L->u_exp + (size_t)r * urb, rowu, K);
                for (int p = p0; p < p1; p++) {
                    const float *xv = J->x + (size_t)J->ptok[p] * K;
                    float g = hy_dot(rowg, xv, K), u = hy_dot(rowu, xv, K);
                    const float act = g / (1.0f + expf(-g));
                    if (clamp_on) {
                        u = u > L->limit ? L->limit : (u < -L->limit ? -L->limit : u);
                        J->h[(size_t)p * F + r] = (act > L->limit ? L->limit : act) * u;
                    } else {
                        J->h[(size_t)p * F + r] = act * u;
                    }
                }
            }
        }
    } else {
        const int nblk = (K + HY_ROWBLK - 1) / HY_ROWBLK;
        const size_t drb = hy_row_bytes(L->dt, F);
        for (;;) {
            const int task = atomic_fetch_add(&J->next, 1);
            if (task >= nblk) break;
            const int r1 = (task + 1) * HY_ROWBLK < K ? (task + 1) * HY_ROWBLK : K;
            for (int a = 0; a < J->n_act; a++) {
                const int e = J->act[a];
                const int p0 = J->eoff[e], p1 = J->eoff[e + 1];
                for (int r = task * HY_ROWBLK; r < r1; r++) {
                    hy_dequant_row(L->dt, L->down + (size_t)e * L->d_exp + (size_t)r * drb, rowg, F);
                    for (int p = p0; p < p1; p++) J->y[(size_t)J->ptok[p] * K + r] += J->pw[p] * hy_dot(rowg, J->h + (size_t)p * F, F);
                }
            }
        }
    }
    free(rowg);
    free(rowu);
}

// Hint the kernel to read the selected experts' pages of an mmap'd GGUF in (cold page cache).
static void hy_willneed(const void *p, size_t n) {
    const uintptr_t a = (uintptr_t)p & ~(uintptr_t)4095, e = ((uintptr_t)p + n + 4095) & ~(uintptr_t)4095;
    madvise((void *)a, e - a, MADV_WILLNEED);
}

// y[T][K] = sum over the topk picks of each token: w * down_e(swiglu(gate_e x, up_e x)); x is [T][K] (latent input).
// ids / wts are [T][topk]. Returns the number of distinct experts computed.
int hy_cpu_moe2(const hy_moe_layer *L, int T, const int32_t *ids, const float *wts, const float *x, float *y, const uint64_t *skip) {
    const int ne = L->ne, np = T * L->topk, K = L->K, F = L->F;
    int32_t *eoff = calloc((size_t)ne + 1, 4), *fill = calloc((size_t)ne, 4), *act = malloc((size_t)ne * 4);
    int32_t *ptok = malloc((size_t)np * 4);
    float *pw = malloc((size_t)np * 4);
    float *h = aligned_alloc(32, ((size_t)np * F * 4 + 63) & ~(size_t)31);
    // skip[e] != 0: the GPU computes this expert (its address is in the GPU expert table), not the CPU
    for (int i = 0; i < np; i++) {
        const int e = ids[i];
        if (e >= 0 && e < ne && !(skip && skip[e])) eoff[e + 1]++;
    }
    int n_act = 0;
    for (int e = 0; e < ne; e++) {
        if (eoff[e + 1]) act[n_act++] = e;
        eoff[e + 1] += eoff[e];
    }
    for (int i = 0; i < np; i++) {
        const int e = ids[i];
        if (e < 0 || e >= ne || (skip && skip[e])) continue;
        const int p = eoff[e] + fill[e]++;
        ptok[p] = i / L->topk;
        pw[p] = wts[i];
    }
    // start the page-in of every selected expert before touching any of them
    for (int a = 0; a < n_act; a++) {
        const int e = act[a];
        hy_willneed(L->gate + (size_t)e * L->g_exp, L->g_exp);
        hy_willneed(L->up + (size_t)e * L->u_exp, L->u_exp);
        hy_willneed(L->down + (size_t)e * L->d_exp, L->d_exp);
    }
    memset(y, 0, (size_t)T * K * 4);
    hy_moe_job J = {.L = L, .T = T, .x = x, .wts = wts, .y = y, .h = h, .n_act = n_act, .act = act, .eoff = eoff, .ptok = ptok, .pw = pw};
    atomic_init(&J.next, 0);
    J.phase = 1;
    hy_parallel(hy_moe_run, &J);
    atomic_store(&J.next, 0);
    J.phase = 2;
    hy_parallel(hy_moe_run, &J);
    free(eoff);
    free(fill);
    free(act);
    free(ptok);
    free(pw);
    free(h);
    return n_act;
}

int hy_cpu_moe(const hy_moe_layer *L, int T, const int32_t *ids, const float *wts, const float *x, float *y) {
    return hy_cpu_moe2(L, T, ids, wts, x, y, NULL);
}

// ------------------------------------------------------------------------------------------------ expert records

// Pack experts into [gate | up | down] records of `stride` bytes (host-pinned store, VRAM cache slots, staging).
typedef struct {
    const uint8_t *g, *u, *d;
    uint64_t gs, us, ds;
} hy_pack_ent;

typedef struct {
    uint8_t *dst;
    uint64_t stride;
    const hy_pack_ent *ents;
    int n;
    _Atomic int next;
} hy_pack_job;

static void hy_pack_run(int tid, void *argp) {
    (void)tid;
    hy_pack_job *J = (hy_pack_job *)argp;
    for (;;) {
        const int i = atomic_fetch_add(&J->next, 1);
        if (i >= J->n) break;
        const hy_pack_ent *e = &J->ents[i];
        uint8_t *o = J->dst + (uint64_t)i * J->stride;
        memcpy(o, e->g, e->gs);
        memcpy(o + e->gs, e->u, e->us);
        memcpy(o + e->gs + e->us, e->d, e->ds);
    }
}

void hy_cpu_pack(uint8_t *dst, uint64_t stride, const hy_pack_ent *ents, int n) {
    hy_pack_job J = {.dst = dst, .stride = stride, .ents = ents, .n = n};
    atomic_init(&J.next, 0);
    hy_parallel(hy_pack_run, &J);
}

// IQ grids for the GPU expert kernel (one buffer, u32 words): iq2xxs[512] iq2s[2048] iq3s[512] iq3xxs[256] ksigns[128] iq2xs[1024]
// Offsets must match shaders/hy_v4_flash_moe.comp.
#define HY_GRID_WORDS (512 + 2048 + 512 + 256 + 128 + 1024)
int hy_grid_words(void) { return HY_GRID_WORDS; }
void hy_grid_fill(uint32_t *o) {
    memcpy(o, hy_iq2xxs_grid, 512 * 4);
    o += 512;
    memcpy(o, hy_iq2s_grid, 2048 * 4);
    o += 2048;
    memcpy(o, hy_iq3s_grid, 512 * 4);
    o += 512;
    memcpy(o, hy_iq3xxs_grid, 256 * 4);
    o += 256;
    for (int i = 0; i < 128; i++) o[i] = hy_ksigns_iq2xs[i];
    o += 128;
    memcpy(o, hy_iq2xs_grid, 1024 * 4);
}

// ------------------------------------------------------------------------------------------------ Engram gather

typedef struct {
    const uint8_t *tab;
    uint32_t type;
    int dim, n;
    const int32_t *ids;
    float *out;
    _Atomic int next;
} hy_eng_job;

static void hy_eng_run(int tid, void *argp) {
    (void)tid;
    hy_eng_job *J = (hy_eng_job *)argp;
    const size_t rb = hy_row_bytes(J->type, J->dim);
    for (;;) {
        const int i = atomic_fetch_add(&J->next, 1);
        if (i >= J->n) break;
        hy_dequant_row(J->type, J->tab + (size_t)J->ids[i] * rb, J->out + (size_t)i * J->dim, J->dim);
    }
}

// Gather n rows of the mmap'd table (row ids int32, rows of `dim` elements, any GGUF type) into out[n][dim] (f32).
void hy_cpu_engram(const uint8_t *tab, uint32_t type, int dim, const int32_t *ids, int n, float *out) {
    const size_t rb = hy_row_bytes(type, dim);
    for (int i = 0; i < n; i++) hy_willneed(tab + (size_t)ids[i] * rb, rb); // one batched readahead, then the faults overlap
    hy_eng_job J = {.tab = tab, .type = type, .dim = dim, .n = n, .ids = ids, .out = out};
    atomic_init(&J.next, 0);
    hy_parallel(hy_eng_run, &J);
}

// Touch (read) a whole mmap'd range with the worker pool: used to pre-load expert tensors into the page cache.
typedef struct {
    const uint8_t *p;
    size_t n;
    _Atomic size_t next;
    volatile uint64_t sink;
} hy_touch_job;

static void hy_touch_run(int tid, void *argp) {
    (void)tid;
    hy_touch_job *J = (hy_touch_job *)argp;
    uint64_t s = 0;
    const size_t chunk = (size_t)8 << 20;
    for (;;) {
        const size_t o = atomic_fetch_add(&J->next, chunk);
        if (o >= J->n) break;
        const size_t e = o + chunk < J->n ? o + chunk : J->n;
        for (size_t i = o; i < e; i += 4096) s += J->p[i];
    }
    J->sink += s;
}

void hy_cpu_touch(const uint8_t *p, size_t n) {
    hy_willneed(p, n);
    hy_touch_job J = {.p = p, .n = n};
    atomic_init(&J.next, 0);
    hy_parallel(hy_touch_run, &J);
}
