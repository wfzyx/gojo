// Multi-threaded AVX2/F16C CPU quantized matmul for gojo's generic dense layer-split offload.
// Reads raw GGUF bytes directly (zero repacking) and amortizes each weight row across all M
// tokens in a batch (critical for speculative verify T=4..16 on RAM-offloaded dense layers).
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <pthread.h>
#include <unistd.h>
#include <immintrin.h>

static const float KVALUES_IQ4NL[16] = {
    -127.0f, -104.0f, -83.0f, -65.0f, -49.0f, -35.0f, -22.0f, -10.0f,
       1.0f,   13.0f,  25.0f,  38.0f,  53.0f,  69.0f,  89.0f, 113.0f
};

static inline float f16_to_f32(uint16_t h) {
    return _cvtsh_ss(h);
}

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static inline size_t ggml_row_bytes(uint32_t ty, uint32_t K) {
    switch (ty) {
        case 0:  return (size_t)K * 4;
        case 1:  return (size_t)K * 2;
        case 30: return (size_t)K * 2;
        case 2:  return (size_t)(K / 32) * 18;
        case 8:  return (size_t)(K / 32) * 34;
        case 12: return (size_t)(K / 256) * 144;
        case 13: return (size_t)(K / 256) * 176;
        case 14: return (size_t)(K / 256) * 210;
        case 20: return (size_t)(K / 32) * 18;
        case 23: return (size_t)(K / 256) * 136;
        case 39: return (size_t)(K / 32) * 17;
        default: return (size_t)K * 4;
    }
}

// Dequantize one full row of K elements from raw GGUF bytes into dst[0..K-1].
static void dequant_row_f32(uint32_t ty, const uint8_t *src, float *dst, uint32_t K) {
    if (ty == 0) {
        memcpy(dst, src, (size_t)K * 4);
        return;
    }
    if (ty == 1) {
        const uint16_t *p = (const uint16_t *)src;
        for (uint32_t i = 0; i < K; i++) dst[i] = f16_to_f32(p[i]);
        return;
    }
    if (ty == 30) {
        const uint16_t *p = (const uint16_t *)src;
        for (uint32_t i = 0; i < K; i++) dst[i] = bf16_to_f32(p[i]);
        return;
    }
    if (ty == 2) {
        // Q4_0: 32 elems / 18 bytes
        uint32_t nb = K / 32;
        for (uint32_t b = 0; b < nb; b++) {
            const uint8_t *p = src + (size_t)b * 18;
            uint16_t dh; memcpy(&dh, p, 2);
            float d = f16_to_f32(dh);
            float *o = dst + (size_t)b * 32;
            for (uint32_t j = 0; j < 16; j++) {
                uint8_t q = p[2 + j];
                o[j]      = d * (float)((int)(q & 15) - 8);
                o[j + 16] = d * (float)((int)(q >> 4) - 8);
            }
        }
        return;
    }
    if (ty == 8) {
        // Q8_0: 32 elems / 34 bytes
        uint32_t nb = K / 32;
        for (uint32_t b = 0; b < nb; b++) {
            const uint8_t *p = src + (size_t)b * 34;
            uint16_t dh; memcpy(&dh, p, 2);
            float d = f16_to_f32(dh);
            const int8_t *q = (const int8_t *)(p + 2);
            float *o = dst + (size_t)b * 32;
            for (uint32_t j = 0; j < 32; j++) o[j] = d * (float)q[j];
        }
        return;
    }
    if (ty == 20) {
        // IQ4_NL: 32 elems / 18 bytes
        uint32_t nb = K / 32;
        for (uint32_t b = 0; b < nb; b++) {
            const uint8_t *p = src + (size_t)b * 18;
            uint16_t dh; memcpy(&dh, p, 2);
            float d = f16_to_f32(dh);
            float *o = dst + (size_t)b * 32;
            for (uint32_t j = 0; j < 16; j++) {
                uint8_t q = p[2 + j];
                o[j]      = d * KVALUES_IQ4NL[q & 15];
                o[j + 16] = d * KVALUES_IQ4NL[q >> 4];
            }
        }
        return;
    }
    if (ty == 12) {
        // Q4_K: 256 elems / 144 bytes
        uint32_t nb = K / 256;
        for (uint32_t b = 0; b < nb; b++) {
            const uint8_t *p = src + (size_t)b * 144;
            uint16_t dh, dmh; memcpy(&dh, p, 2); memcpy(&dmh, p + 2, 2);
            float d = f16_to_f32(dh), dmin = f16_to_f32(dmh);
            const uint8_t *scb = p + 4;
            const uint8_t *qs = p + 16;
            float *o = dst + (size_t)b * 256;
            for (uint32_t sb = 0; sb < 8; sb++) {
                uint32_t sc, mn;
                if (sb < 4) {
                    sc = scb[sb] & 63;
                    mn = scb[sb + 4] & 63;
                } else {
                    sc = (scb[sb + 4] & 15) | ((scb[sb - 4] >> 6) << 4);
                    mn = (scb[sb + 4] >> 4) | ((scb[sb] >> 6) << 4);
                }
                float ds = d * (float)sc, dm = dmin * (float)mn;
                const uint8_t *qp = qs + (sb >> 1) * 32;
                float *oo = o + sb * 32;
                if ((sb & 1) == 0) {
                    for (uint32_t l = 0; l < 32; l++) oo[l] = ds * (float)(qp[l] & 15) - dm;
                } else {
                    for (uint32_t l = 0; l < 32; l++) oo[l] = ds * (float)(qp[l] >> 4) - dm;
                }
            }
        }
        return;
    }
    if (ty == 13) {
        // Q5_K: 256 elems / 176 bytes
        uint32_t nb = K / 256;
        for (uint32_t b = 0; b < nb; b++) {
            const uint8_t *p = src + (size_t)b * 176;
            uint16_t dh, dmh; memcpy(&dh, p, 2); memcpy(&dmh, p + 2, 2);
            float d = f16_to_f32(dh), dmin = f16_to_f32(dmh);
            const uint8_t *scb = p + 4;
            const uint8_t *qh = p + 16;
            const uint8_t *qs = p + 48;
            float *o = dst + (size_t)b * 256;
            for (uint32_t sb = 0; sb < 8; sb++) {
                uint32_t sc, mn;
                if (sb < 4) {
                    sc = scb[sb] & 63;
                    mn = scb[sb + 4] & 63;
                } else {
                    sc = (scb[sb + 4] & 15) | ((scb[sb - 4] >> 6) << 4);
                    mn = (scb[sb + 4] >> 4) | ((scb[sb] >> 6) << 4);
                }
                float ds = d * (float)sc, dm = dmin * (float)mn;
                const uint8_t *qp = qs + (sb >> 1) * 32;
                float *oo = o + sb * 32;
                uint8_t mask = (uint8_t)(1u << sb);
                for (uint32_t l = 0; l < 32; l++) {
                    uint32_t ql = ((sb & 1) == 0) ? (qp[l] & 15) : (qp[l] >> 4);
                    uint32_t hi = (qh[l] & mask) ? 16u : 0u;
                    oo[l] = ds * (float)(ql | hi) - dm;
                }
            }
        }
        return;
    }
    if (ty == 14) {
        // Q6_K: 256 elems / 210 bytes
        uint32_t nb = K / 256;
        for (uint32_t b = 0; b < nb; b++) {
            const uint8_t *p = src + (size_t)b * 210;
            const uint8_t *ql = p;
            const uint8_t *qh = p + 128;
            const int8_t  *sc = (const int8_t *)(p + 192);
            uint16_t dh; memcpy(&dh, p + 208, 2);
            float d = f16_to_f32(dh);
            float *o = dst + (size_t)b * 256;
            for (uint32_t h = 0; h < 2; h++) {
                const uint8_t *qlh = ql + h * 64;
                const uint8_t *qhh = qh + h * 32;
                const int8_t  *sch = sc + h * 8;
                float *oh = o + h * 128;
                for (uint32_t l = 0; l < 32; l++) {
                    int is = l / 16;
                    int q1 = (int)((qlh[l]      & 15) | (((qhh[l] >> 0) & 3) << 4)) - 32;
                    int q2 = (int)((qlh[l + 32] & 15) | (((qhh[l] >> 2) & 3) << 4)) - 32;
                    int q3 = (int)((qlh[l]      >> 4) | (((qhh[l] >> 4) & 3) << 4)) - 32;
                    int q4 = (int)((qlh[l + 32] >> 4) | (((qhh[l] >> 6) & 3) << 4)) - 32;
                    oh[l +  0] = d * (float)sch[is + 0] * (float)q1;
                    oh[l + 32] = d * (float)sch[is + 2] * (float)q2;
                    oh[l + 64] = d * (float)sch[is + 4] * (float)q3;
                    oh[l + 96] = d * (float)sch[is + 6] * (float)q4;
                }
            }
        }
        return;
    }
    if (ty == 23) {
        // IQ4_XS: 256 elems / 136 bytes
        uint32_t nb = K / 256;
        for (uint32_t b = 0; b < nb; b++) {
            const uint8_t *p = src + (size_t)b * 136;
            uint16_t dh, sh; memcpy(&dh, p, 2); memcpy(&sh, p + 2, 2);
            float d = f16_to_f32(dh);
            const uint8_t *sl = p + 4;
            const uint8_t *qs = p + 8;
            float *o = dst + (size_t)b * 256;
            for (uint32_t sb = 0; sb < 8; sb++) {
                uint32_t sl4 = ((sb & 1) == 0) ? (sl[sb >> 1] & 15) : (sl[sb >> 1] >> 4);
                uint32_t sh2 = (sh >> (2 * sb)) & 3;
                float ds = d * (float)((int)(sl4 | (sh2 << 4)) - 32);
                const uint8_t *qp = qs + sb * 16;
                float *oo = o + sb * 32;
                for (uint32_t l = 0; l < 16; l++) {
                    oo[l]      = ds * KVALUES_IQ4NL[qp[l] & 15];
                    oo[l + 16] = ds * KVALUES_IQ4NL[qp[l] >> 4];
                }
            }
        }
        return;
    }
    if (ty == 39) {
        // MXFP4: 32 elems / 17 bytes: u8 E8M0 exponent e, then 16 bytes (low nibble = elem j, high nibble = elem j + 16).
        // value = doubled-E2M1 LUT[nibble] * 2^(e - 128)
        static const float MXLUT[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
        uint32_t nb = K / 32;
        for (uint32_t b = 0; b < nb; b++) {
            const uint8_t *p = src + (size_t)b * 17;
            float d = ldexpf(1.0f, (int)p[0] - 128);
            float *o = dst + (size_t)b * 32;
            for (uint32_t j = 0; j < 16; j++) {
                o[j]      = MXLUT[p[1 + j] & 15] * d;
                o[j + 16] = MXLUT[p[1 + j] >> 4] * d;
            }
        }
        return;
    }
    memset(dst, 0, (size_t)K * 4);
}

static inline float dot_f32_avx2(const float *a, const float *b, uint32_t K) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    uint32_t i = 0;
    for (; i + 16 <= K; i += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i),     _mm256_loadu_ps(b + i),     acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), acc1);
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    __m128 hi = _mm256_extractf128_ps(acc0, 1);
    __m128 lo = _mm256_castps256_ps128(acc0);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    float sum = _mm_cvtss_f32(s);
    for (; i < K; i++) sum += a[i] * b[i];
    return sum;
}

typedef struct {
    uint32_t ty, M, N, K;
    const uint8_t *W;
    const float   *X;
    const float   *bias;
    float         *Y;
    uint32_t       n_start, n_end;
} GenCpuJob;

static void *gen_cpu_worker(void *arg) {
    GenCpuJob *j = (GenCpuJob *)arg;
    size_t rb = ggml_row_bytes(j->ty, j->K);
    float *wrow = (float *)malloc((size_t)j->K * sizeof(float));
    for (uint32_t n = j->n_start; n < j->n_end; n++) {
        dequant_row_f32(j->ty, j->W + (size_t)n * rb, wrow, j->K);
        float bv = j->bias ? j->bias[n] : 0.0f;
        for (uint32_t t = 0; t < j->M; t++) {
            j->Y[(size_t)t * j->N + n] = dot_f32_avx2(wrow, j->X + (size_t)t * j->K, j->K) + bv;
        }
    }
    free(wrow);
    return NULL;
}

void gen_cpu_matmul(
    uint32_t ty, uint32_t M, uint32_t N, uint32_t K,
    const uint8_t *W, const float *X, const float *bias, float *Y,
    int n_threads
) {
    if (n_threads <= 0) {
        long nc = sysconf(_SC_NPROCESSORS_ONLN);
        n_threads = (nc > 2) ? (int)(nc / 2) : 1;
    }
    if (n_threads > 32) n_threads = 32;
    if ((uint32_t)n_threads > N) n_threads = (int)N;
    if (n_threads <= 1) {
        GenCpuJob job = {ty, M, N, K, W, X, bias, Y, 0, N};
        gen_cpu_worker(&job);
        return;
    }
    pthread_t th[32];
    GenCpuJob jobs[32];
    uint32_t chunk = (N + (uint32_t)n_threads - 1) / (uint32_t)n_threads;
    int launched = 0;
    for (int t = 0; t < n_threads; t++) {
        uint32_t s = (uint32_t)t * chunk;
        if (s >= N) break;
        uint32_t e = s + chunk;
        if (e > N) e = N;
        jobs[launched] = (GenCpuJob){ty, M, N, K, W, X, bias, Y, s, e};
        launched++;
    }
    for (int t = 1; t < launched; t++) pthread_create(&th[t], NULL, gen_cpu_worker, &jobs[t]);
    gen_cpu_worker(&jobs[0]);
    for (int t = 1; t < launched; t++) pthread_join(th[t], NULL);
}

// Exported row dequantizer (used by the dory2 CPU path for token-embedding lookup).
void gen_cpu_dequant_row(uint32_t ty, const uint8_t *row, float *out, uint32_t K) {
    dequant_row_f32(ty, row, out, K);
}
