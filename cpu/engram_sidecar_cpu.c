#define _GNU_SOURCE
#include <fcntl.h>
#include <immintrin.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

enum {
    ENG_F32    = 0,
    ENG_F16    = 1,
    ENG_Q8_0   = 8,
    ENG_IQ4_NL = 20,
    ENG_BF16   = 30,
};

static const int8_t eng_kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

static inline float eng_h2f(uint16_t h) {
    return _cvtsh_ss(h);
}

static size_t eng_row_bytes(uint32_t type, uint32_t dim) {
    switch (type) {
    case ENG_F32:    return (size_t)dim * 4;
    case ENG_F16:
    case ENG_BF16:   return (size_t)dim * 2;
    case ENG_Q8_0:   return (size_t)(dim / 32) * 34;
    case ENG_IQ4_NL: return (size_t)(dim / 32) * 18;
    default:         return 0;
    }
}

static void eng_dequant_row(const uint8_t *src, uint32_t type, uint32_t dim, float *dst) {
    if (type == ENG_Q8_0) {
        uint32_t nb = dim / 32;
        for (uint32_t b = 0; b < nb; ++b) {
            const uint8_t *p = src + (size_t)b * 34;
            uint16_t dh;
            memcpy(&dh, p, 2);
            float d = eng_h2f(dh);
            const int8_t *qs = (const int8_t *)(p + 2);
            float *o = dst + (size_t)b * 32;
            for (int i = 0; i < 32; ++i) o[i] = d * (float)qs[i];
        }
    } else if (type == ENG_IQ4_NL) {
        uint32_t nb = dim / 32;
        for (uint32_t b = 0; b < nb; ++b) {
            const uint8_t *p = src + (size_t)b * 18;
            uint16_t dh;
            memcpy(&dh, p, 2);
            float d = eng_h2f(dh);
            const uint8_t *qs = p + 2;
            float *o = dst + (size_t)b * 32;
            for (int i = 0; i < 16; ++i) {
                uint8_t v = qs[i];
                o[i]      = d * (float)eng_kvalues_iq4nl[v & 0x0F];
                o[i + 16] = d * (float)eng_kvalues_iq4nl[v >> 4];
            }
        }
    } else if (type == ENG_F16) {
        const uint16_t *p = (const uint16_t *)src;
        for (uint32_t i = 0; i < dim; ++i) dst[i] = eng_h2f(p[i]);
    } else if (type == ENG_BF16) {
        const uint16_t *p = (const uint16_t *)src;
        for (uint32_t i = 0; i < dim; ++i) {
            uint32_t u = (uint32_t)p[i] << 16;
            memcpy(&dst[i], &u, 4);
        }
    } else if (type == ENG_F32) {
        memcpy(dst, src, (size_t)dim * 4);
    }
}

typedef struct {
    int       fd;
    uint8_t  *mmap_base;
    size_t    mmap_len;
    const uint8_t *tab;
    uint32_t  ggml_type;
    uint64_t  n_rows;
    uint32_t  head_dim;   // 256
    uint32_t  n_cols;     // 24
    uint32_t  row_dim;    // 6144
    size_t    row_bytes;

    // Folded adapter weights: W_kv [2 * D, row_dim] stored as FP16
    uint32_t  D;
    uint16_t *w_kv_f16;
    int       has_adapter;

    // Scratch buffer for gathered rows [max_M * row_dim]
    float    *rows_buf;
    uint32_t  rows_cap;

    int       n_threads;
} EngramCpuCtx;

static inline float dot_f16_f32_avx2(const uint16_t *w, const float *x, uint32_t K) {
#if defined(__AVX2__) && defined(__F16C__)
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    uint32_t k = 0;
    for (; k + 16 <= K; k += 16) {
        __m128i h0 = _mm_loadu_si128((const __m128i *)(w + k));
        __m128i h1 = _mm_loadu_si128((const __m128i *)(w + k + 8));
        __m256 w0 = _mm256_cvtph_ps(h0);
        __m256 w1 = _mm256_cvtph_ps(h1);
        __m256 x0 = _mm256_loadu_ps(x + k);
        __m256 x1 = _mm256_loadu_ps(x + k + 8);
        acc0 = _mm256_fmadd_ps(w0, x0, acc0);
        acc1 = _mm256_fmadd_ps(w1, x1, acc1);
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    __m128 lo = _mm256_castps256_ps128(acc0);
    __m128 hi = _mm256_extractf128_ps(acc0, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    float res = _mm_cvtss_f32(s);
    for (; k < K; ++k) res += eng_h2f(w[k]) * x[k];
    return res;
#else
    float res = 0.0f;
    for (uint32_t k = 0; k < K; ++k) res += eng_h2f(w[k]) * x[k];
    return res;
#endif
}

typedef struct {
    const EngramCpuCtx *c;
    const float *rows;
    const float *keep;
    float *kv_out;
    uint32_t M;
    uint32_t total_out_rows; // 2 * D
    atomic_uint next_row;
} ProjJob;

static void *proj_worker(void *arg) {
    ProjJob *J = (ProjJob *)arg;
    const EngramCpuCtx *c = J->c;
    const uint32_t D = c->D;
    const uint32_t K = c->row_dim;
    const uint32_t stride = 2u * D + 1u;
    const uint32_t total = J->total_out_rows;
    for (;;) {
        uint32_t r0 = atomic_fetch_add(&J->next_row, 32u);
        if (r0 >= total) break;
        uint32_t r1 = r0 + 32u;
        if (r1 > total) r1 = total;
        for (uint32_t t = 0; t < J->M; ++t) {
            if (J->keep[t] <= 0.0f) continue;
            const float *xt = J->rows + (size_t)t * K;
            float *yt = J->kv_out + (size_t)t * stride;
            for (uint32_t r = r0; r < r1; ++r) {
                yt[r] = dot_f16_f32_avx2(c->w_kv_f16 + (size_t)r * K, xt, K);
            }
        }
    }
    return NULL;
}

void *engram_cpu_open(const char *table_path, uint64_t data_offset, uint32_t ggml_type,
                      uint64_t n_rows, uint32_t head_dim, uint32_t n_cols, uint32_t D,
                      const char *adapter_kv_path) {
    size_t rb = eng_row_bytes(ggml_type, head_dim);
    if (rb == 0) {
        fprintf(stderr, "engram_cpu: unsupported ggml_type %u\n", ggml_type);
        return NULL;
    }
    int fd = open(table_path, O_RDONLY);
    if (fd < 0) {
        perror("engram_cpu: open table");
        return NULL;
    }
    struct stat sb;
    if (fstat(fd, &sb) != 0 || (uint64_t)sb.st_size < data_offset + n_rows * rb) {
        fprintf(stderr, "engram_cpu: table file too small (%lld < %llu)\n",
                (long long)sb.st_size, (unsigned long long)(data_offset + n_rows * rb));
        close(fd);
        return NULL;
    }
    void *base = mmap(NULL, (size_t)sb.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (base == MAP_FAILED) {
        perror("engram_cpu: mmap");
        close(fd);
        return NULL;
    }
    madvise(base, (size_t)sb.st_size, MADV_RANDOM);

    EngramCpuCtx *c = (EngramCpuCtx *)calloc(1, sizeof(EngramCpuCtx));
    c->fd        = fd;
    c->mmap_base = (uint8_t *)base;
    c->mmap_len  = (size_t)sb.st_size;
    c->tab       = c->mmap_base + data_offset;
    c->ggml_type = ggml_type;
    c->n_rows    = n_rows;
    c->head_dim  = head_dim;
    c->n_cols    = n_cols;
    c->row_dim   = head_dim * n_cols;
    c->row_bytes = rb;
    c->D         = D;

    long nc = sysconf(_SC_NPROCESSORS_ONLN);
    c->n_threads = (nc > 1 && nc <= 16) ? (int)nc : (nc > 16 ? 16 : 1);

    if (adapter_kv_path && adapter_kv_path[0]) {
        size_t need = (size_t)(2u * D) * c->row_dim * sizeof(uint16_t);
        FILE *f = fopen(adapter_kv_path, "rb");
        if (!f) {
            fprintf(stderr, "engram_cpu: cannot open adapter %s\n", adapter_kv_path);
            munmap(c->mmap_base, c->mmap_len);
            close(c->fd);
            free(c);
            return NULL;
        }
        c->w_kv_f16 = (uint16_t *)malloc(need);
        if (fread(c->w_kv_f16, 1, need, f) != need) {
            fprintf(stderr, "engram_cpu: short read on adapter %s (need %zu bytes)\n", adapter_kv_path, need);
            fclose(f);
            free(c->w_kv_f16);
            munmap(c->mmap_base, c->mmap_len);
            close(c->fd);
            free(c);
            return NULL;
        }
        fclose(f);
        c->has_adapter = 1;
    }
    return c;
}

void engram_cpu_close(void *handle) {
    EngramCpuCtx *c = (EngramCpuCtx *)handle;
    if (!c) return;
    if (c->mmap_base) munmap(c->mmap_base, c->mmap_len);
    if (c->fd >= 0) close(c->fd);
    free(c->w_kv_f16);
    free(c->rows_buf);
    free(c);
}

void engram_cpu_gather_project(void *handle, const int32_t *row_ids, const float *keep,
                               uint32_t M, float *kv_out, float *rows_out_opt) {
    EngramCpuCtx *c = (EngramCpuCtx *)handle;
    if (!c || M == 0) return;

    if (M > c->rows_cap) {
        free(c->rows_buf);
        c->rows_buf = (float *)malloc((size_t)M * c->row_dim * sizeof(float));
        c->rows_cap = M;
    }

    // 1. Batched madvise(MADV_WILLNEED) for all valid rows
    const size_t page = 4096;
    for (uint32_t t = 0; t < M; ++t) {
        if (keep[t] <= 0.0f) continue;
        const int32_t *rids = row_ids + (size_t)t * c->n_cols;
        for (uint32_t col = 0; col < c->n_cols; ++col) {
            int32_t rid = rids[col];
            if (rid >= 0 && (uint64_t)rid < c->n_rows) {
                uintptr_t p0 = (uintptr_t)(c->tab + (size_t)rid * c->row_bytes);
                uintptr_t pa = p0 & ~(page - 1);
                size_t len = (p0 + c->row_bytes) - pa;
                madvise((void *)pa, len, MADV_WILLNEED);
            }
        }
    }

    // 2. Dequantize rows into c->rows_buf[M, row_dim]
    for (uint32_t t = 0; t < M; ++t) {
        float *dst_t = c->rows_buf + (size_t)t * c->row_dim;
        if (keep[t] <= 0.0f) {
            memset(dst_t, 0, (size_t)c->row_dim * sizeof(float));
            continue;
        }
        const int32_t *rids = row_ids + (size_t)t * c->n_cols;
        for (uint32_t col = 0; col < c->n_cols; ++col) {
            int32_t rid = rids[col];
            float *dst_c = dst_t + (size_t)col * c->head_dim;
            if (rid >= 0 && (uint64_t)rid < c->n_rows) {
                eng_dequant_row(c->tab + (size_t)rid * c->row_bytes, c->ggml_type, c->head_dim, dst_c);
            } else {
                memset(dst_c, 0, (size_t)c->head_dim * sizeof(float));
            }
        }
    }

    if (rows_out_opt) {
        memcpy(rows_out_opt, c->rows_buf, (size_t)M * c->row_dim * sizeof(float));
    }

    // 3. Project rows -> kv_out[M, 2*D + 1]
    const uint32_t stride = 2u * c->D + 1u;
    for (uint32_t t = 0; t < M; ++t) {
        kv_out[(size_t)t * stride + 2u * c->D] = (c->has_adapter && keep[t] > 0.0f) ? 1.0f : 0.0f;
        if (!c->has_adapter || keep[t] <= 0.0f) {
            memset(kv_out + (size_t)t * stride, 0, (size_t)(2u * c->D) * sizeof(float));
        }
    }
    if (!c->has_adapter) return;

    ProjJob job;
    job.c = c;
    job.rows = c->rows_buf;
    job.keep = keep;
    job.kv_out = kv_out;
    job.M = M;
    job.total_out_rows = 2u * c->D;
    atomic_init(&job.next_row, 0u);

    int nt = c->n_threads;
    if (nt > 8) nt = 8; // sweet spot for small matvec/matmul
    pthread_t th[16];
    for (int i = 1; i < nt; ++i) pthread_create(&th[i], NULL, proj_worker, &job);
    proj_worker(&job);
    for (int i = 1; i < nt; ++i) pthread_join(th[i], NULL);
}
