// CPU side of gojo's MoE expert offload: a pool of pinned worker threads that compute the routed experts the
// GPU's address table marks as not resident (address 0), reading them from pinned host memory.
//
// Protocol (per decode step `seq`, per MoE layer l, mailbox records in the host-visible io buffer):
//   GPU  -> req[l]  : ncpu, ids[4], weights[4], x[K] ... then seq (written last)
//   CPU  -> resp[l] : y[K] = sum over CPU experts of w_e * down_e(silu(gate_e x) * up_e x) ... then seq
// The GPU posts every layer (ncpu may be 0), so the workers walk the layers in order without gaps.
#define _GNU_SOURCE
#include <immintrin.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

typedef struct {
    int nlayers, ne, K, F;
    volatile uint32_t *io;      // GPU -> CPU requests (host RAM)
    volatile uint32_t *resp_io; // CPU -> GPU responses (device-local, host-visible: write-combined)
    uint32_t req_base, req_stride, resp_base, resp_stride;
    const uint8_t *const *exp_ptr; // [nlayers * ne] host address of the repacked expert record
    const uint64_t *tbl;           // [nlayers * ne] GPU address table (0 = computed here)
    uint32_t gu_d, dn_qs, dn_d;    // byte offsets inside a record (gate/up qs at 0)
    int nthreads;
    const int *cpus;               // cpu to pin each thread to (or NULL)
} moe_cpu_cfg;

enum { MB_SEQ = 0, MB_NCPU = 1, MB_IDS = 2, MB_W = 6, MB_VEC = 16 };
#define MAXT 32
#define MAXK 4096
#define MAXF 4096

static moe_cpu_cfg C;
static pthread_t th[MAXT];
static _Atomic uint32_t go_seq, done_seq, quit;
static _Atomic uint32_t bar_count, bar_gen;
static float h_shared[4][MAXF] __attribute__((aligned(64)));
static _Atomic uint64_t stat_experts, stat_layers, stat_ns;
static _Atomic uint64_t stat_ph[5]; // thread 0: quantize, gate/up, barrier 1, down, barrier 2 + publish

static inline void spin_pause(void) { _mm_pause(); }

static void barrier_wait(void) {
    const uint32_t gen = atomic_load_explicit(&bar_gen, memory_order_acquire);
    if (atomic_fetch_add_explicit(&bar_count, 1, memory_order_acq_rel) == (uint32_t)C.nthreads - 1) {
        atomic_store_explicit(&bar_count, 0, memory_order_relaxed);
        atomic_store_explicit(&bar_gen, gen + 1, memory_order_release);
    } else {
        while (atomic_load_explicit(&bar_gen, memory_order_acquire) == gen) spin_pause();
    }
}

// x -> int8 blocks of 32 with one f32 scale each (ggml Q8_0 layout; AVX2 port of quantize_row_q8_0)
static void quantize_q8(const float *x, int n, int8_t *q, float *d) {
    const __m256 sign = _mm256_set1_ps(-0.0f);
    const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
    for (int b = 0; b < n / 32; b++) {
        __m256 v0 = _mm256_loadu_ps(x + b * 32), v1 = _mm256_loadu_ps(x + b * 32 + 8);
        __m256 v2 = _mm256_loadu_ps(x + b * 32 + 16), v3 = _mm256_loadu_ps(x + b * 32 + 24);
        __m256 mx = _mm256_max_ps(_mm256_max_ps(_mm256_andnot_ps(sign, v0), _mm256_andnot_ps(sign, v1)),
                                  _mm256_max_ps(_mm256_andnot_ps(sign, v2), _mm256_andnot_ps(sign, v3)));
        __m128 m4 = _mm_max_ps(_mm256_extractf128_ps(mx, 1), _mm256_castps256_ps128(mx));
        m4 = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        m4 = _mm_max_ss(m4, _mm_movehdup_ps(m4));
        const float amax = _mm_cvtss_f32(m4);
        d[b] = amax / 127.0f;
        const __m256 mul = _mm256_set1_ps(amax > 0.0f ? 127.0f / amax : 0.0f);
        const __m256i i0 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v0, mul), _MM_FROUND_TO_NEAREST_INT));
        const __m256i i1 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v1, mul), _MM_FROUND_TO_NEAREST_INT));
        const __m256i i2 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v2, mul), _MM_FROUND_TO_NEAREST_INT));
        const __m256i i3 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v3, mul), _MM_FROUND_TO_NEAREST_INT));
        const __m256i p = _mm256_packs_epi16(_mm256_packs_epi32(i0, i1), _mm256_packs_epi32(i2, i3));
        _mm256_storeu_si256((__m256i *)(q + b * 32), _mm256_permutevar8x32_epi32(p, perm));
    }
}

static inline float hsum(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

// Four Q4_0 rows (repacked: 16-byte qs blocks, f16 scales apart) against one Q8 vector: each activation block is
// loaded once for the four weight streams.
static inline void dot4(const uint8_t *const q[4], const uint16_t *const d[4], const int8_t *yq, const float *yd, int nb, float r[4]) {
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps(), a2 = _mm256_setzero_ps(), a3 = _mm256_setzero_ps();
    const __m128i m4 = _mm_set1_epi8(0x0F);
    const __m256i off = _mm256_set1_epi8(8), ones = _mm256_set1_epi16(1);
#define ROW(i, acc)                                                                                                   \
    {                                                                                                                 \
        const __m128i v = _mm_loadu_si128((const __m128i *)(q[i] + b * 16));                                          \
        const __m256i qv = _mm256_sub_epi8(_mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(v, 4), m4), _mm_and_si128(v, m4)), off); \
        const __m256i p = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(qv, qv), _mm256_sign_epi8(yy, qv)), ones); \
        acc = _mm256_fmadd_ps(_mm256_set1_ps(_cvtsh_ss(d[i][b]) * ydb), _mm256_cvtepi32_ps(p), acc);                 \
    }
    for (int b = 0; b < nb; b++) {
        const __m256i yy = _mm256_loadu_si256((const __m256i *)(yq + b * 32));
        const float ydb = yd[b];
        ROW(0, a0) ROW(1, a1) ROW(2, a2) ROW(3, a3)
    }
#undef ROW
    r[0] = hsum(a0); r[1] = hsum(a1); r[2] = hsum(a2); r[3] = hsum(a3);
}

// software prefetch of one row (qs bytes + its f16 scales): rows are only 0.75-1 KB, too short for the hardware
// prefetchers to ramp up, so each thread keeps PF_ROWS rows in flight per stream
#define PF_ROWS 8
static inline void pf_row(const uint8_t *qs, const uint16_t *d, int nb) {
    for (int c = 0; c < nb * 16; c += 64) _mm_prefetch((const char *)qs + c, _MM_HINT_T0);
    for (int c = 0; c < nb * 2; c += 64) _mm_prefetch((const char *)d + c, _MM_HINT_T0);
}

static inline float silu(float x) { return x / (1.0f + expf(-x)); }

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + ts.tv_nsec;
}

static void *worker(void *arg) {
    const int t = (int)(intptr_t)arg, T = C.nthreads;
    if (C.cpus) {
        cpu_set_t cs;
        CPU_ZERO(&cs);
        CPU_SET(C.cpus[t], &cs);
        pthread_setaffinity_np(pthread_self(), sizeof cs, &cs);
    }
    static __thread int8_t xq[MAXK] __attribute__((aligned(32)));
    static __thread float xd[MAXK / 32];
    static __thread int8_t hq[4][MAXF] __attribute__((aligned(32)));
    static __thread float hd[4][MAXF / 32];
    const int K = C.K, F = C.F, nbk = K / 32, nbf = F / 32;
    uint32_t last = 0;
    for (;;) {
        uint32_t seq;
        while ((seq = atomic_load_explicit(&go_seq, memory_order_acquire)) == last) {
            if (atomic_load_explicit(&quit, memory_order_relaxed)) return NULL;
            spin_pause();
        }
        last = seq;
        for (int l = 0; l < C.nlayers; l++) {
            volatile uint32_t *req = C.io + C.req_base + (size_t)l * C.req_stride;
            while (atomic_load_explicit((_Atomic uint32_t *)&req[MB_SEQ], memory_order_acquire) != seq) {
                if (atomic_load_explicit(&quit, memory_order_relaxed)) return NULL;
                spin_pause();
            }
            const uint32_t ncpu = req[MB_NCPU];
            if (ncpu == 0) continue;
            const uint64_t t0 = t == 0 ? now_ns() : 0;
            int eids[4];
            float ew[4];
            int m = 0;
            for (int k = 0; k < 4; k++) {
                const uint32_t id = req[MB_IDS + k];
                if (C.tbl[(size_t)l * C.ne + id] == 0) {
                    eids[m] = (int)id;
                    union { uint32_t u; float f; } w = {req[MB_W + k]};
                    ew[m] = w.f;
                    m++;
                }
            }
            quantize_q8((const float *)&req[MB_VEC], K, xq, xd);
            const uint64_t ta = t == 0 ? now_ns() : 0;
            // phase 1: h_e = silu(gate_e x) * up_e x, rows split over threads
            const int total = m * F;
            const int r0 = (int)((int64_t)total * t / T), r1 = (int)((int64_t)total * (t + 1) / T);
            for (int r = r0; r < r1; r += 2) {
                // rows r and r+1 (r+1 may belong to the next expert or be past this thread's range: then repeat r)
                const int rr[2] = {r, r + 1 < r1 ? r + 1 : r};
                const uint8_t *q[4];
                const uint16_t *d[4];
                for (int j = 0; j < 2; j++) {
                    const int e = rr[j] / F, row = rr[j] % F;
                    const uint8_t *base = C.exp_ptr[(size_t)l * C.ne + eids[e]];
                    const uint16_t *dd = (const uint16_t *)(base + C.gu_d);
                    q[2 * j] = base + (size_t)row * nbk * 16;              d[2 * j] = dd + (size_t)row * nbk;
                    q[2 * j + 1] = base + (size_t)(row + F) * nbk * 16;    d[2 * j + 1] = dd + (size_t)(row + F) * nbk;
                }
                {
                    const int rp = r + PF_ROWS;
                    if (rp < r1 && rp / F == rr[0] / F) {
                        const uint8_t *base = C.exp_ptr[(size_t)l * C.ne + eids[rp / F]];
                        const uint16_t *dd = (const uint16_t *)(base + C.gu_d);
                        const int row = rp % F;
                        pf_row(base + (size_t)row * nbk * 16, dd + (size_t)row * nbk, 2 * nbk); // rows rp, rp+1 (gate)
                        pf_row(base + (size_t)(row + F) * nbk * 16, dd + (size_t)(row + F) * nbk, 2 * nbk); // (up)
                    }
                }
                float o[4];
                dot4(q, d, xq, xd, nbk, o);
                h_shared[rr[0] / F][rr[0] % F] = silu(o[0]) * o[1];
                if (rr[1] != rr[0]) h_shared[rr[1] / F][rr[1] % F] = silu(o[2]) * o[3];
            }
            const uint64_t tb = t == 0 ? now_ns() : 0;
            barrier_wait();
            const uint64_t tc = t == 0 ? now_ns() : 0;
            for (int e = 0; e < m; e++) quantize_q8(h_shared[e], F, hq[e], hd[e]);
            // phase 2: y = sum_e w_e * down_e h_e, output rows split over threads
            volatile uint32_t *resp = C.resp_io + C.resp_base + (size_t)l * C.resp_stride;
            float *y = (float *)&resp[MB_VEC];
            const int o0 = K * t / T, o1 = K * (t + 1) / T;
            for (int row = o0; row < o1; row += 4) {
                float acc[4] = {0, 0, 0, 0};
                for (int e = 0; e < m; e++) {
                    const uint8_t *base = C.exp_ptr[(size_t)l * C.ne + eids[e]];
                    const uint8_t *qs = base + C.dn_qs;
                    const uint16_t *dd = (const uint16_t *)(base + C.dn_d);
                    const uint8_t *q[4];
                    const uint16_t *d[4];
                    for (int j = 0; j < 4; j++) {
                        const int rj = row + j < o1 ? row + j : row;
                        q[j] = qs + (size_t)rj * nbf * 16;
                        d[j] = dd + (size_t)rj * nbf;
                    }
                    if (row + PF_ROWS < o1) pf_row(qs + (size_t)(row + PF_ROWS) * nbf * 16, dd + (size_t)(row + PF_ROWS) * nbf, 4 * nbf);
                    float o[4];
                    dot4(q, d, hq[e], hd[e], nbf, o);
                    for (int j = 0; j < 4; j++) acc[j] += ew[e] * o[j];
                }
                for (int j = 0; j < 4 && row + j < o1; j++) y[row + j] = acc[j];
            }
            _mm_sfence(); // drain this thread's write-combining buffers before the barrier
            const uint64_t td = t == 0 ? now_ns() : 0;
            barrier_wait();
            if (t == 0) {
                const uint64_t te = now_ns();
                atomic_fetch_add_explicit(&stat_ph[0], ta - t0, memory_order_relaxed);
                atomic_fetch_add_explicit(&stat_ph[1], tb - ta, memory_order_relaxed);
                atomic_fetch_add_explicit(&stat_ph[2], tc - tb, memory_order_relaxed);
                atomic_fetch_add_explicit(&stat_ph[3], td - tc, memory_order_relaxed);
                atomic_fetch_add_explicit(&stat_ph[4], te - td, memory_order_relaxed);
                _mm_sfence(); // write-combined memory: every thread's y stores are globally visible (barrier above) ...
                atomic_store_explicit((_Atomic uint32_t *)&resp[MB_SEQ], seq, memory_order_release);
                _mm_sfence(); // ... before the sequence number, which is flushed out right away
                atomic_fetch_add_explicit(&stat_experts, m, memory_order_relaxed);
                atomic_fetch_add_explicit(&stat_layers, 1, memory_order_relaxed);
                atomic_fetch_add_explicit(&stat_ns, now_ns() - t0, memory_order_relaxed);
            }
        }
        barrier_wait(); // nobody may still be reading this step's mailbox when the host starts the next one
        if (t == 0) atomic_store_explicit(&done_seq, seq, memory_order_release);
    }
}

int moe_cpu_start(const moe_cpu_cfg *cfg) {
    C = *cfg;
    if (C.nthreads > MAXT || C.K > MAXK || C.F > MAXF) return -1;
    atomic_store(&quit, 0);
    atomic_store(&go_seq, 0);
    atomic_store(&done_seq, 0);
    for (int i = 0; i < C.nthreads; i++)
        if (pthread_create(&th[i], NULL, worker, (void *)(intptr_t)i) != 0) return -2;
    return 0;
}

// Start step `seq` (nonzero, increasing). Call right before submitting the GPU step.
void moe_cpu_go(uint32_t seq) { atomic_store_explicit(&go_seq, seq, memory_order_release); }

// Wait until the workers finished step `seq` (they finish no later than the GPU's last combine).
void moe_cpu_wait(uint32_t seq) {
    while (atomic_load_explicit(&done_seq, memory_order_acquire) != seq) spin_pause();
}

void moe_cpu_stop(void) {
    atomic_store(&quit, 1);
    for (int i = 0; i < C.nthreads; i++) pthread_join(th[i], NULL);
}

void moe_cpu_stats(uint64_t *experts, uint64_t *layers, uint64_t *ns) {
    *experts = atomic_load(&stat_experts);
    *layers = atomic_load(&stat_layers);
    *ns = atomic_load(&stat_ns);
}

void moe_cpu_phases(uint64_t ph[5]) { for (int i = 0; i < 5; i++) ph[i] = atomic_load(&stat_ph[i]); }

void moe_cpu_stats_reset(void) {
    for (int i = 0; i < 5; i++) atomic_store(&stat_ph[i], 0);
    atomic_store(&stat_experts, 0);
    atomic_store(&stat_layers, 0);
    atomic_store(&stat_ns, 0);
}
