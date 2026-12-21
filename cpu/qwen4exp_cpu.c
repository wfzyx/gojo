// CPU side of gojo's Qwen4 (qwen4exp) expert offload: pinned worker threads computing the routed experts that the
// GPU's address table marks as not resident (address 0), reading them from pinned host memory.
//
// Protocol (per decode step `seq`, per MoE layer l, mailbox records):
//   GPU -> req[l]  : ncpu, ids[8], weights[8], x[K] ... then seq (written last)
//   CPU -> resp[l] : y[K] = sum over CPU experts of w_e * down_e(silu(gate_e x) * up_e x) ... then seq
// The GPU posts every layer (ncpu may be 0), so the workers walk the layers in order. A step covers layers [l0, l1)
// and ntok tokens; token t of layer l uses record l * tmax + t (spec decode verifies several tokens per step).
#define _GNU_SOURCE
#include "qwen4exp_kern.h"
#include <math.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

typedef struct {
    uint32_t gu_t, up_t, dn_t; // ggml types of gate, of up (GSQ-RCO: may differ from gate) and of down
    qx_mat gate, up, down;   // field offsets inside the expert record
} qx_layer;

typedef struct {
    int nlayers, ne, K, F, topk;
    volatile uint32_t *io;
    volatile uint32_t *resp_io;
    uint32_t req_base, req_stride, resp_base, resp_stride;
    const uint8_t *const *exp_ptr; // [nlayers * ne]
    const uint64_t *tbl;           // [nlayers * ne] GPU address table (0 = computed here)
    const qx_layer *layers;        // [nlayers]
    int nthreads;
    const int *cpus;
    int tmax;
} qx_cpu_cfg;

enum { MB_SEQ = 0, MB_NCPU = 1, MB_IDS = 2, MB_W = 10, MB_ZC = 18, MB_VEC = 32 };
#define MAXT 32
#define MAXK 4096
#define MAXF 1024
#define MAXE 8
#define PF_ROWS 8

static qx_cpu_cfg C;
static pthread_t th[MAXT];
static _Atomic uint32_t go_seq, done_seq, quit;
static _Atomic uint32_t go_l0, go_l1, go_ntok;
static _Atomic uint32_t bar_count, bar_gen;
static _Atomic uint64_t stat_experts, stat_layers, stat_ns;
static _Atomic uint64_t stat_ph[5];

static void barrier_wait(void) {
    const uint32_t gen = atomic_load_explicit(&bar_gen, memory_order_acquire);
    if (atomic_fetch_add_explicit(&bar_count, 1, memory_order_acq_rel) == (uint32_t)C.nthreads - 1) {
        atomic_store_explicit(&bar_count, 0, memory_order_relaxed);
        atomic_store_explicit(&bar_gen, gen + 1, memory_order_release);
    } else {
        while (atomic_load_explicit(&bar_gen, memory_order_acquire) == gen) _mm_pause();
    }
}

static inline float silu(float x) { return x / (1.0f + expf(-x)); }

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + ts.tv_nsec;
}

#define MAXTOK 4
#define MAXP (MAXE * MAXTOK)

static int cpu_null;
static float hp_shared[MAXP][MAXF] __attribute__((aligned(64)));

static void *worker(void *arg) {
    const int t = (int)(intptr_t)arg, T = C.nthreads;
    if (C.cpus) {
        cpu_set_t cs;
        CPU_ZERO(&cs);
        CPU_SET(C.cpus[t], &cs);
        pthread_setaffinity_np(pthread_self(), sizeof cs, &cs);
    }
    static __thread int8_t xq[MAXTOK][MAXK] __attribute__((aligned(32)));
    static __thread float xd[MAXTOK][MAXK / 32];
    static __thread int16_t xs[MAXTOK][MAXK / 16];
    static __thread int8_t hq[MAXP][MAXF] __attribute__((aligned(32)));
    static __thread float hd[MAXP][MAXF / 32];
    static __thread int16_t hs[MAXP][MAXF / 16];
    const int K = C.K, F = C.F;
    uint32_t last = 0;
    for (;;) {
        uint32_t seq;
        while ((seq = atomic_load_explicit(&go_seq, memory_order_acquire)) == last) {
            if (atomic_load_explicit(&quit, memory_order_relaxed)) return NULL;
            _mm_pause();
        }
        last = seq;
        const int l0 = (int)atomic_load_explicit(&go_l0, memory_order_relaxed);
        const int l1 = (int)atomic_load_explicit(&go_l1, memory_order_relaxed);
        const int ntok = (int)atomic_load_explicit(&go_ntok, memory_order_relaxed);
        for (int l = l0; l < l1 && ntok > 0; l++) {
            // every token's request of this layer (the GPU posts them from one dispatch)
            volatile uint32_t *req[MAXTOK];
            for (int tk = 0; tk < ntok; tk++) {
                req[tk] = C.io + C.req_base + ((size_t)l * C.tmax + tk) * C.req_stride;
                while (atomic_load_explicit((_Atomic uint32_t *)&req[tk][MB_SEQ], memory_order_acquire) != seq) {
                    if (atomic_load_explicit(&quit, memory_order_relaxed)) return NULL;
                    _mm_pause();
                }
            }
            // (token, expert) pairs the CPU computes, grouped by expert: a shared expert's rows are read once
            int np = 0, pt[MAXP];
            uint32_t pid[MAXP];
            float pw[MAXP];
            int used[MAXTOK] = {0};
            for (int tk = 0; tk < ntok; tk++) {
                if (req[tk][MB_NCPU] == 0) continue;
                for (int k = 0; k < C.topk; k++) {
                    const uint32_t id = req[tk][MB_IDS + k];
                    if (C.tbl[(size_t)l * C.ne + id] != 0 || ((req[tk][MB_ZC] >> k) & 1u)) continue;
                    union { uint32_t u; float f; } w = {req[tk][MB_W + k]};
                    int j = np++;
                    while (j > 0 && pid[j - 1] > id) { pid[j] = pid[j - 1]; pt[j] = pt[j - 1]; pw[j] = pw[j - 1]; j--; }
                    pid[j] = id; pt[j] = tk; pw[j] = w.f;
                    used[tk] = 1;
                }
            }
            if (np == 0) continue;
            if (cpu_null) { // debug (GOJO_CPU_NULL): answer zeros at once, to time the GPU alone
                if (t == 0) {
                    for (int tk = 0; tk < ntok; tk++) if (used[tk]) {
                        volatile uint32_t *rp = C.resp_io + C.resp_base + ((size_t)l * C.tmax + tk) * C.resp_stride;
                        for (int i = 0; i < K; i++) ((float *)&rp[MB_VEC])[i] = 0.0f;
                        _mm_sfence();
                        atomic_store_explicit((_Atomic uint32_t *)&rp[MB_SEQ], seq, memory_order_release);
                    }
                }
                continue;
            }
            const uint64_t t0 = t == 0 ? now_ns() : 0;
            const qx_layer *L = &C.layers[l];
            const uint8_t *eb[MAXP];
            int g0[MAXP], ng = 0; // group starts (pairs of one expert)
            for (int p = 0; p < np; p++) {
                eb[p] = C.exp_ptr[(size_t)l * C.ne + pid[p]];
                if (p == 0 || pid[p] != pid[p - 1]) g0[ng++] = p;
            }
            g0[ng] = np;
            for (int tk = 0; tk < ntok; tk++) if (used[tk]) qx_quantize((const float *)&req[tk][MB_VEC], K, (qx_act){xq[tk], xd[tk], xs[tk]});
            const uint64_t ta = t == 0 ? now_ns() : 0;
            // phase 1: h_p = silu(gate_e x_t) * up_e x_t over (expert, row) items split over threads
            const int total = ng * F;
            const int r0 = (int)((int64_t)total * t / T), r1 = (int)((int64_t)total * (t + 1) / T);
            for (int r = r0; r < r1; r++) {
                const int g = r / F, row = r % F;
                const int rp = r + PF_ROWS;
                if (rp < r1) {
                    qx_pf_row(L->gu_t, eb[g0[rp / F]], L->gate, rp % F, K);
                    qx_pf_row(L->up_t, eb[g0[rp / F]], L->up, rp % F, K);
                }
                for (int p = g0[g]; p < g0[g + 1]; p++) {
                    const qx_act xa = {xq[pt[p]], xd[pt[p]], xs[pt[p]]};
                    const float gv = qx_dot(L->gu_t, eb[p], L->gate, row, K, xa);
                    const float uv = qx_dot(L->up_t, eb[p], L->up, row, K, xa);
                    hp_shared[p][row] = silu(gv) * uv;
                }
            }
            const uint64_t tb = t == 0 ? now_ns() : 0;
            barrier_wait();
            const uint64_t tc = t == 0 ? now_ns() : 0;
            for (int p = 0; p < np; p++) qx_quantize(hp_shared[p], F, (qx_act){hq[p], hd[p], hs[p]});
            // phase 2: y_t = sum over t's pairs of w_p * down_e h_p, output rows split over threads
            float *y[MAXTOK];
            volatile uint32_t *resp[MAXTOK];
            for (int tk = 0; tk < ntok; tk++) {
                resp[tk] = C.resp_io + C.resp_base + ((size_t)l * C.tmax + tk) * C.resp_stride;
                y[tk] = (float *)&resp[tk][MB_VEC];
            }
            const int o0 = K * t / T, o1 = K * (t + 1) / T;
            for (int row = o0; row < o1; row++) {
                float acc[MAXTOK] = {0};
                for (int g = 0; g < ng; g++) {
                    if (row + PF_ROWS < o1) qx_pf_row(L->dn_t, eb[g0[g]], L->down, row + PF_ROWS, F);
                    for (int p = g0[g]; p < g0[g + 1]; p++)
                        acc[pt[p]] += pw[p] * qx_dot(L->dn_t, eb[p], L->down, row, F, (qx_act){hq[p], hd[p], hs[p]});
                }
                for (int tk = 0; tk < ntok; tk++) if (used[tk]) y[tk][row] = acc[tk];
            }
            _mm_sfence();
            const uint64_t td = t == 0 ? now_ns() : 0;
            barrier_wait();
            if (t == 0) {
                const uint64_t te = now_ns();
                atomic_fetch_add_explicit(&stat_ph[0], ta - t0, memory_order_relaxed);
                atomic_fetch_add_explicit(&stat_ph[1], tb - ta, memory_order_relaxed);
                atomic_fetch_add_explicit(&stat_ph[2], tc - tb, memory_order_relaxed);
                atomic_fetch_add_explicit(&stat_ph[3], td - tc, memory_order_relaxed);
                atomic_fetch_add_explicit(&stat_ph[4], te - td, memory_order_relaxed);
                _mm_sfence();
                for (int tk = 0; tk < ntok; tk++) if (used[tk]) atomic_store_explicit((_Atomic uint32_t *)&resp[tk][MB_SEQ], seq, memory_order_release);
                _mm_sfence();
                atomic_fetch_add_explicit(&stat_experts, np, memory_order_relaxed);
                atomic_fetch_add_explicit(&stat_layers, 1, memory_order_relaxed);
                atomic_fetch_add_explicit(&stat_ns, now_ns() - t0, memory_order_relaxed);
            }
        }
        barrier_wait();
        if (t == 0) atomic_store_explicit(&done_seq, seq, memory_order_release);
    }
}

int qx_cpu_start(const qx_cpu_cfg *cfg) {
    cpu_null = getenv("GOJO_CPU_NULL") != NULL;
    C = *cfg;
    if (C.nthreads > MAXT || C.K > MAXK || C.F > MAXF || C.topk > MAXE) return -1;
    atomic_store(&quit, 0);
    atomic_store(&go_seq, 0);
    atomic_store(&done_seq, 0);
    for (int i = 0; i < C.nthreads; i++)
        if (pthread_create(&th[i], NULL, worker, (void *)(intptr_t)i) != 0) return -2;
    return 0;
}

void qx_cpu_go(uint32_t seq, uint32_t l0, uint32_t l1, uint32_t ntok) {
    atomic_store_explicit(&go_l0, l0, memory_order_relaxed);
    atomic_store_explicit(&go_l1, l1, memory_order_relaxed);
    atomic_store_explicit(&go_ntok, ntok, memory_order_relaxed);
    atomic_store_explicit(&go_seq, seq, memory_order_release);
}

void qx_cpu_wait(uint32_t seq) {
    while (atomic_load_explicit(&done_seq, memory_order_acquire) != seq) _mm_pause();
}

void qx_cpu_stop(void) {
    atomic_store(&quit, 1);
    for (int i = 0; i < C.nthreads; i++) pthread_join(th[i], NULL);
}

void qx_cpu_stats(uint64_t *experts, uint64_t *layers, uint64_t *ns) {
    *experts = atomic_load(&stat_experts);
    *layers = atomic_load(&stat_layers);
    *ns = atomic_load(&stat_ns);
}

void qx_cpu_phases(uint64_t ph[5]) { for (int i = 0; i < 5; i++) ph[i] = atomic_load(&stat_ph[i]); }

// Repack helper exported to the host program: split nb native blocks of type t into field arrays at base.
uint32_t qx_layout_c(uint32_t t, uint32_t nb, uint32_t off, qx_mat *m) { return qx_layout((int)t, nb, off, m); }
void qx_repack_c(uint32_t t, const uint8_t *src, uint32_t nb, uint8_t *base, const qx_mat *m) { qx_repack((int)t, src, nb, base, *m); }

// Host-side row dequantisation for the token embedding and the PLE table (native layout, any supported type), so the
// GPU never has to hold either.
static void deq_q45k_block(const uint8_t *s, float *y, int q5) {
    const float d = qx_h2f(s), dmin = qx_h2f(s + 2);
    const uint8_t *sc = s + 4, *qh = s + 16, *qs = q5 ? s + 48 : s + 16;
    for (int g = 0; g < 4; g++) {
        int sc0, m0, sc1, m1;
        qx_scale_min_k4(2 * g, sc, &sc0, &m0);
        qx_scale_min_k4(2 * g + 1, sc, &sc1, &m1);
        for (int l = 0; l < 32; l++) {
            int lo = qs[32 * g + l] & 0xF, hi = qs[32 * g + l] >> 4;
            if (q5) { lo |= ((qh[l] >> (2 * g)) & 1) << 4; hi |= ((qh[l] >> (2 * g + 1)) & 1) << 4; }
            y[64 * g + l] = d * sc0 * lo - dmin * m0;
            y[64 * g + 32 + l] = d * sc1 * hi - dmin * m1;
        }
    }
}

// Row dequantisation (f32) of n elements of any type the model can use: the fast K-quants and every GSQ-RCO type
// (token embedding and PLE rows, and requantising mixed-type dense concatenations on the host).
void qx_dequant_row(uint32_t t, const uint8_t *src, float *y, int n) {
    switch (t) {
    case 0: memcpy(y, src, (size_t)n * 4); return; // F32
    case 1: for (int i = 0; i < n; i++) y[i] = qx_h2f(src + 2 * i); return; // F16
    case 30: // BF16
        for (int i = 0; i < n; i++) {
            uint32_t u = (uint32_t)src[2 * i] << 16 | (uint32_t)src[2 * i + 1] << 24;
            memcpy(&y[i], &u, 4);
        }
        return;
    case 2: case 20: // Q4_0 / IQ4_NL: 18-byte blocks of 32
        for (int b = 0; b < n / 32; b++) {
            const uint8_t *s = src + b * 18;
            const float d = qx_h2f(s);
            for (int j = 0; j < 16; j++) {
                const int lo = s[2 + j] & 0xF, hi = s[2 + j] >> 4;
                y[b * 32 + j] = t == 2 ? d * (lo - 8) : d * qx_kvalues_iq4nl[lo];
                y[b * 32 + 16 + j] = t == 2 ? d * (hi - 8) : d * qx_kvalues_iq4nl[hi];
            }
        }
        return;
    case 3: // Q4_1: d, m, 16 bytes
        for (int b = 0; b < n / 32; b++) {
            const uint8_t *s = src + b * 20;
            const float d = qx_h2f(s), mn = qx_h2f(s + 2);
            for (int j = 0; j < 16; j++) {
                y[b * 32 + j] = d * (s[4 + j] & 0xF) + mn;
                y[b * 32 + 16 + j] = d * (s[4 + j] >> 4) + mn;
            }
        }
        return;
    case 6: case 7: { // Q5_0 (d, qh[4], qs[16]) / Q5_1 (d, m, qh[4], qs[16])
        const int hb = t == 6 ? 22 : 24, o = t == 6 ? 6 : 8;
        for (int b = 0; b < n / 32; b++) {
            const uint8_t *s = src + b * hb;
            const float d = qx_h2f(s), mn = t == 7 ? qx_h2f(s + 2) : 0.0f;
            uint32_t qh;
            memcpy(&qh, s + (t == 6 ? 2 : 4), 4);
            for (int j = 0; j < 16; j++) {
                const int lo = (s[o + j] & 0xF) | (((qh >> j) & 1) << 4), hi = (s[o + j] >> 4) | (((qh >> (j + 16)) & 1) << 4);
                y[b * 32 + j] = t == 6 ? d * (lo - 16) : d * lo + mn;
                y[b * 32 + 16 + j] = t == 6 ? d * (hi - 16) : d * hi + mn;
            }
        }
        return;
    }
    case 8: // Q8_0: 34-byte blocks of 32
        for (int b = 0; b < n / 32; b++) {
            const float d = qx_h2f(src + b * 34);
            for (int j = 0; j < 32; j++) y[b * 32 + j] = d * (int8_t)src[b * 34 + 2 + j];
        }
        return;
    default: break;
    }
    for (int b = 0; b < n / 256; b++) {
        const uint8_t *s = src + (size_t)b * qx_native_bytes((int)t);
        float *o = y + b * 256;
        if (t == QX_Q4_K || t == QX_Q5_K) deq_q45k_block(s, o, t == QX_Q5_K);
        else if (t == QX_Q6_K) {
            const uint8_t *ql = s, *qh = s + 128;
            const int8_t *sc = (const int8_t *)(s + 192);
            const float d = qx_h2f(s + 208);
            for (int n2 = 0; n2 < 2; n2++)
                for (int l = 0; l < 32; l++) {
                    const int is = l / 16;
                    const uint8_t L0 = ql[64 * n2 + l], L1 = ql[64 * n2 + l + 32], H = qh[32 * n2 + l];
                    o[128 * n2 + l] = d * sc[8 * n2 + is] * (((L0 & 0xF) | ((H & 3) << 4)) - 32);
                    o[128 * n2 + l + 32] = d * sc[8 * n2 + is + 2] * (((L1 & 0xF) | (((H >> 2) & 3) << 4)) - 32);
                    o[128 * n2 + l + 64] = d * sc[8 * n2 + is + 4] * (((L0 >> 4) | (((H >> 4) & 3) << 4)) - 32);
                    o[128 * n2 + l + 96] = d * sc[8 * n2 + is + 6] * (((L1 >> 4) | (((H >> 6) & 3) << 4)) - 32);
                }
        } else if (t == QX_IQ4_XS) {
            const float d = qx_h2f(s);
            uint16_t sh;
            memcpy(&sh, s + 2, 2);
            for (int sb = 0; sb < 8; sb++) {
                const int ls = (((s[4 + sb / 2] >> (4 * (sb % 2))) & 0xF) | (((sh >> (2 * sb)) & 3) << 4)) - 32;
                for (int j = 0; j < 16; j++) {
                    o[32 * sb + j] = d * ls * qx_kvalues_iq4nl[s[8 + 16 * sb + j] & 0xF];
                    o[32 * sb + 16 + j] = d * ls * qx_kvalues_iq4nl[s[8 + 16 * sb + j] >> 4];
                }
            }
        } else qx_deq256((int)t, s, o); // Q2_K, Q3_K, IQ2_*, IQ3_*
    }
}

// Layout queries for the host program (so the Odin side does not duplicate the per-type tables).
uint32_t qx_native_bytes_c(uint32_t t) { return (uint32_t)qx_native_bytes((int)t); } // bytes of 256 elements
uint32_t qx_is_raw_c(uint32_t t) { return (uint32_t)qx_is_raw((int)t); }              // native GGUF blocks, no field split
