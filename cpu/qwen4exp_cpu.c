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

// mailbox record (u32): seq, ncpu, ids[topk], weights[topk], zero-copy mask at 2 + 2 * topk, vector at 32 (topk <= 14)
enum { MB_SEQ = 0, MB_NCPU = 1, MB_IDS = 2, MB_VEC = 32 };
#define MB_W (2 + C.topk)
#define MB_ZC (2 + 2 * C.topk)
#define MAXT 32
#define MAXK 4096
#define MAXF 1024
#define MAXE 16
#define PF_ROWS 8

static qx_cpu_cfg C;
static pthread_t th[MAXT];
static _Atomic uint32_t go_seq, done_seq, quit;
static _Atomic uint32_t go_l0, go_l1, go_ntok;
static _Atomic uint32_t bar_count, bar_gen;
static _Atomic uint64_t stat_experts, stat_layers, stat_ns;
static _Atomic uint64_t stat_ph[5];
// Dynamic tile counters (work stealing): phase 1 hands out chunks of (expert, row) items, phase 2 chunks of output rows.
// Thread 0 re-arms phase 2's counter at the start of phase 1 and phase 1's counter at the start of phase 2: each is idle
// then (the barrier between the phases separates the users). Cache-line separated.
static _Atomic int32_t ctr1 __attribute__((aligned(64)));
static _Atomic int32_t ctr2 __attribute__((aligned(64)));
// Cross-layer lookahead mailbox (decode, one token). The host copies predicted experts of layer l+1 into reserved VRAM
// slots while the CPU computes layer l, then posts them here (state 1). Thread 0 applies a posted batch right before it
// publishes layer l's response: the GPU is still waiting for that response (this call has CPU pairs, so ncpu > 0), so it
// has not started layer l+1's router and every reader of layer l+1's table row (router, expert matvecs, combine, the
// workers' own residency test) sees the new addresses from its first read. State 2 = applied. The host reverts after the step.
#define LA_MAXL 128
#define LA_MAXK 16
static struct { _Atomic uint32_t state; int n; uint32_t id[LA_MAXK]; uint64_t addr[LA_MAXK]; } la_b[LA_MAXL] __attribute__((aligned(64)));
static uint64_t *la_tbl_gpu;
static int sched_static; // GOJO_CPU_STATIC: the old contiguous per-thread split (debug / A-B timing)
#define CH1 4  // rows per phase-1 claim (each row = a gate and an up dot per pair)
#define CH2 8  // rows per phase-2 claim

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

#define MAXTOK 8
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
            // phase 1: h_p = silu(gate_e x_t) * up_e x_t over (expert, row) items; threads claim chunks from a shared
            // counter, so a slow thread (cold pages, SMT sibling, interrupt) only delays its own chunk
            const int total = ng * F;
            if (t == 0) atomic_store_explicit(&ctr2, 0, memory_order_relaxed);
#define P1_PF(r0_, r1_) for (int rq = (r0_); rq < (r1_); rq++) { \
                qx_pf_row(L->gu_t, eb[g0[rq / F]], L->gate, rq % F, K); \
                qx_pf_row(L->up_t, eb[g0[rq / F]], L->up, rq % F, K); }
            int c0, c1;
            if (sched_static) { c0 = (int)((int64_t)total * t / T); c1 = (int)((int64_t)total * (t + 1) / T); }
            else { c0 = atomic_fetch_add_explicit(&ctr1, CH1, memory_order_relaxed); c1 = c0 + CH1; }
            while (c0 < total) {
                int n0, n1;
                if (sched_static) { n0 = total; n1 = total; }
                else { n0 = atomic_fetch_add_explicit(&ctr1, CH1, memory_order_relaxed); n1 = n0 + CH1; }
                if (c1 > total) c1 = total;
                if (sched_static) { // contiguous range: prefetch PF_ROWS ahead like before
                    for (int r = c0; r < c1; r++) {
                        if (r + PF_ROWS < c1) P1_PF(r + PF_ROWS, r + PF_ROWS + 1)
                        const int g = r / F, row = r % F;
                        for (int p = g0[g]; p < g0[g + 1]; p++) {
                            const qx_act xa = {xq[pt[p]], xd[pt[p]], xs[pt[p]]};
                            const float gv = qx_dot(L->gu_t, eb[p], L->gate, row, K, xa);
                            const float uv = qx_dot(L->up_t, eb[p], L->up, row, K, xa);
                            hp_shared[p][row] = silu(gv) * uv;
                        }
                    }
                    break;
                }
                if (n0 < total) P1_PF(n0, n1 < total ? n1 : total) // the next claimed chunk streams in while this one computes
                for (int r = c0; r < c1; r++) {
                    const int g = r / F, row = r % F;
                    for (int p = g0[g]; p < g0[g + 1]; p++) {
                        const qx_act xa = {xq[pt[p]], xd[pt[p]], xs[pt[p]]};
                        const float gv = qx_dot(L->gu_t, eb[p], L->gate, row, K, xa);
                        const float uv = qx_dot(L->up_t, eb[p], L->up, row, K, xa);
                        hp_shared[p][row] = silu(gv) * uv;
                    }
                }
                c0 = n0; c1 = n1;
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
            if (t == 0) atomic_store_explicit(&ctr1, 0, memory_order_relaxed);
            {
                int d0, d1;
                if (sched_static) { d0 = K * t / T; d1 = K * (t + 1) / T; }
                else { d0 = atomic_fetch_add_explicit(&ctr2, CH2, memory_order_relaxed); d1 = d0 + CH2; }
                while (d0 < K) {
                    int n0 = K, n1 = K;
                    if (!sched_static) { n0 = atomic_fetch_add_explicit(&ctr2, CH2, memory_order_relaxed); n1 = n0 + CH2; }
                    if (d1 > K) d1 = K;
                    if (!sched_static && n0 < K)
                        for (int rq = n0; rq < (n1 < K ? n1 : K); rq++) for (int g = 0; g < ng; g++) qx_pf_row(L->dn_t, eb[g0[g]], L->down, rq, F);
                    for (int row = d0; row < d1; row++) {
                        float acc[MAXTOK] = {0};
                        for (int g = 0; g < ng; g++) {
                            if (sched_static && row + PF_ROWS < d1) qx_pf_row(L->dn_t, eb[g0[g]], L->down, row + PF_ROWS, F);
                            for (int p = g0[g]; p < g0[g + 1]; p++)
                                acc[pt[p]] += pw[p] * qx_dot(L->dn_t, eb[p], L->down, row, F, (qx_act){hq[p], hd[p], hs[p]});
                        }
                        for (int tk = 0; tk < ntok; tk++) if (used[tk]) y[tk][row] = acc[tk];
                    }
                    if (sched_static) break;
                    d0 = n0; d1 = n1;
                }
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
                if (ntok == 1 && la_tbl_gpu && l + 1 < l1 && l + 1 < LA_MAXL && atomic_load_explicit(&la_b[l + 1].state, memory_order_acquire) == 1) {
                    for (int i = 0; i < la_b[l + 1].n; i++) {
                        const size_t w = (size_t)(l + 1) * C.ne + la_b[l + 1].id[i];
                        ((uint64_t *)C.tbl)[w] = la_b[l + 1].addr[i];
                        la_tbl_gpu[w] = la_b[l + 1].addr[i];
                    }
                    atomic_store_explicit(&la_b[l + 1].state, 2, memory_order_relaxed);
                }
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
    sched_static = getenv("GOJO_CPU_STATIC") != NULL;
    atomic_store(&ctr1, 0);
    atomic_store(&ctr2, 0);
    C = *cfg;
    if (C.nthreads > MAXT || C.K > MAXK || C.F > MAXF || C.topk > MAXE || C.topk > 14 || C.topk < 1 || C.tmax > MAXTOK) return -1;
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

void qx_cpu_la_init(uint64_t *tbl_gpu) { la_tbl_gpu = tbl_gpu; for (int i = 0; i < LA_MAXL; i++) atomic_store(&la_b[i].state, 0); }
void qx_cpu_la_reset(void) { for (int i = 0; i < LA_MAXL; i++) atomic_store_explicit(&la_b[i].state, 0, memory_order_relaxed); }
// host: batch of copied experts for layer l (ids with GPU addresses); returns 0 if the layer is out of range
int qx_cpu_la_post(uint32_t l, uint32_t n, const uint32_t *ids, const uint64_t *addrs) {
    if (l >= LA_MAXL || n > LA_MAXK || atomic_load_explicit(&la_b[l].state, memory_order_relaxed) != 0) return 0;
    la_b[l].n = (int)n;
    for (uint32_t i = 0; i < n; i++) { la_b[l].id[i] = ids[i]; la_b[l].addr[i] = addrs[i]; }
    atomic_store_explicit(&la_b[l].state, 1, memory_order_release);
    return 1;
}
uint32_t qx_cpu_la_state(uint32_t l) { return l < LA_MAXL ? atomic_load_explicit(&la_b[l].state, memory_order_acquire) : 0; }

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
    case 42: // Q2_0: 18-byte blocks of 64: f16 d, 2-bit q, ((int)q - 1) * d
        for (int b = 0; b < n / 64; b++) {
            const uint8_t *s = src + b * 18;
            const float d = qx_h2f(s);
            for (int j = 0; j < 64; j++) y[b * 64 + j] = (float)((int)((s[2 + j / 4] >> ((j % 4) * 2)) & 3) - 1) * d;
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

// Copy the 5 IQ2/IQ3 lookup grids (4352 uint32 words) into params at byte offset 65536 for GPU shaders.
void qx_copy_iq_grids_c(uint32_t *dst) {
    memcpy(dst + 0,    qx_iq3s_grid,   512  * 4);
    memcpy(dst + 512,  qx_iq2xxs_grid, 512  * 4);
    memcpy(dst + 1024, qx_iq2xs_grid,  1024 * 4);
    memcpy(dst + 2048, qx_iq3xxs_grid, 256  * 4);
    memcpy(dst + 2304, qx_iq2s_grid,   2048 * 4);
}

#include "qwen4exp_iq1m.h"

// nemochonk GPU grid table (8576 words): the 5 grids above, then iq1s_grid (4096 words, lo/hi per u64), then ksigns (128).
void qx_copy_nc_grids_c(uint32_t *dst) {
    qx_copy_iq_grids_c(dst);
    memcpy(dst + 4352, qx_iq1s_grid, 2048 * 8);
    for (int i = 0; i < 128; i++) dst[8448 + i] = qx_ksigns_iq2xs[i];
}

// Float32 -> IEEE 754 binary16 (round-to-nearest-even).
static uint16_t qx_f2h(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t exp = (int32_t)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant = (mant | 0x800000u) >> (1 - exp);
        return (uint16_t)(sign | ((mant + 0x1000u) >> 13));
    } else if (exp >= 31) {
        return (uint16_t)(sign | 0x7BFFu);
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | ((mant + 0x1000u) >> 13));
}

// Convert n_blocks (256 elements each) of ggml IQ1_M (56 B/block) into Q4_0 (8 * 18 = 144 B/block).
void qx_iq1m_to_q4_0_c(const uint8_t *src, uint8_t *dst, uint32_t n_blocks) {
    for (uint32_t i = 0; i < n_blocks; i++) {
        const uint8_t *qs = src + i * 56;
        const uint8_t *qh = qs + 32;
        uint16_t sc[4];
        memcpy(sc, qs + 48, 8);
        uint16_t su = (uint16_t)((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0u) | ((sc[2] >> 4) & 0x0f00u) | (sc[3] & 0xf000u));
        const float d = qx_h2f((const uint8_t *)&su);
        for (int ib = 0; ib < 8; ib++) {
            const float dl1 = d * (2 * ((sc[ib / 2] >> (6 * (ib % 2) + 0)) & 0x7) + 1);
            const float dl2 = d * (2 * ((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 0x7) + 1);
            uint16_t idx[4] = {
                (uint16_t)(qs[0] | ((qh[0] << 8) & 0x700u)),
                (uint16_t)(qs[1] | ((qh[0] << 4) & 0x700u)),
                (uint16_t)(qs[2] | ((qh[1] << 8) & 0x700u)),
                (uint16_t)(qs[3] | ((qh[1] << 4) & 0x700u)),
            };
            float delta[4] = {
                (qh[0] & 0x08u) ? -QX_IQ1S_DELTA : QX_IQ1S_DELTA,
                (qh[0] & 0x80u) ? -QX_IQ1S_DELTA : QX_IQ1S_DELTA,
                (qh[1] & 0x08u) ? -QX_IQ1S_DELTA : QX_IQ1S_DELTA,
                (qh[1] & 0x80u) ? -QX_IQ1S_DELTA : QX_IQ1S_DELTA,
            };
            float y[32];
            for (int l = 0; l < 2; l++) {
                const int8_t *g = (const int8_t *)(qx_iq1s_grid + idx[l]);
                for (int j = 0; j < 8; j++) y[l * 8 + j] = dl1 * (g[j] + delta[l]);
            }
            for (int l = 0; l < 2; l++) {
                const int8_t *g = (const int8_t *)(qx_iq1s_grid + idx[l + 2]);
                for (int j = 0; j < 8; j++) y[16 + l * 8 + j] = dl2 * (g[j] + delta[l + 2]);
            }
            float amax = 0.0f, vmax = 0.0f;
            for (int j = 0; j < 32; j++) {
                float av = y[j] < 0 ? -y[j] : y[j];
                if (av > amax) { amax = av; vmax = y[j]; }
            }
            float qd = vmax / -8.0f;
            float id = qd != 0.0f ? 1.0f / qd : 0.0f;
            uint8_t *ob = dst + (i * 8 + (uint32_t)ib) * 18;
            uint16_t dh = qx_f2h(qd);
            memcpy(ob, &dh, 2);
            for (int j = 0; j < 16; j++) {
                int q0 = (int)(y[j] * id + 8.5f);
                int q1 = (int)(y[j + 16] * id + 8.5f);
                if (q0 < 0) q0 = 0; else if (q0 > 15) q0 = 15;
                if (q1 < 0) q1 = 0; else if (q1 > 15) q1 = 15;
                ob[2 + j] = (uint8_t)(q0 | (q1 << 4));
            }
            qs += 4;
            qh += 2;
        }
    }
}
