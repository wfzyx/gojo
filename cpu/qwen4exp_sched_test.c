// Runs the qwen4exp CPU workers on synthetic IQ2_XXS / Q2_0 experts with the static split and with the dynamic tile
// scheduler and requires bit-identical outputs.
// cc -O3 -march=x86-64-v3 -mf16c -fno-math-errno -o /tmp/qx_sched_test cpu/qwen4exp_sched_test.c -lm -lpthread && /tmp/qx_sched_test
#include "qwen4exp_cpu.c"

enum { NL = 3, NE = 8, KK = 512, FF = 256, TOPK = 4, NT = 6, TMAX = 2 };

int main(void) {
    srand(7);
    // gate/up: IQ2_XXS (K=512 -> 2 blocks/row), down: Q2_0 (F=256 -> 4 blocks/row)
    const int gu_t = QX_IQ2_XXS, dn_t = QX_Q2_0;
    const size_t gu_row = (size_t)(KK / 256) * qx_blk_bytes(gu_t), dn_row = (size_t)(FF / 64) * qx_blk_bytes(dn_t);
    const size_t gsz = gu_row * FF, dsz = dn_row * KK, rec = 2 * gsz + dsz;
    uint8_t *store = malloc((size_t)NL * NE * rec);
    for (size_t i = 0; i < (size_t)NL * NE * rec; i++) store[i] = (uint8_t)rand();
    // fix the f16 scales: first 2 bytes of each block
    for (int e = 0; e < NL * NE; e++) {
        uint8_t *r = store + (size_t)e * rec;
        for (size_t o = 0; o < 2 * gsz; o += qx_blk_bytes(gu_t)) { uint16_t h = 0x2c00 + rand() % 0x400; memcpy(r + o, &h, 2); }
        for (size_t o = 0; o < dsz; o += qx_blk_bytes(dn_t)) { uint16_t h = 0x2c00 + rand() % 0x400; memcpy(r + 2 * gsz + o, &h, 2); }
    }
    static qx_layer layers[NL];
    for (int l = 0; l < NL; l++) {
        layers[l].gu_t = layers[l].up_t = gu_t; layers[l].dn_t = dn_t;
        layers[l].gate.qs = 0; layers[l].up.qs = (uint32_t)gsz; layers[l].down.qs = (uint32_t)(2 * gsz);
    }
    const uint8_t *exp_ptr[NL * NE];
    uint64_t tbl[NL * NE];
    for (int i = 0; i < NL * NE; i++) { exp_ptr[i] = store + (size_t)i * rec; tbl[i] = (i % 3 == 0); } // 1/3 "resident" (GPU)
    const uint32_t stride = 32 + KK;
    const size_t words = (size_t)NL * TMAX * stride;
    uint32_t *io = calloc(words * 2, 4);
    uint32_t *rio = io + words;
    float out[2][NL * TMAX * KK];
    for (int mode = 0; mode < 2; mode++) {
        if (mode) setenv("GOJO_CPU_STATIC", "1", 1); else unsetenv("GOJO_CPU_STATIC");
        memset(io, 0, words * 2 * 4);
        qx_cpu_cfg cfg = {.nlayers = NL, .ne = NE, .K = KK, .F = FF, .topk = TOPK, .io = io, .resp_io = rio,
                          .req_base = 0, .req_stride = stride, .resp_base = 0, .resp_stride = stride,
                          .exp_ptr = exp_ptr, .tbl = tbl, .layers = layers, .nthreads = NT, .cpus = NULL, .tmax = TMAX};
        if (qx_cpu_start(&cfg)) { puts("start failed"); return 2; }
        for (uint32_t seq = 1; seq <= 5; seq++) {
            srand(100 + seq);
            for (int l = 0; l < NL; l++) for (int tk = 0; tk < TMAX; tk++) {
                uint32_t *r = io + ((size_t)l * TMAX + tk) * stride;
                int n = 0;
                for (int k = 0; k < TOPK; k++) {
                    r[MB_IDS + k] = (uint32_t)((rand() % NE + k) % NE);
                    union { uint32_t u; float f; } w = {0}; w.f = 0.1f + (rand() % 100) / 100.0f; r[2 + TOPK + k] = w.u;
                    if (tbl[l * NE + r[MB_IDS + k]] == 0) n++;
                }
                r[MB_NCPU] = (uint32_t)n; r[2 + 2 * TOPK] = 0;
                for (int i = 0; i < KK; i++) { union { uint32_t u; float f; } v = {0}; v.f = ((rand() % 2001) - 1000) / 500.0f; r[MB_VEC + i] = v.u; }
            }
            qx_cpu_go(seq, 0, NL, TMAX);
            for (int l = 0; l < NL; l++) for (int tk = 0; tk < TMAX; tk++) // GPU posts each layer once its vector is written
                __atomic_store_n(&io[((size_t)l * TMAX + tk) * stride + MB_SEQ], seq, __ATOMIC_RELEASE);
            qx_cpu_wait(seq);
            if (seq == 5) for (int l = 0; l < NL; l++) for (int tk = 0; tk < TMAX; tk++)
                memcpy(out[mode] + ((size_t)l * TMAX + tk) * KK, rio + ((size_t)l * TMAX + tk) * stride + MB_VEC, KK * 4);
        }
        qx_cpu_stop();
    }
    // lookahead apply: a batch posted for layer 1 is applied by the worker while it answers layer 0 (one token, CPU pairs)
    {
        static uint64_t gpu_tbl[NL * NE];
        memset(io, 0, words * 2 * 4);
        qx_cpu_cfg cfg = {.nlayers = NL, .ne = NE, .K = KK, .F = FF, .topk = TOPK, .io = io, .resp_io = rio,
                          .req_stride = stride, .resp_stride = stride, .exp_ptr = exp_ptr, .tbl = tbl, .layers = layers,
                          .nthreads = NT, .tmax = TMAX};
        qx_cpu_start(&cfg);
        qx_cpu_la_init(gpu_tbl);
        const uint32_t ids[2] = {1, 2}; const uint64_t ad[2] = {0x1000, 0x2000};
        int posted = qx_cpu_la_post(1, 2, ids, ad);
        for (int l = 0; l < NL; l++) {
            uint32_t *r = io + ((size_t)l * TMAX) * stride;
            for (int k = 0; k < TOPK; k++) { r[MB_IDS + k] = (uint32_t)(3 * k % NE); r[2 + TOPK + k] = 0x3f800000; }
            r[MB_NCPU] = 1; // ids 3,6 are non-resident (tbl[i] = i % 3 == 0 -> resident), so CPU pairs exist in every layer
            for (int i = 0; i < KK; i++) r[MB_VEC + i] = 0x3f800000;
        }
        qx_cpu_go(9, 0, NL, 1);
        for (int l = 0; l < NL; l++) __atomic_store_n(&io[((size_t)l * TMAX) * stride + MB_SEQ], 9, __ATOMIC_RELEASE);
        qx_cpu_wait(9);
        qx_cpu_stop();
        const int ok = posted && qx_cpu_la_state(1) == 2 && tbl[1 * NE + 1] == 0x1000 && gpu_tbl[1 * NE + 2] == 0x2000 && tbl[NL * NE - 1] != 0x1000;
        printf("lookahead apply: %s\n", ok ? "ok" : "FAILED");
        if (!ok) return 3;
    }
    const int bad = memcmp(out[0], out[1], sizeof out[0]) != 0;
    double sum = 0; for (int i = 0; i < NL * TMAX * KK; i++) sum += out[0][i] * out[0][i];
    printf("dynamic vs static: %s (|y|^2 = %g)\n", bad ? "MISMATCH" : "bit-identical", sum);
    return bad;
}
