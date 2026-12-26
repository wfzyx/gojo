// gojo Qwen4 (qwen4exp) expert kernels: K-quant row dot products (AVX2) against a Q8 activation vector.
//
// Expert matrices keep their GGUF quantisation bit for bit, but each 256-element superblock's fields are split into
// separate arrays (same total bytes) so that the GPU and the CPU read aligned 16/32-byte chunks:
//   qs   : 128 B per block (Q4_K/Q5_K/IQ4_XS qs, Q6_K ql)
//   qh   : Q5_K 32 B, Q6_K 64 B per block
//   meta : Q4_K/Q5_K 16 B (d, dmin, scales[12]); Q6_K 16 B (scales[16]); IQ4_XS 8 B (d, scales_h, scales_l[4])
//   d2   : Q6_K only, f16 d (2 B per block)
// Block b of a matrix = row * (K / 256) + superblock.
//
// GSQ-RCO mixed-precision GGUFs also use Q4_0, Q2_K, Q3_K, IQ4_NL, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS and IQ3_S ("raw" types).
// Those matrices keep the native GGUF row-major block layout (no field split) in the `qs` array; their dot products
// dequantise a 256-element superblock to f32 (exact ggml grids, qwen4exp_iq_tables.h) and multiply with the Q8 activation.
#pragma once
#include <immintrin.h>
#include <stdint.h>
#include <string.h>
#include "qwen4exp_iq_tables.h"

enum {
    QX_Q4_0 = 2, QX_Q2_K = 10, QX_Q3_K = 11, QX_Q4_K = 12, QX_Q5_K = 13, QX_Q6_K = 14, QX_IQ2_XXS = 16, QX_IQ2_XS = 17,
    QX_IQ3_XXS = 18, QX_IQ4_NL = 20, QX_IQ3_S = 21, QX_IQ2_S = 22, QX_IQ4_XS = 23, QX_Q2_0 = 42,
    QX_Q8_0X = 43, // GGML Q8_0 as a raw expert type (internal code: 8 is the dense field-split Q8_0 on the GPU); 34-byte blocks of 32
};

// types stored as native GGUF blocks (everything but the four field-split fast types)
static inline int qx_is_raw(int t) { return t != QX_Q4_K && t != QX_Q5_K && t != QX_Q6_K && t != QX_IQ4_XS; }

typedef struct { uint32_t qs, qh, meta, d2; } qx_mat; // byte offsets of the field arrays inside an expert record

// bytes of 256 elements in the native GGUF layout (Q4_0 / IQ4_NL: eight 18-byte blocks of 32)
static inline int qx_native_bytes(int t) {
    switch (t) {
    case QX_Q4_K: return 144;
    case QX_Q5_K: return 176;
    case QX_Q6_K: return 210;
    case QX_Q4_0: case QX_IQ4_NL: return 144;
    case QX_Q2_0: return 72; // four 18-byte blocks of 64
    case QX_Q8_0X: return 272; // eight 34-byte blocks of 32
    case QX_Q2_K: return 84;
    case QX_Q3_K: case QX_IQ3_S: return 110;
    case QX_IQ2_XXS: return 66;
    case QX_IQ2_XS: return 74;
    case QX_IQ2_S: return 82;
    case QX_IQ3_XXS: return 98;
    default: return 136; // IQ4_XS
    }
}
// Raw rows are K/qx_blk_elems(t) native blocks of qx_blk_bytes(t) bytes: K only needs to be a multiple of the block
// (Q4_0/IQ4_NL 32, Q2_0 64, the others 256), so e.g. a K=640 down projection works for the small-block types.
static inline int qx_blk_elems(int t) { return t == QX_Q4_0 || t == QX_IQ4_NL || t == QX_Q8_0X ? 32 : t == QX_Q2_0 ? 64 : 256; }
static inline int qx_blk_bytes(int t) { return qx_native_bytes(t) * qx_blk_elems(t) / 256; }
static inline int qx_qh_bytes(int t) { return t == QX_Q5_K ? 32 : t == QX_Q6_K ? 64 : 0; }
static inline int qx_meta_bytes(int t) { return t == QX_IQ4_XS ? 8 : 16; }
static inline int qx_d2_bytes(int t) { return t == QX_Q6_K ? 2 : 0; }

// Field layout of a matrix of nb blocks starting at byte `off`; returns the end offset (16-byte aligned).
static inline uint32_t qx_layout(int t, uint32_t nb, uint32_t off, qx_mat *m) {
    if (qx_is_raw(t)) { // native blocks in one array
        m->qs = off; m->qh = m->meta = m->d2 = 0;
        return (off + nb * (uint32_t)qx_native_bytes(t) + 15) & ~15u;
    }
    m->qs = off; off += nb * 128;
    m->qh = off; off += nb * qx_qh_bytes(t);
    m->meta = off; off += nb * qx_meta_bytes(t);
    m->d2 = off; off += nb * qx_d2_bytes(t);
    return (off + 15) & ~15u;
}

// Split nb native blocks into the field arrays.
static inline void qx_repack(int t, const uint8_t *src, uint32_t nb, uint8_t *base, qx_mat m) {
    const int nbytes = qx_native_bytes(t);
    if (qx_is_raw(t)) { memcpy(base + m.qs, src, (size_t)nb * nbytes); return; }
    for (uint32_t b = 0; b < nb; b++) {
        const uint8_t *s = src + (size_t)b * nbytes;
        switch (t) {
        case QX_Q4_K:
            memcpy(base + m.meta + b * 16, s, 16);
            memcpy(base + m.qs + b * 128, s + 16, 128);
            break;
        case QX_Q5_K:
            memcpy(base + m.meta + b * 16, s, 16);
            memcpy(base + m.qh + b * 32, s + 16, 32);
            memcpy(base + m.qs + b * 128, s + 48, 128);
            break;
        case QX_Q6_K:
            memcpy(base + m.qs + b * 128, s, 128);
            memcpy(base + m.qh + b * 64, s + 128, 64);
            memcpy(base + m.meta + b * 16, s + 192, 16);
            memcpy(base + m.d2 + b * 2, s + 208, 2);
            break;
        default: // IQ4_XS
            memcpy(base + m.meta + b * 8, s, 8);
            memcpy(base + m.qs + b * 128, s + 8, 128);
            break;
        }
    }
}

// Q8 activation: int8 per element, f32 scale per 32, int16 sum per 16 (for K-quant mins and the Q6_K offset).
typedef struct { int8_t *q; float *d; int16_t *s16; } qx_act;

static inline void qx_quantize(const float *x, int n, qx_act a) {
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
        a.d[b] = amax / 127.0f;
        const __m256 mul = _mm256_set1_ps(amax > 0.0f ? 127.0f / amax : 0.0f);
        const __m256i i0 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v0, mul), _MM_FROUND_TO_NEAREST_INT));
        const __m256i i1 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v1, mul), _MM_FROUND_TO_NEAREST_INT));
        const __m256i i2 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v2, mul), _MM_FROUND_TO_NEAREST_INT));
        const __m256i i3 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v3, mul), _MM_FROUND_TO_NEAREST_INT));
        // i0..i3 hold elements 0-7, 8-15, 16-23, 24-31: horizontal sums give the two per-16 sums
        const __m256i s01 = _mm256_add_epi32(i0, i1), s23 = _mm256_add_epi32(i2, i3);
        __m128i h0 = _mm_add_epi32(_mm256_castsi256_si128(s01), _mm256_extracti128_si256(s01, 1));
        __m128i h1 = _mm_add_epi32(_mm256_castsi256_si128(s23), _mm256_extracti128_si256(s23, 1));
        h0 = _mm_hadd_epi32(h0, h1);    // [a01, a23, b01, b23]
        h0 = _mm_hadd_epi32(h0, h0);    // [a, b, a, b]
        a.s16[2 * b] = (int16_t)_mm_cvtsi128_si32(h0);
        a.s16[2 * b + 1] = (int16_t)_mm_extract_epi32(h0, 1);
        const __m256i p = _mm256_packs_epi16(_mm256_packs_epi32(i0, i1), _mm256_packs_epi32(i2, i3));
        _mm256_storeu_si256((__m256i *)(a.q + b * 32), _mm256_permutevar8x32_epi32(p, perm));
    }
}

static inline float qx_hsum(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

static inline float qx_h2f(const uint8_t *p) { uint16_t h; memcpy(&h, p, 2); return _cvtsh_ss(h); }

static inline void qx_scale_min_k4(int j, const uint8_t *q, int *sc, int *mn) {
    if (j < 4) { *sc = q[j] & 63; *mn = q[j + 4] & 63; }
    else { *sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); *mn = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

// Q4_K / Q5_K (hb != 0): w = d*sc*q - dmin*m per 32-element sub-block.
static inline float qx_dot_q45k(const uint8_t *base, qx_mat m, int b0, int nsb, qx_act y, int q5) {
    const __m256i m4 = _mm256_set1_epi8(0x0F), ones = _mm256_set1_epi16(1), b16 = _mm256_set1_epi8(0x10);
    __m256 acc = _mm256_setzero_ps();
    float mins = 0.0f;
    for (int sb = 0; sb < nsb; sb++) {
        const int b = b0 + sb;
        const uint8_t *meta = base + m.meta + (size_t)b * 16;
        const float d = qx_h2f(meta), dmin = qx_h2f(meta + 2);
        const uint8_t *qs = base + m.qs + (size_t)b * 128;
        __m256i qh = _mm256_setzero_si256();
        if (q5) qh = _mm256_loadu_si256((const __m256i *)(base + m.qh + (size_t)b * 32));
        for (int g = 0; g < 4; g++) {
            const __m256i v = _mm256_loadu_si256((const __m256i *)(qs + 32 * g));
            __m256i lo = _mm256_and_si256(v, m4), hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), m4);
            if (q5) {
                const __m256i ml = _mm256_set1_epi8((char)(1 << (2 * g))), mh = _mm256_set1_epi8((char)(1 << (2 * g + 1)));
                lo = _mm256_or_si256(lo, _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, ml), ml), b16));
                hi = _mm256_or_si256(hi, _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(qh, mh), mh), b16));
            }
            const int yb = sb * 8 + 2 * g;
            const __m256i y0 = _mm256_loadu_si256((const __m256i *)(y.q + yb * 32));
            const __m256i y1 = _mm256_loadu_si256((const __m256i *)(y.q + yb * 32 + 32));
            const __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(lo, y0), ones);
            const __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(hi, y1), ones);
            int sc0, mn0, sc1, mn1;
            qx_scale_min_k4(2 * g, meta + 4, &sc0, &mn0);
            qx_scale_min_k4(2 * g + 1, meta + 4, &sc1, &mn1);
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p0), _mm256_set1_ps(d * sc0 * y.d[yb]), acc);
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p1), _mm256_set1_ps(d * sc1 * y.d[yb + 1]), acc);
            mins += dmin * (mn0 * y.d[yb] * (float)(y.s16[2 * yb] + y.s16[2 * yb + 1]) +
                            mn1 * y.d[yb + 1] * (float)(y.s16[2 * yb + 2] + y.s16[2 * yb + 3]));
        }
    }
    return qx_hsum(acc) - mins;
}

// Q6_K: w = d * sc[16-element group] * (q - 32), q 6-bit.
static inline float qx_dot_q6k(const uint8_t *base, qx_mat m, int b0, int nsb, qx_act y) {
    const __m256i m4 = _mm256_set1_epi8(0x0F), m30 = _mm256_set1_epi8(0x30);
    __m256 acc = _mm256_setzero_ps();
    float corr = 0.0f;
    for (int sb = 0; sb < nsb; sb++) {
        const int b = b0 + sb;
        const uint8_t *ql = base + m.qs + (size_t)b * 128, *qh = base + m.qh + (size_t)b * 64;
        const int8_t *sc = (const int8_t *)(base + m.meta + (size_t)b * 16);
        const float d = qx_h2f(base + m.d2 + (size_t)b * 2);
        for (int n = 0; n < 2; n++) {
            const __m256i L0 = _mm256_loadu_si256((const __m256i *)(ql + 64 * n));
            const __m256i L1 = _mm256_loadu_si256((const __m256i *)(ql + 64 * n + 32));
            const __m256i H = _mm256_loadu_si256((const __m256i *)(qh + 32 * n));
            __m256i q[4];
            q[0] = _mm256_or_si256(_mm256_and_si256(L0, m4), _mm256_and_si256(_mm256_slli_epi16(H, 4), m30));
            q[1] = _mm256_or_si256(_mm256_and_si256(L1, m4), _mm256_and_si256(_mm256_slli_epi16(H, 2), m30));
            q[2] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(L0, 4), m4), _mm256_and_si256(H, m30));
            q[3] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(L1, 4), m4), _mm256_and_si256(_mm256_srli_epi16(H, 2), m30));
            for (int i = 0; i < 4; i++) {
                const int yb = sb * 8 + 4 * n + i;
                const int s0 = sc[8 * n + 2 * i], s1 = sc[8 * n + 2 * i + 1];
                const __m256i yy = _mm256_loadu_si256((const __m256i *)(y.q + yb * 32));
                const __m256i scv = _mm256_set_m128i(_mm_set1_epi16((short)s1), _mm_set1_epi16((short)s0));
                const __m256i p = _mm256_madd_epi16(_mm256_maddubs_epi16(q[i], yy), scv);
                const float f = d * y.d[yb];
                acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_set1_ps(f), acc);
                corr += 32.0f * f * (float)(s0 * y.s16[2 * yb] + s1 * y.s16[2 * yb + 1]);
            }
        }
    }
    return qx_hsum(acc) - corr;
}

static const int8_t qx_kvalues_iq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

// IQ4_XS: w = d * (ls - 32) * kvalues[q] per 32-element sub-block.
static inline float qx_dot_iq4xs(const uint8_t *base, qx_mat m, int b0, int nsb, qx_act y) {
    const __m256i m4 = _mm256_set1_epi8(0x0F), ones = _mm256_set1_epi16(1);
    const __m256i tbl = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)qx_kvalues_iq4nl));
    __m256 acc = _mm256_setzero_ps();
    for (int sb = 0; sb < nsb; sb++) {
        const int b = b0 + sb;
        const uint8_t *meta = base + m.meta + (size_t)b * 8;
        const float d = qx_h2f(meta);
        uint16_t sh;
        memcpy(&sh, meta + 2, 2);
        const uint8_t *sl = meta + 4;
        const uint8_t *qs = base + m.qs + (size_t)b * 128;
        for (int ib = 0; ib < 8; ib += 2) {
            const __m256i v = _mm256_loadu_si256((const __m256i *)(qs + 16 * ib));
            const __m256i lo = _mm256_and_si256(v, m4), hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), m4);
            for (int j = 0; j < 2; j++) {
                const __m256i w = j == 0 ? _mm256_permute2x128_si256(lo, hi, 0x20) : _mm256_permute2x128_si256(lo, hi, 0x31);
                const __m256i q = _mm256_shuffle_epi8(tbl, w);
                const int k = ib + j, yb = sb * 8 + k;
                const __m256i yy = _mm256_loadu_si256((const __m256i *)(y.q + yb * 32));
                const __m256i p = _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_sign_epi8(q, q), _mm256_sign_epi8(yy, q)), ones);
                const int ls = ((sl[k / 2] >> (4 * (k % 2))) & 0xF) | (((sh >> (2 * k)) & 3) << 4);
                acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(p), _mm256_set1_ps(d * (float)(ls - 32) * y.d[yb]), acc);
            }
        }
    }
    return qx_hsum(acc);
}

// ---- raw (native GGUF layout) types: dequantise one 256-element superblock (exactly ggml's dequantize_row_*) ----
static inline float qx_sgn(uint32_t signs, int j) { return (signs >> j) & 1u ? -1.0f : 1.0f; }

// 8 consecutive grid values of ggml's 64-bit iq2 grids (stored as lo/hi u32 pairs) / one iq3 u32 grid entry
static inline uint8_t qx_gb(const uint32_t *grid32, int idx, int j) { return (uint8_t)(grid32[idx] >> (8 * j)); }

static inline void qx_deq256_scalar(int t, const uint8_t *s, float *y) {
    switch (t) {
    case QX_Q2_0:
        for (int b = 0; b < 4; b++) {
            const float d = qx_h2f(s + b * 18);
            for (int j = 0; j < 64; j++) y[b * 64 + j] = (float)((int)((s[b * 18 + 2 + j / 4] >> ((j % 4) * 2)) & 3) - 1) * d;
        }
        break;
    case QX_Q8_0X:
        for (int b = 0; b < 8; b++) {
            const float d = qx_h2f(s + b * 34);
            for (int j = 0; j < 32; j++) y[b * 32 + j] = d * (float)(int8_t)s[b * 34 + 2 + j];
        }
        break;
    case QX_Q4_0: case QX_IQ4_NL:
        for (int b = 0; b < 8; b++) {
            const float d = qx_h2f(s + b * 18);
            for (int j = 0; j < 16; j++) {
                const int lo = s[b * 18 + 2 + j] & 0xF, hi = s[b * 18 + 2 + j] >> 4;
                y[b * 32 + j] = t == QX_Q4_0 ? d * (lo - 8) : d * qx_kvalues_iq4nl[lo];
                y[b * 32 + 16 + j] = t == QX_Q4_0 ? d * (hi - 8) : d * qx_kvalues_iq4nl[hi];
            }
        }
        break;
    case QX_Q2_K: { // scales[16], qs[64], d, dmin
        const float d = qx_h2f(s + 80), dmin = qx_h2f(s + 82);
        for (int n = 0; n < 2; n++)
            for (int jq = 0; jq < 4; jq++)
                for (int l = 0; l < 32; l++) {
                    const int sc = s[8 * n + 2 * jq + (l >> 4)];
                    y[128 * n + 32 * jq + l] = d * (sc & 15) * ((s[16 + 32 * n + l] >> (2 * jq)) & 3) - dmin * (sc >> 4);
                }
        break;
    }
    case QX_Q3_K: { // hmask[32], qs[64], scales[12], d
        const float d = qx_h2f(s + 108);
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
    case QX_IQ2_XXS: { // d, then per 32 elements two u32: 4 grid indices | 4 x 7-bit signs, 4-bit scale
        const float d = qx_h2f(s);
        for (int ib = 0; ib < 8; ib++) {
            uint32_t a0, a1;
            memcpy(&a0, s + 2 + 8 * ib, 4);
            memcpy(&a1, s + 6 + 8 * ib, 4);
            const float db = d * (0.5f + (a1 >> 28)) * 0.25f;
            for (int l = 0; l < 4; l++) {
                const int gi = (a0 >> (8 * l)) & 255;
                const uint32_t sg = qx_ksigns_iq2xs[(a1 >> (7 * l)) & 127];
                for (int j = 0; j < 8; j++) y[32 * ib + 8 * l + j] = db * qx_gb(qx_iq2xxs_grid, 2 * gi + (j >> 2), j & 3) * qx_sgn(sg, j);
            }
        }
        break;
    }
    case QX_IQ2_XS: { // d, u16 qs[32] (9-bit grid index | 7-bit signs), scales[8]
        const float d = qx_h2f(s);
        for (int ib = 0; ib < 8; ib++)
            for (int l = 0; l < 4; l++) {
                uint16_t q;
                memcpy(&q, s + 2 + 2 * (4 * ib + l), 2);
                const float db = d * (0.5f + (l < 2 ? s[66 + ib] & 15 : s[66 + ib] >> 4)) * 0.25f;
                const uint32_t sg = qx_ksigns_iq2xs[q >> 9];
                for (int j = 0; j < 8; j++) y[32 * ib + 8 * l + j] = db * qx_gb(qx_iq2xs_grid, 2 * (q & 511) + (j >> 2), j & 3) * qx_sgn(sg, j);
            }
        break;
    }
    case QX_IQ2_S: { // d, qs[32], signs[32], qh[8], scales[8]
        const float d = qx_h2f(s);
        for (int ib = 0; ib < 8; ib++)
            for (int l = 0; l < 4; l++) {
                const float db = d * (0.5f + (l < 2 ? s[74 + ib] & 15 : s[74 + ib] >> 4)) * 0.25f;
                const int gi = s[2 + 4 * ib + l] | ((s[66 + ib] << (8 - 2 * l)) & 0x300);
                const uint32_t sg = s[34 + 4 * ib + l];
                for (int j = 0; j < 8; j++) y[32 * ib + 8 * l + j] = db * qx_gb(qx_iq2s_grid, 2 * gi + (j >> 2), j & 3) * qx_sgn(sg, j);
            }
        break;
    }
    case QX_IQ3_XXS: { // d, qs[64], u32 scales_and_signs[8]
        const float d = qx_h2f(s);
        for (int ib = 0; ib < 8; ib++) {
            uint32_t aux;
            memcpy(&aux, s + 66 + 4 * ib, 4);
            const float db = d * (0.5f + (aux >> 28)) * 0.5f;
            for (int l = 0; l < 4; l++) {
                const uint32_t sg = qx_ksigns_iq2xs[(aux >> (7 * l)) & 127];
                for (int j = 0; j < 8; j++) y[32 * ib + 8 * l + j] = db * qx_gb(qx_iq3xxs_grid, s[2 + 8 * ib + 2 * l + (j >> 2)], j & 3) * qx_sgn(sg, j);
            }
        }
        break;
    }
    default: { // QX_IQ3_S: d, qs[64], qh[8], signs[32], scales[4]
        const float d = qx_h2f(s);
        for (int ib = 0; ib < 8; ib++) {
            const int sc = ib & 1 ? s[106 + (ib >> 1)] >> 4 : s[106 + (ib >> 1)] & 15;
            const float db = d * (1 + 2 * sc);
            for (int l = 0; l < 4; l++) {
                const uint32_t sg = s[74 + 4 * ib + l];
                for (int j = 0; j < 8; j++) {
                    const int hf = j >> 2;
                    const int gi = s[2 + 8 * ib + 2 * l + hf] | ((s[66 + ib] << (8 - 2 * l - hf)) & 256);
                    y[32 * ib + 8 * l + j] = db * qx_gb(qx_iq3s_grid, gi, j & 3) * qx_sgn(sg, j);
                }
            }
        }
        break;
    }
    }
}

// one small native block (32 elements Q4_0 / IQ4_NL, 64 elements Q2_0) to f32
static inline void qx_dequant_row_raw_scalar(int t, const uint8_t *s, float *y, int n) {
    const float d = qx_h2f(s);
    if (t == QX_Q2_0) {
        for (int j = 0; j < n; j++) y[j] = (float)((int)((s[2 + j / 4] >> ((j % 4) * 2)) & 3) - 1) * d;
        return;
    }
    if (t == QX_Q8_0X) {
        for (int j = 0; j < 32; j++) y[j] = d * (float)(int8_t)s[2 + j];
        return;
    }
    for (int j = 0; j < 16; j++) {
        const int lo = s[2 + j] & 0xF, hi = s[2 + j] >> 4;
        y[j] = t == QX_Q4_0 ? d * (lo - 8) : d * qx_kvalues_iq4nl[lo];
        y[16 + j] = t == QX_Q4_0 ? d * (hi - 8) : d * qx_kvalues_iq4nl[hi];
    }
}

// ---- AVX2 dequant of IQ2_XXS / IQ2_S / Q2_0: the same f32 values as the scalar code above, bit for bit ----
// (every element is (db * grid_byte) * (+-1) resp. (float)(q - 1) * d: each step is one correctly rounded f32 op or an
// exact sign flip, so the vector and scalar results are identical; qwen4exp_kern_test.c checks it.)
#ifdef __AVX2__
// 8 grid bytes (one 64-bit iq2 grid entry) x db, with the sign byte `sg` applied (bit j set: element j negative)
static inline __m256 qx_iq2_w8(const uint32_t *grid32, int gi, __m256 db, uint32_t sg) {
    const __m256 g = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i *)(grid32 + 2 * gi))));
    const __m256i sel = _mm256_setr_epi32(1, 2, 4, 8, 16, 32, 64, 128);
    const __m256i neg = _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_set1_epi32((int)sg), sel), sel);
    return _mm256_xor_ps(_mm256_mul_ps(db, g), _mm256_castsi256_ps(_mm256_slli_epi32(neg, 31)));
}

static inline void qx_deq_iq2xxs_avx2(const uint8_t *s, float *y) {
    const float d = qx_h2f(s);
    for (int ib = 0; ib < 8; ib++) {
        uint32_t a0, a1;
        memcpy(&a0, s + 2 + 8 * ib, 4);
        memcpy(&a1, s + 6 + 8 * ib, 4);
        const __m256 db = _mm256_set1_ps(d * (0.5f + (a1 >> 28)) * 0.25f);
        for (int l = 0; l < 4; l++)
            _mm256_storeu_ps(y + 32 * ib + 8 * l, qx_iq2_w8(qx_iq2xxs_grid, (a0 >> (8 * l)) & 255, db, qx_ksigns_iq2xs[(a1 >> (7 * l)) & 127]));
    }
}

static inline void qx_deq_iq2s_avx2(const uint8_t *s, float *y) {
    const float d = qx_h2f(s);
    for (int ib = 0; ib < 8; ib++)
        for (int l = 0; l < 4; l++) {
            const __m256 db = _mm256_set1_ps(d * (0.5f + (l < 2 ? s[74 + ib] & 15 : s[74 + ib] >> 4)) * 0.25f);
            const int gi = s[2 + 4 * ib + l] | ((s[66 + ib] << (8 - 2 * l)) & 0x300);
            _mm256_storeu_ps(y + 32 * ib + 8 * l, qx_iq2_w8(qx_iq2s_grid, gi, db, s[34 + 4 * ib + l]));
        }
}

// n (multiple of 8) Q2_0 elements of one 18-byte block: (q - 1) * d
static inline void qx_deq_q20_avx2(const uint8_t *s, float *y, int n) {
    const __m256 d = _mm256_set1_ps(qx_h2f(s));
    const __m256i sh = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14), three = _mm256_set1_epi32(3), one = _mm256_set1_epi32(1);
    for (int j = 0; j < n; j += 8) {
        uint16_t b;
        memcpy(&b, s + 2 + j / 4, 2);
        const __m256i q = _mm256_sub_epi32(_mm256_and_si256(_mm256_srlv_epi32(_mm256_set1_epi32(b), sh), three), one);
        _mm256_storeu_ps(y + j, _mm256_mul_ps(_mm256_cvtepi32_ps(q), d));
    }
}
#endif

static inline void qx_deq256(int t, const uint8_t *s, float *y) {
#ifdef __AVX2__
    if (t == QX_IQ2_XXS) { qx_deq_iq2xxs_avx2(s, y); return; }
    if (t == QX_IQ2_S) { qx_deq_iq2s_avx2(s, y); return; }
    if (t == QX_Q2_0) { for (int b = 0; b < 4; b++) qx_deq_q20_avx2(s + b * 18, y + b * 64, 64); return; }
#endif
    qx_deq256_scalar(t, s, y);
}

static inline void qx_dequant_row_raw(int t, const uint8_t *s, float *y, int n) {
#ifdef __AVX2__
    if (t == QX_Q2_0) { qx_deq_q20_avx2(s, y, n); return; }
#endif
    qx_dequant_row_raw_scalar(t, s, y, n);
}

// Raw types: row of K elements dequantised superblock by superblock, then dotted with the Q8 activation.
static inline float qx_dot_raw(int t, const uint8_t *base, qx_mat m, int row, int K, qx_act y) {
    const int be = qx_blk_elems(t), bb = qx_blk_bytes(t), nblk = K / be;
    const uint8_t *src = base + m.qs + (size_t)row * nblk * bb;
    __m256 acc = _mm256_setzero_ps();
    float w[256] __attribute__((aligned(32)));
    const int ng = be / 32; // 32-element activation groups per block
    for (int blk = 0; blk < nblk; blk++) {
        if (be == 256) qx_deq256(t, src + (size_t)blk * bb, w);
        else qx_dequant_row_raw(t, src + (size_t)blk * bb, w, be);
        for (int g = 0; g < ng; g++) {
            const int yb = blk * ng + g;
            __m256 a = _mm256_setzero_ps();
            for (int j = 0; j < 32; j += 8) {
                const __m256i q = _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(y.q + yb * 32 + j)));
                a = _mm256_fmadd_ps(_mm256_loadu_ps(w + g * 32 + j), _mm256_cvtepi32_ps(q), a);
            }
            acc = _mm256_fmadd_ps(a, _mm256_set1_ps(y.d[yb]), acc);
        }
    }
    return qx_hsum(acc);
}

// Row `row` of a matrix of type t with K columns.
static inline float qx_dot(int t, const uint8_t *base, qx_mat m, int row, int K, qx_act y) {
    const int nsb = K / 256;
    switch (t) {
    case QX_Q4_K: return qx_dot_q45k(base, m, row * nsb, nsb, y, 0);
    case QX_Q5_K: return qx_dot_q45k(base, m, row * nsb, nsb, y, 1);
    case QX_Q6_K: return qx_dot_q6k(base, m, row * nsb, nsb, y);
    case QX_IQ4_XS: return qx_dot_iq4xs(base, m, row * nsb, nsb, y);
    default: return qx_dot_raw(t, base, m, row, K, y); // GSQ-RCO types
    }
}

// prefetch one row's field data
static inline void qx_pf_row(int t, const uint8_t *base, qx_mat m, int row, int K) {
    const int nsb = K / 256;
    const size_t b = (size_t)row * nsb;
    if (qx_is_raw(t)) {
        const int bb = qx_blk_bytes(t), nblk = K / qx_blk_elems(t);
        for (int c = 0; c < nblk * bb; c += 64) _mm_prefetch((const char *)base + m.qs + (size_t)row * nblk * bb + c, _MM_HINT_T0);
        return;
    }
    for (int c = 0; c < nsb * 128; c += 64) _mm_prefetch((const char *)base + m.qs + b * 128 + c, _MM_HINT_T0);
    const int qhb = qx_qh_bytes(t);
    for (int c = 0; c < nsb * qhb; c += 64) _mm_prefetch((const char *)base + m.qh + b * qhb + c, _MM_HINT_T0);
    _mm_prefetch((const char *)base + m.meta + b * qx_meta_bytes(t), _MM_HINT_T0);
}
