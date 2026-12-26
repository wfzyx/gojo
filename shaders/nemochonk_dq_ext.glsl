// nemochonk dequant extension (included at the end of nemochonk_dq.glsl).
//   * adds IQ1_S (19), IQ1_M (29) and MXFP4 (39), which the generic_mv reference core does not have;
//   * nc_dq32(): decodes one 32-element unit of a quantized row into 32 floats, with a fast path per quant type
//     (block header loaded once per unit instead of once per element) and a per-element fallback through
//     dequant_elem() for the K-quants that are not on the hot path of the IQ2/IQ1 expert tensors.
//
// Addressing convention (important): `base` is the 64-bit address of the TENSOR (256-byte aligned) and `row_b` the byte
// offset of the row inside the tensor (expert * expert_stride + row * row_bytes). Every 16/32-bit load is derived from
// `base`/`base + row_b + even offset`, so declared alignments hold even when an expert stride is only 2-byte aligned.

layout(buffer_reference, std430, buffer_reference_align = 2) readonly buffer WRefH { uint16_t v[]; };


const float KV_FP4[16] = float[16](0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 0.0, -1.0, -2.0, -3.0, -4.0, -6.0, -8.0, -12.0);

uint nc_row_bytes(uint ty, uint k) {
    if (ty == 19u) return (k / 256u) * 50u;  // IQ1_S
    if (ty == 29u) return (k / 256u) * 56u;  // IQ1_M
    if (ty == 39u) return (k / 32u) * 17u;   // MXFP4
    return row_bytes(ty, k);
}

// ksigns_iq2xs[i] = i | (parity(i) << 7) for i < 128 (verified against the reference table): no LUT load
uint ksa(uint i) { return i | ((bitCount(i) & 1u) << 7u); }

uint hb(WRefH h, uint off) { return (uint(h.v[off >> 1u]) >> ((off & 1u) * 8u)) & 255u; }
float hh(WRefH h, uint idx) { return unpackHalf2x16(uint(h.v[idx])).x; }
int s8(uint b) { return b >= 128u ? int(b) - 256 : int(b); }

// Decode unit `u` (32 consecutive elements, elements [32u, 32u+32)) of the row at byte offset row_b.
void nc_dq32(uint64_t base, uint64_t row_b, uint ty, uint u, out float v[32]) {
    WRef w = WRef(base);
    if (ty == 16u) { // IQ2_XXS: 66 B / 256
        WRefH h = WRefH(base + row_b + uint64_t(u >> 3u) * 66ul);
        uint i = 1u + (u & 7u) * 4u;
        uint a0 = uint(h.v[i]) | (uint(h.v[i + 1u]) << 16u);
        uint a1 = uint(h.v[i + 2u]) | (uint(h.v[i + 3u]) << 16u);
        float db = hh(h, 0u) * (0.5 + float(a1 >> 28u)) * 0.25;
        [[unroll]] for (uint l = 0u; l < 4u; l++) {
            uint gi = (a0 >> (8u * l)) & 255u;
            uint g0 = iq2xxs_g(2u * gi), g1 = iq2xxs_g(2u * gi + 1u);
            uint sg = ksa((a1 >> (7u * l)) & 127u);
            [[unroll]] for (uint e = 0u; e < 8u; e++) {
                float x = db * float(((e < 4u ? g0 : g1) >> (8u * (e & 3u))) & 255u);
                v[l * 8u + e] = (((sg >> e) & 1u) != 0u) ? -x : x;
            }
        }
        return;
    }
    if (ty == 17u) { // IQ2_XS: 74 B / 256
        WRefH h = WRefH(base + row_b + uint64_t(u >> 3u) * 74ul);
        uint ib32 = u & 7u;
        uint scb = hb(h, 66u + ib32);
        float d = hh(h, 0u);
        [[unroll]] for (uint l = 0u; l < 4u; l++) {
            uint qv = uint(h.v[1u + 4u * ib32 + l]);
            float db = d * (0.5 + float(l < 2u ? (scb & 15u) : (scb >> 4u))) * 0.25;
            uint gi = qv & 511u;
            uint g0 = iq2xs_g(2u * gi), g1 = iq2xs_g(2u * gi + 1u);
            uint sg = ksa(qv >> 9u);
            [[unroll]] for (uint e = 0u; e < 8u; e++) {
                float x = db * float(((e < 4u ? g0 : g1) >> (8u * (e & 3u))) & 255u);
                v[l * 8u + e] = (((sg >> e) & 1u) != 0u) ? -x : x;
            }
        }
        return;
    }
    if (ty == 22u) { // IQ2_S: 82 B / 256 (d, qs[32] @2, signs[32] @34, qh[8] @66, scales[8] @74)
        WRefH h = WRefH(base + row_b + uint64_t(u >> 3u) * 82ul);
        uint ib32 = u & 7u;
        uint scb = hb(h, 74u + ib32);
        uint qh = hb(h, 66u + ib32);
        float d = hh(h, 0u);
        [[unroll]] for (uint l = 0u; l < 4u; l++) {
            float db = d * (0.5 + float(l < 2u ? (scb & 15u) : (scb >> 4u))) * 0.25;
            uint gi = hb(h, 2u + 4u * ib32 + l) | ((qh << (8u - 2u * l)) & 0x300u);
            uint g0 = iq2s_g(2u * gi), g1 = iq2s_g(2u * gi + 1u);
            uint sg = hb(h, 34u + 4u * ib32 + l);
            [[unroll]] for (uint e = 0u; e < 8u; e++) {
                float x = db * float(((e < 4u ? g0 : g1) >> (8u * (e & 3u))) & 255u);
                v[l * 8u + e] = (((sg >> e) & 1u) != 0u) ? -x : x;
            }
        }
        return;
    }
    if (ty == 18u) { // IQ3_XXS: 98 B / 256 (d, qs[64] @2, scales_and_signs u32[8] @66)
        WRefH h = WRefH(base + row_b + uint64_t(u >> 3u) * 98ul);
        uint ib32 = u & 7u;
        uint i = 33u + ib32 * 2u;
        uint aux = uint(h.v[i]) | (uint(h.v[i + 1u]) << 16u);
        float db = hh(h, 0u) * (0.5 + float(aux >> 28u)) * 0.5;
        [[unroll]] for (uint l = 0u; l < 4u; l++) {
            uint sg = ksa((aux >> (7u * l)) & 127u);
            uint q0 = iq3xxs_g(hb(h, 2u + ib32 * 8u + 2u * l));
            uint q1 = iq3xxs_g(hb(h, 2u + ib32 * 8u + 2u * l + 1u));
            [[unroll]] for (uint e = 0u; e < 8u; e++) {
                float x = db * float(((e < 4u ? q0 : q1) >> (8u * (e & 3u))) & 255u);
                v[l * 8u + e] = (((sg >> e) & 1u) != 0u) ? -x : x;
            }
        }
        return;
    }
    if (ty == 21u) { // IQ3_S: 110 B / 256 (d, qs[64] @2, qh[8] @66, signs[32] @74, scales[4] @106)
        WRefH h = WRefH(base + row_b + uint64_t(u >> 3u) * 110ul);
        uint ib32 = u & 7u;
        uint sc = hb(h, 106u + (ib32 >> 1u));
        sc = ((ib32 & 1u) == 0u) ? (sc & 15u) : (sc >> 4u);
        float db = hh(h, 0u) * float(1u + 2u * sc);
        uint qh = hb(h, 66u + ib32);
        [[unroll]] for (uint l = 0u; l < 4u; l++) {
            uint sg = hb(h, 74u + ib32 * 4u + l);
            [[unroll]] for (uint hf = 0u; hf < 2u; hf++) {
                uint gi = hb(h, 2u + ib32 * 8u + 2u * l + hf) | ((qh << (8u - 2u * l - hf)) & 256u);
                uint g = iq3s_g(gi);
                [[unroll]] for (uint e4 = 0u; e4 < 4u; e4++) {
                    uint e = hf * 4u + e4;
                    float x = db * float((g >> (8u * e4)) & 255u);
                    v[l * 8u + e] = (((sg >> e) & 1u) != 0u) ? -x : x;
                }
            }
        }
        return;
    }
    if (ty == 19u) { // IQ1_S: 50 B / 256 (d, qs[32] @2, qh u16[8] @34)
        WRefH h = WRefH(base + row_b + uint64_t(u >> 3u) * 50ul);
        uint ib32 = u & 7u;
        uint qh = uint(h.v[17u + ib32]);
        float dl = hh(h, 0u) * float(2u * ((qh >> 12u) & 7u) + 1u);
        float delta = ((qh & 0x8000u) != 0u) ? -0.125 : 0.125;
        [[unroll]] for (uint l = 0u; l < 4u; l++) {
            uint gi = hb(h, 2u + 4u * ib32 + l) | (((qh >> (3u * l)) & 7u) << 8u);
            uint g0 = iq1s_g(2u * gi), g1 = iq1s_g(2u * gi + 1u);
            [[unroll]] for (uint e = 0u; e < 8u; e++) {
                v[l * 8u + e] = dl * (float(s8(((e < 4u ? g0 : g1) >> (8u * (e & 3u))) & 255u)) + delta);
            }
        }
        return;
    }
    if (ty == 29u) { // IQ1_M: 56 B / 256 (qs[32] @0, qh[16] @32, scales u16[4] @48; the f16 super-scale lives in the scales' top nibbles)
        WRefH h = WRefH(base + row_b + uint64_t(u >> 3u) * 56ul);
        uint ib32 = u & 7u;
        uint s0 = uint(h.v[24]), s1 = uint(h.v[25]), s2 = uint(h.v[26]), s3 = uint(h.v[27]);
        float d = unpackHalf2x16((s0 >> 12u) | ((s1 >> 8u) & 0x00f0u) | ((s2 >> 4u) & 0x0f00u) | (s3 & 0xf000u)).x;
        uint sw = uint(h.v[24u + (ib32 >> 1u)]);
        uint sh = 6u * (ib32 & 1u);
        float dl1 = d * float(2u * ((sw >> sh) & 7u) + 1u);
        float dl2 = d * float(2u * ((sw >> (sh + 3u)) & 7u) + 1u);
        uint qh0 = hb(h, 32u + 2u * ib32), qh1 = hb(h, 33u + 2u * ib32);
        uint gi0 = hb(h, 4u * ib32 + 0u) | ((qh0 << 8u) & 0x700u);
        uint gi1 = hb(h, 4u * ib32 + 1u) | ((qh0 << 4u) & 0x700u);
        uint gi2 = hb(h, 4u * ib32 + 2u) | ((qh1 << 8u) & 0x700u);
        uint gi3 = hb(h, 4u * ib32 + 3u) | ((qh1 << 4u) & 0x700u);
        float dt0 = ((qh0 & 0x08u) != 0u) ? -0.125 : 0.125;
        float dt1 = ((qh0 & 0x80u) != 0u) ? -0.125 : 0.125;
        float dt2 = ((qh1 & 0x08u) != 0u) ? -0.125 : 0.125;
        float dt3 = ((qh1 & 0x80u) != 0u) ? -0.125 : 0.125;
        uint gis[4] = uint[4](gi0, gi1, gi2, gi3);
        float dts[4] = float[4](dt0, dt1, dt2, dt3);
        [[unroll]] for (uint l = 0u; l < 4u; l++) {
            float dl = l < 2u ? dl1 : dl2;
            uint g0 = iq1s_g(2u * gis[l]), g1 = iq1s_g(2u * gis[l] + 1u);
            [[unroll]] for (uint e = 0u; e < 8u; e++) {
                v[l * 8u + e] = dl * (float(s8(((e < 4u ? g0 : g1) >> (8u * (e & 3u))) & 255u)) + dts[l]);
            }
        }
        return;
    }
    if (ty == 20u) { // IQ4_NL: 18 B / 32
        WRefH h = WRefH(base + row_b + uint64_t(u) * 18ul);
        float d = hh(h, 0u);
        [[unroll]] for (uint j = 0u; j < 16u; j++) {
            uint q = hb(h, 2u + j);
            v[j] = d * KVALUES_IQ4NL[q & 15u];
            v[j + 16u] = d * KVALUES_IQ4NL[q >> 4u];
        }
        return;
    }
    if (ty == 23u) { // IQ4_XS: 136 B / 256
        WRefH h = WRefH(base + row_b + uint64_t(u >> 3u) * 136ul);
        uint sb = u & 7u;
        uint sh = uint(h.v[1]);
        uint sl = hb(h, 4u + (sb >> 1u));
        uint sl4 = ((sb & 1u) == 0u) ? (sl & 15u) : (sl >> 4u);
        float dl = hh(h, 0u) * float(int(sl4 | (((sh >> (2u * sb)) & 3u) << 4u)) - 32);
        [[unroll]] for (uint j = 0u; j < 16u; j++) {
            uint q = hb(h, 8u + sb * 16u + j);
            v[j] = dl * KVALUES_IQ4NL[q & 15u];
            v[j + 16u] = dl * KVALUES_IQ4NL[q >> 4u];
        }
        return;
    }
    if (ty == 8u) { // Q8_0: 34 B / 32
        WRefH h = WRefH(base + row_b + uint64_t(u) * 34ul);
        float d = hh(h, 0u);
        [[unroll]] for (uint j = 0u; j < 16u; j++) {
            uint p2 = uint(h.v[1u + j]);
            v[2u * j] = d * float(s8(p2 & 255u));
            v[2u * j + 1u] = d * float(s8(p2 >> 8u));
        }
        return;
    }
    if (ty == 12u) { // Q4_K: 144 B / 256 (d, dmin, scales[12] @4, qs[128] @16); unit = 32-element sub-block
        WRefH h = WRefH(base + row_b + uint64_t(u >> 3u) * 144ul);
        uint sb = u & 7u;
        float d = hh(h, 0u), dmin = hh(h, 1u);
        uint sc, mn;
        if (sb < 4u) {
            sc = hb(h, 4u + sb) & 63u;
            mn = hb(h, 8u + sb) & 63u;
        } else {
            sc = (hb(h, 12u + sb - 4u) & 15u) | ((hb(h, 4u + sb - 4u) >> 6u) << 4u);
            mn = (hb(h, 12u + sb - 4u) >> 4u) | ((hb(h, 8u + sb - 4u) >> 6u) << 4u);
        }
        float dl = d * float(sc), ml = dmin * float(mn);
        uint qo = 16u + (sb >> 1u) * 32u;
        [[unroll]] for (uint j = 0u; j < 32u; j++) {
            uint qb = hb(h, qo + j);
            v[j] = dl * float((sb & 1u) == 0u ? (qb & 15u) : (qb >> 4u)) - ml;
        }
        return;
    }
    if (ty == 39u) { // MXFP4: 17 B / 32 (e8m0 scale, qs[16]); odd block size -> byte reads relative to the aligned base
        uint64_t p = row_b + uint64_t(u) * 17ul;
        uint e = rd_u8(w, p);
        float d = (e < 2u) ? uintBitsToFloat(0x00200000u << e) : uintBitsToFloat((e - 1u) << 23u);
        [[unroll]] for (uint j = 0u; j < 16u; j++) {
            uint q = rd_u8(w, p + 1ul + uint64_t(j));
            v[j] = d * KV_FP4[q & 15u];
            v[j + 16u] = d * KV_FP4[q >> 4u];
        }
        return;
    }
    // everything else (F32/F16/BF16, Q4_0, Q2_K, Q3_K, Q5_K, Q6_K): reference per-element decode
    for (uint j = 0u; j < 32u; j++) v[j] = dequant_elem(w, ty, row_b, u * 32u + j);
}
