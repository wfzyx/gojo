// Qwen4 (qwen4exp) GSQ-RCO mixed-precision weights: raw GGUF decoders for the quantisations that the fast
// field-split kernels do not cover (Q4_0, Q2_K, Q3_K, IQ4_NL, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S).
// Matrices of these types are stored exactly as in the GGUF (rows of blocks, no repacking); `a` (push constant) is the
// matrix's byte offset from the base address (16-byte aligned), and blocks themselves are only 2-byte aligned, so all
// reads are byte reads of the 4-byte-aligned words. Include after common.glsl; needs GL_EXT_buffer_reference.
// The IQ2/IQ3 grids live at byte 0 of the weights buffer (w_u32, cached VRAM; 17.4 KiB, packed by qx_load_dense)
// so SPIR-V never carries 4,352-word constant arrays that stall RADV's nir_opt_copy_prop_vars pass.
#ifndef GSQ_NO_IQ
const uint QX_IQ_U32 = 0u; // grids sit at byte 0 of the weights buffer (cached VRAM)
const uint QX_IQ3S_OFF = 0u;      // 512 words
const uint QX_IQ2XXS_OFF = 512u;  // 512 words
const uint QX_IQ2XS_OFF = 1024u;  // 1024 words
const uint QX_IQ3XXS_OFF = 2048u; // 256 words
const uint QX_IQ2S_OFF = 2304u;   // 2048 words
uint ksign_iq2xs(uint s) { return s | (uint(bitCount(s) & 1) << 7u); }
#endif

layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer GsqRef { uint u[]; };

bool gsq_is(uint ty) {
    return ty == 2u || ty == 10u || ty == 11u || ty == 16u || ty == 17u || ty == 18u || ty == 20u || ty == 21u || ty == 22u || ty == 39u || ty == 42u || ty == 43u;
}

const float GSQ_KV_IQ4NL[16] = float[16](-127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0, 1.0, 13.0, 25.0, 38.0, 53.0, 69.0, 89.0, 113.0);

const int GSQ_KV_MXFP4[16] = int[16](0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12);

// bytes of one row of K elements
uint gsq_rowbytes(uint ty, uint K) {
    if (ty == 2u || ty == 20u) return (K / 32u) * 18u;
    if (ty == 42u) return (K / 64u) * 18u; // Q2_0: K need only be a multiple of 64
    if (ty == 39u) return (K / 32u) * 17u; // MXFP4: u8 E8M0 scale, 16 bytes of nibbles
    if (ty == 43u) return (K / 32u) * 34u; // Q8_0 experts (internal code 43; 8 is the dense field-split Q8_0)
    if (ty == 10u) return (K / 256u) * 84u;
    if (ty == 11u || ty == 21u) return (K / 256u) * 110u;
    if (ty == 16u) return (K / 256u) * 66u;
    if (ty == 17u) return (K / 256u) * 74u;
    if (ty == 18u) return (K / 256u) * 98u;
    return (K / 256u) * 82u; // IQ2_S
}

uint gsq_u8(GsqRef w, uint b) { return (w.u[b >> 2] >> ((b & 3u) * 8u)) & 255u; }
uint gsq_u16(GsqRef w, uint b) { return gsq_u8(w, b) | (gsq_u8(w, b + 1u) << 8u); }
uint gsq_u32(GsqRef w, uint b) { return gsq_u16(w, b) | (gsq_u16(w, b + 2u) << 16u); }
float gsq_f16(GsqRef w, uint b) { return unpackHalf2x16(gsq_u16(w, b)).x; }

// element k of the row starting at byte rb
float gsq_elem(GsqRef w, uint ty, uint rb, uint k) {
    if (ty == 2u || ty == 20u) { // Q4_0 / IQ4_NL: 32 elements / 18 bytes: f16 d, 16 bytes of nibbles
        const uint j = k & 31u, p = rb + (k >> 5u) * 18u;
        const float d = gsq_f16(w, p);
        const uint q = gsq_u8(w, p + 2u + (j & 15u)), nib = j < 16u ? (q & 15u) : (q >> 4u);
        return ty == 2u ? d * float(int(nib) - 8) : d * GSQ_KV_IQ4NL[nib];
    }
    if (ty == 39u) { // MXFP4: 32 elements / 17 bytes: E8M0 scale e (half: 2^(e-128)), nibble j of byte j & 15 (j < 16: low, else high)
        const uint j = k & 31u, p = rb + (k >> 5u) * 17u;
        const uint e = gsq_u8(w, p);
        const uint q = gsq_u8(w, p + 1u + (j & 15u)), nib = j < 16u ? (q & 15u) : (q >> 4u);
        const float d = uintBitsToFloat(e < 2u ? (0x00200000u << e) : ((e - 1u) << 23u));
        return float(GSQ_KV_MXFP4[nib]) * d;
    }
    if (ty == 43u) { // Q8_0: 32 elements / 34 bytes: f16 d, 32 int8
        const uint j = k & 31u, p = rb + (k >> 5u) * 34u;
        const uint q = gsq_u8(w, p + 2u + j);
        return gsq_f16(w, p) * float(int(q << 24u) >> 24);
    }
    if (ty == 42u) { // Q2_0: 64 elements / 18 bytes: f16 d, 16 bytes of 2-bit values; ((int)q - 1) * d
        const uint j = k & 63u, p = rb + (k >> 6u) * 18u;
        const float d = gsq_f16(w, p);
        const uint q = (gsq_u8(w, p + 2u + (j >> 2u)) >> ((j & 3u) * 2u)) & 3u;
        return float(int(q) - 1) * d;
    }
    const uint j = k & 255u, p = rb + (k >> 8u) * (ty == 10u ? 84u : ty == 11u ? 110u : ty == 16u ? 66u : ty == 17u ? 74u : ty == 18u ? 98u : ty == 21u ? 110u : 82u);
    const uint ib32 = j >> 5u, l = (j & 31u) >> 3u, e = j & 7u;
    if (ty == 10u) { // Q2_K: scales[16], qs[64], f16 d, f16 dmin
        const float d = gsq_f16(w, p + 80u), dmin = gsq_f16(w, p + 82u);
        const uint n = j >> 7u, jq = (j & 127u) >> 5u, ll = j & 31u;
        const uint sc = gsq_u8(w, p + n * 8u + jq * 2u + (ll >> 4u));
        const uint qb = gsq_u8(w, p + 16u + n * 32u + ll);
        return d * float(sc & 15u) * float((qb >> (2u * jq)) & 3u) - dmin * float(sc >> 4u);
    }
    if (ty == 11u) { // Q3_K: hmask[32], qs[64], scales[12], f16 d
        const float d = gsq_f16(w, p + 108u);
        const uint n = j >> 7u, jq = (j & 127u) >> 5u, ll = j & 31u;
        const uint is = n * 8u + jq * 2u + (ll >> 4u), grp = is >> 2u, i4 = is & 3u;
        const uint sb_lo = gsq_u8(w, p + 96u + (grp & 1u) * 4u + i4);
        const uint lo = grp >= 2u ? (sb_lo >> 4u) : (sb_lo & 15u);
        const uint hi = (gsq_u8(w, p + 104u + i4) >> (2u * grp)) & 3u;
        const int sc = int(lo | (hi << 4u)) - 32;
        const uint qb = gsq_u8(w, p + 32u + n * 32u + ll), hm = gsq_u8(w, p + ll);
        const int q = int((qb >> (2u * jq)) & 3u) - (((hm >> (n * 4u + jq)) & 1u) != 0u ? 0 : 4);
        return d * float(sc) * float(q);
    }
#ifdef GSQ_NO_IQ
    return 0.0;
#else
    if (ty == 21u) { // IQ3_S: f16 d, qs[64], qh[8], signs[32], scales[4]
        const float d = gsq_f16(w, p);
        uint sc = gsq_u8(w, p + 106u + (ib32 >> 1u));
        sc = (ib32 & 1u) == 0u ? (sc & 15u) : (sc >> 4u);
        const float db = d * float(1u + 2u * sc);
        const uint hf = e >> 2u;
        const uint qs = gsq_u8(w, p + 2u + ib32 * 8u + 2u * l + hf), qh = gsq_u8(w, p + 66u + ib32);
        const uint gi = qs | ((qh << (8u - 2u * l - hf)) & 256u);
        const float v = db * float((w_u32[QX_IQ_U32 + QX_IQ3S_OFF + gi] >> (8u * (e & 3u))) & 255u);
        return ((gsq_u8(w, p + 74u + ib32 * 4u + l) >> e) & 1u) != 0u ? -v : v;
    }
    if (ty == 16u) { // IQ2_XXS: f16 d, 2 x u32 per 32 elements (4 grid indices | 4 x 7-bit signs + 4-bit scale)
        const float d = gsq_f16(w, p);
        const uint a0 = gsq_u32(w, p + 2u + ib32 * 8u), a1 = gsq_u32(w, p + 6u + ib32 * 8u);
        const float db = d * (0.5 + float(a1 >> 28u)) * 0.25;
        const uint gi = (a0 >> (8u * l)) & 255u;
        const float v = db * float((w_u32[QX_IQ_U32 + QX_IQ2XXS_OFF + 2u * gi + (e >> 2u)] >> (8u * (e & 3u))) & 255u);
        return ((ksign_iq2xs((a1 >> (7u * l)) & 127u) >> e) & 1u) != 0u ? -v : v;
    }
    if (ty == 17u) { // IQ2_XS: f16 d, u16 qs[32] (9-bit index | 7-bit signs), scales[8]
        const float d = gsq_f16(w, p);
        const uint scb = gsq_u8(w, p + 66u + ib32);
        const float db = d * (0.5 + float(l < 2u ? (scb & 15u) : (scb >> 4u))) * 0.25;
        const uint qv = gsq_u16(w, p + 2u + (4u * ib32 + l) * 2u);
        const float v = db * float((w_u32[QX_IQ_U32 + QX_IQ2XS_OFF + 2u * (qv & 511u) + (e >> 2u)] >> (8u * (e & 3u))) & 255u);
        return ((ksign_iq2xs(qv >> 9u) >> e) & 1u) != 0u ? -v : v;
    }
    if (ty == 18u) { // IQ3_XXS: f16 d, qs[64], u32 scales_and_signs[8]
        const float d = gsq_f16(w, p);
        const uint aux = gsq_u32(w, p + 66u + ib32 * 4u);
        const float db = d * (0.5 + float(aux >> 28u)) * 0.5;
        const uint qi = gsq_u8(w, p + 2u + ib32 * 8u + 2u * l + (e >> 2u));
        const float v = db * float((w_u32[QX_IQ_U32 + QX_IQ3XXS_OFF + qi] >> (8u * (e & 3u))) & 255u);
        return ((ksign_iq2xs((aux >> (7u * l)) & 127u) >> e) & 1u) != 0u ? -v : v;
    }
    // IQ2_S: f16 d, qs[32], signs[32], qh[8], scales[8]
    const float d = gsq_f16(w, p);
    const uint scb = gsq_u8(w, p + 74u + ib32);
    const float db = d * (0.5 + float(l < 2u ? (scb & 15u) : (scb >> 4u))) * 0.25;
    const uint qs = gsq_u8(w, p + 2u + 4u * ib32 + l), qh = gsq_u8(w, p + 66u + ib32);
    const uint gi = qs | ((qh << (8u - 2u * l)) & 0x300u);
    const float v = db * float((w_u32[QX_IQ_U32 + QX_IQ2S_OFF + 2u * gi + (e >> 2u)] >> (8u * (e & 3u))) & 255u);
    return ((gsq_u8(w, p + 34u + 4u * ib32 + l) >> e) & 1u) != 0u ? -v : v;
#endif
}
