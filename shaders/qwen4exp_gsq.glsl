// Qwen4 (qwen4exp) GSQ-RCO mixed-precision weights: raw GGUF decoders for the quantisations that the fast
// field-split kernels do not cover (Q4_0, Q2_K, Q3_K, IQ4_NL, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S).
// Matrices of these types are stored exactly as in the GGUF (rows of blocks, no repacking); `a` (push constant) is the
// matrix's byte offset from the base address (16-byte aligned), and blocks themselves are only 2-byte aligned, so all
// reads are byte reads of the 4-byte-aligned words. Include after common.glsl; needs GL_EXT_buffer_reference.
// The IQ2/IQ3 grids are the exact ggml tables (iq_grids.glsl, plus iq3s below).
#include "iq_grids.glsl"
// IQ3_S grid (ggml iq3s_grid), generated from shaders/generic_mv.comp. Do not edit by hand.
const uint IQ3S_GRID[512] = uint[512](
    0x01010101u, 0x01010103u, 0x01010105u, 0x0101010bu, 0x0101010fu, 0x01010301u, 0x01010303u, 0x01010305u,
    0x01010309u, 0x0101030du, 0x01010501u, 0x01010503u, 0x0101050bu, 0x01010707u, 0x01010901u, 0x01010905u,
    0x0101090bu, 0x0101090fu, 0x01010b03u, 0x01010b07u, 0x01010d01u, 0x01010d05u, 0x01010f03u, 0x01010f09u,
    0x01010f0fu, 0x01030101u, 0x01030103u, 0x01030105u, 0x01030109u, 0x01030301u, 0x01030303u, 0x0103030bu,
    0x01030501u, 0x01030507u, 0x0103050fu, 0x01030703u, 0x0103070bu, 0x01030909u, 0x01030d03u, 0x01030d0bu,
    0x01030f05u, 0x01050101u, 0x01050103u, 0x0105010bu, 0x0105010fu, 0x01050301u, 0x01050307u, 0x0105030du,
    0x01050503u, 0x0105050bu, 0x01050701u, 0x01050709u, 0x01050905u, 0x0105090bu, 0x0105090fu, 0x01050b03u,
    0x01050b07u, 0x01050f01u, 0x01050f07u, 0x01070107u, 0x01070303u, 0x0107030bu, 0x01070501u, 0x01070505u,
    0x01070703u, 0x01070707u, 0x0107070du, 0x01070909u, 0x01070b01u, 0x01070b05u, 0x01070d0fu, 0x01070f03u,
    0x01070f0bu, 0x01090101u, 0x01090307u, 0x0109030fu, 0x01090503u, 0x01090509u, 0x01090705u, 0x01090901u,
    0x01090907u, 0x01090b03u, 0x01090f01u, 0x010b0105u, 0x010b0109u, 0x010b0501u, 0x010b0505u, 0x010b050du,
    0x010b0707u, 0x010b0903u, 0x010b090bu, 0x010b090fu, 0x010b0d0du, 0x010b0f07u, 0x010d010du, 0x010d0303u,
    0x010d0307u, 0x010d0703u, 0x010d0b05u, 0x010d0f03u, 0x010f0101u, 0x010f0105u, 0x010f0109u, 0x010f0501u,
    0x010f0505u, 0x010f050du, 0x010f0707u, 0x010f0b01u, 0x010f0b09u, 0x03010101u, 0x03010103u, 0x03010105u,
    0x03010109u, 0x03010301u, 0x03010303u, 0x03010307u, 0x0301030bu, 0x0301030fu, 0x03010501u, 0x03010505u,
    0x03010703u, 0x03010709u, 0x0301070du, 0x03010b09u, 0x03010b0du, 0x03010d03u, 0x03010f05u, 0x03030101u,
    0x03030103u, 0x03030107u, 0x0303010du, 0x03030301u, 0x03030309u, 0x03030503u, 0x03030701u, 0x03030707u,
    0x03030903u, 0x03030b01u, 0x03030b05u, 0x03030f01u, 0x03030f0du, 0x03050101u, 0x03050305u, 0x0305030bu,
    0x0305030fu, 0x03050501u, 0x03050509u, 0x03050705u, 0x03050901u, 0x03050907u, 0x03050b0bu, 0x03050d01u,
    0x03050f05u, 0x03070103u, 0x03070109u, 0x0307010fu, 0x03070301u, 0x03070307u, 0x03070503u, 0x0307050fu,
    0x03070701u, 0x03070709u, 0x03070903u, 0x03070d05u, 0x03070f01u, 0x03090107u, 0x0309010bu, 0x03090305u,
    0x03090309u, 0x03090703u, 0x03090707u, 0x03090905u, 0x0309090du, 0x03090b01u, 0x03090b09u, 0x030b0103u,
    0x030b0301u, 0x030b0307u, 0x030b0503u, 0x030b0701u, 0x030b0705u, 0x030b0b03u, 0x030d0501u, 0x030d0509u,
    0x030d050fu, 0x030d0909u, 0x030d090du, 0x030f0103u, 0x030f0107u, 0x030f0301u, 0x030f0305u, 0x030f0503u,
    0x030f070bu, 0x030f0903u, 0x030f0d05u, 0x030f0f01u, 0x05010101u, 0x05010103u, 0x05010107u, 0x0501010bu,
    0x0501010fu, 0x05010301u, 0x05010305u, 0x05010309u, 0x0501030du, 0x05010503u, 0x05010507u, 0x0501050fu,
    0x05010701u, 0x05010705u, 0x05010903u, 0x05010907u, 0x0501090bu, 0x05010b01u, 0x05010b05u, 0x05010d0fu,
    0x05010f01u, 0x05010f07u, 0x05010f0bu, 0x05030101u, 0x05030105u, 0x05030301u, 0x05030307u, 0x0503030fu,
    0x05030505u, 0x0503050bu, 0x05030703u, 0x05030709u, 0x05030905u, 0x05030b03u, 0x05050103u, 0x05050109u,
    0x0505010fu, 0x05050503u, 0x05050507u, 0x05050701u, 0x0505070fu, 0x05050903u, 0x05050b07u, 0x05050b0fu,
    0x05050f03u, 0x05050f09u, 0x05070101u, 0x05070105u, 0x0507010bu, 0x05070303u, 0x05070505u, 0x05070509u,
    0x05070703u, 0x05070707u, 0x05070905u, 0x05070b01u, 0x05070d0du, 0x05090103u, 0x0509010fu, 0x05090501u,
    0x05090507u, 0x05090705u, 0x0509070bu, 0x05090903u, 0x05090f05u, 0x05090f0bu, 0x050b0109u, 0x050b0303u,
    0x050b0505u, 0x050b070fu, 0x050b0901u, 0x050b0b07u, 0x050b0f01u, 0x050d0101u, 0x050d0105u, 0x050d010fu,
    0x050d0503u, 0x050d0b0bu, 0x050d0d03u, 0x050f010bu, 0x050f0303u, 0x050f050du, 0x050f0701u, 0x050f0907u,
    0x050f0b01u, 0x07010105u, 0x07010303u, 0x07010307u, 0x0701030bu, 0x0701030fu, 0x07010505u, 0x07010703u,
    0x07010707u, 0x0701070bu, 0x07010905u, 0x07010909u, 0x0701090fu, 0x07010b03u, 0x07010d07u, 0x07010f03u,
    0x07030103u, 0x07030107u, 0x0703010bu, 0x07030309u, 0x07030503u, 0x07030507u, 0x07030901u, 0x07030d01u,
    0x07030f05u, 0x07030f0du, 0x07050101u, 0x07050305u, 0x07050501u, 0x07050705u, 0x07050709u, 0x07050b01u,
    0x07070103u, 0x07070301u, 0x07070309u, 0x07070503u, 0x07070507u, 0x0707050fu, 0x07070701u, 0x07070903u,
    0x07070907u, 0x0707090fu, 0x07070b0bu, 0x07070f07u, 0x07090107u, 0x07090303u, 0x0709030du, 0x07090505u,
    0x07090703u, 0x07090b05u, 0x07090d01u, 0x07090d09u, 0x070b0103u, 0x070b0301u, 0x070b0305u, 0x070b050bu,
    0x070b0705u, 0x070b0909u, 0x070b0b0du, 0x070b0f07u, 0x070d030du, 0x070d0903u, 0x070f0103u, 0x070f0107u,
    0x070f0501u, 0x070f0505u, 0x070f070bu, 0x09010101u, 0x09010109u, 0x09010305u, 0x09010501u, 0x09010509u,
    0x0901050fu, 0x09010705u, 0x09010903u, 0x09010b01u, 0x09010f01u, 0x09030105u, 0x0903010fu, 0x09030303u,
    0x09030307u, 0x09030505u, 0x09030701u, 0x0903070bu, 0x09030907u, 0x09030b03u, 0x09030b0bu, 0x09050103u,
    0x09050107u, 0x09050301u, 0x0905030bu, 0x09050503u, 0x09050707u, 0x09050901u, 0x09050b0fu, 0x09050d05u,
    0x09050f01u, 0x09070109u, 0x09070303u, 0x09070307u, 0x09070501u, 0x09070505u, 0x09070703u, 0x0907070bu,
    0x09090101u, 0x09090105u, 0x09090509u, 0x0909070fu, 0x09090901u, 0x09090f03u, 0x090b010bu, 0x090b010fu,
    0x090b0503u, 0x090b0d05u, 0x090d0307u, 0x090d0709u, 0x090d0d01u, 0x090f0301u, 0x090f030bu, 0x090f0701u,
    0x090f0907u, 0x090f0b03u, 0x0b010105u, 0x0b010301u, 0x0b010309u, 0x0b010505u, 0x0b010901u, 0x0b010909u,
    0x0b01090fu, 0x0b010b05u, 0x0b010d0du, 0x0b010f09u, 0x0b030103u, 0x0b030107u, 0x0b03010bu, 0x0b030305u,
    0x0b030503u, 0x0b030705u, 0x0b030f05u, 0x0b050101u, 0x0b050303u, 0x0b050507u, 0x0b050701u, 0x0b05070du,
    0x0b050b07u, 0x0b070105u, 0x0b07010fu, 0x0b070301u, 0x0b07050fu, 0x0b070909u, 0x0b070b03u, 0x0b070d0bu,
    0x0b070f07u, 0x0b090103u, 0x0b090109u, 0x0b090501u, 0x0b090705u, 0x0b09090du, 0x0b0b0305u, 0x0b0b050du,
    0x0b0b0b03u, 0x0b0b0b07u, 0x0b0d0905u, 0x0b0f0105u, 0x0b0f0109u, 0x0b0f0505u, 0x0d010303u, 0x0d010307u,
    0x0d01030bu, 0x0d010703u, 0x0d010707u, 0x0d010d01u, 0x0d030101u, 0x0d030501u, 0x0d03050fu, 0x0d030d09u,
    0x0d050305u, 0x0d050709u, 0x0d050905u, 0x0d050b0bu, 0x0d050d05u, 0x0d050f01u, 0x0d070101u, 0x0d070309u,
    0x0d070503u, 0x0d070901u, 0x0d09050bu, 0x0d090907u, 0x0d090d05u, 0x0d0b0101u, 0x0d0b0107u, 0x0d0b0709u,
    0x0d0b0d01u, 0x0d0d010bu, 0x0d0d0901u, 0x0d0f0303u, 0x0d0f0307u, 0x0f010101u, 0x0f010109u, 0x0f01010fu,
    0x0f010501u, 0x0f010505u, 0x0f01070du, 0x0f010901u, 0x0f010b09u, 0x0f010d05u, 0x0f030105u, 0x0f030303u,
    0x0f030509u, 0x0f030907u, 0x0f03090bu, 0x0f050103u, 0x0f050109u, 0x0f050301u, 0x0f05030du, 0x0f050503u,
    0x0f050701u, 0x0f050b03u, 0x0f070105u, 0x0f070705u, 0x0f07070bu, 0x0f070b07u, 0x0f090103u, 0x0f09010bu,
    0x0f090307u, 0x0f090501u, 0x0f090b01u, 0x0f0b0505u, 0x0f0b0905u, 0x0f0d0105u, 0x0f0d0703u, 0x0f0f0101u
);

layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer GsqRef { uint u[]; };

bool gsq_is(uint ty) {
    return ty == 2u || ty == 10u || ty == 11u || ty == 16u || ty == 17u || ty == 18u || ty == 20u || ty == 21u || ty == 22u;
}

const float GSQ_KV_IQ4NL[16] = float[16](-127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0, 1.0, 13.0, 25.0, 38.0, 53.0, 69.0, 89.0, 113.0);

// bytes of one row of K elements
uint gsq_rowbytes(uint ty, uint K) {
    if (ty == 2u || ty == 20u) return (K / 32u) * 18u;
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
    if (ty == 21u) { // IQ3_S: f16 d, qs[64], qh[8], signs[32], scales[4]
        const float d = gsq_f16(w, p);
        uint sc = gsq_u8(w, p + 106u + (ib32 >> 1u));
        sc = (ib32 & 1u) == 0u ? (sc & 15u) : (sc >> 4u);
        const float db = d * float(1u + 2u * sc);
        const uint hf = e >> 2u;
        const uint qs = gsq_u8(w, p + 2u + ib32 * 8u + 2u * l + hf), qh = gsq_u8(w, p + 66u + ib32);
        const uint gi = qs | ((qh << (8u - 2u * l - hf)) & 256u);
        const float v = db * float((IQ3S_GRID[gi] >> (8u * (e & 3u))) & 255u);
        return ((gsq_u8(w, p + 74u + ib32 * 4u + l) >> e) & 1u) != 0u ? -v : v;
    }
    if (ty == 16u) { // IQ2_XXS: f16 d, 2 x u32 per 32 elements (4 grid indices | 4 x 7-bit signs + 4-bit scale)
        const float d = gsq_f16(w, p);
        const uint a0 = gsq_u32(w, p + 2u + ib32 * 8u), a1 = gsq_u32(w, p + 6u + ib32 * 8u);
        const float db = d * (0.5 + float(a1 >> 28u)) * 0.25;
        const uint gi = (a0 >> (8u * l)) & 255u;
        const float v = db * float((IQ2XXS_GRID[2u * gi + (e >> 2u)] >> (8u * (e & 3u))) & 255u);
        return ((KSIGNS_IQ2XS[(a1 >> (7u * l)) & 127u] >> e) & 1u) != 0u ? -v : v;
    }
    if (ty == 17u) { // IQ2_XS: f16 d, u16 qs[32] (9-bit index | 7-bit signs), scales[8]
        const float d = gsq_f16(w, p);
        const uint scb = gsq_u8(w, p + 66u + ib32);
        const float db = d * (0.5 + float(l < 2u ? (scb & 15u) : (scb >> 4u))) * 0.25;
        const uint qv = gsq_u16(w, p + 2u + (4u * ib32 + l) * 2u);
        const float v = db * float((IQ2XS_GRID[2u * (qv & 511u) + (e >> 2u)] >> (8u * (e & 3u))) & 255u);
        return ((KSIGNS_IQ2XS[qv >> 9u] >> e) & 1u) != 0u ? -v : v;
    }
    if (ty == 18u) { // IQ3_XXS: f16 d, qs[64], u32 scales_and_signs[8]
        const float d = gsq_f16(w, p);
        const uint aux = gsq_u32(w, p + 66u + ib32 * 4u);
        const float db = d * (0.5 + float(aux >> 28u)) * 0.5;
        const uint qi = gsq_u8(w, p + 2u + ib32 * 8u + 2u * l + (e >> 2u));
        const float v = db * float((IQ3XXS_GRID[qi] >> (8u * (e & 3u))) & 255u);
        return ((KSIGNS_IQ2XS[(aux >> (7u * l)) & 127u] >> e) & 1u) != 0u ? -v : v;
    }
    // IQ2_S: f16 d, qs[32], signs[32], qh[8], scales[8]
    const float d = gsq_f16(w, p);
    const uint scb = gsq_u8(w, p + 74u + ib32);
    const float db = d * (0.5 + float(l < 2u ? (scb & 15u) : (scb >> 4u))) * 0.25;
    const uint qs = gsq_u8(w, p + 2u + 4u * ib32 + l), qh = gsq_u8(w, p + 66u + ib32);
    const uint gi = qs | ((qh << (8u - 2u * l)) & 0x300u);
    const float v = db * float((IQ2S_GRID[2u * gi + (e >> 2u)] >> (8u * (e & 3u))) & 255u);
    return ((gsq_u8(w, p + 34u + 4u * ib32 + l) >> e) & 1u) != 0u ? -v : v;
}
