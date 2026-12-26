// Quantized-weight dequant core shared by the nemochonk shaders.
//
// The first part (KVALUES_IQ4NL ... dequant_elem) is a verbatim copy of shaders/generic_mv.comp lines 32-380 (the proven
// per-element dequant reference), kept in sync by hand. build.sh does not track this file as a dependency: touch the
// including .comp files (or delete build/shaders/nemochonk_*.spv) after editing it.
// The second part (nemochonk_dq_ext.glsl) adds IQ1_S / IQ1_M / MXFP4 and the fast 32-element unit decoder.
//
// Requires the including shader to have `#include "common.glsl"` and `#extension GL_EXT_buffer_reference : require`
// and to declare `layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer WRef { uint u[]; };`
// before including this file.
const float KVALUES_IQ4NL[16] = float[16](
    -127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0,
       1.0,   13.0,  25.0,  38.0,  53.0,  69.0,  89.0, 113.0
);


// IQ grid lookup tables live in one small BDA device buffer (grid_lo/grid_hi push constants), NOT in GLSL const arrays:
// RADV/ACO hangs compiling the 4096-entry const uint arrays. Word layout is built by nc_build_grids (nemochonk.odin).
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer GRef { uint u[]; };
#define NC_GRID GRef((uint64_t(grid_hi) << 32ul) | uint64_t(grid_lo))
uint iq3s_g(uint i)    { return NC_GRID.u[i]; }
uint iq2xxs_g(uint i)  { return NC_GRID.u[512u + i]; }
uint iq2xs_g(uint i)   { return NC_GRID.u[1024u + i]; }
uint iq3xxs_g(uint i)  { return NC_GRID.u[2048u + i]; }
uint iq2s_g(uint i)    { return NC_GRID.u[2304u + i]; }
uint iq1s_g(uint i)    { return NC_GRID.u[4352u + i]; }
uint ksigns_g(uint i)  { return NC_GRID.u[8448u + i]; }

// Read bytes via 64-bit BDA (no 4 GiB maxStorageBufferRange limit)
uint rd_u8(WRef w, uint64_t b)  { return (w.u[uint(b >> 2ul)] >> ((uint(b) & 3u) * 8u)) & 255u; }
int  rd_i8(WRef w, uint64_t b)  { uint v = rd_u8(w, b); return v >= 128u ? int(v) - 256 : int(v); }
uint rd_u16(WRef w, uint64_t b) { return rd_u8(w, b) | (rd_u8(w, b + 1ul) << 8u); }
uint rd_u32(WRef w, uint64_t b) {
    return rd_u8(w, b) | (rd_u8(w, b + 1ul) << 8u) |
           (rd_u8(w, b + 2ul) << 16u) | (rd_u8(w, b + 3ul) << 24u);
}
float rd_f16(WRef w, uint64_t b)  { return unpackHalf2x16(rd_u16(w, b)).x; }
float rd_bf16(WRef w, uint64_t b) { return uintBitsToFloat(rd_u16(w, b) << 16u); }
float rd_f32(WRef w, uint64_t b)  { return uintBitsToFloat(rd_u32(w, b)); }

uint row_bytes(uint ty, uint k) {
    if (ty == 0u)  return k * 4u;               // F32
    if (ty == 1u)  return k * 2u;               // F16
    if (ty == 30u) return k * 2u;               // BF16
    if (ty == 2u)  return (k / 32u) * 18u;      // Q4_0
    if (ty == 8u)  return (k / 32u) * 34u;      // Q8_0
    if (ty == 10u) return (k / 256u) * 84u;     // Q2_K
    if (ty == 11u) return (k / 256u) * 110u;    // Q3_K
    if (ty == 16u) return (k / 256u) * 66u;     // IQ2_XXS
    if (ty == 17u) return (k / 256u) * 74u;     // IQ2_XS
    if (ty == 18u) return (k / 256u) * 98u;     // IQ3_XXS
    if (ty == 22u) return (k / 256u) * 82u;     // IQ2_S
    if (ty == 12u) return (k / 256u) * 144u;    // Q4_K
    if (ty == 13u) return (k / 256u) * 176u;    // Q5_K
    if (ty == 14u) return (k / 256u) * 210u;    // Q6_K
    if (ty == 20u) return (k / 32u) * 18u;      // IQ4_NL
    if (ty == 21u) return (k / 256u) * 110u;    // IQ3_S
    if (ty == 23u) return (k / 256u) * 136u;    // IQ4_XS
    return k * 4u;
}

// Dequantize one element k of a row starting at relative byte offset `row_b`.
float dequant_elem(WRef w, uint ty, uint64_t row_b, uint k) {
    if (ty == 0u)  return rd_f32(w, row_b + uint64_t(k) * 4ul);
    if (ty == 1u)  return rd_f16(w, row_b + uint64_t(k) * 2ul);
    if (ty == 30u) return rd_bf16(w, row_b + uint64_t(k) * 2ul);
    if (ty == 2u) {
        // Q4_0: 32 elems / 18 bytes: f16 d, 16 bytes qs
        uint blk = k >> 5u;
        uint j = k & 31u;
        uint64_t p = row_b + uint64_t(blk) * 18ul;
        float d = rd_f16(w, p);
        uint q = rd_u8(w, p + 2ul + uint64_t(j & 15u));
        int v = int((j < 16u) ? (q & 15u) : (q >> 4u)) - 8;
        return d * float(v);
    }
    if (ty == 8u) {
        // Q8_0: 32 elems / 34 bytes: f16 d, 32 i8 qs
        uint blk = k >> 5u;
        uint j = k & 31u;
        uint64_t p = row_b + uint64_t(blk) * 34ul;
        return rd_f16(w, p) * float(rd_i8(w, p + 2ul + uint64_t(j)));
    }
    if (ty == 20u) {
        // IQ4_NL: 32 elems / 18 bytes: f16 d, 16 bytes qs (LUT)
        uint blk = k >> 5u;
        uint j = k & 31u;
        uint64_t p = row_b + uint64_t(blk) * 18ul;
        float d = rd_f16(w, p);
        uint q = rd_u8(w, p + 2ul + uint64_t(j & 15u));
        uint idx = (j < 16u) ? (q & 15u) : (q >> 4u);
        return d * KVALUES_IQ4NL[idx];
    }
    if (ty == 12u) {
        // Q4_K: 256 elems / 144 bytes: f16 d (0), f16 dmin (2), scales[12] (4), qs[128] (16)
        uint blk = k >> 8u;
        uint j = k & 255u;
        uint64_t p = row_b + uint64_t(blk) * 144ul;
        float d = rd_f16(w, p);
        float dmin = rd_f16(w, p + 2ul);
        uint sb = j >> 5u; // 0..7 (32-elem sub-block)
        uint sc, mn;
        if (sb < 4u) {
            sc = rd_u8(w, p + 4ul + uint64_t(sb)) & 63u;
            mn = rd_u8(w, p + 8ul + uint64_t(sb)) & 63u;
        } else {
            sc = (rd_u8(w, p + 12ul + uint64_t(sb - 4u)) & 15u) | ((rd_u8(w, p + 4ul + uint64_t(sb - 4u)) >> 6u) << 4u);
            mn = (rd_u8(w, p + 12ul + uint64_t(sb - 4u)) >> 4u) | ((rd_u8(w, p + 8ul + uint64_t(sb - 4u)) >> 6u) << 4u);
        }
        uint pair = sb >> 1u; // 0..3 (64-elem pair sharing 32 bytes)
        uint qbyte = rd_u8(w, p + 16ul + uint64_t(pair * 32u + (j & 31u)));
        uint q = ((sb & 1u) == 0u) ? (qbyte & 15u) : (qbyte >> 4u);
        return d * float(sc) * float(q) - dmin * float(mn);
    }
    if (ty == 13u) {
        // Q5_K: 256 elems / 176 bytes: f16 d (0), f16 dmin (2), scales[12] (4), qh[32] (16), qs[128] (48)
        uint blk = k >> 8u;
        uint j = k & 255u;
        uint64_t p = row_b + uint64_t(blk) * 176ul;
        float d = rd_f16(w, p);
        float dmin = rd_f16(w, p + 2ul);
        uint sb = j >> 5u;
        uint sc, mn;
        if (sb < 4u) {
            sc = rd_u8(w, p + 4ul + uint64_t(sb)) & 63u;
            mn = rd_u8(w, p + 8ul + uint64_t(sb)) & 63u;
        } else {
            sc = (rd_u8(w, p + 12ul + uint64_t(sb - 4u)) & 15u) | ((rd_u8(w, p + 4ul + uint64_t(sb - 4u)) >> 6u) << 4u);
            mn = (rd_u8(w, p + 12ul + uint64_t(sb - 4u)) >> 4u) | ((rd_u8(w, p + 8ul + uint64_t(sb - 4u)) >> 6u) << 4u);
        }
        uint pair = sb >> 1u;
        uint qbyte = rd_u8(w, p + 48ul + uint64_t(pair * 32u + (j & 31u)));
        uint ql = ((sb & 1u) == 0u) ? (qbyte & 15u) : (qbyte >> 4u);
        uint qh = (rd_u8(w, p + 16ul + uint64_t(j & 31u)) >> sb) & 1u;
        return d * float(sc) * float(ql | (qh << 4u)) - dmin * float(mn);
    }
    if (ty == 14u) {
        // Q6_K: 256 elems / 210 bytes: ql[128] (0), qh[64] (128), scales[16] (192), f16 d (208)
        uint blk = k >> 8u;
        uint j = k & 255u;
        uint64_t p = row_b + uint64_t(blk) * 210ul;
        float d = rd_f16(w, p + 208ul);
        uint half_i = j >> 7u;      // 0..1 (128-elem half)
        uint rem = j & 127u;
        uint quad = rem >> 5u;      // 0..3 (32-elem quarter)
        uint l = rem & 31u;
        uint ql_off = half_i * 64u + (quad & 1u) * 32u + l;
        uint qh_off = half_i * 32u + l;
        uint ql_b = rd_u8(w, p + uint64_t(ql_off));
        uint ql = (quad < 2u) ? (ql_b & 15u) : (ql_b >> 4u);
        uint qh = (rd_u8(w, p + 128ul + uint64_t(qh_off)) >> (quad * 2u)) & 3u;
        int q = int(ql | (qh << 4u)) - 32;
        int sc = rd_i8(w, p + 192ul + uint64_t(j >> 4u));
        return d * float(sc) * float(q);
    }
    if (ty == 23u) {
        // IQ4_XS: 256 elems / 136 bytes: f16 d (0), u16 scales_h (2), scales_l[4] (4), qs[128] (8)
        uint blk = k >> 8u;
        uint j = k & 255u;
        uint64_t p = row_b + uint64_t(blk) * 136ul;
        float d = rd_f16(w, p);
        uint sb = j >> 5u; // 0..7
        uint sh = rd_u16(w, p + 2ul);
        uint sl = rd_u8(w, p + 4ul + uint64_t(sb >> 1u));
        uint sl4 = ((sb & 1u) == 0u) ? (sl & 15u) : (sl >> 4u);
        uint sh2 = (sh >> (2u * sb)) & 3u;
        int ls = int(sl4 | (sh2 << 4u)) - 32;
        uint qbyte = rd_u8(w, p + 8ul + uint64_t(sb * 16u + (j & 15u)));
        uint idx = ((j & 31u) < 16u) ? (qbyte & 15u) : (qbyte >> 4u);
        return d * float(ls) * KVALUES_IQ4NL[idx];
    }
    if (ty == 11u) {
        // Q3_K: 256 elems / 110 bytes: hmask[32] (0), qs[64] (32), scales[12] (96), f16 d (108)
        uint blk = k >> 8u;
        uint j = k & 255u;
        uint64_t p = row_b + uint64_t(blk) * 110ul;
        float d = rd_f16(w, p + 108ul);
        uint n = j >> 7u;            // 128-elem half
        uint jj = j & 127u;
        uint jq = jj >> 5u;          // 0..3 (2-bit plane)
        uint l = jj & 31u;
        uint is = n * 8u + jq * 2u + (l >> 4u); // 0..15 scale index
        uint grp = is >> 2u, i4 = is & 3u;
        uint sb_lo = rd_u8(w, p + 96ul + uint64_t((grp & 1u) * 4u + i4));
        uint lo = (grp >= 2u) ? (sb_lo >> 4u) : (sb_lo & 15u);
        uint hi = (rd_u8(w, p + 104ul + uint64_t(i4)) >> (2u * grp)) & 3u;
        int sc = int(lo | (hi << 4u)) - 32;
        uint qb = rd_u8(w, p + 32ul + uint64_t(n * 32u + l));
        uint hm = rd_u8(w, p + uint64_t(l));
        int q = int((qb >> (2u * jq)) & 3u) - (((hm >> (n * 4u + jq)) & 1u) != 0u ? 0 : 4);
        return d * float(sc) * float(q);
    }
    if (ty == 21u) {
        // IQ3_S: 256 elems / 110 bytes: f16 d (0), qs[64] (2), qh[8] (66), signs[32] (74), scales[4] (106)
        uint blk = k >> 8u;
        uint j = k & 255u;
        uint64_t p = row_b + uint64_t(blk) * 110ul;
        float d = rd_f16(w, p);
        uint ib32 = j >> 5u;         // 0..7
        uint l = (j & 31u) >> 3u;    // 0..3
        uint e = j & 7u;             // 0..7 (4 from grid1, 4 from grid2)
        uint hf = e >> 2u;
        uint sc = rd_u8(w, p + 106ul + uint64_t(ib32 >> 1u));
        sc = ((ib32 & 1u) == 0u) ? (sc & 15u) : (sc >> 4u);
        float db = d * float(1u + 2u * sc);
        uint qs = rd_u8(w, p + 2ul + uint64_t(ib32 * 8u + 2u * l + hf));
        uint qh = rd_u8(w, p + 66ul + uint64_t(ib32));
        uint gi = qs | ((qh << (8u - 2u * l - hf)) & 256u);
        uint mag = (iq3s_g(gi) >> (8u * (e & 3u))) & 255u;
        uint sg = rd_u8(w, p + 74ul + uint64_t(ib32 * 4u + l));
        return (((sg >> e) & 1u) != 0u) ? -db * float(mag) : db * float(mag);
    }
    if (ty == 10u) {
        // Q2_K: 256 elems / 84 bytes: scales[16] (0), qs[64] (16), f16 d (80), f16 dmin (82)
        uint blk = k >> 8u;
        uint j = k & 255u;
        uint64_t p = row_b + uint64_t(blk) * 84ul;
        float d = rd_f16(w, p + 80ul);
        float dmin = rd_f16(w, p + 82ul);
        uint n = j >> 7u;
        uint jj = j & 127u;
        uint jq = jj >> 5u;
        uint l = jj & 31u;
        uint sc = rd_u8(w, p + uint64_t(n * 8u + jq * 2u + (l >> 4u)));
        uint qb = rd_u8(w, p + 16ul + uint64_t(n * 32u + l));
        float dl = d * float(sc & 15u);
        float ml = dmin * float(sc >> 4u);
        return dl * float((qb >> (2u * jq)) & 3u) - ml;
    }
    if (ty == 16u) {
        // IQ2_XXS: 256 elems / 66 bytes: f16 d (0), qs u16[32] (2): per 32-elem group 2 x u32 (grid idx x4, signs|scale)
        uint blk = k >> 8u;
        uint j = k & 255u;
        uint64_t p = row_b + uint64_t(blk) * 66ul;
        float d = rd_f16(w, p);
        uint ib32 = j >> 5u;
        uint l = (j & 31u) >> 3u;
        uint e = j & 7u;
        uint a0 = rd_u32(w, p + 2ul + uint64_t(ib32 * 8u));
        uint a1 = rd_u32(w, p + 6ul + uint64_t(ib32 * 8u));
        float db = d * (0.5 + float(a1 >> 28u)) * 0.25;
        uint gi = (a0 >> (8u * l)) & 255u;
        uint mag = (iq2xxs_g(2u * gi + (e >> 2u)) >> (8u * (e & 3u))) & 255u;
        uint sg = ksigns_g((a1 >> (7u * l)) & 127u);
        float v = db * float(mag);
        return (((sg >> e) & 1u) != 0u) ? -v : v;
    }
    if (ty == 17u) {
        // IQ2_XS: 256 elems / 74 bytes: f16 d (0), qs u16[32] (2), scales[8] (66)
        uint blk = k >> 8u;
        uint j = k & 255u;
        uint64_t p = row_b + uint64_t(blk) * 74ul;
        float d = rd_f16(w, p);
        uint ib32 = j >> 5u;
        uint l = (j & 31u) >> 3u;
        uint e = j & 7u;
        uint scb = rd_u8(w, p + 66ul + uint64_t(ib32));
        float db = d * (0.5 + float((l < 2u) ? (scb & 15u) : (scb >> 4u))) * 0.25;
        uint qv = rd_u16(w, p + 2ul + uint64_t((4u * ib32 + l) * 2u));
        uint mag = (iq2xs_g(2u * (qv & 511u) + (e >> 2u)) >> (8u * (e & 3u))) & 255u;
        uint sg = ksigns_g(qv >> 9u);
        float v = db * float(mag);
        return (((sg >> e) & 1u) != 0u) ? -v : v;
    }
    if (ty == 22u) {
        // IQ2_S: 256 elems / 82 bytes: f16 d (0), qs[32] (2), signs[32] (34), qh[8] (66), scales[8] (74)
        uint blk = k >> 8u;
        uint j = k & 255u;
        uint64_t p = row_b + uint64_t(blk) * 82ul;
        float d = rd_f16(w, p);
        uint ib32 = j >> 5u;
        uint l = (j & 31u) >> 3u;
        uint e = j & 7u;
        uint scb = rd_u8(w, p + 74ul + uint64_t(ib32));
        float db = d * (0.5 + float((l < 2u) ? (scb & 15u) : (scb >> 4u))) * 0.25;
        uint qs = rd_u8(w, p + 2ul + uint64_t(4u * ib32 + l));
        uint qh = rd_u8(w, p + 66ul + uint64_t(ib32));
        uint gi = qs | ((qh << (8u - 2u * l)) & 0x300u);
        uint mag = (iq2s_g(2u * gi + (e >> 2u)) >> (8u * (e & 3u))) & 255u;
        uint sg = rd_u8(w, p + 34ul + uint64_t(4u * ib32 + l));
        float v = db * float(mag);
        return (((sg >> e) & 1u) != 0u) ? -v : v;
    }
    if (ty == 18u) {
        // IQ3_XXS: 256 elems / 98 bytes: f16 d (0), qs[64] (2), scales_and_signs u32[8] (66)
        uint blk = k >> 8u;
        uint j = k & 255u;
        uint64_t p = row_b + uint64_t(blk) * 98ul;
        float d = rd_f16(w, p);
        uint ib32 = j >> 5u;
        uint l = (j & 31u) >> 3u;
        uint e = j & 7u;
        uint aux = rd_u32(w, p + 66ul + uint64_t(ib32 * 4u));
        float db = d * (0.5 + float(aux >> 28u)) * 0.5;
        uint qi = rd_u8(w, p + 2ul + uint64_t(ib32 * 8u + 2u * l + (e >> 2u)));
        uint mag = (iq3xxs_g(qi) >> (8u * (e & 3u))) & 255u;
        uint sg = ksigns_g((aux >> (7u * l)) & 127u);
        float v = db * float(mag);
        return (((sg >> e) & 1u) != 0u) ? -v : v;
    }
    return 0.0;
}
#include "nemochonk_dq_ext.glsl"
