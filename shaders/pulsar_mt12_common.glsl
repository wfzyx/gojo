// Pulsar MT12 shared declarations (included by pulsar_mt12_mv.comp and pulsar_mt12_mm.comp).
//
// A 256-weight MT12 super-block = 16 B meta + 8 u32 sign bitplane + prefix-coded magnitude stream.
//   kind == 0 : Q4_0.  meta = 8 x f16 scales (one per 32-weight ggml block); weight = d_sb * (nib - 8)
//   kind == 1 : Q4_K.  meta = f16 d, f16 dmin, 12 B packed 6-bit scales/mins; weight = d*sc*nib - dmin*m
// Unified affine form used by both kernels:  weight = dsc * nib - dmn
//   Q4_0: dsc = d_sb, dmn = 8 * d_sb  (8*d is exact, fma keeps d*(nib-8) single-rounded)

#extension GL_EXT_buffer_reference : require
#extension GL_EXT_buffer_reference2 : require
#extension GL_EXT_control_flow_attributes : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require

#define WG          128u
#define TPR8        8u              // mm: invocations per row (block index = lane + 8*i)

layout(local_size_x = 128, local_size_y = 1, local_size_z = 1) in;

layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer RefU32 { uint  v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) readonly buffer RefX1 { float v[]; };
layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer RefX4 { vec4 v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) writeonly buffer RefOut { float v[]; };

layout(push_constant, std430) uniform PC {
    RefU32 meta;      // 4 u32 / block
    RefU32 signs;     // 8 u32 / block : bit w = sign of weight w (1 => nibble >= 8)
    RefU32 stream;    // LSB-first bitstream of prefix codes, segments word-aligned
    RefU32 offs;      // u16 / block   : bit offset of block stream relative to its segment base
    RefU32 seg_base;  // u32 / 32 blocks : word offset of the segment in `stream`
    RefU32 lut;       // 4096 x u16 : [3:0]=len [7:4]=m0 [11:8]=m1 [15:12]=m2
    RefX4  x;         // [M, cols] f32, 16 B aligned
    RefOut y;         // [M, rows] f32
    uint   rows;
    uint   bpr;       // 256-weight blocks per row
    uint   kind;      // 0 = Q4_0, 1 = Q4_K
    uint   M;         // tokens
    uint   tpr;       // mv: invocations per row (8 / 16 / 32, chosen from bpr); mm always uses 8
    uint   _pad0, _pad1, _pad2;
} pc;

shared uint s_lut[2048];

// cooperative 8 KiB LUT load: 128 threads x 16 words, fully coalesced
void load_lut(uint tid) {
    [[unroll]] for (uint i = 0u; i < 16u; i++) s_lut[tid + i * WG] = pc.lut.v[tid + i * WG];
}

uint qb(uint i, uvec3 w) { return (w[i >> 2] >> ((i & 3u) * 8u)) & 255u; }

// ggml get_scale_min_k4
void scale_min(uint j, uvec3 w, out float sc, out float mn) {
    if (j < 4u) {
        sc = float(qb(j, w) & 63u);
        mn = float(qb(j + 4u, w) & 63u);
    } else {
        sc = float((qb(j + 4u, w) & 15u) | ((qb(j - 4u, w) >> 6) << 4));
        mn = float((qb(j + 4u, w) >> 4)  | ((qb(j, w)      >> 6) << 4));
    }
}

// block header: m = 4 meta words
void block_scale(uint sb, uvec4 m, out float dsc, out float dmn) {
    if (pc.kind == 0u) {
        const vec2 d2 = unpackHalf2x16(m[sb >> 1]);
        dsc = (sb & 1u) != 0u ? d2.y : d2.x;
        dmn = 8.0 * dsc;
    } else {
        const vec2 dd = unpackHalf2x16(m.x);   // (d, dmin)
        float sc, mn;
        scale_min(sb, m.yzw, sc, mn);
        dsc = dd.x * sc;
        dmn = dd.y * mn;
    }
}

// Bit-stream decoder state for one block (64-bit register bit buffer, refilled one word at a time).
struct Dec { uint64_t bb; uint nbits; uint wp; uint q; uint cnt; uint tail; };

Dec dec_init(uint bidx) {
    Dec d;
    const uint ow  = pc.offs.v[bidx >> 1];
    const uint rel = (bidx & 1u) != 0u ? (ow >> 16) : (ow & 0xFFFFu);
    const uint pos0 = pc.seg_base.v[bidx >> 5] * 32u + rel;
    d.wp = (pos0 >> 5) + 2u;
    d.bb = (uint64_t(pc.stream.v[d.wp - 2u]) | (uint64_t(pc.stream.v[d.wp - 1u]) << 32)) >> (pos0 & 31u);
    d.nbits = 64u - (pos0 & 31u);
    d.tail = uint(d.bb) & 7u;   // magnitude of weight 255
    d.bb >>= 3; d.nbits -= 3u;
    d.q = 0u; d.cnt = 0u;
    return d;
}

// next magnitude (weights 0..254 from the LUT, weight 255 = tail)
uint dec_mag(inout Dec d, bool last) {
    if (last) return d.tail;
    if (d.cnt == 0u) {
        const uint p12 = uint(d.bb) & 4095u;
        const uint e = (s_lut[p12 >> 1] >> ((p12 & 1u) * 16u)) & 0xFFFFu;
        const uint len = e & 15u;
        d.bb >>= len; d.nbits -= len;
        if (d.nbits < 32u) { d.bb |= uint64_t(pc.stream.v[d.wp]) << d.nbits; d.wp++; d.nbits += 32u; }
        d.q = e >> 4;       // m0 | m1<<4 | m2<<8
        d.cnt = 3u;
    }
    const uint mag = d.q & 15u;
    d.q >>= 4;
    d.cnt--;
    return mag;
}

uint nib_of(uint sgn, uint i, uint mag) { return ((sgn >> i) & 1u) != 0u ? (8u + mag) : (7u - mag); }
