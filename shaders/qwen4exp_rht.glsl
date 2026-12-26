// RHT256 (Magnitude Elastic input basis): a 256-element block x becomes (1/16) D H_256 x, D = the universal fixed sign mask
// RHT256_NEG_MASK (bit i of its 8 LE words flips element i), H_256 the Sylvester Walsh-Hadamard transform.
// Needs a 1-D workgroup of exactly 256 invocations; define RHT_X1 and declare `shared float rht_tmp[256]` for rht256_wg,
// RHT_X8 and `shared float rht_tmp8[2048]` for rht256_x8; every invocation calls it with element
// gl_LocalInvocationID.x of the block (uniform control flow: it contains barriers) and gets that element of the result.
// The stages inside a subgroup are shuffles; the stages across the subgroups (index bits above the subgroup size) are one
// signed sum over the subgroups' values, exchanged through shared memory.
const uint RHT_NEG[8] = uint[8](0x20BC34D8u, 0xF2B42B43u, 0x7C172A2Eu, 0x06F6B8B3u, 0x927E0481u, 0xA67BA805u, 0x2A8A92A0u, 0x363BB1DBu);
#ifdef RHT_X1
float rht256_wg(float v) {
    const uint i = gl_LocalInvocationID.x;
    if (((RHT_NEG[i >> 5u] >> (i & 31u)) & 1u) != 0u) v = -v;
    const uint sg = gl_SubgroupSize;
    for (uint h = 1u; h < sg; h <<= 1u) {
        const float o = subgroupShuffleXor(v, h);
        v = (i & h) == 0u ? v + o : o - v;
    }
    rht_tmp[i] = v;
    barrier();
    const uint w = i / sg, lane = i % sg, nw = 256u / sg;
    float r = 0.0;
    for (uint u = 0u; u < nw; u++) {
        const float x = rht_tmp[u * sg + lane];
        r += (bitCount(u & w) & 1u) != 0u ? -x : x;
    }
    barrier();
    return r * 0.0625;
}
#endif

// Eight blocks at once (every invocation holds element gl_LocalInvocationID.x of blocks 0..7): the eight independent
// chains overlap, so the rotation of a 2048-element vector costs little more than one block. Needs `shared float rht_tmp8[2048]`.
#ifdef RHT_X8
void rht256_x8(inout float v[8]) {
    const uint i = gl_LocalInvocationID.x;
    const bool neg = ((RHT_NEG[i >> 5u] >> (i & 31u)) & 1u) != 0u;
    const uint sg = gl_SubgroupSize;
    [[unroll]] for (uint j = 0u; j < 8u; j++) if (neg) v[j] = -v[j];
    for (uint h = 1u; h < sg; h <<= 1u) {
        const bool lo = (i & h) == 0u;
        [[unroll]] for (uint j = 0u; j < 8u; j++) {
            const float o = subgroupShuffleXor(v[j], h);
            v[j] = lo ? v[j] + o : o - v[j];
        }
    }
    [[unroll]] for (uint j = 0u; j < 8u; j++) rht_tmp8[j * 256u + i] = v[j];
    barrier();
    const uint w = i / sg, lane = i % sg, nw = 256u / sg;
    [[unroll]] for (uint j = 0u; j < 8u; j++) {
        float r = 0.0;
        for (uint u = 0u; u < nw; u++) {
            const float x = rht_tmp8[j * 256u + u * sg + lane];
            r += (bitCount(u & w) & 1u) != 0u ? -x : x;
        }
        v[j] = r * 0.0625;
    }
    barrier();
}
#endif
