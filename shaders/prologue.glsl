// Matvec prologue: builds the (normalised) input vector in shared memory.
//  PRO 0: x = act[in]
//  PRO 1: x = rmsnorm(act[in]) * w_pre
//  PRO 2: r = act[in] + rmsnorm(act[delta]) * w_post   (residual update, WG0 stores r)
//         x = rmsnorm(r) * w_pre
//  PRO 3: r = act[in] + act[delta]                     (plain residual add, WG0 stores r)
//         x = rmsnorm(r) * w_pre
// Push-constant words used: K, in_off, delta_off, postw_off, prew_off, res_out_off, eps
shared vec4 xs[KMAX / 4];
shared float red_sh[32];

float wg_sum(float v) {
    v = subgroupAdd(v);
    if (gl_SubgroupInvocationID == 0) red_sh[gl_SubgroupID] = v;
    barrier();
    float t = 0.0;
    for (uint i = 0; i < gl_NumSubgroups; i++) t += red_sh[i];
    barrier();
    return t;
}

void prologue(uint K, uint in_off, uint delta_off, uint postw_off, uint prew_off, uint res_out_off, float eps) {
    const uint tid = gl_LocalInvocationID.x;
    const uint NT = gl_WorkGroupSize.x;
    const uint K4 = K / 4;
    if (PRO == 0) {
        for (uint i = tid; i < K4; i += NT) xs[i] = act4[in_off / 4 + i];
        barrier();
        return;
    }
    float ss = 0.0;
    if (PRO == 2) {
        float sd = 0.0;
        for (uint i = tid; i < K4; i += NT) { vec4 d = act4[delta_off / 4 + i]; sd += dot(d, d); }
        sd = wg_sum(sd);
        const float scd = inversesqrt(sd / float(K) + eps);
        for (uint i = tid; i < K4; i += NT) {
            vec4 r = act4[in_off / 4 + i] + (act4[delta_off / 4 + i] * scd) * w_f4[postw_off / 4 + i];
            xs[i] = r;
            ss += dot(r, r);
            if (gl_WorkGroupID.x == 0 && gl_WorkGroupID.y == 0) act4[res_out_off / 4 + i] = r;
        }
    } else if (PRO == 3) {
        for (uint i = tid; i < K4; i += NT) {
            vec4 r = act4[in_off / 4 + i] + act4[delta_off / 4 + i];
            xs[i] = r;
            ss += dot(r, r);
            if (gl_WorkGroupID.x == 0 && gl_WorkGroupID.y == 0) act4[res_out_off / 4 + i] = r;
        }
    } else {
        for (uint i = tid; i < K4; i += NT) { vec4 r = act4[in_off / 4 + i]; xs[i] = r; ss += dot(r, r); }
    }
    ss = wg_sum(ss);
    const float sc = inversesqrt(ss / float(K) + eps);
    for (uint i = tid; i < K4; i += NT) xs[i] = (xs[i] * sc) * w_f4[prew_off / 4 + i];
    barrier();
}
