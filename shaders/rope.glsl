// NEOX rope on a 128-dim head held in shared memory. Thread t (0..127) produces dim t.
float rope_theta(uint pos, uint i, float base, uint ff_off) {
    float theta = float(pos) * pow(base, -2.0 * float(i) / 128.0);
    if (ff_off != 0xFFFFFFFFu) theta /= w_f32[ff_off + i];
    return theta;
}
float rope_apply(float x_self, float x_pair, uint t, uint pos, float base, uint ff_off) {
    const uint i = t & 63u;
    const float th = rope_theta(pos, i, base, ff_off);
    const float c = cos(th), s = sin(th);
    return t < 64u ? x_self * c - x_pair * s : x_pair * s + x_self * c;
}
