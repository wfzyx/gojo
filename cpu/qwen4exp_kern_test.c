// Bit-exactness check: AVX2 dequant of IQ2_XXS / IQ2_S / Q2_0 against the scalar reference.
// cc -O3 -march=x86-64-v3 -mf16c -o /tmp/qx_kern_test cpu/qwen4exp_kern_test.c && /tmp/qx_kern_test
#include "qwen4exp_kern.h"
#include <stdio.h>
#include <stdlib.h>
int main(void) {
    srand(1234);
    long bad = 0, n = 0;
    const int types[3] = {QX_IQ2_XXS, QX_IQ2_S, QX_Q2_0};
    for (int ti = 0; ti < 3; ti++)
        for (int it = 0; it < 200000; it++) {
            uint8_t blk[82];
            for (int i = 0; i < 82; i++) blk[i] = (uint8_t)rand();
            const uint16_t h = (uint16_t)(0x3000 + rand() % 0x1000); // finite f16
            memcpy(blk, &h, 2);
            float a[256] __attribute__((aligned(32))), b[256] __attribute__((aligned(32)));
            qx_deq256_scalar(types[ti], blk, a);
            qx_deq256(types[ti], blk, b);
            if (memcmp(a, b, sizeof a)) bad++;
            n++;
            if (types[ti] == QX_Q2_0) {
                qx_dequant_row_raw_scalar(types[ti], blk, a, 64);
                qx_dequant_row_raw(types[ti], blk, b, 64);
                if (memcmp(a, b, 64 * 4)) bad++;
                n++;
            }
        }
    printf("%ld blocks, %ld mismatches\n", n, bad);
    return bad != 0;
}
