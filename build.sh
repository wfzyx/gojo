#!/usr/bin/env bash
# Build gojo: compile GLSL compute shaders to SPIR-V, then the Odin host program.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build/shaders
shopt -s nullglob
for f in shaders/*.comp shaders/gemm/*.comp shaders/gemm/vendor/*.comp; do
  n=$(basename "${f%.comp}")
  out=build/shaders/$n.spv
  if [[ ! -f $out || $f -nt $out || shaders/common.glsl -nt $out || shaders/prologue.glsl -nt $out || shaders/rope.glsl -nt $out || shaders/moe_common.glsl -nt $out || shaders/qwen4exp_common.glsl -nt $out || shaders/qwen4exp_gsq.glsl -nt $out || shaders/iq_grids.glsl -nt $out || shaders/pulsar_mt12_common.glsl -nt $out ]]; then
    glslc --target-env=vulkan1.3 -O -Ishaders -o "$out" "$f"
  fi
done
if [[ ! -f build/shaders/mm_cm2_dv.spv || shaders/mm_cm2.comp -nt build/shaders/mm_cm2_dv.spv ]]; then
  glslc --target-env=vulkan1.3 -O -Ishaders -DDECODE_VEC -o build/shaders/mm_cm2_dv.spv shaders/mm_cm2.comp
fi
if [[ ! -f build/shaders/qwen4exp_mm_gsq.spv || shaders/qwen4exp_mm.comp -nt build/shaders/qwen4exp_mm_gsq.spv || shaders/qwen4exp_gsq.glsl -nt build/shaders/qwen4exp_mm_gsq.spv ]]; then
  glslc --target-env=vulkan1.3 -O -Ishaders -DQX_GSQ -DGSQ_NO_IQ -o build/shaders/qwen4exp_mm_gsq.spv shaders/qwen4exp_mm.comp
fi
if [[ ! -f build/shaders/qwen4exp_mm_iq.spv || shaders/qwen4exp_mm.comp -nt build/shaders/qwen4exp_mm_iq.spv || shaders/qwen4exp_gsq.glsl -nt build/shaders/qwen4exp_mm_iq.spv || shaders/iq_grids.glsl -nt build/shaders/qwen4exp_mm_iq.spv ]]; then
  glslc --target-env=vulkan1.3 -O -Ishaders -DQX_GSQ -o build/shaders/qwen4exp_mm_iq.spv shaders/qwen4exp_mm.comp
fi
if [[ ! -f build/shaders/qwen4exp_mv_gsq.spv || shaders/qwen4exp_mv.comp -nt build/shaders/qwen4exp_mv_gsq.spv || shaders/qwen4exp_gsq.glsl -nt build/shaders/qwen4exp_mv_gsq.spv ]]; then
  glslc --target-env=vulkan1.3 -O -Ishaders -DQX_GSQ -DGSQ_NO_IQ -o build/shaders/qwen4exp_mv_gsq.spv shaders/qwen4exp_mv.comp
fi
if [[ ! -f build/shaders/qwen4exp_mv_iq.spv || shaders/qwen4exp_mv.comp -nt build/shaders/qwen4exp_mv_iq.spv || shaders/qwen4exp_gsq.glsl -nt build/shaders/qwen4exp_mv_iq.spv || shaders/iq_grids.glsl -nt build/shaders/qwen4exp_mv_iq.spv ]]; then
  glslc --target-env=vulkan1.3 -O -Ishaders -DQX_GSQ -o build/shaders/qwen4exp_mv_iq.spv shaders/qwen4exp_mv.comp
fi
if [[ ! -f build/shaders/matvec_q4h.spv || shaders/matvec_q4.comp -nt build/shaders/matvec_q4h.spv || shaders/prologue.glsl -nt build/shaders/matvec_q4h.spv ]]; then
  glslc --target-env=vulkan1.3 -O -Ishaders -DHALF -o build/shaders/matvec_q4h.spv shaders/matvec_q4.comp
fi
# PORTABLE=1: generic x86-64-v3 (AVX2/FMA/F16C) CPU code, for other machines -> build/gojo-port
march=native; out=build/gojo; oflags=""
if [[ ${PORTABLE:-0} == 1 ]]; then march=x86-64-v3; out=build/gojo-port; oflags="-microarch:x86-64-v3"; fi
if [[ ! -f build/liblfm2moe_cpu.a || cpu/lfm2moe_cpu.c -nt build/liblfm2moe_cpu.a || "$(cat build/liblfm2moe_cpu.march 2>/dev/null)" != "$march" ]]; then
  cc -O3 -fPIE -march=$march -mf16c -fno-math-errno -c -o build/lfm2moe_cpu.o cpu/lfm2moe_cpu.c
  ar rcs build/liblfm2moe_cpu.a build/lfm2moe_cpu.o
  echo "$march" > build/liblfm2moe_cpu.march
fi
if [[ ! -f build/libqwen4exp_cpu.a || cpu/qwen4exp_cpu.c -nt build/libqwen4exp_cpu.a || cpu/qwen4exp_kern.h -nt build/libqwen4exp_cpu.a || cpu/qwen4exp_iq_tables.h -nt build/libqwen4exp_cpu.a || "$(cat build/libqwen4exp_cpu.march 2>/dev/null)" != "$march" ]]; then
  cc -O3 -fPIE -march=$march -mf16c -fno-math-errno -c -o build/qwen4exp_cpu.o cpu/qwen4exp_cpu.c
  ar rcs build/libqwen4exp_cpu.a build/qwen4exp_cpu.o
  echo "$march" > build/libqwen4exp_cpu.march
fi
if [[ ! -f build/libgeneric_cpu.a || cpu/generic_cpu.c -nt build/libgeneric_cpu.a || "$(cat build/libgeneric_cpu.march 2>/dev/null)" != "$march" ]]; then
  cc -O3 -fPIE -march=$march -mf16c -fno-math-errno -c -o build/generic_cpu.o cpu/generic_cpu.c
  ar rcs build/libgeneric_cpu.a build/generic_cpu.o
  echo "$march" > build/libgeneric_cpu.march
fi
if [[ ! -f build/libmuse_cpu.a || cpu/muse_cpu.c -nt build/libmuse_cpu.a || "$(cat build/libmuse_cpu.march 2>/dev/null)" != "$march" ]]; then
  cc -O3 -fPIE -march=$march -mf16c -fno-math-errno -c -o build/muse_cpu.o cpu/muse_cpu.c
  ar rcs build/libmuse_cpu.a build/muse_cpu.o
  echo "$march" > build/libmuse_cpu.march
fi
if [[ ! -f build/libhy_v4_flash_cpu.a || cpu/hy_v4_flash_cpu.c -nt build/libhy_v4_flash_cpu.a || cpu/hy_v4_flash_iq_tables.h -nt build/libhy_v4_flash_cpu.a || "$(cat build/libhy_v4_flash_cpu.march 2>/dev/null)" != "$march" ]]; then
  cc -O3 -fPIE -march=$march -mf16c -fno-math-errno -c -o build/hy_v4_flash_cpu.o cpu/hy_v4_flash_cpu.c
  ar rcs build/libhy_v4_flash_cpu.a build/hy_v4_flash_cpu.o
  echo "$march" > build/libhy_v4_flash_cpu.march
fi
if [[ ! -f build/libengram_sidecar_cpu.a || cpu/engram_sidecar_cpu.c -nt build/libengram_sidecar_cpu.a || "$(cat build/libengram_sidecar_cpu.march 2>/dev/null)" != "$march" ]]; then
  cc -O3 -fPIE -march=$march -mf16c -fno-math-errno -c -o build/engram_sidecar_cpu.o cpu/engram_sidecar_cpu.c
  ar rcs build/libengram_sidecar_cpu.a build/engram_sidecar_cpu.o
  echo "$march" > build/libengram_sidecar_cpu.march
fi
odin build src -out:$out -o:speed $oflags -extra-linker-flags:"-lm -lpthread" ${ODIN_FLAGS:-}
echo "built $out"
