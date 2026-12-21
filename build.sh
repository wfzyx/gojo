#!/usr/bin/env bash
# Build gojo: compile GLSL compute shaders to SPIR-V, then the Odin host program.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build/shaders
for f in shaders/*.comp; do
  n=$(basename "${f%.comp}")
  out=build/shaders/$n.spv
  if [[ ! -f $out || $f -nt $out || shaders/common.glsl -nt $out || shaders/prologue.glsl -nt $out || shaders/rope.glsl -nt $out || shaders/moe_common.glsl -nt $out || shaders/qx_common.glsl -nt $out ]]; then
    glslc --target-env=vulkan1.3 -O -Ishaders -o "$out" "$f"
  fi
done
if [[ ! -f build/shaders/mm_cm2_dv.spv || shaders/mm_cm2.comp -nt build/shaders/mm_cm2_dv.spv ]]; then
  glslc --target-env=vulkan1.3 -O -Ishaders -DDECODE_VEC -o build/shaders/mm_cm2_dv.spv shaders/mm_cm2.comp
fi
if [[ ! -f build/shaders/matvec_q4h.spv || shaders/matvec_q4.comp -nt build/shaders/matvec_q4h.spv || shaders/prologue.glsl -nt build/shaders/matvec_q4h.spv ]]; then
  glslc --target-env=vulkan1.3 -O -Ishaders -DHALF -o build/shaders/matvec_q4h.spv shaders/matvec_q4.comp
fi
# PORTABLE=1: generic x86-64-v3 (AVX2/FMA/F16C) CPU code, for other machines -> build/gojo-port
march=native; out=build/gojo; oflags=""
if [[ ${PORTABLE:-0} == 1 ]]; then march=x86-64-v3; out=build/gojo-port; oflags="-microarch:x86-64-v3"; fi
if [[ ! -f build/libmoecpu.a || cpu/moe_cpu.c -nt build/libmoecpu.a || "$(cat build/libmoecpu.march 2>/dev/null)" != "$march" ]]; then
  cc -O3 -fPIE -march=$march -mf16c -fno-math-errno -c -o build/moe_cpu.o cpu/moe_cpu.c
  ar rcs build/libmoecpu.a build/moe_cpu.o
  echo "$march" > build/libmoecpu.march
fi
if [[ ! -f build/libqxcpu.a || cpu/qx_cpu.c -nt build/libqxcpu.a || cpu/qx_kern.h -nt build/libqxcpu.a || "$(cat build/libqxcpu.march 2>/dev/null)" != "$march" ]]; then
  cc -O3 -fPIE -march=$march -mf16c -fno-math-errno -c -o build/qx_cpu.o cpu/qx_cpu.c
  ar rcs build/libqxcpu.a build/qx_cpu.o
  echo "$march" > build/libqxcpu.march
fi
odin build src -out:$out -o:speed $oflags -extra-linker-flags:"-lm -lpthread" ${ODIN_FLAGS:-}
echo "built $out"
