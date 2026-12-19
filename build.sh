#!/usr/bin/env bash
# Build gojo: compile GLSL compute shaders to SPIR-V, then the Odin host program.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build/shaders
for f in shaders/*.comp; do
  n=$(basename "${f%.comp}")
  out=build/shaders/$n.spv
  if [[ ! -f $out || $f -nt $out || shaders/common.glsl -nt $out || shaders/prologue.glsl -nt $out || shaders/rope.glsl -nt $out ]]; then
    glslc --target-env=vulkan1.3 -O -Ishaders -o "$out" "$f"
  fi
done
if [[ ! -f build/shaders/mm_cm2_dv.spv || shaders/mm_cm2.comp -nt build/shaders/mm_cm2_dv.spv ]]; then
  glslc --target-env=vulkan1.3 -O -Ishaders -DDECODE_VEC -o build/shaders/mm_cm2_dv.spv shaders/mm_cm2.comp
fi
if [[ ! -f build/shaders/matvec_q4h.spv || shaders/matvec_q4.comp -nt build/shaders/matvec_q4h.spv || shaders/prologue.glsl -nt build/shaders/matvec_q4h.spv ]]; then
  glslc --target-env=vulkan1.3 -O -Ishaders -DHALF -o build/shaders/matvec_q4h.spv shaders/matvec_q4.comp
fi
odin build src -out:build/gojo -o:speed ${ODIN_FLAGS:-}
echo "built build/gojo"
