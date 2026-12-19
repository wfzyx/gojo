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
odin build src -out:build/gojo -o:speed ${ODIN_FLAGS:-}
echo "built build/gojo"
