#!/usr/bin/env bash
# Build gojo: compile GLSL compute shaders to SPIR-V, C CPU workers, and the Odin host.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build/shaders
shopt -s nullglob

# Helper: returns 0 if $1 is missing or older than any file in ${@:2}
needs_rebuild() {
  local target=$1; shift
  [[ ! -f $target ]] && return 0
  local dep
  for dep in "$@"; do
    [[ -f $dep && $dep -nt $target ]] && return 0
  done
  return 1
}

glsl_headers=(shaders/*.glsl)

# 1. Compile all compute shaders
for f in shaders/*.comp shaders/gemm/*.comp shaders/gemm/vendor/*.comp; do
  n=$(basename "${f%.comp}")
  out="build/shaders/$n.spv"
  if needs_rebuild "$out" "$f" "${glsl_headers[@]}"; then
    glslc --target-env=vulkan1.3 -O -Ishaders -o "$out" "$f"
  fi
done

# 2. Multi-variant shaders compiled with extra -D flags
compile_variant() {
  local out="build/shaders/$1.spv" src=$2; shift 2
  if needs_rebuild "$out" "$src" "${glsl_headers[@]}"; then
    glslc --target-env=vulkan1.3 -O -Ishaders "$@" -o "$out" "$src"
  fi
}
compile_variant mm_cm2_dv       shaders/mm_cm2.comp       -DDECODE_VEC
compile_variant qwen4exp_mm_gsq shaders/qwen4exp_mm.comp  -DQX_GSQ -DGSQ_NO_IQ
compile_variant qwen4exp_mm_iq  shaders/qwen4exp_mm.comp  -DQX_GSQ
compile_variant qwen4exp_mv_gsq shaders/qwen4exp_mv.comp  -DQX_GSQ -DGSQ_NO_IQ
compile_variant qwen4exp_mv_iq  shaders/qwen4exp_mv.comp  -DQX_GSQ
compile_variant generic_mv_ref      shaders/generic_mv.comp  -DFORCE_REF
compile_variant generic_mv_fast     shaders/generic_mv.comp  -DNO_IQ
compile_variant generic_mv_ref_fast shaders/generic_mv.comp  -DFORCE_REF -DNO_IQ
compile_variant generic_mv_moe        shaders/generic_mv.comp  -DMOE_IDX
compile_variant generic_mv_moe_fast   shaders/generic_mv.comp  -DMOE_IDX -DNO_IQ
compile_variant mxfp4_dp4a_moe        shaders/gemm/mxfp4_dp4a.comp -DMOE_IDX
compile_variant generic_mv_mb8        shaders/generic_mv.comp  -DMB=8
compile_variant generic_mv_mb8_fast   shaders/generic_mv.comp  -DMB=8  -DNO_IQ
compile_variant generic_attn_prefix_tail shaders/generic_attn_prefix.comp -DPASS_TAIL
compile_variant generic_attn_v2 shaders/generic_attn.comp -DV2
compile_variant matvec_q4h      shaders/matvec_q4.comp    -DHALF
compile_variant dflash_attn_causal shaders/dflash_attn.comp -DCAUSAL

# 3. Compile all C CPU worker pools (auto-discovered from cpu/*.c)
# PORTABLE=1: generic x86-64-v3 (AVX2/FMA/F16C) for other machines -> build/gojo-port
march=native; out=build/gojo; oflags=""
if [[ ${PORTABLE:-0} == 1 ]]; then
  march=x86-64-v3; out=build/gojo-port; oflags="-microarch:x86-64-v3"
fi

cpu_headers=(cpu/*.h)
for c in cpu/*.c; do
  n=$(basename "${c%.c}")
  lib="build/lib${n}.a"
  obj="build/${n}.o"
  mfile="build/lib${n}.march"
  if [[ "$(cat "$mfile" 2>/dev/null || true)" != "$march" ]] || needs_rebuild "$lib" "$c" "${cpu_headers[@]}"; then
    cc -O3 -fPIE -march="$march" -mf16c -fno-math-errno -c -o "$obj" "$c"
    ar rcs "$lib" "$obj"
    echo "$march" > "$mfile"
  fi
done

# 4. Build Odin host binary
odin build src -out:"$out" -o:speed $oflags -extra-linker-flags:"-lm -lpthread" ${ODIN_FLAGS:-}
echo "built $out"
