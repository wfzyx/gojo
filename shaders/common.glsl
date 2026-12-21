// Shared declarations for all gojo compute shaders.
// One descriptor set; every buffer is aliased through several typed views.
#extension GL_EXT_shader_explicit_arithmetic_types : require
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_8bit_storage : require
#extension GL_KHR_shader_subgroup_basic : require
#extension GL_KHR_shader_subgroup_arithmetic : require
#extension GL_KHR_shader_subgroup_shuffle : require
#extension GL_EXT_control_flow_attributes : require

layout(binding = 0, std430) readonly buffer WU32 { uint w_u32[]; };
layout(binding = 0, std430) readonly buffer WU4  { uvec4 w_u4[]; };
layout(binding = 0, std430) readonly buffer WU2  { uvec2 w_u2[]; };
layout(binding = 0, std430) readonly buffer WF16 { float16_t w_f16[]; };
layout(binding = 0, std430) readonly buffer WF32 { float w_f32[]; };
layout(binding = 0, std430) readonly buffer WF4  { vec4 w_f4[]; };

layout(binding = 1, std430) buffer AF32 { float act[]; };
layout(binding = 1, std430) buffer AV4  { vec4 act4[]; };
layout(binding = 1, std430) buffer AF16 { float16_t act_h[]; };
layout(binding = 1, std430) buffer AH4  { f16vec4 act_h4[]; };
layout(binding = 1, std430) buffer AU4  { uvec4 act_u4[]; };
layout(binding = 1, std430) buffer AU32 { uint act_u[]; };

layout(binding = 2, std430) buffer KVF16 { float16_t kv[]; };
layout(binding = 2, std430) buffer KVH4  { f16vec4 kv4[]; };
layout(binding = 2, std430) buffer KVU4  { uvec4 kv_u4[]; };

// params: host-written per-step values (allows replaying recorded command buffers)
layout(binding = 3, std430) buffer Params {
    uint p_pos;       // position of first token in this step
    uint p_ntok;      // tokens in this step
    uint p_nkv;       // p_pos + p_ntok
    uint p_aux;       // spec decode: verify row of the last committed token
    int  p_tokens[];  // token ids for this step
};

layout(binding = 4, std430) buffer IOF32 { float io_f[]; };

float silu(float x) { return x / (1.0 + exp(-x)); }
float sigmoid_f(float x) { return 1.0 / (1.0 + exp(-x)); }
