// MoE expert offload: shared declarations (include after common.glsl).
//
// Expert weights live outside the descriptor set, addressed by 64-bit device addresses:
//   * the VRAM expert cache (slots), or
//   * pinned host memory (zero-copy over PCIe).
// The address table (params binding) holds one address per (MoE layer, expert); 0 means "the CPU computes it".
// The host mailbox (io binding) carries router decisions GPU -> CPU and CPU expert results CPU -> GPU.
#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#extension GL_KHR_memory_scope_semantics : require

layout(buffer_reference, std430, buffer_reference_align = 16) readonly buffer EQ { uvec4 q[]; };
layout(buffer_reference, std430, buffer_reference_align = 2) readonly buffer ED { float16_t d[]; };

layout(binding = 3, std430) readonly buffer PQ { uint64_t pq[]; };
#define QX_HAS_PQ 1
layout(binding = 1, std430) buffer ACU { uint act_cu[]; };
layout(binding = 1, std430) buffer ACF { float act_cf[]; };
layout(binding = 4, std430) buffer IOU { uint io_u[]; };
layout(binding = 4, std430) buffer IOC { float io_cf[]; };
// CPU -> GPU responses: device-local host-visible memory (host writes through the BAR land in VRAM, which the GPU's
// L2 serves coherently; host RAM written by the CPU mid-dispatch is NOT re-read by NVIDIA GPUs)
layout(binding = 3, std430) buffer PRU { uint pr_u[]; };
layout(binding = 3, std430) buffer PRF { float pr_f[]; };

// mailbox record layout (u32 units, relative to the record base)
const uint MB_SEQ = 0;   // step sequence number, written last
const uint MB_NCPU = 1;  // request: number of experts the CPU must compute
const uint MB_IDS = 2;   // request: 4 expert ids
const uint MB_W = 6;     // request: 4 routing weights (f32 bits)
const uint MB_VEC = 16;  // request: normalised input x (2048 f32) / response: weighted expert sum y (2048 f32)

// host-written word, re-read from memory on every call (acquire: later reads see what the host wrote before it)
uint host_load(uint i) { return atomicLoad(pr_u[i], gl_ScopeQueueFamily, gl_StorageSemanticsBuffer, gl_SemanticsAcquire | gl_SemanticsMakeVisible); }
const int SEM_AR = gl_SemanticsAcquireRelease | gl_SemanticsMakeAvailable | gl_SemanticsMakeVisible;
// full buffer-memory fence at queue-family scope (orders this invocation's buffer accesses for other WGs / the host)
void mb_fence() { memoryBarrier(gl_ScopeQueueFamily, gl_StorageSemanticsBuffer, SEM_AR); }
void host_store(uint i, uint v) { atomicStore(io_u[i], v, gl_ScopeQueueFamily, gl_StorageSemanticsBuffer, gl_SemanticsRelease | gl_SemanticsMakeAvailable); }
