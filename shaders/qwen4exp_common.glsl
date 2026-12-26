// Qwen4 (qwen4exp) shared constants. Include after common.glsl and moe_common.glsl.
// Model dimensions are specialization constants (ids 32..43), set by qx_pipe() in src/models/qwen4exp.odin from the
// GGUF; the defaults are Qwen4-35B-A3B. Qwen3.8-Flash-Next: E 2560, NE 512, TOPK 10, FE 640, HCLR 320, NH 24, NV 48.
layout(constant_id = 32) const uint QE = 2048;    // embedding width
layout(constant_id = 33) const uint QHC = 4;      // hyper-connection streams
layout(constant_id = 34) const uint QNE = 256;    // routed experts
layout(constant_id = 35) const uint QTOPK = 8;    // experts used per token
layout(constant_id = 36) const uint QFE = 512;    // expert FFN width
layout(constant_id = 37) const uint QHCLR = 256;  // hyper-connection low rank
layout(constant_id = 38) const uint QNH = 16;     // attention query heads (head dim 256)
layout(constant_id = 39) const uint QNKV = 2;     // attention KV heads
layout(constant_id = 40) const uint QNV = 32;     // GDN value heads (head dim 128)
layout(constant_id = 41) const uint QNK = 16;     // GDN key heads (head dim 128)
layout(constant_id = 42) const uint QPLED = 128;  // PLE head width (QE / 16 heads)
const uint QHCE = QHC * QE;                       // all hyper-connection streams
const uint QGQA = QNH / QNKV;                     // query heads per KV head
const uint QGDN_V = QNV * 128u;                   // GDN value dim (inner size)
const uint QGDN_CH = 2u * QNK * 128u + QGDN_V;    // GDN conv channels (q, k, v)
const uint QGDN_PEND = 2u * QGDN_V + 2u * QNV;    // GDN commit inputs per token: k, v, ba row
const uint QHC_N = QHCLR + QHC;                   // hyper-connection down|inject rows
const uint QHC_LD = (QHC_N + 15u) / 16u * 16u;    // row stride of the low-rank output (QX_LO_LD)
// Mailbox record (u32 units): seq, ncpu, ids[QTOPK], weights[QTOPK], zero-copy mask, vector at 32.
const uint QMB_SEQ = 0, QMB_NCPU = 1, QMB_IDS = 2, QMB_W = 2 + QTOPK, QMB_ZC = 2 + 2 * QTOPK, QMB_VEC = 32;
// Router record in act (f32 units): ids[QTOPK] (uint bits), w[QTOPK], ncpu, shared-expert gate, arrival counter, zero-copy mask, logits at 32.
const uint QS_IDS = 0, QS_W = QTOPK, QS_NCPU = 2 * QTOPK, QS_SHG = 2 * QTOPK + 1, QS_CNT = 2 * QTOPK + 2, QS_ZC = 2 * QTOPK + 3, QS_LOG = 32;
const uint QX_SEL = (32u + QNE + 1u + 31u) / 32u * 32u; // router record size (f32 units)
const uint QX_MB = 32u + QE;                      // mailbox record stride (u32 units); token t of layer l at (l * QX_TMAX + t) * QX_MB
// spec decode: tokens of the previous step that were accepted; their recurrent updates are applied at the start of
// this step (from the saved inputs), so a rejected draft never touches the state
uint qx_ncommit() { return uint(p_tokens[1]); }
// zero-copy share: a token's Z heaviest non-resident experts of a layer are computed by the GPU straight from pinned
// host memory (over PCIe, while the CPU computes the rest); their host addresses sit at table index + qx_htbl_delta()
uint qx_htbl_delta() { return uint(p_tokens[2]); }
uint qx_zc_n() { return uint(p_tokens[3]); }
#ifdef QX_HAS_PQ
// the expert address for slot k of a router record: VRAM slot, else its host copy if the router chose zero-copy, else 0
uint64_t qx_exp_addr(uint tbl_off, uint id, uint zmask, uint k) {
    const uint64_t a = pq[tbl_off + id];
    return a != 0ul || ((zmask >> k) & 1u) == 0u ? a : pq[tbl_off + qx_htbl_delta() + id];
}
#endif
const uint QB_SEL_LD = (3u * QTOPK + 4u) / 4u * 4u; // prefill per-token routing record: ids, weights, rows, shared gate (f32 units)
