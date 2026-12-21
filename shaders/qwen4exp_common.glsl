// Qwen4 (qwen4exp) shared constants. Include after common.glsl and moe_common.glsl.
// Mailbox record (u32 units): seq, ncpu, ids[8], weights[8], vector at 32.
const uint QMB_SEQ = 0, QMB_NCPU = 1, QMB_IDS = 2, QMB_W = 10, QMB_ZC = 18, QMB_VEC = 32;
// Router record in act (f32 units): ids[8] (uint bits), w[8], ncpu, shared-expert gate, arrival counter, logits at 32.
const uint QS_IDS = 0, QS_W = 8, QS_NCPU = 16, QS_SHG = 17, QS_CNT = 18, QS_ZC = 19, QS_LOG = 32;
const uint QE = 2048;      // embedding width
const uint QHC = 4;        // hyper-connection streams
const uint QX_MB = 2112;   // mailbox record stride (u32 units); token t of layer l at (l * QX_TMAX + t) * QX_MB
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
