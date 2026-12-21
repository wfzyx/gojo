# Handoff: Qwen4-35B-A3B MoE offload, speculative decoding, and engine comparison (2026-12-21)

## Repo & build state

- `~/Code/personal/gojo` **is** a git repository (`master` at `cf0c515`, tag `checkpoint-2026-12-19`). All Phase 2 MoE work (LFM2.5 + Qwen4) is uncommitted: 10 modified tracked files and ~52 untracked files (including `src/qx*.odin`, `src/moe*.odin`, `cpu/`, and `shaders/qx_*`).
- Both `build/gojo` (laptop native) and `build/gojo-port` (portable, deployed to `tower:Code/personal/gojo-tower/gojo-moe/gojo`) are **up to date and verified** with all changes below.

## Project goals & hardware/driver guardrails

- **Goal / scope:** Vulkan-only MoE expert offload engine deliberately targeting a model too big for VRAM (`Qwen4-35B-A3B UD-Q4_K_M`, 35.2 GB). Must work and be measured on both:
  - **Laptop (NVIDIA):** RTX 3070 Ti Laptop 8 GB, 58 GB RAM.
  - **Tower (AMD):** RX 7900 XT 20 GB (no ReBAR, 256 MiB BAR), 62 GB RAM.
  - Do not propose smaller models or smaller quants as the fix; expert offload is the point.
- **GPU↔CPU mailbox visibility (`src/vkctx.odin`):**
  - **NVIDIA:** a shader spinning on host RAM never sees CPU writes made after the submit (L2 caches sysmem). CPU→GPU mailbox writes must use BAR (`Mem_Kind.Device_Host_Mb`, ~0.4 µs visibility). GPU→host RAM writes are visible to CPU.
  - **AMD RADV (tower):** standard host-coherent memory is L2-cached in both directions and deadlocks; requires `VK_AMD_device_coherent_memory` (`Host_Mb` / `Device_Host_Mb`).
  - **AMD RADV SDMA:** expert staging copies run at 7.5 GB/s on async compute vs 28 GB/s on SDMA. `vk_init` sets `RADV_EXPERIMENTAL=transfer_queue` automatically (`GOJO_NO_SDMA=1` opts out).
- **Tower deploy constraint:** the tower has no `odin` or `glslc` toolchain. `~/Code/personal/gojo-tower/gojo-moe/` is a run directory (portable binary + prompt files + `q4.prof` + `bench_tower.sh`), not a checkout. Deploy with `PORTABLE=1 ./build.sh && scp build/gojo-port tower:Code/personal/gojo-tower/gojo-moe/gojo`. **Never** `rsync --delete` into it.
- **Laptop benchmark hygiene:**
  - **AC power only:** check `/sys/class/power_supply/ADP0/online` (`1`) or `/sys/class/power_supply/BAT*/status`; battery caps the RTX 3070 Ti at 50 W (P5).
  - **GPU contention:** `systemctl --user stop geto-engine.service` before benchmarking (with the user's OK) and restart it afterwards. geto's llama-swap can load a ~1.8 GB `llama-server` at any time and make gojo run out of VRAM. Check `nvidia-smi` first.

## Where things stand

Decode t/s, Qwen4-35B-A3B UD-Q4_K_M, 512 greedy tokens, interleaved across 5 prompts: `q4bench` (raw wikitext) and `qchat0` (refrigerator) / `qchat1` (lighthouse story) / `qchat3` (palindrome) / `qchat5` (Kyoto itinerary).

| Engine | Tower (RX 7900 XT 20 GB) | Laptop (RTX 3070 Ti 8 GB) | KLD vs llama.cpp CUDA base |
|---|---|---|---|
| gojo `--draft 1` (cold `rep 0`, no profile) | **166.9** | 66.5 | 0.0243–0.0244 (tower), 0.0222–0.0226 (laptop) |
| gojo `--draft 1` (cold `rep 0`, profiled) | **170.9** | **70.3** | same |
| gojo `--draft 1` (warm `rep 1`, no prof / prof) | **175.9** / 173.3 | 70.3 / **71.2** | same |
| gojo `--draft 3` (adaptive, cold / warm) | **168.4 / 175.8** | 67.3 / **72.1** | same |
| gojo plain (`--draft 0`, cold / warm) | **131.6 / 135.6** | 62.0 / 62.8 | same |
| Strata + MTP (`--spec 3 --spec-min-p 0.5`, default) | 116.4 | 71.0 (non-exact `ADAPT_FETCH=2`) | unmeasurable (see below) |
| Strata + MTP (`STRATA_ADAPT_FETCH=0`, bit-exact) | — | 66.8 | unmeasurable |
| PolyStrata (default MTP) | 107.8 | 64.2 | 0.0279 |
| Avalon / llama.cpp Vulkan | 86.5 / 61.9 | — / ~19–33 | — / 0.0232 |

- **Methodology note:** gojo `rep 0` is cold start (`rep 1` is warm cache from `-r 2`); "profiled" uses `GOJO_MOE_PROFILE` (`qwen4.prof` on laptop, `q4.prof` on tower) to match Strata's `--expert-profile expert-profile-40x256.bin`. On `sm_86`, Strata defaults to `STRATA_ADAPT_FETCH=2`, which is not bit-exact (`STRATA_ADAPT_FETCH=0` disables it).
- **Tower:** gojo beats every engine by a wide margin—even unprofiled cold `rep 0` `--draft 1` (`166.9 t/s`) leads Strata+MTP (`116.4 t/s`) by **+43%**, and warm `--draft 1`/`--draft 3` (`175.9 t/s`) leads by **+51%**. Plain undrafted gojo (`131.6 / 135.6 t/s`) also beats Strata+MTP.
- **Laptop:** the 10% gap to Strata is closed. Against bit-exact Strata (`66.8 t/s`), profiled cold gojo `--draft 1` (`70.3 t/s`) leads by **+5.2%** (and warm `--draft 3` `72.1 t/s` leads by **+7.8%**). Against Strata's non-bit-exact `sm_86` default (`71.0 t/s`), profiled gojo `--draft 1` is tied cold (`70.3`) / slightly ahead warm (`71.2`), and warm `--draft 3` (`72.1`) is **+1.6%** ahead. Only `qchat3` (code, high expert churn) remains ahead for Strata's non-exact `ADAPT_FETCH=2` (`71.2` vs `63.2`; bit-exact Strata is `63.4`).
- **Correctness (verified on both laptop and tower):**
  - `GOJO_SPEC_CHECK=4,2,1,3,4,1,1,2,4,3` and `GOJO_SPEC_CHECK=2,1,2` with `GOJO_NOADAPT=1` are bit-exact: `48/48` same argmax, `mean KL 0.000000`, `worst 0.000000`.
  - Laptop KLD: decode `0.0222 ± 0.0023` (`94.4%` same top), prefill `0.0226 ± 0.0021` (`95.0%` same top).
  - Tower KLD: decode `0.0243 ± 0.0026` (`95.1%` same top), prefill `0.0244 ± 0.0026` (`94.5%` same top). Both match llama.cpp Vulkan (`0.0232`).

## Paths & exact commands

### Durable paths

- **Laptop benchmark artifacts** (`~/Code/personal/gojo-deps/bench/`, moved out of `/tmp`):
  - `q4ids/`: `q4bench.ids`, `qchat0–5.ids`, `chat0–5_nobos.txt`. (`chat0–5.ids` in `prompts-legacy/` are LFM2.5 token ids — garbage for Qwen4; never use them for Qwen4.)
  - `routes/`: `q4bench.u16`, `qchat0.u16`, `qchat1.u16`, `qchat3.u16`, `qchat5.u16` (routing dumps for `cachesim.py`).
  - `scripts/cachesim.py`: cache policy simulator.
  - `kldtool/kldscore.py`: external KLD scorer (matches gojo's base PPL 5.3675).
  - `prof/qwen4.prof`: routing profile (plus legacy LFM2.5 profiles under `prof/`).
  - `prompts-legacy/`: LFM2.5 `chat0–5.*`, `wiki*.ids`, `w*.ids`, `q4p512.*`, `q4p2048.*`, `q4b.ids`, `bench.*`.
- **Laptop models & engines:**
  - Qwen4 GGUF shard 1 (pass shard 1 to `-m`; `qx_load` auto-opens shard 2):
    `~/Code/personal/gojo-deps/models/gguf/qwen4/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf`
  - KLD base: `~/Code/personal/gojo-deps/kld/qwen4-q4km-c512-4.kld`
  - Strata: `~/Code/personal/gojo-deps/engines/Strata/build-cuda/strata`, models `~/Code/personal/gojo-deps/models/qwen4-strata/`, venv `~/Code/personal/gojo-deps/engines/strata-venv` (numpy, regex).
  - PolyStrata: `~/Code/personal/gojo-deps/engines/polystrata-src/build-poly-cuda/strata-poly` (`poly_logits_dump` is currently only built on tower in `build-poly-hip`).
- **Tower (`~/Code/personal/gojo-tower/`):**
  - Run dir & prompts: `~/Code/personal/gojo-tower/gojo-moe/` (`q4bench.ids`, `qchat0–5.ids`, `q4.prof`, `gojo`, `bench_tower.sh`).
  - Qwen4 GGUF shard 1: `~/Code/personal/gojo-tower/models/qwen4/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf`
  - KLD dir: `~/Code/personal/gojo-tower/kld/`
  - Strata: `~/Code/personal/gojo-tower/engines/Strata/build-hip/strata`, models `~/Code/personal/gojo-tower/models/qwen4-strata/`
  - PolyStrata: `~/Code/personal/gojo-tower/engines/polystrata-src/build-poly-hip/{strata-poly,poly_logits_dump}`
  - Competitor script (128 tok): `~/Code/personal/gojo-tower/engines/bench_q4.sh`

### CLI invocations

Note: `qx-gen` and `qx-kld` are not documented in `README.md` or `usage()` in `src/main.odin`.

```bash
M=~/Code/personal/gojo-deps/models/gguf/qwen4/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
K=~/Code/personal/gojo-deps/kld/qwen4-q4km-c512-4.kld
P=~/Code/personal/gojo-deps/bench/q4ids/q4bench.ids

# gojo decode (warm rep 1; use --draft 0 plain, --draft 1 or 3 MTP)
./build/gojo qx-gen -m "$M" -f "$P" -n 512 -r 2 --draft 1

# gojo spec exactness check (must report KL 0)
GOJO_NOADAPT=1 GOJO_SPEC_CHECK=4,2,1,3,4,1,1,2,4,3 ./build/gojo qx-gen -m "$M" -f "$P"

# gojo KLD (decode; omit GOJO_KLD_DECODE=1 for prefill KLD)
GOJO_KLD_DECODE=1 ./build/gojo qx-kld -m "$M" -f "$K"

# gojo profiling: T=1 GPU-only, and multi-token verify (T=2)
GOJO_PROF=1 GOJO_DROP_MISS=1 GOJO_NOADAPT=1 ./build/gojo qx-gen -m "$M" -f "$P" -n 64 -r 1 --draft 0
GOJO_PROF=1 GOJO_PROF_T=2 ./build/gojo qx-gen -m "$M" -f "$P" -n 256 -r 1 --draft 3

# Strata + MTP (laptop CUDA; swap build-cuda -> build-hip and tower paths on tower)
# Without MTP, Strata runs at ~57 t/s on lookup drafts alone.
# MTP pack: terminal/tools/qwen4_mtp_rt.py --experts native into mtp-rt-blk40 + terminal/data/draft_vocab.bin.
# Strata's KLD cannot be measured: --dump-logits only writes generated positions on the native-pack route (no teacher forcing).
(cd ~/Code/personal/gojo-deps/models/qwen4-strata && \
  ~/Code/personal/gojo-deps/engines/Strata/build-cuda/strata \
    --pack pack-UD-Q4_K_M --native trunk40-UD-Q4_K_M.gguf \
    --native-dense-gguf trunk40-UD-Q4_K_M.gguf \
    --ple-gguf ~/Code/personal/gojo-deps/models/gguf/qwen4/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf \
    --expert-profile expert-profile-40x256.bin --expert-cache auto \
    --prefill 4096 --spec 3 --spec-min-p 0.5 --mtp mtp-rt-blk40 \
    --vram-reserve-mib 512 --kv int8 \
    --tokens-file "$P" --max-new 512)

# PolyStrata (default MTP; KLD on tower via poly_logits_dump --format raw --eval-from 256 --chunk-size 512 + kldtool/kldscore.py)
~/Code/personal/gojo-deps/engines/polystrata-src/build-poly-cuda/strata-poly \
  --model "$M" --tokens "@$P" --max-new 512 --temperature 0 --eos-ids 248319
```

## What changed this session

All of it is in `src/qx.odin`, `cpu/qx_cpu.c`, and `shaders/qx_*`.

**Defaults**

- **Speculative decoding** (`--draft N`):
  - The MTP block is loaded only when drafting (`GOJO_MTP_LOAD=1` forces it, for tests).
  - The draft head covers the first 65536 ids (`GOJO_DRAFT_VOCAB`).
  - Draft length is cost-aware: `SpecCost`, `spec_cost`, and `spec_cost_add`.
    - Verify costs are kept as ratios to the T=1 cost, and the first 2 samples of each size are warm-up.
    - Samples are clipped at 2× the estimate.
    - It drafts anyway after 32 draft-less steps, so costs get re-measured. This fixed the cold-start rep, where drafting had stopped: 51 → 62.6 t/s.
    - Probabilities are calibrated per draft position.
  - `GOJO_DRAFT_PMIN` sets a hard floor on draft confidence.
- **CPU workers:** each layer's (token, expert) pairs are grouped by expert across the step's tokens, so a shared expert is read once (`worker()` in `cpu/qx_cpu.c`).
- **NVIDIA GPU fixes:**
  - The IQ4_XS value table moved to shared memory in `qx_mv` and `qx_mm`; the constant array was serialised. The IQ4 expert gate/up kernel went 553 → 112 µs per token.
  - The router splits each row over 4 subgroups: 129 workgroups instead of 33.
  - Independent dispatch pairs share one barrier (`bar = false` on `qx_mv` / `qx_emv`): PLE key|value, qkvz|ba, shared gate/up|router, routed down|shared down.
  - Laptop GPU-only decode: 83 → 88.6 t/s.
- **Swap planner:** `qx_cache_update` now plans in one pass per class (top-n lists) instead of an O(n·N) rescan.

- **2026-12-21 GPU & cache optimizations (`src/qx.odin`, `shaders/qx_mv.comp`, `shaders/qx_hc_di.comp`, `shaders/qx_hc_up_mix.comp`):**
  - **Cache defaults updated:** `decay = 0.95`, `margin = 1.0`, `QX_SPARE = 20` (was `0.99 / 0.5 / 4`); won on both laptop (+7–17% cold) and tower (+3–5% cold).
  - **Fused `hc_up` + `hc_mix` (`shaders/qx_hc_up_mix.comp`):** 8 lanes/element (1 Q8_0 block/lane), 128 threads/WG, 128 WGs; eliminates 81 dispatches, 81 barriers, and 2.6 MB/token of `gate` traffic.
  - **4-stream split-K `hc_di` (`shaders/qx_hc_di.comp`):** splits `K=8192→N=256..260` across the 4 streams (`gl_WorkGroupID.y = 0..3`, 260 WGs, dedicated coherent scratch `a.hc_scr`), eliminating the `XG=1` fallback at `T=2` (`1778 → 1152 µs` at `T=2`, `1106 → 927 µs` at `T=1`).
  - **`qx_mv.comp` / `qx_mv_pipe` fixes:** skip `XSUM` loop+barrier for non-Q4_K/Q5_K types while keeping `XSTRIDE = 17` (avoiding 32-way NVIDIA shared-memory bank conflicts); tight `xcap` buckets (`256/512/2048/4096/8192`); `WG_X = 128` specialization for `sh_gu` (`K=2048, N=512`, 64 → 128 WGs, `-194 µs` at `T=2`); `G` split threshold lowered to `< 256` (`K4096_N2048` `-148 µs` at `T=2`).
  - **GPU expert deduplication at `T >= 2` (`MODE 3` down, `K=512`):** earliest token selecting a GPU expert computes all matching verify tokens in one weight pass (`~22%` faster per resident expert at `T=2`; `MODE 2` gate/up kept at `NT=1` for occupancy).
  - Laptop `T=2` GPU-only time dropped `13.14 → 11.81 ms` (`1.10×` `T=1` GPU-only).

**Opt-in or debug env vars**

- **`GOJO_ZC=R`:** zero-copy share. The router sends `R/8` of a token-layer's misses to the GPU, which reads them from pinned RAM. Uses a host-address table after the ring table in `params`, `pw[6]` = table delta and `pw[7]` = `R`, and `QS_ZC` / `QMB_ZC` masks. KLD is neutral, but it's no faster on the laptop: CPU and PCIe DMA contend for the same RAM bandwidth. Default off.
- **`GOJO_SPARE=n`:** spare cache slots per class (default `20` across the 4 size classes). Spares per class are clamped by `min(QX_SPARE, nwant[ci]/8)` in `qx_cache_init` and `min(len(c.spare), 64)` in `qx_cache_update`.
- **`GOJO_DECAY` / `GOJO_MARGIN`:** cache score decay (default `0.95`) and swap margin (default `1.0`).
- **`GOJO_MOE_PROFILE=file` / `GOJO_MOE_PROFILE_OUT=file`:** load initial expert cache ranking from a routing profile / write observed routing counts on exit.
- **`GOJO_MV_XS` / `GOJO_MV_GRID`:** max `x` values kept in shared memory (default 8192) / cap on `qx_mv` workgroup grid (default 1024).
- **Debug only:**
  - `GOJO_CPU_NULL`: CPU answers zeros, to time the GPU alone.
  - `GOJO_DROP_MISS`: misses dropped, no CPU handshake (`pw[7] = 255`).
  - `GOJO_SPEC_DBG`: prints the drafting decisions.
  - `GOJO_PROF_T=T`: with `GOJO_PROF=1`, profile the T-token verify step instead of T=1.
  - `GOJO_ROUTE_DUMP=file`: writes `u16 [token][40][8]` routing ids.

## Diagnosis of the laptop gap (what's known)

1. **GPU kernels on NVIDIA.**
   - gojo's GPU-only time is 11.3 ms per token at T=1 (it was 12.0). Strata's GPU time is about 8.3 ms. The bandwidth floor is about 6.5 ms.
   - Remaining waste per token, from `GOJO_PROF=1 GOJO_DROP_MISS=1 GOJO_NOADAPT=1`:

     | Kernel | Time | Ideal |
     |---|---|---|
     | hc `K8192→N260`, ×80 | 1.07 ms | 0.43 ms |
     | `K256→N8192`, ×81 | 0.77 ms | 0.43 ms |
     | `K4096→N2048`, ×40 | 1.27 ms | 0.85 ms |
     | shared-expert gate/up `N512` (MODE 1), ×40 | 0.39 ms | 0.11 ms |
     | `K512→N2048`, ×40 | 0.27 ms | 0.11 ms |
     | router | 0.6 ms | — |

   - These shapes are too small to fill 46 SMs (64–130 workgroups), and every workgroup also stages all of `x` in shared memory.
   - Reading `x` from global memory (`GOJO_MV_XS=0`) is worse overall; keep shared memory.
   - Ideas: split-K across workgroups for small-N shapes, fuse the hc pre/di/up/mix chain, fuse the shared expert into the routed-expert dispatch, and more barrier pairing.
2. **The 2-token verify costs about 1.45× T=1 on the laptop.** Strata's GPU portion barely grows from T=1 to T=2. In gojo the GPU portion grows by about 3 ms (14.5 vs 11.3 ms GPU-only) and the CPU experts roughly double. Ideas:
   - Dedupe experts shared across tokens in the GPU expert kernels.
   - Stage the draft tokens' predicted experts ahead of the check.
   - Profile T=2 with `GOJO_PROF=1 GOJO_PROF_T=2`.
3. **Expert cache warm-up.**
   - Steady state matches Strata: 1.41 CPU experts per token-layer on `q4bench` over 1024 tokens. It is slower to warm up: 1.81 over 512 tokens.
   - Simulation cuts misses 15–30% with decay 0.9–0.95 and 40–80 swaps per token vs the current 0.99 / 12 (ignoring swap cost):
     `python3 ~/Code/personal/gojo-deps/bench/scripts/cachesim.py ~/Code/personal/gojo-deps/bench/routes`
   - Real runs with more spares show RAM-bandwidth contention (spare 32 was slower).
   - **The interrupted next step** was a cold-start sweep (no `GOJO_MOE_PROFILE`, `-n 512 -r 1 --draft 0`, `rep 0`) on `q4bench` and `qchat3`:
     ```bash
     M=~/Code/personal/gojo-deps/models/gguf/qwen4/UD-Q4_K_M/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
     Q=~/Code/personal/gojo-deps/bench/q4ids
     for cfg in "0.99 0.5 4" "0.95 0.3 8" "0.95 1.0 16" "0.9 0.5 16" "0.9 1.0 8"; do
       set -- $cfg
       for f in q4bench qchat3; do
         echo "decay=$1 margin=$2 spare=$3 $f $(GOJO_DECAY=$1 GOJO_MARGIN=$2 GOJO_SPARE=$3 ./build/gojo qx-gen -m "$M" -f "$Q/$f.ids" -n 512 -r 1 --draft 0 2>&1 | grep -E '^rep 0|CPU:' | sed 's/.*gen/gen/; s/expert hit.*CPU:/CPU:/; s/layer calls.*us\/call;/calls;/' | tr '\n' ' ')"
       done
     done
     ```

## Remaining opportunities

1. **Commit the Phase 2 checkpoint** once satisfied with the working tree (all changes are currently uncommitted on top of `checkpoint-2026-12-19`).
2. **Adaptive swap throttling after warm-up:** `decay=0.95 / margin=1.0 / spare=20` wins cold start strongly, but still performs ~7–10k swaps on warm `rep 1` (especially on `qchat3`), adding RAM bandwidth contention with CPU workers. Slightly raising `margin` once hit rate stabilizes (or capping steady-state swaps) could improve `qchat3` and warm `rep 1`.
3. **Remaining NVIDIA small-matvec headroom:** fuse `hc_post` + `hc_pre` (40 dispatches/barriers), or try `MODE 2` (`gate/up`) dedupe with a separate lightweight dedupe shader/lower register footprint.
4. **Lower priority:** overlap prefill staging with compute via predicted routing.
