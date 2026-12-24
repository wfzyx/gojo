# Dory2 (NVIDIA Nemotron-Labs Dory2.0-4B) on gojo `--generic`

## Reference used

- llama.cpp PR **#32766** "Add Dory 2.0 support" (author: Shantanu Acharya, NVIDIA; draft, builds on PR #32765
  "Support rectangular gated delta net states"). Verified with `gh pr view 32766`. Branch `nemotron-academia`,
  merge commit `957aeb2e5`. Checked out at `~/Code/personal/gojo-deps/llama.cpp-dory2/src` (branch `pr32766`).
  PR #30306 "dory support for llama.cpp" (draft) also exists; not used.
- Files read (all paths in that checkout):
  - `src/models/dory2.cpp`: `load_arch_hparams`, `load_arch_tensors`, `graph::graph` (loop structure),
    `graph::build_condition`, `graph::build_layer`, `graph::build_gdp` (householder gated delta product).
  - `conversion/dory2.py` `Dory2Model.modify_tensors`: `A_log -> -exp(A_log)` (so GGUF `ssm_a` is already negative),
    `dt_bias -> ssm_dt.bias`, `conv1d.weight.squeeze(1)`.
  - `src/models/models.h` `build_gdn_l2_norm`: `x / sqrt(sum(x^2) + eps)` (eps = 1e-6 for dory2).
  - `ggml/src/ggml-cpu/ops.cpp` `ggml_compute_forward_gated_delta_net_one_chunk` (on the PR branch, rectangular
    state): per substep `S *= exp(g); d_j = (v_j - S_j.k) * beta; S_j += d_j * k; out_j = (S_j.q) / sqrt(S_k)`.
  - `src/models/delta-net-base.cpp` `build_delta_net`, `build_conv_state`.

## Forward pass (as implemented)

Meaning of the layer pattern chars (`dory2.cpp` `load_arch_hparams`): `M` = gated delta product (GDP/SSM) layer,
`*` = full attention layer (GQA, NoPE: no RoPE, no q/k norm, scale 1/sqrt(128)), `-` = MLP layer (up -> relu^2 ->
down, no gate). Each physical layer has only `attn_norm` (RMSNorm, eps 1e-5) + one op + residual. No `ffn_norm`.

Physical layers: `[0,14)` input, `[14,38)` recurrent (run `num_loops=4` times, shared weights), `[38,52)` output.
Virtual layers = 14 + 24*4 + 14 = 124. `recurrent_kv_cache_mode=per_loop`: each virtual layer has its own KV cache
and its own conv/SSM state (`cache_layer` = `il` for per_loop).

`build_layer` (`dory2.cpp`): `r = x; h = rms(x)*attn_norm`. If `condition` (recurrent + output layers):
`h = h*(1+gamma(c)) + beta(c); gate = 1 + gate(c)`; adapter: `h += adapter_up(adapter_down(h) * adapter_gate(c))`.
Run op; if gate: `op *= gate`; `x = r + op`. All `gamma/beta/gate/adapter_gate` are linear + bias; `adapter_up/down` no bias.

Condition vector (`build_condition`): `half=n_cond/2`; `freq_i = exp(-ln(100)/half * i)`;
`embed(v) = [cos(100 v freq), sin(100 v freq)]` (n_cond dims); `c = down(silu(up([embed(progress), embed(budget)])))`
with `progress_k = (k+1)/n_loops`, `budget = min(n_loops,max_loops)/max_loops`. Output layers use `c_{last}`.

Loop (`graph::graph`): after input layers `input_h = state = x`. For k in 0..3:
`loop_input = state + input_h`; `cur = loop_input`; if k>0: `cur = rms(cur)*entry_norm*(1+entry_gamma(c)) + entry_beta(c)`
and (input_mixing) `cur += input_h * input_mix(c)`. Run the 24 recurrent layers with `c`. Then
`beta = sigmoid(state_update(loop_input)) * softplus(state_alpha)`; `new_state = state + beta*(cur - state)`;
`gate = exit_gate(c) + (k==0 ? 1 : 0)`; `state = state + (new_state - state)*gate`.
Then output layers on `state`, `output_norm`, `output` (untied).

GDP layer (`build_gdp`), per token: `q = wq x (512)`, `k = wk x (m*512)`, `v = wv x (m*3072)`, `z = attn_gate x (3072)`.
`mixed = [v | k | q]` (11264 ch), causal depthwise conv (kernel 4, `ssm_conv1d`, weights `[4][ch]`), then silu.
Split: `v[s]` (s<m) at `s*3072`, `k[s]` at `m*3072 + s*512`, `q` at `m*(3072+512)`. k, q: per key head (hk=8, 64 each)
L2 norm (eps 1e-6). Value heads hv=96 (sv=32); key head of value head h = `h / (hv/hk)` (consecutive grouping).
`g = softplus(ssm_alpha x + ssm_dt.bias) * ssm_a` is applied ONLY at substep 0 (the other m-1 substeps are padded
with g=0, i.e. no decay); `beta[s][h] = sigmoid(ssm_beta x)[s*hv + h]`. Householder substeps s=0..m-1 update the
state with k[s], v[s]; the output is read after the last substep with q (same q), scaled 1/sqrt(64).
`out = out * silu(z)`, then RMSNorm over 8 groups of 384 contiguous channels (eps 1e-5), times `ssm_norm`, then `ssm_out`.

## Decisions

- Implementation is a CPU-only path (`src/core/generic_dory2.odin`) reusing `gen_cpu_matmul` on the GGUF mmap
  (zero repack). `GenModel.dory` non-nil switches `generic_load/forward/reset/destroy` to it. Correctness first.

## Validation

(see below, filled in as it runs)
