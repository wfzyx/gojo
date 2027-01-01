package gojo_core

// Stochastic token sampling over host logits (llama.cpp-style pipeline, spec order):
//   penalties -> (temperature <= 0: argmax) -> top_k -> temperature + softmax -> min_p -> top_p -> categorical draw.
// The backend's logits buffer is never mutated: penalties work on a scratch copy.
// Top-k uses a bounded min-heap (O(n log k), no full sort of the vocabulary). With top_p < 1 and no top_k, the
// candidate set is capped at SAMPLER_NUCLEUS_CAP tokens (the tail beyond it carries negligible mass).

import "core:math"
import "core:slice"
import "core:time"

SAMPLER_NUCLEUS_CAP :: 1024

Logit_Bias :: struct {
	id:   i32,
	bias: f32,
}

Sampling_Params :: struct {
	temperature:       f32, // <= 0: greedy
	top_p:             f32, // >= 1: off
	top_k:             int, // <= 0: off
	min_p:             f32, // <= 0: off
	presence_penalty:  f32,
	frequency_penalty: f32,
	repeat_penalty:    f32, // 1.0: off
	repeat_last_n:     int, // window over generated tokens: -1 = all, 0 = off
	seed:              i64, // < 0: time-based
	logit_bias:        []Logit_Bias, // opt-in; empty = off (zero overhead, exact baseline path)
}

sampling_defaults :: proc() -> Sampling_Params {
	return {temperature = 0, top_p = 1, top_k = 0, min_p = 0, presence_penalty = 0, frequency_penalty = 0,
		repeat_penalty = 1, repeat_last_n = 64, seed = -1}
}

// Vendor-recommended sampling for each specialized architecture (model-card values), keyed by GGUF
// `general.architecture`. `thinking` only matters for archs whose card differs between thinking modes.
// Returns ok = false for unknown archs (the caller falls back to greedy).
vendor_sampling_defaults :: proc(arch: string, thinking: bool) -> (p: Sampling_Params, ok: bool) {
	p = sampling_defaults()
	set :: proc(p: ^Sampling_Params, temp, top_p: f32, top_k: int, min_p, presence, repeat: f32) {
		p.temperature = temp; p.top_p = top_p; p.top_k = top_k
		p.min_p = min_p; p.presence_penalty = presence; p.repeat_penalty = repeat
	}
	switch arch {
	case "qwen4exp":
		if thinking do set(&p, 1.0, 0.95, 20, 0.0, 0.0, 1.0)
		else do set(&p, 0.7, 0.80, 20, 0.0, 1.5, 1.0)
	case "qwen35":
		if thinking do set(&p, 0.6, 0.95, 20, 0.0, 0.0, 1.0)
		else do set(&p, 0.7, 0.80, 20, 0.0, 1.5, 1.0)
	case "lfm2moe", "lfm3":
		set(&p, 0.3, 0.95, 0, 0.15, 0.0, 1.05)
	case "muse-glimmer":
		set(&p, 0.7, 0.95, 40, 0.0, 0.0, 1.0)
	case "dory2":
		set(&p, 0.6, 0.95, 20, 0.0, 0.0, 1.0)
	case "inkling2_loop", "inkling2":
		set(&p, 0.7, 0.95, 40, 0.0, 0.0, 1.0)
	case "nemochonk":
		set(&p, 0.7, 0.95, 40, 0.0, 0.0, 1.0)
	case "infix-v1", "infix_v1":
		set(&p, 0.7, 0.95, 20, 0.0, 0.0, 1.0) // vendor card: same for thinking and non-thinking
	case "hy_v4_flash":
		set(&p, 0.7, 0.80, 20, 0.0, 0.0, 1.05)
	case:
		return p, false
	}
	return p, true
}

@(private = "file")
Cand :: struct {
	id: i32,
	v:  f32, // logit, later probability
}

Sampler_State :: struct {
	rng:     u64,
	history: [dynamic]i32, // generated tokens of the current request
	scratch: [dynamic]f32,
	cands:   [dynamic]Cand,
}

sampler_destroy :: proc(s: ^Sampler_State) {
	delete(s.history)
	delete(s.scratch)
	delete(s.cands)
}

@(private = "file")
splitmix64 :: proc(x: ^u64) -> u64 {
	x^ += 0x9E3779B97F4A7C15
	z := x^
	z = (z ~ (z >> 30)) * 0xBF58476D1CE4E5B9
	z = (z ~ (z >> 27)) * 0x94D049BB133111EB
	return z ~ (z >> 31)
}

// Starts a request: clears the history and seeds the PRNG (seed < 0: wall clock).
sampler_begin :: proc(s: ^Sampler_State, p: Sampling_Params) {
	clear(&s.history)
	seed := u64(p.seed)
	if p.seed < 0 do seed = u64(time.now()._nsec)
	s.rng = splitmix64(&seed)
	if s.rng == 0 do s.rng = 0x2545F4914F6CDD1D
}

sampler_accept :: proc(s: ^Sampler_State, tok: i32) {
	append(&s.history, tok)
}

@(private = "file")
rand_f32 :: proc(s: ^Sampler_State) -> f32 { // xorshift64*, uniform in [0, 1)
	x := s.rng
	x ~= x >> 12
	x ~= x << 25
	x ~= x >> 27
	s.rng = x
	return f32((x * 0x2545F4914F6CDD1D) >> 40) * (1.0 / 16777216.0)
}

@(private = "file")
argmax_f32 :: proc(v: []f32) -> i32 {
	bi := 0
	bv := v[0]
	for i in 1 ..< len(v) do if v[i] > bv {bv = v[i]; bi = i}
	return i32(bi)
}

@(private = "file")
sift_down :: proc(h: []Cand, i0: int) {
	i := i0
	for {
		l := 2 * i + 1
		if l >= len(h) do return
		m := l
		if l + 1 < len(h) && h[l + 1].v < h[l].v do m = l + 1
		if h[m].v >= h[i].v do return
		h[i], h[m] = h[m], h[i]
		i = m
	}
}

// Fills s.cands with the k largest logits, sorted descending.
@(private = "file")
select_top_k :: proc(s: ^Sampler_State, logits: []f32, k: int) {
	clear(&s.cands)
	for i in 0 ..< k do append(&s.cands, Cand{i32(i), logits[i]})
	h := s.cands[:]
	for i := k / 2 - 1; i >= 0; i -= 1 do sift_down(h, i)
	for i in k ..< len(logits) {
		if logits[i] > h[0].v {
			h[0] = {i32(i), logits[i]}
			sift_down(h, 0)
		}
	}
	slice.sort_by(h, proc(a, b: Cand) -> bool {return a.v > b.v})
}

sample_token :: proc(logits: []f32, s: ^Sampler_State, p: Sampling_Params) -> i32 {
	n := len(logits)
	if n == 0 do return 0

	// (a) penalties on a scratch copy
	lg := logits
	window := p.repeat_last_n < 0 ? len(s.history) : min(p.repeat_last_n, len(s.history))
	if window > 0 && (p.repeat_penalty != 1 || p.presence_penalty != 0 || p.frequency_penalty != 0) {
		resize(&s.scratch, n)
		copy(s.scratch[:], logits)
		lg = s.scratch[:]
		counts := make(map[i32]int, 64, context.temp_allocator)
		for t in s.history[len(s.history) - window:] do counts[t] += 1
		for t, c in counts {
			if t < 0 || int(t) >= n do continue
			v := lg[t]
			if p.repeat_penalty != 1 && p.repeat_penalty > 0 do v = v > 0 ? v / p.repeat_penalty : v * p.repeat_penalty
			v -= f32(c) * p.frequency_penalty + p.presence_penalty
			lg[t] = v
		}
	}

	// (a2) opt-in logit bias on the scratch copy (never the backend's buffer)
	if len(p.logit_bias) > 0 {
		if raw_data(lg) == raw_data(logits) {
			resize(&s.scratch, n)
			copy(s.scratch[:], logits)
			lg = s.scratch[:]
		}
		for b in p.logit_bias do if b.id >= 0 && int(b.id) < n do lg[b.id] += b.bias
	}

	// (b) greedy
	if p.temperature <= 0 do return argmax_f32(lg)

	// (c) candidates: top_k, or a capped nucleus pool when top_p needs sorted input
	use_top_p := p.top_p > 0 && p.top_p < 1
	k := p.top_k > 0 ? min(p.top_k, n) : (use_top_p ? min(SAMPLER_NUCLEUS_CAP, n) : n)
	if k < n {
		select_top_k(s, lg, k)
	} else {
		resize(&s.cands, n)
		for i in 0 ..< n do s.cands[i] = {i32(i), lg[i]}
		if use_top_p do slice.sort_by(s.cands[:], proc(a, b: Cand) -> bool {return a.v > b.v})
	}
	c := s.cands[:]

	// (d) temperature + softmax
	mx := c[0].v
	for e in c do mx = max(mx, e.v)
	inv_t := 1.0 / p.temperature
	sum: f32 = 0
	for &e in c {
		e.v = math.exp((e.v - mx) * inv_t)
		sum += e.v
	}
	inv := 1.0 / sum
	for &e in c do e.v *= inv
	pmax := 1.0 * inv // probability of the max logit

	// (e) min_p (compacts in place, keeps order)
	if p.min_p > 0 {
		thr := p.min_p * pmax
		w := 0
		for e in c do if e.v >= thr {c[w] = e; w += 1}
		c = c[:w]
	}

	// (f) top_p over the descending list; always keeps >= 1 token
	if use_top_p {
		tot: f32 = 0
		for e in c do tot += e.v
		target := p.top_p * tot
		cum: f32 = 0
		keep := len(c)
		for e, i in c {
			cum += e.v
			if cum >= target {keep = i + 1; break}
		}
		c = c[:keep]
	}

	// (g) categorical draw over the remaining mass
	tot: f32 = 0
	for e in c do tot += e.v
	r := rand_f32(s) * tot
	for e in c {
		r -= e.v
		if r < 0 do return e.id
	}
	return c[len(c) - 1].id
}
