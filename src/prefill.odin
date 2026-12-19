package gojo

create_batched_pipelines :: proc(m: ^Model) {}

model_prefill :: proc(m: ^Model, toks: []i32, all_logits: bool) -> []f32 {
	out: [dynamic]f32
	for t in toks {
		l := model_decode(m, t)
		if all_logits do append(&out, ..l)
	}
	if all_logits do return out[:]
	return ([^]f32)(m.io.mapped)[:N_VOCAB]
}
