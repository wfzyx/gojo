package gojo_core

// Minimal zero-dependency GGUF tokenizer (GPT-2 byte-level BPE & SentencePiece).
// Reads tokenizer.ggml.{tokens, merges, scores, model, bos_token_id, eos_token_id} straight from GGUF.

import "core:fmt"
import "core:slice"
import "core:strconv"
import "core:strings"
import "core:unicode/utf8"

Tokenizer :: struct {
	tokens:      []string,
	token_to_id: map[string]i32,
	merges:      map[string]int, // "a b" -> rank
	scores:      []f32,
	model_type:  string, // "gpt2" or "llama" (SentencePiece)
	bos_id:      i32,
	eos_id:      i32,
	stop_ids:    [dynamic]i32,
	byte_to_uni: [256]rune,
	uni_to_byte: map[rune]u8,
	loaded:      bool,
}

@(private = "file")
init_gpt2_byte_tables :: proc(t: ^Tokenizer) {
	// Standard GPT-2 bytes_to_unicode() bijection
	bs: [dynamic]int
	defer delete(bs)
	for b in 33 ..= 126 do append(&bs, b)
	for b in 161 ..= 172 do append(&bs, b)
	for b in 174 ..= 255 do append(&bs, b)
	in_bs: [256]bool
	for b in bs do in_bs[b] = true
	n := 0
	for b in 0 ..< 256 {
		r: rune
		if in_bs[b] {
			r = rune(b)
		} else {
			r = rune(256 + n)
			n += 1
		}
		t.byte_to_uni[b] = r
		t.uni_to_byte[r] = u8(b)
	}
}

tokenizer_load :: proc(t: ^Tokenizer, path: string) -> bool {
	g, ok := gguf_open(path)
	if !ok do return false
	defer gguf_close(&g)
	return tokenizer_load_from_gguf(t, &g)
}

tokenizer_load_from_gguf :: proc(t: ^Tokenizer, g: ^GGUF_File) -> bool {
	init_gpt2_byte_tables(t)
	tok_v, has_tok := g.kv["tokenizer.ggml.tokens"]
	if !has_tok {fmt.eprintln("tokenizer: missing tokenizer.ggml.tokens"); return false}
	arr, is_arr := tok_v.([]GGUF_Value)
	if !is_arr do return false

	t.tokens = make([]string, len(arr))
	for v, i in arr {
		if s, is_s := v.(string); is_s {
			cs := strings.clone(s)
			t.tokens[i] = cs
			t.token_to_id[cs] = i32(i)
		}
	}
	if mv, ok := g.kv["tokenizer.ggml.model"]; ok {
		if s, is_s := mv.(string); is_s do t.model_type = strings.clone(s)
	}
	if merges_v, ok := g.kv["tokenizer.ggml.merges"]; ok {
		if marr, is_m := merges_v.([]GGUF_Value); is_m {
			for mv, rank in marr {
				if s, is_s := mv.(string); is_s do t.merges[strings.clone(s)] = rank
			}
		}
	}
	if sc_v, ok := g.kv["tokenizer.ggml.scores"]; ok {
		if sarr, is_s := sc_v.([]GGUF_Value); is_s {
			t.scores = make([]f32, len(sarr))
			for sv, i in sarr {
				if f, is_f := sv.(f64); is_f do t.scores[i] = f32(f)
			}
		}
	}
	t.bos_id = i32(gguf_u_opt(g, "tokenizer.ggml.bos_token_id", 1))
	t.eos_id = i32(gguf_u_opt(g, "tokenizer.ggml.eos_token_id", 2))
	append(&t.stop_ids, t.eos_id)
	for special in ([]string{"<|im_end|>", "<|eot_id|>", "<end_of_turn>", "<|endoftext|>", "</s>", "<|eot|>", "<|end_of_text|>", "<|content_model_end_sampling|>"}) {
		if id, ok := t.token_to_id[special]; ok && !slice.contains(t.stop_ids[:], id) {
			append(&t.stop_ids, id)
		}
	}
	t.loaded = true
	return true
}

tok_is_stop :: proc(t: ^Tokenizer, id: i32) -> bool {
	for s in t.stop_ids do if s == id do return true
	return false
}

// Merge candidate for the heap. `pri` is the BPE rank, or the negated SPM score (lower merges first).
// Ties break on the left node index, which is monotone with byte offset (leftmost wins).
@(private = "file")
Merge_Cand :: struct {
	pri:   f64,
	left:  i32,
	right: i32,
	ll:    i32, // left length at push time (staleness check)
	rl:    i32, // right length at push time (staleness check)
}

// Symbol node: a view [start, start+len) into the session text, in a doubly linked list.
@(private = "file")
Sym_Node :: struct {
	start: i32,
	len:   i32,
	prev:  i32,
	next:  i32,
	alive: bool,
}

@(private = "file")
cand_less :: #force_inline proc(a, b: Merge_Cand) -> bool {
	if a.pri != b.pri do return a.pri < b.pri
	return a.left < b.left
}

@(private = "file")
heap_push :: proc(h: ^[dynamic]Merge_Cand, c: Merge_Cand) {
	append(h, c)
	i := len(h) - 1
	for i > 0 {
		par := (i - 1) / 2
		if !cand_less(h[i], h[par]) do break
		h[i], h[par] = h[par], h[i]
		i = par
	}
}

@(private = "file")
heap_pop :: proc(h: ^[dynamic]Merge_Cand) -> Merge_Cand {
	top := h[0]
	last := pop(h)
	if len(h) > 0 {
		h[0] = last
		i := 0
		n := len(h)
		for {
			l := 2 * i + 1
			r := l + 1
			m := i
			if l < n && cand_less(h[l], h[m]) do m = l
			if r < n && cand_less(h[r], h[m]) do m = r
			if m == i do break
			h[i], h[m] = h[m], h[i]
			i = m
		}
	}
	return top
}

// Priority of merging adjacent nodes l and r, or ok=false if the pair cannot merge.
@(private = "file")
pair_pri :: proc(t: ^Tokenizer, text: string, nodes: []Sym_Node, use_scores: bool, keybuf: ^[dynamic]u8, l, r: i32) -> (pri: f64, ok: bool) {
	ln := nodes[l]
	rn := nodes[r]
	if use_scores {
		id, has := t.token_to_id[text[ln.start:rn.start + rn.len]]
		if !has do return 0, false
		sc: f32 = int(id) < len(t.scores) ? t.scores[id] : 0
		return -f64(sc), true
	}
	clear(keybuf)
	append(keybuf, ..transmute([]u8)text[ln.start:ln.start + ln.len])
	append(keybuf, ' ')
	append(keybuf, ..transmute([]u8)text[rn.start:rn.start + rn.len])
	rank, has := t.merges[string(keybuf[:])]
	if !has do return 0, false
	return f64(rank), true
}

@(private = "file")
push_pair :: proc(h: ^[dynamic]Merge_Cand, t: ^Tokenizer, text: string, nodes: []Sym_Node, use_scores: bool, keybuf: ^[dynamic]u8, l, r: i32) {
	if l < 0 || r < 0 do return
	pri, ok := pair_pri(t, text, nodes, use_scores, keybuf, l, r)
	if !ok do return
	heap_push(h, Merge_Cand{pri = pri, left = l, right = r, ll = nodes[l].len, rl = nodes[r].len})
}

// Greedy lowest-priority-first merging over a linked list of symbol views, O(N log N).
@(private = "file")
bpe_merge_nodes :: proc(t: ^Tokenizer, text: string, nodes: []Sym_Node, use_scores: bool) {
	n := len(nodes)
	if n < 2 do return
	heap: [dynamic]Merge_Cand
	defer delete(heap)
	keybuf: [dynamic]u8
	defer delete(keybuf)
	reserve(&heap, n)
	for i in 0 ..< n - 1 do push_pair(&heap, t, text, nodes, use_scores, &keybuf, i32(i), i32(i + 1))
	for len(heap) > 0 {
		c := heap_pop(&heap)
		l, r := c.left, c.right
		if !nodes[l].alive || !nodes[r].alive || nodes[l].next != r || nodes[l].len != c.ll || nodes[r].len != c.rl do continue
		nodes[l].len += nodes[r].len
		nodes[l].next = nodes[r].next
		if nodes[r].next >= 0 do nodes[nodes[r].next].prev = l
		nodes[r].alive = false
		push_pair(&heap, t, text, nodes, use_scores, &keybuf, nodes[l].prev, l)
		push_pair(&heap, t, text, nodes, use_scores, &keybuf, l, nodes[l].next)
	}
}

@(private = "file")
tok_encode_bpe_chunk :: proc(t: ^Tokenizer, chunk: string, out: ^[dynamic]i32) {
	if len(chunk) == 0 do return
	// Map raw UTF-8 bytes to GPT-2 unicode symbols, one node per byte.
	buf_all := make([dynamic]u8, 0, len(chunk) * 2)
	defer delete(buf_all)
	nodes := make([]Sym_Node, len(chunk))
	defer delete(nodes)
	for b, i in transmute([]u8)chunk {
		buf, n := utf8.encode_rune(t.byte_to_uni[b])
		start := i32(len(buf_all))
		append(&buf_all, ..buf[:n])
		nodes[i] = Sym_Node{start = start, len = i32(n), prev = i32(i - 1), next = i + 1 < len(chunk) ? i32(i + 1) : -1, alive = true}
	}
	text := string(buf_all[:])
	bpe_merge_nodes(t, text, nodes, false)
	for i: i32 = 0; i >= 0; i = nodes[i].next {
		if id, ok := t.token_to_id[text[nodes[i].start:nodes[i].start + nodes[i].len]]; ok do append(out, id)
	}
}

@(private = "file")
tok_encode_spm :: proc(t: ^Tokenizer, text: string, out: ^[dynamic]i32) {
	if len(text) == 0 do return
	replaced, _ := strings.replace_all(text, " ", "▁", context.temp_allocator)
	if !strings.has_prefix(replaced, "▁") {
		replaced = strings.concatenate({"▁", replaced}, context.temp_allocator)
	}
	nodes: [dynamic]Sym_Node
	defer delete(nodes)
	for r, bi in replaced {
		_, n := utf8.encode_rune(r)
		append(&nodes, Sym_Node{start = i32(bi), len = i32(n), prev = i32(len(nodes) - 1), next = -1, alive = true})
	}
	for i in 0 ..< len(nodes) - 1 do nodes[i].next = i32(i + 1)
	bpe_merge_nodes(t, replaced, nodes[:], true)
	for i: i32 = 0; i >= 0; i = nodes[i].next {
		s := replaced[nodes[i].start:nodes[i].start + nodes[i].len]
		if id, ok := t.token_to_id[s]; ok {
			append(out, id)
		} else {
			for b in transmute([]u8)s {
				hex := fmt.tprintf("<0x%02X>", b)
				if bid, ok2 := t.token_to_id[hex]; ok2 do append(out, bid)
			}
		}
	}
}

// Encode `text` into token IDs, recognizing exact special tokens (like <|im_start|>, <|im_end|>) verbatim.
tok_encode :: proc(t: ^Tokenizer, text: string, add_bos := false) -> [dynamic]i32 {
	out: [dynamic]i32
	if add_bos && t.bos_id >= 0 do append(&out, t.bos_id)
	specials := [?]string{
		"<|im_start|>", "<|im_end|>", "<|startoftext|>", "<|endoftext|>",
		"<|begin_of_text|>", "<|start_header_id|>", "<|end_header_id|>", "<|eot_id|>",
		"<bos>", "<eos>", "<start_of_turn>", "<end_of_turn>", "<s>", "</s>",
		"<think>", "</think>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>",
		"<|start|>", "<|message|>", "<|eot|>", "<|eom|>", "<|end_of_text|>",
		"<|message_user|>", "<|message_model|>", "<|message_system|>", "<|message_tool|>",
		"<|content_text|>", "<|content_thinking|>", "<|content_xml|>", "<|content_image|>",
		"<|content_invoke_tool_json|>", "<|content_invoke_tool_text|>", "<|content_tool_error|>",
		"<|end_message|>", "<|content_model_end_sampling|>",
		"[INST]", "[/INST]", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]", "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]",
		"[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]", "[TOOL_CALLS]", "[ARGS]", "[TOOL_RESULTS]", "[/TOOL_RESULTS]",
		"[THINK]", "[/THINK]",
	}
	is_bpe := t.model_type == "gpt2" || len(t.merges) > 0
	// Resolve ids once; cache each special's next position so the scan stays linear.
	ids: [len(specials)]i32
	has: [len(specials)]bool
	next_pos: [len(specials)]int // -1: not searched yet; max(int): no more occurrences
	for sp, i in specials {
		ids[i], has[i] = t.token_to_id[sp]
		next_pos[i] = -1
	}
	off := 0
	for off < len(text) {
		rem := text[off:]
		best_pos := len(rem)
		best_i := -1
		for sp, i in specials {
			if !has[i] do continue
			if next_pos[i] == -1 || (next_pos[i] != max(int) && next_pos[i] < off) {
				if p := strings.index(rem, sp); p >= 0 {
					next_pos[i] = off + p
				} else {
					next_pos[i] = max(int)
				}
			}
			if next_pos[i] != max(int) && next_pos[i] - off < best_pos {
				best_pos = next_pos[i] - off
				best_i = i
			}
		}
		plain := rem[:best_pos]
		if len(plain) > 0 {
			if is_bpe do tok_encode_bpe_chunk(t, plain, &out)
			else do tok_encode_spm(t, plain, &out)
		}
		if best_i < 0 do break
		append(&out, ids[best_i])
		off += best_pos + len(specials[best_i])
	}
	return out
}

tok_decode_piece :: proc(t: ^Tokenizer, id: i32, allocator := context.temp_allocator) -> string {
	if id < 0 || int(id) >= len(t.tokens) do return ""
	s := t.tokens[id]
	if len(s) == 6 && strings.has_prefix(s, "<0x") && strings.has_suffix(s, ">") {
		if v, ok := strconv.parse_uint(s[3:5], 16); ok {
			b := [1]u8{u8(v)}
			return strings.clone(string(b[:]), allocator)
		}
	}
	if t.model_type == "gpt2" || len(t.merges) > 0 {
		buf: [dynamic]u8
		defer delete(buf)
		for r in s {
			if b, ok := t.uni_to_byte[r]; ok {
				append(&buf, b)
			} else {
				rb, n := utf8.encode_rune(r)
				append(&buf, ..rb[:n])
			}
		}
		return strings.clone(string(buf[:]), allocator)
	}
	res, _ := strings.replace_all(s, "\u2581", " ", allocator)
	return res
}

ChatMessage :: struct {
	role:    string,
	content: string,
}

// Format OpenAI chat messages using the model's detected chat template tokens.
tok_format_chat :: proc(t: ^Tokenizer, msgs: []ChatMessage, allocator := context.temp_allocator) -> string {
	b: strings.Builder
	strings.builder_init(&b, allocator)
	_, has_ms := t.token_to_id["<|start|>"]
	_, has_mm := t.token_to_id["<|message|>"]
	_, has_me := t.token_to_id["<|eot|>"]
	if has_ms && has_mm && has_me {
		if _, has_bt := t.token_to_id["<|begin_of_text|>"]; has_bt do strings.write_string(&b, "<|begin_of_text|>")
		for m in msgs {
			switch m.role {
			case "assistant":
				fmt.sbprintf(&b, "<|start|>assistant to=user<|message|>%s<|eot|>", m.content)
			case "system", "developer":
				fmt.sbprintf(&b, "<|start|>system<|message|>%s<|eot|>", m.content)
			case:
				fmt.sbprintf(&b, "<|start|>%s<|message|>%s<|eot|>", m.role, m.content)
			}
		}
		strings.write_string(&b, "<|start|>assistant")
	} else if _, has := t.token_to_id["<|im_start|>"]; has {
		if _, has_sot := t.token_to_id["<|startoftext|>"]; has_sot do strings.write_string(&b, "<|startoftext|>")
		for m in msgs {
			fmt.sbprintf(&b, "<|im_start|>%s\n%s<|im_end|>\n", m.role, m.content)
		}
		strings.write_string(&b, "<|im_start|>assistant\n")
	} else if _, has_g := t.token_to_id["<start_of_turn>"]; has_g {
		if _, has_bos := t.token_to_id["<bos>"]; has_bos do strings.write_string(&b, "<bos>")
		for m in msgs {
			role := m.role == "assistant" ? "model" : m.role
			fmt.sbprintf(&b, "<start_of_turn>%s\n%s<end_of_turn>\n", role, m.content)
		}
		strings.write_string(&b, "<start_of_turn>model\n")
	} else if _, has_l3 := t.token_to_id["<|start_header_id|>"]; has_l3 {
		strings.write_string(&b, "<|begin_of_text|>")
		for m in msgs {
			fmt.sbprintf(&b, "<|start_header_id|>%s<|end_header_id|>\n\n%s<|eot_id|>", m.role, m.content)
		}
		strings.write_string(&b, "<|start_header_id|>assistant<|end_header_id|>\n\n")
	} else if _, has_inst := t.token_to_id["[INST]"]; has_inst && "[/INST]" in t.token_to_id {
		// Mistral v7 / Tekken
		if _, has_bos := t.token_to_id["<s>"]; has_bos do strings.write_string(&b, "<s>")
		_, has_sp := t.token_to_id["[SYSTEM_PROMPT]"]
		_, has_set := t.token_to_id["[MODEL_SETTINGS]"]
		pending_sys := ""
		settings_done := false
		for m in msgs {
			switch m.role {
			case "system", "developer":
				if has_sp do fmt.sbprintf(&b, "[SYSTEM_PROMPT]%s[/SYSTEM_PROMPT]", m.content)
				else do pending_sys = m.content
			case "assistant":
				fmt.sbprintf(&b, "%s</s>", m.content)
			case:
				if has_set && !settings_done {
					strings.write_string(&b, `[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]`)
				}
				settings_done = true
				if pending_sys != "" {
					fmt.sbprintf(&b, "[INST]%s\n\n%s[/INST]", pending_sys, m.content)
					pending_sys = ""
				} else {
					fmt.sbprintf(&b, "[INST]%s[/INST]", m.content)
				}
			}
		}
	} else {
		for m in msgs {
			fmt.sbprintf(&b, "%s: %s\n", m.role, m.content)
		}
		strings.write_string(&b, "assistant: ")
	}
	return strings.to_string(b)
}
