package gojo_core

// OpenAI / llama-server compatible HTTP/1.1 server (`gojo serve`), meant as a drop-in for
// `llama-server` behind llama-swap or direct clients.
//
// Endpoints: /health, /props, /v1/models, /v1/chat/completions (tools, streaming, reasoning_content),
//            /v1/completions, /completion, /tokenize, /detokenize.
// Decoding: backends that expose host logits (prefill_logits/decode_logits) use the stochastic sampler in sampler.odin
// (temperature, top_p, top_k, min_p, presence/frequency/repeat penalties, seed); the others stay greedy (GPU argmax).
// Omitted params fall back to the GGUF `general.sampling.*` keys when present, else vendor_sampling_defaults(arch, thinking), else greedy.
// Multimodal (--mmproj): image_url / image / input_audio / audio_url content parts are encoded through the
// ServeMM callbacks and injected as continuous embeddings (MM_Embed_Span). Without a ServeMM, image parts
// are replaced by "[image]".

import "core:encoding/base64"
import "core:encoding/json"
import "core:c"
import "core:os"
import "core:fmt"
import "core:math"
import "core:net"
import "core:path/filepath"
import "core:slice"
import "core:strconv"
import "core:strings"
import "core:sys/posix"
import "core:time"

// Token positions [pos, pos + n_toks) of the prompt whose embeddings are replaced by `embeds` (n_toks * n_embd f32).
MM_Embed_Span :: struct {
	pos:    int,
	n_toks: int,
	embeds: []f32,
}

// Multimodal encoder callbacks (populated by main, which may import src/mm/*). Returned `embeds` are owned by the
// caller (`delete`). Rows are n_embd floats each.
ServeMM :: struct {
	userdata:     rawptr,
	has_vision:   bool,
	has_audio:    bool,
	encode_image: proc(ud: rawptr, img: []u8) -> (embeds: []f32, n_toks: int, ok: bool),
	encode_audio: proc(ud: rawptr, wav: []u8) -> (embeds: []f32, n_toks: int, ok: bool),
}

ServeBackend :: struct {
	userdata: rawptr,
	reset:    proc(ud: rawptr),
	prefill:  proc(ud: rawptr, toks: []i32) -> i32,
	decode:   proc(ud: rawptr, tok: i32) -> i32,
	// Prefill with some positions' embeddings replaced (multimodal); nil if unsupported.
	prefill_embeds: proc(ud: rawptr, toks: []i32, spans: []MM_Embed_Span) -> i32,
	// Optional host-logit variants (return the full vocab row, valid until the next call); enable stochastic sampling.
	prefill_logits:        proc(ud: rawptr, toks: []i32) -> []f32,
	decode_logits:         proc(ud: rawptr, tok: i32) -> []f32,
	prefill_embeds_logits: proc(ud: rawptr, toks: []i32, spans: []MM_Embed_Span) -> []f32,
	mm:       ServeMM,
	n_embd:   int, // embedding width expected by prefill_embeds (validates encoder output)
	// Optional disk-backed prompt KV snapshots (--kv-cache-dir). kv_save stores the state, which must hold exactly `toks`;
	// kv_load resets the backend and restores a snapshot whose tokens are a strict prefix of `toks` (loaded_len tokens).
	kv_save:  proc(ud: rawptr, path: string, toks: []i32) -> bool,
	kv_load:  proc(ud: rawptr, path: string, toks: []i32) -> (loaded_len: int, ok: bool),
	kv_fp:    u64, // model fingerprint used to name snapshot files
	// Optional shared-prefix multi-agent batching (--parallel N): prefill the shared prefix once, then step up to
	// `batch_max` agents together (one weight read + one shared-prefix KV read per step). out_logits = [len(toks) * n_vocab].
	batch_max:            int,
	batch_prefill_prefix: proc(ud: rawptr, prefix: []i32) -> bool,
	batch_step:           proc(ud: rawptr, agent_toks: []i32, out_logits: []f32) -> bool,
	batch_reset:          proc(ud: rawptr),
	// Optional prefix-cache hooks. Pure-attention backends: rewind truncates the KV position to new_pos (0 <= new_pos <= pos).
	// Recurrent/hybrid backends: snap_save stores the state right after prompt prefill (before any generated token);
	// snap_restore reloads exactly that state (position included). Both return false when unsupported at runtime.
	rewind:       proc(ud: rawptr, new_pos: int) -> bool,
	snap_save:    proc(ud: rawptr) -> bool,
	snap_restore: proc(ud: rawptr) -> bool,
	// Optional /v1/embeddings hook: the residual hidden state after layer `layer` (< 0: the last layer; else 0 <= layer < n_layer)
	// of the last token (all_tokens = false: n_toks = 1) or of every token (len(hidden) = len(toks) * n_embd). The state is
	// computed from position 0 of a freshly reset backend; `hidden` is valid until the next backend call.
	n_layer:        int,
	prefill_hidden: proc(ud: rawptr, toks: []i32, layer: int, all_tokens: bool) -> (hidden: []f32, n_toks: int, ok: bool),
}

// Per-request multimodal collector: content_text() replaces each media part by a sentinel and records the encoded item.
@(private = "file")
MM_Item :: struct {
	audio:  bool,
	embeds: []f32,
	n_toks: int,
}

@(private = "file")
MM_Req :: struct {
	be:    ^ServeBackend,
	items: [dynamic]MM_Item,
	err:   string,
}

@(private = "file")
mm_req: ^MM_Req // set only during handle_chat (server is single-threaded)

@(private = "file")
prefix_cache: [dynamic]i32 // exact tokens currently loaded in the single slot's KV/GDN state (heap-allocated)

@(private = "file")
snap_prefix: [dynamic]i32 // prompt tokens held by the backend's snap_save checkpoint (cleared on every reset)

// Reset the backend and drop every cached-token record (prefix_cache and the snap_prefix checkpoint).
@(private = "file")
backend_reset :: proc(be: ServeBackend) {
	be.reset(be.userdata)
	clear(&prefix_cache)
	clear(&snap_prefix)
}

@(private = "file")
MM_SENT_OPEN :: "\x01MM"
@(private = "file")
MM_SENT_CLOSE :: "\x02"

@(private = "file")
Tool_Style :: enum {
	None,
	Hermes,   // <tool_call>{"name":..,"arguments":{..}}</tool_call>          (Qwen2.5 / Qwen3)
	Qwen_XML, // <tool_call><function=n><parameter=k>v</parameter></function></tool_call> (Qwen3.5)
	LFM,      // <|tool_call_start|>[fn(a=1, b="x")]<|tool_call_end|>          (LFM2.x)
	Atem,     // <atem:function_calls><atem:invoke name="n"><atem:parameter name="k">v</atem:parameter></atem:invoke></atem:function_calls> (Muse Glimmer)
	Inkling,  // <|message_model|>NAME<|content_invoke_tool_json|>{"name":"NAME","args":{...}}<|end_message|> (Inkling 2)
	Mistral,  // [TOOL_CALLS]name[ARGS]{...}</s> (Mistral v7 / Tekken, repeated per call)
	DSML,     // <｜DSML｜tool_calls><｜DSML｜invoke name="n"><｜DSML｜parameter name="k" string="true|false">v</｜DSML｜parameter>... (InfiX-V1)
}

@(private = "file")
Serve_Cfg :: struct {
	model_name:       string,
	template:         string, // raw jinja chat template from the GGUF (reported by /props)
	n_ctx:            int,
	chatml:           bool,
	bos:              string,
	style:            Tool_Style,
	tool_start:       string,
	tool_end:         string,
	has_think:        bool,   // model emits <think>...</think>
	think_in_prompt:  bool,   // generation prompt itself opens a <think> block
	think_open:       string, // appended to the generation prompt when thinking is on
	think_closed:     string, // appended when enable_thinking=false (empty: nothing)
	lfm3:             bool,   // LFM3 template flavour (tool role, <think></think> in history, \n\n between calls)
	qwen4:            bool,   // Qwen4 template flavour (preserve <think>...</think> in assistant history for prefix cache hits)
	muse:             bool,   // Muse Glimmer template flavour (<|start|>role<|message|>...<|eot|>/<|eom|>)
	inkling:          bool,   // Inkling 2 template flavour (<|message_user|><|content_text|>...<|end_message|>)
	model_settings:   bool,   // vocabulary has [MODEL_SETTINGS] (Mistral reasoning_effort block)
	dsml:             bool,   // InfiX-V1 template flavour (<｜User｜>/<｜Assistant｜>, </think> closes thinking, DSML tool calls)
	mistral:          bool,   // Mistral v7 / Tekken template flavour ([INST]...[/INST], [THINK]...[/THINK], [TOOL_CALLS]name[ARGS]{...})
	sampling:         Sampling_Params, // GGUF general.sampling.* values (greedy base; only used when gguf_has_sampling)
	arch:             string, // GGUF general.architecture (keys vendor_sampling_defaults)
	gguf_has_sampling: bool,  // at least one general.sampling.* key is present
	has_logits:       bool,   // backend exposes host logits (stochastic sampling possible); else decoding is greedy
	default_bias:     []Logit_Bias, // --logit-bias (server default; a request logit_bias replaces it)
	think_biases:     []Logit_Bias, // resolved hesitation-token biases, applied only inside the thinking block
	think_budget:     int,    // --think-budget (0 = unlimited)
	loop_break:       bool,   // --think-loop-break
	think_close:      string, // closing think tag for this model ("[/THINK]" / "</think>")
}

// Opt-in anti-overthinking controls (set by main from CLI flags). Everything is OFF at its zero value.
Serve_Opts :: struct {
	logit_bias:   string,
	think_bias:   f32,
	think_words:  string,
	think_budget: int,
	loop_break:   bool,
}
serve_opts: Serve_Opts

DEFAULT_THINK_WORDS :: "Actually,Wait,Hmm,Maybe,Perhaps,Alternatively,reconsider,rethink,revisit"

// Parse "ID:VAL,..." plus llama.cpp "ID-VAL" / "ID+VAL" (the sign belongs to the value).
parse_logit_bias_spec :: proc(spec: string, allocator := context.allocator) -> []Logit_Bias {
	out := make([dynamic]Logit_Bias, allocator)
	for part in strings.split(spec, ",", context.temp_allocator) {
		e := strings.trim_space(part)
		if e == "" do continue
		cut := strings.index_byte(e, ':')
		vstart := cut + 1
		if cut < 0 {
			for i in 1 ..< len(e) do if e[i] == '-' || e[i] == '+' {cut = i; vstart = i; break}
		}
		if cut <= 0 {fmt.eprintfln("serve: ignoring bad --logit-bias entry %q", e); continue}
		id, idok := strconv.parse_int(e[:cut])
		val, vok := strconv.parse_f32(e[vstart:])
		if !idok || !vok || id < 0 {fmt.eprintfln("serve: ignoring bad --logit-bias entry %q", e); continue}
		append(&out, Logit_Bias{i32(id), val})
	}
	return out[:]
}

// Single-token variants of each hesitation word (<Word>, " <Word>", <word>, " <word>") with the bias attached.
resolve_think_biases :: proc(tok: ^Tokenizer, words: string, bias: f32) -> []Logit_Bias {
	out := make([dynamic]Logit_Bias)
	seen := make(map[i32]bool, 32, context.temp_allocator)
	for w0 in strings.split(words, ",", context.temp_allocator) {
		w := strings.trim_space(w0)
		if w == "" do continue
		lower := strings.to_lower(w, context.temp_allocator)
		upper := w
		if r := w[0]; r >= 'a' && r <= 'z' do upper = strings.concatenate({string([]u8{r - 32}), w[1:]}, context.temp_allocator)
		for v in ([4]string{upper, strings.concatenate({" ", upper}, context.temp_allocator), lower, strings.concatenate({" ", lower}, context.temp_allocator)}) {
			ids := tok_encode(tok, v, add_bos = false)
			defer delete(ids)
			if len(ids) == 1 && !seen[ids[0]] {
				seen[ids[0]] = true
				append(&out, Logit_Bias{ids[0], bias})
			}
		}
	}
	return out[:]
}

// Does any suffix of `h` (last <= 256 tokens) loop? Long suffix (8..40) seen >= 3x, or short suffix (4..7) repeated >= 5x at the tail.
think_loop_detected :: proc(h: []i32) -> bool {
	if len(h) < 48 do return false
	w := h[max(len(h) - 256, 0):]
	n := len(w)
	for L in 4 ..= 7 {
		if n < 5 * L do continue
		rep := true
		for i in n - 4 * L ..< n do if w[i] != w[i - L] {rep = false; break}
		if rep do return true
	}
	for L in 8 ..= 40 {
		suf := w[n - L:]
		cnt := 0
		for i := 0; i + L <= n; i += 1 {
			if w[i] == suf[0] && slice.equal(w[i:i + L], suf) do cnt += 1
		}
		if cnt >= 3 do return true
	}
	return false
}

@(private = "file")
Out_Format :: enum {Chat, Completion, Native}

@(private = "file")
req_counter: int

// ───────────────────────────── small JSON helpers ─────────────────────────────

@(private = "file")
jget :: proc(v: json.Value, key: string) -> json.Value {
	if o, ok := v.(json.Object); ok {
		if x, has := o[key]; has do return x
	}
	return nil
}

@(private = "file")
jstr :: proc(v: json.Value) -> (string, bool) {
	s, ok := v.(json.String)
	return string(s), ok
}

@(private = "file")
jint :: proc(v: json.Value, def: int) -> int {
	#partial switch x in v {
	case json.Integer: return int(x)
	case json.Float:   return int(x)
	}
	return def
}

@(private = "file")
jbool :: proc(v: json.Value, def: bool) -> bool {
	if b, ok := v.(json.Boolean); ok do return bool(b)
	return def
}

@(private = "file")
jarr :: proc(v: json.Value) -> json.Array {
	if a, ok := v.(json.Array); ok do return a
	return nil
}

@(private = "file")
jmarshal :: proc(v: json.Value) -> string {
	data, err := json.marshal(v, {sort_maps_by_key = true}, context.temp_allocator)
	if err != nil do return "null"
	return string(data)
}

// HF-style `tojson` (json.dumps defaults: ", " / ": " separators, ensure_ascii=False); keys sorted.
@(private = "file")
jmarshal_py :: proc(v: json.Value) -> string {
	b: strings.Builder
	strings.builder_init(&b, context.temp_allocator)
	jpy_write(&b, v)
	return strings.to_string(b)
}

@(private = "file")
jpy_write :: proc(b: ^strings.Builder, v: json.Value) {
	#partial switch x in v {
	case json.Object:
		strings.write_byte(b, '{')
		for k, i in sorted_keys(x) {
			if i > 0 do strings.write_string(b, ", ")
			strings.write_string(b, jmarshal(json.Value(k)))
			strings.write_string(b, ": ")
			jpy_write(b, x[k])
		}
		strings.write_byte(b, '}')
	case json.Array:
		strings.write_byte(b, '[')
		for e, i in x {
			if i > 0 do strings.write_string(b, ", ")
			jpy_write(b, e)
		}
		strings.write_byte(b, ']')
	case:
		strings.write_string(b, jmarshal(v))
	}
}

@(private = "file")
json_escape :: proc(s: string, allocator := context.temp_allocator) -> string {
	b: strings.Builder
	strings.builder_init(&b, allocator)
	for i in 0 ..< len(s) {
		ch := s[i]
		switch ch {
		case '"':  strings.write_string(&b, `\"`)
		case '\\': strings.write_string(&b, `\\`)
		case '\n': strings.write_string(&b, `\n`)
		case '\r': strings.write_string(&b, `\r`)
		case '\t': strings.write_string(&b, `\t`)
		case:
			if ch < 0x20 do fmt.sbprintf(&b, `\u%04x`, ch)
			else do strings.write_byte(&b, ch)
		}
	}
	return strings.to_string(b)
}

// Text of an OpenAI `content` field (string or array of parts).
@(private = "file")
content_text :: proc(v: json.Value) -> string {
	#partial switch c in v {
	case json.String: return string(c)
	case json.Array:
		b: strings.Builder
		strings.builder_init(&b, context.temp_allocator)
		for part in c {
			t, _ := jstr(jget(part, "type"))
			switch t {
			case "", "text", "input_text":
				s, _ := jstr(jget(part, "text"))
				strings.write_string(&b, s)
			case "image_url", "input_image", "image":
				if mm_req != nil && mm_req.be.mm.has_vision do mm_add_image(&b, part)
				else do strings.write_string(&b, "[image]")
			case "input_audio", "audio_url", "audio":
				if mm_req != nil && mm_req.be.mm.has_audio do mm_add_audio(&b, part)
				else do strings.write_string(&b, "[audio]")
			}
		}
		return strings.to_string(b)
	}
	return ""
}

// Decodes base64 payload of a data: URL, a file:// URL / existing path, or raw base64.
@(private = "file")
mm_load_bytes :: proc(ref: string) -> (data: []u8, ok: bool) {
	ref := strings.trim_space(ref)
	if strings.has_prefix(ref, "data:") {
		comma := strings.index_byte(ref, ',')
		if comma < 0 do return
		ref = ref[comma + 1:]
	} else if strings.has_prefix(ref, "file://") {
		d, err := os.read_entire_file(ref[len("file://"):], context.temp_allocator)
		return d, err == nil
	}
	d, err := base64.decode(ref, allocator = context.temp_allocator)
	if err != nil || len(d) == 0 do return
	return d, true
}

@(private = "file")
mm_sentinel :: proc(b: ^strings.Builder, idx: int) {
	fmt.sbprintf(b, "%s%d%s", MM_SENT_OPEN, idx, MM_SENT_CLOSE)
}

@(private = "file")
mm_fail :: proc(msg: string) {
	if mm_req.err == "" do mm_req.err = msg
}

@(private = "file")
mm_add_image :: proc(b: ^strings.Builder, part: json.Value) {
	ref: string
	t, _ := jstr(jget(part, "type"))
	f := jget(part, t)
	if f == nil do f = jget(part, "image_url")
	if u, ok := jstr(f); ok do ref = u
	else do ref, _ = jstr(jget(f, "url"))
	if ref == "" {mm_fail("image part has no url"); return}
	bytes, ok := mm_load_bytes(ref)
	if !ok {mm_fail("could not read image data (expect data:image/...;base64,..., file://, or raw base64)"); return}
	emb, n, eok := mm_req.be.mm.encode_image(mm_req.be.mm.userdata, bytes)
	if !eok {mm_fail("image encoding failed"); return}
	append(&mm_req.items, MM_Item{false, emb, n})
	mm_sentinel(b, len(mm_req.items) - 1)
}

@(private = "file")
mm_add_audio :: proc(b: ^strings.Builder, part: json.Value) {
	ref, format: string
	if ia := jget(part, "input_audio"); ia != nil {
		ref, _ = jstr(jget(ia, "data"))
		format, _ = jstr(jget(ia, "format"))
	} else if au := jget(part, "audio_url"); au != nil {
		if u, ok := jstr(au); ok do ref = u
		else do ref, _ = jstr(jget(au, "url"))
	}
	if ref == "" {mm_fail("audio part has no data"); return}
	if format != "" && format != "wav" && format != "wave" {mm_fail("only wav audio is supported"); return}
	bytes, ok := mm_load_bytes(ref)
	if !ok {mm_fail("could not read audio data (expect base64 wav)"); return}
	emb, n, eok := mm_req.be.mm.encode_audio(mm_req.be.mm.userdata, bytes)
	if !eok {mm_fail("audio encoding failed (wav PCM expected)"); return}
	append(&mm_req.items, MM_Item{true, emb, n})
	mm_sentinel(b, len(mm_req.items) - 1)
}

// Tokenizes `prompt` (containing sentinels) into ids, splicing <|vision_start|> + n placeholder ids + <|vision_end|>
// per media item and recording the exact span position.
@(private = "file")
mm_tokenize :: proc(tok: ^Tokenizer, prompt: string, req: ^MM_Req, ids: ^[dynamic]i32, spans: ^[dynamic]MM_Embed_Span) -> bool {
	vs, vs_ok := tok.token_to_id["<|vision_start|>"]
	ve, ve_ok := tok.token_to_id["<|vision_end|>"]
	img, img_ok := tok.token_to_id["<|image|>"]
	aud, aud_ok := tok.token_to_id["<|audio|>"]
	if !vs_ok || !ve_ok do return false
	rem := prompt
	for len(rem) > 0 {
		p := strings.index(rem, MM_SENT_OPEN)
		plain := p < 0 ? rem : rem[:p]
		if len(plain) > 0 {
			t := tok_encode(tok, plain, add_bos = false)
			append(ids, ..t[:])
			delete(t)
		}
		if p < 0 do break
		rem = rem[p + len(MM_SENT_OPEN):]
		q := strings.index(rem, MM_SENT_CLOSE)
		if q < 0 do return false
		idx := atoi(rem[:q])
		rem = rem[q + len(MM_SENT_CLOSE):]
		if idx < 0 || idx >= len(req.items) do return false
		it := req.items[idx]
		ph := it.audio ? aud : img
		if !(it.audio ? aud_ok : img_ok) do return false
		append(ids, vs)
		append(spans, MM_Embed_Span{pos = len(ids), n_toks = it.n_toks, embeds = it.embeds})
		for _ in 0 ..< it.n_toks do append(ids, ph)
		append(ids, ve)
	}
	return true
}

// ───────────────────────────── HTTP plumbing ─────────────────────────────

@(private = "file")
CORS :: "Access-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\n"

@(private = "file")
http_send :: proc(sock: net.TCP_Socket, status, ctype, body: string) {
	resp := fmt.tprintf("HTTP/1.1 %s\r\nContent-Type: %s\r\n%sContent-Length: %d\r\nConnection: close\r\n\r\n%s",
		status, ctype, CORS, len(body), body)
	_, _ = net.send_tcp(sock, transmute([]u8)resp)
}

@(private = "file")
http_err :: proc(sock: net.TCP_Socket, code: int, status, msg: string) {
	body := fmt.tprintf(`{{"error":{{"code":%d,"message":"%s","type":"invalid_request_error"}}}}`, code, json_escape(msg))
	http_send(sock, status, "application/json", body)
}

@(private = "file")
read_http_request :: proc(sock: net.TCP_Socket) -> (method, path, body: string, ok: bool) {
	buf: [dynamic]u8
	defer delete(buf)
	tmp: [16384]u8
	hdr_end := -1
	content_len := 0
	for {
		n, err := net.recv_tcp(sock, tmp[:])
		if n <= 0 || err != nil do break
		append(&buf, ..tmp[:n])
		if hdr_end < 0 {
			s := string(buf[:])
			if idx := strings.index(s, "\r\n\r\n"); idx >= 0 {
				hdr_end = idx + 4
				for line in strings.split_lines(s[:idx], context.temp_allocator) {
					lo := strings.to_lower(line, context.temp_allocator)
					if strings.has_prefix(lo, "content-length:") {
						content_len = atoi(strings.trim_space(line[15:]))
					}
				}
			}
		}
		if hdr_end >= 0 && len(buf) >= hdr_end + content_len do break
	}
	if hdr_end < 0 do return
	req_line := strings.split_lines(string(buf[:hdr_end]), context.temp_allocator)[0]
	parts := strings.fields(req_line, context.temp_allocator)
	if len(parts) < 2 do return
	method = strings.clone(parts[0], context.temp_allocator)
	path = strings.clone(parts[1], context.temp_allocator)
	if q := strings.index_byte(path, '?'); q >= 0 do path = path[:q]
	end := min(hdr_end + content_len, len(buf))
	body = strings.clone(string(buf[hdr_end:end]), context.temp_allocator)
	return method, path, body, true
}

// ───────────────────────────── prompt rendering ─────────────────────────────

// Value -> python-literal text (used for LFM pythonic tool calls).
@(private = "file")
py_value :: proc(b: ^strings.Builder, v: json.Value) {
	#partial switch x in v {
	case json.Null, nil: strings.write_string(b, "None")
	case json.Boolean:   strings.write_string(b, bool(x) ? "True" : "False")
	case json.String:    fmt.sbprintf(b, `"%s"`, json_escape(string(x)))
	case json.Array:
		strings.write_byte(b, '[')
		for e, i in x {
			if i > 0 do strings.write_string(b, ", ")
			py_value(b, e)
		}
		strings.write_byte(b, ']')
	case json.Object:
		strings.write_byte(b, '{')
		first := true
		for k, e in x {
			if !first do strings.write_string(b, ", ")
			first = false
			fmt.sbprintf(b, `"%s": `, json_escape(k))
			py_value(b, e)
		}
		strings.write_byte(b, '}')
	case:
		strings.write_string(b, jmarshal(v))
	}
}

// Parse the `arguments` of an assistant tool call (JSON string or object) into a json.Object.
@(private = "file")
call_args :: proc(fn: json.Value) -> json.Object {
	a := jget(fn, "arguments")
	if s, ok := a.(json.String); ok {
		if val, err := json.parse(transmute([]u8)string(s), parse_integers = true, allocator = context.temp_allocator); err == nil {
			if o, is_o := val.(json.Object); is_o do return o
		}
		return nil
	}
	if o, ok := a.(json.Object); ok do return o
	return nil
}

// Deterministic sorted keys for json.Object iteration (preserves KV prefix cache across turns).
@(private = "file")
sorted_keys :: proc(m: json.Object) -> []string {
	keys := make([]string, len(m), context.temp_allocator)
	i := 0
	for k in m {
		keys[i] = k
		i += 1
	}
	slice.sort(keys)
	return keys
}

@(private = "file")
render_tool_call :: proc(b: ^strings.Builder, cfg: ^Serve_Cfg, fn: json.Value) {
	name, _ := jstr(jget(fn, "name"))
	args := call_args(fn)
	#partial switch cfg.style {
	case .LFM:
		fmt.sbprintf(b, "%s[%s(", cfg.tool_start, name)
		first := true
		for k in sorted_keys(args) {
			v := args[k]
			if !first do strings.write_string(b, ", ")
			first = false
			fmt.sbprintf(b, "%s=", k)
			py_value(b, v)
		}
		fmt.sbprintf(b, ")]%s", cfg.tool_end)
	case .Qwen_XML:
		fmt.sbprintf(b, "<tool_call>\n<function=%s>\n", name)
		for k in sorted_keys(args) {
			v := args[k]
			s, is_s := jstr(v)
			fmt.sbprintf(b, "<parameter=%s>\n%s\n</parameter>\n", k, is_s ? s : jmarshal(v))
		}
		strings.write_string(b, "</function>\n</tool_call>")
	case .Hermes, .Atem, .Inkling, .Mistral, .None:
		obj := make(json.Object, allocator = context.temp_allocator)
		obj["name"] = json.String(name)
		obj["arguments"] = args == nil ? json.Object{} : json.Value(args)
		fmt.sbprintf(b, "<tool_call>\n%s\n</tool_call>", jmarshal(obj))
	}
}

@(private = "file")
tools_system_block :: proc(b: ^strings.Builder, cfg: ^Serve_Cfg, tools: json.Array) {
	#partial switch cfg.style {
	case .LFM:
		strings.write_string(b, "List of tools: <|tool_list_start|>[")
		for t, i in tools {
			if i > 0 do strings.write_string(b, ", ")
			fn := jget(t, "function")
			strings.write_string(b, jmarshal(fn == nil ? t : fn))
		}
		strings.write_string(b, "]<|tool_list_end|>")
	case .Qwen_XML:
		if cfg.lfm3 {
			strings.write_string(b, "<tools>")
			for t in tools {
				fn := jget(t, "function")
				fmt.sbprintf(b, "\n%s", jmarshal(fn == nil ? t : fn))
			}
			strings.write_string(b, "\n</tools>")
			return
		}
		strings.write_string(b, "# Tools\n\nYou have access to the following functions:\n\n<tools>")
		for t in tools do fmt.sbprintf(b, "\n%s", jmarshal(t))
		strings.write_string(b, "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n" +
			"<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n" +
			"<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n" +
			"</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n" +
			"- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n" +
			"- Required parameters MUST be specified\n" +
			"- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n" +
			"- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n</IMPORTANT>")
	case .Hermes, .Atem, .Inkling, .Mistral, .None:
		strings.write_string(b, "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n" +
			"You are provided with function signatures within <tools></tools> XML tags:\n<tools>")
		for t in tools do fmt.sbprintf(b, "\n%s", jmarshal(t))
		strings.write_string(b, "\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n" +
			"<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>")
	}
}

@(private = "file")
muse_esc :: proc(s: string) -> string {
	r := s
	if strings.contains(r, "<|") do r, _ = strings.replace_all(r, "<|", "< |", context.temp_allocator)
	return r
}

@(private = "file")
muse_esc_header :: proc(s: string) -> string {
	r := muse_esc(s)
	if strings.contains_any(r, "\r\n") {
		r, _ = strings.replace_all(r, "\r", " ", context.temp_allocator)
		r, _ = strings.replace_all(r, "\n", " ", context.temp_allocator)
	}
	return r
}

@(private = "file")
muse_esc_attr :: proc(s: string) -> string {
	r := muse_esc_header(s)
	if strings.contains_any(r, `&"'<>`) {
		r, _ = strings.replace_all(r, "&", "&amp;", context.temp_allocator)
		r, _ = strings.replace_all(r, `"`, "&quot;", context.temp_allocator)
		r, _ = strings.replace_all(r, "'", "&#39;", context.temp_allocator)
		r, _ = strings.replace_all(r, "<", "&lt;", context.temp_allocator)
		r, _ = strings.replace_all(r, ">", "&gt;", context.temp_allocator)
	}
	return r
}

@(private = "file")
muse_fn_line :: proc(b: ^strings.Builder, name: string, fn: json.Value) {
	desc, _ := jstr(jget(fn, "description"))
	p := jget(fn, "parameters")
	p_json: string
	if po, ok := p.(json.Object); ok {
		if len(po) == 0 {
			p_json = `{"type": "object", "properties": {}, "additionalProperties": false}`
		} else if _, has_ap := po["additionalProperties"]; !has_ap {
			raw := jmarshal(po)
			if len(raw) > 0 && raw[len(raw) - 1] == '}' {
				p_json = fmt.tprintf(`%s, "additionalProperties": false}`, raw[:len(raw) - 1])
			} else {
				p_json = raw
			}
		} else {
			p_json = jmarshal(po)
		}
	} else {
		p_json = `{"type": "object", "properties": {}, "additionalProperties": false}`
	}
	fmt.sbprintf(b, "\n{\"name\": \"%s\", \"description\": \"%s\", \"parameters\": %s}",
		json_escape(muse_esc(name)), json_escape(muse_esc(desc)), muse_esc(p_json))
}

@(private = "file")
muse_lookup_tool_name :: proc(msgs: json.Array, m: json.Value) -> string {
	if name, ok := jstr(jget(m, "name")); ok && name != "" do return name
	tcid, _ := jstr(jget(m, "tool_call_id"))
	if tcid == "" do return ""
	for msg in msgs {
		calls := jarr(jget(msg, "tool_calls"))
		for tc in calls {
			if id, ok := jstr(jget(tc, "id")); ok && id == tcid {
				fn := jget(tc, "function")
				if fn == nil do fn = tc
				if name, ok2 := jstr(jget(fn, "name")); ok2 && name != "" do return name
			}
		}
	}
	return tcid
}

@(private = "file")
render_chat_muse :: proc(cfg: ^Serve_Cfg, msgs: json.Array, tools: json.Array, enable_thinking: bool, reasoning_effort: string) -> string {
	b: strings.Builder
	strings.builder_init(&b, context.temp_allocator)
	strings.write_string(&b, cfg.bos)

	start := 0
	sys := ""
	if len(msgs) > 0 {
		r, _ := jstr(jget(msgs[0], "role"))
		if r == "system" || r == "developer" {
			sys = muse_esc(content_text(jget(msgs[0], "content")))
			start = 1
		}
	}

	strings.write_string(&b, "<|start|>system<|message|>You are an open source large language model trained by Meta Superintelligence Labs\n\nKnowledge cutoff: 2026-02-28.")
	if sys != "" do fmt.sbprintf(&b, "\n\n%s", sys)

	first_tool := ""
	if len(tools) > 0 {
		strings.write_string(&b, "\n\nIn this environment you have access to a set of tools you can use to answer the user's question.\n\n" +
			"You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n" +
			"<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n" +
			"<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n" +
			"</atem:invoke>\n</atem:function_calls>\n\n" +
			"String and scalar parameters should be specified as is, while lists and objects should use JSON format. " +
			"Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n" +
			"Here are the functions available in JSONSchema format:\n" +
			"// Tool metadata\n{\"name\": \"\", \"description\": \"\"}\n// Function schemas")
		for t in tools {
			fn := jget(t, "function")
			if fn == nil do fn = t
			name, _ := jstr(jget(fn, "name"))
			if first_tool == "" && name != "" do first_tool = name
			muse_fn_line(&b, name, fn)
		}
		strings.write_string(&b, "\n\nHere are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own message (one tool call per message) in consecutive messages, as shown below:\n" +
			"(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than `example_tool_name_1.example_function_name_1`)\n\n" +
			"to=example_tool_name_1.example_function_name_1\n\n" +
			"<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n" +
			"<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n" +
			"</atem:invoke>\n</atem:function_calls>\n\n" +
			"to=example_tool_name_2.example_function_name_2\n\n" +
			"<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n" +
			"<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\nthat can span\n\"multiple\" lines\n</atem:parameter>\n" +
			"<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n" +
			"</atem:invoke>\n</atem:function_calls>\n\n" +
			"Tool Use Constraints:\n" +
			"You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.")
	}

	if !strings.contains(strings.to_lower(sys, context.temp_allocator), "reasoning strength:") {
		strength := enable_thinking ? "32" : "8"
		switch strings.to_lower(reasoning_effort, context.temp_allocator) {
		case "low":    strength = "8"
		case "medium": strength = "32"
		case "high":   strength = "256"
		case "xhigh":  strength = "512"
		}
		fmt.sbprintf(&b, "\n\nReasoning strength: %s.", strength)
	}

	strings.write_string(&b, "\n\nUse the appropriate recipient for each message:\n\n" +
		"- \"self\": private reasoning and tool planning.\n" +
		"- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n")
	if len(tools) > 0 {
		strings.write_string(&b, "- \"tool\" or \"[tool name]\": the name of the tool to call.\n")
	}
	strings.write_string(&b, "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n")
	if len(tools) > 0 && first_tool != "" {
		fmt.sbprintf(&b, "# Valid recipients: \"self\", \"commentary\", \"[func_name] (e.g., %s)\", \"user\".<|eot|>", muse_esc_header(first_tool))
	} else {
		strings.write_string(&b, "# Valid recipients: \"self\", \"commentary\", \"user\".<|eot|>")
	}

	for i in start ..< len(msgs) {
		m := msgs[i]
		role, _ := jstr(jget(m, "role"))
		content := muse_esc(content_text(jget(m, "content")))
		next_same := false
		if i + 1 < len(msgs) {
			nr, _ := jstr(jget(msgs[i + 1], "role"))
			next_same = nr == role
		}
		end_tok := next_same ? "<|eom|>" : "<|eot|>"

		switch role {
		case "assistant":
			reasoning, _ := jstr(jget(m, "reasoning_content"))
			if reasoning == "" do reasoning, _ = jstr(jget(m, "reasoning"))
			if reasoning != "" {
				fmt.sbprintf(&b, "<|start|>assistant to=self<|message|>%s<|eom|>", muse_esc(reasoning))
			}
			calls := jarr(jget(m, "tool_calls"))
			if len(calls) > 0 {
				if content != "" {
					fmt.sbprintf(&b, "<|start|>assistant to=commentary<|message|>%s<|eom|>", content)
				}
				for c, ci in calls {
					fn := jget(c, "function")
					if fn == nil do fn = c
					name, _ := jstr(jget(fn, "name"))
					args := call_args(fn)
					fmt.sbprintf(&b, "<|start|>assistant to=%s<|message|><atem:function_calls>\n<atem:invoke name=\"%s\">\n",
						muse_esc_header(name), muse_esc_attr(name))
					for k in sorted_keys(args) {
						v := args[k]
						val_str: string
						#partial switch x in v {
						case json.Boolean: val_str = bool(x) ? "true" : "false"
						case json.Null, nil: val_str = "null"
						case json.String:  val_str = muse_esc(string(x))
						case:              val_str = muse_esc(jmarshal(v))
						}
						fmt.sbprintf(&b, "<atem:parameter name=\"%s\">%s</atem:parameter>\n", muse_esc_attr(k), val_str)
					}
					fmt.sbprintf(&b, "</atem:invoke>\n</atem:function_calls>%s", ci + 1 < len(calls) ? "<|eom|>" : end_tok)
				}
			} else if content != "" || reasoning == "" {
				fmt.sbprintf(&b, "<|start|>assistant to=user<|message|>%s<|eot|>", content)
			}
		case "tool":
			name := muse_lookup_tool_name(msgs, m)
			fmt.sbprintf(&b, "<|start|>tool %s<|message|><tool_output name=\"%s\">\n%s\n</tool_output><|eot|>",
				muse_esc_header(name), muse_esc_attr(name), content)
		case "system", "developer":
			fmt.sbprintf(&b, "<|start|>%s<|message|>%s<|eot|>", role, content)
		case:
			fmt.sbprintf(&b, "<|start|>user<|message|>%s<|eot|>", content)
		}
	}
	strings.write_string(&b, "<|start|>assistant")
	return strings.to_string(b)
}

@(private = "file")
render_chat_inkling :: proc(cfg: ^Serve_Cfg, msgs: json.Array, tools: json.Array, enable_thinking: bool, reasoning_effort: string) -> string {
	b: strings.Builder
	strings.builder_init(&b, context.temp_allocator)

	if len(tools) > 0 {
		specs := make(json.Array, 0, len(tools), context.temp_allocator)
		for t in tools {
			fn := jget(t, "function")
			if fn == nil do fn = t
			spec := make(json.Object, allocator = context.temp_allocator)
			desc, _ := jstr(jget(fn, "description"))
			name, _ := jstr(jget(fn, "name"))
			params := jget(fn, "parameters")
			if params == nil do params = json.Object{}
			ty, _ := jstr(jget(t, "type"))
			if ty == "" do ty = "function"
			spec["description"] = json.String(desc)
			spec["name"] = json.String(name)
			spec["parameters"] = params
			spec["type"] = json.String(ty)
			append(&specs, spec)
		}
		fmt.sbprintf(&b, "<|message_system|>tool_declare<|content_xml|>%s<|end_message|>", jmarshal(specs))
	}

	emit_effort :: proc(b: ^strings.Builder, enable_thinking: bool, reasoning_effort: string) {
		eff := enable_thinking ? "0.7" : "0"
		switch strings.to_lower(strings.trim_space(reasoning_effort), context.temp_allocator) {
		case "none":    eff = "0"
		case "minimal": eff = "0.1"
		case "low":     eff = "0.2"
		case "medium":  eff = "0.7"
		case "high":    eff = "0.9"
		case "max", "xhigh": eff = "0.99"
		}
		fmt.sbprintf(b, "<|message_system|><|content_text|>Thinking effort level: %s<|end_message|>", eff)
	}

	effort_emitted := false
	for m in msgs {
		role, _ := jstr(jget(m, "role"))
		if role == "developer" do role = "system"
		if !effort_emitted && role != "system" {
			emit_effort(&b, enable_thinking, reasoning_effort)
			effort_emitted = true
		}
		content := content_text(jget(m, "content"))
		switch role {
		case "system":
			fmt.sbprintf(&b, "<|message_system|><|content_text|>%s<|end_message|>", content)
		case "user":
			fmt.sbprintf(&b, "<|message_user|><|content_text|>%s<|end_message|>", content)
		case "tool":
			tname := muse_lookup_tool_name(msgs, m)
			fmt.sbprintf(&b, "<|message_tool|>%s<|content_text|>%s<|end_message|>", tname, content)
		case "assistant":
			if r, ok := jstr(jget(m, "reasoning_content")); ok && r != "" {
				fmt.sbprintf(&b, "<|message_model|><|content_thinking|>%s<|end_message|>", r)
			}
			if content != "" {
				fmt.sbprintf(&b, "<|message_model|><|content_text|>%s<|end_message|>", content)
			}
			for tc in jarr(jget(m, "tool_calls")) {
				fn := jget(tc, "function")
				if fn == nil do fn = tc
				name, _ := jstr(jget(fn, "name"))
				args := call_args(fn)
				args_str := args == nil ? "{}" : jmarshal(args)
				fmt.sbprintf(&b, "<|message_model|>%s<|content_invoke_tool_json|>{{\"name\":\"%s\",\"args\":%s}}<|end_message|>",
					name, json_escape(name), args_str)
			}
			strings.write_string(&b, "<|content_model_end_sampling|>")
		}
	}
	if !effort_emitted do emit_effort(&b, enable_thinking, reasoning_effort)
	strings.write_string(&b, "<|message_model|>")
	return strings.to_string(b)
}

@(private = "file")
render_chat_mistral :: proc(cfg: ^Serve_Cfg, msgs: json.Array, tools: json.Array, enable_thinking: bool, reasoning_effort: string) -> string {
	b: strings.Builder
	strings.builder_init(&b, context.temp_allocator)
	strings.write_string(&b, cfg.bos)

	effort := "high"
	switch strings.to_lower(strings.trim_space(reasoning_effort), context.temp_allocator) {
	case "low":  effort = "low"
	case "max", "xhigh": effort = "max"
	}
	if !enable_thinking do effort = "low"

	prelude_done := false
	prelude :: proc(b: ^strings.Builder, cfg: ^Serve_Cfg, tools: json.Array, effort: string) {
		if len(tools) > 0 {
			strings.write_string(b, "[AVAILABLE_TOOLS][")
			for t, i in tools {
				fn := jget(t, "function")
				if fn == nil do fn = t
				name, _ := jstr(jget(fn, "name"))
				desc, _ := jstr(jget(fn, "description"))
				params := jget(fn, "parameters")
				if params == nil do params = json.Object{}
				if i > 0 do strings.write_string(b, ", ")
				fmt.sbprintf(b, `{{"type": "function", "function": {{"name": "%s", "description": "%s", "parameters": %s}}}}`,
					json_escape(name), json_escape(desc), jmarshal(params))
			}
			strings.write_string(b, "][/AVAILABLE_TOOLS]")
		}
		if cfg.model_settings do fmt.sbprintf(b, `[MODEL_SETTINGS]{{"reasoning_effort": "%s"}}[/MODEL_SETTINGS]`, effort)
	}
	for m in msgs {
		role, _ := jstr(jget(m, "role"))
		if role == "developer" do role = "system"
		content := content_text(jget(m, "content"))
		if !prelude_done && role != "system" {
			prelude(&b, cfg, tools, effort)
			prelude_done = true
		}
		switch role {
		case "system":
			fmt.sbprintf(&b, "[SYSTEM_PROMPT]%s[/SYSTEM_PROMPT]", content)
		case "user":
			fmt.sbprintf(&b, "[INST]%s[/INST]", content)
		case "tool":
			fmt.sbprintf(&b, "[TOOL_RESULTS]%s[/TOOL_RESULTS]", content)
		case "assistant":
			if r, ok := jstr(jget(m, "reasoning_content")); ok && r != "" {
				fmt.sbprintf(&b, "[THINK]%s[/THINK]", r)
			}
			if idx := strings.last_index(content, "[/THINK]"); idx >= 0 do content = content[idx + len("[/THINK]"):]
			strings.write_string(&b, content)
			for tc in jarr(jget(m, "tool_calls")) {
				fn := jget(tc, "function")
				if fn == nil do fn = tc
				name, _ := jstr(jget(fn, "name"))
				args := call_args(fn)
				fmt.sbprintf(&b, "[TOOL_CALLS]%s[ARGS]%s", name, args == nil ? "{}" : jmarshal(args))
			}
			strings.write_string(&b, "</s>")
		}
	}
	if !prelude_done do prelude(&b, cfg, tools, effort)
	return strings.to_string(b)
}


DSML :: "｜DSML｜"

@(private = "file")
dsml_param_tag :: proc(b: ^strings.Builder, name: string, v: json.Value) {
	if str, is_s := v.(json.String); is_s {
		fmt.sbprintf(b, `<%sparameter name="%s" string="true">%s</%sparameter>`, DSML, name, string(str), DSML)
	} else {
		fmt.sbprintf(b, `<%sparameter name="%s" string="false">%s</%sparameter>`, DSML, name, jmarshal(v), DSML)
	}
}

// InfiX-V1 chat template (DeepSeek-V4 style): <｜begin▁of▁sentence｜>system<｜User｜>u<｜Assistant｜></think>a<｜end▁of▁sentence｜>...
// Thinking: the generation prompt ends with `<think>` (reasoning, then `</think>`); non-thinking ends with `</think>`.
// Tool results are merged into the preceding user turn as <tool_result>..</tool_result> (ordered by the last tool_calls ids).
@(private = "file")
render_chat_dsml :: proc(cfg: ^Serve_Cfg, msgs: json.Array, tools: json.Array, thinking: bool, reasoning_effort: string) -> string {
	Turn :: struct {
		role:    string, // user | assistant | system | developer
		parts:   [dynamic]string, // user turns: text / tool_result parts in arrival order
		ids:     [dynamic]string, // tool_result ids (parallel to parts; "" for text)
		src:     json.Value,
		is_tool: bool, // user turn created by a tool message (later user text does not merge into it... it does: blocks only)
	}
	turns: [dynamic]Turn
	turns.allocator = context.temp_allocator
	has_tools := len(tools) > 0
	if has_tools {
		r0 := len(msgs) > 0 ? jget(msgs[0], "role") : nil
		if rs, ok := jstr(r0); !ok || rs != "system" do append(&turns, Turn{role = "system", src = nil})
	}
	for m in msgs {
		role, _ := jstr(jget(m, "role"))
		content := content_text(jget(m, "content"))
		switch role {
		case "tool":
			id, _ := jstr(jget(m, "tool_call_id"))
			last := len(turns) - 1
			if last >= 0 && turns[last].role == "user" && len(turns[last].parts) > 0 {
				append(&turns[last].parts, fmt.tprintf("<tool_result>%s</tool_result>", content)); append(&turns[last].ids, id)
			} else {
				t := Turn{role = "user"}
				t.parts.allocator = context.temp_allocator; t.ids.allocator = context.temp_allocator
				append(&t.parts, fmt.tprintf("<tool_result>%s</tool_result>", content)); append(&t.ids, id)
				append(&turns, t)
			}
		case "user":
			last := len(turns) - 1
			if last >= 0 && turns[last].role == "user" && len(turns[last].parts) > 0 {
				append(&turns[last].parts, content); append(&turns[last].ids, "")
			} else {
				t := Turn{role = "user"}
				t.parts.allocator = context.temp_allocator; t.ids.allocator = context.temp_allocator
				append(&t.parts, content); append(&t.ids, "")
				append(&turns, t)
			}
		case:
			append(&turns, Turn{role = role, src = m})
		}
	}
	last_user := -1
	for t, i in turns do if t.role == "user" || t.role == "developer" do last_user = i
	drop := !has_tools

	b: strings.Builder
	strings.builder_init(&b, context.temp_allocator)
	strings.write_string(&b, cfg.bos)
	tools_text := ""
	if has_tools {
		tb: strings.Builder
		strings.builder_init(&tb, context.temp_allocator)
		fmt.sbprintf(&tb, "## Tools\n\nYou have access to a set of tools to help answer the user's question. You can invoke tools by writing a \"<%stool_calls>\" block like the following:\n\n<%stool_calls>\n<%sinvoke name=\"$TOOL_NAME\">\n<%sparameter name=\"$PARAMETER_NAME\" string=\"true|false\">$PARAMETER_VALUE</%sparameter>\n...\n</%sinvoke>\n<%sinvoke name=\"$TOOL_NAME2\">\n...\n</%sinvoke>\n</%stool_calls>\n\nString parameters should be specified as is and set `string=\"true\"`. For all other types (numbers, booleans, arrays, objects), pass the value in JSON format and set `string=\"false\"`.\n\nIf thinking_mode is enabled (triggered by <think>), you MUST output your complete reasoning inside <think>...</think> BEFORE any tool calls or final response.\n\nOtherwise, output directly after </think> with tool calls or final response.\n\n### Available Tool Schemas\n\n",
			DSML, DSML, DSML, DSML, DSML, DSML, DSML, DSML, DSML)
		for t, i in tools {
			fn := jget(t, "function")
			if fn == nil do fn = t
			if i > 0 do strings.write_byte(&tb, '\n')
			strings.write_string(&tb, jmarshal_py(fn))
		}
		strings.write_string(&tb, "\n\nYou MUST strictly follow the above defined tool name and parameter schemas to invoke tool calls.\n")
		tools_text = strings.to_string(tb)
	}
	order: [dynamic]string // tool_call ids of the latest assistant turn (tool_result ordering)
	order.allocator = context.temp_allocator
	for t, i in turns {
		if i == 0 && thinking && strings.to_lower(strings.trim_space(reasoning_effort), context.temp_allocator) == "max" {
			strings.write_string(&b, "Reasoning Effort: Absolute maximum with no shortcuts permitted.\nYou MUST be very thorough in your thinking and comprehensively decompose the problem to resolve the root cause, rigorously stress-testing your logic against all potential paths, edge cases, and adversarial scenarios.\nExplicitly write out your entire deliberation process, documenting every intermediate step, considered alternative, and rejected hypothesis to ensure absolutely no assumption is left unchecked.\n\n")
		}
		switch t.role {
		case "system":
			c := t.src == nil ? "" : content_text(jget(t.src, "content"))
			strings.write_string(&b, c)
			if i == 0 && has_tools {strings.write_string(&b, "\n\n"); strings.write_string(&b, tools_text)}
		case "developer":
			fmt.sbprintf(&b, "<｜User｜>%s", content_text(jget(t.src, "content")))
		case "user":
			idx := make([dynamic]int, context.temp_allocator)
			for _, j in t.parts do append(&idx, j)
			// tool results follow the order of the assistant's tool_calls
			if len(order) > 1 {
				pos :: proc(order: [dynamic]string, id: string) -> int {
					for o, k in order do if o == id do return k
					return 0
				}
				res := make([dynamic]int, context.temp_allocator)
				tool_js := make([dynamic]int, context.temp_allocator)
				for j in idx do if t.ids[j] != "" do append(&tool_js, j)
				// sort tool slots by order position (stable), keep text slots in place
				keys := make([]int, len(tool_js), context.temp_allocator)
				for j, k in tool_js do keys[k] = pos(order, t.ids[j])
				sorted := make([]int, len(tool_js), context.temp_allocator)
				for k in 0 ..< len(sorted) do sorted[k] = k
				for x in 1 ..< len(sorted) { // insertion sort by key (stable)
					y := x
					for y > 0 && keys[sorted[y - 1]] > keys[sorted[y]] {sorted[y - 1], sorted[y] = sorted[y], sorted[y - 1]; y -= 1}
				}
				k := 0
				for j in idx {
					if t.ids[j] != "" {append(&res, tool_js[sorted[k]]); k += 1} else do append(&res, j)
				}
				idx = res
			}
			strings.write_string(&b, "<｜User｜>")
			for j, n in idx {
				if n > 0 do strings.write_string(&b, "\n\n")
				strings.write_string(&b, t.parts[j])
			}
		case "assistant":
			think_txt := ""
			if thinking && (!drop || i > last_user) {
				r, _ := jstr(jget(t.src, "reasoning_content"))
				think_txt = fmt.tprintf("%s</think>", r)
			}
			content := content_text(jget(t.src, "content"))
			strings.write_string(&b, think_txt)
			strings.write_string(&b, content)
			calls := jarr(jget(t.src, "tool_calls"))
			clear(&order)
			if len(calls) > 0 {
				fmt.sbprintf(&b, "\n\n<%stool_calls>\n", DSML)
				for tc, k in calls {
					fn := jget(tc, "function")
					if fn == nil do fn = tc
					name, _ := jstr(jget(fn, "name"))
					cid, _ := jstr(jget(tc, "id"))
					append(&order, cid != "" ? cid : fmt.tprintf("__no_call_id__%d", k))
					if k > 0 do strings.write_byte(&b, '\n')
					fmt.sbprintf(&b, "<%sinvoke name=\"%s\">\n", DSML, name)
					args := call_args(fn)
					first := true
					for key in sorted_keys(args) {
						if !first do strings.write_byte(&b, '\n')
						first = false
						dsml_param_tag(&b, key, args[key])
					}
					fmt.sbprintf(&b, "\n</%sinvoke>", DSML)
				}
				fmt.sbprintf(&b, "\n</%stool_calls>", DSML)
			}
			strings.write_string(&b, "<｜end▁of▁sentence｜>")
		}
		if t.role == "user" || t.role == "developer" {
			nxt := i + 1 < len(turns) ? turns[i + 1].role : ""
			if nxt == "assistant" || nxt == "" {
				if thinking && (!drop || i >= last_user) do strings.write_string(&b, "<｜Assistant｜><think>")
				else do strings.write_string(&b, "<｜Assistant｜></think>")
			}
		}
	}
	return strings.to_string(b)
}

@(private = "file")
render_chat :: proc(tok: ^Tokenizer, cfg: ^Serve_Cfg, msgs: json.Array, tools: json.Array, enable_thinking: bool, reasoning_effort: string = "") -> string {
	use_tools := len(tools) > 0 && cfg.style != .None
	if cfg.inkling do return render_chat_inkling(cfg, msgs, tools, enable_thinking, reasoning_effort)
	if cfg.dsml do return render_chat_dsml(cfg, msgs, tools, enable_thinking, reasoning_effort)
	if cfg.mistral do return render_chat_mistral(cfg, msgs, tools, enable_thinking, reasoning_effort)
	if cfg.muse do return render_chat_muse(cfg, msgs, tools, enable_thinking, reasoning_effort)
	if !cfg.chatml {
		// Non-ChatML templates: plain role/content through the tokenizer's built-in formats.
		flat := make([]ChatMessage, len(msgs), context.temp_allocator)
		for m, i in msgs {
			role, _ := jstr(jget(m, "role"))
			flat[i] = ChatMessage{role = role, content = content_text(jget(m, "content"))}
		}
		return tok_format_chat(tok, flat)
	}

	b: strings.Builder
	strings.builder_init(&b, context.temp_allocator)
	strings.write_string(&b, cfg.bos)

	start := 0
	sys := ""
	if len(msgs) > 0 {
		r, _ := jstr(jget(msgs[0], "role"))
		if r == "system" || r == "developer" {
			sys = content_text(jget(msgs[0], "content"))
			start = 1
		}
	}
	if sys != "" || use_tools {
		strings.write_string(&b, "<|im_start|>system\n")
		strings.write_string(&b, sys)
		if use_tools {
			if sys != "" do strings.write_string(&b, cfg.style == .LFM ? "\n" : "\n\n")
			tools_system_block(&b, cfg, tools)
		}
		strings.write_string(&b, "<|im_end|>\n")
	}

	last_user := -1
	for i in start ..< len(msgs) {
		if r, _ := jstr(jget(msgs[i], "role")); r == "user" do last_user = i
	}
	in_tool_run := false
	for i in start ..< len(msgs) {
		m := msgs[i]
		role, _ := jstr(jget(m, "role"))
		content := content_text(jget(m, "content"))
		if role == "developer" do role = "system"

		if role == "tool" {
			if cfg.lfm3 {
				if strings.contains(content, "<tool_response>") do fmt.sbprintf(&b, "<|im_start|>tool\n%s<|im_end|>\n", content)
				else do fmt.sbprintf(&b, "<|im_start|>tool\n<tool_response>\n%s\n</tool_response><|im_end|>\n", content)
			} else if cfg.style == .LFM {
				fmt.sbprintf(&b, "<|im_start|>tool\n%s<|im_end|>\n", content)
			} else {
				if !in_tool_run do strings.write_string(&b, "<|im_start|>user")
				fmt.sbprintf(&b, "\n<tool_response>\n%s\n</tool_response>", content)
				in_tool_run = true
				next_is_tool := false
				if i + 1 < len(msgs) {
					nr, _ := jstr(jget(msgs[i + 1], "role"))
					next_is_tool = nr == "tool"
				}
				if !next_is_tool {
					strings.write_string(&b, "<|im_end|>\n")
					in_tool_run = false
				}
			}
			continue
		}
		in_tool_run = false

		calls := jarr(jget(m, "tool_calls"))
		if (cfg.lfm3 || cfg.qwen4) && role == "assistant" {
			strings.write_string(&b, "<|im_start|>assistant\n<think>")
			if cfg.qwen4 || i > last_user {
				if r, ok := jstr(jget(m, "reasoning_content")); ok do strings.write_string(&b, r)
			}
			strings.write_string(&b, "</think>")
			if idx := strings.last_index(content, "</think>"); idx >= 0 do content = strings.trim_space(content[idx + len("</think>"):])
			strings.write_string(&b, content)
			for c, ci in calls {
				if ci > 0 && cfg.lfm3 do strings.write_string(&b, "\n\n")
				fn := jget(c, "function")
				render_tool_call(&b, cfg, fn == nil ? c : fn)
			}
			strings.write_string(&b, "<|im_end|>\n")
			continue
		}
		if role == "assistant" && len(calls) > 0 {
			strings.write_string(&b, "<|im_start|>assistant\n")
			if content != "" {
				strings.write_string(&b, content)
				strings.write_string(&b, cfg.style == .LFM ? "" : "\n")
			}
			for c, ci in calls {
				if ci > 0 && cfg.style != .LFM do strings.write_string(&b, "\n")
				fn := jget(c, "function")
				render_tool_call(&b, cfg, fn == nil ? c : fn)
			}
			strings.write_string(&b, "<|im_end|>\n")
			continue
		}
		fmt.sbprintf(&b, "<|im_start|>%s\n%s<|im_end|>\n", role, content)
	}
	strings.write_string(&b, "<|im_start|>assistant\n")
	strings.write_string(&b, enable_thinking ? cfg.think_open : cfg.think_closed)
	return strings.to_string(b)
}

// ───────────────────────────── tool-call parsing ─────────────────────────────

@(private = "file")
Tool_Call :: struct {
	name: string,
	args: string, // JSON object text
}

// Minimal Python-literal -> JSON converter for LFM `[fn(a=1, b="x")]` output.
@(private = "file")
Py :: struct {
	s: string,
	i: int,
}

@(private = "file")
py_ws :: proc(p: ^Py) {
	for p.i < len(p.s) && (p.s[p.i] == ' ' || p.s[p.i] == '\n' || p.s[p.i] == '\t' || p.s[p.i] == '\r') do p.i += 1
}

@(private = "file")
is_ident :: proc(c: u8) -> bool {
	return c == '_' || c == '.' || c == '-' || (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z')
}

@(private = "file")
py_ident :: proc(p: ^Py) -> string {
	st := p.i
	for p.i < len(p.s) && is_ident(p.s[p.i]) do p.i += 1
	return p.s[st:p.i]
}

@(private = "file")
py_string :: proc(p: ^Py, b: ^strings.Builder) -> bool {
	q := p.s[p.i]
	p.i += 1
	raw: strings.Builder
	strings.builder_init(&raw, context.temp_allocator)
	for p.i < len(p.s) && p.s[p.i] != q {
		c := p.s[p.i]
		if c == '\\' && p.i + 1 < len(p.s) {
			p.i += 1
			switch p.s[p.i] {
			case 'n': strings.write_byte(&raw, '\n')
			case 't': strings.write_byte(&raw, '\t')
			case 'r': strings.write_byte(&raw, '\r')
			case: strings.write_byte(&raw, p.s[p.i])
			}
		} else do strings.write_byte(&raw, c)
		p.i += 1
	}
	if p.i >= len(p.s) do return false
	p.i += 1
	fmt.sbprintf(b, `"%s"`, json_escape(strings.to_string(raw)))
	return true
}

@(private = "file")
py_value_parse :: proc(p: ^Py, b: ^strings.Builder) -> bool {
	py_ws(p)
	if p.i >= len(p.s) do return false
	c := p.s[p.i]
	switch {
	case c == '"' || c == '\'':
		return py_string(p, b)
	case c == '[' || c == '(':
		close: u8 = c == '[' ? ']' : ')'
		p.i += 1
		strings.write_byte(b, '[')
		first := true
		for {
			py_ws(p)
			if p.i >= len(p.s) do return false
			if p.s[p.i] == close {p.i += 1; break}
			if !first {
				if p.s[p.i] != ',' do return false
				p.i += 1
				py_ws(p)
				if p.i < len(p.s) && p.s[p.i] == close {p.i += 1; break}
				strings.write_byte(b, ',')
			}
			first = false
			if !py_value_parse(p, b) do return false
		}
		strings.write_byte(b, ']')
		return true
	case c == '{':
		p.i += 1
		strings.write_byte(b, '{')
		first := true
		for {
			py_ws(p)
			if p.i >= len(p.s) do return false
			if p.s[p.i] == '}' {p.i += 1; break}
			if !first {
				if p.s[p.i] != ',' do return false
				p.i += 1
				py_ws(p)
				if p.i < len(p.s) && p.s[p.i] == '}' {p.i += 1; break}
				strings.write_byte(b, ',')
			}
			first = false
			kb: strings.Builder
			strings.builder_init(&kb, context.temp_allocator)
			if p.s[p.i] == '"' || p.s[p.i] == '\'' {
				if !py_string(p, &kb) do return false
			} else {
				fmt.sbprintf(&kb, `"%s"`, json_escape(py_ident(p)))
			}
			py_ws(p)
			if p.i >= len(p.s) || p.s[p.i] != ':' do return false
			p.i += 1
			strings.write_string(b, strings.to_string(kb))
			strings.write_byte(b, ':')
			if !py_value_parse(p, b) do return false
		}
		strings.write_byte(b, '}')
		return true
	}
	id := py_ident(p)
	if id == "" do return false
	switch id {
	case "True", "true":  strings.write_string(b, "true")
	case "False", "false": strings.write_string(b, "false")
	case "None", "null":  strings.write_string(b, "null")
	case:
		if (id[0] >= '0' && id[0] <= '9') || id[0] == '-' do strings.write_string(b, id)
		else do fmt.sbprintf(b, `"%s"`, json_escape(id))
	}
	return true
}

@(private = "file")
parse_lfm_calls :: proc(text: string, out: ^[dynamic]Tool_Call) -> bool {
	t := strings.trim_space(text)
	// JSON flavour: [{"name":..,"arguments":{..}}]
	if strings.has_prefix(t, "[{") || strings.has_prefix(t, "{") {
		if val, err := json.parse(transmute([]u8)t, parse_integers = true, allocator = context.temp_allocator); err == nil {
			items: json.Array
			items.allocator = context.temp_allocator
			if a, ok := val.(json.Array); ok do items = a
			else do append(&items, val)
			n0 := len(out)
			for it in items {
				if name, ok := jstr(jget(it, "name")); ok {
					append(out, Tool_Call{name = name, args = args_json(jget(it, "arguments"))})
				}
			}
			return len(out) > n0
		}
	}
	p := Py{s = t}
	py_ws(&p)
	if p.i >= len(p.s) || p.s[p.i] != '[' do return false
	p.i += 1
	n0 := len(out)
	for {
		py_ws(&p)
		if p.i >= len(p.s) || p.s[p.i] == ']' do break
		if p.s[p.i] == ',' {p.i += 1; continue}
		name := py_ident(&p)
		py_ws(&p)
		if name == "" || p.i >= len(p.s) || p.s[p.i] != '(' do return len(out) > n0
		p.i += 1
		ab: strings.Builder
		strings.builder_init(&ab, context.temp_allocator)
		strings.write_byte(&ab, '{')
		first := true
		for {
			py_ws(&p)
			if p.i >= len(p.s) do return len(out) > n0
			if p.s[p.i] == ')' {p.i += 1; break}
			if p.s[p.i] == ',' {p.i += 1; continue}
			key := py_ident(&p)
			py_ws(&p)
			if key == "" || p.i >= len(p.s) || p.s[p.i] != '=' do return len(out) > n0
			p.i += 1
			if !first do strings.write_byte(&ab, ',')
			first = false
			fmt.sbprintf(&ab, `"%s":`, json_escape(key))
			if !py_value_parse(&p, &ab) do return len(out) > n0
		}
		strings.write_byte(&ab, '}')
		append(out, Tool_Call{name = name, args = strings.to_string(ab)})
	}
	return len(out) > n0
}

@(private = "file")
args_json :: proc(v: json.Value) -> string {
	if s, ok := v.(json.String); ok do return string(s)
	if v == nil do return "{}"
	return jmarshal(v)
}

@(private = "file")
param_type :: proc(tools: json.Array, fn, key: string) -> string {
	for t in tools {
		f := jget(t, "function")
		if f == nil do f = t
		if n, _ := jstr(jget(f, "name")); n == fn {
			ty, _ := jstr(jget(jget(jget(f, "parameters"), "properties"), key))
			if ty == "" do ty, _ = jstr(jget(jget(jget(jget(f, "parameters"), "properties"), key), "type"))
			return ty
		}
	}
	return ""
}

@(private = "file")
parse_xml_call :: proc(text: string, tools: json.Array, out: ^[dynamic]Tool_Call) -> bool {
	fi := strings.index(text, "<function=")
	if fi < 0 do return false
	rest := text[fi + len("<function="):]
	gt := strings.index_byte(rest, '>')
	if gt < 0 do return false
	name := strings.trim_space(rest[:gt])
	rest = rest[gt + 1:]
	if e := strings.index(rest, "</function>"); e >= 0 do rest = rest[:e]
	ab: strings.Builder
	strings.builder_init(&ab, context.temp_allocator)
	strings.write_byte(&ab, '{')
	first := true
	for {
		pi := strings.index(rest, "<parameter=")
		if pi < 0 do break
		rest = rest[pi + len("<parameter="):]
		pg := strings.index_byte(rest, '>')
		if pg < 0 do break
		key := strings.trim_space(rest[:pg])
		rest = rest[pg + 1:]
		val := rest
		if pe := strings.index(rest, "</parameter>"); pe >= 0 {
			val = rest[:pe]
			rest = rest[pe + len("</parameter>"):]
		} else do rest = ""
		if strings.has_prefix(val, "\n") do val = val[1:]
		if strings.has_suffix(val, "\n") do val = val[:len(val) - 1]
		if !first do strings.write_byte(&ab, ',')
		first = false
		fmt.sbprintf(&ab, `"%s":`, json_escape(key))
		ty := param_type(tools, name, key)
		as_string := ty == "string"
		if !as_string {
			if pv, err := json.parse(transmute([]u8)val, parse_integers = true, allocator = context.temp_allocator); err == nil && (ty != "" || !is_json_string(pv)) {
				strings.write_string(&ab, jmarshal(pv))
				continue
			}
		}
		fmt.sbprintf(&ab, `"%s"`, json_escape(val))
	}
	strings.write_byte(&ab, '}')
	append(out, Tool_Call{name = name, args = strings.to_string(ab)})
	return true
}

// <atem:invoke name="f"><atem:parameter name="k">v</atem:parameter></atem:invoke>
// Also accepts missing <atem:invoke> when `fallback_name` (from `to=<tool>` header) is set.
@(private = "file")
parse_atem_params :: proc(body, name: string, tools: json.Array, out: ^[dynamic]Tool_Call) {
	ab: strings.Builder
	strings.builder_init(&ab, context.temp_allocator)
	strings.write_byte(&ab, '{')
	first := true
	rest := body
	for {
		pi := strings.index(rest, "<atem:parameter")
		if pi < 0 do break
		rest = rest[pi + len("<atem:parameter"):]
		ni := strings.index(rest, "name=")
		if ni < 0 do break
		rest = rest[ni + len("name="):]
		if len(rest) == 0 do break
		q := rest[0]
		if q != '"' && q != '\'' do break
		rest = rest[1:]
		kq := strings.index_byte(rest, q)
		if kq < 0 do break
		key := rest[:kq]
		rest = rest[kq + 1:]
		gt := strings.index_byte(rest, '>')
		if gt < 0 do break
		rest = rest[gt + 1:]
		val := rest
		if pe := strings.index(rest, "</atem:parameter>"); pe >= 0 {
			val = rest[:pe]
			rest = rest[pe + len("</atem:parameter>"):]
		} else do rest = ""
		if !first do strings.write_byte(&ab, ',')
		first = false
		fmt.sbprintf(&ab, `"%s":`, json_escape(key))
		if param_type(tools, name, key) != "string" {
			if pv, err := json.parse(transmute([]u8)val, parse_integers = true, allocator = context.temp_allocator); err == nil && !is_json_string(pv) {
				strings.write_string(&ab, jmarshal(pv))
				continue
			}
		}
		fmt.sbprintf(&ab, `"%s"`, json_escape(val))
	}
	strings.write_byte(&ab, '}')
	append(out, Tool_Call{name = name, args = strings.to_string(ab)})
}

@(private = "file")
parse_atem_call :: proc(text, fallback_name: string, tools: json.Array, out: ^[dynamic]Tool_Call) -> bool {
	n0 := len(out)
	rem := text
	for {
		fi := strings.index(rem, "<atem:invoke")
		if fi < 0 do break
		rem = rem[fi + len("<atem:invoke"):]
		ni := strings.index(rem, "name=")
		if ni < 0 do break
		rem = rem[ni + len("name="):]
		if len(rem) == 0 do break
		q := rem[0]
		if q != '"' && q != '\'' do break
		rem = rem[1:]
		eq := strings.index_byte(rem, q)
		if eq < 0 do break
		name := rem[:eq]
		rem = rem[eq + 1:]
		gt := strings.index_byte(rem, '>')
		if gt < 0 do break
		rem = rem[gt + 1:]
		body := rem
		if e := strings.index(rem, "</atem:invoke>"); e >= 0 {
			body = rem[:e]
			rem = rem[e + len("</atem:invoke>"):]
		} else do rem = ""
		if name == "" do name = fallback_name
		if name != "" do parse_atem_params(body, name, tools, out)
	}
	if len(out) > n0 do return true
	// Fallback: model omitted <atem:invoke> when `to=<tool>` was already in the header.
	if fallback_name != "" && (strings.contains(text, "<atem:parameter") || strings.contains(text, "</atem:invoke>")) {
		body := text
		if e := strings.index(body, "</atem:invoke>"); e >= 0 do body = body[:e]
		parse_atem_params(body, fallback_name, tools, out)
		return len(out) > n0
	}
	return false
}

@(private = "file")
is_json_string :: proc(v: json.Value) -> bool {
	_, ok := v.(json.String)
	return ok
}

@(private = "file")
Tool_Block :: struct {
	text:      string,
	recipient: string,
}

@(private = "file")
parse_inkling_call :: proc(blk: Tool_Block, out: ^[dynamic]Tool_Call) -> bool {
	val, err := json.parse(transmute([]u8)strings.trim_space(blk.text), parse_integers = true, allocator = context.temp_allocator)
	if err != nil do return false
	name, _ := jstr(jget(val, "name"))
	if name == "" do name = strings.trim_space(blk.recipient)
	if name == "" do return false
	args := jget(val, "args")
	if args == nil do args = jget(val, "arguments")
	append(out, Tool_Call{name = name, args = args_json(args)})
	return true
}

// `name[ARGS]{json}` (one call, text between [TOOL_CALLS] and the next marker / EOS).
@(private = "file")
parse_mistral_call :: proc(text: string, out: ^[dynamic]Tool_Call) -> bool {
	t := strings.trim_space(text)
	if i := strings.index(t, "[ARGS]"); i >= 0 {
		name := strings.trim_space(t[:i])
		if name == "" do return false
		raw := strings.trim_space(t[i + len("[ARGS]"):])
		args := "{}"
		if raw != "" {
			val, err := json.parse(transmute([]u8)raw, parse_integers = true, allocator = context.temp_allocator)
			args = err == nil ? jmarshal(val) : raw
		}
		append(out, Tool_Call{name = name, args = args})
		return true
	}
	// Older Mistral form: [TOOL_CALLS][{"name":..,"arguments":{..}}, ...]
	val, err := json.parse(transmute([]u8)t, parse_integers = true, allocator = context.temp_allocator)
	if err != nil do return false
	n0 := len(out)
	items, is_arr := val.(json.Array)
	if !is_arr {
		items = make(json.Array, 0, 1, context.temp_allocator)
		append(&items, val)
	}
	for it in items {
		name, ok := jstr(jget(it, "name"))
		if !ok do continue
		append(out, Tool_Call{name = name, args = args_json(jget(it, "arguments"))})
	}
	return len(out) > n0
}


// <｜DSML｜tool_calls> body: <｜DSML｜invoke name="n"><｜DSML｜parameter name="k" string="true|false">v</｜DSML｜parameter>...</｜DSML｜invoke>
@(private = "file")
parse_dsml_call :: proc(text: string, out: ^[dynamic]Tool_Call) -> bool {
	n0 := len(out)
	inv_open := fmt.tprintf("<%sinvoke", DSML)
	inv_close := fmt.tprintf("</%sinvoke>", DSML)
	par_open := fmt.tprintf("<%sparameter", DSML)
	par_close := fmt.tprintf("</%sparameter>", DSML)
	attr :: proc(s: string, key: string) -> (val: string, rest: string, ok: bool) {
		i := strings.index(s, key)
		if i < 0 do return
		r := s[i + len(key):]
		if len(r) == 0 || (r[0] != '"' && r[0] != '\'') do return
		q := r[0]
		r = r[1:]
		e := strings.index_byte(r, q)
		if e < 0 do return
		return r[:e], r[e + 1:], true
	}
	rem := text
	for {
		fi := strings.index(rem, inv_open)
		if fi < 0 do break
		rem = rem[fi + len(inv_open):]
		name, r2, nok := attr(rem, "name=")
		if !nok do break
		rem = r2
		gt := strings.index_byte(rem, '>')
		if gt < 0 do break
		rem = rem[gt + 1:]
		body := rem
		if e := strings.index(rem, inv_close); e >= 0 {
			body = rem[:e]
			rem = rem[e + len(inv_close):]
		} else do rem = ""
		ab: strings.Builder
		strings.builder_init(&ab, context.temp_allocator)
		strings.write_byte(&ab, '{')
		first := true
		pb := body
		for {
			pi := strings.index(pb, par_open)
			if pi < 0 do break
			pb = pb[pi + len(par_open):]
			key, p2, kok := attr(pb, "name=")
			if !kok do break
			pb = p2
			gt2 := strings.index_byte(pb, '>')
			if gt2 < 0 do break
			is_str := !strings.contains(pb[:gt2], `string="false"`) && !strings.contains(pb[:gt2], `string='false'`)
			pb = pb[gt2 + 1:]
			val := pb
			if pe := strings.index(pb, par_close); pe >= 0 {
				val = pb[:pe]
				pb = pb[pe + len(par_close):]
			} else do pb = ""
			if !first do strings.write_byte(&ab, ',')
			first = false
			fmt.sbprintf(&ab, `"%s":`, json_escape(key))
			if !is_str {
				if pv, err := json.parse(transmute([]u8)strings.trim_space(val), parse_integers = true, allocator = context.temp_allocator); err == nil {
					strings.write_string(&ab, jmarshal(pv))
					continue
				}
			}
			fmt.sbprintf(&ab, `"%s"`, json_escape(val))
		}
		strings.write_byte(&ab, '}')
		if name != "" do append(out, Tool_Call{name = name, args = strings.to_string(ab)})
	}
	return len(out) > n0
}

@(private = "file")
parse_tool_block :: proc(cfg: ^Serve_Cfg, blk: Tool_Block, tools: json.Array, out: ^[dynamic]Tool_Call) -> bool {
	if cfg.inkling do return parse_inkling_call(blk, out)
	if cfg.mistral do return parse_mistral_call(blk.text, out)
	if cfg.dsml do return parse_dsml_call(blk.text, out)
	if cfg.muse do return parse_atem_call(blk.text, blk.recipient, tools, out)
	text := blk.text
	switch cfg.style {
	case .LFM: return parse_lfm_calls(text, out)
	case .Atem: return parse_atem_call(text, blk.recipient, tools, out)
	case .Inkling: return parse_inkling_call(blk, out)
	case .Mistral: return parse_mistral_call(text, out)
	case .DSML: return parse_dsml_call(text, out)
	case .Qwen_XML:
		if parse_xml_call(text, tools, out) do return true
		fallthrough
	case .Hermes, .None:
		if strings.contains(text, "<function=") do return parse_xml_call(text, tools, out)
		val, err := json.parse(transmute([]u8)strings.trim_space(text), parse_integers = true, allocator = context.temp_allocator)
		if err != nil do return false
		name, ok := jstr(jget(val, "name"))
		if !ok do return false
		append(out, Tool_Call{name = name, args = args_json(jget(val, "arguments"))})
		return true
	}
	return false
}

// ───────────────────────────── generation ─────────────────────────────

@(private = "file")
Mode :: enum {Content, Reasoning, Tool, Header}

@(private = "file")
Splitter :: struct {
	cfg:         ^Serve_Cfg,
	format:      Out_Format,
	raw:         bool, // completion endpoints: no think/tool processing
	tools_on:    bool,
	stream:      bool,
	dead:        bool,
	stopped:     bool,
	mode:        Mode,
	pend:        string,
	stops:       []string,
	content:        strings.Builder,
	reasoning:      strings.Builder,
	tool_recipient: string,
	tool_blocks:    [dynamic]Tool_Block,
	client:         net.TCP_Socket,
	id:          string,
	created:     i64,
}

@(private = "file")
sse :: proc(sp: ^Splitter, body: string) {
	if sp.dead do return
	chunk := fmt.tprintf("data: %s\n\n", body)
	if _, err := net.send_tcp(sp.client, transmute([]u8)chunk); err != nil do sp.dead = true
}

@(private = "file")
emit :: proc(sp: ^Splitter, kind: Mode, text: string) {
	if text == "" do return
	if kind == .Reasoning do strings.write_string(&sp.reasoning, text)
	else do strings.write_string(&sp.content, text)
	if !sp.stream do return
	esc := json_escape(text)
	switch sp.format {
	case .Chat:
		field := kind == .Reasoning ? "reasoning_content" : "content"
		sse(sp, fmt.tprintf(`{{"id":"%s","object":"chat.completion.chunk","created":%d,"model":"%s","choices":[{{"index":0,"delta":{{"%s":"%s"}},"finish_reason":null}}]}}`,
			sp.id, sp.created, json_escape(sp.cfg.model_name), field, esc))
	case .Completion:
		sse(sp, fmt.tprintf(`{{"id":"%s","object":"text_completion","created":%d,"model":"%s","choices":[{{"index":0,"text":"%s","finish_reason":null}}]}}`,
			sp.id, sp.created, json_escape(sp.cfg.model_name), esc))
	case .Native:
		sse(sp, fmt.tprintf(`{{"content":"%s","stop":false}}`, esc))
	}
}

// Number of bytes at the end of `s` that form an incomplete UTF-8 sequence.
@(private = "file")
utf8_tail_incomplete :: proc(s: string) -> int {
	for k in 1 ..= min(3, len(s)) {
		c := s[len(s) - k]
		if c & 0xC0 == 0x80 do continue
		if c >= 0xC0 {
			need := c >= 0xF0 ? 4 : (c >= 0xE0 ? 3 : 2)
			if need > k do return k
		}
		break
	}
	return 0
}

// Length of the longest suffix of `s` that is a proper prefix of one of `pats`.
@(private = "file")
partial_suffix :: proc(s: string, pats: []string) -> int {
	best := 0
	for p in pats {
		for k := min(len(p) - 1, len(s)); k > best; k -= 1 {
			if strings.has_suffix(s, p[:k]) {best = k; break}
		}
	}
	return best
}

// Drain `sp.pend`: split it into content / reasoning / tool-call text at the markers.
// Without `final`, a tail that could be the start of a marker or stop string is held back.
@(private = "file")
process :: proc(sp: ^Splitter, final: bool) {
	cfg := sp.cfg
	for sp.pend != "" && !sp.stopped {
		if cfg.inkling && !sp.raw {
			if sp.mode == .Header {
				hp := [4]string{"<|content_thinking|>", "<|content_text|>", "<|content_invoke_tool_json|>", "<|content_model_end_sampling|>"}
				best, which := -1, -1
				for k in 0 ..< 4 {
					if i := strings.index(sp.pend, hp[k]); i >= 0 && (best < 0 || i < best) {best = i; which = k}
				}
				if best < 0 {
					if final do sp.pend = ""
					return
				}
				hdr := sp.pend[:best]
				sp.pend = sp.pend[best + len(hp[which]):]
				sp.tool_recipient = ""
				switch which {
				case 0: sp.mode = .Reasoning
				case 1: sp.mode = .Content
				case 2:
					r := hdr
					if mi := strings.last_index(r, "<|message_model|>"); mi >= 0 {
						r = r[mi + len("<|message_model|>"):]
					}
					sp.tool_recipient = strings.trim_space(r)
					sp.mode = sp.tools_on ? .Tool : .Content
				case 3: sp.stopped = true
				}
				continue
			}
			mp := [2]string{"<|end_message|>", "<|content_model_end_sampling|>"}
			best, which := -1, -1
			for k in 0 ..< 2 {
				if i := strings.index(sp.pend, mp[k]); i >= 0 && (best < 0 || i < best) {best = i; which = k}
			}
			if best >= 0 {
				if sp.mode == .Tool do append(&sp.tool_blocks, Tool_Block{text = sp.pend[:best], recipient = sp.tool_recipient})
				else do emit(sp, sp.mode, sp.pend[:best])
				sp.pend = sp.pend[best + len(mp[which]):]
				if which == 0 do sp.mode = .Header
				else do sp.stopped = true
				continue
			}
			cut := len(sp.pend)
			if !final {
				cut -= partial_suffix(sp.pend, mp[:])
				cut -= utf8_tail_incomplete(sp.pend[:cut])
			}
			if cut <= 0 do return
			if sp.mode == .Tool {
				if final {
					append(&sp.tool_blocks, Tool_Block{text = sp.pend, recipient = sp.tool_recipient})
					sp.pend = ""
				}
				return
			}
			emit(sp, sp.mode, sp.pend[:cut])
			sp.pend = sp.pend[cut:]
			continue
		}
		if cfg.muse && !sp.raw {
			if sp.mode == .Header {
				i := strings.index(sp.pend, "<|message|>")
				if i < 0 {
					if final do sp.pend = ""
					return
				}
				hdr := sp.pend[:i]
				sp.pend = sp.pend[i + len("<|message|>"):]
				sp.tool_recipient = ""
				recipient := ""
				if ti := strings.index(hdr, "to="); ti >= 0 {
					r := strings.trim_space(hdr[ti + 3:])
					if ws := strings.index_any(r, " \t\r\n"); ws >= 0 do r = r[:ws]
					recipient = r
				}
				switch {
				case recipient == "self":
					sp.mode = .Reasoning
				case recipient == "user", recipient == "commentary":
					sp.mode = .Content
				case sp.tools_on && recipient != "":
					sp.mode = .Tool
					sp.tool_recipient = recipient
				case:
					sp.mode = .Content
				}
				continue
			}
			mp: [5]string
			n_mp := 2
			mp[0] = "<|eom|>"
			mp[1] = "<|eot|>"
			if sp.mode == .Content && sp.tools_on {
				mp[2] = "<atem:function_calls>"
				mp[3] = "<atem:invoke"
				mp[4] = "<atem:parameter"
				n_mp = 5
			}
			best, which := -1, -1
			for k in 0 ..< n_mp {
				if i := strings.index(sp.pend, mp[k]); i >= 0 && (best < 0 || i < best) {best = i; which = k}
			}
			if best >= 0 {
				if which >= 2 {
					emit(sp, sp.mode, sp.pend[:best])
					sp.pend = sp.pend[best:]
					sp.mode = .Tool
					sp.tool_recipient = ""
					continue
				}
				if sp.mode == .Tool do append(&sp.tool_blocks, Tool_Block{text = sp.pend[:best], recipient = sp.tool_recipient})
				else do emit(sp, sp.mode, sp.pend[:best])
				sp.pend = sp.pend[best + len(mp[which]):]
				if which == 0 do sp.mode = .Header
				else do sp.stopped = true
				continue
			}
			cut := len(sp.pend)
			if !final {
				cut -= partial_suffix(sp.pend, mp[:n_mp])
				cut -= utf8_tail_incomplete(sp.pend[:cut])
			}
			if cut <= 0 do return
			if sp.mode == .Tool {
				// Hold tool text until its terminator; flush at end of generation.
				if final {
					append(&sp.tool_blocks, Tool_Block{text = sp.pend, recipient = sp.tool_recipient})
					sp.pend = ""
				}
				return
			}
			emit(sp, sp.mode, sp.pend[:cut])
			sp.pend = sp.pend[cut:]
			continue
		}
		if sp.mode == .Tool && cfg.mistral {
			// Calls are not closed: each runs to the next [TOOL_CALLS] or to EOS (</s>).
			if i := strings.index(sp.pend, cfg.tool_start); i >= 0 {
				append(&sp.tool_blocks, Tool_Block{text = sp.pend[:i]})
				sp.pend = sp.pend[i + len(cfg.tool_start):]
				continue
			}
			if final {
				append(&sp.tool_blocks, Tool_Block{text = sp.pend})
				sp.pend = ""
			}
			return
		}
		if sp.mode == .Tool {
			if i := strings.index(sp.pend, cfg.tool_end); i >= 0 {
				append(&sp.tool_blocks, Tool_Block{text = sp.pend[:i]})
				sp.pend = sp.pend[i + len(cfg.tool_end):]
				sp.mode = .Content
				continue
			}
			if final {
				append(&sp.tool_blocks, Tool_Block{text = sp.pend})
				sp.pend = ""
			}
			return
		}
		// Content / Reasoning: find the earliest marker.
		think_open, think_close := cfg.mistral ? "[THINK]" : "<think>", cfg.mistral ? "[/THINK]" : "</think>"
		pats: [8]string
		n := 0
		if !sp.raw && cfg.has_think {
			pats[n] = sp.mode == .Reasoning ? think_close : think_open; n += 1
			if sp.mode == .Content {pats[n] = think_close; n += 1}
		}
		if sp.tools_on && sp.mode == .Content {pats[n] = cfg.tool_start; n += 1}
		nm := n
		if sp.mode == .Content do for s in sp.stops {
			if n < len(pats) {pats[n] = s; n += 1}
		}
		best, which := -1, -1
		for k in 0 ..< n {
			if i := strings.index(sp.pend, pats[k]); i >= 0 && (best < 0 || i < best) {best = i; which = k}
		}
		if best >= 0 {
			emit(sp, sp.mode, sp.pend[:best])
			m := pats[which]
			sp.pend = sp.pend[best + len(m):]
			switch {
			case which >= nm:      sp.stopped = true
			case m == think_open:  sp.mode = .Reasoning
			case m == think_close: sp.mode = .Content
			case:                  sp.mode = .Tool
			}
			continue
		}
		cut := len(sp.pend)
		if !final {
			cut -= partial_suffix(sp.pend, pats[:n])
			cut -= utf8_tail_incomplete(sp.pend[:cut])
		}
		if cut <= 0 do return
		emit(sp, sp.mode, sp.pend[:cut])
		sp.pend = sp.pend[cut:]
	}
}

@(private = "file")
on_piece :: proc(sp: ^Splitter, piece: string) {
	sp.pend = strings.concatenate({sp.pend, piece}, context.temp_allocator)
	process(sp, false)
}

@(private = "file")
sampler: Sampler_State // single-slot server: one request at a time

@(private = "file")
Gen_Req :: struct {
	format:        Out_Format,
	max_tok:       int,
	stops:         []string,
	stream:        bool,
	include_usage: bool,
	tools:         json.Array,
	start_think:   bool,
	sampling:      Sampling_Params,
}

// Non-blocking peer-close probe: MSG_PEEK | MSG_DONTWAIT recv of 1 byte. n == 0 means the peer closed (CLOSE-WAIT);
// n < 0 with an errno other than EAGAIN/EWOULDBLOCK/EINTR means the socket is dead (reset etc.).
// Odin's posix.Msg_Flag_Bits has no DONTWAIT, so the Linux value 0x40 goes in by transmute.
@(private = "file")
MSG_DONTWAIT_LINUX :: c.int(0x40)

@(private = "file")
client_disconnected :: proc(sock: net.TCP_Socket) -> bool {
	buf: [256]u8
	peek := transmute(posix.Msg_Flags)(c.int(posix.MSG_PEEK) | MSG_DONTWAIT_LINUX)
	n := posix.recv(posix.FD(sock), &buf[0], 1, peek)
	if n == 0 do return true
	if n < 0 {
		e := posix.errno()
		return !(e == .EAGAIN || e == .EWOULDBLOCK || e == .EINTR)
	}
	// n > 0: stray unread bytes (e.g. a trailing CRLF after the body) sit ahead of a possible FIN and hide it from PEEK.
	// The request is already parsed and the server uses Connection: close, so discard them to expose the EOF.
	drain := transmute(posix.Msg_Flags)MSG_DONTWAIT_LINUX
	for _ in 0 ..< 64 {
		m := posix.recv(posix.FD(sock), &buf[0], len(buf), drain)
		if m == 0 do return true
		if m < 0 {
			e := posix.errno()
			return !(e == .EAGAIN || e == .EWOULDBLOCK || e == .EINTR)
		}
	}
	return false
}

@(private = "file")
PREFILL_CHUNK :: 512
@(private = "file")
KEEPALIVE_SECS :: 2.0

// Prefill `toks` (non-multimodal) in PREFILL_CHUNK pieces. Before each chunk it probes the client; after each chunk it
// appends the finished chunk to prefix_cache (so a retry gets a prefix hit) and, when streaming, sends an SSE comment
// keepalive if >= KEEPALIVE_SECS passed since the last write. Returns ok=false when the client is gone.
@(private = "file")
prefill_chunked :: proc(client: net.TCP_Socket, tok: ^Tokenizer, be: ServeBackend, rq: Gen_Req, toks: []i32, use_logits: bool,
                        last_write: ^time.Tick, pick: proc(tok: ^Tokenizer, logits: []f32, p: Sampling_Params) -> i32) -> (next_id: i32, ok: bool) {
	i := 0
	for i < len(toks) {
		if len(toks) > PREFILL_CHUNK && client_disconnected(client) {
			fmt.eprintfln("serve: client disconnected during prefill (%d/%d tokens done), aborting", i, len(toks))
			return 0, false
		}
		n := min(PREFILL_CHUNK, len(toks) - i)
		chunk := toks[i:i + n]
		if use_logits do next_id = pick(tok, be.prefill_logits(be.userdata, chunk), rq.sampling)
		else do next_id = be.prefill(be.userdata, chunk)
		append(&prefix_cache, ..chunk)
		i += n
		if i < len(toks) && rq.stream && time.duration_seconds(time.tick_since(last_write^)) >= KEEPALIVE_SECS {
			if _, err := net.send_tcp(client, transmute([]u8)string(": keepalive\n\n")); err != nil {
				fmt.eprintfln("serve: keepalive send failed during prefill (%d/%d tokens done), aborting", i, len(toks))
				return 0, false
			}
			last_write^ = time.tick_now()
		}
	}
	return next_id, true
}

@(private = "file")
generate :: proc(client: net.TCP_Socket, tok: ^Tokenizer, be: ServeBackend, cfg: ^Serve_Cfg, rq: Gen_Req, prompt_ids: []i32, spans: []MM_Embed_Span = nil) {
	req_counter += 1
	sp := Splitter{
		cfg = cfg, format = rq.format, raw = rq.format != .Chat, stream = rq.stream, client = client,
		tools_on = len(rq.tools) > 0 && (cfg.style != .None || cfg.muse || cfg.inkling) && rq.format == .Chat,
		stops = rq.stops, created = time.now()._nsec / 1_000_000_000,
		mode = rq.start_think ? .Reasoning : .Content,
	}
	if (cfg.muse || cfg.inkling) && !sp.raw do sp.mode = .Header
	sp.tool_blocks.allocator = context.temp_allocator
	sp.id = fmt.tprintf("%s-%d", rq.format == .Chat ? "chatcmpl-gojo" : "cmpl-gojo", req_counter)
	strings.builder_init(&sp.content, context.temp_allocator)
	strings.builder_init(&sp.reasoning, context.temp_allocator)

	if client_disconnected(client) {
		fmt.eprintln("serve: client disconnected before prefill, skipping")
		return
	}
	// Send the SSE headers (and the role chunk) BEFORE prefill so clients do not hit their response-header timeout.
	last_write := time.tick_now()
	if rq.stream {
		hdr := fmt.tprintf("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n%sConnection: close\r\n\r\n", CORS)
		if _, err := net.send_tcp(client, transmute([]u8)hdr); err != nil {
			fmt.eprintln("serve: client gone while sending SSE headers, skipping prefill")
			return
		}
		if rq.format == .Chat {
			sse(&sp, fmt.tprintf(`{{"id":"%s","object":"chat.completion.chunk","created":%d,"model":"%s","choices":[{{"index":0,"delta":{{"role":"assistant","content":null}},"finish_reason":null}}]}}`,
				sp.id, sp.created, json_escape(cfg.model_name)))
			if sp.dead {
				fmt.eprintln("serve: client gone while sending SSE headers, skipping prefill")
				return
			}
		}
		last_write = time.tick_now()
	}

	t0 := time.tick_now()
	next_id: i32
	cache_hit := 0
	use_logits := be.prefill_logits != nil && be.decode_logits != nil
	base_bias := rq.sampling.logit_bias
	rq := rq
	if rq.start_think && cfg.has_think && len(cfg.think_biases) > 0 && rq.format == .Chat {
		cb := make([dynamic]Logit_Bias, context.temp_allocator)
		append(&cb, ..rq.sampling.logit_bias)
		append(&cb, ..cfg.think_biases)
		rq.sampling.logit_bias = cb[:]
	}
	sampler_begin(&sampler, rq.sampling)
	pick :: proc(tok: ^Tokenizer, logits: []f32, p: Sampling_Params) -> i32 {
		lg := logits
		if len(tok.tokens) > 0 && len(lg) > len(tok.tokens) do lg = lg[:len(tok.tokens)]
		return sample_token(lg, &sampler, p)
	}
	disk_hit := 0
	hit_kind := 0 // 1 = full prefix_cache, 2 = LCP rewind, 3 = snapshot restore
	if len(spans) == 0 {
		if len(prefix_cache) > 0 && len(prompt_ids) > len(prefix_cache) && slice.equal(prompt_ids[:len(prefix_cache)], prefix_cache[:]) {
			cache_hit = len(prefix_cache)
			hit_kind = 1
		} else if be.rewind != nil && len(prefix_cache) > 0 {
			lcp := 0
			for lcp < len(prompt_ids) && lcp < len(prefix_cache) && prompt_ids[lcp] == prefix_cache[lcp] do lcp += 1
			lcp = min(lcp, len(prompt_ids) - 1) // prefill at least one token to get logits
			if lcp > 0 && be.rewind(be.userdata, lcp) {
				resize(&prefix_cache, lcp)
				clear(&snap_prefix) // rewound state no longer matches any checkpoint
				cache_hit = lcp
				hit_kind = 2
			}
		} else if be.snap_restore != nil && len(snap_prefix) > 0 && len(prompt_ids) > len(snap_prefix) &&
		          slice.equal(prompt_ids[:len(snap_prefix)], snap_prefix[:]) {
			if be.snap_restore(be.userdata) {
				cache_hit = len(snap_prefix)
				clear(&prefix_cache)
				append(&prefix_cache, ..snap_prefix[:])
				hit_kind = 3
			}
		}
	}
	if hit_kind != 0 {
		suffix := prompt_ids[cache_hit:]
		ok: bool
		if next_id, ok = prefill_chunked(client, tok, be, rq, suffix, use_logits, &last_write, pick); !ok do return
	} else {
		backend_reset(be)
		// Disk-backed prompt KV cache: reload the longest saved prefix of this prompt, then prefill only the suffix.
		if serve_kv_cache_dir != "" && be.kv_load != nil && len(spans) == 0 && len(prompt_ids) > KV_MIN_TOKS {
			for c in kv_find_candidates(serve_kv_cache_dir, prompt_ids) {
				if n, lok := be.kv_load(be.userdata, c.path, prompt_ids); lok && n > 0 && n < len(prompt_ids) {
					disk_hit = n
					break
				}
				be.reset(be.userdata)
			}
		}
		if disk_hit > 0 {
			cache_hit = disk_hit
			append(&prefix_cache, ..prompt_ids[:disk_hit])
			suffix := prompt_ids[disk_hit:]
			ok: bool
			if next_id, ok = prefill_chunked(client, tok, be, rq, suffix, use_logits, &last_write, pick); !ok do return
		} else {
			if len(spans) > 0 && be.prefill_embeds != nil {
				if use_logits && be.prefill_embeds_logits != nil do next_id = pick(tok, be.prefill_embeds_logits(be.userdata, prompt_ids, spans), rq.sampling)
				else do next_id = be.prefill_embeds(be.userdata, prompt_ids, spans)
			} else {
				ok: bool
				if next_id, ok = prefill_chunked(client, tok, be, rq, prompt_ids, use_logits, &last_write, pick); !ok do return
			}
		}
	}
	t_pf := time.tick_since(t0)
	// Checkpoint the state right after prefill (before any generated/[THINK] token) for hybrid/recurrent backends.
	if be.snap_save != nil && len(spans) == 0 {
		if be.snap_save(be.userdata) {
			clear(&snap_prefix)
			append(&snap_prefix, ..prompt_ids)
		} else do clear(&snap_prefix)
	}
	// Save a snapshot of this prompt (state now holds exactly prompt_ids) when >= KV_MIN_TOKS tokens were newly prefilled.
	if serve_kv_cache_dir != "" && be.kv_save != nil && len(spans) == 0 && len(prompt_ids) - cache_hit >= KV_MIN_TOKS {
		path := kv_cache_path(serve_kv_cache_dir, be.kv_fp, prompt_ids)
		if !os.exists(path) {
			t_sv := time.tick_now()
			sok := be.kv_save(be.userdata, path, prompt_ids)
			fmt.eprintfln("serve: kv-cache %s %d tokens in %.0f ms%s", sok ? "saved" : "SAVE FAILED for", len(prompt_ids),
				time.duration_milliseconds(time.tick_since(t_sv)), disk_hit > 0 ? fmt.tprintf(" (disk hit %d tokens)", disk_hit) : "")
		}
	} else if disk_hit > 0 {
		fmt.eprintfln("serve: kv-cache disk hit %d / %d tokens", disk_hit, len(prompt_ids))
	}

	gen_n := 0
	finish := "length"
	// Opt-in think controls (all empty/zero by default: this block is then inert).
	think_on := cfg.has_think && !sp.raw && cfg.think_close != ""
	combined: []Logit_Bias
	if think_on && len(cfg.think_biases) > 0 {
		cb := make([dynamic]Logit_Bias, context.temp_allocator)
		append(&cb, ..base_bias)
		append(&cb, ..cfg.think_biases)
		combined = cb[:]
	}
	close_ids: [dynamic]i32
	if think_on && (cfg.think_budget > 0 || cfg.loop_break) {
		close_ids = tok_encode(tok, cfg.think_close, add_bos = false)
	}
	defer delete(close_ids)
	think_hist := make([dynamic]i32, context.temp_allocator)
	think_toks := 0
	think_forced_close := false
	for step in 0 ..< rq.max_tok {
		if step % 8 == 7 && client_disconnected(client) {
			fmt.eprintfln("serve: client disconnected during decode (%d tokens generated), aborting", gen_n)
			sp.dead = true
			finish = "abort"
			break
		}
		if tok_is_stop(tok, next_id) {finish = "stop"; break}
		was_think := think_on && sp.mode == .Reasoning
		on_piece(&sp, tok_decode_piece(tok, next_id))
		gen_n += 1
		sampler_accept(&sampler, next_id)
		if sp.stopped {finish = "stop"; break}
		if sp.dead do break
		if was_think && sp.mode == .Reasoning {
			think_toks += 1
			append(&think_hist, next_id)
		} else if sp.mode != .Reasoning {
			clear(&think_hist); think_toks = 0; think_forced_close = false
		}
		if step + 1 < rq.max_tok {
			if len(spans) == 0 do append(&prefix_cache, next_id)
			nid := next_id
			logits: []f32
			if use_logits do logits = be.decode_logits(be.userdata, nid)
			else do next_id = be.decode(be.userdata, nid)
			// Clean think close: feed the closing tag through the model so its KV/state sees it.
			if sp.mode == .Reasoning && !think_forced_close && len(close_ids) > 0 && step + 1 + len(close_ids) < rq.max_tok {
				why := ""
				if cfg.think_budget > 0 && think_toks >= cfg.think_budget do why = "budget"
				else if cfg.loop_break && len(think_hist) >= 48 && think_toks % 4 == 0 && think_loop_detected(think_hist[:]) do why = "loop"
				if why != "" {
					think_forced_close = true
					fmt.eprintfln("serve: think-close injected (%s after %d think tok)", cfg.think_close, think_toks)
					for cid in close_ids {
						on_piece(&sp, tok_decode_piece(tok, cid))
						gen_n += 1
						sampler_accept(&sampler, cid)
						if len(spans) == 0 do append(&prefix_cache, cid)
						if use_logits do logits = be.decode_logits(be.userdata, cid)
						else do next_id = be.decode(be.userdata, cid)
					}
					clear(&think_hist); think_toks = 0
				}
			}
			if use_logits {
				p := rq.sampling
				p.logit_bias = (sp.mode == .Reasoning && combined != nil) ? combined : base_bias
				next_id = pick(tok, logits, p)
			}
		}
	}
	process(&sp, true)

	calls: [dynamic]Tool_Call
	calls.allocator = context.temp_allocator
	for blk in sp.tool_blocks {
		if !parse_tool_block(cfg, blk, rq.tools, &calls) {
			fmt.eprintfln("serve: unparsable tool call block (to=%s): %s", blk.recipient, blk.text)
			emit(&sp, .Content, blk.text)
		}
	}
	if len(calls) > 0 do finish = "tool_calls"
	// Small models with <think> opened in the prompt (e.g. LFM3) occasionally answer directly
	// and hit EOS without emitting </think>, trapping the whole reply in reasoning_content.
	if rq.format == .Chat && finish == "stop" && len(calls) == 0 &&
	   strings.trim_space(strings.to_string(sp.content)) == "" {
		if promoted := strings.trim_space(strings.to_string(sp.reasoning)); promoted != "" {
			emit(&sp, .Content, promoted)
			strings.builder_reset(&sp.reasoning)
		}
	}

	dt := time.duration_seconds(time.tick_since(t0))
	dt_pf := time.duration_seconds(t_pf)
	defer fmt.eprintfln("serve%s: %d prompt (hit=%d, %.2fs) + %d gen tok in %.2fs (%.1f t/s) finish=%s calls=%d",
		rq.stream ? " [stream]" : "", len(prompt_ids), cache_hit, dt_pf, gen_n, dt,
		dt > dt_pf ? f64(gen_n) / (dt - dt_pf) : 0, finish, len(calls))

	n_prompt := len(prompt_ids)
	usage := fmt.tprintf(`{{"prompt_tokens":%d,"completion_tokens":%d,"total_tokens":%d}}`, n_prompt, gen_n, n_prompt + gen_n)
	model := json_escape(cfg.model_name)

	if rq.stream {
		switch rq.format {
		case .Chat:
			for c, i in calls {
				sse(&sp, fmt.tprintf(`{{"id":"%s","object":"chat.completion.chunk","created":%d,"model":"%s","choices":[{{"index":0,"delta":{{"tool_calls":[{{"index":%d,"id":"call_%d_%d","type":"function","function":{{"name":"%s","arguments":"%s"}}}}]}},"finish_reason":null}}]}}`,
					sp.id, sp.created, model, i, req_counter, i, json_escape(c.name), json_escape(c.args)))
			}
			sse(&sp, fmt.tprintf(`{{"id":"%s","object":"chat.completion.chunk","created":%d,"model":"%s","choices":[{{"index":0,"delta":{{}},"finish_reason":"%s"}}]}}`,
				sp.id, sp.created, model, finish))
			if rq.include_usage {
				sse(&sp, fmt.tprintf(`{{"id":"%s","object":"chat.completion.chunk","created":%d,"model":"%s","choices":[],"usage":%s}}`,
					sp.id, sp.created, model, usage))
			}
			sse(&sp, "[DONE]")
		case .Completion:
			sse(&sp, fmt.tprintf(`{{"id":"%s","object":"text_completion","created":%d,"model":"%s","choices":[{{"index":0,"text":"","finish_reason":"%s"}}],"usage":%s}}`,
				sp.id, sp.created, model, finish, usage))
			sse(&sp, "[DONE]")
		case .Native:
			sse(&sp, fmt.tprintf(`{{"content":"","stop":true,"stop_type":"%s","model":"%s","tokens_predicted":%d,"tokens_evaluated":%d,"truncated":false}}`,
				sp.stopped ? "word" : (finish == "length" ? "limit" : "eos"), model, gen_n, n_prompt))
		}
		return
	}

	content := strings.to_string(sp.content)
	switch rq.format {
	case .Chat:
		b: strings.Builder
		strings.builder_init(&b, context.temp_allocator)
		fmt.sbprintf(&b, `{{"id":"%s","object":"chat.completion","created":%d,"model":"%s","choices":[{{"index":0,"message":{{"role":"assistant","content":`,
			sp.id, sp.created, model)
		if content == "" && len(calls) > 0 do strings.write_string(&b, "null")
		else do fmt.sbprintf(&b, `"%s"`, json_escape(content))
		if r := strings.to_string(sp.reasoning); r != "" do fmt.sbprintf(&b, `,"reasoning_content":"%s"`, json_escape(r))
		if len(calls) > 0 {
			strings.write_string(&b, `,"tool_calls":[`)
			for c, i in calls {
				if i > 0 do strings.write_byte(&b, ',')
				fmt.sbprintf(&b, `{{"id":"call_%d_%d","type":"function","function":{{"name":"%s","arguments":"%s"}}}}`,
					req_counter, i, json_escape(c.name), json_escape(c.args))
			}
			strings.write_byte(&b, ']')
		}
		fmt.sbprintf(&b, `}},"finish_reason":"%s"}}],"usage":%s}}`, finish, usage)
		http_send(client, "200 OK", "application/json", strings.to_string(b))
	case .Completion:
		http_send(client, "200 OK", "application/json", fmt.tprintf(
			`{{"id":"%s","object":"text_completion","created":%d,"model":"%s","choices":[{{"index":0,"text":"%s","finish_reason":"%s"}}],"usage":%s}}`,
			sp.id, sp.created, model, json_escape(content), finish, usage))
	case .Native:
		http_send(client, "200 OK", "application/json", fmt.tprintf(
			`{{"content":"%s","stop":true,"stop_type":"%s","model":"%s","tokens_predicted":%d,"tokens_evaluated":%d,"truncated":false}}`,
			json_escape(content), sp.stopped ? "word" : (finish == "length" ? "limit" : "eos"), model, gen_n, n_prompt))
	}
}

// ───────────────────────────── request handlers ─────────────────────────────

@(private = "file")
parse_stops :: proc(v: json.Value) -> []string {
	out: [dynamic]string
	out.allocator = context.temp_allocator
	#partial switch s in v {
	case json.String: if len(s) > 0 do append(&out, string(s))
	case json.Array:
		for e in s do if str, ok := jstr(e); ok && len(str) > 0 do append(&out, str)
	}
	return out[:]
}

@(private = "file")
jf32 :: proc(v: json.Value, def: f32) -> f32 {
	#partial switch x in v {
	case json.Integer: return f32(x)
	case json.Float:   return f32(x)
	}
	return def
}

// Server-side defaults before request overrides: GGUF general.sampling.* > vendor defaults for the arch > greedy.
// Backends without host logits always decode greedily, so they report and use the greedy defaults.
@(private = "file")
resolve_sampling_defaults :: proc(cfg: ^Serve_Cfg, thinking: bool) -> (p: Sampling_Params, source: string) {
	if !cfg.has_logits do return sampling_defaults(), "greedy (backend has no host logits)"
	if cfg.gguf_has_sampling do return cfg.sampling, "gguf"
	if v, ok := vendor_sampling_defaults(cfg.arch, thinking); ok do return v, "vendor"
	return sampling_defaults(), "greedy"
}

// Request sampling params over the resolved defaults (llama-server / OpenAI names).
@(private = "file")
parse_sampling :: proc(req: json.Value, cfg: ^Serve_Cfg, thinking: bool) -> Sampling_Params {
	p, _ := resolve_sampling_defaults(cfg, thinking)
	p.temperature       = jf32(jget(req, "temperature"), p.temperature)
	p.top_p             = jf32(jget(req, "top_p"), p.top_p)
	p.top_k             = jint(jget(req, "top_k"), p.top_k)
	p.min_p             = jf32(jget(req, "min_p"), p.min_p)
	p.presence_penalty  = jf32(jget(req, "presence_penalty"), p.presence_penalty)
	p.frequency_penalty = jf32(jget(req, "frequency_penalty"), p.frequency_penalty)
	p.repeat_penalty    = jf32(jget(req, "repetition_penalty"), p.repeat_penalty)
	p.repeat_penalty    = jf32(jget(req, "repeat_penalty"), p.repeat_penalty)
	p.repeat_last_n     = jint(jget(req, "repeat_last_n"), p.repeat_last_n)
	p.seed              = i64(jint(jget(req, "seed"), int(p.seed)))
	p.logit_bias        = cfg.default_bias
	if obj, ok := jget(req, "logit_bias").(json.Object); ok { // present (even {}) replaces the server default
		lb := make([dynamic]Logit_Bias, context.temp_allocator)
		for k, v in obj {
			if id, idok := strconv.parse_int(k); idok && id >= 0 do append(&lb, Logit_Bias{i32(id), jf32(v, 0)})
		}
		p.logit_bias = lb[:]
	}
	return p
}

@(private = "file")
default_max_tokens :: proc(cfg: ^Serve_Cfg, n_prompt: int) -> int {
	return cfg.n_ctx > 0 ? max(cfg.n_ctx - n_prompt, 0) : 4096
}

// Validates the prompt against the context window and clamps max_tok. Returns false after replying 400.
@(private = "file")
fit_context :: proc(client: net.TCP_Socket, cfg: ^Serve_Cfg, n_prompt: int, max_tok: ^int) -> bool {
	if cfg.n_ctx > 0 {
		if n_prompt >= cfg.n_ctx {
			http_err(client, 400, "400 Bad Request",
				fmt.tprintf("the request exceeds the available context size: %d prompt tokens >= n_ctx %d", n_prompt, cfg.n_ctx))
			return false
		}
		max_tok^ = min(max_tok^, cfg.n_ctx - n_prompt)
	}
	return true
}

@(private = "file")
handle_chat :: proc(client: net.TCP_Socket, tok: ^Tokenizer, be: ServeBackend, cfg: ^Serve_Cfg, req: json.Value) {
	msgs := jarr(jget(req, "messages"))
	if len(msgs) == 0 {http_err(client, 400, "400 Bad Request", "\"messages\" is required"); return}

	tools := jarr(jget(req, "tools"))
	if tc, ok := jstr(jget(req, "tool_choice")); ok && tc == "none" do tools = nil
	if len(tools) > 0 && cfg.style == .None do fmt.eprintln("serve: tools supplied but this model's tool-call format is unknown; ignoring tools")

	kw := jget(req, "chat_template_kwargs")
	enable_thinking := jbool(jget(kw, "enable_thinking"), !cfg.dsml) // the InfiX template defaults to non-thinking
	if cfg.dsml && jget(kw, "enable_thinking") == nil && jget(kw, "thinking") != nil do enable_thinking = jbool(jget(kw, "thinking"), false)
	reasoning_effort, _ := jstr(jget(req, "reasoning_effort"))

	be_local := be
	mmr := MM_Req{be = &be_local}
	mmr.items.allocator = context.temp_allocator
	has_mm := be.mm.has_vision || be.mm.has_audio
	if has_mm do mm_req = &mmr
	prompt_str := render_chat(tok, cfg, msgs, tools, enable_thinking, reasoning_effort)
	mm_req = nil
	if os.get_env("GOJO_SERVE_DEBUG_PROMPT", context.temp_allocator) != "" do fmt.eprintfln("serve: rendered prompt:\n%s\n--- end prompt", prompt_str)
	defer for it in mmr.items do delete(it.embeds)
	if mmr.err != "" {http_err(client, 400, "400 Bad Request", mmr.err); return}
	prompt_ids: [dynamic]i32
	spans: [dynamic]MM_Embed_Span
	spans.allocator = context.temp_allocator
	if len(mmr.items) > 0 {
		if be.prefill_embeds == nil {http_err(client, 400, "400 Bad Request", "backend does not support multimodal input"); return}
		if !mm_tokenize(tok, prompt_str, &mmr, &prompt_ids, &spans) {
			delete(prompt_ids)
			http_err(client, 400, "400 Bad Request", "model vocabulary lacks multimodal tokens (<|vision_start|>/<|image|>/<|audio|>)")
			return
		}
		for sp in spans do if be.n_embd > 0 && len(sp.embeds) != sp.n_toks * be.n_embd {
			delete(prompt_ids)
			http_err(client, 400, "400 Bad Request", "encoder embedding width does not match the language model")
			return
		}
	} else {
		prompt_ids = tok_encode(tok, prompt_str, add_bos = false)
	}
	defer delete(prompt_ids)
	if len(prompt_ids) == 0 do append(&prompt_ids, max(tok.bos_id, 1))

	max_tok := jint(jget(req, "max_tokens"), 0)
	if max_tok <= 0 do max_tok = jint(jget(req, "max_completion_tokens"), 0)
	if max_tok <= 0 do max_tok = default_max_tokens(cfg, len(prompt_ids))
	if !fit_context(client, cfg, len(prompt_ids), &max_tok) do return

	rq := Gen_Req{
		format = .Chat, max_tok = max_tok, stops = parse_stops(jget(req, "stop")),
		stream = jbool(jget(req, "stream"), false),
		include_usage = jbool(jget(jget(req, "stream_options"), "include_usage"), false),
		tools = tools,
		start_think = cfg.think_in_prompt && enable_thinking && cfg.has_think,
		sampling = parse_sampling(req, cfg, enable_thinking),
	}
	generate(client, tok, be, cfg, rq, prompt_ids[:], spans[:])
}

@(private = "file")
handle_completion :: proc(client: net.TCP_Socket, tok: ^Tokenizer, be: ServeBackend, cfg: ^Serve_Cfg, req: json.Value, format: Out_Format) {
	prompt: string
	#partial switch p in jget(req, "prompt") {
	case json.String: prompt = string(p)
	case json.Array:  if len(p) > 0 do prompt, _ = jstr(p[0])
	}
	prompt_ids := tok_encode(tok, prompt, add_bos = false)
	defer delete(prompt_ids)
	if len(prompt_ids) == 0 do append(&prompt_ids, max(tok.bos_id, 1))

	max_tok := jint(jget(req, "max_tokens"), 0)
	if max_tok <= 0 do max_tok = jint(jget(req, "n_predict"), 0)
	if max_tok <= 0 do max_tok = default_max_tokens(cfg, len(prompt_ids))
	if !fit_context(client, cfg, len(prompt_ids), &max_tok) do return

	rq := Gen_Req{
		format = format, max_tok = max_tok, stops = parse_stops(jget(req, "stop")),
		stream = jbool(jget(req, "stream"), false),
		include_usage = jbool(jget(jget(req, "stream_options"), "include_usage"), false),
		sampling = parse_sampling(req, cfg, jbool(jget(jget(req, "chat_template_kwargs"), "enable_thinking"), true)),
	}
	generate(client, tok, be, cfg, rq, prompt_ids[:])
}

@(private = "file")
handle_tokenize :: proc(client: net.TCP_Socket, tok: ^Tokenizer, cfg: ^Serve_Cfg, req: json.Value) {
	text, _ := jstr(jget(req, "content"))
	ids := tok_encode(tok, text, add_bos = jbool(jget(req, "add_special"), false))
	defer delete(ids)
	b: strings.Builder
	strings.builder_init(&b, context.temp_allocator)
	strings.write_string(&b, `{"tokens":[`)
	for id, i in ids {
		if i > 0 do strings.write_byte(&b, ',')
		fmt.sbprintf(&b, "%d", id)
	}
	strings.write_string(&b, "]}")
	http_send(client, "200 OK", "application/json", strings.to_string(b))
}

@(private = "file")
handle_detokenize :: proc(client: net.TCP_Socket, tok: ^Tokenizer, req: json.Value) {
	b: strings.Builder
	strings.builder_init(&b, context.temp_allocator)
	for t in jarr(jget(req, "tokens")) do strings.write_string(&b, tok_decode_piece(tok, i32(jint(t, -1))))
	http_send(client, "200 OK", "application/json", fmt.tprintf(`{{"content":"%s"}}`, json_escape(strings.to_string(b))))
}

@(private = "file")
tok_text :: proc(tok: ^Tokenizer, id: i32) -> string {
	if id < 0 || int(id) >= len(tok.tokens) do return ""
	return tok.tokens[id]
}

@(private = "file")
props_json :: proc(tok: ^Tokenizer, cfg: ^Serve_Cfg, model_path: string, mm: ServeMM) -> string {
	// Defaults a request gets when it omits the sampling fields (thinking on, the chat default).
	sp, source := resolve_sampling_defaults(cfg, true)
	return fmt.tprintf(
		`{{"default_generation_settings":{{"id":0,"id_task":-1,"n_ctx":%d,"speculative":false,"is_processing":false,"params":{{"n_predict":-1,"temperature":%g,"top_k":%d,"top_p":%g,"min_p":%g,"presence_penalty":%g,"frequency_penalty":%g,"repeat_penalty":%g,"repeat_last_n":%d,"seed":%d,"stream":true,"sampling_source":"%s","arch":"%s"}}}},` +
		`"total_slots":1,"model_path":"%s","model_alias":"%s","chat_template":"%s","chat_template_caps":{{"supports_preserve_reasoning":%v,"supports_reasoning_effort":%v}},` +
		`"modalities":{{"vision":%v,"audio":%v}},"bos_token":"%s","eos_token":"%s","lora":%s,"build_info":"gojo"}}`,
		cfg.n_ctx > 0 ? cfg.n_ctx : 4096,
		sp.temperature, sp.top_k, sp.top_p, sp.min_p, sp.presence_penalty,
		sp.frequency_penalty, sp.repeat_penalty, sp.repeat_last_n, sp.seed, source, json_escape(cfg.arch),
		json_escape(model_path), json_escape(cfg.model_name), json_escape(cfg.template),
		cfg.lfm3, strings.contains(cfg.template, "reasoning_effort"), mm.has_vision, mm.has_audio,
		json_escape(tok_text(tok, tok.bos_id)), json_escape(tok_text(tok, tok.eos_id)), lora_json())
}

@(private = "file")
detect_cfg :: proc(tok: ^Tokenizer, model_path: string, n_ctx: int, alias: string = "") -> Serve_Cfg {
	cfg := Serve_Cfg{model_name = strings.clone(filepath.base(model_path)), n_ctx = n_ctx, sampling = sampling_defaults()}
	if alias != "" do cfg.model_name = strings.clone(alias)
	if g, ok := gguf_open(model_path); ok {
		if v, has := g.kv["tokenizer.chat_template"]; has {
			if s, is_s := v.(string); is_s do cfg.template = strings.clone(s)
		}
		cfg.sampling = sampling_defaults()
		if v, has := g.kv["general.architecture"]; has {
			if a, is_s := v.(string); is_s do cfg.arch = strings.clone(a)
		}
		gf :: proc(g: ^GGUF_File, key: string) -> (f32, bool) {
			v, ok := g.kv[key]
			if !ok do return 0, false
			#partial switch x in v {
			case f64: return f32(x), true
			case u64: return f32(x), true
			case i64: return f32(x), true
			}
			return 0, false
		}
		if x, ok := gf(&g, "general.sampling.temp"); ok {cfg.gguf_has_sampling = true; cfg.sampling.temperature = x}
		if x, ok := gf(&g, "general.sampling.top_p"); ok {cfg.gguf_has_sampling = true; cfg.sampling.top_p = x}
		if x, ok := gf(&g, "general.sampling.top_k"); ok {cfg.gguf_has_sampling = true; cfg.sampling.top_k = int(x)}
		if x, ok := gf(&g, "general.sampling.min_p"); ok {cfg.gguf_has_sampling = true; cfg.sampling.min_p = x}
		if x, ok := gf(&g, "general.sampling.presence_penalty"); ok {cfg.gguf_has_sampling = true; cfg.sampling.presence_penalty = x}
		if x, ok := gf(&g, "general.sampling.repeat_penalty"); ok {cfg.gguf_has_sampling = true; cfg.sampling.repeat_penalty = x}
		gguf_close(&g)
	}
	has :: proc(tok: ^Tokenizer, s: string) -> bool {_, ok := tok.token_to_id[s]; return ok}
	cfg.chatml = has(tok, "<|im_start|>")
	if has(tok, "<|startoftext|>") do cfg.bos = "<|startoftext|>"
	t := cfg.template
	is_qwen4 := strings.contains(t, "Qwen4") || strings.contains(t, "Reasoning effort is set to ")
	cfg.qwen4 = is_qwen4
	cfg.lfm3 = strings.contains(t, "preserve_thinking") && !is_qwen4
	cfg.has_think = strings.contains(t, "<think>") || (has(tok, "<think>") && has(tok, "</think>"))
	switch {
	case strings.contains(t, "<function="):
		cfg.style = .Qwen_XML
		cfg.tool_start, cfg.tool_end = "<tool_call>", "</tool_call>"
	case strings.contains(t, "<|tool_call_start|>") || (t == "" && has(tok, "<|tool_call_start|>")):
		cfg.style = .LFM
		cfg.tool_start, cfg.tool_end = "<|tool_call_start|>", "<|tool_call_end|>"
	case strings.contains(t, "<tool_call>") || (t == "" && has(tok, "<tool_call>")):
		cfg.style = .Hermes
		cfg.tool_start, cfg.tool_end = "<tool_call>", "</tool_call>"
	}
	if has(tok, "<|message_user|>") && has(tok, "<|message_model|>") && has(tok, "<|end_message|>") {
		cfg.inkling = true
		cfg.style = .Inkling
		cfg.bos = ""
		cfg.has_think = true
		cfg.think_in_prompt = false
	} else if has(tok, "<|start|>") && has(tok, "<|message|>") && has(tok, "<|eot|>") {
		cfg.muse = true
		cfg.style = .Atem
		cfg.bos = has(tok, "<|begin_of_text|>") ? "<|begin_of_text|>" : ""
		cfg.has_think = true
		cfg.think_in_prompt = false
	}
	if strings.contains(t, "DSML") && has(tok, "<｜User｜>") && has(tok, "<｜Assistant｜>") {
		cfg.dsml = true
		cfg.chatml = false
		cfg.style = .DSML
		cfg.tool_start, cfg.tool_end = "<｜DSML｜tool_calls>", "</｜DSML｜tool_calls>"
		cfg.bos = has(tok, "<｜begin▁of▁sentence｜>") ? "<｜begin▁of▁sentence｜>" : ""
		cfg.has_think = true
		cfg.think_in_prompt = true
	}
	is_mistral_tmpl := t != "" ? (strings.contains(t, "[INST]") && !strings.contains(t, "<|im_start|>")) : !cfg.chatml
	if !cfg.inkling && !cfg.muse && !cfg.dsml && is_mistral_tmpl && has(tok, "[INST]") && has(tok, "[/INST]") && (has(tok, "[TOOL_CALLS]") || has(tok, "[THINK]")) {
		cfg.mistral = true
		cfg.chatml = false
		cfg.style = .Mistral
		cfg.tool_start = "[TOOL_CALLS]"
		cfg.bos = has(tok, "<s>") ? "<s>" : ""
		cfg.has_think = has(tok, "[THINK]") && has(tok, "[/THINK]")
		cfg.think_in_prompt = false
		cfg.model_settings = has(tok, "[MODEL_SETTINGS]")
	}
	switch {
	case cfg.dsml:
		// <think> is opened by the generation prompt, </think> closes it (no think_open / think_closed suffix: the renderer writes them)
	case cfg.mistral:
		// Reasoning is delimited by [THINK]/[/THINK] emitted by the model itself.
	case cfg.muse || cfg.inkling:
		// Reasoning and answer are split by channel headers, not <think> tags.
	case cfg.lfm3 || is_qwen4:
		cfg.think_in_prompt = true
		cfg.think_open, cfg.think_closed = "<think>", "<think></think>"
	case strings.contains(t, `assistant\n<think>\n`):
		cfg.think_in_prompt = true
		cfg.think_open = "<think>\n"
		cfg.think_closed = "<think>\n\n</think>\n\n"
	case strings.contains(t, "enable_thinking"):
		cfg.think_closed = "<think>\n\n</think>\n\n"
	}
	return cfg
}

@(private = "file")
handle_nll :: proc(client: net.TCP_Socket, tok: ^Tokenizer, be: ServeBackend, req: json.Value) {
	if be.prefill_logits == nil || be.decode_logits == nil {
		http_err(client, 501, "501 Not Implemented", "backend does not expose logits")
		return
	}
	obj, is_obj := req.(json.Object)
	if !is_obj {
		http_err(client, 400, "400 Bad Request", "expected json object")
		return
	}
	text, _ := obj["text"].(string)
	if len(text) == 0 {
		http_err(client, 400, "400 Bad Request", "missing text")
		return
	}
	toks := tok_encode(tok, text, add_bos = true)
	defer delete(toks)
	if len(toks) < 2 {
		http_send(client, "200 OK", "application/json", `{"n_tokens":0,"mean_nll":0,"ppl":1}`)
		return
	}
	backend_reset(be)
	sum_nll: f64 = 0
	n_eval := len(toks) - 1
	for i in 0 ..< n_eval {
		logits: []f32
		if i == 0 {
			t0 := [1]i32{toks[0]}
			logits = be.prefill_logits(be.userdata, t0[:])
		} else {
			logits = be.decode_logits(be.userdata, toks[i])
		}
		target := int(toks[i + 1])
		mx: f32 = logits[0]
		for v in logits do if v > mx do mx = v
		se: f64 = 0
		for v in logits do se += math.exp(f64(v - mx))
		lse := f64(mx) + math.ln(se)
		nll := lse - f64(logits[target])
		sum_nll += nll
	}
	mean_nll := sum_nll / f64(n_eval)
	ppl := math.exp(mean_nll)
	http_send(client, "200 OK", "application/json", fmt.tprintf(
		`{{"n_tokens":%d,"mean_nll":%.6f,"ppl":%.4f}}`, n_eval, mean_nll, ppl))
}

// ───────────────────────────── /v1/decision, /v1/decision/multi, /v1/embeddings (Rubick-compatible) ─────────────────────────────

// One prefill pass over `ids` for logits: reuses prefix_cache (exact prefix, or an LCP rewind when the backend supports it)
// and otherwise resets. The logits row is the next-token distribution after `ids`.
@(private = "file")
logits_for_prompt :: proc(be: ServeBackend, ids: []i32) -> []f32 {
	hit := 0
	if len(prefix_cache) > 0 && len(ids) > len(prefix_cache) && slice.equal(ids[:len(prefix_cache)], prefix_cache[:]) {
		hit = len(prefix_cache)
	} else if be.rewind != nil && len(prefix_cache) > 0 {
		lcp := 0
		for lcp < len(ids) && lcp < len(prefix_cache) && ids[lcp] == prefix_cache[lcp] do lcp += 1
		lcp = min(lcp, len(ids) - 1) // at least one token must run to produce logits
		if lcp > 0 && be.rewind(be.userdata, lcp) {
			resize(&prefix_cache, lcp)
			clear(&snap_prefix)
			hit = lcp
		}
	}
	if hit == 0 do backend_reset(be)
	logits: []f32
	suffix := ids[hit:]
	for i := 0; i < len(suffix); i += PREFILL_CHUNK {
		chunk := suffix[i:min(i + PREFILL_CHUNK, len(suffix))]
		logits = be.prefill_logits(be.userdata, chunk)
		append(&prefix_cache, ..chunk)
	}
	return logits
}

// Token id of an option label: the single token of `key`, else of " " + key.
@(private = "file")
label_token :: proc(tok: ^Tokenizer, key: string) -> (id: i32, ok: bool) {
	for cand in ([2]string{key, strings.concatenate({" ", key}, context.temp_allocator)}) {
		ids := tok_encode(tok, cand, add_bos = false)
		defer delete(ids)
		if len(ids) == 1 do return ids[0], true
	}
	return 0, false
}

// Chat-render a single user message with thinking disabled and tokenize it.
@(private = "file")
render_user_prompt :: proc(tok: ^Tokenizer, cfg: ^Serve_Cfg, text: string) -> [dynamic]i32 {
	msg := make(json.Object, context.temp_allocator)
	msg["role"] = json.String("user")
	msg["content"] = json.String(text)
	msgs := make(json.Array, context.temp_allocator)
	append(&msgs, json.Value(msg))
	ids := tok_encode(tok, render_chat(tok, cfg, msgs, nil, false), add_bos = false)
	if len(ids) == 0 do append(&ids, max(tok.bos_id, 1))
	return ids
}

// Softmax over the logits of `ids` (numerically stable). Returns probabilities in the order of `ids`.
@(private = "file")
softmax_at :: proc(logits: []f32, ids: []i32) -> []f64 {
	p := make([]f64, len(ids), context.temp_allocator)
	mx := math.inf_f64(-1)
	for id in ids do mx = max(mx, f64(logits[id]))
	sum: f64 = 0
	for id, i in ids {p[i] = math.exp(f64(logits[id]) - mx); sum += p[i]}
	for &v in p do v /= sum
	return p
}

// Run the decision prompt and softmax over the labels. `labels` order matches the returned probabilities.
@(private = "file")
decide :: proc(client: net.TCP_Socket, tok: ^Tokenizer, be: ServeBackend, cfg: ^Serve_Cfg, prompt: string, labels: []string) -> (probs: []f64, n_prompt: int, ok: bool) {
	if be.prefill_logits == nil {http_err(client, 501, "501 Not Implemented", "backend does not expose logits"); return}
	ids := render_user_prompt(tok, cfg, prompt)
	defer delete(ids)
	if cfg.n_ctx > 0 && len(ids) >= cfg.n_ctx {
		http_err(client, 400, "400 Bad Request", fmt.tprintf("prompt of %d tokens exceeds n_ctx %d", len(ids), cfg.n_ctx))
		return
	}
	lids := make([]i32, len(labels), context.temp_allocator)
	for l, i in labels {
		id, found := label_token(tok, l)
		if !found {http_err(client, 400, "400 Bad Request", fmt.tprintf("option label %q is not a single token", l)); return}
		lids[i] = id
	}
	logits := logits_for_prompt(be, ids[:])
	if len(logits) == 0 {http_err(client, 500, "500 Internal Server Error", "prefill produced no logits"); return}
	for id in lids do if int(id) >= len(logits) {http_err(client, 400, "400 Bad Request", "option label outside the vocabulary"); return}
	return softmax_at(logits, lids), len(ids), true
}

@(private = "file")
handle_decision :: proc(client: net.TCP_Socket, tok: ^Tokenizer, be: ServeBackend, cfg: ^Serve_Cfg, req: json.Value) {
	state, _ := jstr(jget(req, "state"))
	question, _ := jstr(jget(req, "question"))
	opts, is_obj := jget(req, "options").(json.Object)
	if !is_obj || len(opts) == 0 {http_err(client, 400, "400 Bad Request", "missing 'options' dictionary"); return}
	keys := make([dynamic]string, context.temp_allocator)
	for k in opts do append(&keys, k)
	slice.sort(keys[:])
	b: strings.Builder
	strings.builder_init(&b, context.temp_allocator)
	for k in keys {
		d, _ := jstr(opts[k])
		fmt.sbprintf(&b, "%s%s: %s", len(b.buf) > 0 ? "\n" : "", k, d)
	}
	prompt := fmt.tprintf("State:\n%s\n\n### DECISION\nQuestion:\n%s\n\nOptions:\n%s\n\nReply with exactly one option label.", state, question, strings.to_string(b))
	probs, n_prompt, ok := decide(client, tok, be, cfg, prompt, keys[:])
	if !ok do return
	best := 0
	for p, i in probs do if p > probs[best] do best = i
	bd, _ := jstr(opts[keys[best]])
	out: strings.Builder
	strings.builder_init(&out, context.temp_allocator)
	fmt.sbprintf(&out, `{{"best_option":"%s","best_description":"%s","probabilities":{{`, json_escape(keys[best]), json_escape(bd))
	for k, i in keys do fmt.sbprintf(&out, `%s"%s":%.6f`, i > 0 ? "," : "", json_escape(k), probs[i])
	fmt.sbprintf(&out, `}},"question":"%s","usage":{{"prompt_tokens":%d}}}}`, json_escape(question), n_prompt)
	http_send(client, "200 OK", "application/json", strings.to_string(out))
}

@(private = "file")
handle_decision_multi :: proc(client: net.TCP_Socket, tok: ^Tokenizer, be: ServeBackend, cfg: ^Serve_Cfg, req: json.Value) {
	state, _ := jstr(jget(req, "state"))
	qs := jarr(jget(req, "questions"))
	n := len(qs)
	if n < 1 || n > 5 {http_err(client, 400, "400 Bad Request", "'questions' must hold 1 to 5 statements"); return}
	questions := make([]string, n, context.temp_allocator)
	for q, i in qs {
		s, is_s := jstr(q)
		if !is_s {http_err(client, 400, "400 Bad Request", "'questions' must be strings"); return}
		questions[i] = s
	}
	nc := 1 << uint(n)
	labels := make([]string, nc, context.temp_allocator)
	b: strings.Builder
	strings.builder_init(&b, context.temp_allocator)
	ql: strings.Builder
	strings.builder_init(&ql, context.temp_allocator)
	for q, i in questions do fmt.sbprintf(&ql, "%s%d. %s", i > 0 ? "\n" : "", i + 1, q)
	for i in 0 ..< nc {
		labels[i] = fmt.tprintf("%c", rune('A' + i))
		for bit in 0 ..< n do strings.write_byte(&b, ((i >> uint(n - 1 - bit)) & 1) == 1 ? '1' : '0')
		strings.write_string(&b, "\x00")
	}
	bits := strings.split(strings.to_string(b), "\x00", context.temp_allocator)
	ol: strings.Builder
	strings.builder_init(&ol, context.temp_allocator)
	for i in 0 ..< nc do fmt.sbprintf(&ol, "%s%s: %s", i > 0 ? "\n" : "", labels[i], bits[i])
	prompt := fmt.tprintf("State:\n%s\n\n### MULTI-DECISION\nEvaluate each of the following statements as 0 (False) or 1 (True):\n%s\n\nOptions (binary string corresponding to statements in order):\n%s\n\nReply with exactly one option label.",
		state, strings.to_string(ql), strings.to_string(ol))
	probs, n_prompt, ok := decide(client, tok, be, cfg, prompt, labels)
	if !ok do return
	out: strings.Builder
	strings.builder_init(&out, context.temp_allocator)
	strings.write_string(&out, `{"results":{`)
	for q, qi in questions {
		pt: f64 = 0
		for i in 0 ..< nc do if bits[i][qi] == '1' do pt += probs[i]
		fmt.sbprintf(&out, `%s"%s":%.4f`, qi > 0 ? "," : "", json_escape(q), pt)
	}
	fmt.sbprintf(&out, `}},"usage":{{"prompt_tokens":%d}}}}`, n_prompt)
	http_send(client, "200 OK", "application/json", strings.to_string(out))
}

@(private = "file")
write_vec :: proc(b: ^strings.Builder, v: []f32, normalize: bool) {
	inv: f32 = 1
	if normalize {
		ss: f64 = 0
		for x in v do ss += f64(x) * f64(x)
		if ss > 0 do inv = f32(1.0 / math.sqrt(ss))
	}
	strings.write_byte(b, '[')
	for x, i in v do fmt.sbprintf(b, "%s%.6f", i > 0 ? "," : "", x * inv)
	strings.write_byte(b, ']')
}

@(private = "file")
handle_embeddings :: proc(client: net.TCP_Socket, tok: ^Tokenizer, be: ServeBackend, cfg: ^Serve_Cfg, req: json.Value) {
	if be.prefill_hidden == nil {http_err(client, 501, "501 Not Implemented", "backend does not expose hidden states"); return}
	texts := make([dynamic]string, context.temp_allocator)
	#partial switch v in jget(req, "input") {
	case json.String: append(&texts, string(v))
	case json.Array:
		for x in v {
			s, is_s := jstr(x)
			if !is_s {http_err(client, 400, "400 Bad Request", "'input' must be a string or an array of strings"); return}
			append(&texts, s)
		}
	}
	if len(texts) == 0 {http_err(client, 400, "400 Bad Request", "missing required 'input' field"); return}
	pooling := "last"
	if p, has := jstr(jget(req, "pooling")); has do pooling = p
	if pooling != "last" && pooling != "mean" && pooling != "none" {http_err(client, 400, "400 Bad Request", "'pooling' must be last, mean or none"); return}
	layer := -1
	layer_set := false
	switch lv in jget(req, "layer") {
	case json.String:
		if string(lv) != "platonic" {http_err(client, 400, "400 Bad Request", "'layer' must be an integer or \"platonic\""); return}
		layer, layer_set = be.n_layer / 3, true
	case json.Integer, json.Float:
		layer, layer_set = jint(lv, -1), true
	case json.Null, json.Boolean, json.Array, json.Object:
	}
	if layer >= be.n_layer {http_err(client, 400, "400 Bad Request", fmt.tprintf("'layer' must be below n_layer %d", be.n_layer)); return}
	actual := layer < 0 ? be.n_layer - 1 : layer
	prompt_eol := jbool(jget(req, "prompt_eol"), pooling != "none" && !layer_set)
	normalize := jbool(jget(req, "normalize"), true)

	out: strings.Builder
	strings.builder_init(&out, context.temp_allocator)
	strings.write_string(&out, `{"object":"list","data":[`)
	total := 0
	for text, idx in texts {
		ids: [dynamic]i32
		if prompt_eol do ids = render_user_prompt(tok, cfg, fmt.tprintf("Text: %s\nSummary in one word:", strings.trim_space(text)))
		else do ids = tok_encode(tok, text, add_bos = true)
		defer delete(ids)
		if len(ids) == 0 {http_err(client, 400, "400 Bad Request", "input tokenizes to nothing"); return}
		if cfg.n_ctx > 0 && len(ids) >= cfg.n_ctx {http_err(client, 400, "400 Bad Request", fmt.tprintf("input of %d tokens exceeds n_ctx %d", len(ids), cfg.n_ctx)); return}
		backend_reset(be) // hidden states are computed from position 0; the slot holds a different prompt afterwards
		hidden, n_toks, ok := be.prefill_hidden(be.userdata, ids[:], layer, pooling != "last")
		if !ok || n_toks == 0 {backend_reset(be); http_err(client, 500, "500 Internal Server Error", "hidden-state extraction failed"); return}
		D := len(hidden) / n_toks
		total += len(ids)
		fmt.sbprintf(&out, `%s{{"object":"embedding","index":%d,"n_tokens":%d,"embedding":`, idx > 0 ? "," : "", idx, n_toks)
		switch pooling {
		case "none":
			strings.write_byte(&out, '[')
			for t in 0 ..< n_toks {
				if t > 0 do strings.write_byte(&out, ',')
				write_vec(&out, hidden[t * D:][:D], normalize)
			}
			strings.write_byte(&out, ']')
		case "mean":
			mean := make([]f32, D, context.temp_allocator)
			for t in 0 ..< n_toks do for i in 0 ..< D do mean[i] += hidden[t * D + i]
			for &x in mean do x /= f32(n_toks)
			write_vec(&out, mean, normalize)
		case:
			write_vec(&out, hidden[(n_toks - 1) * D:][:D], normalize)
		}
		strings.write_byte(&out, '}')
	}
	backend_reset(be)
	fmt.sbprintf(&out, `],"model":"%s","layer":%d,"pooling":"%s","usage":{{"prompt_tokens":%d,"total_tokens":%d}}}}`,
		json_escape(cfg.model_name), actual, pooling, total, total)
	http_send(client, "200 OK", "application/json", strings.to_string(out))
}

serve_run :: proc(tok: ^Tokenizer, be: ServeBackend, model_path, host: string, port: int, n_ctx: int = 0, alias: string = "") {
	ip, _ := net.parse_ip4_address(host == "" ? "127.0.0.1" : host)
	ep := net.Endpoint{address = ip, port = port > 0 ? port : 8080}
	lsock, lerr := net.listen_tcp(ep)
	if lerr != nil {
		fmt.eprintfln("serve: failed to bind %s:%d (%v)", host, ep.port, lerr)
		return
	}
	defer net.close(lsock)
	cfg := detect_cfg(tok, model_path, n_ctx, alias)
	cfg.has_logits = be.prefill_logits != nil && be.decode_logits != nil
	_, samp_src := resolve_sampling_defaults(&cfg, true)
	if serve_opts.logit_bias != "" {
		cfg.default_bias = parse_logit_bias_spec(serve_opts.logit_bias)
		fmt.eprintfln("serve: logit-bias active (%d tokens, server default)", len(cfg.default_bias))
	}
	cfg.think_budget = serve_opts.think_budget
	cfg.loop_break = serve_opts.loop_break
	cfg.think_close = cfg.mistral ? "[/THINK]" : "</think>"
	if serve_opts.think_bias != 0 {
		words := serve_opts.think_words != "" ? serve_opts.think_words : DEFAULT_THINK_WORDS
		cfg.think_biases = resolve_think_biases(tok, words, serve_opts.think_bias)
		fmt.eprintfln("serve: think-bias active (%.2f on %d tokens, thinking-only)", serve_opts.think_bias, len(cfg.think_biases))
	}
	if cfg.think_budget > 0 || cfg.loop_break do fmt.eprintfln("serve: think controls active (budget=%d, loop-break=%v)", cfg.think_budget, cfg.loop_break)
	fmt.eprintfln("gojo serve: listening on http://%s:%d (model=%s, vocab=%d, n_ctx=%d, tools=%v, think=%v, arch=%s, sampling=%s)",
		host == "" ? "127.0.0.1" : host, ep.port, cfg.model_name, len(tok.tokens), n_ctx, cfg.style, cfg.has_think, cfg.arch, samp_src)
	if serve_kv_cache_dir != "" {
		if be.kv_save != nil && be.kv_load != nil do fmt.eprintfln("gojo serve: disk prompt-KV cache enabled: %s (prompts >= %d tokens)", serve_kv_cache_dir, KV_MIN_TOKS)
		else do fmt.eprintln("gojo serve: --kv-cache-dir ignored: this backend has no KV snapshot hooks (use --generic)")
	}
	if serve_parallel > 1 {
		if be.batch_step != nil && be.batch_prefill_prefix != nil do fmt.eprintfln("gojo serve: --parallel %d: shared-prefix batched decode available (see `gojo batch-test`); HTTP requests are still handled one at a time", min(serve_parallel, be.batch_max))
		else do fmt.eprintfln("gojo serve: --parallel %d ignored: this backend has no shared-prefix batch hooks (use --generic with a dense attention / ShortConv model)", serve_parallel)
	}

	for {
		client, _, aerr := net.accept_tcp(lsock)
		if aerr != nil do continue
		free_all(context.temp_allocator)
		method, path, body, ok := read_http_request(client)
		if !ok {net.close(client); continue}

		req: json.Value
		if method == "POST" {
			if len(body) == 0 do body = "{}"
			jerr: json.Error
			req, jerr = json.parse(transmute([]u8)body, parse_integers = true, allocator = context.temp_allocator)
			if jerr != nil {
				http_err(client, 400, "400 Bad Request", "invalid json")
				net.close(client)
				continue
			}
		}

		switch {
		case method == "OPTIONS":
			hdr := fmt.tprintf("HTTP/1.1 204 No Content\r\n%sContent-Length: 0\r\nConnection: close\r\n\r\n", CORS)
			_, _ = net.send_tcp(client, transmute([]u8)hdr)
		case method == "GET" && (path == "/health" || path == "/v1/health" || path == "/"):
			http_send(client, "200 OK", "application/json", `{"status":"ok"}`)
		case method == "GET" && (path == "/props" || path == "/v1/props"):
			http_send(client, "200 OK", "application/json", props_json(tok, &cfg, model_path, be.mm))
		case method == "GET" && path == "/lora-adapters":
			http_send(client, "200 OK", "application/json", lora_json())
		case method == "GET" && path == "/slots":
			http_send(client, "200 OK", "application/json", `[]`)
		case method == "GET" && (path == "/v1/models" || path == "/models"):
			http_send(client, "200 OK", "application/json", fmt.tprintf(
				`{{"object":"list","data":[{{"id":"%s","object":"model","created":0,"owned_by":"gojo","meta":{{"n_vocab":%d,"n_ctx_train":%d}}}}]}}`,
				json_escape(cfg.model_name), len(tok.tokens), cfg.n_ctx))
		case method == "POST" && (path == "/v1/chat/completions" || path == "/chat/completions"):
			handle_chat(client, tok, be, &cfg, req)
		case method == "POST" && (path == "/v1/completions" || path == "/completions"):
			handle_completion(client, tok, be, &cfg, req, .Completion)
		case method == "POST" && path == "/completion":
			handle_completion(client, tok, be, &cfg, req, .Native)
		case method == "POST" && path == "/tokenize":
			handle_tokenize(client, tok, &cfg, req)
		case method == "POST" && path == "/detokenize":
			handle_detokenize(client, tok, req)
		case method == "POST" && path == "/nll":
			handle_nll(client, tok, be, req)
		case method == "POST" && path == "/v1/decision":
			handle_decision(client, tok, be, &cfg, req)
		case method == "POST" && path == "/v1/decision/multi":
			handle_decision_multi(client, tok, be, &cfg, req)
		case method == "POST" && (path == "/v1/embeddings" || path == "/embeddings"):
			handle_embeddings(client, tok, be, &cfg, req)
		case:
			http_err(client, 404, "404 Not Found", "not found")
		}
		net.close(client)
	}
}
