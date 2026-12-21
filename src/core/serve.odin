package gojo_core

// OpenAI / llama-server compatible HTTP/1.1 server (`gojo serve`), meant as a drop-in for
// `llama-server` behind llama-swap or direct clients.
//
// Endpoints: /health, /props, /v1/models, /v1/chat/completions (tools, streaming, reasoning_content),
//            /v1/completions, /completion, /tokenize, /detokenize.
// Decoding is greedy (the backends only expose argmax); sampling params are accepted and ignored.
// Multimodal (--mmproj): image_url / image / input_audio / audio_url content parts are encoded through the
// ServeMM callbacks and injected as continuous embeddings (MM_Embed_Span). Without a ServeMM, image parts
// are replaced by "[image]".

import "core:encoding/base64"
import "core:encoding/json"
import "core:os"
import "core:fmt"
import "core:net"
import "core:path/filepath"
import "core:strings"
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
	mm:       ServeMM,
	n_embd:   int, // embedding width expected by prefill_embeds (validates encoder output)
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
MM_SENT_OPEN :: "\x01MM"
@(private = "file")
MM_SENT_CLOSE :: "\x02"

@(private = "file")
Tool_Style :: enum {
	None,
	Hermes,   // <tool_call>{"name":..,"arguments":{..}}</tool_call>          (Qwen2.5 / Qwen3)
	Qwen_XML, // <tool_call><function=n><parameter=k>v</parameter></function></tool_call> (Qwen3.5)
	LFM,      // <|tool_call_start|>[fn(a=1, b="x")]<|tool_call_end|>          (LFM2.x)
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
	data, err := json.marshal(v, {}, context.temp_allocator)
	if err != nil do return "null"
	return string(data)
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

@(private = "file")
render_tool_call :: proc(b: ^strings.Builder, cfg: ^Serve_Cfg, fn: json.Value) {
	name, _ := jstr(jget(fn, "name"))
	args := call_args(fn)
	switch cfg.style {
	case .LFM:
		fmt.sbprintf(b, "%s[%s(", cfg.tool_start, name)
		first := true
		for k, v in args {
			if !first do strings.write_string(b, ", ")
			first = false
			fmt.sbprintf(b, "%s=", k)
			py_value(b, v)
		}
		fmt.sbprintf(b, ")]%s", cfg.tool_end)
	case .Qwen_XML:
		fmt.sbprintf(b, "<tool_call>\n<function=%s>\n", name)
		for k, v in args {
			s, is_s := jstr(v)
			fmt.sbprintf(b, "<parameter=%s>\n%s\n</parameter>\n", k, is_s ? s : jmarshal(v))
		}
		strings.write_string(b, "</function>\n</tool_call>")
	case .Hermes, .None:
		obj := make(json.Object, allocator = context.temp_allocator)
		obj["name"] = json.String(name)
		obj["arguments"] = args == nil ? json.Object{} : json.Value(args)
		fmt.sbprintf(b, "<tool_call>\n%s\n</tool_call>", jmarshal(obj))
	}
}

@(private = "file")
tools_system_block :: proc(b: ^strings.Builder, cfg: ^Serve_Cfg, tools: json.Array) {
	switch cfg.style {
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
	case .Hermes, .None:
		strings.write_string(b, "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n" +
			"You are provided with function signatures within <tools></tools> XML tags:\n<tools>")
		for t in tools do fmt.sbprintf(b, "\n%s", jmarshal(t))
		strings.write_string(b, "\n</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n" +
			"<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>")
	}
}

@(private = "file")
render_chat :: proc(tok: ^Tokenizer, cfg: ^Serve_Cfg, msgs: json.Array, tools: json.Array, enable_thinking: bool) -> string {
	use_tools := len(tools) > 0 && cfg.style != .None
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
		if cfg.lfm3 && role == "assistant" {
			strings.write_string(&b, "<|im_start|>assistant\n<think>")
			if i > last_user {
				if r, ok := jstr(jget(m, "reasoning_content")); ok do strings.write_string(&b, r)
			}
			strings.write_string(&b, "</think>")
			if idx := strings.last_index(content, "</think>"); idx >= 0 do content = strings.trim_space(content[idx + len("</think>"):])
			strings.write_string(&b, content)
			for c, ci in calls {
				if ci > 0 do strings.write_string(&b, "\n\n")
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

@(private = "file")
is_json_string :: proc(v: json.Value) -> bool {
	_, ok := v.(json.String)
	return ok
}

@(private = "file")
parse_tool_block :: proc(cfg: ^Serve_Cfg, text: string, tools: json.Array, out: ^[dynamic]Tool_Call) -> bool {
	switch cfg.style {
	case .LFM: return parse_lfm_calls(text, out)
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
Mode :: enum {Content, Reasoning, Tool}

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
	content:     strings.Builder,
	reasoning:   strings.Builder,
	tool_blocks: [dynamic]string,
	client:      net.TCP_Socket,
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
		if sp.mode == .Tool {
			if i := strings.index(sp.pend, cfg.tool_end); i >= 0 {
				append(&sp.tool_blocks, sp.pend[:i])
				sp.pend = sp.pend[i + len(cfg.tool_end):]
				sp.mode = .Content
				continue
			}
			if final {
				append(&sp.tool_blocks, sp.pend)
				sp.pend = ""
			}
			return
		}
		// Content / Reasoning: find the earliest marker.
		pats: [8]string
		n := 0
		if !sp.raw && cfg.has_think {
			pats[n] = sp.mode == .Reasoning ? "</think>" : "<think>"; n += 1
			if sp.mode == .Content {pats[n] = "</think>"; n += 1}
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
			case m == "<think>":   sp.mode = .Reasoning
			case m == "</think>":  sp.mode = .Content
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
Gen_Req :: struct {
	format:        Out_Format,
	max_tok:       int,
	stops:         []string,
	stream:        bool,
	include_usage: bool,
	tools:         json.Array,
	start_think:   bool,
}

@(private = "file")
generate :: proc(client: net.TCP_Socket, tok: ^Tokenizer, be: ServeBackend, cfg: ^Serve_Cfg, rq: Gen_Req, prompt_ids: []i32, spans: []MM_Embed_Span = nil) {
	req_counter += 1
	sp := Splitter{
		cfg = cfg, format = rq.format, raw = rq.format != .Chat, stream = rq.stream, client = client,
		tools_on = len(rq.tools) > 0 && cfg.style != .None && rq.format == .Chat,
		stops = rq.stops, created = time.now()._nsec / 1_000_000_000,
		mode = rq.start_think ? .Reasoning : .Content,
	}
	sp.tool_blocks.allocator = context.temp_allocator
	sp.id = fmt.tprintf("%s-%d", rq.format == .Chat ? "chatcmpl-gojo" : "cmpl-gojo", req_counter)
	strings.builder_init(&sp.content, context.temp_allocator)
	strings.builder_init(&sp.reasoning, context.temp_allocator)

	t0 := time.tick_now()
	be.reset(be.userdata)
	next_id: i32
	if len(spans) > 0 && be.prefill_embeds != nil do next_id = be.prefill_embeds(be.userdata, prompt_ids, spans)
	else do next_id = be.prefill(be.userdata, prompt_ids)
	t_pf := time.tick_since(t0)

	if rq.stream {
		hdr := fmt.tprintf("HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n%sConnection: close\r\n\r\n", CORS)
		_, _ = net.send_tcp(client, transmute([]u8)hdr)
		if rq.format == .Chat {
			sse(&sp, fmt.tprintf(`{{"id":"%s","object":"chat.completion.chunk","created":%d,"model":"%s","choices":[{{"index":0,"delta":{{"role":"assistant","content":null}},"finish_reason":null}}]}}`,
				sp.id, sp.created, json_escape(cfg.model_name)))
		}
	}

	gen_n := 0
	finish := "length"
	for step in 0 ..< rq.max_tok {
		if tok_is_stop(tok, next_id) {finish = "stop"; break}
		on_piece(&sp, tok_decode_piece(tok, next_id))
		gen_n += 1
		if sp.stopped {finish = "stop"; break}
		if sp.dead do break
		if step + 1 < rq.max_tok do next_id = be.decode(be.userdata, next_id)
	}
	process(&sp, true)

	calls: [dynamic]Tool_Call
	calls.allocator = context.temp_allocator
	for blk in sp.tool_blocks {
		if !parse_tool_block(cfg, blk, rq.tools, &calls) {
			fmt.eprintfln("serve: unparsable tool call block: %s", blk)
			emit(&sp, .Content, blk)
		}
	}
	if len(calls) > 0 do finish = "tool_calls"

	dt := time.duration_seconds(time.tick_since(t0))
	dt_pf := time.duration_seconds(t_pf)
	defer fmt.eprintfln("serve%s: %d prompt (%.2fs) + %d gen tok in %.2fs (%.1f t/s) finish=%s calls=%d",
		rq.stream ? " [stream]" : "", len(prompt_ids), dt_pf, gen_n, dt,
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
	enable_thinking := jbool(jget(kw, "enable_thinking"), true)

	be_local := be
	mmr := MM_Req{be = &be_local}
	mmr.items.allocator = context.temp_allocator
	has_mm := be.mm.has_vision || be.mm.has_audio
	if has_mm do mm_req = &mmr
	prompt_str := render_chat(tok, cfg, msgs, tools, enable_thinking)
	mm_req = nil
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
	return fmt.tprintf(
		`{{"default_generation_settings":{{"id":0,"id_task":-1,"n_ctx":%d,"speculative":false,"is_processing":false,"params":{{"n_predict":-1,"temperature":0,"top_k":1,"top_p":1,"min_p":0,"seed":-1,"stream":true}}}},` +
		`"total_slots":1,"model_path":"%s","model_alias":"%s","chat_template":"%s","chat_template_caps":{{"supports_preserve_reasoning":%v,"supports_reasoning_effort":%v}},` +
		`"modalities":{{"vision":%v,"audio":%v}},"bos_token":"%s","eos_token":"%s","build_info":"gojo"}}`,
		cfg.n_ctx > 0 ? cfg.n_ctx : 4096, json_escape(model_path), json_escape(cfg.model_name), json_escape(cfg.template),
		cfg.lfm3, strings.contains(cfg.template, "reasoning_effort"), mm.has_vision, mm.has_audio,
		json_escape(tok_text(tok, tok.bos_id)), json_escape(tok_text(tok, tok.eos_id)))
}

@(private = "file")
detect_cfg :: proc(tok: ^Tokenizer, model_path: string, n_ctx: int, alias: string = "") -> Serve_Cfg {
	cfg := Serve_Cfg{model_name = strings.clone(filepath.base(model_path)), n_ctx = n_ctx}
	if alias != "" do cfg.model_name = strings.clone(alias)
	if g, ok := gguf_open(model_path); ok {
		if v, has := g.kv["tokenizer.chat_template"]; has {
			if s, is_s := v.(string); is_s do cfg.template = strings.clone(s)
		}
		gguf_close(&g)
	}
	has :: proc(tok: ^Tokenizer, s: string) -> bool {_, ok := tok.token_to_id[s]; return ok}
	cfg.chatml = has(tok, "<|im_start|>")
	if has(tok, "<|startoftext|>") do cfg.bos = "<|startoftext|>"
	t := cfg.template
	cfg.lfm3 = strings.contains(t, "preserve_thinking")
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
	switch {
	case cfg.lfm3:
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
	fmt.eprintfln("gojo serve: listening on http://%s:%d (model=%s, vocab=%d, n_ctx=%d, tools=%v, think=%v)",
		host == "" ? "127.0.0.1" : host, ep.port, cfg.model_name, len(tok.tokens), n_ctx, cfg.style, cfg.has_think)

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
		case:
			http_err(client, 404, "404 Not Found", "not found")
		}
		net.close(client)
	}
}
