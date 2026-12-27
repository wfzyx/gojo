package gojo_core

// `gojo doctor` / `gojo --doctor`: embedded end-to-end soft-gateway smoke test.
//
// Talks real HTTP to an OpenAI-compatible server over core:net (no curl). Either tests an existing
// server (`--url`, e.g. llama-swap or `gojo serve`) or spawns `<self> serve ...` on a free port,
// waits for /health, runs the checks, and always tears the child down.
//
// Checks: health, /v1/models, chat + clean EOS, thinking, forced tool call, tool-result round-trip, SSE streaming.
// Exit code: 0 when nothing failed, 1 otherwise.

import "core:encoding/json"
import "core:fmt"
import "core:net"
import "core:os"
import "core:strings"
import "core:sys/posix"
import "core:time"

@(private = "file")
Doc_Resp :: struct {
	status:  int,
	body:    string,
	elapsed: f64, // seconds
	ok:      bool,
	err:     string,
}

@(private = "file")
doc_pass, doc_fail: int

@(private = "file")
doc_report :: proc(tag, name, detail: string) {
	fmt.printfln("[%s] %s%s%s", tag, name, detail != "" ? " - " : "", detail)
	switch tag {
	case "PASS": doc_pass += 1
	case "FAIL": doc_fail += 1
	}
}

@(private = "file")
doc_esc :: proc(s: string) -> string {
	b: strings.Builder
	strings.builder_init(&b, context.temp_allocator)
	for c in transmute([]u8)s {
		switch c {
		case '"':  strings.write_string(&b, `\"`)
		case '\\': strings.write_string(&b, `\\`)
		case '\n': strings.write_string(&b, `\n`)
		case '\r': strings.write_string(&b, `\r`)
		case '\t': strings.write_string(&b, `\t`)
		case:
			if c < 0x20 do fmt.sbprintf(&b, "\\u%04x", int(c))
			else do strings.write_byte(&b, c)
		}
	}
	return strings.to_string(b)
}

@(private = "file")
doc_get :: proc(v: json.Value, key: string) -> json.Value {
	if o, ok := v.(json.Object); ok {
		if x, has := o[key]; has do return x
	}
	return nil
}

@(private = "file")
doc_str :: proc(v: json.Value) -> string {
	if s, ok := v.(json.String); ok do return string(s)
	return ""
}

@(private = "file")
doc_idx :: proc(v: json.Value, i: int) -> json.Value {
	if a, ok := v.(json.Array); ok && i < len(a) do return a[i]
	return nil
}

// Decode an HTTP/1.1 chunked body.
@(private = "file")
doc_dechunk :: proc(raw: string) -> string {
	b: strings.Builder
	strings.builder_init(&b, context.temp_allocator)
	rest := raw
	for len(rest) > 0 {
		nl := strings.index(rest, "\r\n")
		if nl < 0 do break
		sz, _ := parse_hex_len(strings.trim_space(rest[:nl]))
		rest = rest[nl + 2:]
		if sz <= 0 || sz > len(rest) {
			if sz > len(rest) do strings.write_string(&b, rest)
			break
		}
		strings.write_string(&b, rest[:sz])
		rest = rest[sz:]
		if strings.has_prefix(rest, "\r\n") do rest = rest[2:]
	}
	return strings.to_string(b)
}

@(private = "file")
parse_hex_len :: proc(s: string) -> (n: int, ok: bool) {
	h := s
	if i := strings.index_byte(h, ';'); i >= 0 do h = h[:i]
	if h == "" do return 0, false
	for c in transmute([]u8)h {
		d: int
		switch c {
		case '0'..='9': d = int(c - '0')
		case 'a'..='f': d = int(c - 'a') + 10
		case 'A'..='F': d = int(c - 'A') + 10
		case: return 0, false
		}
		n = n * 16 + d
	}
	return n, true
}

@(private = "file")
doc_http :: proc(host: string, port: int, method, path, body: string, timeout_s: int) -> (r: Doc_Resp) {
	ip, pok := net.parse_ip4_address(host)
	if !pok {r.err = fmt.tprintf("bad host %q", host); return}
	t0 := time.now()
	sock, derr := net.dial_tcp_from_endpoint(net.Endpoint{address = ip, port = port})
	if derr != nil {r.err = fmt.tprintf("connect: %v", derr); return}
	defer net.close(sock)
	_ = net.set_option(sock, .Receive_Timeout, time.Duration(timeout_s) * time.Second)
	req := fmt.tprintf("%s %s HTTP/1.1\r\nHost: %s:%d\r\nContent-Type: application/json\r\nAccept: */*\r\nContent-Length: %d\r\nConnection: close\r\n\r\n%s",
		method, path, host, port, len(body), body)
	if _, serr := net.send_tcp(sock, transmute([]u8)req); serr != nil {r.err = fmt.tprintf("send: %v", serr); return}
	data: [dynamic]u8
	data.allocator = context.temp_allocator
	buf: [16384]u8
	for {
		n, rerr := net.recv_tcp(sock, buf[:])
		if n > 0 do append(&data, ..buf[:n])
		if rerr != nil || n == 0 {
			if rerr != nil && len(data) == 0 {r.err = fmt.tprintf("recv: %v", rerr); return}
			break
		}
	}
	r.elapsed = time.duration_seconds(time.since(t0))
	raw := string(data[:])
	he := strings.index(raw, "\r\n\r\n")
	if he < 0 {r.err = "malformed HTTP response"; return}
	head := raw[:he]
	r.body = raw[he + 4:]
	sp := strings.index_byte(head, ' ')
	if sp < 0 {r.err = "malformed status line"; return}
	r.status = atoi(head[sp + 1:min(sp + 4, len(head))])
	if strings.contains(strings.to_lower(head, context.temp_allocator), "transfer-encoding: chunked") do r.body = doc_dechunk(r.body)
	r.ok = true
	return
}

@(private = "file")
doc_leaks :: proc(s: string, think_too: bool) -> string {
	markers := []string{"\nuser:", "<|im_start|>", "<|im_end|>", "[INST]", "[/INST]", "[THINK]", "[/THINK]", "<think>", "</think>", "<|eot|>", "<|start|>"}
	for m in markers do if strings.contains(s, m) do return m
	return ""
}

@(private = "file")
doc_parse :: proc(body: string) -> (json.Value, bool) {
	v, err := json.parse(transmute([]u8)body, .JSON, false, context.temp_allocator)
	return v, err == .None
}

@(private = "file")
doc_snip :: proc(s: string) -> string {
	t := s
	if len(t) > 160 do t = t[:160]
	return fmt.tprintf("%q", t)
}

// One chat call. Returns parsed first choice message, finish_reason, completion tokens.
@(private = "file")
Doc_Chat :: struct {
	ok:        bool,
	why:       string,
	content:   string,
	reasoning: string,
	finish:    string,
	msg:       json.Value,
	ntok:      int,
	elapsed:   f64,
}

@(private = "file")
doc_chat :: proc(host: string, port: int, body: string) -> (c: Doc_Chat) {
	r := doc_http(host, port, "POST", "/v1/chat/completions", body, 600)
	c.elapsed = r.elapsed
	if !r.ok {c.why = r.err; return}
	if r.status != 200 {c.why = fmt.tprintf("HTTP %d: %s", r.status, doc_snip(r.body)); return}
	v, pok := doc_parse(r.body)
	if !pok {c.why = fmt.tprintf("invalid JSON: %s", doc_snip(r.body)); return}
	ch := doc_idx(doc_get(v, "choices"), 0)
	c.msg = doc_get(ch, "message")
	c.content = doc_str(doc_get(c.msg, "content"))
	c.reasoning = doc_str(doc_get(c.msg, "reasoning_content"))
	c.finish = doc_str(doc_get(ch, "finish_reason"))
	#partial switch n in doc_get(doc_get(v, "usage"), "completion_tokens") {
	case json.Integer: c.ntok = int(n)
	case json.Float:   c.ntok = int(n)
	}
	c.ok = true
	return
}

@(private = "file")
doc_perf :: proc(c: Doc_Chat) -> string {
	if c.ntok > 0 && c.elapsed > 0 do return fmt.tprintf("%.2fs, %d tok, %.1f tok/s", c.elapsed, c.ntok, f64(c.ntok) / c.elapsed)
	return fmt.tprintf("%.2fs", c.elapsed)
}

@(private = "file")
doc_free_port :: proc() -> (port: int, ok: bool) {
	s, err := net.listen_tcp(net.Endpoint{address = net.IP4_Address{127, 0, 0, 1}, port = 0})
	if err != nil do return
	defer net.close(s)
	ep, eerr := net.bound_endpoint(s)
	if eerr != nil do return
	return ep.port, true
}

@(private = "file")
doc_tail_log :: proc(path: string, n: int = 12) -> string {
	data, err := os.read_entire_file(path, context.temp_allocator)
	if err != nil do return ""
	lines := strings.split_lines(strings.trim_space(string(data)), context.temp_allocator)
	from := max(0, len(lines) - n)
	return strings.join(lines[from:], "\n", context.temp_allocator)
}

// Returns the process exit code.
cmd_doctor :: proc(a: Args) -> int {
	host := "127.0.0.1"
	port: int
	model := a.model
	child: os.Process
	spawned := false
	log_path: string

	if a.doctor_url != "" {
		u := a.doctor_url
		u = strings.trim_prefix(u, "http://")
		u = strings.trim_suffix(u, "/")
		hp := u
		if i := strings.index_byte(hp, '/'); i >= 0 do hp = hp[:i]
		if i := strings.last_index_byte(hp, ':'); i >= 0 {
			host = hp[:i]
			port = atoi(hp[i + 1:])
		} else {
			host = hp
			port = 80
		}
		if host == "localhost" do host = "127.0.0.1"
		fmt.printfln("doctor: testing existing server http://%s:%d", host, port)
	} else {
		p, pok := doc_free_port()
		if !pok {fmt.eprintln("doctor: cannot find a free port"); return 1}
		port = p
		log_path = fmt.tprintf("/tmp/gojo-doctor-%d.log", port)
		lf, lerr := os.open(log_path, {.Write, .Create, .Trunc}, os.Permissions_Read_Write_All)
		if lerr != nil {fmt.eprintfln("doctor: cannot create %s: %v", log_path, lerr); return 1}
		cmd: [dynamic]string
		cmd.allocator = context.temp_allocator
		append(&cmd, os.args[0], "serve", "-m", a.model, "--host", "127.0.0.1", "--port", fmt.tprintf("%d", port))
		append(&cmd, "-c", fmt.tprintf("%d", a.n_ctx > 0 ? a.n_ctx : 4096))
		if a.draft_model != "" do append(&cmd, "-md", a.draft_model)
		if a.generic do append(&cmd, "--generic")
		if a.disable_freehands do append(&cmd, "--disable-freehands")
		if a.device >= 0 do append(&cmd, "--device", fmt.tprintf("%d", a.device))
		if a.gpu_layers >= 0 do append(&cmd, "-ngl", fmt.tprintf("%d", a.gpu_layers))
		if a.mmproj != "" do append(&cmd, "--mmproj", a.mmproj)
		fmt.printfln("doctor: spawning %s (log %s)", strings.join(cmd[:], " ", context.temp_allocator), log_path)
		pr, perr := os.process_start(os.Process_Desc{command = cmd[:], stdout = lf, stderr = lf})
		os.close(lf)
		if perr != nil {fmt.eprintfln("doctor: cannot start server: %v", perr); return 1}
		child = pr
		spawned = true
	}
	defer if spawned {
		posix.kill(posix.pid_t(child.pid), .SIGTERM)
		if _, werr := os.process_wait(child, 10 * time.Second); werr != nil {
			_ = os.process_kill(child) // did not exit on SIGTERM
			_, _ = os.process_wait(child)
		}
	}

	// Wait for /health.
	if spawned {
		t0 := time.now()
		up := false
		for time.duration_seconds(time.since(t0)) < 300 {
			if st, werr := os.process_wait(child, 0); werr == nil && st.exited {
				spawned = false // already reaped
				fmt.printfln("[FAIL] server startup - child exited early (code %d)", st.exit_code)
				fmt.println(doc_tail_log(log_path))
				fmt.println("doctor: 0/1 passed (1 failed)")
				return 1
			}
			r := doc_http(host, port, "GET", "/health", "", 5)
			if r.ok && r.status == 200 {up = true; break}
			time.sleep(250 * time.Millisecond)
		}
		if !up {
			fmt.printfln("[FAIL] server startup - /health not 200 within 300s")
			fmt.println(doc_tail_log(log_path))
			fmt.println("doctor: 0/1 passed (1 failed)")
			return 1
		}
		fmt.printfln("doctor: server up after %.1fs", time.duration_seconds(time.since(t0)))
		for line in strings.split_lines(doc_tail_log(log_path, 40), context.temp_allocator) {
			if strings.contains(line, "freeweights:") do fmt.printfln("  %s", line)
		}
	}

	// 1. Health + models
	{
		r := doc_http(host, port, "GET", "/health", "", 30)
		if r.ok && r.status == 200 do doc_report("PASS", "GET /health", fmt.tprintf("HTTP 200, %.0fms", r.elapsed * 1000))
		else do doc_report("FAIL", "GET /health", r.ok ? fmt.tprintf("HTTP %d", r.status) : r.err)
	}
	{
		r := doc_http(host, port, "GET", "/v1/models", "", 30)
		n := 0
		first := ""
		if r.ok && r.status == 200 {
			if v, pok := doc_parse(r.body); pok {
				if arr, aok := doc_get(v, "data").(json.Array); aok {
					n = len(arr)
					if n > 0 do first = doc_str(doc_get(arr[0], "id"))
				}
			}
		}
		if n >= 1 {
			if model == "" || spawned do model = first
			doc_report("PASS", "GET /v1/models", fmt.tprintf("%d model(s), using %q", n, model))
		} else {
			doc_report("FAIL", "GET /v1/models", r.ok ? fmt.tprintf("HTTP %d, no models: %s", r.status, doc_snip(r.body)) : r.err)
		}
	}
	if model == "" {
		fmt.println("doctor: no model id to test")
		fmt.printfln("doctor: %d/%d passed (%d failed)", doc_pass, doc_pass + doc_fail, doc_fail)
		return 1
	}
	m := doc_esc(model)

	// 2. Basic chat + clean EOS
	{
		name := "chat + clean EOS"
		c := doc_chat(host, port, fmt.tprintf(
			`{{"model":"%s","temperature":0,"max_tokens":256,"stream":false,"messages":[{{"role":"user","content":"Reply with exactly the single word: PONG"}}]}}`, m))
		if !c.ok do doc_report("FAIL", name, c.why)
		else if !strings.contains(strings.to_upper(c.content, context.temp_allocator), "PONG") do doc_report("FAIL", name, fmt.tprintf("no PONG in content %s (finish=%s)", doc_snip(c.content), c.finish))
		else if c.finish != "stop" do doc_report("FAIL", name, fmt.tprintf("finish_reason=%q, want stop; content %s", c.finish, doc_snip(c.content)))
		else if lk := doc_leaks(c.content, true); lk != "" do doc_report("FAIL", name, fmt.tprintf("leaked marker %q in %s", lk, doc_snip(c.content)))
		else do doc_report("PASS", name, fmt.tprintf("%s, %s", doc_snip(c.content), doc_perf(c)))
	}

	// 3. Thinking
	{
		name := "thinking / reasoning"
		c := doc_chat(host, port, fmt.tprintf(
			`{{"model":"%s","temperature":0,"max_tokens":768,"stream":false,"chat_template_kwargs":{{"enable_thinking":true}},"messages":[{{"role":"user","content":"Think step by step: what is 17 * 23? End your final answer with the integer."}}]}}`, m))
		tags := []string{"<think>", "</think>", "[THINK]", "[/THINK]"}
		leak := ""
		if c.ok do for t in tags do if strings.contains(c.content, t) {leak = t; break}
		if !c.ok do doc_report("FAIL", name, c.why)
		else if leak != "" do doc_report("FAIL", name, fmt.tprintf("raw thinking tag %q leaked into content %s", leak, doc_snip(c.content)))
		else if c.finish != "stop" do doc_report("FAIL", name, fmt.tprintf("finish_reason=%q (truncated?); content %s", c.finish, doc_snip(c.content)))
		else if !strings.contains(c.content, "391") do doc_report("FAIL", name, fmt.tprintf("wrong answer, content %s", doc_snip(c.content)))
		else if c.reasoning != "" do doc_report("PASS", name, fmt.tprintf("reasoning %d chars, answer 391 OK, %s", len(c.reasoning), doc_perf(c)))
		else do doc_report("PASS", name, fmt.tprintf("non-thinking model, answer 391 OK, %s", doc_perf(c)))
	}

	// 4. Forced tool call + round-trip
	TOOLS :: `[{"type":"function","function":{"name":"lookup_vault_code","description":"Look up the secret verification code for a vault ID. You MUST call this tool; do not guess.","parameters":{"type":"object","properties":{"vault_id":{"type":"string"}},"required":["vault_id"]}}}]`
	USER4 :: `{"role":"user","content":"What is the secret verification code for vault 'alpha-7'? Use the lookup_vault_code tool."}`
	t1 := doc_chat(host, port, fmt.tprintf(
		`{{"model":"%s","temperature":0,"max_tokens":512,"stream":false,"tools":%s,"messages":[%s]}}`, m, TOOLS, USER4))
	call_id := "call_0"
	call_args := `{"vault_id":"alpha-7"}`
	t1_ok := false
	{
		name := "tool call (turn 1)"
		if !t1.ok do doc_report("FAIL", name, t1.why)
		else {
			calls, _ := doc_get(t1.msg, "tool_calls").(json.Array)
			found := false
			for tc in calls {
				fn := doc_get(tc, "function")
				args_s := doc_str(doc_get(fn, "arguments"))
				if doc_str(doc_get(fn, "name")) != "lookup_vault_code" do continue
				av, aok := doc_parse(args_s)
				if !aok || !strings.contains(args_s, "alpha-7") do continue
				_ = av
				found = true
				call_args = args_s
				if id := doc_str(doc_get(tc, "id")); id != "" do call_id = id
				break
			}
			if t1.finish != "tool_calls" do doc_report("FAIL", name, fmt.tprintf("finish_reason=%q, want tool_calls; content %s", t1.finish, doc_snip(t1.content)))
			else if !found do doc_report("FAIL", name, fmt.tprintf("no valid lookup_vault_code(alpha-7) call; content %s", doc_snip(t1.content)))
			else {
				t1_ok = true
				doc_report("PASS", name, fmt.tprintf("lookup_vault_code%s, %s", call_args, doc_perf(t1)))
			}
		}
	}
	{
		name := "tool round-trip (turn 2)"
		if !t1_ok {
			fmt.printfln("[SKIP] %s - turn 1 did not produce a tool call", name)
		} else {
			asst := fmt.tprintf(`{{"role":"assistant","content":"","tool_calls":[{{"id":"%s","type":"function","function":{{"name":"lookup_vault_code","arguments":"%s"}}}}]}}`,
				doc_esc(call_id), doc_esc(call_args))
			tool := fmt.tprintf(`{{"role":"tool","tool_call_id":"%s","content":"%s"}}`, doc_esc(call_id), doc_esc(`{"vault_id":"alpha-7","code":"GOJO-9173"}`))
			c := doc_chat(host, port, fmt.tprintf(
				`{{"model":"%s","temperature":0,"max_tokens":256,"stream":false,"tools":%s,"messages":[%s,%s,%s]}}`, m, TOOLS, USER4, asst, tool))
			if !c.ok do doc_report("FAIL", name, c.why)
			else if c.finish != "stop" do doc_report("FAIL", name, fmt.tprintf("finish_reason=%q, want stop; content %s", c.finish, doc_snip(c.content)))
			else if !strings.contains(c.content, "GOJO-9173") do doc_report("FAIL", name, fmt.tprintf("code missing from %s", doc_snip(c.content)))
			else if lk := doc_leaks(c.content, true); lk != "" do doc_report("FAIL", name, fmt.tprintf("leaked marker %q in %s", lk, doc_snip(c.content)))
			else do doc_report("PASS", name, fmt.tprintf("%s, %s", doc_snip(c.content), doc_perf(c)))
		}
	}

	// 5. Streaming SSE
	{
		name := "streaming SSE"
		r := doc_http(host, port, "POST", "/v1/chat/completions", fmt.tprintf(
			`{{"model":"%s","temperature":0,"max_tokens":64,"stream":true,"messages":[{{"role":"user","content":"Say hello in 3 words."}}]}}`, m), 600)
		if !r.ok do doc_report("FAIL", name, r.err)
		else if r.status != 200 do doc_report("FAIL", name, fmt.tprintf("HTTP %d: %s", r.status, doc_snip(r.body)))
		else {
			text: strings.Builder
			strings.builder_init(&text, context.temp_allocator)
			chunks, rchars := 0, 0
			done := false
			for line in strings.split_lines(r.body, context.temp_allocator) {
				l := strings.trim_space(line)
				if !strings.has_prefix(l, "data:") do continue
				payload := strings.trim_space(l[5:])
				if payload == "[DONE]" {done = true; continue}
				v, pok := doc_parse(payload)
				if !pok do continue
				chunks += 1
				d := doc_get(doc_idx(doc_get(v, "choices"), 0), "delta")
				strings.write_string(&text, doc_str(doc_get(d, "content")))
				rc := doc_str(doc_get(d, "reasoning_content")) // thinking models may spend all 64 tokens reasoning
				strings.write_string(&text, rc)
				if rc != "" do rchars += len(rc)
			}
			got := strings.to_string(text)
			if chunks == 0 do doc_report("FAIL", name, fmt.tprintf("no data chunks: %s", doc_snip(r.body)))
			else if !done do doc_report("FAIL", name, fmt.tprintf("%d chunks but no data: [DONE]", chunks))
			else if strings.trim_space(got) == "" do doc_report("FAIL", name, fmt.tprintf("%d chunks, empty delta text", chunks))
			else do doc_report("PASS", name, fmt.tprintf("%d chunks, %s%s, %.2fs", chunks, doc_snip(got), rchars > 0 ? " (incl. reasoning deltas)" : "", r.elapsed))
		}
	}

	fmt.printfln("doctor: %d/%d passed (%d failed)", doc_pass, doc_pass + doc_fail, doc_fail)
	return doc_fail == 0 ? 0 : 1
}
