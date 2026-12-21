package gojo_core

// Minimal OpenAI-compatible HTTP/1.1 server (`gojo serve`) designed for standalone use
// and drop-in integration with `llama-swap` (/health, /v1/models, /v1/chat/completions).

import "core:encoding/json"
import "core:fmt"
import "core:net"
import "core:path/filepath"
import "core:strings"
import "core:time"

ServeBackend :: struct {
	userdata: rawptr,
	reset:    proc(ud: rawptr),
	prefill:  proc(ud: rawptr, toks: []i32) -> i32,
	decode:   proc(ud: rawptr, tok: i32) -> i32,
}

@(private = "file")
ChatReq :: struct {
	model:      string,
	messages:   []ChatMessage,
	max_tokens: int,
	stream:     bool,
}

@(private = "file")
http_send :: proc(sock: net.TCP_Socket, status, ctype, body: string) {
	resp := fmt.tprintf("HTTP/1.1 %s\r\nContent-Type: %s\r\nContent-Length: %d\r\nConnection: close\r\n\r\n%s",
		status, ctype, len(body), body)
	_, _ = net.send_tcp(sock, transmute([]u8)resp)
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

@(private = "file")
read_http_request :: proc(sock: net.TCP_Socket) -> (method, path, body: string, ok: bool) {
	buf: [dynamic]u8
	defer delete(buf)
	tmp: [4096]u8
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
	end := min(hdr_end + content_len, len(buf))
	body = strings.clone(string(buf[hdr_end:end]), context.temp_allocator)
	return method, path, body, true
}

serve_run :: proc(tok: ^Tokenizer, be: ServeBackend, model_path, host: string, port: int) {
	ip, _ := net.parse_ip4_address(host == "" ? "127.0.0.1" : host)
	ep := net.Endpoint{address = ip, port = port > 0 ? port : 8080}
	lsock, lerr := net.listen_tcp(ep)
	if lerr != nil {
		fmt.eprintfln("serve: failed to bind %s:%d (%v)", host, ep.port, lerr)
		return
	}
	defer net.close(lsock)
	model_name := filepath.base(model_path)
	fmt.eprintfln("gojo serve: listening on http://%s:%d (model=%s, vocab=%d)", host == "" ? "127.0.0.1" : host, ep.port, model_name, len(tok.tokens))

	for {
		client, _, aerr := net.accept_tcp(lsock)
		if aerr != nil do continue
		free_all(context.temp_allocator)
		method, path, body, ok := read_http_request(client)
		if !ok {net.close(client); continue}

		switch {
		case method == "GET" && (path == "/health" || path == "/"):
			http_send(client, "200 OK", "application/json", `{"status":"ok"}`)
		case method == "GET" && path == "/v1/models":
			resp := fmt.tprintf(`{{"object":"list","data":[{{"id":"%s","object":"model"}}]}}`, json_escape(model_name))
			http_send(client, "200 OK", "application/json", resp)
		case method == "POST" && strings.has_prefix(path, "/v1/chat/completions"):
			req: ChatReq
			if jerr := json.unmarshal(transmute([]u8)body, &req, allocator = context.temp_allocator); jerr != nil {
				http_send(client, "400 Bad Request", "application/json", `{"error":"invalid json"}`)
				net.close(client)
				continue
			}
			max_tok := req.max_tokens > 0 ? req.max_tokens : 512
			prompt_str := tok_format_chat(tok, req.messages)
			prompt_ids := tok_encode(tok, prompt_str, add_bos = false)
			defer delete(prompt_ids)
			if len(prompt_ids) == 0 do append(&prompt_ids, max(tok.bos_id, 1))

			t0 := time.tick_now()
			be.reset(be.userdata)
			next_id := be.prefill(be.userdata, prompt_ids[:])
			if req.stream {
				hdr := "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n"
				_, _ = net.send_tcp(client, transmute([]u8)hdr)
				gen_n := 0
				for step in 0 ..< max_tok {
					if tok_is_stop(tok, next_id) do break
					piece := tok_decode_piece(tok, next_id)
					chunk := fmt.tprintf("data: {{\"id\":\"gojo-1\",\"object\":\"chat.completion.chunk\",\"model\":\"%s\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"%s\"}},\"finish_reason\":null}}]}}\n\n",
						json_escape(model_name), json_escape(piece))
					if _, serr := net.send_tcp(client, transmute([]u8)chunk); serr != nil do break
					gen_n += 1
					if step + 1 < max_tok do next_id = be.decode(be.userdata, next_id)
				}
				done := fmt.tprintf("data: {{\"id\":\"gojo-1\",\"object\":\"chat.completion.chunk\",\"model\":\"%s\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"stop\"}}]}}\n\ndata: [DONE]\n\n",
					json_escape(model_name))
				_, _ = net.send_tcp(client, transmute([]u8)done)
				dt := time.duration_seconds(time.tick_since(t0))
				fmt.eprintfln("serve [stream]: %d prompt + %d gen tok in %.2fs (%.1f t/s)", len(prompt_ids), gen_n, dt, dt > 0 ? f64(gen_n) / dt : 0)
			} else {
				out_b: strings.Builder
				strings.builder_init(&out_b, context.temp_allocator)
				gen_n := 0
				for step in 0 ..< max_tok {
					if tok_is_stop(tok, next_id) do break
					strings.write_string(&out_b, tok_decode_piece(tok, next_id))
					gen_n += 1
					if step + 1 < max_tok do next_id = be.decode(be.userdata, next_id)
				}
				content := strings.to_string(out_b)
				resp := fmt.tprintf(`{{"id":"gojo-1","object":"chat.completion","model":"%s","choices":[{{"index":0,"message":{{"role":"assistant","content":"%s"}},"finish_reason":"stop"}}],"usage":{{"prompt_tokens":%d,"completion_tokens":%d,"total_tokens":%d}}}}`,
					json_escape(model_name), json_escape(content), len(prompt_ids), gen_n, len(prompt_ids) + gen_n)
				http_send(client, "200 OK", "application/json", resp)
				dt := time.duration_seconds(time.tick_since(t0))
				fmt.eprintfln("serve: %d prompt + %d gen tok in %.2fs (%.1f t/s)", len(prompt_ids), gen_n, dt, dt > 0 ? f64(gen_n) / dt : 0)
			}
		case:
			http_send(client, "404 Not Found", "application/json", `{"error":"not found"}`)
		}
		net.close(client)
	}
}
