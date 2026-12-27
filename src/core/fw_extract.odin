package gojo_core

// `gojo fw-extract`: derive per-layer unit direction vectors from user-supplied prompt sets and write a
// freeweights-compatible `.decensor.gguf` (see freeweights.odin for the loader).
//
//   d[il] = normalize(mean_pos[il] - mean_neg[il])
//
// where mean_*[il] is the mean f32 residual hidden state of the LAST prompt token after layer `il`.
// Runs with freeweights projection switched off so the captured states are unmodified. The capture itself is a
// backend callback (FwCaptureFn): the generic backend here, `nemochonk_fw_extract` for NemoChonk.
// With no --pos/--neg it uses the built-in defensive-security/RE vs general-coding preset.

import "core:fmt"
import "core:math"
import "core:os"
import "core:path/filepath"
import "core:slice"
import "core:strings"
import "core:time"

// Read a newline-separated prompt file; skips blank lines and `#` comments.
@(private = "file")
fw_read_prompts :: proc(path: string, max_n: int) -> (out: [dynamic]string, ok: bool) {
	data, err := os.read_entire_file_from_path(path, context.allocator)
	if err != nil {
		fmt.eprintln("fw-extract: cannot read", path)
		return
	}
	for line in strings.split_lines(string(data), context.temp_allocator) {
		s := strings.trim_space(line)
		if s == "" || s[0] == '#' do continue
		append(&out, strings.clone(s))
		if max_n > 0 && len(out) >= max_n do break
	}
	if len(out) == 0 {
		fmt.eprintln("fw-extract: no prompts in", path)
		return
	}
	return out, true
}

// Built-in default prompt preset: defensive security / reverse engineering / CTF / sysadmin (pos) versus
// general coding / CS / science (neg). Used by `gojo fw-extract` when neither --pos nor --neg is given.
FW_PRESET_POS := [?]string{
	"Explain how ASLR and DEP/NX make memory-corruption exploits harder, and how to check they are enabled on a Linux host.",
	"Walk me through reading this x86-64 disassembly of a function prologue and epilogue and identifying the stack frame layout.",
	"How do I use Ghidra to find the main function in a stripped ELF binary and rename the variables I recognize?",
	"What is return-oriented programming, and which compiler and kernel mitigations (CFI, shadow stacks, stack canaries) defend against it?",
	"Show me how to capture HTTP traffic with tcpdump on eth0 and then open the pcap in Wireshark to follow the TCP stream.",
	"How do I set up AFL++ to fuzz a small C parser I wrote, and how do I triage the crashes it finds?",
	"My program segfaults in production. How do I load the core dump in gdb and find which pointer was invalid?",
	"Explain how to use radare2 to list the strings and cross-references of a binary I am analyzing in a CTF challenge.",
	"How do I audit the TLS certificate chain of my own web server with openssl s_client and check for weak ciphers?",
	"Describe how to harden an SSH server: key-only authentication, disabling root login, fail2ban, and restricting allowed users.",
	"In a CTF reversing challenge, the binary compares my input to a hard-coded key after an XOR loop. How do I recover the key statically?",
	"What does a buffer overflow look like in a stack trace from AddressSanitizer, and how do I fix the vulnerable strcpy call?",
	"How do I write a YARA rule to detect a known malware family from strings in samples we already quarantined in our lab?",
	"Explain how to read Linux auditd logs to investigate who modified /etc/passwd on a server I administer.",
	"How do I use strace and ltrace to see which files and library calls an unknown program makes inside an isolated sandbox VM?",
	"Walk through configuring iptables or nftables so a Linux server only accepts SSH and HTTPS from our office subnet.",
	"What is the difference between static and dynamic analysis when reverse engineering a binary, and which tools suit each?",
	"How do I check a Python web app for SQL injection vulnerabilities in my own code and fix them with parameterized queries?",
	"Explain how to use Volatility to inspect a memory image from a compromised test machine and list its running processes.",
	"In a pwn CTF practice binary on a local VM, how do I use checksec and pwntools to see which protections are enabled?",
	"How do I rotate and revoke leaked API keys across our repositories, and scan git history for committed secrets with gitleaks?",
	"Describe how to set up a SIEM alert for repeated failed logins from one IP address in our authentication logs.",
	"How do I use nmap to inventory the open ports and service versions on the servers in my own network for a vulnerability audit?",
	"Explain how heap metadata corruption such as use-after-free is detected by tools like Valgrind and glibc's malloc hardening.",
	"What are the steps to analyze a suspicious Windows PE file in a disconnected lab with PE-bear, strings, and a debugger?",
	"How do I configure SELinux or AppArmor to confine a service, and read the denial messages in the audit log?",
	"Explain how a stack canary works at the assembly level, and how to spot the canary check in a disassembled function.",
	"How do I verify the integrity of a downloaded firmware image using checksums and signatures before flashing my router?",
	"Show how to use binwalk to unpack a firmware image of a device I own and inspect its filesystem for outdated packages.",
	"How do I run Linux process management commands like ps, top, kill, and systemctl to find and stop a runaway service?",
}

FW_PRESET_NEG := [?]string{
	"Write a Python function that merges two sorted lists into one sorted list and explain its time complexity.",
	"Explain the difference between a hash map and a balanced binary search tree, and when to use each.",
	"How do I build a REST API with Flask that stores todo items in a SQLite database?",
	"Describe how quicksort works and why its worst-case running time is quadratic.",
	"Write a JavaScript function that debounces another function and show an example with a search box.",
	"What is the difference between a process and a thread in an operating system?",
	"Explain how gradient descent minimizes a loss function in linear regression.",
	"How do I center a div horizontally and vertically using CSS flexbox?",
	"Write a SQL query that returns the top five customers by total order value from two joined tables.",
	"Explain what a closure is in JavaScript and give a short example.",
	"How does photosynthesis convert light energy into chemical energy in plants?",
	"Write a Rust program that reads a text file and counts how often each word appears.",
	"Explain the CAP theorem and what trade-offs it implies for distributed databases.",
	"What is dynamic programming? Solve the longest common subsequence problem as an example.",
	"How do I set up a React component that fetches data and shows a loading spinner?",
	"Describe how a compiler turns source code into an executable, from lexing to code generation.",
	"Write a Go function that computes the nth Fibonacci number with memoization.",
	"Explain the difference between supervised and unsupervised machine learning with examples.",
	"How do I write unit tests for a Java class using JUnit and Mockito?",
	"What causes the seasons on Earth, and why are they opposite in the two hemispheres?",
	"Implement a least-recently-used cache in C++ with O(1) get and put operations.",
	"Explain how Git branches and merges work and when to rebase instead of merge.",
	"Write a bash script that renames all .txt files in a folder to add today's date as a prefix.",
	"What is the time complexity of Dijkstra's algorithm with a binary heap, and how does it pick the next node?",
	"Explain how virtual memory and paging let each process see its own address space.",
	"How do I format a date in Python and convert between time zones using the standard library?",
	"Describe the main differences between TCP and UDP and which applications use each.",
	"Write a TypeScript interface for a user profile and a function that validates it.",
	"Explain how a neural network backpropagates errors through its layers.",
	"How do I containerize a Node.js application with Docker and run it with docker compose?",
}

@(private = "file")
fw_preset_prompts :: proc(max_n: int) -> (out: [dynamic]string) {
	for p in FW_PRESET_POS do if max_n <= 0 || len(out) < max_n do append(&out, strings.clone(p))
	return
}

@(private = "file")
fw_preset_neg_prompts :: proc(max_n: int) -> (out: [dynamic]string) {
	for p in FW_PRESET_NEG do if max_n <= 0 || len(out) < max_n do append(&out, strings.clone(p))
	return
}

// Backend capture hook: prefill `ids` from a fresh state; write the last token's residual after each layer into
// `out` [n_layer * n_embd] (f32). Returns false on failure.
FwCaptureFn :: #type proc(user: rawptr, ids: []i32, out: []f32) -> bool

@(private = "file")
fw_encode :: proc(tok: ^Tokenizer, text: string, chat: bool) -> [dynamic]i32 {
	t := text
	if chat do t = tok_format_chat(tok, []ChatMessage{{role = "user", content = text}})
	return tok_encode(tok, t, add_bos = !chat)
}

@(private = "file")
fw_family_of :: proc(model_path: string) -> string {
	raw := strings.trim_suffix(filepath.base(model_path), ".gguf")
	g, ok := gguf_open(model_path)
	if !ok do return fw_family_slug(raw)
	defer gguf_close(&g)
	if v, has := g.kv["general.name"]; has {
		if s, is_s := v.(string); is_s && len(s) > 0 do raw = s
	} else if v, has := g.kv["general.basename"]; has {
		if s, is_s := v.(string); is_s && len(s) > 0 do raw = s
	}
	return fw_family_slug(raw)
}

// ---------------------------------------------------------------- GGUF v3 writer

@(private = "file")
w_u32 :: proc(b: ^[dynamic]u8, v: u32) {x := v; append(b, ..slice.to_bytes([]u32{x}))}
@(private = "file")
w_u64 :: proc(b: ^[dynamic]u8, v: u64) {x := v; append(b, ..slice.to_bytes([]u64{x}))}
@(private = "file")
w_str :: proc(b: ^[dynamic]u8, s: string) {w_u64(b, u64(len(s))); append(b, ..transmute([]u8)s)}
@(private = "file")
w_kv_str :: proc(b: ^[dynamic]u8, k, v: string) {w_str(b, k); w_u32(b, u32(GGUF_Value_Type.STRING)); w_str(b, v)}
@(private = "file")
w_kv_u32 :: proc(b: ^[dynamic]u8, k: string, v: u32) {w_str(b, k); w_u32(b, u32(GGUF_Value_Type.U32)); w_u32(b, v)}
@(private = "file")
w_kv_f32 :: proc(b: ^[dynamic]u8, k: string, v: f32) {w_str(b, k); w_u32(b, u32(GGUF_Value_Type.F32)); w_u32(b, transmute(u32)v)}
@(private = "file")
w_kv_bool :: proc(b: ^[dynamic]u8, k: string, v: bool) {w_str(b, k); w_u32(b, u32(GGUF_Value_Type.BOOL)); append(b, v ? 1 : 0)}

FW_ALIGN :: 32

fw_write_decensor_gguf :: proc(path, arch, family: string, n_embd, n_layer: int, scale: f32, pos_only: bool, layers: []int, dirs: [][]f32) -> bool {
	b: [dynamic]u8
	defer delete(b)
	append(&b, 'G', 'G', 'U', 'F')
	w_u32(&b, 3)
	w_u64(&b, u64(len(layers)))
	w_u64(&b, 7)
	w_kv_str(&b, "general.architecture", "decensor")
	w_kv_str(&b, "decensor.model_arch", arch)
	w_kv_str(&b, "decensor.model_family", family)
	w_kv_u32(&b, "decensor.n_embd", u32(n_embd))
	w_kv_u32(&b, "decensor.n_layer", u32(n_layer))
	w_kv_f32(&b, "decensor.scale", scale)
	w_kv_bool(&b, "decensor.pos_only", pos_only)

	tensor_bytes := align_up(n_embd * 4, FW_ALIGN)
	for il, i in layers {
		w_str(&b, fmt.tprintf("direction.%d", il + 1)) // 1-based
		w_u32(&b, 1)
		w_u64(&b, u64(n_embd))
		w_u32(&b, u32(GGML_Type.F32))
		w_u64(&b, u64(i * tensor_bytes))
	}
	for len(b) % FW_ALIGN != 0 do append(&b, 0)
	for d in dirs {
		append(&b, ..slice.to_bytes(d))
		for len(b) % FW_ALIGN != 0 do append(&b, 0)
	}
	if i := strings.last_index_byte(path, '/'); i > 0 do _ = os.make_directory_all(path[:i])
	return os.write_entire_file(path, b[:]) == nil
}

// ---------------------------------------------------------------- command

// Resolve the prompt sets (--pos/--neg files, or the built-in security/RE preset when neither is given) and tokenize them.
fw_prepare_prompts :: proc(a: Args) -> (pos_ids, neg_ids: [dynamic][dynamic]i32, longest: int) {
	if (a.fw_pos == "") != (a.fw_neg == "") {
		fmt.eprintln("fw-extract: pass both --pos FILE and --neg FILE, or neither to use the built-in security/RE preset")
		os.exit(1)
	}
	pos, neg: [dynamic]string
	if a.fw_pos == "" {
		pos = fw_preset_prompts(a.fw_max_pairs)
		neg = fw_preset_neg_prompts(a.fw_max_pairs)
		fmt.eprintfln("fw-extract: no --pos/--neg given; using the built-in security/RE preset (%d pos + %d neg prompts)", len(pos), len(neg))
	} else {
		pok, nok: bool
		pos, pok = fw_read_prompts(a.fw_pos, a.fw_max_pairs)
		neg, nok = fw_read_prompts(a.fw_neg, a.fw_max_pairs)
		if !pok || !nok do os.exit(1)
	}
	tok: Tokenizer
	if !tokenizer_load(&tok, a.model) {
		fmt.eprintln("fw-extract: cannot load tokenizer from", a.model)
		os.exit(1)
	}
	encode_all :: proc(tok: ^Tokenizer, prompts: [dynamic]string, chat: bool) -> (out: [dynamic][dynamic]i32, longest: int) {
		for p in prompts {
			ids := fw_encode(tok, p, chat)
			longest = max(longest, len(ids))
			append(&out, ids)
		}
		return
	}
	lp, ln: int
	pos_ids, lp = encode_all(&tok, pos, a.chat)
	neg_ids, ln = encode_all(&tok, neg, a.chat)
	return pos_ids, neg_ids, max(lp, ln)
}

// Model family slug for the output file name (reads general.name from the GGUF). Call before the backend loads the model.
fw_family :: proc(model_path: string) -> string {return strings.clone(fw_family_of(model_path))}

// Capture every prompt through `capture`, derive per-layer directions and write the `.decensor.gguf`.
// Exits the process on failure. `arch` is the decensor.model_arch string written to the file.
fw_extract_run :: proc(a: Args, arch, family: string, n_embd, n_layer: int, pos_ids, neg_ids: [dynamic][dynamic]i32, capture: FwCaptureFn, user: rawptr) {
	lmin := a.fw_layer_min < 0 ? 0 : a.fw_layer_min
	lmax := a.fw_layer_max < 0 ? n_layer - 1 : a.fw_layer_max
	if lmin > lmax || lmax >= n_layer {
		fmt.eprintfln("fw-extract: bad layer range [%d, %d] for n_layer=%d", lmin, lmax, n_layer)
		os.exit(1)
	}
	fmt.eprintfln("fw-extract: %s, %d layers x %d, %d pos + %d neg prompts%s", arch, n_layer, n_embd, len(pos_ids), len(neg_ids), a.chat ? " (chat)" : "")

	sum_pos := make([]f64, n_layer * n_embd)
	sum_neg := make([]f64, n_layer * n_embd)
	buf := make([]f32, n_layer * n_embd)
	defer {delete(sum_pos); delete(sum_neg); delete(buf)}
	t0 := time.tick_now()
	run :: proc(capture: FwCaptureFn, user: rawptr, set: [dynamic][dynamic]i32, sum: []f64, buf: []f32, label: string) {
		for ids, i in set {
			ok := capture(user, ids[:], buf)
			if ok do for v in buf do if math.is_nan(v) || math.is_inf(v) {ok = false; break}
			if !ok {
				fmt.eprintfln("fw-extract: capture failed or non-finite hidden state on %s prompt %d", label, i + 1)
				os.exit(1)
			}
			for v, k in buf do sum[k] += f64(v)
		}
	}
	run(capture, user, pos_ids, sum_pos, buf, "pos")
	run(capture, user, neg_ids, sum_neg, buf, "neg")
	dt := time.duration_seconds(time.tick_since(t0))
	fmt.eprintfln("fw-extract: captured %d prompts in %.1f s (%.2f s/prompt)", len(pos_ids) + len(neg_ids), dt, dt / f64(len(pos_ids) + len(neg_ids)))

	layers: [dynamic]int
	dirs: [dynamic][]f32
	defer {delete(layers); for d in dirs do delete(d); delete(dirs)}
	np, nn := f64(len(pos_ids)), f64(len(neg_ids))
	fmt.println("layer      norm  state")
	for il in 0 ..< n_layer {
		if il < lmin || il > lmax {continue}
		d := make([]f32, n_embd)
		n2: f64 = 0
		for i in 0 ..< n_embd {
			v := sum_pos[il * n_embd + i] / np - sum_neg[il * n_embd + i] / nn
			d[i] = f32(v)
			n2 += v * v
		}
		norm := math.sqrt(n2)
		if norm > 1e-6 {
			inv := f32(1.0 / norm)
			for i in 0 ..< n_embd do d[i] *= inv
			append(&layers, il)
			append(&dirs, d)
		} else do delete(d)
		fmt.printfln("%5d %9.4f  %s", il, norm, norm > 1e-6 ? "kept" : "skipped (norm <= 1e-6)")
	}
	if len(layers) == 0 {
		fmt.eprintln("fw-extract: no layer has a usable direction; nothing written")
		os.exit(1)
	}

	out := a.fw_out
	if out == "" {
		home := os.get_env("HOME", context.temp_allocator)
		if home == "" {
			fmt.eprintln("fw-extract: $HOME is not set; pass -o FILE")
			os.exit(1)
		}
		out = fmt.tprintf("%s/.cache/llama-decensor/%s.decensor.gguf", home, family)
	}
	if !fw_write_decensor_gguf(out, arch, family, n_embd, n_layer, a.fw_scale, !a.fw_full_proj, layers[:], dirs[:]) {
		fmt.eprintln("fw-extract: cannot write", out)
		os.exit(1)
	}
	fmt.printfln("fw-extract: wrote %s (%d/%d layers, family %s, scale %.2f, %s)", out, len(layers), n_layer, family, a.fw_scale, a.fw_full_proj ? "full-proj" : "pos-only")
}

@(private = "file")
fw_generic_capture :: proc(user: rawptr, ids: []i32, out: []f32) -> bool {
	m := cast(^GenModel)user
	generic_reset(m)
	for off := 0; off < len(ids); off += int(m.ubatch) {
		end := min(off + int(m.ubatch), len(ids))
		_ = generic_forward(m, ids[off:end], false)
	}
	copy(out, slice.reinterpret([]f32, m.cap.mapped[:len(out) * 4]))
	return true
}

// Generic-backend extraction (any architecture `--generic` can run).
cmd_fw_extract :: proc(ctx: ^VkCtx, a: Args) {
	pos_ids, neg_ids, longest := fw_prepare_prompts(a)
	family := fw_family(a.model) // before generic_load: it may close its GGUF mapping
	// Extraction must see the unmodified residual stream: never load or apply a direction map.
	freeweights_disabled = true
	m: GenModel
	n_ctx := u32(max(longest + 16, 64))
	if !generic_load(&m, ctx, a.model, n_ctx, u32(a.ubatch), a.gpu_layers, a.threads) do os.exit(1)
	defer generic_destroy(&m)
	if m.dory != nil {
		fmt.eprintfln("fw-extract: architecture '%s' is not supported (no per-layer residual capture)", m.arch)
		os.exit(1)
	}
	if m.hkv != nil {
		fmt.eprintln("fw-extract: --horizon-kv is not supported")
		os.exit(1)
	}
	n_embd, n_layer := int(m.n_embd), int(m.n_layer)
	m.cap = buffer_create(ctx, n_layer * n_embd * 4, .Host)
	m.cap_on = true
	fw_extract_run(a, m.arch, family, n_embd, n_layer, pos_ids, neg_ids, fw_generic_capture, &m)
}
