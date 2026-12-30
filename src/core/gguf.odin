package gojo_core

// Minimal GGUF v3 reader: mmaps the file, parses metadata + tensor infos.
// Tensor data stays in the mapping and is streamed straight into device memory.

import "core:fmt"
import "core:os"
import "core:strings"
import "core:sys/posix"

GGML_Type :: enum u32 {
	F32  = 0,
	F16  = 1,
	Q4_0 = 2,
	Q4_1 = 3,
	Q5_0 = 6,
	Q5_1 = 7,
	Q8_0 = 8,
	Q8_1 = 9,
	Q2_K = 10,
	Q3_K = 11,
	Q4_K = 12,
	Q5_K = 13,
	Q6_K = 14,
	Q8_K = 15,
	IQ2_XXS = 16,
	IQ2_XS  = 17,
	IQ3_XXS = 18,
	IQ1_S   = 19,
	IQ4_NL = 20,
	IQ3_S  = 21,
	IQ2_S   = 22,
	IQ4_XS = 23,
	I8     = 24,
	I16    = 25,
	I32    = 26,
	I64    = 27,
	IQ1_M  = 29,
	BF16   = 30,
	MXFP4  = 39,
	NVFP4  = 40,
	Q1_0   = 41,
	Q2_0   = 42,
	F8_E4M3 = 43, // OCP E4M3, one byte a value, no block scale (a weight's scales live in companion tensors)
	// Magnitude Elastic Matryoshka SignSwap trellis (EQ1..EQ8): 256 weights per block, private 10100 + bits id space.
	// [UE4M3 scale | ceil(10 p / 8) B packed 10-bit init states | p planes x 32 B MSB-first 4-bit symbols]; EQ6 / EQ8 append
	// [UE4M3 relative scale | 128 B 4-bit residual] to the 2 / 4 plane block (10105 / 10107 are reserved for EQ5 / EQ7).
	Elastic1 = 10101,
	Elastic2 = 10102,
	Elastic3 = 10103,
	Elastic4 = 10104,
	Elastic5 = 10105, // Dual-Bank [EQ4 | 1 plane bank]: always 169 B / block
	Elastic6 = 10106, // 202 B Dual-Bank (GGUF_Tensor.dual) or the legacy V3 197 B residual layout (qwen4exp only)
	Elastic7 = 10107, // Dual-Bank [EQ4 | 3 plane bank]: 235 B
	Elastic8 = 10108, // 268 B Dual-Bank (GGUF_Tensor.dual) or the legacy V3 263 B residual layout (qwen4exp only)
	// Private 10200 + id space (src/core/quant_ext.odin): one self-describing blob per matrix, no fixed block size.
	GPTQ_4   = 10200, // AutoGPTQ / ExLlamaV2 INT4 group-wise (qweight / qzeros / scales / optional g_idx)
	NANOQUANT = 10201, // SamsungLabs NanoQuant: sign(U) sign(V) low-rank binary factors + f32 scales
}

// number of binary trellis planes of an Elastic type (0: not an Elastic type)
elastic_planes :: proc(t: GGML_Type) -> int {
	#partial switch t {
	case .Elastic1: return 1
	case .Elastic2, .Elastic6: return 2
	case .Elastic3: return 3
	case .Elastic4, .Elastic8: return 4
	}
	return 0
}

// whether an Elastic type carries the Chunk 1 residual (EQ6 / EQ8)
elastic_residual :: proc(t: GGML_Type) -> bool {return t == .Elastic6 || t == .Elastic8}

ggml_block_size :: proc(t: GGML_Type) -> (elems: int, bytes: int) {
	#partial switch t {
	case .F32:  return 1, 4
	case .F16:  return 1, 2
	case .BF16: return 1, 2
	case .Q4_0: return 32, 18
	case .Q4_1: return 32, 20
	case .Q5_0: return 32, 22
	case .Q5_1: return 32, 24
	case .Q8_0: return 32, 34
	case .Q2_K: return 256, 84
	case .Q3_K: return 256, 110
	case .Q4_K: return 256, 144
	case .Q5_K: return 256, 176
	case .Q6_K: return 256, 210
	case .IQ4_NL: return 32, 18
	case .IQ3_S: return 256, 110
	case .IQ2_XXS: return 256, 66
	case .IQ2_XS: return 256, 74
	case .IQ2_S: return 256, 82
	case .IQ3_XXS: return 256, 98
	case .IQ1_S: return 256, 50
	case .IQ1_M: return 256, 56
	case .IQ4_XS: return 256, 136
	case .I8:     return 1, 1
	case .I16:    return 1, 2
	case .I32:    return 1, 4
	case .I64:    return 1, 8
	case .MXFP4:  return 32, 17
	case .NVFP4:  return 64, 36
	case .Q1_0:   return 128, 18
	case .Q2_0:   return 64, 18
	case .F8_E4M3: return 1, 1
	case .Elastic1: return 256, 35
	case .Elastic2: return 256, 68
	case .Elastic3: return 256, 101
	case .Elastic4: return 256, 134
	case .Elastic5: return 256, 169
	case .Elastic6: return 256, 197 // legacy V3; a Dual-Bank tensor (GGUF_Tensor.dual) is 202 B (see elastic_block_bytes)
	case .Elastic7: return 256, 235
	case .Elastic8: return 256, 263 // legacy V3; a Dual-Bank tensor is 268 B
	case .GPTQ_4, .NANOQUANT: return 1, 1 // gguf_open sizes these from the blob header (qx_blob_bytes)
	}
	fmt.panicf("unsupported ggml type %v", t)
}

GGUF_Value_Type :: enum u32 {
	U8 = 0, I8 = 1, U16 = 2, I16 = 3, U32 = 4, I32 = 5, F32 = 6, BOOL = 7,
	STRING = 8, ARRAY = 9, U64 = 10, I64 = 11, F64 = 12,
}

GGUF_Value :: union {
	u64,
	i64,
	f64,
	bool,
	string,
	[]GGUF_Value,
}

GGUF_Tensor :: struct {
	name:   string,
	dims:   [4]u64, // ne0 is the contiguous (row) dimension
	n_dims: u32,
	type:   GGML_Type,
	offset: u64, // relative to data section
	data:   []u8,
	dual:   bool, // Elastic only: canonical Dual-Bank wire layout (EQ5 / EQ7 always; EQ6 / EQ8 unless the span says legacy V3)
}

GGUF_File :: struct {
	mapping:   []u8,
	kv:        map[string]GGUF_Value,
	tensors:   map[string]GGUF_Tensor,
	alignment: u64,
}

@(private = "file")
Reader :: struct {
	buf: []u8,
	pos: int,
}

@(private = "file")
rd :: proc(r: ^Reader, $T: typeid) -> T {
	v := (cast(^T)&r.buf[r.pos])^
	r.pos += size_of(T)
	return v
}

@(private = "file")
rd_str :: proc(r: ^Reader) -> string {
	n := int(rd(r, u64))
	s := string(r.buf[r.pos:r.pos + n])
	r.pos += n
	return s
}

@(private = "file")
rd_val :: proc(r: ^Reader, t: GGUF_Value_Type, keep_arrays: bool) -> GGUF_Value {
	switch t {
	case .U8:     return u64(rd(r, u8))
	case .I8:     return i64(rd(r, i8))
	case .U16:    return u64(rd(r, u16))
	case .I16:    return i64(rd(r, i16))
	case .U32:    return u64(rd(r, u32))
	case .I32:    return i64(rd(r, i32))
	case .U64:    return rd(r, u64)
	case .I64:    return rd(r, i64)
	case .F32:    return f64(rd(r, f32))
	case .F64:    return rd(r, f64)
	case .BOOL:   return rd(r, u8) != 0
	case .STRING: return rd_str(r)
	case .ARRAY:
		at := GGUF_Value_Type(rd(r, u32))
		n := int(rd(r, u64))
		arr := make([]GGUF_Value, n)
		for i in 0 ..< n do arr[i] = rd_val(r, at, keep_arrays)
		return arr
	}
	panic("bad gguf value type")
}

gguf_open :: proc(path: string) -> (g: GGUF_File, ok: bool) {
	cpath := strings.clone_to_cstring(path, context.temp_allocator)
	fd := posix.open(cpath, {})
	if fd < 0 {
		fmt.eprintln("cannot open", path)
		return
	}
	defer posix.close(fd)
	st: posix.stat_t
	posix.fstat(fd, &st)
	size := int(st.st_size)
	p := posix.mmap(nil, uint(size), {.READ}, {.PRIVATE}, fd, 0)
	if p == posix.MAP_FAILED {
		fmt.eprintln("mmap failed")
		return
	}
	g.mapping = ([^]u8)(p)[:size]
	r := Reader{buf = g.mapping}
	magic := rd(&r, u32)
	if magic != 0x46554747 {
		fmt.eprintln("not a gguf file")
		return
	}
	version := rd(&r, u32)
	assert(version == 3)
	n_tensors := int(rd(&r, u64))
	n_kv := int(rd(&r, u64))
	g.alignment = 32
	for _ in 0 ..< n_kv {
		k := rd_str(&r)
		t := GGUF_Value_Type(rd(&r, u32))
		g.kv[k] = rd_val(&r, t, true)
	}
	if a, has := g.kv["general.alignment"]; has do g.alignment = a.(u64)
	infos := make([]GGUF_Tensor, n_tensors)
	for i in 0 ..< n_tensors {
		ti := &infos[i]
		ti.name = rd_str(&r)
		ti.n_dims = rd(&r, u32)
		ti.dims = {1, 1, 1, 1}
		for d in 0 ..< ti.n_dims do ti.dims[d] = rd(&r, u64)
		ti.type = GGML_Type(rd(&r, u32))
		ti.offset = rd(&r, u64)
	}
	data_start := (u64(r.pos) + g.alignment - 1) / g.alignment * g.alignment
	for &ti in infos {
		n := ti.dims[0] * ti.dims[1] * ti.dims[2] * ti.dims[3]
		be, bb := ggml_block_size(ti.type)
		start := data_start + ti.offset
		if ti.type == .Elastic5 || ti.type == .Elastic7 {
			ti.dual = true
		} else if ti.type == .Elastic6 || ti.type == .Elastic8 {
			// 10106 / 10108 carry two layouts: the tensor's span in the file tells the legacy V3 (197 / 263 B) from Dual-Bank (202 / 268 B)
			end := u64(len(g.mapping))
			for &o in infos do if data_start + o.offset > start && data_start + o.offset < end do end = data_start + o.offset
			canon := u64(ti.type == .Elastic6 ? 202 : 268)
			ti.dual = end - start >= n / u64(be) * canon
		}
		if ti.dual do bb = ti.type == .Elastic5 ? 169 : (ti.type == .Elastic6 ? 202 : (ti.type == .Elastic7 ? 235 : 268))
		nbytes := n / u64(be) * u64(bb)
		if qx_is_ext(ti.type) do nbytes = u64(qx_blob_bytes(g.mapping[start:]))
		ti.data = g.mapping[start:start + nbytes]
		g.tensors[ti.name] = ti
	}
	delete(infos)
	ok = true
	return
}

gguf_close :: proc(g: ^GGUF_File) {
	posix.munmap(raw_data(g.mapping), uint(len(g.mapping)))
}

gguf_u :: proc(g: ^GGUF_File, key: string) -> u64 {
	v, ok := g.kv[key]
	if !ok do fmt.panicf("missing gguf key %s", key)
	#partial switch x in v {
	case u64: return x
	case i64: return u64(x)
	}
	fmt.panicf("gguf key %s not integer", key)
}

gguf_f :: proc(g: ^GGUF_File, key: string) -> f64 {
	v, ok := g.kv[key]
	if !ok do fmt.panicf("missing gguf key %s", key)
	return v.(f64)
}

gguf_arr :: proc(g: ^GGUF_File, key: string) -> []GGUF_Value {
	v, ok := g.kv[key]
	if !ok do fmt.panicf("missing gguf key %s", key)
	return v.([]GGUF_Value)
}

gguf_tensor :: proc(g: ^GGUF_File, name: string) -> ^GGUF_Tensor {
	t, ok := &g.tensors[name]
	if !ok do fmt.panicf("missing tensor %s", name)
	return t
}

_ :: os

gv_int :: proc(v: GGUF_Value) -> i64 {
	#partial switch x in v {
	case u64: return i64(x)
	case i64: return x
	}
	panic("gguf value is not an integer")
}
