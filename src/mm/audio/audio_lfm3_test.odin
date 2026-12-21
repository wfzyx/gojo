package mm_audio

import core "../../core"
import "core:fmt"
import "core:math"
import "core:os"
import "core:testing"

MMPROJ_PATH :: "/var/home/wfzyx/.local/share/geto/models/mmproj-LFM3-Omni-2B-Q4_K_M.gguf"
TMP_DIR :: "/tmp/gojo_audio_test"

// Independent float64 reference of Lfm3OmniFeatureExtractor (transformers.audio_utils.mel_filter_bank
// + torch.stft(center=False, periodic Hann) + log10 / clamp(-12) / (x+4)/4) in plain Python.
MEL_REF_PY :: `
import sys, math, struct
wav, odin_mel = sys.argv[1], sys.argv[2]
b = open(wav, 'rb').read()
assert b[:4] == b'RIFF'
n = struct.unpack('<I', b[40:44])[0] // 2
x = [s / 32768.0 for s in struct.unpack('<%dh' % n, b[44:44 + 2 * n])]
N_FFT, HOP, NM, SR = 400, 160, 128, 16000
pad = N_FFT if n < N_FFT else n + ((-(n - N_FFT)) % HOP)
x += [0.0] * (pad - n)
F = 1 + (pad - N_FFT) // HOP
def h2m(f):
    if f >= 1000.0: return 15.0 + math.log(f / 1000.0) / (math.log(6.4) / 27.0)
    return 3.0 * f / 200.0
def m2h(m):
    if m >= 15.0: return 1000.0 * math.exp(math.log(6.4) / 27.0 * (m - 15.0))
    return 200.0 * m / 3.0
mlo, mhi = h2m(0.0), h2m(SR / 2)
ff = [m2h(mlo + (mhi - mlo) * i / (NM + 1)) for i in range(NM + 2)]
NF = N_FFT // 2 + 1
fft_f = [SR // 2 * k / (NF - 1) for k in range(NF)]
fb = [[0.0] * NM for _ in range(NF)]
for m in range(NM):
    en = 2.0 / (ff[m + 2] - ff[m])
    for k in range(NF):
        down = -(ff[m] - fft_f[k]) / (ff[m + 1] - ff[m])
        up = (ff[m + 2] - fft_f[k]) / (ff[m + 2] - ff[m + 1])
        fb[k][m] = max(0.0, min(down, up)) * en
win = [0.5 - 0.5 * math.cos(2 * math.pi * i / N_FFT) for i in range(N_FFT)]
cs = [math.cos(2 * math.pi * i / N_FFT) for i in range(N_FFT)]
sn = [math.sin(2 * math.pi * i / N_FFT) for i in range(N_FFT)]
ref = [[0.0] * F for _ in range(NM)]
for f in range(F):
    seg = [x[f * HOP + i] * win[i] for i in range(N_FFT)]
    pw = []
    for k in range(NF):
        re = sum(seg[i] * cs[(k * i) % N_FFT] for i in range(N_FFT))
        im = sum(seg[i] * sn[(k * i) % N_FFT] for i in range(N_FFT))
        pw.append(re * re + im * im)
    for m in range(NM):
        a = sum(fb[k][m] * pw[k] for k in range(NF))
        v = max(math.log10(a), -12.0) if a > 0 else -12.0
        ref[m][f] = (v + 4.0) / 4.0
d = open(odin_mel, 'rb').read()
got = struct.unpack('<%df' % (NM * F), d)
assert len(got) == NM * F, 'size mismatch'
maxd, cnt = 0.0, 0
for m in range(NM):
    for f in range(F):
        if ref[m][f] > -1.0:  # power > 1e-8: above float32 FFT noise floor of the torch reference
            maxd = max(maxd, abs(ref[m][f] - got[m * F + f])); cnt += 1
print('frames', F, 'compared', cnt, 'max_abs_diff', maxd)
sys.exit(0 if (maxd < 2e-3 and cnt > 0) else 1)
`

@(test)
test_wav_decode_variants :: proc(t: ^testing.T) {
	// 24 kHz stereo -> 16 kHz mono, both resamplers
	wav := lfm3_audio_make_sine_wav(440, 1.0, 24000, 0.5, 2)
	defer delete(wav)
	for mode in Lfm3_Resample {
		pcm, ok := lfm3_audio_decode_wav(wav, 16000, mode)
		testing.expect(t, ok)
		defer delete(pcm)
		testing.expect_value(t, len(pcm), 16000)
		// mid-signal samples must still follow a 440 Hz sine of amplitude 0.5
		maxerr := f64(0)
		for i in 2000 ..< 14000 {
			ref := 0.5 * math.sin(2 * math.PI * 440 * f64(i) / 16000)
			maxerr = max(maxerr, abs(f64(pcm[i]) - ref))
		}
		testing.expectf(t, maxerr < (0.02 if mode == .Sinc else 0.05), "resample %v max err %f", mode, maxerr)
	}
	// 16-bit mono at target rate passes straight through
	wav2 := lfm3_audio_make_sine_wav(1000, 0.1)
	defer delete(wav2)
	pcm2, ok2 := lfm3_audio_decode_wav(wav2)
	testing.expect(t, ok2)
	defer delete(pcm2)
	testing.expect_value(t, len(pcm2), 1600)
	// garbage rejected
	junk := []u8{1, 2, 3}
	_, ok3 := lfm3_audio_decode_wav(junk)
	testing.expect(t, !ok3)

	// 24-bit and 32-bit float hand-made files
	mk :: proc(tag, bits: int, samples: []u8) -> []u8 {
		hdr := make([dynamic]u8)
		app32 :: proc(h: ^[dynamic]u8, v: int) {for i in 0 ..< 4 do append(h, u8(v >> uint(8 * i)))}
		app16 :: proc(h: ^[dynamic]u8, v: int) {for i in 0 ..< 2 do append(h, u8(v >> uint(8 * i)))}
		append(&hdr, ..transmute([]u8)string("RIFF"))
		app32(&hdr, 36 + len(samples))
		append(&hdr, ..transmute([]u8)string("WAVEfmt "))
		app32(&hdr, 16)
		app16(&hdr, tag)
		app16(&hdr, 1)
		app32(&hdr, 16000)
		app32(&hdr, 16000 * bits / 8)
		app16(&hdr, bits / 8)
		app16(&hdr, bits)
		append(&hdr, ..transmute([]u8)string("data"))
		app32(&hdr, len(samples))
		append(&hdr, ..samples)
		return hdr[:]
	}
	// 24-bit: +0.5, -0.5 ; float32: +0.25, -0.25
	w24 := mk(1, 24, {0x00, 0x00, 0x40, 0x00, 0x00, 0xC0})
	defer delete(w24)
	p24, ok24 := lfm3_audio_decode_wav(w24)
	testing.expect(t, ok24)
	defer delete(p24)
	testing.expect_value(t, len(p24), 2)
	if len(p24) == 2 {
		testing.expect(t, abs(p24[0] - 0.5) < 1e-6 && abs(p24[1] + 0.5) < 1e-6)
	}
	wf := mk(3, 32, {0x00, 0x00, 0x80, 0x3E, 0x00, 0x00, 0x80, 0xBE})
	defer delete(wf)
	pf, okf := lfm3_audio_decode_wav(wf)
	testing.expect(t, okf)
	defer delete(pf)
	if len(pf) == 2 {
		testing.expect(t, pf[0] == 0.25 && pf[1] == -0.25)
	}
}

@(test)
test_mel_shape_and_pad :: proc(t: ^testing.T) {
	testing.expect_value(t, lfm3_pad_length(100), 400)
	testing.expect_value(t, lfm3_pad_length(16000), 16080)
	testing.expect_value(t, lfm3_num_frames(16000), 99)
	testing.expect_value(t, lfm3_num_tokens(99), 13)
	testing.expect_value(t, lfm3_num_frames(400), 1)
	// silence: every bin clamps to log floor -> (-12 + 4) / 4 = -2
	pcm := make([]f32, 16000)
	defer delete(pcm)
	mel, nf := lfm3_audio_log_mel(pcm)
	defer delete(mel)
	testing.expect_value(t, nf, 99)
	testing.expect_value(t, len(mel), 128 * 99)
	for v in mel do if v != -2.0 {
		testing.expectf(t, false, "silence mel %f != -2", v)
		break
	}
}

@(test)
test_mel_parity_python :: proc(t: ^testing.T) {
	_ = os.make_directory_all(TMP_DIR)
	wav := lfm3_audio_make_sine_wav(440, 1.0)
	defer delete(wav)
	pcm, ok := lfm3_audio_decode_wav(wav)
	testing.expect(t, ok)
	defer delete(pcm)
	mel, nf := lfm3_audio_log_mel(pcm)
	defer delete(mel)

	// 440 Hz must peak in the mel bin whose centre is closest to it (Slaney mel 3*440/200 = 6.6 -> filter ~18).
	best, bi := f32(-1e9), -1
	mid := nf / 2
	for m in 0 ..< 128 do if mel[m * nf + mid] > best {
		best = mel[m * nf + mid]
		bi = m
	}
	testing.expectf(t, bi >= 17 && bi <= 19, "440 Hz peak in mel bin %d", bi)

	_ = os.write_entire_file(TMP_DIR + "/sine.wav", wav)
	_ = os.write_entire_file(TMP_DIR + "/mel_odin.f32", mel_bytes(mel))
	_ = os.write_entire_file(TMP_DIR + "/mel_ref.py", transmute([]u8)string(MEL_REF_PY))
	state, stdout, stderr, err := os.process_exec(
		{command = {"python3", "-I", TMP_DIR + "/mel_ref.py", TMP_DIR + "/sine.wav", TMP_DIR + "/mel_odin.f32"}},
		context.allocator,
	)
	defer {delete(stdout); delete(stderr)}
	if err != nil {
		fmt.println("python3 unavailable, skipping mel parity:", err)
		return
	}
	fmt.print("mel parity:", string(stdout))
	testing.expectf(t, state.exit_code == 0, "python mel parity failed: %s%s", string(stdout), string(stderr))
}

mel_bytes :: proc(mel: []f32) -> []u8 {
	return (cast([^]u8)raw_data(mel))[:len(mel) * 4]
}

@(test)
test_dequant_q4k_q6k_sane :: proc(t: ^testing.T) {
	m, ok := lfm3_audio_load(MMPROJ_PATH)
	if !testing.expect(t, ok, "load mmproj") do return
	defer lfm3_audio_destroy(&m)
	// a.blk.0.ffn_gate is Q4_K, a.blk.0.ffn_down is Q6_K (see GGUF type ids 12 / 14)
	for w, name in ([?]^Lfm3_Weight{&m.layers[0].ffn_gate, &m.layers[0].ffn_down}) {
		buf := make([]f32, w.in_dim)
		defer delete(buf)
		be, bb := core.ggml_block_size(w.type)
		row_bytes := w.in_dim / be * bb
		for row in ([?]int{0, 7, w.out_dim - 1}) {
			dequant_into(w.type, w.data[row * row_bytes:(row + 1) * row_bytes], w.in_dim, buf)
			ss: f64
			for v in buf {
				testing.expect(t, !math.is_nan(v) && !math.is_inf(v))
				ss += f64(v) * f64(v)
			}
			rms := math.sqrt(ss / f64(w.in_dim))
			testing.expectf(t, rms > 1e-4 && rms < 5, "%v row %d rms %f", w.type, row, rms)
		}
	}
}

@(test)
test_encode_sine :: proc(t: ^testing.T) {
	m, ok := lfm3_audio_load(MMPROJ_PATH)
	if !testing.expect(t, ok, "load mmproj") do return
	defer lfm3_audio_destroy(&m)
	testing.expect_value(t, len(m.layers), 17)
	n_attn := 0
	for l in m.layers do if l.is_attn do n_attn += 1
	testing.expect_value(t, n_attn, 7) // full_attention layers 2,5,8,11,14,15,16

	wav := lfm3_audio_make_sine_wav(440, 1.0)
	defer delete(wav)
	emb, n, eok := lfm3_audio_encode_wav(&m, wav)
	if !testing.expect(t, eok, "encode") do return
	defer delete(emb)
	testing.expect_value(t, n, 13) // 99 mel frames -> ceil(99/8)
	testing.expect_value(t, len(emb), 13 * 2048)
	nz, ss := 0, f64(0)
	for v in emb {
		testing.expect(t, !math.is_nan(v) && !math.is_inf(v))
		if v != 0 do nz += 1
		ss += f64(v) * f64(v)
	}
	testing.expectf(t, nz > len(emb) * 9 / 10, "only %d/%d non-zero", nz, len(emb))
	rms := math.sqrt(ss / f64(len(emb)))
	fmt.printfln("sine embeds: [%d, 2048] rms=%f first=%v", n, rms, emb[:4])
	testing.expectf(t, rms > 1e-3 && rms < 1e3, "embedding rms %f implausible", rms)

	// deterministic
	emb2, _, _ := lfm3_audio_encode_wav(&m, wav)
	defer delete(emb2)
	same := true
	for i in 0 ..< len(emb) do if emb[i] != emb2[i] {same = false; break}
	testing.expect(t, same, "non-deterministic output")

	// different audio must give different embeddings (silence vs tone)
	sil := make([]f32, 16000)
	defer delete(sil)
	es, ns, sok := lfm3_audio_encode_pcm(&m, sil)
	testing.expect(t, sok && ns == 13)
	defer delete(es)
	diff := f64(0)
	for i in 0 ..< min(len(es), len(emb)) do diff += abs(f64(es[i]) - f64(emb[i]))
	testing.expectf(t, diff / f64(len(emb)) > 1e-3, "silence and tone embeddings too similar (%f)", diff / f64(len(emb)))

	// very short clip -> padded to one frame -> one token; 3.2 s -> ceil(321/8)
	tiny := make([]f32, 100)
	defer delete(tiny)
	et, nt, tok := lfm3_audio_encode_pcm(&m, tiny)
	testing.expect(t, tok && nt == 1)
	delete(et)
	_, _, eempty := lfm3_audio_encode_pcm(&m, nil)
	testing.expect(t, !eempty)
}

@(test)
test_self_test :: proc(t: ^testing.T) {
	testing.expect(t, lfm3_audio_self_test(MMPROJ_PATH))
}
