package gojo_core

import "base:runtime"
import "core:testing"

// Thin `odin test src/core` wrappers; the checks live in pulsar_selftest.odin (also run by `gojo pulsar-test`).

@(test)
test_pulsar_synthetic :: proc(t: ^testing.T) {
	testing.expect_value(t, pulsar_check_synthetic(), 0)
}

@(test)
test_pulsar_real_q4_0_audit :: proc(t: ^testing.T) {
	testing.expect_value(t, pulsar_check_real_audit(.Q4_0), 0)
}

@(test)
test_pulsar_real_q4k_audit :: proc(t: ^testing.T) {
	testing.expect_value(t, pulsar_check_real_audit(.Q4K), 0)
}

@(test)
test_pulsar_gpu_parity :: proc(t: ^testing.T) {
	context.allocator = runtime.heap_allocator() // vk_init clones the device name; no destroy API in core
	vkc := new(VkCtx)
	vk_init(vkc)
	testing.expect_value(t, pulsar_check_gpu_parity(vkc, .Q4_0), 0)
	testing.expect_value(t, pulsar_check_gpu_parity(vkc, .Q4K), 0)
}
