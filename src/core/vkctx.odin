package gojo_core

// Vulkan compute context.
//
// Design: a single descriptor set aliases every buffer the engine uses
// (weights / activations / kv / params / host io); each dispatch addresses its
// operands through push-constant offsets. This lets whole forward passes be
// recorded once and replayed (the "static graph"): per-token state such as the
// position lives in the params buffer, not in the command stream.

import "base:runtime"
import "core:dynlib"
import "core:fmt"
import "core:mem"
import "core:os"
import "core:strings"
import vk "vendor:vulkan"

BIND_WEIGHTS :: 0
BIND_ACT     :: 1
BIND_KV      :: 2
BIND_PARAMS  :: 3
BIND_IO      :: 4
NUM_BINDINGS :: 5

PUSH_SIZE :: 128

Buffer :: struct {
	buf:    vk.Buffer,
	mem:    vk.DeviceMemory,
	size:   int,
	mapped: [^]u8,
}

Pipeline :: struct {
	pipe: vk.Pipeline,
	name: string,
}

GpuCap :: enum {
	DP4A,
	CoopMat_F16,
	CoopMat_I8,
	SubgroupSizeControl,
	AMD_RDNA3,
	AMD_RDNA4,
	NV_CoopMat2,
}
GpuCaps :: bit_set[GpuCap]
VENDOR_CAPS :: GpuCaps{.AMD_RDNA3, .AMD_RDNA4, .NV_CoopMat2}

VkCtx :: struct {
	n_dispatch:     u64, // cmd_dispatch calls so far (gemm_elastic tells whether anything wrote the activations since its RHT256 pass)
	lib:            dynlib.Library,
	instance:       vk.Instance,
	phys:           vk.PhysicalDevice,
	device:         vk.Device,
	queue:          vk.Queue,
	qfi:            u32,
	cmd_pool:       vk.CommandPool,
	xfer_queue:     vk.Queue,       // second queue for background copies (expert cache fills)
	xfer_qfi:       u32,
	xfer_pool:      vk.CommandPool,
	mem_props:      vk.PhysicalDeviceMemoryProperties,
	props:          vk.PhysicalDeviceProperties,
	desc_layout:    vk.DescriptorSetLayout,
	pipe_layout:    vk.PipelineLayout,
	desc_pool:      vk.DescriptorPool,
	desc_set:       vk.DescriptorSet,
	desc_set2:      vk.DescriptorSet, // second binding set (drafter buffers) for fused draft + verify submits
	fence:          vk.Fence,
	query_pool:     vk.QueryPool,
	timestamp_ns:   f64,
	subgroup_size:  u32,
	coopmat:        bool,
	coopmat_f16acc: bool,
	coopmat_i8:     bool,
	is_rdna3:       bool,
	coopmat2:       bool,
	coopmat2_dv:    bool,
	amd_coherent:   bool, // VK_AMD_device_coherent_memory enabled
	coopmat_f32acc: bool,
	caps:           GpuCaps,
	gemm_mode:      string, // "", "auto", "portable", or explicit kernel name (via --gemm / GOJO_GEMM)
	device_name:    string,
	allocated:      int, // bytes of device memory we allocated
}

@(private = "file")
check :: proc(r: vk.Result, loc := #caller_location) {
	if r != .SUCCESS do fmt.panicf("vulkan error %v at %v", r, loc)
}

// `shared` (multi-GPU layer-split): reuse the instance of an already initialised context and create one more
// independent logical VkDevice on physical device `want_device`. The same physical index may be used several times.
vk_init :: proc(ctx: ^VkCtx, want_device: int = -1, shared: ^VkCtx = nil) {
	if shared != nil {
		ctx.lib = shared.lib
		ctx.instance = shared.instance
		vk_init_device(ctx, want_device)
		return
	}
	// RADV: expose the SDMA engine as a transfer-only queue (expert staging copies: 28 GB/s on the tower's RX 7900 XT
	// vs 7.5 GB/s through the async compute queue). Read by Mesa when the driver loads; opt out with GOJO_NO_SDMA=1.
	if os.get_env("GOJO_NO_SDMA", context.temp_allocator) == "" && os.get_env("RADV_PERFTEST", context.temp_allocator) == "" && os.get_env("RADV_EXPERIMENTAL", context.temp_allocator) == "" {
		_ = os.set_env("RADV_EXPERIMENTAL", "transfer_queue")
	}
	lib, ok := dynlib.load_library("libvulkan.so.1")
	if !ok do panic("cannot load libvulkan.so.1")
	ctx.lib = lib
	gipa, found := dynlib.symbol_address(lib, "vkGetInstanceProcAddr")
	if !found do panic("no vkGetInstanceProcAddr")
	vk.load_proc_addresses_global(gipa)

	app := vk.ApplicationInfo {
		sType            = .APPLICATION_INFO,
		pApplicationName = "gojo",
		apiVersion       = vk.API_VERSION_1_3,
	}
	ici := vk.InstanceCreateInfo {
		sType            = .INSTANCE_CREATE_INFO,
		pApplicationInfo = &app,
	}
	check(vk.CreateInstance(&ici, nil, &ctx.instance))
	vk.load_proc_addresses_instance(ctx.instance)
	vk_init_device(ctx, want_device)
}

// Physical-device indices usable for a layer-split: every discrete GPU (falls back to device 0).
vk_discrete_devices :: proc(ctx: ^VkCtx) -> []int {
	n: u32
	vk.EnumeratePhysicalDevices(ctx.instance, &n, nil)
	devs := make([]vk.PhysicalDevice, n, context.temp_allocator)
	vk.EnumeratePhysicalDevices(ctx.instance, &n, raw_data(devs))
	out := make([dynamic]int, context.temp_allocator)
	for d, i in devs {
		p: vk.PhysicalDeviceProperties
		vk.GetPhysicalDeviceProperties(d, &p)
		if p.deviceType == .DISCRETE_GPU do append(&out, i)
	}
	if len(out) == 0 do append(&out, 0)
	return out[:]
}

@(private = "file")
vk_init_device :: proc(ctx: ^VkCtx, want_device: int) {
	n: u32
	vk.EnumeratePhysicalDevices(ctx.instance, &n, nil)
	devs := make([]vk.PhysicalDevice, n, context.temp_allocator)
	vk.EnumeratePhysicalDevices(ctx.instance, &n, raw_data(devs))
	chosen := -1
	for d, i in devs {
		p: vk.PhysicalDeviceProperties
		vk.GetPhysicalDeviceProperties(d, &p)
		if want_device >= 0 {
			if i == want_device do chosen = i
		} else if p.deviceType == .DISCRETE_GPU && chosen < 0 {
			chosen = i
		}
	}
	if chosen < 0 do chosen = 0
	ctx.phys = devs[chosen]
	vk.GetPhysicalDeviceProperties(ctx.phys, &ctx.props)
	vk.GetPhysicalDeviceMemoryProperties(ctx.phys, &ctx.mem_props)
	ctx.device_name = strings.clone_from_cstring(cstring(&ctx.props.deviceName[0]))
	ctx.timestamp_ns = f64(ctx.props.limits.timestampPeriod)

	// queue family with compute
	nq: u32
	vk.GetPhysicalDeviceQueueFamilyProperties(ctx.phys, &nq, nil)
	qf := make([]vk.QueueFamilyProperties, nq, context.temp_allocator)
	vk.GetPhysicalDeviceQueueFamilyProperties(ctx.phys, &nq, raw_data(qf))
	ctx.qfi = max(u32)
	for q, i in qf {
		if .COMPUTE in q.queueFlags && .GRAPHICS in q.queueFlags {ctx.qfi = u32(i); break}
	}
	if ctx.qfi == max(u32) {
		for q, i in qf do if .COMPUTE in q.queueFlags {ctx.qfi = u32(i); break}
	}

	// background copy queue: a transfer-only family (NVIDIA copy engine), else async compute, else a second queue
	ctx.xfer_qfi = max(u32)
	for q, i in qf do if .TRANSFER in q.queueFlags && .COMPUTE not_in q.queueFlags && .GRAPHICS not_in q.queueFlags && .VIDEO_DECODE_KHR not_in q.queueFlags {ctx.xfer_qfi = u32(i); break}
	if ctx.xfer_qfi == max(u32) do for q, i in qf do if .COMPUTE in q.queueFlags && .GRAPHICS not_in q.queueFlags {ctx.xfer_qfi = u32(i); break}
	if ctx.xfer_qfi == max(u32) do ctx.xfer_qfi = ctx.qfi
	xfer_same := ctx.xfer_qfi == ctx.qfi && qf[ctx.qfi].queueCount > 1

	// extensions
	ne: u32
	vk.EnumerateDeviceExtensionProperties(ctx.phys, nil, &ne, nil)
	exts := make([]vk.ExtensionProperties, ne, context.temp_allocator)
	vk.EnumerateDeviceExtensionProperties(ctx.phys, nil, &ne, raw_data(exts))
	has_ext :: proc(exts: []vk.ExtensionProperties, name: string) -> bool {
		for &e in exts {
			if string(cstring(&e.extensionName[0])) == name do return true
		}
		return false
	}
	enabled: [dynamic]cstring
	defer delete(enabled)
	if has_ext(exts, "VK_KHR_cooperative_matrix") {
		append(&enabled, "VK_KHR_cooperative_matrix")
		ctx.coopmat = true
	}
	if ctx.coopmat && has_ext(exts, "VK_NV_cooperative_matrix2") && #config(GOJO_CM2, true) {
		append(&enabled, "VK_NV_cooperative_matrix2")
		ctx.coopmat2 = true
		if has_ext(exts, "VK_NV_cooperative_matrix_decode_vector") && #config(GOJO_CM2V, true) {
			append(&enabled, "VK_NV_cooperative_matrix_decode_vector")
			ctx.coopmat2_dv = true
		}
	}

	// AMD: memory the GPU accesses without caching it in L2, so host <-> GPU mailboxes see each other's writes
	// while a dispatch is running (RADV's ordinary host-coherent types are cached in L2)
	if has_ext(exts, "VK_AMD_device_coherent_memory") {
		append(&enabled, "VK_AMD_device_coherent_memory")
		ctx.amd_coherent = true
	}

	sub := vk.PhysicalDeviceSubgroupProperties{sType = .PHYSICAL_DEVICE_SUBGROUP_PROPERTIES}
	p2 := vk.PhysicalDeviceProperties2{sType = .PHYSICAL_DEVICE_PROPERTIES_2, pNext = &sub}
	vk.GetPhysicalDeviceProperties2(ctx.phys, &p2)
	ctx.subgroup_size = sub.subgroupSize
	if ctx.coopmat && vk.GetPhysicalDeviceCooperativeMatrixPropertiesKHR != nil {
		ncm: u32
		vk.GetPhysicalDeviceCooperativeMatrixPropertiesKHR(ctx.phys, &ncm, nil)
		cms := make([]vk.CooperativeMatrixPropertiesKHR, ncm, context.temp_allocator)
		for &c in cms do c.sType = .COOPERATIVE_MATRIX_PROPERTIES_KHR
		vk.GetPhysicalDeviceCooperativeMatrixPropertiesKHR(ctx.phys, &ncm, raw_data(cms))
		for c in cms {
			if c.AType == .FLOAT16 && c.MSize == 16 && c.NSize == 16 && c.KSize == 16 {
				if c.CType == .FLOAT16 do ctx.coopmat_f16acc = true
				if c.CType == .FLOAT32 do ctx.coopmat_f32acc = true
			}
			if c.AType == .SINT8 && c.BType == .SINT8 && c.CType == .SINT32 && c.MSize == 16 && c.NSize == 16 && c.KSize == 16 {
				ctx.coopmat_i8 = true
			}
			if ODIN_DEBUG || #config(GOJO_LIST_CM, false) do fmt.eprintfln("coopmat %dx%dx%d A=%v B=%v C=%v R=%v", c.MSize, c.NSize, c.KSize, c.AType, c.BType, c.CType, c.ResultType)
		}
	}
	if ctx.props.vendorID == 0x1002 && strings.contains(ctx.device_name, "NAVI3") {
		ctx.is_rdna3 = true
	}
	ctx.caps = {.DP4A, .SubgroupSizeControl}
	if ctx.coopmat_f32acc do ctx.caps += {.CoopMat_F16}
	if ctx.coopmat_i8 do ctx.caps += {.CoopMat_I8}
	if ctx.is_rdna3 do ctx.caps += {.AMD_RDNA3}
	// RDNA3 (wave32 WMMA, 16x16x16 only): the tensor-core verify kernels use the *w variants (mmv_tcw / lmh_tcw)
	WMMA16 = ctx.is_rdna3 && ctx.coopmat && os.get_env("GOJO_NOWMMA", context.temp_allocator) == ""
	if ctx.props.vendorID == 0x1002 && strings.contains(ctx.device_name, "NAVI4") do ctx.caps += {.AMD_RDNA4}
	WMMA16 = (ctx.is_rdna3 || (.AMD_RDNA4 in ctx.caps)) && ctx.coopmat_f32acc
	BARRIER_CC = WMMA16 && os.get_env("GOJO_BARRIER_CC", context.temp_allocator) != "0" // default on with WMMA16; GOJO_BARRIER_CC=0 opts out
	if ctx.coopmat2 do ctx.caps += {.NV_CoopMat2}
	if env := os.get_env("GOJO_GEMM", context.temp_allocator); env != "" {
		ctx.gemm_mode = strings.clone(env)
	}

	cm_feat := vk.PhysicalDeviceCooperativeMatrixFeaturesKHR{sType = .PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR, cooperativeMatrix = true}
	cm2_feat := vk.PhysicalDeviceCooperativeMatrix2FeaturesNV{sType = .PHYSICAL_DEVICE_COOPERATIVE_MATRIX_2_FEATURES_NV, cooperativeMatrixWorkgroupScope = true, cooperativeMatrixFlexibleDimensions = true, cooperativeMatrixReductions = true, cooperativeMatrixConversions = true, cooperativeMatrixPerElementOperations = true, cooperativeMatrixTensorAddressing = true, cooperativeMatrixBlockLoads = true}
	if ctx.coopmat2 do cm_feat.pNext = &cm2_feat
	DecodeVecFeat :: struct {sType: vk.StructureType, pNext: rawptr, cooperativeMatrixDecodeVector: b32}
	dv_feat := DecodeVecFeat{sType = .PHYSICAL_DEVICE_COOPERATIVE_MATRIX_DECODE_VECTOR_FEATURES_NV, cooperativeMatrixDecodeVector = true}
	if ctx.coopmat2_dv do cm2_feat.pNext = &dv_feat
	f13 := vk.PhysicalDeviceVulkan13Features{sType = .PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, subgroupSizeControl = true, computeFullSubgroups = true, synchronization2 = true, maintenance4 = true, shaderIntegerDotProduct = true}
	if ctx.coopmat do f13.pNext = &cm_feat
	f12 := vk.PhysicalDeviceVulkan12Features{sType = .PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, pNext = &f13, shaderFloat16 = true, shaderInt8 = true, storageBuffer8BitAccess = true, uniformAndStorageBuffer8BitAccess = true, vulkanMemoryModel = true, vulkanMemoryModelDeviceScope = true, hostQueryReset = true, bufferDeviceAddress = true, timelineSemaphore = true}
	f11 := vk.PhysicalDeviceVulkan11Features{sType = .PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, pNext = &f12, storageBuffer16BitAccess = true, uniformAndStorageBuffer16BitAccess = true}
	amd_coh := vk.PhysicalDeviceCoherentMemoryFeaturesAMD{sType = .PHYSICAL_DEVICE_COHERENT_MEMORY_FEATURES_AMD, pNext = &f11, deviceCoherentMemory = true}
	feats := vk.PhysicalDeviceFeatures2{sType = .PHYSICAL_DEVICE_FEATURES_2, pNext = ctx.amd_coherent ? rawptr(&amd_coh) : rawptr(&f11)}
	feats.features.shaderInt16 = true
	feats.features.shaderInt64 = true

	prios := [2]f32{1, 0.5}
	qcis := [2]vk.DeviceQueueCreateInfo {
		{sType = .DEVICE_QUEUE_CREATE_INFO, queueFamilyIndex = ctx.qfi, queueCount = xfer_same ? 2 : 1, pQueuePriorities = &prios[0]},
		{sType = .DEVICE_QUEUE_CREATE_INFO, queueFamilyIndex = ctx.xfer_qfi, queueCount = 1, pQueuePriorities = &prios[1]},
	}
	dci := vk.DeviceCreateInfo {
		sType                   = .DEVICE_CREATE_INFO,
		pNext                   = &feats,
		queueCreateInfoCount    = ctx.xfer_qfi != ctx.qfi ? 2 : 1,
		pQueueCreateInfos       = &qcis[0],
		enabledExtensionCount   = u32(len(enabled)),
		ppEnabledExtensionNames = raw_data(enabled),
	}
	check(vk.CreateDevice(ctx.phys, &dci, nil, &ctx.device))
	vk.load_proc_addresses_device(ctx.device)
	vk.GetDeviceQueue(ctx.device, ctx.qfi, 0, &ctx.queue)
	if ctx.xfer_qfi != ctx.qfi do vk.GetDeviceQueue(ctx.device, ctx.xfer_qfi, 0, &ctx.xfer_queue)
	else do vk.GetDeviceQueue(ctx.device, ctx.qfi, xfer_same ? 1 : 0, &ctx.xfer_queue)

	cpi := vk.CommandPoolCreateInfo {
		sType            = .COMMAND_POOL_CREATE_INFO,
		flags            = {.RESET_COMMAND_BUFFER},
		queueFamilyIndex = ctx.qfi,
	}
	check(vk.CreateCommandPool(ctx.device, &cpi, nil, &ctx.cmd_pool))
	xpi := vk.CommandPoolCreateInfo{sType = .COMMAND_POOL_CREATE_INFO, flags = {.RESET_COMMAND_BUFFER}, queueFamilyIndex = ctx.xfer_qfi}
	check(vk.CreateCommandPool(ctx.device, &xpi, nil, &ctx.xfer_pool))

	fci := vk.FenceCreateInfo{sType = .FENCE_CREATE_INFO}
	check(vk.CreateFence(ctx.device, &fci, nil, &ctx.fence))

	// descriptor layout: NUM_BINDINGS storage buffers
	binds: [NUM_BINDINGS]vk.DescriptorSetLayoutBinding
	for i in 0 ..< NUM_BINDINGS {
		binds[i] = {binding = u32(i), descriptorType = .STORAGE_BUFFER, descriptorCount = 1, stageFlags = {.COMPUTE}}
	}
	dli := vk.DescriptorSetLayoutCreateInfo {
		sType        = .DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
		bindingCount = NUM_BINDINGS,
		pBindings    = &binds[0],
	}
	check(vk.CreateDescriptorSetLayout(ctx.device, &dli, nil, &ctx.desc_layout))
	pcr := vk.PushConstantRange{stageFlags = {.COMPUTE}, size = PUSH_SIZE}
	pli := vk.PipelineLayoutCreateInfo {
		sType                  = .PIPELINE_LAYOUT_CREATE_INFO,
		setLayoutCount         = 1,
		pSetLayouts            = &ctx.desc_layout,
		pushConstantRangeCount = 1,
		pPushConstantRanges    = &pcr,
	}
	check(vk.CreatePipelineLayout(ctx.device, &pli, nil, &ctx.pipe_layout))
	ps := vk.DescriptorPoolSize{type = .STORAGE_BUFFER, descriptorCount = NUM_BINDINGS * 2}
	dpi := vk.DescriptorPoolCreateInfo {
		sType         = .DESCRIPTOR_POOL_CREATE_INFO,
		maxSets       = 2,
		poolSizeCount = 1,
		pPoolSizes    = &ps,
	}
	check(vk.CreateDescriptorPool(ctx.device, &dpi, nil, &ctx.desc_pool))
	dsai := vk.DescriptorSetAllocateInfo {
		sType              = .DESCRIPTOR_SET_ALLOCATE_INFO,
		descriptorPool     = ctx.desc_pool,
		descriptorSetCount = 1,
		pSetLayouts        = &ctx.desc_layout,
	}
	check(vk.AllocateDescriptorSets(ctx.device, &dsai, &ctx.desc_set))
	check(vk.AllocateDescriptorSets(ctx.device, &dsai, &ctx.desc_set2))

	qpi := vk.QueryPoolCreateInfo{sType = .QUERY_POOL_CREATE_INFO, queryType = .TIMESTAMP, queryCount = 1024}
	check(vk.CreateQueryPool(ctx.device, &qpi, nil, &ctx.query_pool))
}

@(private = "file")
find_mem :: proc(ctx: ^VkCtx, bits: u32, want: vk.MemoryPropertyFlags, avoid: vk.MemoryPropertyFlags = {}) -> (u32, bool) {
	for i in 0 ..< ctx.mem_props.memoryTypeCount {
		if bits & (1 << i) == 0 do continue
		f := ctx.mem_props.memoryTypes[i].propertyFlags
		// device-coherent / uncached AMD types only when asked for (they bypass the GPU caches: slow)
		av := avoid
		if .DEVICE_COHERENT_AMD not_in want do av += {.DEVICE_COHERENT_AMD, .DEVICE_UNCACHED_AMD}
		if f & want == want && f & av == {} do return i, true
	}
	return 0, false
}

Mem_Kind :: enum {
	Device,       // device local, not host visible
	Host,         // host visible + coherent (cached if possible) for readback / upload
	Device_Host,  // device local + host visible (ReBAR) if available, else Host
	Host_WC,      // host visible + coherent, NOT cached (write-combined): GPU reads are never served stale
	Host_Mb,        // host mailbox: Host, but uncached on the GPU side where the device offers it (AMD)
	Device_Host_Mb, // device mailbox: Device_Host, but uncached on the GPU side where the device offers it (AMD)
}

buffer_create :: proc(ctx: ^VkCtx, size: int, kind: Mem_Kind, bda := false, shared := false) -> (b: Buffer) {
	use_bda := bda || ctx.coopmat2
	fams := [2]u32{ctx.qfi, ctx.xfer_qfi}
	concurrent := shared && ctx.xfer_qfi != ctx.qfi
	b.size = size
	bci := vk.BufferCreateInfo {
		sType       = .BUFFER_CREATE_INFO,
		size        = vk.DeviceSize(max(size, 16)),
		usage       = use_bda ? {.STORAGE_BUFFER, .TRANSFER_SRC, .TRANSFER_DST, .SHADER_DEVICE_ADDRESS} : {.STORAGE_BUFFER, .TRANSFER_SRC, .TRANSFER_DST},
		sharingMode = concurrent ? .CONCURRENT : .EXCLUSIVE,
		queueFamilyIndexCount = concurrent ? 2 : 0,
		pQueueFamilyIndices = concurrent ? &fams[0] : nil,
	}
	check(vk.CreateBuffer(ctx.device, &bci, nil, &b.buf))
	req: vk.MemoryRequirements
	vk.GetBufferMemoryRequirements(ctx.device, b.buf, &req)
	idx: u32
	ok: bool
	switch kind {
	case .Device:
		idx, ok = find_mem(ctx, req.memoryTypeBits, {.DEVICE_LOCAL}, {.HOST_VISIBLE})
		if !ok do idx, ok = find_mem(ctx, req.memoryTypeBits, {.DEVICE_LOCAL})
	case .Host:
		idx, ok = find_mem(ctx, req.memoryTypeBits, {.HOST_VISIBLE, .HOST_COHERENT, .HOST_CACHED})
		if !ok do idx, ok = find_mem(ctx, req.memoryTypeBits, {.HOST_VISIBLE, .HOST_COHERENT})
	case .Host_WC:
		idx, ok = find_mem(ctx, req.memoryTypeBits, {.HOST_VISIBLE, .HOST_COHERENT}, {.HOST_CACHED, .DEVICE_LOCAL})
		if !ok do idx, ok = find_mem(ctx, req.memoryTypeBits, {.HOST_VISIBLE, .HOST_COHERENT}, {.DEVICE_LOCAL})
	case .Device_Host:
		idx, ok = find_mem(ctx, req.memoryTypeBits, {.DEVICE_LOCAL, .HOST_VISIBLE, .HOST_COHERENT})
		if !ok do idx, ok = find_mem(ctx, req.memoryTypeBits, {.HOST_VISIBLE, .HOST_COHERENT})
	case .Host_Mb:
		if ctx.amd_coherent {
			idx, ok = find_mem(ctx, req.memoryTypeBits, {.HOST_VISIBLE, .HOST_COHERENT, .HOST_CACHED, .DEVICE_COHERENT_AMD, .DEVICE_UNCACHED_AMD}, {.DEVICE_LOCAL})
			if !ok do idx, ok = find_mem(ctx, req.memoryTypeBits, {.HOST_VISIBLE, .HOST_COHERENT, .DEVICE_COHERENT_AMD, .DEVICE_UNCACHED_AMD}, {.DEVICE_LOCAL})
		}
		if !ok do idx, ok = find_mem(ctx, req.memoryTypeBits, {.HOST_VISIBLE, .HOST_COHERENT, .HOST_CACHED})
		if !ok do idx, ok = find_mem(ctx, req.memoryTypeBits, {.HOST_VISIBLE, .HOST_COHERENT})
	case .Device_Host_Mb:
		if ctx.amd_coherent do idx, ok = find_mem(ctx, req.memoryTypeBits, {.DEVICE_LOCAL, .HOST_VISIBLE, .HOST_COHERENT, .DEVICE_COHERENT_AMD, .DEVICE_UNCACHED_AMD})
		if !ok do idx, ok = find_mem(ctx, req.memoryTypeBits, {.DEVICE_LOCAL, .HOST_VISIBLE, .HOST_COHERENT})
		if !ok do idx, ok = find_mem(ctx, req.memoryTypeBits, {.HOST_VISIBLE, .HOST_COHERENT})
	}
	if ODIN_DEBUG || os.get_env("GOJO_MEMDBG", context.temp_allocator) != "" do fmt.eprintfln("buffer %d bytes kind %v -> type %d %v", size, kind, idx, ctx.mem_props.memoryTypes[idx].propertyFlags)
	assert(ok, "no suitable memory type")
	mai := vk.MemoryAllocateInfo {
		sType           = .MEMORY_ALLOCATE_INFO,
		allocationSize  = req.size,
		memoryTypeIndex = idx,
	}
	mafi := vk.MemoryAllocateFlagsInfo{sType = .MEMORY_ALLOCATE_FLAGS_INFO, flags = {.DEVICE_ADDRESS}}
	if use_bda do mai.pNext = &mafi
	check(vk.AllocateMemory(ctx.device, &mai, nil, &b.mem))
	check(vk.BindBufferMemory(ctx.device, b.buf, b.mem, 0))
	if .DEVICE_LOCAL in ctx.mem_props.memoryTypes[idx].propertyFlags do ctx.allocated += int(req.size)
	if .HOST_VISIBLE in ctx.mem_props.memoryTypes[idx].propertyFlags {
		p: rawptr
		check(vk.MapMemory(ctx.device, b.mem, 0, vk.DeviceSize(vk.WHOLE_SIZE), {}, &p))
		b.mapped = ([^]u8)(p)
	}
	return
}

buffer_address :: proc(ctx: ^VkCtx, b: Buffer) -> u64 {
	info := vk.BufferDeviceAddressInfo{sType = .BUFFER_DEVICE_ADDRESS_INFO, buffer = b.buf}
	return u64(vk.GetBufferDeviceAddress(ctx.device, &info))
}

buffer_destroy :: proc(ctx: ^VkCtx, b: ^Buffer) {
	if b.buf == 0 do return
	vk.DestroyBuffer(ctx.device, b.buf, nil)
	vk.FreeMemory(ctx.device, b.mem, nil)
	b^ = {}
}

vk_bind_buffers :: proc(ctx: ^VkCtx, bufs: [NUM_BINDINGS]^Buffer) {
	vk_bind_buffers_set(ctx, ctx.desc_set, bufs)
}

vk_bind_buffers_set :: proc(ctx: ^VkCtx, set: vk.DescriptorSet, bufs: [NUM_BINDINGS]^Buffer) {
	infos: [NUM_BINDINGS]vk.DescriptorBufferInfo
	writes: [NUM_BINDINGS]vk.WriteDescriptorSet
	max_range := u64(ctx.props.limits.maxStorageBufferRange) & ~u64(255)
	for i in 0 ..< NUM_BINDINGS {
		rng := u64(bufs[i].size) > max_range ? vk.DeviceSize(max_range) : vk.DeviceSize(vk.WHOLE_SIZE)
		infos[i] = {buffer = bufs[i].buf, offset = 0, range = rng}
		writes[i] = {
			sType           = .WRITE_DESCRIPTOR_SET,
			dstSet          = set,
			dstBinding      = u32(i),
			descriptorCount = 1,
			descriptorType  = .STORAGE_BUFFER,
			pBufferInfo     = &infos[i],
		}
	}
	vk.UpdateDescriptorSets(ctx.device, NUM_BINDINGS, &writes[0], 0, nil)
}

pipeline_create :: proc(ctx: ^VkCtx, name: string, spirv: []u8, spec: []u32 = nil, req_subgroup: u32 = 0) -> Pipeline {
	smci := vk.ShaderModuleCreateInfo {
		sType    = .SHADER_MODULE_CREATE_INFO,
		codeSize = len(spirv),
		pCode    = cast(^u32)raw_data(spirv),
	}
	sm: vk.ShaderModule
	check(vk.CreateShaderModule(ctx.device, &smci, nil, &sm))
	defer vk.DestroyShaderModule(ctx.device, sm, nil)

	entries := make([]vk.SpecializationMapEntry, len(spec), context.temp_allocator)
	for i in 0 ..< len(spec) do entries[i] = {constantID = u32(i), offset = u32(i * 4), size = 4}
	si := vk.SpecializationInfo {
		mapEntryCount = u32(len(spec)),
		pMapEntries   = raw_data(entries),
		dataSize      = len(spec) * 4,
		pData         = raw_data(spec),
	}
	rss := vk.PipelineShaderStageRequiredSubgroupSizeCreateInfo {
		sType                = .PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO,
		requiredSubgroupSize = req_subgroup,
	}
	stage := vk.PipelineShaderStageCreateInfo {
		sType               = .PIPELINE_SHADER_STAGE_CREATE_INFO,
		stage               = {.COMPUTE},
		module              = sm,
		pName               = "main",
		pSpecializationInfo = len(spec) > 0 ? &si : nil,
	}
	if req_subgroup != 0 {
		stage.pNext = &rss
		stage.flags = {.REQUIRE_FULL_SUBGROUPS}
	}
	cpci := vk.ComputePipelineCreateInfo {
		sType  = .COMPUTE_PIPELINE_CREATE_INFO,
		stage  = stage,
		layout = ctx.pipe_layout,
	}
	p: vk.Pipeline
	check(vk.CreateComputePipelines(ctx.device, 0, 1, &cpci, nil, &p))
	return {pipe = p, name = name}
}

cmd_alloc :: proc(ctx: ^VkCtx) -> vk.CommandBuffer {
	cbai := vk.CommandBufferAllocateInfo {
		sType              = .COMMAND_BUFFER_ALLOCATE_INFO,
		commandPool        = ctx.cmd_pool,
		level              = .PRIMARY,
		commandBufferCount = 1,
	}
	cb: vk.CommandBuffer
	check(vk.AllocateCommandBuffers(ctx.device, &cbai, &cb))
	return cb
}

cmd_begin :: proc(ctx: ^VkCtx, cb: vk.CommandBuffer, one_time: bool) {
	ctx.n_dispatch += 1 // a new recording never shares an RHT256 pass with the previous one (gemm_elastic)
	vk.ResetCommandBuffer(cb, {})
	bi := vk.CommandBufferBeginInfo {
		sType = .COMMAND_BUFFER_BEGIN_INFO,
		flags = one_time ? {.ONE_TIME_SUBMIT} : {},
	}
	check(vk.BeginCommandBuffer(cb, &bi))
	vk.CmdBindDescriptorSets(cb, .COMPUTE, ctx.pipe_layout, 0, 1, &ctx.desc_set, 0, nil)
}

cmd_end :: proc(cb: vk.CommandBuffer) {
	check(vk.EndCommandBuffer(cb))
}


BARRIER_CC := false // GOJO_BARRIER_CC=1: cmd_barrier_cs waits for compute only (no transfer in the destination stage)

cmd_barrier :: proc(cb: vk.CommandBuffer) {
	mb := vk.MemoryBarrier2 {
		sType         = .MEMORY_BARRIER_2,
		srcStageMask  = {.COMPUTE_SHADER, .TRANSFER},
		srcAccessMask = {.SHADER_WRITE, .TRANSFER_WRITE},
		dstStageMask  = {.COMPUTE_SHADER, .TRANSFER},
		dstAccessMask = {.SHADER_READ, .SHADER_WRITE, .TRANSFER_READ},
	}
	di := vk.DependencyInfo {
		sType              = .DEPENDENCY_INFO,
		memoryBarrierCount = 1,
		pMemoryBarriers    = &mb,
	}
	vk.CmdPipelineBarrier2(cb, &di)
}

// Barrier after compute dispatches only (no transfer writes since the last barrier): a compute-only source stage is
// measurably cheaper on RADV than cmd_barrier's compute + transfer one. The destination keeps TRANSFER (copies may follow).
cmd_barrier_cs :: proc(cb: vk.CommandBuffer) {
	mb := vk.MemoryBarrier2 {
		sType         = .MEMORY_BARRIER_2,
		srcStageMask  = {.COMPUTE_SHADER},
		srcAccessMask = {.SHADER_WRITE},
		dstStageMask  = {.COMPUTE_SHADER, .TRANSFER},
		dstAccessMask = {.SHADER_READ, .SHADER_WRITE, .TRANSFER_READ},
	}
	if BARRIER_CC {
		mb.dstStageMask = {.COMPUTE_SHADER}
		mb.dstAccessMask = {.SHADER_READ, .SHADER_WRITE}
	}
	di := vk.DependencyInfo {
		sType              = .DEPENDENCY_INFO,
		memoryBarrierCount = 1,
		pMemoryBarriers    = &mb,
	}
	vk.CmdPipelineBarrier2(cb, &di)
}

// push constants are raw u32 words
Prof :: struct {
	enabled: bool,
	n:       u32,
	names:   [1024]string,
}
prof: Prof

cmd_dispatch :: proc(cb: vk.CommandBuffer, ctx: ^VkCtx, p: Pipeline, gx, gy, gz: u32, push: []u32) {
	assert(len(push) * 4 <= PUSH_SIZE)
	ctx.n_dispatch += 1
	defer if prof.enabled && prof.n < 1023 {
		vk.CmdWriteTimestamp(cb, {.COMPUTE_SHADER}, ctx.query_pool, prof.n)
		prof.names[prof.n] = p.name
		prof.n += 1
	}
	vk.CmdBindPipeline(cb, .COMPUTE, p.pipe)
	if len(push) > 0 do vk.CmdPushConstants(cb, ctx.pipe_layout, {.COMPUTE}, 0, u32(len(push) * 4), raw_data(push))
	vk.CmdDispatch(cb, gx, gy, gz)
}

WMMA16 := false // set by vk_init: RDNA3 cooperative-matrix layout (see shaders/mmv_tcw.comp)
SPIN_WAIT := true
submit_wait :: proc(ctx: ^VkCtx, cb: vk.CommandBuffer) {
	cbs := [1]vk.CommandBuffer{cb}
	submit_wait_n(ctx, cbs[:])
}

// One queue submit of several command buffers (executed in order; the caller puts the barriers between them).
submit_wait_n :: proc(ctx: ^VkCtx, cbs: []vk.CommandBuffer) {
	si := vk.SubmitInfo {
		sType              = .SUBMIT_INFO,
		commandBufferCount = u32(len(cbs)),
		pCommandBuffers    = raw_data(cbs),
	}
	check(vk.QueueSubmit(ctx.queue, 1, &si, ctx.fence))
	r := vk.Result.NOT_READY
	if SPIN_WAIT {
		// busy-poll: decode cycles are a few ms, and a blocking wait adds the OS wake-up latency to every one.
		// Bounded: anything still running after ~20 ms falls back to a blocking wait.
		for i := 0; i < 200000 && r == .NOT_READY; i += 1 do r = vk.GetFenceStatus(ctx.device, ctx.fence)
	}
	if r == .NOT_READY do r = vk.WaitForFences(ctx.device, 1, &ctx.fence, true, 10_000_000_000)
	if r != .SUCCESS {
		fmt.eprintln("submit_wait: fence wait failed:", r)
		os.exit(1)
	}
	check(vk.ResetFences(ctx.device, 1, &ctx.fence))
}

// Queued cycles: submit without waiting (the caller owns `fence`), and wait for / reset one such fence.
submit_async :: proc(ctx: ^VkCtx, cbs: []vk.CommandBuffer, fence: vk.Fence) {
	si := vk.SubmitInfo {
		sType              = .SUBMIT_INFO,
		commandBufferCount = u32(len(cbs)),
		pCommandBuffers    = raw_data(cbs),
	}
	check(vk.QueueSubmit(ctx.queue, 1, &si, fence))
}

fence_create :: proc(ctx: ^VkCtx) -> vk.Fence {
	fci := vk.FenceCreateInfo{sType = .FENCE_CREATE_INFO}
	f: vk.Fence
	check(vk.CreateFence(ctx.device, &fci, nil, &f))
	return f
}

fence_wait_reset :: proc(ctx: ^VkCtx, fence_in: vk.Fence) {
	fence := fence_in
	r := vk.Result.NOT_READY
	if SPIN_WAIT {
		for i := 0; i < 200000 && r == .NOT_READY; i += 1 do r = vk.GetFenceStatus(ctx.device, fence)
	}
	if r == .NOT_READY do r = vk.WaitForFences(ctx.device, 1, &fence, true, 10_000_000_000)
	if r != .SUCCESS {
		fmt.eprintln("fence_wait_reset: fence wait failed:", r)
		os.exit(1)
	}
	check(vk.ResetFences(ctx.device, 1, &fence))
}

// Upload host bytes to a device buffer via a staging buffer (chunked).
Uploader :: struct {
	staging: Buffer,
	cb:      vk.CommandBuffer,
	used:    int,
	pending: [dynamic]vk.BufferCopy,
	dst:     vk.Buffer,
}

uploader_init :: proc(ctx: ^VkCtx, u: ^Uploader, size: int) {
	u.staging = buffer_create(ctx, size, .Host)
	u.cb = cmd_alloc(ctx)
}

uploader_flush :: proc(ctx: ^VkCtx, u: ^Uploader) {
	if len(u.pending) == 0 do return
	cmd_begin(ctx, u.cb, true)
	vk.CmdCopyBuffer(u.cb, u.staging.buf, u.dst, u32(len(u.pending)), raw_data(u.pending))
	cmd_end(u.cb)
	submit_wait(ctx, u.cb)
	clear(&u.pending)
	u.used = 0
}

// returns a host pointer of `size` bytes that will land at dst+dst_off on next flush
uploader_alloc :: proc(ctx: ^VkCtx, u: ^Uploader, dst: ^Buffer, dst_off: int, size: int) -> []u8 {
	assert(size <= u.staging.size)
	if u.dst != dst.buf || u.used + size > u.staging.size {
		uploader_flush(ctx, u)
		u.dst = dst.buf
	}
	off := u.used
	u.used += (size + 15) &~ 15
	append(&u.pending, vk.BufferCopy{srcOffset = vk.DeviceSize(off), dstOffset = vk.DeviceSize(dst_off), size = vk.DeviceSize(size)})
	return u.staging.mapped[off:off + size]
}

// Make sure the next allocations totalling `size` bytes (for `dst`) are served without an intermediate flush.
uploader_reserve :: proc(ctx: ^VkCtx, u: ^Uploader, dst: ^Buffer, size: int) {
	if u.dst != dst.buf || u.used + size + 64 > u.staging.size {
		uploader_flush(ctx, u)
		u.dst = dst.buf
	}
}

uploader_destroy :: proc(ctx: ^VkCtx, u: ^Uploader) {
	uploader_flush(ctx, u)
	buffer_destroy(ctx, &u.staging)
	vk.FreeCommandBuffers(ctx.device, ctx.cmd_pool, 1, &u.cb)
	delete(u.pending)
}

_ :: mem
_ :: runtime
