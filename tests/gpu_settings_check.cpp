// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

// Tests the settings of the GPUs. In the list of the OpenCL devices, each GPU must have one number, also if two
// platforms list it. The entry of the AMD platform then has the number.
// The test also checks the selection of the GPUs (OpenCLDevices), and settings with one value for all GPUs or one
// value for each GPU.
// With Auto, the RX 5700 XT and the RX 9070 XT must have exactly the specified settings. Other GPUs must have
// settings that fit in their memory. Vega and CDNA GPUs (gfx9) must have Fermat work-groups of 64 and one wave.
#include "GPUSettings.hpp"
#include <cmath>
#include <cstdio>
#include <stdexcept>

static void require(bool value, const std::string &message) {
	if (!value) throw std::runtime_error(message);
}

static OpenCL::DeviceInfo device(unsigned platform, unsigned index, const std::string &platformName, bool gpu, std::optional<OpenCL::PciLocation> pci) {
	OpenCL::DeviceInfo d{};
	d.platform = platform;
	d.device = index;
	d.platformName = platformName;
	d.gpu = gpu;
	d.pci = pci;
	return d;
}

static void numbering() {
	const OpenCL::PciLocation slot3{0, 3, 0, 0}, slot10{0, 10, 0, 0};
	// Mesa lists the GPU in slot 3 before the AMD platform does. A CPU device and a GPU without a PCI address are
	// never combined with another entry.
	std::vector<OpenCL::DeviceInfo> devices{
		device(0, 0, "rusticl", true, slot3),
		device(1, 0, "AMD Accelerated Parallel Processing", true, slot3),
		device(1, 1, "AMD Accelerated Parallel Processing", true, slot10),
		device(2, 0, "Portable Computing Language", false, std::nullopt),
		device(3, 0, "Other", true, std::nullopt),
		device(3, 1, "Other", true, std::nullopt)};
	OpenCL::numberGPUs(devices);
	require(!devices[0].gpuNumber && devices[0].sameAs == 0u, "Mesa's entry of the AMD card must name GPU 0");
	require(devices[1].gpuNumber == 0u && !devices[1].sameAs, "AMD's entry of the first card must be GPU 0");
	require(devices[2].gpuNumber == 1u, "the card of slot 10 must be GPU 1");
	require(!devices[3].gpuNumber && !devices[3].sameAs, "a CPU device has no GPU number");
	require(devices[4].gpuNumber == 2u && devices[5].gpuNumber == 3u, "GPUs without a PCI slot must stay apart");
	require(slot3.text() == "03:00.0" && OpenCL::PciLocation{1, 0x2a, 0x1f, 7}.text() == "0001:2a:1f.7", "PCI slot text");
}

static bool contains(const std::string &text, const std::string &part) {return text.find(part) != std::string::npos;}

static void selection() {
	auto amd([](unsigned platform, unsigned index, const std::string &name, OpenCL::PciLocation pci) {
		auto d(device(platform, index, "AMD Accelerated Parallel Processing", true, pci));
		d.vendor = "Advanced Micro Devices, Inc.";
		d.name = name;
		d.boardName = "AMD Radeon " + name;
		return d;
	});
	std::vector<OpenCL::DeviceInfo> devices{amd(0, 0, "gfx1010:xnack-", {0, 3, 0, 0}), amd(0, 1, "gfx1201", {0, 10, 0, 0}),
		device(1, 0, "NVIDIA CUDA", true, OpenCL::PciLocation{0, 11, 0, 0}), device(2, 0, "Portable Computing Language", false, std::nullopt)};
	devices[2].vendor = "NVIDIA Corporation";
	OpenCL::numberGPUs(devices);
	const Core::Configuration base;
	auto numbers([](const GPUSettings::Selection &s) {
		std::vector<unsigned> n;
		for (const auto &c : s.gpus) n.push_back(*c.gpuNumber);
		return n;
	});
	auto all(GPUSettings::select(base, devices, std::nullopt, false, {}));
	require(all.errors.empty() && numbers(all) == std::vector<unsigned>{0, 1} && all.gpus[1].openCLPlatform == 0 && all.gpus[1].openCLDevice == 1,
		"no OpenCLDevices must select every AMD GPU");
	require(numbers(GPUSettings::select(base, devices, "All"s, true, {})) == std::vector<unsigned>{0, 1}, "OpenCLDevices = All wins over OpenCLDevice");
	auto listed(GPUSettings::select(base, devices, "2, 1"s, false, {}));
	require(listed.errors.empty() && numbers(listed) == std::vector<unsigned>{2, 1} && listed.gpus[0].openCLPlatform == 1, "GPU numbers, any vendor, in the order given");
	require(numbers(GPUSettings::select(base, devices, "0a:00.0, 0000:03:00.0"s, false, {})) == std::vector<unsigned>{1, 0}, "PCI slots");
	require(contains(GPUSettings::select(base, devices, "5"s, false, {}).errors, "There is no GPU 5 for OpenCLDevices"), "an unknown GPU stops the miner");
	require(contains(GPUSettings::select(base, devices, "1, 0a:00.0"s, false, {}).errors, "twice"), "a GPU listed twice stops the miner");
	Core::Configuration legacy;
	legacy.openCLPlatform = 0;
	legacy.openCLDevice = 1;
	require(numbers(GPUSettings::select(legacy, devices, std::nullopt, true, {})) == std::vector<unsigned>{1}, "OpenCLPlatform and OpenCLDevice select one device");
	legacy.openCLDevice = 7;
	require(contains(GPUSettings::select(legacy, devices, std::nullopt, true, {}).errors, "There is no OpenCL device with OpenCLPlatform = 0 and OpenCLDevice = 7"), "a missing OpenCLDevice stops the miner");
	require(contains(GPUSettings::select(base, {devices[2]}, std::nullopt, false, {}).errors, "did not find an AMD GPU"), "without AMD GPUs, All stops the miner");
	// One value for all GPUs, one value for each GPU, and Auto for one or all GPUs
	auto values(GPUSettings::select(base, devices, std::nullopt, false, {{"OpenCLBatchSize", "4096, Auto"}, {"PrimeTableLimit", "8589934591"},
		{"OpenCLPoolLateMaxAgeMs", "Auto, 0"}, {"OpenCLSieveFarSplit", "auto"}}));
	require(values.errors.empty() && values.gpus[0].openCLBatchSize == 4096 && values.gpus[1].openCLBatchSize == base.openCLBatchSize
		&& values.gpus[0].primeTableLimit == 8589934591ULL && values.gpus[1].primeTableLimit == 8589934591ULL
		&& !values.gpus[0].openCLPoolLateMaxAgeMs && values.gpus[1].openCLPoolLateMaxAgeMs == 0u && values.gpus[0].openCLSieveFarSplit == 0 && values.gpus[1].openCLSieveFarSplit == 32,
		"per-GPU values");
	std::string lines;
	for (const auto &line : values.lines) lines += line + "\n";
	require(contains(lines, "GPU 0: AMD Radeon gfx1010:xnack- (gfx1010:xnack-), PCI 03:00.0, OpenCL platform 0 device 0") && contains(lines, "OpenCLBatchSize 4096 (set)")
		&& contains(lines, "OpenCLBatchSize 65536 (Auto)"), "settings lines:\n" + lines);
	require(contains(GPUSettings::select(base, devices, std::nullopt, false, {{"OpenCLSieveFarRounds", "1, 2, 3"}}).errors,
		"OpenCLSieveFarRounds has 3 values, but the number of GPUs is 2"), "a list of the wrong length stops the miner");
	require(contains(GPUSettings::select(base, devices, std::nullopt, false, {{"OpenCLPipelineDepth", "two"}}).errors, "'two' is not a valid value for OpenCLPipelineDepth. Specify Auto or a number"),
		"an unparsable value stops the miner");
	require(contains(GPUSettings::select(base, devices, std::nullopt, false, {{"OpenCLSegmentBits", "4294967296"}}).errors, "'4294967296' is not a valid value for OpenCLSegmentBits"),
		"a value out of range stops the miner");
	require(GPUSettings::list(" a, b ,c,") == std::vector<std::string>{"a", "b", "c", ""}, "list items");
	// Settings with the values Yes and No, for example OpenCLReservationOverlap
	const auto overlap(GPUSettings::select(base, devices, std::nullopt, false, {{"OpenCLReservationOverlap", "no, Auto"}}));
	lines.clear();
	for (const auto &line : overlap.lines) lines += line + "\n";
	require(overlap.errors.empty() && !overlap.gpus[0].openCLReservationOverlap && overlap.gpus[1].openCLReservationOverlap
		&& contains(lines, "OpenCLReservationOverlap No (set)") && contains(lines, "OpenCLReservationOverlap Yes (Auto)"), "Yes or No per GPU:\n" + lines);
	require(contains(GPUSettings::select(base, devices, std::nullopt, false, {{"OpenCLReservationOverlap", "1"}}).errors, "'1' is not a valid value for OpenCLReservationOverlap. Specify Auto, Yes or No"),
		"a number for a Yes or No key stops the miner");
	for (const auto key : GPUSettings::keys) {
		const bool yesNo(std::string(key) == "OpenCLReservationOverlap" || std::string(key) == "OpenCLSieveDeadWords");
		require(GPUSettings::select(base, devices, std::nullopt, false, {{key, yesNo ? "No" : "1"}}).errors.empty(), std::string("every per-GPU key takes a value: ") + key);
	}
}

static OpenCL::DeviceInfo card(const std::string &name, uint64_t global, uint64_t allocation, uint64_t local) {
	auto d(device(0, 0, "AMD Accelerated Parallel Processing", true, OpenCL::PciLocation{0, 3, 0, 0}));
	d.vendor = "Advanced Micro Devices, Inc.";
	d.name = name;
	d.globalMemory = global;
	d.maxAllocation = allocation;
	d.localMemory = local;
	return d;
}

// Tests the PrimeTableLimit of each GPU. The setting has one value for all GPUs, or a list in the order of
// OpenCLDevices. For each Auto in the list, the free memory of that GPU determines the limit. The miner shows a
// warning if a specified value needs more memory than the GPU has free.
static void perCardDepth(OpenCL::DeviceInfo small, OpenCL::DeviceInfo large) {
	OpenCL::DeviceInfo filled(small);
	small.freeMemory = 8000000000ULL;
	filled.freeMemory = 6600000000ULL; // The same GPU, but other programs use a part of its memory
	large.freeMemory = 16500000000ULL;
	std::vector<OpenCL::DeviceInfo> devices{small, filled, large};
	for (unsigned i(0) ; i < 3 ; i++) {
		devices[i].device = i;
		devices[i].pci = OpenCL::PciLocation{0, 3 + i, 0, 0};
	}
	OpenCL::numberGPUs(devices);
	const Core::Configuration base;
	auto depths([&](const std::string &limits, const std::string &order = "0, 1, 2") {
		const auto s(GPUSettings::select(base, devices, order, false, {{"PrimeTableLimit", limits}}));
		require(s.errors.empty() && s.gpus.size() == 3, s.errors);
		std::vector<uint64_t> found;
		for (const auto &gpu : s.gpus) found.push_back(gpu.primeTableLimit);
		return std::make_pair(found, s);
	});
	const uint64_t table33(8589934591ULL);
	const auto automatic(depths("Auto"));
	const uint64_t less(automatic.first[1]);
	require(automatic.first == std::vector<uint64_t>{table33, less, table33} && less > 4294967295ULL && less < table33 && automatic.second.warnings.empty(),
		"Auto by each card's free memory: " + std::to_string(less));
	require(GPUSettings::select(base, devices, "0, 1, 2", false, {}).gpus[1].primeTableLimit == less, "without PrimeTableLimit as with Auto");
	require(depths("4294967295").first == std::vector<uint64_t>(3, 4294967295ULL), "one value for all cards");
	require(depths("4294967295, 1073741823, 17179869183").first == std::vector<uint64_t>{4294967295ULL, 1073741823ULL, 17179869183ULL}, "a value per card");
	require(depths("Auto, auto, 4294967295").first == std::vector<uint64_t>{table33, less, 4294967295ULL}, "Auto per entry");
	require(depths("1073741823, 4294967295, Auto", "2, 0, 1").first == std::vector<uint64_t>{1073741823ULL, 4294967295ULL, less}, "in the order of OpenCLDevices");
	// The PrimeTableLimit of each GPU also determines its big-prime sieve.
	const auto list(depths("1073741823, 4294967295, Auto").second);
	require(!list.gpus[0].openCLSieveDeepPrimeLimit && list.gpus[1].openCLSieveDeepPrimeLimit == 2147483648ULL && list.gpus[2].openCLSieveDeepPrimeLimit == 536870912ULL, "each card's big-prime sieve");
	for (const std::string wrong : {"Auto, Auto", "1073741823, 1073741823, 1073741823, 1073741823"})
		require(contains(GPUSettings::select(base, devices, "0, 1, 2", false, {{"PrimeTableLimit", wrong}}).errors, "values, but the number of GPUs is 3. Specify one value for all GPUs, or one value for each GPU"), "a list of the wrong length stops the miner: " + wrong);
	// The specified value needs more than the free memory of one GPU. The miner uses the value and shows a warning
	// only for this GPU.
	const auto deep(depths("8589934591"));
	require(deep.first == std::vector<uint64_t>(3, table33) && deep.second.warnings.size() == 1 && contains(deep.second.warnings[0], "GPU 1: PrimeTableLimit 8589934591 and the other settings need about 6.4 GiB")
		&& contains(deep.second.warnings[0], "only 6.1 GiB are free"), deep.second.warnings.empty() ? "no warning" : deep.second.warnings[0]);
	std::string lines;
	for (const auto &line : automatic.second.lines) lines += line + "\n";
	require(contains(lines, "PrimeTableLimit " + std::to_string(less) + " (Auto)") && contains(lines, "The GPU has 8.0 GiB, and 6.1 GiB are free."), "the log's lines:\n" + lines);
}

static void automatic() {
	const uint64_t table33(8589934591ULL), table32(4294967295ULL), table31(2147483647ULL);
	const auto defaults(Core::pipelineOptions({}));
	auto expect([&defaults](const OpenCL::DeviceInfo &d, uint64_t table, uint64_t deep, uint32_t rounds, uint32_t split, uint32_t waves, uint32_t local) {
		const auto a(OpenCL::autoSettings(d, defaults));
		require(a.primeTableLimit == table && a.sieveDeepPrimeLimit == deep && a.sieveFarRounds == rounds && a.sieveFarSplit == split && a.prpWaves == waves
			&& a.prpLocalSize == local, d.name + ": " + a.text());
		require(double(a.memory) <= 0.9 * double(d.globalMemory), d.name + " plans more memory than it has: " + a.text());
		return a;
	});
	// The two GPUs on which the settings were measured, with the memory sizes that the AMD runtime 3652 reports
	const auto rx5700xt(card("gfx1010:xnack-", 8573157376ULL, 7059013632ULL, 65536)), rx9070xt(card("gfx1201", 17095983104ULL, 17095983104ULL, 65536));
	const auto a5700(expect(rx5700xt, table33, 2147483648ULL, 0, 0, 0, 32)), a9070(expect(rx9070xt, table33, 536870912ULL, 8, 32, 0, 32));
	// The estimates must be within 2% of the GPU memory that was measured on these GPUs (in GB, refer to
	// benchmarks/).
	auto estimate([&defaults](const OpenCL::DeviceInfo &d, uint64_t limit, uint64_t start, double measured) {
		auto o(defaults);
		o.sieveDeepPrimeLimit = start;
		o.sieveFarSplit = d.name == "gfx1201" ? 32 : 0;
		o.sieveFarRounds = d.name == "gfx1201" ? 8 : 0;
		const double gigabytes(OpenCL::estimatedMemory(d, o, limit).total / 1e9);
		require(std::abs(gigabytes / measured - 1) < 0.02, d.name + " to " + std::to_string(limit) + " from " + std::to_string(start) + ": estimate " + std::to_string(gigabytes) + " GB, measured " + std::to_string(measured));
	});
	estimate(rx5700xt, table32, 0, 3.90);
	estimate(rx5700xt, table33, 2147483648ULL, 6.79);
	estimate(rx9070xt, table31, 0, 5.14);
	estimate(rx9070xt, table33, 2147483648ULL, 10.09);
	estimate(rx9070xt, table33, 536870912ULL, 10.1);
	estimate(rx9070xt, 17179869183ULL, 2147483648ULL, 15.02);
	require(a5700.memory < a9070.memory, "estimates: " + a5700.text() + " | " + a9070.text());
	// A driver with only 32 KiB of local memory has the same settings. An RDNA 4 GPU with 8 GB has a table between
	// 2^32 and 2^33. A GPU with 4 GB has a table of 2^31, and a GPU with 2 GB has a table of 2^30. Both have no
	// big-prime sieve.
	// RDNA GPUs use Fermat work-groups of 32. Vega and CDNA GPUs have waves of 64 work-items, and they use
	// work-groups of 64 and one Fermat wave.
	expect(card("gfx1201", 17095983104ULL, 17095983104ULL, 32768), table33, 536870912ULL, 8, 32, 0, 32);
	expect(card("gfx1200", 8573157376ULL, 7059013632ULL, 65536), 8053063679ULL, 536870912ULL, 8, 32, 0, 32);
	expect(card("gfx1012:xnack-", 4294967296ULL, 3221225472ULL, 65536), table31, 0, 0, 0, 0, 32);
	expect(card("gfx1034", 2147483648ULL, 1610612736ULL, 65536), 1073741823ULL, 0, 0, 0, 0, 32);
	expect(card("gfx1100", 25753026560ULL, 20937965568ULL, 65536), table33, 2147483648ULL, 0, 0, 0, 32);
	expect(card("gfx900:xnack-", 8573157376ULL, 7059013632ULL, 65536), table33, 2147483648ULL, 0, 0, 1, 64);
	expect(card("gfx906:sramecc+:xnack-", 17163091968ULL, 14588628172ULL, 65536), table33, 2147483648ULL, 0, 0, 1, 64);
	// The free memory at the start determines the table, and not the size of the GPU memory. Auto must select the
	// deepest table that fits in addition to the memory that is reserved for the driver.
	uint64_t previous(UINT64_MAX);
	for (const double freeGiB : {15.9, 7.9, 7.3, 6.5, 5.0, 3.5, 2.2}) {
		auto d(rx5700xt);
		d.freeMemory = uint64_t(freeGiB * 1073741824.);
		const auto a(OpenCL::autoSettings(d, defaults));
		const std::string what(std::to_string(freeGiB) + " GiB free: " + a.text());
		require(a.memory + OpenCL::driverReserve <= std::min(*d.freeMemory, d.globalMemory), what + " does not fit");
		require(a.primeTableLimit <= previous, what + ": less memory, deeper table");
		previous = a.primeTableLimit;
		if (*d.freeMemory >= a5700.memory + OpenCL::driverReserve) require(a.primeTableLimit == table33, what); // This table fits
		else { // The next deeper table must not fit
			const uint64_t deeper(a.primeTableLimit >= table32 ? a.primeTableLimit + (1ULL << 28) : 2*a.primeTableLimit + 1);
			auto o(defaults);
			o.sieveDeepPrimeLimit = deeper > a.deepStart ? a.deepStart : 0;
			require(OpenCL::estimatedMemory(d, o, deeper).total + OpenCL::driverReserve > *d.freeMemory, what + ": a deeper table fits");
		}
	}
	{
		auto d(rx5700xt);
		d.freeMemory = 6979321856ULL; // 6.5 GiB
		const auto a(OpenCL::autoSettings(d, defaults));
		require(a.primeTableLimit > table32 && a.primeTableLimit < table33 && a.sieveDeepPrimeLimit == 2147483648ULL, "between 2^32 and 2^33 with 6.5 GiB free: " + a.text());
		d.freeMemory = 100000000ULL;
		require(OpenCL::autoSettings(d, defaults).primeTableLimit == (1ULL << 28) - 1, "the shallowest table where none fits");
		// Larger batches and more queues leave less memory for the table.
		auto o(defaults);
		o.batchSize *= 8;
		o.pipelineDepth = 4;
		d.freeMemory = 6979321856ULL;
		require(OpenCL::autoSettings(d, o).primeTableLimit < a.primeTableLimit, "the other settings' buffers count");
	}
	// The same rules through the settings, with a specified prime table or a specified start of the big-prime sieve
	std::vector<OpenCL::DeviceInfo> devices{rx5700xt};
	OpenCL::numberGPUs(devices);
	const Core::Configuration base;
	auto one([&](const std::map<std::string, std::string> &values) {
		const auto s(GPUSettings::select(base, devices, std::nullopt, false, values));
		require(s.errors.empty() && s.gpus.size() == 1, s.errors);
		return s.gpus[0];
	});
	const auto auto5700(one({}));
	require(auto5700.primeTableLimit == table33 && auto5700.openCLSieveDeepPrimeLimit == 2147483648ULL && auto5700.openCLSieveFarRounds == 0 && auto5700.openCLSieveFarSplit == 0
		&& auto5700.openCLPRPWaves == 0 && auto5700.openCLPRPLocalSize == 32, "the RX 5700 XT's Auto through the configuration");
	require(one({{"PrimeTableLimit", "4294967295"}}).openCLSieveDeepPrimeLimit == 2147483648ULL, "a 2^32 table set by hand keeps the big-prime sieve from 2^31");
	require(one({{"PrimeTableLimit", "2147483647"}}).openCLSieveDeepPrimeLimit == 0, "a 2^31 table set by hand has no big-prime sieve");
	const auto deep30(one({{"OpenCLBigPrimeStart", "1073741824"}}));
	require(deep30.openCLSieveDeepPrimeLimit == 1073741824ULL && deep30.primeTableLimit == table33, "a big-prime start set by hand");
	require(one({{"OpenCLBigPrimeStart", "0"}}).primeTableLimit == table32, "without the big-prime sieve the table ends at 2^32");
	require(one({{"PrimeTableLimit", "0"}}).primeTableLimit == table33 && one({{"PrimeTableLimit", "0"}}).openCLSieveDeepPrimeLimit == 2147483648ULL, "PrimeTableLimit 0 is Auto");
	perCardDepth(rx5700xt, rx9070xt);
	// The miner accepts the old name of the setting as the new name (readLine in Settings.cpp uses
	// GPUSettings::currentName).
	require(GPUSettings::currentName("OpenCLSieveDeepPrimeLimit") == "OpenCLBigPrimeStart" && GPUSettings::currentName("PrimeTableLimit") == "PrimeTableLimit"
		&& one({{GPUSettings::currentName("OpenCLSieveDeepPrimeLimit"), "1073741824"}}).openCLSieveDeepPrimeLimit == 1073741824ULL, "OpenCLSieveDeepPrimeLimit is OpenCLBigPrimeStart");
	// The lanes of the Fermat test. The default is Auto, and the user can specify a value for each GPU. Only 1, 2, 4
	// or 8 lanes and a reuse of 1 to 8 are valid.
	require(auto5700.openCLPRPLanes == 0 && auto5700.openCLPRPLanesFrom == 0 && auto5700.openCLPRPLanesReuse == 1, "Auto lanes by default");
	const auto lanes(one({{"OpenCLPRPLanes", "2"}, {"OpenCLPRPLanesFrom", "1600"}, {"OpenCLPRPLanesReuse", "2"}}));
	require(lanes.openCLPRPLanes == 2 && lanes.openCLPRPLanesFrom == 1600 && lanes.openCLPRPLanesReuse == 2, "lanes set by hand");
	for (const auto &bad : std::vector<std::pair<std::string, std::string>>{{"OpenCLPRPLanes", "3"}, {"OpenCLPRPLanes", "16"},
		{"OpenCLPRPLanesReuse", "0"}, {"OpenCLPRPLanesReuse", "9"}})
		require(!GPUSettings::select(base, devices, std::nullopt, false, {bad}).errors.empty(), bad.first + " = " + bad.second + " was accepted");
	// On Vega, Auto selects other settings for the Fermat test, and the list shows them as Auto. Specified values
	// have priority.
	std::vector<OpenCL::DeviceInfo> vega{card("gfx900:xnack-", 8573157376ULL, 7059013632ULL, 65536)};
	OpenCL::numberGPUs(vega);
	const auto vegaAuto(GPUSettings::select(base, vega, std::nullopt, false, {}));
	std::string lines;
	for (const auto &line : vegaAuto.lines) lines += line + "\n";
	require(vegaAuto.errors.empty() && vegaAuto.gpus.size() == 1 && vegaAuto.gpus[0].openCLPRPWaves == 1 && vegaAuto.gpus[0].openCLPRPLocalSize == 64
		&& contains(lines, "OpenCLPRPWaves 1 (Auto)") && contains(lines, "OpenCLPRPLocalSize 64 (Auto)"), "Vega's Auto through the configuration:\n" + lines);
	const auto vegaSet(GPUSettings::select(base, vega, std::nullopt, false, {{"OpenCLPRPWaves", "2"}, {"OpenCLPRPLocalSize", "32"}}));
	lines.clear();
	for (const auto &line : vegaSet.lines) lines += line + "\n";
	require(vegaSet.errors.empty() && vegaSet.gpus[0].openCLPRPWaves == 2 && vegaSet.gpus[0].openCLPRPLocalSize == 32
		&& contains(lines, "OpenCLPRPWaves 2 (set)") && contains(lines, "OpenCLPRPLocalSize 32 (set)"), "Vega's Fermat settings set by hand:\n" + lines);
}

int main() {
	try {
		numbering();
		selection();
		automatic();
		std::printf("PASS GPU settings: numbering (each card once, AMD's entry kept), selection (All, numbers, PCI slots, one device), per-GPU values, Auto rules, each card's own depth\n");
		return 0;
	} catch (const std::exception &e) {
		std::fprintf(stderr, "FAIL GPU settings: %s\n", e.what());
		return 1;
	}
}
