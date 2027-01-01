// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

// The GPUs that the miner uses and their settings, from the settings file. OpenCLDevices selects the GPUs. Each setting
// for GPUs accepts one value for all GPUs, or a list with commas. The list has one value for each selected GPU, in the
// same order. With Auto or without a value, the miner uses the rule for the GPU (OpenCL::autoSettings) or the default.
#ifndef HEADER_GPUSettings_hpp
#define HEADER_GPUSettings_hpp

#include <algorithm>
#include <array>
#include <map>
#include <optional>
#include <string>
#include <vector>
#include "Core.hpp"

namespace GPUSettings {
// The settings that accept one value for each GPU.
inline const std::array<const char*, 24> keys{
	"PrimeTableLimit", "OpenCLBigPrimeStart", "OpenCLSieveFarRounds", "OpenCLSieveFarStage", "OpenCLSieveNearSplit",
	"OpenCLSieveFarSplit", "OpenCLSieveDeadWords", "OpenCLSieveWindowSegments", "OpenCLSegmentBits", "OpenCLBatchSize", "OpenCLPipelineDepth",
	"OpenCLCommandWindow", "OpenCLPRPWaves", "OpenCLPRPLanes", "OpenCLPRPLanesFrom", "OpenCLPRPLanesReuse",
	"OpenCLPRPLocalSize", "OpenCLExponentBits", "OpenCLPoolCapacity",
	"OpenCLPoolTargetFill", "OpenCLPoolMaxAgeMs", "OpenCLPoolLateMaxAgeMs", "OpenCLReservoirMaxAgeMs", "OpenCLReservationOverlap"};
inline bool perGPU(const std::string &key) {
	return std::find(keys.begin(), keys.end(), key) != keys.end();
}
// The renamed settings, with the old name and the new name. The miner still accepts the old names.
inline const std::map<std::string, std::string> renamed{
	{"OpenCLSieveDeepPrimeLimit", "OpenCLBigPrimeStart"}};
// Returns the new name of a renamed setting, else the name as the user wrote it.
inline std::string currentName(const std::string &key) {
	const auto entry(renamed.find(key));
	return entry == renamed.end() ? key : entry->second;
}
// Converts "a, b ,c" to {"a", "b", "c"}.
inline std::vector<std::string> list(const std::string &value) {
	std::vector<std::string> items;
	std::string item;
	auto add([&] {
		const auto first(item.find_first_not_of(" \t")), last(item.find_last_not_of(" \t"));
		items.push_back(first == std::string::npos ? ""s : item.substr(first, last - first + 1));
		item.clear();
	});
	for (const char c : value) {
		if (c == ',') add();
		else item += c;
	}
	add();
	return items;
}

#ifdef WAVEMINER_ENABLE_OPENCL
// The result of the selection. `gpus` has the settings of each selected GPU for Core (Configuration::gpus). `lines` has
// the startup messages for each GPU, with its settings, marked (Auto) or (set), and its memory. `warnings` has a
// message for each GPU whose settings need more memory than is free. If `errors` is not empty, the selection failed.
// The miner then stops at the start, or it refuses the change during mining.
struct Selection {
	std::vector<Core::Configuration> gpus;
	std::vector<std::string> lines, warnings;
	std::string errors;
};
// Selects the GPUs and calculates their settings. `base` has the settings of the process and the defaults, `devices`
// has the numbered devices, and `values` has the values as the user wrote them. `openCLDevices` is the setting
// OpenCLDevices. Without it, the miner uses all AMD GPUs or, if `single` is true, the device from OpenCLPlatform and
// OpenCLDevice. With `anyVendor`, All selects every numbered device (for the tests).
Selection select(const Core::Configuration &base, const std::vector<OpenCL::DeviceInfo> &devices,
	const std::optional<std::string> &openCLDevices, bool single, const std::map<std::string, std::string> &values,
	bool anyVendor = false);
#endif
}

#endif
