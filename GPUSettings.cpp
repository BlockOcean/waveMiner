// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

#include "GPUSettings.hpp"
#include <charconv>

namespace GPUSettings {
namespace {
// A setting that accepts one value for each GPU. `maximum` is the largest permitted value, and 1 means Yes or No. `set`
// writes the value to the Configuration of a GPU. `show` returns the value for the startup messages.
struct Setting {
	const char *key;
	uint64_t maximum;
	void (*set)(Core::Configuration&, uint64_t);
	std::string (*show)(const Core::Configuration&);
};
const std::vector<Setting> settings{
	{"PrimeTableLimit", UINT64_MAX, [](Core::Configuration &c, uint64_t v) {c.primeTableLimit = v;}, [](const Core::Configuration &c) {return std::to_string(c.primeTableLimit);}},
	{"OpenCLBigPrimeStart", UINT64_MAX, [](Core::Configuration &c, uint64_t v) {c.openCLSieveDeepPrimeLimit = v;}, [](const Core::Configuration &c) {return std::to_string(c.openCLSieveDeepPrimeLimit);}},
	{"OpenCLSieveFarRounds", UINT32_MAX, [](Core::Configuration &c, uint64_t v) {c.openCLSieveFarRounds = v;}, [](const Core::Configuration &c) {return std::to_string(c.openCLSieveFarRounds);}},
	{"OpenCLSieveFarStage", UINT32_MAX, [](Core::Configuration &c, uint64_t v) {c.openCLSieveFarStage = v;}, [](const Core::Configuration &c) {return std::to_string(c.openCLSieveFarStage);}},
	{"OpenCLSieveNearSplit", UINT32_MAX, [](Core::Configuration &c, uint64_t v) {c.openCLSieveNearSplit = v;}, [](const Core::Configuration &c) {return std::to_string(c.openCLSieveNearSplit);}},
	{"OpenCLSieveFarSplit", UINT32_MAX, [](Core::Configuration &c, uint64_t v) {c.openCLSieveFarSplit = v;}, [](const Core::Configuration &c) {return std::to_string(c.openCLSieveFarSplit);}},
	{"OpenCLSieveDeadWords", 1, [](Core::Configuration &c, uint64_t v) {c.openCLSieveDeadWords = v;}, [](const Core::Configuration &c) {return c.openCLSieveDeadWords ? "Yes"s : "No"s;}},
	{"OpenCLSieveWindowSegments", UINT64_MAX, [](Core::Configuration &c, uint64_t v) {c.openCLSieveWindowSegments = v;}, [](const Core::Configuration &c) {return std::to_string(c.openCLSieveWindowSegments);}},
	{"OpenCLSegmentBits", UINT32_MAX, [](Core::Configuration &c, uint64_t v) {c.openCLSegmentBits = v;}, [](const Core::Configuration &c) {return std::to_string(c.openCLSegmentBits);}},
	{"OpenCLBatchSize", UINT64_MAX, [](Core::Configuration &c, uint64_t v) {c.openCLBatchSize = v;}, [](const Core::Configuration &c) {return std::to_string(c.openCLBatchSize);}},
	{"OpenCLPipelineDepth", UINT32_MAX, [](Core::Configuration &c, uint64_t v) {c.openCLPipelineDepth = v;}, [](const Core::Configuration &c) {return std::to_string(c.openCLPipelineDepth);}},
	{"OpenCLCommandWindow", UINT32_MAX, [](Core::Configuration &c, uint64_t v) {c.openCLCommandWindow = v;}, [](const Core::Configuration &c) {return std::to_string(c.openCLCommandWindow);}},
	{"OpenCLPRPWaves", UINT32_MAX, [](Core::Configuration &c, uint64_t v) {c.openCLPRPWaves = v;}, [](const Core::Configuration &c) {return std::to_string(c.openCLPRPWaves);}},
	// In the Configuration, 0 means Auto. The GPU family and the size of the candidates then determine the number of
	// lanes. The values 1, 2, 4 and 8 specify this number.
	{"OpenCLPRPLanes", 8, [](Core::Configuration &c, uint64_t v) {c.openCLPRPLanes = v;}, [](const Core::Configuration &c) {return std::to_string(c.openCLPRPLanes);}},
	{"OpenCLPRPLanesFrom", UINT32_MAX, [](Core::Configuration &c, uint64_t v) {c.openCLPRPLanesFrom = v;}, [](const Core::Configuration &c) {return std::to_string(c.openCLPRPLanesFrom);}},
	{"OpenCLPRPLanesReuse", 8, [](Core::Configuration &c, uint64_t v) {c.openCLPRPLanesReuse = v;}, [](const Core::Configuration &c) {return std::to_string(c.openCLPRPLanesReuse);}},
	{"OpenCLPRPLocalSize", UINT32_MAX, [](Core::Configuration &c, uint64_t v) {c.openCLPRPLocalSize = v;}, [](const Core::Configuration &c) {return std::to_string(c.openCLPRPLocalSize);}},
	{"OpenCLExponentBits", UINT32_MAX, [](Core::Configuration &c, uint64_t v) {c.openCLExponentBits = v;}, [](const Core::Configuration &c) {return std::to_string(c.openCLExponentBits);}},
	{"OpenCLPoolCapacity", UINT64_MAX, [](Core::Configuration &c, uint64_t v) {c.openCLPoolCapacity = v;}, [](const Core::Configuration &c) {return std::to_string(c.openCLPoolCapacity);}},
	{"OpenCLPoolTargetFill", UINT64_MAX, [](Core::Configuration &c, uint64_t v) {c.openCLPoolTargetFill = v;}, [](const Core::Configuration &c) {return std::to_string(c.openCLPoolTargetFill);}},
	{"OpenCLPoolMaxAgeMs", UINT64_MAX, [](Core::Configuration &c, uint64_t v) {c.openCLPoolMaxAgeMs = v;}, [](const Core::Configuration &c) {return std::to_string(c.openCLPoolMaxAgeMs);}},
	{"OpenCLPoolLateMaxAgeMs", UINT64_MAX, [](Core::Configuration &c, uint64_t v) {c.openCLPoolLateMaxAgeMs = v;}, [](const Core::Configuration &c) {return std::to_string(c.openCLPoolLateMaxAgeMs.value_or(c.openCLPoolMaxAgeMs));}},
	{"OpenCLReservoirMaxAgeMs", UINT64_MAX, [](Core::Configuration &c, uint64_t v) {c.openCLReservoirMaxAgeMs = v;}, [](const Core::Configuration &c) {return std::to_string(c.openCLReservoirMaxAgeMs);}},
	{"OpenCLReservationOverlap", 1, [](Core::Configuration &c, uint64_t v) {c.openCLReservationOverlap = v;}, [](const Core::Configuration &c) {return c.openCLReservationOverlap ? "Yes"s : "No"s;}}};

std::string lower(std::string text) {
	std::transform(text.begin(), text.end(), text.begin(), [](unsigned char c) {return std::tolower(c);});
	return text;
}
std::optional<uint64_t> number(const std::string &text, const int base = 10) {
	uint64_t value(0);
	const auto parsed(std::from_chars(text.data(), text.data() + text.size(), value, base));
	if (text.empty() || parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size()) return std::nullopt;
	return value;
}
// Reads "03:00.0" or "0000:03:00.0". The numbers are hexadecimal.
std::optional<OpenCL::PciLocation> slot(const std::string &text) {
	const auto dot(text.rfind('.')), colon(text.rfind(':', dot));
	if (dot == std::string::npos || colon == std::string::npos) return std::nullopt;
	const auto domainColon(colon ? text.rfind(':', colon - 1) : std::string::npos);
	const auto domain(domainColon == std::string::npos ? std::optional<uint64_t>(0) : number(text.substr(0, domainColon), 16));
	const auto bus(number(text.substr(domainColon == std::string::npos ? 0 : domainColon + 1, colon - (domainColon == std::string::npos ? 0 : domainColon + 1)), 16));
	const auto device(number(text.substr(colon + 1, dot - colon - 1), 16)), function(number(text.substr(dot + 1), 16));
	if (!domain || !bus || !device || !function || *domain > UINT32_MAX || *bus > 255 || *device > 31 || *function > 7) return std::nullopt;
	return OpenCL::PciLocation{uint32_t(*domain), uint32_t(*bus), uint32_t(*device), uint32_t(*function)};
}
bool amd(const OpenCL::DeviceInfo &device) {
	return device.vendor.find("Advanced Micro Devices") != std::string::npos || device.vendor == "AMD" || device.name.rfind("gfx", 0) == 0;
}
}

Selection select(const Core::Configuration &base, const std::vector<OpenCL::DeviceInfo> &devices,
	const std::optional<std::string> &openCLDevices, const bool single, const std::map<std::string, std::string> &values,
	const bool anyVendor) {
	Selection selection;
	std::vector<const OpenCL::DeviceInfo*> chosen;
	// OpenCLDevices selects the GPUs. Without it, OpenCLPlatform and OpenCLDevice select one device. Without all three
	// settings, the miner uses each AMD GPU.
	if (openCLDevices && !(list(*openCLDevices).size() == 1 && lower(list(*openCLDevices)[0]) == "all")) {
		for (const auto &entry : list(*openCLDevices)) {
			const OpenCL::DeviceInfo *found(nullptr);
			const auto gpu(number(entry));
			const auto location(slot(entry));
			for (const auto &device : devices) {
				if (device.gpuNumber && ((gpu && *device.gpuNumber == *gpu) || (location && device.pci && *device.pci == *location)))
					found = &device;
			}
			if (!found)
				selection.errors += "There is no GPU "s + entry + " for OpenCLDevices. To list the GPUs, run waveMiner --list-opencl-devices.\n"s;
			else if (std::find(chosen.begin(), chosen.end(), found) != chosen.end())
				selection.errors += "OpenCLDevices contains GPU "s + entry + " twice. Specify each GPU only once.\n"s;
			else
				chosen.push_back(found);
		}
	}
	else if (single && !openCLDevices) {
		for (const auto &device : devices) {
			if (device.platform == base.openCLPlatform && device.device == base.openCLDevice)
				chosen.push_back(&device);
		}
		if (chosen.empty())
			selection.errors += "There is no OpenCL device with OpenCLPlatform = "s + std::to_string(base.openCLPlatform) + " and OpenCLDevice = "s + std::to_string(base.openCLDevice) + ". To list the devices, run waveMiner --list-opencl-devices.\n"s;
	}
	else {
		for (const auto &device : devices) {
			if (device.gpuNumber && (anyVendor || amd(device)))
				chosen.push_back(&device);
		}
		if (chosen.empty())
			selection.errors += "waveMiner did not find an AMD GPU. Check the driver of the GPU. To list all devices, run waveMiner --list-opencl-devices.\n"s;
	}
	if (chosen.empty()) return selection;
	// The values that the user specified for each GPU. Auto adds no value, and the GPU then uses its own.
	std::vector<std::map<std::string, uint64_t>> set(chosen.size());
	for (const auto &value : values) {
		const auto setting(std::find_if(settings.begin(), settings.end(), [&value](const Setting &s) {return value.first == s.key;}));
		if (setting == settings.end()) continue;
		const auto items(list(value.second));
		if (items.size() != 1 && items.size() != chosen.size()) {
			selection.errors += value.first + " has "s + std::to_string(items.size()) + " values, but the number of GPUs is "s + std::to_string(chosen.size())
				+ ". Specify one value for all GPUs, or one value for each GPU.\n"s;
			continue;
		}
		for (size_t i(0) ; i < chosen.size() ; i++) {
			const auto &item(items[items.size() == 1 ? 0 : i]);
			if (lower(item) == "auto") continue;
			const bool yesNo(setting->maximum == 1);
			const auto parsed(yesNo ? (lower(item) == "yes" ? std::optional<uint64_t>(1) : lower(item) == "no" ? std::optional<uint64_t>(0) : std::nullopt) : number(item));
			if (!parsed || *parsed > setting->maximum) {
				selection.errors += "'"s + item + "' is not a valid value for "s + value.first + (yesNo ? ". Specify Auto, Yes or No.\n"s : ". Specify Auto or a number up to "s + std::to_string(setting->maximum) + ".\n"s);
				break;
			}
			if ((value.first == "OpenCLPRPLanes" && *parsed != 1 && *parsed != 2 && *parsed != 4 && *parsed != 8) || (value.first == "OpenCLPRPLanesReuse" && !*parsed)) {
				selection.errors += "'"s + item + "' is not a valid value for "s + value.first + (value.first == "OpenCLPRPLanes" ? ". Specify Auto, 1, 2, 4 or 8.\n"s : ". Specify Auto or a number from 1 to 8.\n"s);
				break;
			}
			if (value.first == "PrimeTableLimit" && !*parsed) continue; // 0 means Auto, as for CPU mining
			set[i][value.first] = *parsed;
		}
	}
	if (!selection.errors.empty()) return selection;
	for (size_t i(0) ; i < chosen.size() ; i++) {
		const auto &device(*chosen[i]);
		Core::Configuration c(base);
		c.gpus.clear();
		c.openCLPlatform = device.platform;
		c.openCLDevice = device.device;
		c.gpuNumber = device.gpuNumber ? *device.gpuNumber : static_cast<uint16_t>(i);
		for (const auto &setting : settings) {
			const auto value(set[i].find(setting.key));
			if (value != set[i].end()) setting.set(c, value->second);
		}
		// A setting with Auto uses the rule for the GPU (OpenCL::autoSettings). The rule for the prime table also uses
		// the values that the user specified for OpenCLBigPrimeStart and OpenCLSieveFarSplit.
		const auto given([&set, i](const char *key) {
			const auto value(set[i].find(key));
			return value == set[i].end() ? std::optional<uint64_t>() : std::optional<uint64_t>(value->second);
		});
		const auto farSplit(given("OpenCLSieveFarSplit"));
		// A pool or a node sends its pattern later. Until then, the miner assumes 7 members.
		const unsigned members(std::max<size_t>(7, c.pattern.size()));
		const auto rules(OpenCL::autoSettings(device, Core::pipelineOptions(c), given("OpenCLBigPrimeStart"), farSplit ? std::optional<uint32_t>(*farSplit) : std::nullopt, members));
		if (!given("OpenCLSieveFarRounds")) c.openCLSieveFarRounds = rules.sieveFarRounds;
		if (!farSplit) c.openCLSieveFarSplit = rules.sieveFarSplit;
		if (!given("OpenCLPRPWaves")) c.openCLPRPWaves = rules.prpWaves;
		if (!given("OpenCLPRPLocalSize")) c.openCLPRPLocalSize = rules.prpLocalSize;
		if (!given("PrimeTableLimit")) c.primeTableLimit = rules.primeTableLimit;
		if (!given("OpenCLBigPrimeStart"))
			c.openCLSieveDeepPrimeLimit = given("PrimeTableLimit") ? (rules.deepStart < c.primeTableLimit ? rules.deepStart : 0) : rules.sieveDeepPrimeLimit;
		selection.lines.push_back("GPU "s + std::to_string(*c.gpuNumber) + ": "s + device.boardName + (device.boardName != device.name ? " ("s + device.name + ")"s : ""s)
			+ ", PCI "s + (device.pci ? device.pci->text() : "unknown"s) + ", OpenCL platform "s + std::to_string(device.platform) + " device "s + std::to_string(device.device));
		std::string line("\t");
		for (const auto &setting : settings) {
			const std::string item(std::string(setting.key) + " "s + setting.show(c) + (set[i].count(setting.key) ? " (set)"s : " (Auto)"s));
			if (line.size() > 1 && line.size() + item.size() > 110) {
				selection.lines.push_back(line);
				line = "\t";
			}
			line += (line.size() > 1 ? ", "s : ""s) + item;
		}
		selection.lines.push_back(line);
		// The memory that these settings need, and the memory of the GPU. If the GPU does not have enough memory, the
		// driver moves buffers to the memory of the PC.
		const auto gib([](const uint64_t bytes) {return Core::doubleToString(static_cast<double>(bytes)/1073741824., 1);});
		const uint64_t memory(OpenCL::estimatedMemory(device, Core::pipelineOptions(c), c.primeTableLimit, members).total), free(std::min(device.freeMemory.value_or(device.globalMemory), device.globalMemory));
		selection.lines.push_back("\tMemory: The miner needs about "s + gib(memory) + " GiB. The GPU has "s + gib(device.globalMemory) + " GiB"s
			+ (device.freeMemory ? ", and "s + gib(free) + " GiB are free."s : "."s));
		if (memory > free)
			selection.warnings.push_back("GPU "s + std::to_string(*c.gpuNumber) + ": PrimeTableLimit "s + std::to_string(c.primeTableLimit) + " and the other settings need about "s + gib(memory) + " GiB of GPU memory, but only "s
				+ gib(free) + " GiB are free. The GPU can then use the slower memory of the PC, or mining can fail to start. Close other programs that use this GPU, or set a lower PrimeTableLimit for it."s);
		selection.gpus.push_back(c);
	}
	return selection;
}
}
