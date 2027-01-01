// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

// The files of a GPU on Linux, in the folder of the amdgpu driver for this GPU under /sys. The miner finds a GPU only
// by its PCI address, so that it does not confuse identical GPUs.
#ifndef HEADER_Sysfs_hpp
#define HEADER_Sysfs_hpp

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#include <vector>
#include "OpenCL.hpp"

namespace Sysfs {
// For tests only. The environment variable WAVEMINER_TEST_SYSFS specifies a folder that replaces /sys.
inline std::filesystem::path root() {
	const char *test(std::getenv("WAVEMINER_TEST_SYSFS"));
	return test ? test : "/sys";
}

inline std::filesystem::path devices(const std::filesystem::path &root) {return root/"bus"/"pci"/"devices";}

// The folder of the GPU, for example "0000:03:00.0".
inline std::filesystem::path device(const std::filesystem::path &root, const OpenCL::PciLocation &pci) {
	char name[32];
	std::snprintf(name, sizeof(name), "%04x:%02x:%02x.%x", pci.domain, pci.bus, pci.device, pci.function);
	return devices(root)/name;
}

// The folder with the sensors, the power limit and the fan of the GPU, for example hwmon/hwmon2. Empty if there is
// none.
inline std::filesystem::path hwmon(const std::filesystem::path &device) {
	std::vector<std::filesystem::path> folders;
	std::error_code error;
	for (std::filesystem::directory_iterator entry(device/"hwmon", error), end ; !error && entry != end ; entry.increment(error)) {
		if (entry->path().filename().string().rfind("hwmon", 0) == 0) folders.push_back(entry->path());
	}
	return folders.empty() ? std::filesystem::path() : *std::min_element(folders.begin(), folders.end());
}

// Returns the number at the start of a file. The result is empty if the read fails, for example because the driver does
// not support the file.
inline std::optional<double> number(const std::filesystem::path &file) {
	std::ifstream stream(file);
	double value;
	if (stream >> value) return value;
	return std::nullopt;
}
}

#endif
