// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

// Information about the PC, for the log and for the automatic limit of the prime table.
#pragma once
#include <cstdint>
#include <string>

namespace Core {
struct SysInfo {
	std::string getOs() const;
	std::string getCpuArchitecture() const;
	std::string getCpuBrand() const;
	// True if the CPU has the instructions and the operating system saves their registers.
	bool hasAVX() const;
	bool hasAVX2() const;
	bool hasAVX512() const;
	uint64_t getPhysicalMemory() const; // In bytes, 0 if unknown
};

inline const SysInfo sysInfo;
}
