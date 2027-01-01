// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

#include "SysInfo.hpp"
#if defined(__x86_64__)
#include <cpuid.h>
#endif
#if defined(_WIN32)
#include <windows.h>
#else
#include <unistd.h>
#endif

namespace Core {
std::string SysInfo::getOs() const {
#if defined(_WIN32)
	return "Windows";
#else
	return "Linux";
#endif
}

std::string SysInfo::getCpuArchitecture() const {
#if defined(__x86_64__)
	return "x64";
#elif defined(__aarch64__)
	return "Arm64";
#else
	return "Unknown";
#endif
}

uint64_t SysInfo::getPhysicalMemory() const {
#if defined(_WIN32)
	MEMORYSTATUSEX memory{};
	memory.dwLength = sizeof(memory);
	return GlobalMemoryStatusEx(&memory) ? memory.ullTotalPhys : 0;
#else
	const long pages(sysconf(_SC_PHYS_PAGES)), pageSize(sysconf(_SC_PAGESIZE));
	return pages > 0 && pageSize > 0 ? static_cast<uint64_t>(pages)*pageSize : 0;
#endif
}

#if defined(__x86_64__)
bool SysInfo::hasAVX() const {return __builtin_cpu_supports("avx");}
bool SysInfo::hasAVX2() const {return __builtin_cpu_supports("avx2");}
bool SysInfo::hasAVX512() const {return __builtin_cpu_supports("avx512f");}

std::string SysInfo::getCpuBrand() const {
	// The name has 48 characters. Each of three CPUID leaves returns 16 of them.
	constexpr unsigned int firstLeaf(0x80000002), leaves(3);
	if (__get_cpuid_max(0x80000000, nullptr) < firstLeaf + leaves - 1) return "Unknown x64 CPU";
	unsigned int name[4*leaves + 1]{};
	for (unsigned int i(0) ; i < leaves ; i++)
		__cpuid(firstLeaf + i, name[4*i], name[4*i + 1], name[4*i + 2], name[4*i + 3]);
	return reinterpret_cast<const char*>(name);
}
#else
bool SysInfo::hasAVX() const {return false;}
bool SysInfo::hasAVX2() const {return false;}
bool SysInfo::hasAVX512() const {return false;}
std::string SysInfo::getCpuBrand() const {return "Unknown CPU";}
#endif
}
