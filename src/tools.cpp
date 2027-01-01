// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT
// Contains parts of rieMiner, (c) 2017-2025 Pttn and contributors (https://riecoin.xyz/rieMiner), MIT license

#include "tools.hpp"
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iostream>
#ifdef _WIN32
#include <psapi.h>
#else
#include <sys/resource.h>
#endif

void waitForUser() {
	flushConsole();
	std::cout << "Press Enter to continue..." << std::flush;
	std::string line;
	std::getline(std::cin, line);
}

// The CPU time (user and system) and the peak memory of the process.
struct HostUsage {
	double userSeconds{0.}, systemSeconds{0.};
	uint64_t peakMemory{0}; // In bytes
};
static HostUsage hostUsage() {
	HostUsage usage;
#ifdef _WIN32
	FILETIME creation, exit, kernel, user;
	if (GetProcessTimes(GetCurrentProcess(), &creation, &exit, &kernel, &user)) {
		const auto seconds([](const FILETIME &t) {return static_cast<double>((static_cast<uint64_t>(t.dwHighDateTime) << 32) | t.dwLowDateTime)/1e7;}); // 100 ns units
		usage.userSeconds = seconds(user);
		usage.systemSeconds = seconds(kernel);
	}
	PROCESS_MEMORY_COUNTERS memory;
	if (GetProcessMemoryInfo(GetCurrentProcess(), &memory, sizeof(memory)))
		usage.peakMemory = memory.PeakWorkingSetSize;
#else
	struct rusage self;
	if (getrusage(RUSAGE_SELF, &self) == 0) {
		usage.userSeconds = static_cast<double>(self.ru_utime.tv_sec) + static_cast<double>(self.ru_utime.tv_usec)/1e6;
		usage.systemSeconds = static_cast<double>(self.ru_stime.tv_sec) + static_cast<double>(self.ru_stime.tv_usec)/1e6;
		usage.peakMemory = static_cast<uint64_t>(self.ru_maxrss)*1024ULL; // ru_maxrss is in KiB on Linux
	}
#endif
	return usage;
}

std::string hostUsageStr() {
	const HostUsage usage(hostUsage());
	return "Host: CPU "s + Core::doubleToString(usage.userSeconds + usage.systemSeconds, 1) + " s (user "s + Core::doubleToString(usage.userSeconds, 1)
		+ " s, system "s + Core::doubleToString(usage.systemSeconds, 1) + " s), peak memory "s + Core::doubleToString(static_cast<double>(usage.peakMemory)/1073741824., 2) + " GiB"s;
}

// Returns a new file name, for example waveMiner_debug_2026-12-23_141503.log. If this file exists, the name has _1, _2,
// ... before .log.
static std::string newDebugFile() {
	const std::time_t now(std::time(nullptr));
	char date[32];
	std::strftime(date, sizeof(date), "%Y-%m-%d_%H%M%S", std::localtime(&now));
	const std::string name("waveMiner_debug_"s + date);
	std::string path(name + ".log"s);
	for (int i(1) ; std::filesystem::exists(path) ; i++) path = name + "_"s + std::to_string(i) + ".log"s;
	return path;
}

std::string Logger::startDebugFile() {
	std::lock_guard<std::recursive_mutex> lock(_mutex);
	_path = newDebugFile();
	_debugFile = DebugFile::Written;
	logDebug(std::exchange(_waiting, {}));
	return _path;
}

void Logger::noDebugFile() {
	std::lock_guard<std::recursive_mutex> lock(_mutex);
	_debugFile = DebugFile::Off;
	_waiting.clear();
}

void Logger::log(const std::string &message, const MessageType &type) {
	logDebug(message);
	_display.print(message, type);
}

void Logger::logPlain(const std::string &message, const MessageType &type) {
	logDebug(message);
	_display.printPlain(message, type);
}

void Logger::logDebug(const std::string &message) {
	std::lock_guard<std::recursive_mutex> lock(_mutex);
	if (_debugFile == DebugFile::Undecided) _waiting += message;
	if (_debugFile != DebugFile::Written) return;
	std::ofstream file(_path, std::ios::app);
	file << message << std::flush;
	if (!file && !_failed) _display.print("waveMiner cannot write to the debug file "s + _path + "\n"s, MessageType::ERROR);
	_failed = !file;
}
