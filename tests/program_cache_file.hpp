// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

// Reads and changes the cache files of the programs for the tests. The format is defined in OpenCL.cpp. A file has
// three header lines (the format, the key, and the size and the FNV-1a hash of the binary) and then the binary.
#pragma once
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ProgramCacheFile {
inline std::string read(const std::filesystem::path &file) {
	std::ifstream in(file, std::ios::binary);
	if (!in) throw std::runtime_error("Cannot read " + file.u8string());
	return std::string(std::istreambuf_iterator<char>(in), {});
}
inline void write(const std::filesystem::path &file, const std::string &bytes) {
	std::ofstream out(file, std::ios::binary | std::ios::trunc);
	out.write(bytes.data(), std::streamsize(bytes.size()));
	if (!out) throw std::runtime_error("Cannot write " + file.u8string());
}
inline uint64_t fnv1a(const std::string &bytes) {
	uint64_t hash = 0xcbf29ce484222325ull;
	for (unsigned char byte : bytes) {
		hash ^= byte;
		hash *= 0x100000001b3ull;
	}
	return hash;
}
// Returns the header lines with their newlines, and the binary.
inline std::pair<std::string, std::string> split(const std::string &bytes) {
	size_t end = 0;
	for (int line = 0 ; line < 3 ; ++line) {
		end = bytes.find('\n', end);
		if (end == std::string::npos) throw std::runtime_error("Program cache file without a header");
		++end;
	}
	if (end == bytes.size()) throw std::runtime_error("Program cache file without a binary");
	return {bytes.substr(0, end), bytes.substr(end)};
}
// Returns the same file, with the same format and key, but with a different binary.
inline std::string withBinary(const std::string &bytes, const std::string &binary) {
	const auto header = split(bytes).first;
	const auto key = header.substr(0, header.rfind('\n', header.size() - 2) + 1);
	char sizes[64];
	std::snprintf(sizes, sizeof(sizes), "%zu %016llx\n", binary.size(), static_cast<unsigned long long>(fnv1a(binary)));
	return key + sizes + binary;
}
inline std::vector<std::filesystem::path> files(const std::filesystem::path &folder, const std::string &extension = ".bin") {
	std::vector<std::filesystem::path> found;
	if (std::filesystem::exists(folder))
		for (const auto &entry : std::filesystem::directory_iterator(folder))
			if (entry.path().extension() == extension) found.push_back(entry.path());
	return found;
}
}
