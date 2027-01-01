// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

#pragma once
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <optional>

namespace OpenCL {
inline uint64_t checkedAdd(uint64_t a, uint64_t b, const char *label) {
	if (b > UINT64_MAX - a) throw std::overflow_error(std::string(label) + ": uint64 addition overflow");
	return a + b;
}
inline uint64_t checkedMultiply(uint64_t a, uint64_t b, const char *label) {
	if (a && b > UINT64_MAX / a) throw std::overflow_error(std::string(label) + ": uint64 multiplication overflow");
	return a * b;
}
inline uint64_t checkedRoundUp(uint64_t a, uint64_t alignment, const char *label) {
	if (!alignment) throw std::invalid_argument(std::string(label) + ": zero alignment");
	const auto remainder = a % alignment;
	return remainder ? checkedAdd(a, alignment - remainder, label) : a;
}
inline size_t checkedSize(uint64_t value, const char *label) {
	if (value > SIZE_MAX) throw std::overflow_error(std::string(label) + ": requested " + std::to_string(value) + " exceeds SIZE_MAX=" + std::to_string(SIZE_MAX));
	return static_cast<size_t>(value);
}
inline size_t checkedBytes(uint64_t count, uint64_t stride, const char *label) {
	return checkedSize(checkedMultiply(count, stride, label), label);
}
inline uint64_t parseUnsigned(const std::string &value, const char *label) {
	if (value.empty()) throw std::invalid_argument(std::string(label) + ": empty unsigned integer");
	uint64_t result = 0;
	for (char c : value) {
		if (c < '0' || c > '9') throw std::invalid_argument(std::string(label) + ": invalid unsigned integer " + value);
		result = checkedAdd(checkedMultiply(result, 10, label), static_cast<unsigned>(c - '0'), label);
	}
	return result;
}
inline uint32_t checkedUint(uint64_t value, const char *label) {
	if (value > UINT32_MAX) throw std::invalid_argument(std::string(label) + ": requested " + std::to_string(value) + " exceeds OpenCL uint counter limit=" + std::to_string(UINT32_MAX));
	return static_cast<uint32_t>(value);
}
}
