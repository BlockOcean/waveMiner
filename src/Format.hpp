// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

// Measures durations, and converts numbers, durations and times to text for the log.
#pragma once
#include <chrono>
#include <cstdint>
#include <sstream>
#include <string>
#include <vector>

namespace Core {
inline double timeSince(const std::chrono::steady_clock::time_point &start) { // In seconds
	return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

std::string doubleToString(double value, uint16_t decimals = 0); // With 0 decimals, 6 significant digits
std::string formattedCounts(const std::vector<uint64_t> &counts); // (1 2 3)
std::string formattedTime(double seconds); // [days:hh:mm:ss.t]
std::string formattedClockTimeNow(); // [Dec 31 23:59:59.9], in UTC
std::string formattedDuration(double seconds); // In a suitable unit, for example 12.34 min

template <class List> std::string formatContainer(const List &list) { // 1, 2, 3
	std::ostringstream text;
	const char *separator("");
	for (const auto &item : list) {
		text << separator << item;
		separator = ", ";
	}
	return text.str();
}
}
