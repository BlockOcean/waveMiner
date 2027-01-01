// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT
// Contains parts of rieMiner, (c) 2017-2025 Pttn and contributors (https://riecoin.xyz/rieMiner), MIT license

#include "Format.hpp"
#include <cmath>
#include <ctime>
#include <iomanip>

namespace Core {
static std::string twoDigits(const uint64_t value) {
	return (value < 10 ? "0" : "") + std::to_string(value);
}

std::string doubleToString(const double value, const uint16_t decimals) {
	std::ostringstream text;
	if (decimals > 0) text << std::fixed << std::setprecision(decimals);
	text << value;
	return text.str();
}

std::string formattedCounts(const std::vector<uint64_t> &counts) {
	std::string text;
	for (const uint64_t count : counts) text += (text.empty() ? "" : " ") + std::to_string(count);
	return "(" + text + ")";
}

std::string formattedTime(const double seconds) {
	const uint64_t tenths(static_cast<uint64_t>(seconds*1000.)/100), s(tenths/10);
	return "[" + std::to_string(s/86400) + ":" + twoDigits(s/3600%24) + ":" + twoDigits(s/60%60) + ":" + twoDigits(s%60) + "." + std::to_string(tenths%10) + "]";
}

std::string formattedClockTimeNow() {
	const auto now(std::chrono::system_clock::now());
	const std::time_t second(std::chrono::system_clock::to_time_t(now));
	const auto tenth(std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count()/100%10);
	char date[32];
	std::strftime(date, sizeof(date), "%b %d %H:%M:%S", std::gmtime(&second));
	return "[" + std::string(date) + "." + std::to_string(tenth) + "]";
}

std::string formattedDuration(const double seconds) {
	if (seconds < 0.001) return doubleToString(std::round(1000000.*seconds)) + " us";
	if (seconds < 1.) return doubleToString(std::round(1000.*seconds)) + " ms";
	const auto in([seconds](const double unit, const char *name, const double threeDecimalsBelow) {
		const double value(seconds/unit);
		return doubleToString(value, value < threeDecimalsBelow ? 3 : 2) + " " + name;
	});
	if (seconds < 60.) return in(1., "s", 10.);
	if (seconds < 3600.) return in(60., "min", 10.);
	if (seconds < 86400.) return in(3600., "h", 10.);
	constexpr double year(31556952.); // The average year of the Gregorian calendar, in seconds
	if (seconds < year) return in(86400., "d", HUGE_VAL);
	return in(year, "y", HUGE_VAL);
}
}
