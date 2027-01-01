// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

#include "DevFee.hpp"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <curl/curl.h>
#include <sstream>

namespace DevFee {
std::string poolUsername() {
	return std::string(address) + "." + poolWorker;
}

std::optional<double> parsePercent(const std::string &value) {
	std::string text(value);
	text.erase(std::find_if(text.rbegin(), text.rend(), [](unsigned char c) {return !std::isspace(c);}).base(), text.end());
	if (!text.empty() && text.back() == '%') text.pop_back();
	if (text.empty()) return std::nullopt;
	try {
		size_t used(0);
		const double percent(std::stod(text, &used));
		if (used != text.size() || !(percent >= 0. && percent <= 100.)) return std::nullopt;
		return percent;
	}
	catch (...) {
		return std::nullopt;
	}
}

std::string percentStr(const double percent) {
	std::ostringstream oss;
	oss << percent;
	return oss.str();
}

std::optional<std::string> hostName(const std::string &host, const uint16_t port) {
	CURLU *url(curl_url());
	if (url == nullptr) return std::nullopt;
	std::optional<std::string> name;
	const std::string text(host + ":" + std::to_string(port) + "/"); // As in Connection::_setOptions, without the scheme
	if (curl_url_set(url, CURLUPART_URL, text.c_str(), CURLU_GUESS_SCHEME | CURLU_NON_SUPPORT_SCHEME) == CURLUE_OK) {
		char *part(nullptr);
		if (curl_url_get(url, CURLUPART_HOST, &part, CURLU_URLDECODE) == CURLUE_OK && part != nullptr) {
			name = std::string(part);
			curl_free(part);
		}
	}
	curl_url_cleanup(url);
	if (!name) return std::nullopt;
	std::transform(name->begin(), name->end(), name->begin(), [](unsigned char c) {return std::tolower(c);});
	while (!name->empty() && name->back() == '.') name->pop_back();
	return name;
}

bool exempt(const std::string &host, const uint16_t port) {
	const std::optional<std::string> name(hostName(host, port));
	if (!name) return false;
	const std::string domain(exemptDomain), subdomain("." + domain);
	return *name == domain || (name->size() > subdomain.size() && name->compare(name->size() - subdomain.size(), subdomain.size(), subdomain) == 0);
}

Split split(const uint64_t reward, const double percent) {
	if (!(percent > 0.)) return {reward, 0U};
	const uint64_t basisPoints(std::min<uint64_t>(static_cast<uint64_t>(std::llround(percent*100.)), 10000U)); // 0.01% steps
	uint64_t fee((reward/10000U)*basisPoints + ((reward % 10000U)*basisPoints)/10000U); // Rounded down
	if (fee < dustLimit) fee = 0U;
	return {reward - fee, fee};
}

std::vector<std::pair<uint64_t, std::vector<uint8_t>>> coinbaseOutputs(const Split &split, const std::vector<uint8_t> &minerScript, const std::vector<uint8_t> &feeScript) {
	const Split parts(feeScript.empty() ? Split{split.miner + split.fee, 0U} : split);
	std::vector<std::pair<uint64_t, std::vector<uint8_t>>> outputs;
	if (parts.miner > 0U || parts.fee == 0U) outputs.push_back({parts.miner, minerScript});
	if (parts.fee > 0U) outputs.push_back({parts.fee, feeScript});
	return outputs;
}

std::string coinsStr(const uint64_t units) {
	std::string decimals(std::to_string(units % 100000000U));
	decimals = std::string(8 - decimals.size(), '0') + decimals;
	while (!decimals.empty() && decimals.back() == '0') decimals.pop_back();
	return std::to_string(units/100000000U) + (decimals.empty() ? "" : "." + decimals);
}
}
