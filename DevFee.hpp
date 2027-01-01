// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

// The dev fee is the part of the mining that pays the developer of waveMiner. DevFee specifies its percentage. The default
// is 5, and 0 disables the dev fee.
// Solo mining: each block pays this part of its reward to the dev address, and the rest to PayoutAddress.
// Pool mining: the miner mines DevFee minutes of every 100 minutes on the dev pool. The first dev fee period starts at
// a random point in the first gap (class Schedule). If the miner cannot connect to the dev pool, it skips the period
// and does not add it later.
// There is no dev fee in the Benchmark and Search modes, or if the first pool belongs to the developer
// (blockocean.com).
#ifndef HEADER_DevFee_hpp
#define HEADER_DevFee_hpp

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace DevFee {
constexpr double defaultPercent(5.);
constexpr const char *address("ric1qzlllpywuh3vwvpgykqg2jl6vxkaf3dp0qg44r6");
constexpr const char *poolHost("dev-stratum.blockocean.com");
constexpr uint16_t poolPort(28336); // With TLS and a check of the certificate
constexpr const char *poolWorker("waveMiner"); // The username on the dev pool is address.waveMiner
constexpr const char *poolPassword("x");
constexpr const char *exemptDomain("blockocean.com"); // No dev fee if the first or the current pool is there
constexpr double cycleSeconds(6000.); // 100 minutes, with one dev fee period
constexpr double graceSeconds(10.); // The time for the last answers of the dev pool after a dev fee period
// The dust limit of Riecoin Core for a ric1q output with 20 bytes, in units of 10^-8 RIC. The miner omits a fee output
// that is smaller.
constexpr uint64_t dustLimit(294U);

std::string poolUsername(); // address.waveMiner
// Reads the value of DevFee, a percentage from 0 to 100 ("5", "2.5", "5%"). Returns nothing if the value is invalid.
std::optional<double> parsePercent(const std::string&);
std::string percentStr(double); // "5", "2.5"
// Returns the host name that a connection to Host and Port uses. curl reads it from the URL "Host:Port/", which can
// contain a scheme, a user name or brackets. The name is lowercase and has no dot at its end. Returns nothing if curl
// cannot read the URL.
std::optional<std::string> hostName(const std::string &host, uint16_t port);
// Returns true if the pool at Host and Port belongs to the developer: blockocean.com or a subdomain of it.
bool exempt(const std::string &host, uint16_t port);
// Splits the reward of a block (coinbasevalue, in 10^-8 RIC). `fee` is `percent` of the reward, rounded down in favor
// of the user, or 0 if it is below the dust limit. `miner` is the rest.
struct Split {
	uint64_t miner{0}, fee{0};
};
Split split(uint64_t reward, double percent);
// Returns the outputs of the coinbase for a split (value, scriptPubKey). The output of the user is first, then the
// output of the fee, if there is one. An output of 0 is omitted, unless it is the only one. Without a fee script, the
// user receives the whole reward.
std::vector<std::pair<uint64_t, std::vector<uint8_t>>> coinbaseOutputs(const Split&, const std::vector<uint8_t> &minerScript, const std::vector<uint8_t> &feeScript);
std::string coinsStr(uint64_t units); // For example "5.9375" in RIC, from units of 10^-8 RIC

// Pool mode: the times of the dev fee periods. A period is percent% of the cycle. The rest of the cycle is the gap
// between two periods, in which the miner mines for the user. The first period starts after `first` seconds of mining
// for the user (a random point in the first gap). Time on the pools of the user counts only while the miner mines
// (Pools::step adds it).
class Schedule {
	double _stretch, _gap, _untilNext;
public:
	Schedule(const double percent, const double cycle, const double first) : _stretch(cycle*percent/100.), _gap(cycle - _stretch), _untilNext(first) {}
	double stretch() const {return _stretch;} // In seconds
	double gap() const {return _gap;}
	void mined(const double seconds) {_untilNext -= seconds;} // Adds seconds of mining for the user
	bool due() const {return _stretch > 0. && _untilNext <= 0.;}
	double untilNext() const {return _untilNext > 0. ? _untilNext : 0.;}
	void next() {_untilNext = _gap;} // After a dev fee period, also if the miner skipped it
};
}

#endif
