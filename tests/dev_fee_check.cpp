// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

// Tests the rules of the dev fee (DevFee.hpp). These are the valid values of DevFee, the pools of the developer, the
// split of a block reward, and the schedule in pool mode. The pools of the developer are blockocean.com and its
// subdomains, as curl reads Host.
#include "DevFee.hpp"
#include <cstdio>
#include <random>
#include <stdexcept>

static void require(bool value, const std::string &message) {
	if (!value) throw std::runtime_error(message);
}

static void percents() {
	const std::vector<std::pair<std::string, double>> taken{{"5", 5.}, {"0", 0.}, {"100", 100.}, {"2.5", 2.5}, {"5%", 5.}, {"5 ", 5.}, {"0.01", 0.01}, {"1e1", 10.}};
	for (const auto &[text, percent] : taken) {
		const auto parsed(DevFee::parsePercent(text));
		require(parsed && *parsed == percent, "DevFee = " + text + " is " + DevFee::percentStr(percent) + "%");
	}
	for (const std::string text : {"", "%", "No", "Off", "-1", "100.5", "101", "5x", "5 5", "nan", "inf", "x5"})
		require(!DevFee::parsePercent(text), "DevFee = '" + text + "' is refused");
	require(DevFee::percentStr(5.) == "5" && DevFee::percentStr(2.5) == "2.5" && DevFee::percentStr(0.25) == "0.25", "percents shown without trailing zeros");
}

static void exemptions() {
	const uint16_t port(28336);
	for (const std::string host : {"blockocean.com", "BlockOcean.COM", "blockocean.com.", "ric.blockocean.com", "RIC.BlockOcean.Com.", "a.b.blockocean.com",
	                               "stratum+tcp://ric.blockocean.com", "http://ric.blockocean.com", "user@pool.blockocean.com", "blockocean.com/"})
		require(DevFee::exempt(host, port), host + " is a blockocean.com pool");
	for (const std::string host : {"blockocean.com.example.net", "blockocean.com.example.net.", "ric.blockocean.com.evil.org", "evilblockocean.com", "blockocean.co",
	                               "blockocean.comm", "blockocean", "example.com", "pool.example.org", "127.0.0.1", "[::1]", "", "blockocean.com@example.net",
	                               "http://example.net/blockocean.com", "example.net#blockocean.com", ".blockocean.com.example.net"})
		require(!DevFee::exempt(host, port), "'" + host + "' is not a blockocean.com pool");
	const auto name(DevFee::hostName("Pool.Example.ORG.", port));
	require(name && *name == "pool.example.org", "host names in lowercase without the trailing dot");
}

static void splits() {
	const auto check([](uint64_t reward, double percent, uint64_t fee) {
		const DevFee::Split split(DevFee::split(reward, percent));
		require(split.fee == fee && split.miner + split.fee == reward, std::to_string(reward) + " at " + DevFee::percentStr(percent) + "%: fee " + std::to_string(split.fee) + ", expected " + std::to_string(fee));
	});
	check(5000000000U, 5., 250000000U); // 2.5 RIC of 50 RIC
	check(625000000U, 5., 31250000U); // 0.3125 RIC of 6.25 RIC
	check(2500002325U, 5., 125000116U); // With transaction fees. Rounded down, and the miner keeps the rest
	check(5000000000U, 2.5, 125000000U);
	check(5000000000U, 0.01, 500000U);
	check(5000000000U, 0., 0U);
	check(5000000000U, 0.004, 0U); // Below 0.01%
	check(5000000000U, 100., 5000000000U);
	check(5879U, 5., 0U); // 293 is below the dust limit of 294, thus there is no fee output
	check(6600U, 5., 330U);
	check(0U, 5., 0U);
	std::mt19937_64 random(7);
	for (int i(0) ; i < 100000 ; i++) {
		const uint64_t reward(random() % 1000000000000000ULL), basisPoints(random() % 10001U);
		const double percent(static_cast<double>(basisPoints)/100.);
		const DevFee::Split split(DevFee::split(reward, percent));
		const uint64_t exact(static_cast<uint64_t>(static_cast<unsigned __int128>(reward)*basisPoints/10000U)); // Rounded down
		require(split.miner + split.fee == reward && split.fee == (exact < DevFee::dustLimit ? 0U : exact), "random split of " + std::to_string(reward) + " at " + DevFee::percentStr(percent) + "%");
	}
	const std::vector<uint8_t> miner{0x51, 0x20, 1}, fee{0x51, 0x20, 2};
	auto outputs(DevFee::coinbaseOutputs(DevFee::split(5000000000U, 5.), miner, fee));
	require(outputs.size() == 2 && outputs[0] == std::make_pair(uint64_t{4750000000U}, miner) && outputs[1] == std::make_pair(uint64_t{250000000U}, fee), "5%: the miner's output, then the fee's");
	outputs = DevFee::coinbaseOutputs(DevFee::split(5000000000U, 0.), miner, fee);
	require(outputs.size() == 1 && outputs[0] == std::make_pair(uint64_t{5000000000U}, miner), "0%: the miner's output only");
	outputs = DevFee::coinbaseOutputs(DevFee::split(5000000000U, 100.), miner, fee);
	require(outputs.size() == 1 && outputs[0] == std::make_pair(uint64_t{5000000000U}, fee), "100%: the fee's output only");
	outputs = DevFee::coinbaseOutputs(DevFee::split(5000000000U, 5.), miner, {});
	require(outputs.size() == 1 && outputs[0] == std::make_pair(uint64_t{5000000000U}, miner), "without a fee script, all to the miner");
	outputs = DevFee::coinbaseOutputs(DevFee::split(0U, 5.), miner, fee);
	require(outputs.size() == 1 && outputs[0] == std::make_pair(uint64_t{0U}, miner), "a reward of 0: one output of 0");
	require(DevFee::coinsStr(4750000000U) == "47.5" && DevFee::coinsStr(125000116U) == "1.25000116" && DevFee::coinsStr(100000000U) == "1" && DevFee::coinsStr(1U) == "0.00000001", "amounts in RIC");
}

static void schedules() {
	DevFee::Schedule schedule(5., DevFee::cycleSeconds, 1000.);
	require(schedule.stretch() == 300. && schedule.gap() == 5700., "5%: 5 min of every 100");
	require(!schedule.due() && schedule.untilNext() == 1000., "the first stretch after the first point");
	schedule.mined(999.);
	require(!schedule.due(), "not before");
	schedule.mined(1.);
	require(schedule.due(), "due at the first point");
	schedule.mined(10.);
	require(schedule.due() && schedule.untilNext() == 0., "still due while the dev pool connects");
	schedule.next();
	require(!schedule.due() && schedule.untilNext() == 5700., "then after the gap");
	schedule.mined(5700.);
	require(schedule.due(), "due again after the gap");
	DevFee::Schedule off(0., DevFee::cycleSeconds, 0.);
	off.mined(1e9);
	require(!off.due() && off.stretch() == 0., "0%: never");
	DevFee::Schedule all(100., DevFee::cycleSeconds, 0.);
	require(all.due() && all.stretch() == DevFee::cycleSeconds && all.gap() == 0., "100%: always on the dev pool");
	all.next();
	require(all.due(), "100%: the next stretch at once");
	require(DevFee::poolUsername() == std::string(DevFee::address) + ".waveMiner", "the dev pool's username");
}

int main() {
	try {
		percents();
		exemptions();
		splits();
		schedules();
		std::printf("PASS dev fee: DevFee values, blockocean.com pools, block splits, pool schedule\n");
		return 0;
	} catch (const std::exception &e) {
		std::fprintf(stderr, "FAIL dev fee: %s\n", e.what());
		return 1;
	}
}
