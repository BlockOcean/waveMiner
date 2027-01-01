// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

// Tests the calculations of the telemetry. The test compares the tuple probabilities of each stage with an
// enumeration of all prime and composite results of the members. The enumeration uses the rule with which the
// pipeline keeps a candidate. Other tests are for the lines about discarded work, recoveries and the ratio of each
// member, and for the number of Fermat tests per second. The last tests are for the base of the rates of the last
// minute, and for the totals over periods of time.
#include "Telemetry.hpp"
#include <cstdio>
#include <deque>
#include <stdexcept>

static void require(bool value, const std::string &message) {
	if (!value) throw std::runtime_error(message);
}
static bool close(double a, double b) { return std::abs(a - b) <= 1e-12 * std::max(1., std::max(std::abs(a), std::abs(b))); }

// An outcome is a bit mask. Bit m is set if member m is prime. The pipeline tests member m while it keeps the
// candidate. It discards the candidate after a failure at member 0 or at a mandatory member. It also discards the
// candidate if the remaining members are not sufficient to reach keep.minimum.
static bool reaches(unsigned outcome, const Telemetry::ShareRule &keep, size_t stage) {
	const size_t members(keep.mandatory.size());
	size_t primes(0);
	for (size_t m(0) ; m < stage ; m++) {
		if (outcome >> m & 1)
			primes++;
		else if (m == 0 || keep.mandatory[m] || primes + members - 1 - m < keep.minimum)
			return false;
	}
	return true;
}
static bool meets(unsigned outcome, const Telemetry::ShareRule &goal) {
	size_t primes(0);
	for (size_t m(0) ; m < goal.mandatory.size() ; m++) {
		if (outcome >> m & 1)
			primes++;
		else if (goal.mandatory[m])
			return false;
	}
	return primes >= goal.minimum;
}
static double enumerated(double q, const Telemetry::ShareRule &keep, const Telemetry::ShareRule &goal, size_t stage) {
	const size_t members(keep.mandatory.size());
	double reached(0.), met(0.);
	for (unsigned outcome(0) ; outcome < (1u << members) ; outcome++) {
		double weight(1.);
		for (size_t m(0) ; m < members ; m++) weight *= outcome >> m & 1 ? q : 1. - q;
		if (!reaches(outcome, keep, stage)) continue;
		reached += weight;
		if (meets(outcome, goal)) met += weight;
	}
	return reached > 0. ? met / reached : 0.;
}

int main() {
	try {
		unsigned cases(0);
		for (const size_t members : {2u, 4u, 7u, 8u}) {
			const Telemetry::ShareRule solo{std::vector<bool>(members, true), members}, pool(Telemetry::poolShareRule(members));
			Telemetry::ShareRule optional{std::vector<bool>(members, false), members > 3 ? members - 3 : 1};
			for (const double q : {0.0495, 0.3, 0.9}) {
				for (const auto &keep : {solo, pool, optional}) {
					for (const auto &goal : {solo, pool, optional}) {
						for (size_t stage(0) ; stage < members ; stage++) {
							const double value(Telemetry::stageProbability(q, keep, goal, stage));
							require(close(value, enumerated(q, keep, goal, stage)), "stage probability differs from the enumeration");
							if (stage == 0) require(close(value, Telemetry::tupleProbability(q, goal.mandatory, goal.minimum)), "stage 0 differs from tupleProbability");
							cases++;
						}
					}
				}
				// In the solo pipeline, a candidate at member m has m primes, and a block needs primes at all other
				// members.
				for (size_t stage(0) ; stage < members ; stage++)
					require(close(Telemetry::stageProbability(q, solo, solo, stage), std::pow(q, members - stage)), "solo stage probability");
			}
		}
		// The discarded work between two snapshots: the candidates of each member, and the results with a sufficient
		// length
		Telemetry::Snapshot from, to;
		from.offsets = to.offsets = {0, 2, 6, 8, 12, 18, 20};
		from.discardedWaiting = from.discardedTesting = std::vector<uint64_t>(7, 0);
		from.discardedResults = std::vector<uint64_t>(8, 0);
		to.discardedWaiting = {100, 50, 0, 0, 0, 3, 0};
		to.discardedTesting = {1000, 0, 20, 0, 0, 0, 0};
		to.discardedResults = {0, 0, 0, 0, 0, 2, 1, 1};
		to.discardEvents = 2;
		const double q(0.05);
		const Telemetry::ShareRule solo{std::vector<bool>(7, true), 7}, pool(Telemetry::poolShareRule(7));
		const double blocks(Telemetry::discardedTuples(from, to, q, solo, solo));
		require(close(blocks, 1100 * std::pow(q, 7) + 50 * std::pow(q, 6) + 20 * std::pow(q, 5) + 3 * std::pow(q, 2) + 1), "discarded blocks");
		const double shares(Telemetry::discardedTuples(from, to, q, pool, pool));
		double expected(4.);
		for (size_t m(0) ; m < 7 ; m++)
			expected += double(to.discardedWaiting[m] + to.discardedTesting[m]) * enumerated(q, pool, pool, m);
		require(close(shares, expected), "discarded shares");
		Telemetry::Rates rates;
		rates.enoughPrimes = true;
		rates.primeRate = q;
		rates.seconds = 600.;
		rates.blocksPerDay = 14.;
		rates.sharesPerDay = 50000.;
		const std::string line(Telemetry::formatDiscards(from, to, rates, solo, pool));
		require(line.rfind("Discarded at 2 job changes (waiting/in tests): n 100/1.00k | n+2 50/0 | n+6 0/20", 0) == 0 && line.find(" blocks (") != std::string::npos,
		    "discard line: " + line);
		// A run that stops because of a GPU data error also discards its work.
		to.discardErrors = 1;
		require(Telemetry::formatDiscards(from, to, rates, solo, pool).rfind("Discarded at 2 job changes and 1 GPU data error (waiting/in tests): n 100/1.00k", 0) == 0,
		    "discard line with a data error");
		to.discardEvents = 0;
		require(Telemetry::formatDiscards(from, to, rates, solo, pool).rfind("Discarded at 1 GPU data error (waiting/in tests):", 0) == 0,
		    "discard line of a data error alone");
		require(Telemetry::formatRecoveries(to).empty(), "recovery line without recoveries");
		to.gpuDataErrors = 2;
		require(Telemetry::formatRecoveries(to).rfind("GPU data errors recovered: 2 since the start", 0) == 0, "recovery line");
		to.invalidTimestamps = 3;
		require(Telemetry::formatRecoveries(to).find(" | GPU commands with incorrect times: 3 (the statistics do not include them)") != std::string::npos, "recovery line with invalid timestamps");
		to.gpuDataErrors = 0;
		require(Telemetry::formatRecoveries(to).rfind("GPU commands with incorrect times: 3", 0) == 0, "invalid timestamps alone");
		to.gpuDataErrors = 2;
		to.invalidTimestamps = 0;
		to.gpuRestarts = 1;
		require(Telemetry::formatRecoveries(to).find(" | GPU restarts: 1 since the start") != std::string::npos, "recovery line with a GPU restart");
		to.gpuRestarts = 0;
		// The ratio of each member is tests / passes. The line does not show a deviation below 0.5%, and it shows "-"
		// for less than 10 passes. The effective r uses only the measured members.
		require(Telemetry::formatRatios(from, to, rates).empty(), "ratio line without per-member counts");
		from.tested = from.passed = std::vector<uint64_t>(7, 0);
		to.tested = {1960000, 100000, 5000, 250, 9, 0, 0};
		to.passed = {100000, 5000, 250, 9, 0, 0, 0};
		rates.candidatesPerSecond = 190000.;
		const std::string ratios(Telemetry::formatRatios(from, to, rates));
		const double effective(std::exp((std::log(19.6) + 2. * std::log(20.)) / 3.));
		const double ratioBlocks(86400. * 190000. / std::pow(effective, 7.));
		const double ratioDeviation(7. / 3. * std::sqrt((1. - 1. / 19.6) / 100000. + (1. - 1. / 20.) / 5000. + (1. - 1. / 20.) / 250.));
		require(ratios.rfind("r per member (tests/passes): n 19.60 | n+2 20.00 +/-1.4% | n+6 20.00 +/-6.2% | n+8 - | n+12 - | n+18 - | n+20 - | effective 19.87 (3 of 7 measured): ", 0) == 0 && ratios.find(Telemetry::significant(ratioBlocks) + " blocks/d +/-" + Telemetry::percent(ratioDeviation) + " (r0 for all 7: 14)") != std::string::npos,
		    "ratio line: " + ratios);
		// The same ratios as numbers, for the dashboard. They are r and the deviation for each member, which are
		// empty for less than 10 passes, and the effective r.
		const Telemetry::Ratios numbers(Telemetry::ratios(from, to));
		require(numbers.r.size() == 7 && close(*numbers.r[0], 19.6) && close(*numbers.r[1], 20.) && !numbers.r[3] && !numbers.deviation[3] && numbers.measured == 3
		    && close(*numbers.deviation[1], std::sqrt((1. - 1. / 20.) / 5000.)) && close(*numbers.effective, effective), "ratios as numbers");
		require(Telemetry::ratios(Telemetry::Snapshot(), Telemetry::Snapshot()).r.empty() && !Telemetry::ratios(Telemetry::Snapshot(), Telemetry::Snapshot()).effective, "ratios without per-member counts");
		// The Fermat tests per second include the completed tests of all members in the published batches. Without
		// the survivor pools of a GPU, there is no value. If the number of tests decreases, the averages must start
		// again.
		to.tuples = {0, 0, 0, 0, 0, 0, 0, 0};
		from.tuples = to.tuples;
		to.time = from.time + std::chrono::seconds(10);
		from.memberTests = 1000000;
		to.memberTests = 1000000 + 2065259;
		const Telemetry::Rates tested(Telemetry::measure(from, to, pool));
		require(tested.testsPerSecond && close(*tested.testsPerSecond, 206525.9), "tests per second");
		to.memberTests = 999999;
		require(!Telemetry::continues(from, to), "fewer tests must reset the averages");
		to.memberTests = 1000000 + 2065259;
		Telemetry::Snapshot cpuFrom, cpuTo;
		cpuFrom.tuples = cpuTo.tuples = to.tuples;
		cpuTo.time = cpuFrom.time + std::chrono::seconds(10);
		require(!Telemetry::measure(cpuFrom, cpuTo, pool).testsPerSecond, "no tests per second without GPU survivor pools");
		// The base for the rates of the last minute is the start while the run is shorter than one minute. Then it is
		// the snapshot whose age is nearest to one minute.
		std::deque<Telemetry::Snapshot> recent;
		const auto at([&cpuFrom](double seconds) {
			Telemetry::Snapshot s(cpuFrom);
			s.time = cpuFrom.time + std::chrono::milliseconds(static_cast<int64_t>(seconds * 1000.));
			return s;
		});
		const auto baseAge([&recent]() {return std::chrono::duration<double>(recent.back().time - Telemetry::recentBase(recent, 60.).time).count();});
		recent.push_back(at(0.));
		require(baseAge() == 0., "a lone start");
		recent.push_back(at(30.01));
		require(close(baseAge(), 30.01), "shorter than a minute: since the start");
		recent.push_back(at(60.03));
		require(close(baseAge(), 60.03), "a minute");
		recent.push_back(at(90.05));
		require(close(baseAge(), 60.04) && recent.size() == 3, "the snapshot closest to a minute old, older ones dropped");
		recent.clear();
		for (double t(0.) ; t < 100. ; t += 7.) recent.push_back(at(t));
		require(close(baseAge(), 63.), "every 7 s: 63 s rather than 56 s");
		recent.clear();
		recent.push_back(at(0.));
		recent.push_back(at(150.));
		require(close(baseAge(), 150.), "refreshes longer than a minute: the previous one");
		// The totals over periods of time. The history stores at most one sample in each minute. It uses the sample
		// that is nearest to the start of the period. The result is partial if the history is shorter than the
		// period.
		Telemetry::History history(60., 3600.);
		const auto start(std::chrono::steady_clock::now());
		const auto when([&start](double seconds) {return start + std::chrono::milliseconds(static_cast<int64_t>(seconds * 1000.));});
		require(!history.started() && history.change(start, {5, 1}, 300.).partial, "an empty history");
		history.add(start, {2, 0});
		require(history.started(), "started");
		for (int minute(1) ; minute <= 120 ; minute++) {
			history.add(when(60. * minute - 30.), {static_cast<uint64_t>(minute), 0}); // Too close to the previous sample
			history.add(when(60. * minute + 0.5), {static_cast<uint64_t>(10 * minute), static_cast<uint64_t>(minute)});
		}
		const auto change5(history.change(when(7200.5), {1300, 125}, 300.));
		require(!change5.partial && change5.totals == std::vector<uint64_t>({1300 - 1150, 125 - 115}), "the last 5 min");
		const auto change1h(history.change(when(7200.5 + 20.), {1300, 125}, 3600.));
		require(!change1h.partial && change1h.totals == std::vector<uint64_t>({1300 - 600, 125 - 60}), "the last hour, from the closest sample");
		const auto change24h(history.change(when(7200.5), {1300, 125}, 86400.));
		require(change24h.partial && change24h.totals == std::vector<uint64_t>({1298, 125}) && close(history.seconds(when(7200.5)), 7200.5), "24 h after 2 h: since the start, partial");
		history.shift(std::chrono::seconds(600)); // 10 min without a connection
		const auto shifted(history.change(when(7200.5 + 600.), {1300, 125}, 300.));
		require(!shifted.partial && shifted.totals == std::vector<uint64_t>({1300 - 1150, 125 - 115}), "the last 5 min after a downtime");
		Telemetry::Snapshot later(to);
		require(Telemetry::continues(to, later), "unchanged per-member counts must continue the averages");
		later.passed[1] -= 1;
		require(!Telemetry::continues(to, later), "a decrease of the per-member counts must reset the averages");
		// The expected r must agree with the table of Stelo.xyz. At difficulty 1127.2, this table has 19.178 for
		// 2^33, 21.096 for 2^30 and 39.554 for 2^16.
		const auto expected33(Telemetry::expectedRatio(1127.2, 1ULL << 33));
		require(expected33 && std::abs(*expected33 - 19.178) < 0.002 && std::abs(*Telemetry::expectedRatio(1127.2, 1ULL << 30) - 21.096) < 0.002 && std::abs(*Telemetry::expectedRatio(1127.2, 1ULL << 16) - 39.554) < 0.005, "expected r as the pool's table");
		require(!Telemetry::expectedRatio(1127.2, 0) && !Telemetry::expectedRatio(0., 1ULL << 33), "no expected r without a limit or a difficulty");
		require(Telemetry::limitStr(1ULL << 33) == "2^33" && Telemetry::limitStr((1ULL << 33) - 1) == "2^33" && Telemetry::limitStr(3000000000ULL) == Telemetry::scaled(3e9), "table limits: "s + Telemetry::limitStr(3000000000ULL));
		// If the GPUs have prime tables of different depths, the expected r applies to the tests of all GPUs
		// together. It is between the values of the GPUs.
		using Tables = std::vector<std::pair<uint64_t, uint64_t>>;
		const auto mixed([](const Tables &tables) {return Telemetry::expectedRatio(1127.2, tables);});
		const double r33(*expected33), r30(*Telemetry::expectedRatio(1127.2, 1ULL << 30));
		require(std::abs(*mixed({{1ULL << 33, 5}}) - r33) < 1e-9 && std::abs(*mixed({{1ULL << 33, 5}, {1ULL << 33, 70}}) - r33) < 1e-9, "tables of one depth");
		require(std::abs(*mixed({{1ULL << 33, 3000}, {1ULL << 30, 1000}}) - 4000./(3000./r33 + 1000./r30)) < 1e-9, "all the tests over all the primes");
		require(std::abs(*mixed({{1ULL << 33, 0}, {1ULL << 30, 0}}) - 2./(1./r33 + 1./r30)) < 1e-9 && std::abs(*mixed({{1ULL << 33, 0}, {1ULL << 30, 9}}) - r30) < 1e-9, "before the first candidates, and with one GPU stopped");
		require(!mixed({}) && !mixed({{1ULL << 33, 5}, {0, 5}}), "no expected r without a limit");
		// Compares the r of a GPU with the expected r after 30 minutes. The level is 2 (red) from 10% above the
		// expected r, and 1 (amber) from 5%. It is 0 if the difference is not more than 3 standard deviations.
		Telemetry::Ratios card;
		card.effective = 21.4;
		card.measured = 5;
		card.variance = 5.*0.005*0.005;
		require(Telemetry::ratioLevel(card, 19.18, 3600.) == 2, "a card 11.6% above the expected r: red");
		card.effective = 20.3;
		require(Telemetry::ratioLevel(card, 19.18, 3600.) == 1, "5.8% above: amber");
		card.effective = 19.5;
		require(Telemetry::ratioLevel(card, 19.18, 3600.) == 0, "1.7% above: fine");
		card.effective = 21.4;
		require(Telemetry::ratioLevel(card, 19.18, 1200.) == 0 && Telemetry::ratioLevel(card, std::nullopt, 3600.) == 0, "not before 30 min, nor without an expected r");
		card.variance = 5.*0.2*0.2;
		require(Telemetry::ratioLevel(card, 19.18, 3600.) == 0, "11.6% within 3 standard deviations (8.9% each): not flagged");
		require(Telemetry::ratioLevel(Telemetry::Ratios{}, 19.18, 3600.) == 0, "nothing measured: not flagged");
		std::printf("PASS telemetry stage probabilities against enumeration (%u cases), discarded tuples and line, member ratios, tests per second, last minute's base, windows, expected r, cards' r\n%s\n%s\n", cases, line.c_str(), ratios.c_str());
		return 0;
	} catch (const std::exception &e) {
		std::fprintf(stderr, "FAIL telemetry: %s\n", e.what());
		return 1;
	}
}
