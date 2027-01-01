// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

// The statistics of the miner for the user. Each refresh reports the rates since the previous refresh. The averages
// since the start are separate lines.
#ifndef HEADER_Telemetry_hpp
#define HEADER_Telemetry_hpp

#include <algorithm>
#include <chrono>
#include <cmath>
#include <deque>
#include <iomanip>
#include <optional>
#include <sstream>
#include <string>
#include <vector>
#include "Core.hpp"

namespace Telemetry {
struct Snapshot {
	std::chrono::steady_clock::time_point time{std::chrono::steady_clock::now()};
	std::vector<uint64_t> tuples; // [0]: candidates tested, [k]: candidates that reached k primes
	std::optional<uint64_t> positions; // Positions that the sieve searched (GPU mining only)
	double sieveSeconds{0.}, fermatSeconds{0.}, otherSeconds{0.}; // The sum of the kernel times on the GPUs
	std::vector<uint64_t> offsets; // The offsets of the members, for the labels
	// The survivor pools of member 1 and later members: the candidates that wait at present, and the total dispatches
	// and candidates.
	std::vector<uint32_t> poolWaiting;
	std::vector<uint64_t> poolDispatches, poolCandidates;
	// Work that the miner discarded because it canceled a reservation, after a job change or a pause. discardEvents
	// counts these reservations. The lists have the candidates that waited for a test of each member, and the
	// candidates in such a test. discardedResults has the results of unpublished batches by length. A GPU data error
	// also discards the work of a run, and discardErrors counts these runs.
	uint64_t discardEvents{0}, discardErrors{0};
	std::vector<uint64_t> discardedWaiting, discardedTesting, discardedResults;
	uint64_t gpuDataErrors{0}; // Recovered GPU data errors since the miner started
	uint64_t invalidTimestamps{0}; // GPU commands with a profiling end before their start
	uint64_t gpuRestarts{0}; // Restarts of GPUs after an error, since the miner started
	// The finished tests and the passes of each member (survivor pools), also in unpublished batches.
	std::vector<uint64_t> tested, passed;
	// The finished Fermat tests of all members in the published batches (survivor pools). Like the candidates, they are
	// counted with each batch. `tested` only increases at the end of each reservation.
	std::optional<uint64_t> memberTests;
};

// Returns the counters of the miner, or of the GPU at position `gpu` if several GPUs mine. The numbers of data errors
// and restarts are always for the whole miner.
inline Snapshot snapshot(Core::Instance &miner, const std::optional<size_t> gpu = std::nullopt) {
	Snapshot s;
#ifdef WAVEMINER_ENABLE_OPENCL
	if (gpu) {
		auto counters(miner.gpuCounters(*gpu));
		s.tuples = std::move(counters.first);
		s.positions = counters.second;
	}
	else
#endif
	{
		auto counters(miner.benchmarkCounters());
		s.tuples = std::move(counters.first);
		s.positions = counters.second;
	}
	s.offsets = miner.patternOffsets();
	s.gpuDataErrors = miner.gpuDataErrorRecoveries();
	s.gpuRestarts = miner.gpuRestarts();
#ifdef WAVEMINER_ENABLE_OPENCL
	const OpenCL::Profile p(miner.openCLRunProfile(gpu));
	s.invalidTimestamps = p.invalidTimestamps;
	s.sieveSeconds = p.sieveSeconds + p.nearFillSeconds + p.farFillSeconds + p.nearSplitSeconds + p.farSplitSeconds + p.deepStepSeconds + p.deepSeedSeconds + p.deepRecomputeSeconds + p.rootSeconds + p.bucketClearSeconds + p.deadMapSeconds;
	s.fermatSeconds = p.primeSeconds;
	s.otherSeconds = p.constructSeconds + p.compactSeconds + p.poolSeconds;
	s.poolWaiting = miner.openCLPoolCounts(gpu);
	for (size_t m(1) ; m <= s.poolWaiting.size() && m < p.poolDispatchesByMember.size() ; m++) {
		s.poolDispatches.push_back(p.poolDispatchesByMember[m]);
		s.poolCandidates.push_back(p.poolCandidatesByMember[m]);
	}
	if (!s.poolWaiting.empty()) {
		s.discardEvents = p.discardEvents;
		s.discardErrors = p.discardErrors;
		for (size_t m(0) ; m < s.offsets.size() && m < p.discardedWaitingByMember.size() ; m++) {
			s.discardedWaiting.push_back(p.discardedWaitingByMember[m]);
			s.discardedTesting.push_back(p.discardedTestingByMember[m]);
		}
		for (size_t n(0) ; n <= s.offsets.size() && n < p.discardedResultsByLength.size() ; n++)
			s.discardedResults.push_back(p.discardedResultsByLength[n]);
		for (size_t m(0) ; m < s.offsets.size() && m < p.testedByMember.size() ; m++) {
			s.tested.push_back(p.testedByMember[m]);
			s.passed.push_back(p.passedByMember[m]);
		}
		s.memberTests = p.memberTests;
	}
#endif
	return s;
}

// Returns false if the miner reset a counter or changed its pattern. A restart after a difficulty change or a
// reconnection keeps the numbers of tuples, and Core adds the GPU counters of the previous runs (openCLRunProfile).
// Thus, a counter only decreases after a real reset, which is a change of the pattern.
inline bool continues(const Snapshot &from, const Snapshot &to) {
	if (from.tuples.size() != to.tuples.size() || from.tuples.empty()) return false;
	for (size_t i(0) ; i < to.tuples.size() ; i++) {
		if (to.tuples[i] < from.tuples[i]) return false;
	}
	if (from.positions && to.positions && *to.positions < *from.positions) return false;
	if (to.sieveSeconds < from.sieveSeconds || to.fermatSeconds < from.fermatSeconds || to.otherSeconds < from.otherSeconds) return false;
	if (from.poolDispatches.size() != to.poolDispatches.size() || to.discardEvents < from.discardEvents || to.discardErrors < from.discardErrors) return false;
	for (size_t i(0) ; i < to.poolDispatches.size() ; i++) {
		if (to.poolDispatches[i] < from.poolDispatches[i] || to.poolCandidates[i] < from.poolCandidates[i]) return false;
	}
	if (from.tested.size() != to.tested.size() || from.passed.size() != to.passed.size()) return false;
	if (from.memberTests.has_value() != to.memberTests.has_value() || (to.memberTests && *to.memberTests < *from.memberTests)) return false;
	for (size_t i(0) ; i < to.tested.size() ; i++) {
		if (to.tested[i] < from.tested[i] || to.passed[i] < from.passed[i]) return false;
	}
	return true;
}

// The probability that a candidate has at least `minimum` primes, which include all mandatory members. Each member is
// prime with the probability q. The same q for all members assumes that the sieve depth is the same for all members.
inline double tupleProbability(const double q, const std::vector<bool> &mandatory, const size_t minimum) {
	std::vector<double> primes(mandatory.size() + 1, 0.);
	primes[0] = 1.;
	for (size_t m(0) ; m < mandatory.size() ; m++) {
		std::vector<double> next(primes.size(), 0.);
		for (size_t k(0) ; k <= m ; k++) {
			next[k + 1] += q * primes[k];
			if (!mandatory[m]) next[k] += (1. - q) * primes[k];
		}
		primes = next;
	}
	double probability(0.);
	for (size_t k(minimum) ; k < primes.size() ; k++) probability += primes[k];
	return probability;
}

struct ShareRule {
	std::vector<bool> mandatory;
	size_t minimum;
};

// The probability that a candidate finally has at least goal.minimum primes, which include all members in
// goal.mandatory. The next test of the candidate is for member `stage`. After the tests of the earlier members, the
// rule `keep` of the pipeline kept the candidate. This rule drops a candidate if the first member or a mandatory member
// is not prime. It also drops a candidate if the remaining members are not sufficient for keep.minimum.
inline double stageProbability(const double q, const ShareRule &keep, const ShareRule &goal, const size_t stage) {
	const size_t members(keep.mandatory.size());
	// The kept candidates by their number of primes so far. `failedGoal` has the candidates with a failed member that
	// is mandatory for `goal`, but not for `keep`. The rule `keep` still applies to them.
	std::vector<double> primes(members + 1, 0.), failedGoal(members + 1, 0.);
	primes[0] = 1.;
	for (size_t m(0) ; m < members ; m++) {
		std::vector<double> next(primes.size(), 0.), nextFailed(primes.size(), 0.);
		for (size_t k(0) ; k <= m ; k++) {
			next[k + 1] += q * primes[k];
			nextFailed[k + 1] += q * failedGoal[k];
			if (m >= stage) {
				if (!goal.mandatory[m]) next[k] += (1. - q) * primes[k];
			} else if (m != 0 && !keep.mandatory[m] && k + members - 1 - m >= keep.minimum) {
				(goal.mandatory[m] ? nextFailed : next)[k] += (1. - q) * primes[k];
				nextFailed[k] += (1. - q) * failedGoal[k];
			}
		}
		primes = next;
		failedGoal = nextFailed;
		if (m + 1 == stage) {
			double kept(0.);
			for (size_t k(0) ; k < primes.size() ; k++) kept += primes[k] + failedGoal[k];
			if (!(kept > 0.)) return 0.;
			for (double &p : primes) p /= kept;
		}
	}
	double probability(0.);
	for (size_t k(goal.minimum) ; k < primes.size() ; k++) probability += primes[k];
	return probability;
}
// The usual rule of Stratum pools. The first two members must be prime. In total, at least size - 2 members must be
// prime, but not fewer than 4.
inline ShareRule poolShareRule(const size_t members) {
	ShareRule rule{std::vector<bool>(members, false), members > 6 ? members - 2 : std::min<size_t>(4, members)};
	for (size_t m(0) ; m < std::min<size_t>(2, members) ; m++) rule.mandatory[m] = true;
	return rule;
}

struct Rates {
	double seconds{0.}, candidatesPerSecond{0.}, primeRate{0.}, blocksPerDay{0.}, sharesPerDay{0.};
	std::optional<double> positionsPerSecond, candidatesPerMillionPositions;
	std::optional<double> testsPerSecond; // Finished Fermat tests of all members in published batches (survivor pools)
	bool enoughPrimes{false}; // False if too few first primes make the prime rate and the estimates unreliable
	double sieveShare{0.}, fermatShare{0.}, otherShare{0.}; // Parts of the total GPU kernel time, 0 if unknown
	std::vector<std::optional<double>> poolDispatchSize; // Average candidates for each dispatch, empty without dispatches
};

inline Rates measure(const Snapshot &from, const Snapshot &to, const ShareRule &shareRule) {
	Rates r;
	r.seconds = std::chrono::duration<double>(to.time - from.time).count();
	if (!(r.seconds > 0.) || !continues(from, to) || to.tuples.size() < 2) return r;
	const double candidates(to.tuples[0] - from.tuples[0]), firstPrimes(to.tuples[1] - from.tuples[1]);
	r.candidatesPerSecond = candidates / r.seconds;
	if (from.positions && to.positions) {
		const double positions(*to.positions - *from.positions);
		r.positionsPerSecond = positions / r.seconds;
		if (positions > 0.) r.candidatesPerMillionPositions = 1e6 * candidates / positions;
	}
	if (to.memberTests) // continues() verified that both snapshots have it
		r.testsPerSecond = static_cast<double>(*to.memberTests - *from.memberTests) / r.seconds;
	r.enoughPrimes = firstPrimes >= 10.;
	if (r.enoughPrimes) {
		r.primeRate = firstPrimes / candidates;
		const size_t members(to.tuples.size() - 1);
		r.blocksPerDay = 86400. * r.candidatesPerSecond * tupleProbability(r.primeRate, std::vector<bool>(members, true), members);
		const ShareRule rule(shareRule.mandatory.size() == members ? shareRule : poolShareRule(members));
		r.sharesPerDay = 86400. * r.candidatesPerSecond * tupleProbability(r.primeRate, rule.mandatory, rule.minimum);
	}
	const double sieve(to.sieveSeconds - from.sieveSeconds), fermat(to.fermatSeconds - from.fermatSeconds), other(to.otherSeconds - from.otherSeconds);
	if (sieve + fermat + other > 0.) {
		r.sieveShare = sieve / (sieve + fermat + other);
		r.fermatShare = fermat / (sieve + fermat + other);
		r.otherShare = other / (sieve + fermat + other);
	}
	if (from.poolDispatches.size() == to.poolDispatches.size()) {
		for (size_t i(0) ; i < to.poolDispatches.size() ; i++) {
			const uint64_t dispatches(to.poolDispatches[i] - from.poolDispatches[i]);
			r.poolDispatchSize.push_back(dispatches > 0 ? std::optional<double>(static_cast<double>(to.poolCandidates[i] - from.poolCandidates[i]) / dispatches) : std::nullopt);
		}
	}
	return r;
}

// 3 significant digits with the suffix k, M, G or T, for example 93.1k or 211M.
inline std::string scaled(double x) {
	constexpr const char *suffixes[] = {"", "k", "M", "G", "T"};
	size_t i(0);
	while (std::abs(x) >= 999.5 && i < 4) {
		x /= 1000.;
		i++;
	}
	std::ostringstream oss;
	if (i == 0 && x == std::floor(x))
		oss << static_cast<uint64_t>(x);
	else
		oss << std::fixed << std::setprecision(std::abs(x) < 9.995 ? 2 : std::abs(x) < 99.95 ? 1
		                                                                                     : 0)
		    << x;
	oss << suffixes[i];
	return oss.str();
}
// 3 significant digits without a suffix, for small estimates, for example 0.0213 blocks/d.
inline std::string significant(const double x) {
	std::ostringstream oss;
	if (x >= 99.95)
		oss << std::fixed << std::setprecision(0) << x;
	else if (x >= 0.001 || x == 0.)
		oss << std::setprecision(3) << x;
	else
		oss << std::scientific << std::setprecision(2) << x;
	return oss.str();
}
inline std::string percent(const double fraction) {
	std::ostringstream oss;
	oss << std::fixed << std::setprecision(fraction < 0.1 ? 1 : 0) << 100. * fraction << "%";
	return oss.str();
}

// "211M pos/s | 93.1k c/s (441 per M pos) | 4.47% prime | 0.84 blocks/d | 31.2 shares/d"
inline std::string format(const Rates &r) {
	std::string out;
	if (r.positionsPerSecond) out += scaled(*r.positionsPerSecond) + " pos/s | ";
	out += scaled(r.candidatesPerSecond) + " c/s";
	if (r.candidatesPerMillionPositions) out += " (" + significant(*r.candidatesPerMillionPositions) + " per M pos)";
	if (!r.enoughPrimes) return out + " | collecting...";
	std::ostringstream prime;
	prime << std::fixed << std::setprecision(2) << 100. * r.primeRate << "% prime";
	return out + " | " + prime.str() + " | " + significant(r.blocksPerDay) + " blocks/d | " + significant(r.sharesPerDay) + " shares/d";
}
// "GPU kernel time: sieve 52% | Fermat 45% | other 3%". Empty without GPU profiling.
inline std::string formatGpu(const Rates &r) {
	if (r.sieveShare + r.fermatShare + r.otherShare <= 0.) return {};
	return "GPU kernel time: sieve " + percent(r.sieveShare) + " | Fermat " + percent(r.fermatShare) + " | other " + percent(r.otherShare);
}
// "Pools waiting (avg dispatch): n+2 1.21k (2.40k) | n+6 64 (184) | ...". Empty without survivor pools. The average is
// for the dispatches since the previous snapshot, or "-" if there were none.
inline std::string formatPools(const Snapshot &s, const Rates &r) {
	if (s.poolWaiting.empty()) return {};
	std::string out("Pools waiting (avg dispatch):");
	for (size_t i(0) ; i < s.poolWaiting.size() ; i++) {
		const size_t member(i + 1);
		out += std::string(i > 0 ? " | " : " ") + (member < s.offsets.size() ? "n+" + std::to_string(s.offsets[member]) : "#" + std::to_string(member));
		out += " " + scaled(static_cast<double>(s.poolWaiting[i]));
		out += " (" + (i < r.poolDispatchSize.size() && r.poolDispatchSize[i] ? scaled(std::round(*r.poolDispatchSize[i])) : std::string("-")) + ")";
	}
	return out;
}
// "n", "n+2", ... from the offsets of the pattern, or "#3" if the offset is unknown.
inline std::string memberLabel(const Snapshot &s, const size_t m) {
	if (m == 0) return "n";
	return m < s.offsets.size() ? "n+" + std::to_string(s.offsets[m]) : "#" + std::to_string(m);
}
// The expected number of tuples that meet `goal` in the work discarded between two snapshots. It uses the measured
// prime rate q. Each discarded candidate counts with its stageProbability. Each discarded result counts as one tuple if
// it has enough primes, because it already passed the mandatory members.
inline double discardedTuples(const Snapshot &from, const Snapshot &to, const double q, const ShareRule &keep, const ShareRule &goal) {
	double tuples(0.);
	for (size_t m(0) ; m < to.discardedWaiting.size() && m < from.discardedWaiting.size() ; m++) {
		const double candidates(static_cast<double>(to.discardedWaiting[m] - from.discardedWaiting[m] + to.discardedTesting[m] - from.discardedTesting[m]));
		if (candidates > 0.) tuples += candidates * stageProbability(q, keep, goal, m);
	}
	for (size_t n(goal.minimum) ; n < to.discardedResults.size() && n < from.discardedResults.size() ; n++)
		tuples += static_cast<double>(to.discardedResults[n] - from.discardedResults[n]);
	return tuples;
}
// "Discarded at 4 job changes (waiting/in tests): n 21.0k/131k | n+2 2.10k/16.4k | ... |
// ~0.00213 blocks (1.2%), ~7.94 shares (0.9%)"
// If GPU data errors also discarded work, the line starts with "Discarded at 4 job changes and 1 GPU data error (...)".
// The result is empty if the miner discarded no work, or without discard counters. The percentages show the loss as a
// part of the estimate for the same interval plus the loss. `keep` is the rule of the pipeline, which depends on the
// mining mode, and `shareRule` is the rule for shares.
inline std::string formatDiscards(const Snapshot &from, const Snapshot &to, const Rates &r, const ShareRule &keep, const ShareRule &shareRule) {
	const uint64_t changes(to.discardEvents - from.discardEvents), errors(to.discardErrors - from.discardErrors);
	if (to.discardedWaiting.empty() || from.discardedWaiting.size() != to.discardedWaiting.size() || (!changes && !errors)) return {};
	const size_t members(to.discardedWaiting.size());
	std::string out("Discarded at ");
	if (changes || !errors) out += std::to_string(changes) + " job change" + (changes == 1 ? "" : "s");
	if (errors) out += std::string(changes ? " and " : "") + std::to_string(errors) + " GPU data error" + (errors == 1 ? "" : "s");
	out += " (waiting/in tests):";
	for (size_t m(0) ; m < members ; m++) {
		out += std::string(m > 0 ? " | " : " ") + memberLabel(to, m);
		out += " " + scaled(static_cast<double>(to.discardedWaiting[m] - from.discardedWaiting[m])) + "/" + scaled(static_cast<double>(to.discardedTesting[m] - from.discardedTesting[m]));
	}
	if (!r.enoughPrimes || keep.mandatory.size() != members) return out;
	const ShareRule blockRule{std::vector<bool>(members, true), members};
	const ShareRule rule(shareRule.mandatory.size() == members ? shareRule : poolShareRule(members));
	const double blocks(discardedTuples(from, to, r.primeRate, keep, blockRule)), shares(discardedTuples(from, to, r.primeRate, keep, rule));
	const double estimatedBlocks(r.blocksPerDay * r.seconds / 86400.), estimatedShares(r.sharesPerDay * r.seconds / 86400.);
	out += " | ~" + significant(blocks) + " blocks (" + percent(blocks > 0. ? blocks / (estimatedBlocks + blocks) : 0.) + ")";
	out += ", ~" + significant(shares) + " shares (" + percent(shares > 0. ? shares / (estimatedShares + shares) : 0.) + ")";
	return out;
}
// The r of each member between two snapshots. It is the number of finished tests divided by the number of passes
// (survivor pools). It includes unpublished tests, so that job changes cannot distort it. It is empty if there are
// fewer than 10 passes. The deviation is one standard deviation relative to r (binomial). The effective r is the
// geometric mean of the measured members and applies to all members. The lists are empty without counters for each
// member.
struct Ratios {
	std::vector<std::optional<double>> r, deviation; // By member
	std::optional<double> effective;
	size_t measured{0};
	double variance{0.}; // The sum of the squared deviations of the measured members
};
inline Ratios ratios(const Snapshot &from, const Snapshot &to) {
	Ratios out;
	const size_t members(to.tested.size());
	if (!members || from.tested.size() != members || from.passed.size() != members || to.passed.size() != members) return out;
	double logSum(0.);
	for (size_t m(0) ; m < members ; m++) {
		const double tests(static_cast<double>(to.tested[m] - from.tested[m])), passes(static_cast<double>(to.passed[m] - from.passed[m]));
		if (passes < 10. || tests < passes) {
			out.r.push_back(std::nullopt);
			out.deviation.push_back(std::nullopt);
			continue;
		}
		const double ratio(tests / passes), deviation(std::sqrt((1. - passes / tests) / passes));
		out.r.push_back(ratio);
		out.deviation.push_back(deviation);
		logSum += std::log(ratio);
		out.variance += deviation * deviation;
		out.measured++;
	}
	if (out.measured) out.effective = std::exp(logSum / static_cast<double>(out.measured));
	return out;
}
// "r per member (tests/passes): n 19.62 | n+2 19.58 | ... | n+12 20.43 +/-12% | n+18 - | n+20 - |
// effective 19.65 (5 of 7 measured): 11.8 blocks/d +/-6% (r0 for all 7: 11.9)"
// The result is empty without counters for each member (see Ratios). The line shows a deviation of 0.5% or more. The
// second estimate of the blocks uses the r of the first member for all members. Thus, the two estimates differ if the
// sieve depth is not the same for all members.
inline std::string formatRatios(const Snapshot &from, const Snapshot &to, const Rates &r) {
	const Ratios ratio(ratios(from, to));
	const size_t members(ratio.r.size());
	if (!members) return {};
	std::string out("r per member (tests/passes):");
	for (size_t m(0) ; m < members ; m++) {
		out += std::string(m > 0 ? " | " : " ") + memberLabel(to, m) + " ";
		if (!ratio.r[m]) {
			out += "-";
			continue;
		}
		std::ostringstream value;
		value << std::fixed << std::setprecision(2) << *ratio.r[m];
		out += value.str() + (*ratio.deviation[m] >= 0.005 ? " +/-" + percent(*ratio.deviation[m]) : "");
	}
	if (!ratio.effective || !(r.candidatesPerSecond > 0.)) return out;
	const double blocks(86400. * r.candidatesPerSecond / std::pow(*ratio.effective, static_cast<double>(members)));
	const double blocksDeviation(static_cast<double>(members) / static_cast<double>(ratio.measured) * std::sqrt(ratio.variance));
	std::ostringstream value;
	value << std::fixed << std::setprecision(2) << *ratio.effective;
	out += " | effective " + value.str() + " (" + std::to_string(ratio.measured) + " of " + std::to_string(members) + " measured): " + significant(blocks) + " blocks/d" + (blocksDeviation >= 0.005 ? " +/-" + percent(blocksDeviation) : "");
	if (r.enoughPrimes) out += " (r0 for all " + std::to_string(members) + ": " + significant(r.blocksPerDay) + ")";
	return out;
}
// "GPU data errors recovered: 2 since the start (the debug file has the details) | GPU restarts: 1 since the start |
// GPU commands with incorrect times: 3 (the statistics do not include them)"
// The line only has the parts whose number is not 0. The miner discarded the run of each data error, and the debug file
// has a line for each error.
inline std::string formatRecoveries(const Snapshot &s) {
	std::string out;
	if (s.gpuDataErrors) out = "GPU data errors recovered: " + std::to_string(s.gpuDataErrors) + " since the start (the debug file has the details)";
	if (s.gpuRestarts)
		out += std::string(out.empty() ? "" : " | ") + "GPU restarts: " + std::to_string(s.gpuRestarts) + " since the start";
	if (s.invalidTimestamps)
		out += std::string(out.empty() ? "" : " | ") + "GPU commands with incorrect times: " + std::to_string(s.invalidTimestamps) + " (the statistics do not include them)";
	return out;
}
// Selects the base for the rates over the last `window` seconds. `snapshots` has the snapshots of the start and of the
// last refreshes, with the oldest first. The base is the snapshot that is nearest to `window` seconds before the newest
// snapshot. While the run is shorter than the window, the base is the start. The function removes older snapshots.
inline const Snapshot& recentBase(std::deque<Snapshot> &snapshots, const double window) {
	const auto age([&snapshots](const Snapshot &s) {return std::chrono::duration<double>(snapshots.back().time - s.time).count();});
	while (snapshots.size() > 2 && age(snapshots[1]) >= window)
		snapshots.pop_front();
	if (snapshots.size() > 2 && std::abs(age(snapshots[1]) - window) < std::abs(age(snapshots.front()) - window))
		return snapshots[1];
	return snapshots.front();
}

// Stores totals over time, to calculate their change in the last minutes, hours or days. It stores at most one sample
// in `step` seconds. It keeps a sample until a newer sample is `keep` seconds old. The first sample is the start.
class History {
	using Clock = std::chrono::steady_clock;
	struct Sample {
		Clock::time_point time;
		std::vector<uint64_t> totals;
	};
	double _step, _keep;
	std::optional<Sample> _start;
	std::deque<Sample> _samples;
	static double _seconds(const Clock::time_point &from, const Clock::time_point &to) {return std::chrono::duration<double>(to - from).count();}
public:
	History(const double step, const double keep) : _step(step), _keep(keep) {}
	bool started() const {return _start.has_value();}
	void add(const Clock::time_point &time, const std::vector<uint64_t> &totals) {
		if (!_start) _start = Sample{time, totals};
		if (!_samples.empty() && _seconds(_samples.back().time, time) < _step) return;
		_samples.push_back({time, totals});
		while (_samples.size() > 1 && _seconds(_samples[1].time, time) >= _keep)
			_samples.pop_front();
	}
	void shift(const Clock::duration &downtime) { // Leaves out a time without a connection
		if (_start) _start->time += downtime;
		for (auto &sample : _samples) sample.time += downtime;
	}
	double seconds(const Clock::time_point &time) const {return _start ? _seconds(_start->time, time) : 0.;} // Since the start
	// The change of `totals` at `time` over the last `window` seconds. The base is the sample that is nearest to the
	// start of the window. While the history is shorter than the window, the base is the start, and `partial` is true.
	struct Change {
		std::vector<uint64_t> totals;
		bool partial{false};
	};
	Change change(const Clock::time_point &time, const std::vector<uint64_t> &totals, const double window) const {
		Change change{totals, true};
		if (!_start) return change;
		const Sample *base(&*_start);
		if (_seconds(_start->time, time) >= window) {
			change.partial = false;
			for (const auto &sample : _samples) {
				if (std::abs(_seconds(sample.time, time) - window) < std::abs(_seconds(base->time, time) - window))
					base = &sample;
			}
		}
		for (size_t i(0) ; i < change.totals.size() && i < base->totals.size() ; i++)
			change.totals[i] = change.totals[i] >= base->totals[i] ? change.totals[i] - base->totals[i] : 0;
		return change;
	}
};

// The expected r for numbers of `difficulty` bits after a sieve with the primes up to `limit`. The pools use the same
// formula (Mertens' theorem): difficulty/(c ln limit), c = e^gamma/ln 2 ~ 2.569544. The result is empty without a
// limit.
inline std::optional<double> expectedRatio(const double difficulty, const uint64_t limit) {
	if (limit < 2 || !(difficulty > 0.)) return std::nullopt;
	return difficulty/(std::exp(0.5772156649015329)/std::log(2.)*std::log(static_cast<double>(limit)));
}
// The expected r of GPUs that mine together. Each GPU has its own prime table, with its limit and the number of
// candidates that the GPU tested. The result is the number of all tests divided by the number of all primes. This is
// the harmonic mean of the r of the GPUs, weighted by their candidates. While no GPU has tested a candidate, all GPUs
// have the same weight.
inline std::optional<double> expectedRatio(const double difficulty, const std::vector<std::pair<uint64_t, uint64_t>> &tables) {
	const bool none(std::all_of(tables.begin(), tables.end(), [](const auto &table) {return table.second == 0;}));
	double tests(0.), primes(0.);
	for (const auto &[limit, candidates] : tables) {
		const auto r(expectedRatio(difficulty, limit));
		if (!r) return std::nullopt;
		const double weight(none ? 1. : static_cast<double>(candidates));
		tests += weight;
		primes += weight / *r;
	}
	return primes > 0. ? std::optional<double>(tests/primes) : std::nullopt;
}
// "2^33" for 2^33 and for 2^33 - 1, which is the usual form of a limit, else a number such as "3.00G".
inline std::string limitStr(const uint64_t limit) {
	for (int bits(1) ; bits < 64 ; bits++) {
		if (limit == (1ULL << bits) || limit == (1ULL << bits) - 1) return "2^" + std::to_string(bits);
	}
	return scaled(static_cast<double>(limit));
}
// Shows how far the effective r of a GPU since the start is above the expected r. An r that is too high is a sign of
// Fermat tests that miss primes, or of a lower sieve depth. The level is 2 from 10% and 1 from 5%. It is 0 in the first
// 30 minutes, and if the difference is not more than 3 standard deviations.
inline uint8_t ratioLevel(const Ratios &ratios, const std::optional<double> &expected, const double seconds) {
	if (!ratios.effective || !expected || seconds < 1800.) return 0;
	const double excess(*ratios.effective / *expected - 1.), deviation(std::sqrt(ratios.variance)/static_cast<double>(ratios.measured));
	if (excess <= 3.*deviation) return 0;
	return excess >= 0.10 ? 2 : excess >= 0.05 ? 1 : 0;
}

// "2.49M 112k 4.92k 219 13 0 0" for the tuples with a length of 1 and more.
inline std::string formatTuples(const Snapshot &s) {
	std::string out;
	for (size_t i(1) ; i < s.tuples.size() ; i++) out += (i > 1 ? " " : "") + scaled(static_cast<double>(s.tuples[i]));
	return out;
}
}

#endif
