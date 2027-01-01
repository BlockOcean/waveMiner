// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

// Tests the values with which mining starts: the prime table, the primorial, the sieve and the number of primorial
// offsets for each job. The cases have different difficulties, patterns and numbers of threads. These values
// determine the blocks per day, and no other test fails if a change makes them worse. If a change improves them, the
// failed test shows the new values to enter here.

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <regex>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>
#include "Core.hpp"
#include "PrimorialOffsets.hpp"

using Pattern = std::vector<uint64_t>;
static const Pattern lower7{0, 2, 4, 2, 4, 6, 2}, upper7{0, 2, 6, 4, 2, 4, 2}; // The 7-tuple patterns of the network

struct Case {
	Pattern pattern;
	double difficulty;
	// If true, the case uses the offset width of the benchmark. If false, it uses the offset width of the network,
	// less the margin of main.cpp for retunes (RestartDifficultyFactor 1.03).
	bool benchmark;
	uint16_t threads;
	uint64_t tableLimit; // 0 selects Auto
	std::string expected; // Sieve workers, prime table, primorial, sieve, primorial offsets
};

static Core::Configuration configuration(const Case &c) {
	Core::Configuration configuration;
	configuration.openCL = false;
	configuration.cpuFermat = CPUFermat::Engine::GMP; // The number of sieve workers depends on this
	configuration.pattern = c.pattern;
	configuration.patternMin = std::vector<bool>(c.pattern.size(), true);
	configuration.primeCountTarget = configuration.primeCountMin = static_cast<uint32_t>(c.pattern.size());
	configuration.threads = c.threads;
	configuration.primeTableLimit = c.tableLimit;
	configuration.initialBits = static_cast<uint64_t>(c.difficulty);
	const uint32_t bits(static_cast<uint32_t>(c.difficulty));
	configuration.initialTargetBits = c.benchmark ? bits - 80 : bits - 264 - static_cast<uint32_t>(std::ceil(configuration.initialBits*0.03));
	return configuration;
}

// Reads the values from the parameters that the miner shows.
static std::string numbers(const std::string &parameters) {
	static const std::array<std::regex, 6> fields{
		std::regex("\\((\\d+) Sieve Worker"), std::regex("Prime Table: (\\d+ entries, largest \\d+)"), std::regex("Primorial: (p\\d+# = \\d+#)"),
		std::regex("Sieve Size: (2\\^\\d+)"), std::regex("Sieve Iterations: (\\d+)"), std::regex("Primorial Offsets: (\\d+)")};
	std::string text;
	for (const auto &field : fields) {
		std::smatch match;
		if (!std::regex_search(parameters, match, field)) throw std::runtime_error("a number is missing in the logged parameters:\n" + parameters);
		text += (text.empty() ? "" : " | ") + match[1].str();
	}
	return text;
}

// Compares the prime table with a simple sieve, around the ends of the blocks of the sieve. It also reads the table
// from its file.
static void checkPrimeTable() {
	const auto require([](const bool ok, const std::string &what) {if (!ok) throw std::runtime_error("prime table: " + what);});
	constexpr uint64_t block(1 << 24);
	std::vector<bool> composite(2*block + 100);
	std::vector<uint64_t> primes;
	for (uint64_t p(2) ; p < composite.size() ; p++) {
		if (composite[p]) continue;
		primes.push_back(p);
		for (uint64_t multiple(p*p) ; multiple < composite.size() ; multiple += p) composite[multiple] = true;
	}
	for (const uint64_t limit : {uint64_t(0), uint64_t(1), uint64_t(2), uint64_t(3), uint64_t(16), uint64_t(17), uint64_t(1000), block - 3, block - 1, block, block + 43, 2*block - 39, 2*block + 99}) {
		std::vector<uint64_t> expected(primes.begin(), std::upper_bound(primes.begin(), primes.end(), limit));
		require(Core::generatePrimeTable(limit) == expected, "wrong primes up to " + std::to_string(limit));
		if (expected.size()%2 == 1) expected.pop_back();
		const Core::PrimeTable table(Core::loadPrimeTable(limit));
		require(std::equal(table.primes.begin(), table.primes.end(), expected.begin(), expected.end()), "wrong table up to " + std::to_string(limit));
	}
	const auto folder(std::filesystem::current_path()), own(folder/"startup-check-table");
	std::filesystem::create_directories(own);
	std::filesystem::current_path(own);
	const uint64_t last(2000003); // A prime
	const auto saved(Core::generatePrimeTable(last));
	std::ofstream(primeTableFile, std::ios::binary).write(reinterpret_cast<const char*>(saved.data()), saved.size()*sizeof(saved[0]));
	const auto part(Core::loadPrimeTable(1500000)), whole(Core::loadPrimeTable(last)), longer(Core::loadPrimeTable(last + 1));
	std::filesystem::current_path(folder);
	std::filesystem::remove_all(own);
	require(part.fromFile && whole.fromFile && !longer.fromFile, "the file is read when it goes far enough, and only then");
	require(part.primes == Core::loadPrimeTable(1500000).primes && whole.primes == Core::loadPrimeTable(last).primes, "the file gives other primes");
	std::cout << "PASS: prime table and its file\n";
}

// With each built-in offset, no member of the pattern may be a multiple of a prime in the primorial. If one is, the
// sieve finds no candidates for this offset. The test uses the primes in the primorials of the network for two
// widths. At 2180 bits, the miner changes to a different set of offsets, so the test uses 2179 bits. The largest
// candidates that the GPUs support have 4096 bits.
static void checkOffsets() {
	const std::vector<Pattern> patterns{{0}, {0, 2}, {0, 2, 4}, {0, 4, 2}, {0, 2, 4, 2}, {0, 2, 4, 2, 4}, {0, 4, 2, 4, 2}, {0, 4, 2, 4, 2, 4}, lower7, upper7,
		{0, 2, 4, 2, 4, 6, 2, 6}, {0, 2, 4, 6, 2, 6, 4, 2}, {0, 6, 2, 6, 4, 2, 4, 2}, {0, 2, 4, 2, 4, 6, 2, 6, 4}, {0, 2, 4, 6, 2, 6, 4, 2, 4}, {0, 4, 2, 4, 6, 2, 6, 4, 2}, {0, 4, 6, 2, 6, 4, 2, 4, 2},
		{0, 2, 4, 2, 4, 6, 2, 6, 4, 2}, {0, 2, 4, 6, 2, 6, 4, 2, 4, 2}, {0, 2, 4, 2, 4, 6, 2, 6, 4, 2, 4}, {0, 4, 2, 4, 6, 2, 6, 4, 2, 4, 2}, {0, 2, 4, 2, 4, 6, 2, 6, 4, 2, 4, 6}, {0, 6, 4, 2, 4, 6, 2, 6, 4, 2, 4, 2}, {0, 4}};
	const std::vector<uint64_t> primes(Core::generatePrimeTable(5000));
	for (const auto &pattern : patterns) {
		for (const uint64_t bits : {2179U, 4096U}) {
			const std::vector<uint64_t> offsets(Core::builtInOffsets(pattern, bits));
			const std::string name(Core::formatContainer(pattern) + " at " + std::to_string(bits) + " bits");
			if (offsets.size() < 64 || std::set<uint64_t>(offsets.begin(), offsets.end()).size() != offsets.size())
				throw std::runtime_error("primorial offsets: fewer than 64 different ones for " + name);
			double primorialBits(0.);
			for (const uint64_t p : primes) {
				primorialBits += std::log2(p);
				if (primorialBits >= bits - 264) break;
				for (uint64_t member : offsets) {
					for (const uint64_t gap : pattern) {
						member += gap;
						if (member%p == 0) throw std::runtime_error("primorial offsets: " + std::to_string(p) + " divides " + std::to_string(member) + ", " + name);
					}
				}
			}
		}
	}
	if (!Core::builtInOffsets({}, 1152).empty() || !Core::builtInOffsets({2, 4}, 1152).empty() || !Core::builtInOffsets({0, 6, 6}, 1152).empty())
		throw std::runtime_error("primorial offsets for a pattern without built-in ones");
	std::cout << "PASS: built-in primorial offsets of " << patterns.size() << " patterns\n";
}

int main() {
	try {
		checkPrimeTable();
		checkOffsets();
	}
	catch (const std::exception &e) {
		std::cerr << "FAIL: " << e.what() << "\n";
		return 1;
	}
	const std::vector<Case> cases{
		{lower7, 700., false, 4, 5000000, "3 | 348512 entries, largest 4999963 | p60# = 281# | 2^22 | 64 | 92"},
		{lower7, 1024., false, 4, 5000000, "2 | 348512 entries, largest 4999963 | p96# = 503# | 2^22 | 64 | 92"},
		{lower7, 1152.7, false, 4, 5000000, "2 | 348512 entries, largest 4999963 | p110# = 601# | 2^22 | 64 | 92"},
		{lower7, 1152.7, true, 4, 5000000, "2 | 348512 entries, largest 4999963 | p133# = 751# | 2^22 | 64 | 92"},
		{lower7, 1152.7, false, 16, 5000000, "6 | 348512 entries, largest 4999963 | p110# = 601# | 2^22 | 64 | 92"},
		{lower7, 1350., false, 16, 5000000, "5 | 348512 entries, largest 4999963 | p130# = 733# | 2^22 | 64 | 92"},
		{lower7, 1795., false, 16, 5000000, "3 | 348512 entries, largest 4999963 | p174# = 1033# | 2^22 | 64 | 92"},
		{lower7, 2180., false, 16, 5000000, "2 | 348512 entries, largest 4999963 | p211# = 1297# | 2^22 | 64 | 64"},
		{upper7, 700., false, 4, 5000000, "3 | 348512 entries, largest 4999963 | p60# = 281# | 2^22 | 64 | 68"},
		{upper7, 1152.7, false, 4, 5000000, "2 | 348512 entries, largest 4999963 | p110# = 601# | 2^22 | 64 | 68"},
		{upper7, 1152.7, true, 16, 5000000, "5 | 348512 entries, largest 4999963 | p133# = 751# | 2^22 | 64 | 68"},
		{upper7, 1350., false, 16, 5000000, "5 | 348512 entries, largest 4999963 | p130# = 733# | 2^22 | 64 | 68"},
		{upper7, 2180., false, 16, 5000000, "2 | 348512 entries, largest 4999963 | p211# = 1297# | 2^22 | 64 | 64"},
		{lower7, 500., false, 4, 0, "3 | 3461976 entries, largest 58207637 | p35# = 149# | 2^22 | 64 | 92"},
		{{0, 2, 4, 2, 4, 6, 2, 6, 4, 2}, 1152., false, 4, 0, "3 | 1091684 entries, largest 17006089 | p110# = 601# | 2^22 | 64 | 92"},
		{{0, 2, 4, 2, 4, 6, 2, 6, 4, 2, 4, 6}, 1152., false, 40, 0, "26 | 19014 entries, largest 212561 | p110# = 601# | 2^22 | 64 | 64"},
		{{0, 2}, 1152., false, 16, 5000000, "1 | 348512 entries, largest 4999963 | p110# = 601# | 2^22 | 64 | 64"},
		{{0, 4, 2, 4, 2, 4}, 1152., false, 16, 5000000, "3 | 348512 entries, largest 4999963 | p110# = 601# | 2^22 | 64 | 64"}};
	int failed(0);
	for (const auto &c : cases) {
		Core::Instance miner;
		miner.init(configuration(c));
		std::string found;
		if (miner.inited()) found = numbers(miner.paramsStr());
		else for (const auto &message : miner.initMessages()) found += message;
		if (found == c.expected) continue;
		std::cerr << "FAIL: difficulty " << c.difficulty << (c.benchmark ? " (benchmark)" : "") << ", gaps " << Core::formatContainer(c.pattern) << ", " << c.threads
			<< " threads, table limit " << c.tableLimit << "\n  found    " << found << "\n  expected " << c.expected << "\n";
		failed++;
	}
	if (failed == 0) std::cout << "PASS: " << cases.size() << " starts with the expected prime table, primorial, sieve and offsets\n";
	return failed == 0 ? 0 : 1;
}
