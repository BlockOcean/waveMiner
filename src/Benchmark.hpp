// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT
// Contains parts of rieMiner, (c) 2017-2025 Pttn and contributors (https://riecoin.xyz/rieMiner), MIT license

// The work of the Benchmark and Search modes, which the miner creates without a server.
// Benchmark: the targets are fixed at Difficulty, so that the results of different runs are comparable. In binary, a
// target is 1 . L . height . job . zeros.
// - L is the 16 bits of the fraction of the difficulty: 2^(16 + fraction) - 2^16.
// - The height and the number of the job have 32 bits each.
// - The number of zeros at the end is difficulty - 80. The miner can use these bits for offsets.
// - With BenchmarkNetworkOffsets and a difficulty of 265 or more, 184 more zeros follow L, and difficulty - 264 zeros
//   are at the end. This is the limit of pools and nodes.
// A new block starts every BenchmarkBlockInterval seconds. A full tuple counts as a block.
// Search: the targets are random. A target is 1 . L . 80 random bits . difficulty - 96 zeros. The miner writes tuples
// with TupleLengthMin or more primes to TuplesFile.
#ifndef HEADER_Benchmark_hpp
#define HEADER_Benchmark_hpp

#include "Client.hpp"
#include <random>

class BMClient : public Client {
	const std::vector<uint64_t> _pattern;
	const double _difficulty, _blockInterval;
	const uint64_t _reserved; // Bits of the target above the offsets: 80, or 264 with BenchmarkNetworkOffsets
	uint32_t _height{0}, _jobs{0}; // The height (1 from the first job), and the number of jobs at this height
	std::chrono::steady_clock::time_point _blockStart;
public:
	BMClient(const Options&);
	void process() override; // Starts a new block when BenchmarkBlockInterval has passed
	std::optional<ClientInfo> info() const override;
	std::optional<Core::Job> getJob() override;
};

class SearchClient : public Client {
	const std::vector<uint64_t> _pattern;
	const double _difficulty;
	const uint32_t _primeCountMin;
	const std::string _tuplesFile;
	std::mutex _fileMutex;
	std::mt19937_64 _random;
public:
	SearchClient(const Options&);
	std::optional<ClientInfo> info() const override;
	std::optional<Core::Job> getJob() override;
	void handleResult(const Core::Result&) override; // Appends the tuple to TuplesFile
};

#endif
