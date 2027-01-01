// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT
// Contains parts of rieMiner, (c) 2017-2025 Pttn and contributors (https://riecoin.xyz/rieMiner), MIT license

#include "Benchmark.hpp"

// The difficulty in units of 1/65536
static uint64_t fixedDifficulty(const double difficulty) {return static_cast<uint64_t>(std::round(65536.*difficulty));}
static uint64_t difficultyBits(const double difficulty) {return fixedDifficulty(difficulty)/65536U;} // The integer part

// L: the 16 bits after the leading 1 of the target, from the fraction of the difficulty
static uint16_t leadingBits(const double difficulty) {
	return static_cast<uint16_t>(std::round(std::pow(2., 16. + static_cast<double>(fixedDifficulty(difficulty) % 65536U)/65536.)) - 65536.);
}

static ClientInfo offlineInfo(const std::vector<uint64_t> &pattern, const double difficulty, const uint32_t height, const uint32_t primeCountMin, const uint32_t offsetBits) {
	ClientInfo info;
	info.height = height;
	info.powVersion = 1;
	info.acceptedPatterns = {pattern};
	info.patternMin = std::vector<bool>(pattern.size(), true);
	info.primeCountTarget = pattern.size();
	info.primeCountMin = primeCountMin;
	info.difficulty = difficulty;
	info.targetOffsetBits = offsetBits;
	return info;
}

BMClient::BMClient(const Options &options) : _pattern(options.miningConfig.pattern), _difficulty(options.difficulty), _blockInterval(options.benchmarkBlockInterval),
	_reserved(options.benchmarkNetworkOffsets && difficultyBits(options.difficulty) > 264U ? 264U : 80U) {}

void BMClient::process() {
	std::lock_guard<std::mutex> lock(_jobMutex);
	if (_height == 0 || _blockInterval <= 0. || Core::timeSince(_blockStart) < _blockInterval) return;
	_height++;
	_jobs = 0;
	_blockStart = std::chrono::steady_clock::now();
}

std::optional<ClientInfo> BMClient::info() const {
	return offlineInfo(_pattern, _difficulty, _height, _pattern.size(), difficultyBits(_difficulty) - _reserved);
}

std::optional<Core::Job> BMClient::getJob() {
	std::lock_guard<std::mutex> lock(_jobMutex);
	if (_height == 0) { // The first block starts with the first job
		_height = 1;
		_blockStart = std::chrono::steady_clock::now();
	}
	Core::Job job;
	job.id = _jobs;
	job.target = 1;
	job.target <<= 16;
	job.target += leadingBits(_difficulty);
	job.target <<= 32 + (_reserved - 80U);
	job.target += _height;
	job.target <<= 32;
	job.target += _jobs;
	job.target <<= difficultyBits(_difficulty) - _reserved;
	_jobs++;
	return job;
}

SearchClient::SearchClient(const Options &options) : _pattern(options.miningConfig.pattern), _difficulty(options.difficulty),
	_primeCountMin(options.tupleLengthMin >= 1 && options.tupleLengthMin <= options.miningConfig.pattern.size() ? options.tupleLengthMin : std::max<uint32_t>(1U, options.miningConfig.pattern.size() - 1U)),
	_tuplesFile(options.tuplesFile), _random(std::random_device{}()) {
	logger.log("The miner shows the tuples with "s + std::to_string(_primeCountMin) + " or more primes and writes them to "s + _tuplesFile + "\n"s);
}

std::optional<ClientInfo> SearchClient::info() const {
	return offlineInfo(_pattern, _difficulty, 1U, _primeCountMin, difficultyBits(_difficulty) - 80U);
}

std::optional<Core::Job> SearchClient::getJob() {
	Core::Job job;
	job.target = 1;
	job.target <<= 16;
	job.target += leadingBits(_difficulty);
	for (int i(0) ; i < 5 ; i++) { // 80 random bits
		job.target <<= 16;
		job.target += static_cast<uint32_t>(_random() & 0xFFFFU);
	}
	job.target <<= difficultyBits(_difficulty) - 96U;
	return job;
}

void SearchClient::handleResult(const Core::Result &result) {
	std::lock_guard<std::mutex> lock(_fileMutex);
	std::ofstream file(_tuplesFile, std::ios::app);
	if (file)
		file << result.primeCount << "-tuple: " << result.result << std::endl;
	else
		logger.log("The miner could not write the tuple to "s + _tuplesFile + "\n"s, MessageType::ERROR);
}
