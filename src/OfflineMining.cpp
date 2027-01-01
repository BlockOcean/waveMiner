// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

#include "OfflineMining.hpp"
#include <cmath>
#include <numeric>

OfflineMining::OfflineMining(Options &options, Core::Instance &miner, GPUs &gpus, std::atomic<bool> &running, const std::shared_ptr<Client> &client)
	: Mining(options, miner, gpus, running), _benchmark(options.mode == "Benchmark"), _client(client) {
	_top.status = "RUNNING"s;
	_top.found = _benchmark ? "Blocks"s : "Tuples"s;
	_top.difficulty = options.difficulty;
	if (_benchmark) {
		_top.timeLimit = options.benchmarkTimeLimit;
		_top.blockInterval = options.benchmarkBlockInterval;
	}
}

int OfflineMining::run() {
	const ClientInfo info(_client->info().value());
	Core::Configuration configuration(_options.miningConfig);
	configuration.initialBits = info.difficulty;
	configuration.initialTargetBits = info.targetOffsetBits;
	if (_init(configuration, info)) {
		_height = info.height;
		_miningStart = Clock::now();
		_startThreads(_client->getJob().value());
		_startStats();
		logger.hr();
		logger.log(_time() + " Started "s + _options.mode + ", difficulty "s + Core::doubleToString(_options.difficulty, 6) + "\n"s, MessageType::BOLD);
		if (_benchmark) _top.height = _height;
		_top.primorial = _miner.primorialStr();
		_top.gpus = _gpus.entries(_miner, _gpus.readings());
		_show();
		_refreshed = Clock::now();
	}
	else _giveUp();
	return Mining::run();
}

void OfflineMining::_turn() {
	const ClientInfo info(_client->info().value());
	if (_height != info.height) { // The next block of the benchmark
		_miner.invalidateWork();
		Core::Job job(_client->getJob().value());
		job.clearPreviousJobs = true;
		_miner.addJob(job);
		_height = info.height;
		logger.log(_time() + " Block "s + std::to_string(_height) + ", difficulty "s + Core::doubleToString(info.difficulty, 6) + "\n"s);
		_top.height = _height;
		_show();
	}
	else if (_miner.availableJobs() == 0) _miner.addJob(_client->getJob().value());

	for (const auto &result : _miner.getResults()) {
		logger.log(_time() + " "s + std::to_string(result.primeCount) + "-tuple found by "s + _client->finder(result) + "\nBase prime: "s + result.result.get_str() + "\n"s, MessageType::BOLD);
		_client->handleResult(result);
		if (result.primeCount < info.primeCountTarget) continue;
		_found.resize(std::max<size_t>(_found.size(), result.threadId + 1U));
		_found[result.threadId]++;
		if (_benchmark || _options.keepRunning) continue;
		_showSearchEnd();
		_running = false;
		return;
	}
	_client->process();

	const bool timeOver(_options.benchmarkTimeLimit > 0. && _elapsed() >= _options.benchmarkTimeLimit);
	if (_benchmark && (timeOver || (_options.benchmarkPrimeCountLimit > 0 && _miner.getTupleCounts()[1] >= _options.benchmarkPrimeCountLimit))) {
		_results(info);
		_running = false;
		return;
	}
	_refresh(info);
}

void OfflineMining::_updateTop(const ClientInfo&, const Rates &rates) {
	_top.positionsPerSecond = rates.now.positionsPerSecond;
	_top.blocksFound = std::accumulate(_found.begin(), _found.end(), uint64_t(0));
	for (auto &gpu : _top.gpus) gpu.found = gpu.number < _found.size() ? _found[gpu.number] : 0;
}

// The number of candidates tested per second, the ratio of candidates to primes, and the average number of seconds for
// a whole tuple. The last value assumes that each member is prime as often as the first one.
struct Speed {
	double candidatesPerSecond, ratio, secondsPerTuple;
	Speed(const std::vector<uint64_t> &tuples, const double seconds) : candidatesPerSecond(static_cast<double>(tuples[0])/seconds),
		ratio(static_cast<double>(tuples[0])/static_cast<double>(tuples[1])), secondsPerTuple(std::pow(ratio, static_cast<double>(tuples.size() - 1))/candidatesPerSecond) {}
};

void OfflineMining::_showSearchEnd() {
	const double seconds(_elapsed());
	const std::vector<uint64_t> tuples(_miner.getTupleCounts());
	const Speed speed(tuples, seconds);
	logger.display().end(); // Shows the results as plain lines below the dashboard
	logger.log("Search finished after "s + Core::doubleToString(seconds, 6) + " s and "s + Core::formattedCounts(tuples) + " tuples.\n"s
		+ "Estimated average time between finds: "s + Core::formattedDuration(speed.secondsPerTuple) + " (1/2 chance: "s + Core::formattedDuration(std::log(2.)*speed.secondsPerTuple) + ").\n"s, MessageType::SUCCESS);
}

void OfflineMining::_results(const ClientInfo &info) {
	const double seconds(_elapsed());
	const Telemetry::Snapshot end(Telemetry::snapshot(_miner));
	const Speed speed(end.tuples, seconds);
	logger.display().end(); // Shows the results as plain lines below the dashboard
	logger.log("Benchmark finished after "s + Core::doubleToString(seconds, 6) + " s.\n"s + Core::doubleToString(speed.candidatesPerSecond, 6) + " candidates/s, ratio "s
		+ Core::doubleToString(speed.ratio, 6) + " -> "s + Core::doubleToString(86400./speed.secondsPerTuple, 6) + " block(s)/day\n"s, MessageType::SUCCESS);
	const Telemetry::Rates average(Telemetry::measure(_statsStart, end, _shareRule(info)));
	std::vector<std::string> lines{"Average: "s + Telemetry::format(average)}, details(_details(info, end, average));
	if (!Telemetry::formatGpu(average).empty()) lines.push_back(Telemetry::formatGpu(average));
	lines.insert(lines.end(), details.begin(), details.end());
	const std::string unknown("-.------");
	std::string found("Tuples found: "), rates("Tuples per s: "), ratios("Tuple ratios: ");
	for (size_t i(0) ; i < end.tuples.size() ; i++) {
		const double tuples(static_cast<double>(end.tuples[i]));
		found += (i > 0 ? ", "s : ""s) + std::to_string(end.tuples[i]);
		rates += (i > 0 ? ", "s : ""s) + (seconds > 0. ? Core::doubleToString(tuples/seconds, 6) : unknown);
		if (i > 0) ratios += (i > 1 ? ", "s : ""s) + (end.tuples[i] > 0 ? Core::doubleToString(static_cast<double>(end.tuples[i - 1])/tuples, 6) : unknown);
	}
	lines.insert(lines.end(), {found, rates, ratios});
	if (!_options.miningConfig.openCL) lines.push_back(_miner.cpuTaskTimesStr());
	for (const auto &line : lines) logger.log(line + "\n"s);
}
