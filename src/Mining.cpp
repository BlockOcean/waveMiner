// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

#include "Mining.hpp"
#include <algorithm>
#include <cctype>
#include <thread>

// The dashboard shows the average speed, and the average blocks and shares per day, over the last 10 minutes. If the
// run is shorter, the average is since the start. It excludes older rates, because the clocks or other settings
// possibly changed.
constexpr double averageWindow(600.);
constexpr std::chrono::milliseconds turnInterval(10);

Mining::Mining(Options &options, Core::Instance &miner, GPUs &gpus, std::atomic<bool> &running) : _options(options), _miner(miner), _gpus(gpus), _running(running) {
	_top.version = versionString;
	_top.mode = options.mode;
	_top.gpus = gpus.names();
}

int Mining::run() {
	while (_running && _check()) {
		_turn();
		logger.display().check();
		std::this_thread::sleep_for(turnInterval);
	}
	_miner.stop();
	return _failed ? 1 : 0;
}

bool Mining::_check() {
	const auto recoveries(_miner.takeGPURecoveries());
	for (const auto &recovery : recoveries) {
		logger.log(_time() + " "s + recovery.message + "\n"s, MessageType::WARNING);
		logger.logDebug("\t"s + recovery.details + "\n"s);
	}
	if (!recoveries.empty()) _gpus.restoreStoppedTuning(_miner);
	for (const auto &line : _gpus.changedTuning()) logger.log(_time() + " "s + line + "\n"s, MessageType::WARNING);
	if (_miner.failure().empty()) return true;
	logger.log(_miner.failure() + "\n"s, MessageType::ERROR);
	_failed = true;
	return false;
}

bool Mining::_init(const Core::Configuration &userConfiguration, const ClientInfo &info, const bool quiet) {
	Core::Configuration configuration(userConfiguration);
	configuration.patternMin = info.patternMin;
	configuration.primeCountTarget = info.primeCountTarget;
	configuration.primeCountMin = info.primeCountMin;
	if (!quiet) logger.log("Initialization started...\n"s);
	_miner.init(configuration);
	if (!_miner.inited()) {
		logger.log("The miner did not start:\n"s, MessageType::ERROR);
		for (const auto &message : _miner.initMessages()) logger.log("\t"s + message, MessageType::ERROR);
		return false;
	}
	if (!quiet) logger.log("Done. Parameters:\n"s + _miner.paramsStr());
	_gpus.applyTuning(_miner);
	logger.logDebug("Initialization details:\n"s + _miner.detailsStr() + hostUsageStr() + (_miner.gpuCount() > 0 ? " | GPU init: "s + _miner.gpuInitStr() : ""s) + "\n"s);
	return true;
}

void Mining::_giveUp() {
	logger.log("waveMiner cannot start mining\n"s, MessageType::ERROR);
	logger.display().end();
	_gpus.restoreTuning();
	waitForUser();
	_failed = true;
	_running = false;
}

void Mining::_startThreads(Core::Job job) {
	job.clearPreviousJobs = true;
	_miner.addJob(job);
	_miner.startThreads(); // Also creates the counters
}

// Shows the labels of the members, and the number of tuples by length.
static void showMembers(Display::State &top, const Telemetry::Snapshot &now) {
	top.members.clear();
	for (size_t m(0) ; m + 1 < now.tuples.size() ; m++) top.members.push_back(Telemetry::memberLabel(now, m));
	top.tuples.assign(now.tuples.begin() + (now.tuples.empty() ? 0 : 1), now.tuples.end());
}

void Mining::_startStats() {
	_statsStart = _statsLast = Telemetry::snapshot(_miner);
	_recent.assign(1, _statsStart);
	_averaged = _statsStart.time;
	_gpus.startStats(_miner);
	showMembers(_top, _statsStart);
}

void Mining::_refresh(const ClientInfo &info) {
	if (!(_options.refreshInterval > 0.) || Core::timeSince(_refreshed) <= _options.refreshInterval || !_miner.running()) return;
	const Telemetry::Snapshot now(Telemetry::snapshot(_miner));
	if (!Telemetry::continues(_statsLast, now)) {
		_statsStart = _statsLast = now;
		_recent.clear();
	}
	_recent.push_back(now);
	const Telemetry::ShareRule rule(_shareRule(info));
	const Rates rates{Telemetry::measure(_statsLast, now, rule), Telemetry::measure(Telemetry::recentBase(_recent, averageWindow), now, rule), Telemetry::measure(_statsStart, now, rule)};
	const std::vector<GPUSensors::Reading> readings(_gpus.readings());
	_showRates(now, rates);
	_top.gpus = _gpus.entries(_miner, readings, rule);
	for (const auto &line : _gpus.checkRatios(_miner, _top.gpus, _top.difficulty)) logger.log(_time() + " "s + line + "\n"s, MessageType::WARNING);
	_updateTop(info, rates);
	_show();
	_logRates(now, rates.now, _gpus.sensorsStr(readings));
	if (_options.statsAverageInterval > 0. && Core::timeSince(_averaged) >= _options.statsAverageInterval) _logAverages(info, now, rates.average);
	_statsLast = now;
	_refreshed = Clock::now();
}

void Mining::_showRates(const Telemetry::Snapshot &now, const Rates &rates) {
	const auto known([](const Telemetry::Rates &r, const double value) {return r.enoughPrimes ? std::optional<double>(value) : std::nullopt;});
	_top.candidatesPerSecond = rates.now.candidatesPerSecond;
	_top.testsPerSecond = rates.now.testsPerSecond;
	_top.averageCandidatesPerSecond = rates.recent.candidatesPerSecond;
	_top.averageSeconds = rates.recent.seconds;
	_top.blocksPerDay = known(rates.recent, rates.recent.blocksPerDay);
	_top.sharesPerDay = known(rates.recent, rates.recent.sharesPerDay);
	if (_options.mode != "Search") _top.blocksExpected = known(rates.average, rates.average.blocksPerDay*rates.average.seconds/86400.);
	const Telemetry::Ratios ratios(Telemetry::ratios(_statsStart, now));
	_top.r = ratios.effective;
	_top.memberR = ratios.r;
	_top.memberDeviation = ratios.deviation;
	showMembers(_top, now);
}

void Mining::_logRates(const Telemetry::Snapshot &now, const Telemetry::Rates &rates, const std::string &sensors) {
	logger.logPlain(_time() + " "s + Telemetry::format(rates) + _ratesNote() + "\n"s);
	std::string found(_top.found); // "shares", "blocks" or "tuples"
	std::transform(found.begin(), found.end(), found.begin(), [](unsigned char c) {return std::tolower(c);});
	if (!_top.gpus.empty()) logger.logPlain(_time() + " "s + Display::gpuLine(_top.gpus, found) + "\n"s);
	for (const auto &line : {Telemetry::formatGpu(rates), Telemetry::formatPools(now, rates)}) {
		if (!line.empty()) logger.logDebug("\t"s + line + "\n"s);
	}
	if (!sensors.empty()) logger.logDebug(_time() + " Sensors: "s + sensors + "\n"s);
}

void Mining::_logAverages(const ClientInfo &info, const Telemetry::Snapshot &now, const Telemetry::Rates &average) {
	logger.logPlain(_time() + " Average over "s + Core::formattedDuration(average.seconds) + ": "s + Telemetry::format(average) + _averageNote(average) + " | tuples "s + Telemetry::formatTuples(now) + "\n"s, MessageType::BOLD);
	for (const auto &line : _averageLines()) logger.logPlain("\t"s + line + "\n"s);
	std::string blocks; // The blocks found since the start, and the number that the averages predict
	if (_options.mode != "Search") {
		blocks = "Blocks found "s + std::to_string(_top.blocksFound);
		if (_top.blocksExpected) blocks += ", expected "s + Telemetry::significant(*_top.blocksExpected) + " at difficulty "s + Display::difficultyStr(_top.difficulty);
	}
	for (const auto &line : _details(info, now, average, blocks)) logger.logPlain("\t"s + line + "\n"s);
	logger.logDebug("\t"s + hostUsageStr() + "\n"s);
	_averaged = now.time;
}

std::vector<std::string> Mining::_details(const ClientInfo &info, const Telemetry::Snapshot &to, const Telemetry::Rates &average, const std::string &blocks) const {
	const Telemetry::ShareRule rule(_shareRule(info));
	std::vector<std::string> lines{Telemetry::formatRatios(_statsStart, to, average), blocks,
		Telemetry::formatDiscards(_statsStart, to, average, {info.patternMin, info.primeCountMin}, rule), Telemetry::formatRecoveries(to)};
	lines.erase(std::remove(lines.begin(), lines.end(), ""s), lines.end());
	const auto gpus(_gpus.averages(_miner, rule));
	lines.insert(lines.end(), gpus.begin(), gpus.end());
	return lines;
}
