// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT
// Contains parts of rieMiner, (c) 2017-2025 Pttn and contributors (https://riecoin.xyz/rieMiner), MIT license

// The start and the end of waveMiner, the handler for Ctrl+C, and mining for pools and nodes.
#include <algorithm>
#include <cmath>
#include <csignal>
#include <cstdlib>
#include <thread>
#include "API.hpp"
#include "Benchmark.hpp"
#include "GPUSettings.hpp"
#include "OfflineMining.hpp"
#include "Pools.hpp"
#include "Solo.hpp"
#include "Startup.hpp"

// These variables are outside of main because the handler for Ctrl+C and NetworkMining use them.
static const auto programStart(std::chrono::steady_clock::now());
static std::atomic<bool> running(true); // False if mining must end
static std::atomic<bool> ended(false); // True when mining has ended and the GPU tuning is restored
static GPUs gpus;
static Core::Instance miner;
static std::shared_ptr<Client> client;

// Mining for pools or nodes. A new block replaces the work. The miner starts again (retune) if the difficulty changes
// by more than RestartDifficultyFactor, or if the share rule changes. Without a server, mining pauses. The averages
// continue after all of these events. They start again only if the server no longer accepts the pattern that the miner
// uses.
class NetworkMining : public Mining {
	const bool _pool;
	const std::shared_ptr<NetworkedClient> _client;
	const std::shared_ptr<Pools> _pools; // Null if the mode is not Pool
	std::unique_ptr<API> _api; // Null without APIPort, or if the API did not start
	std::vector<bool> _idle; // True if the API paused it. One value for each GPU, or one for the CPU
	std::optional<std::map<std::string, std::string>> _previousGPUSettings; // Until a start with the new settings succeeds
	uint32_t _height{0};
	uint64_t _source{0}; // Changes when the miner changes to another pool
	uint64_t _blocks{0}; // The number of new blocks since the start of the averages
	// The values from the last start of the miner
	double _startDifficulty{0.}; // Of the network, without DifficultyOffset
	std::string _primorial, _lanes;
	std::vector<uint64_t> _pattern;
	std::pair<std::vector<bool>, uint32_t> _rule; // The members that must be prime, and the minimum number of primes
	bool _keepStats{false}; // True if the next start continues with the same pattern and averages
	std::optional<Clock::time_point> _paused, _connected; // The start of the pause, and of mining on this connection
	uint64_t _reconnections{0};
	// The totals over the last minutes and hours, and over the last days. For a pool, these are the accepted, rejected
	// (not stale) and stale shares. For solo mining, these are the found, orphaned, stale and rejected blocks.
	Telemetry::History _hours{60., 86400.}, _days{3600., 7.*86400.};
	std::vector<uint64_t> _shownTotals; // In the SHARES or BLOCKS box, which the miner draws again if they change

	bool _allIdle() const {return std::find(_idle.begin(), _idle.end(), false) == _idle.end();}
	std::vector<uint64_t> _totals() const;
	double _raised(const double difficulty) const {return difficulty + 32.*_options.difficultyOffset;} // With DifficultyOffset
	std::string _difficultyStr(const ClientInfo &info) const {
		return Core::doubleToString(_raised(info.difficulty), 3) + (_options.difficultyOffset > 0 ? " (offset +"s + std::to_string(32*_options.difficultyOffset) + ")"s : ""s);
	}
	Telemetry::Rates _averageShown() const {return Telemetry::measure(_statsStart, _statsLast, Telemetry::poolShareRule(_pattern.size()));} // At the last refresh
	double _coinsPerDay(const Telemetry::Rates&) const; // For the user, after the dev fee and before the fee of the pool
	void _waitForServer();
	void _pause(const std::string &status); // Until _start. The dashboard shows `status`. The averages exclude the pause
	void _handleResults();
	std::string _carryOut(const API::Command&); // Returns the answer for the API, or throws the reason for a failure
	void _changeGPUSettings(const std::map<std::string, std::string>&); // For the next start or applyTuning
	void _start(const ClientInfo&);
	void _restarted(const ClientInfo&, Clock::time_point since, bool resumed, const std::string &changes);
	void _newBlock(const ClientInfo&);
	void _updateMining(const ClientInfo&); // Updates the status, the server and the block on the dashboard
	void _updateResults(const ClientInfo&, const Telemetry::Rates &average); // In total, per GPU and per time window
	void _updateShareRatio(const ClientInfo&, const std::vector<uint64_t> &sharesByLength);
protected:
	void _turn() override;
	void _show() override;
	std::string _time() const override {return Core::formattedClockTimeNow();}
	Telemetry::ShareRule _shareRule(const ClientInfo&) const override;
	void _updateTop(const ClientInfo&, const Rates&) override;
	std::string _ratesNote() const override;
	std::string _averageNote(const Telemetry::Rates &average) const override {
		return average.enoughPrimes ? " | ~"s + Telemetry::significant(_coinsPerDay(average)) + " RIC/d"s : ""s;
	}
	std::vector<std::string> _averageLines() const override;
public:
	NetworkMining(Options&);
	int run() override;
};

NetworkMining::NetworkMining(Options &options) : Mining(options, miner, gpus, running), _pool(options.mode == "Pool"),
	_client(std::dynamic_pointer_cast<NetworkedClient>(client)), _pools(std::dynamic_pointer_cast<Pools>(client)), _idle(std::max<size_t>(1, _top.gpus.size())), _shownTotals(_totals()) {
	_top.found = _pool ? "Shares"s : "Blocks"s;
	_top.status = _top.connection = "CONNECTING"s;
	_top.server = _client->server();
}

int NetworkMining::run() {
	if (_options.apiPort != 0) {
		try {
			_api = std::make_unique<API>(_options, client, _gpus);
			logger.log("The API is active on port "s + std::to_string(_api->port()) + ". "s + (_options.apiNetworks.empty() ? "Only this PC can connect to it."s : "This PC and these networks can connect to it: "s + _options.apiNetworks) + "\n"s);
		}
		catch (const std::exception &e) {logger.log("The API is disabled because "s + e.what() + "\n"s, MessageType::ERROR);}
	}
	_show();
	logger.log("Connecting to "s + _client->server() + "...\n"s);
	_client->connect(); // In Pool mode, the pools connect in the background
	return Mining::run();
}

void NetworkMining::_changeGPUSettings(const std::map<std::string, std::string> &settings) {
	const auto tuning([](const std::map<std::string, std::string> &all) {
		std::vector<std::string> values;
		for (const auto &key : GPUTuning::keys) values.push_back(all.count(key) ? all.at(key) : "Auto"s);
		return values;
	});
	Options options(_options);
	options.gpuSettings = settings;
	_gpus.configure(options);
	if (tuning(settings) != tuning(_options.gpuSettings)) _gpus.tune(options);
	_options = options;
}

std::string NetworkMining::_carryOut(const API::Command &command) {
	using Action = API::Command::Action;
	if (command.action == Action::Pause || command.action == Action::Resume) {
		const bool pause(command.action == Action::Pause);
		const auto &gpus(_top.gpus);
		if (command.gpu && std::none_of(gpus.begin(), gpus.end(), [&](const auto &gpu) {return gpu.number == *command.gpu;})) throw std::runtime_error("The miner does not use GPU "s + std::to_string(*command.gpu));
		for (size_t i(0) ; i < _idle.size() ; i++) {
			if (command.gpu && gpus[i].number != *command.gpu) continue;
			_idle[i] = pause;
			_miner.pauseGPU(i, pause);
			if (i < gpus.size()) _top.gpus[i].paused = pause;
		}
		_show();
		return (command.gpu ? "GPU "s + std::to_string(*command.gpu) : "Mining"s) + (pause ? " paused"s : " resumed"s);
	}
	std::string answer;
	bool restart(true);
	if (command.action == Action::Change) {
		if (_top.gpus.empty()) throw std::runtime_error("The miner does not use a GPU"s);
		const auto previous(_options.gpuSettings);
		auto settings(previous);
		for (const auto &[key, value] : command.settings) settings[key] = value;
		if (std::any_of(command.settings.begin(), command.settings.end(), [](const auto &setting) {return GPUTuning::perGPU(setting.first);})) _gpus.checkTuning(settings);
		_changeGPUSettings(settings);
		restart = std::any_of(command.settings.begin(), command.settings.end(), [](const auto &setting) {return GPUSettings::perGPU(setting.first);});
		if (restart && !_previousGPUSettings) _previousGPUSettings = previous;
		answer = "Settings changed\n"s;
	}
	if (!restart) { // Only the tuning changed
		if (_miner.running()) for (const auto &line : _gpus.applyTuning(_miner)) answer += line + "\n"s;
		return answer;
	}
	_miner.stop(_keepStats); // The next turn starts the miner again
	bool stopped(false);
	for (size_t i(0) ; i < _miner.gpuCount() ; i++) stopped = stopped || _miner.gpuStopped(i);
	if (stopped) { // These GPUs mine again. They need their tuning again, because it was restored when they stopped
		_miner.reviveGPUs();
		try {_gpus.tune(_options);}
		catch (const std::exception &e) {logger.log(e.what() + "\n"s, MessageType::WARNING);}
	}
	return answer + (_allIdle() ? "Mining restarts when you resume it"s : "Mining restarts"s);
}

void NetworkMining::_handleResults() {
	// In Pool mode, each result returns to the pool that sent its job.
	for (const auto &result : _miner.getResults()) _client->handleResult(result);
	if (!_pools) _client->process();
}

// If the miner must start again, _newBlock, _pause or _carryOut stops it. The next turn then starts it.
void NetworkMining::_turn() {
	if (_api) _api->run([this](const API::Command &command) {return _carryOut(command);});
	if (_pools) _pools->step(_miner.running()); // Connections, changes of pools and dev fee periods
	if (_allIdle()) {
		_pause("PAUSED"s);
		return _handleResults(); // The results from the time before the pause
	}
	const std::optional<ClientInfo> info(_client->info());
	if (!info) return _waitForServer();
	if (!_miner.inited()) return _start(*info);
	if (_height != info->height || _source != info->source) _newBlock(*info);
	else if (_miner.availableJobs() == 0) {
		if (const auto job = _client->getJob()) _miner.addJob(*job);
	}
	_handleResults();
	if (_totals() != _shownTotals) { // Shows the answers of the server immediately, not at the next refresh
		_updateResults(*info, _averageShown());
		_show();
	}
	_refresh(*info);
}

void NetworkMining::_waitForServer() { // The client connects again in the background
	if (_connected && !_paused) logger.log(_time() + (_pool ? " No pool answers. Mining is paused. It starts again when a pool answers.\n"s : " No node answers. Mining is paused. It starts again when a node answers.\n"s), MessageType::WARNING);
	_top.connection = _connected ? "DISCONNECTED"s : "CONNECTING"s;
	_top.server = _client->server();
	_pause(_connected ? "RECONNECTING"s : "CONNECTING"s);
}

void NetworkMining::_pause(const std::string &status) {
	if (_paused && _top.status == status) return;
	if (!_paused) _paused = Clock::now();
	_miner.stop(_keepStats);
	_top.status = status;
	_show();
}

// The first start, or another start after the miner was stopped for a new difficulty, share rule, connection or
// pattern. If the averages continue, the miner logs one line instead of the parameters.
void NetworkMining::_start(const ClientInfo &info) {
	const auto since(Clock::now());
	if (_keepStats && std::none_of(info.acceptedPatterns.begin(), info.acceptedPatterns.end(), [this](const auto &accepted) {return Client::accepts(accepted, _pattern);})) {
		_keepStats = false;
		_miner.stop(_keepStats);
	}
	const bool restart(_keepStats), resumed(_top.status == "PAUSED"s);
	_top.connection = _pool ? "AUTHORIZED"s : "CONNECTED"s;
	_top.status = !restart || resumed ? "STARTING"s : _paused ? "RECONNECTING"s : "RETUNING"s;
	_show();

	Core::Configuration configuration(_options.miningConfig);
	configuration.pattern = restart ? _pattern : Client::choosePattern(info.acceptedPatterns, configuration.pattern);
	configuration.initialBits = _raised(info.difficulty);
	// The range for the offsets is a little smaller than the permitted range, so that the offsets still fit if the
	// difficulty decreases.
	configuration.initialTargetBits = info.targetOffsetBits + 32*_options.difficultyOffset - std::ceil(configuration.initialBits*(_options.restartDifficultyFactor - 1.));
	if (!_init(configuration, info, restart)) {
		if (!_previousGPUSettings) return _giveUp();
		logger.log("Mining cannot start with the new GPU settings. The miner uses the previous settings again.\n"s, MessageType::WARNING);
		return _changeGPUSettings(*std::exchange(_previousGPUSettings, std::nullopt)); // The next turn starts the miner
	}
	_previousGPUSettings.reset();
	// This includes the GPUs that the API paused before the first start.
	for (size_t i(0) ; i < _idle.size() ; i++) _miner.pauseGPU(i, _idle[i]);
	const auto job(_client->getJob());
	if (!job) return _miner.stop(_keepStats); // The connection to the server ended during the start
	_startThreads(*job);

	const auto now(Clock::now());
	if (!restart) {
		_blocks = 0;
		_miningStart = now;
		_startStats();
		if (!_hours.started()) { // Only at the first start
			_hours.add(_statsStart.time, _totals());
			_days.add(_statsStart.time, _totals());
		}
	}
	const auto change([](const std::string &before, const std::string &after) {return before == after ? after + " (unchanged)"s : before + " -> "s + after;});
	const std::string changes("difficulty "s + change(Core::doubleToString(_raised(_startDifficulty), 3), Core::doubleToString(_raised(info.difficulty), 3))
		+ ", primorial "s + change(_primorial, _miner.primorialStr()) + ", Fermat "s + change(_lanes, _miner.fermatLanesStr()));
	if (restart) _restarted(info, since, resumed, changes);
	else {
		logger.hr();
		logger.log(_time() + " Started mining at block "s + std::to_string(info.height) + ", difficulty "s + _difficultyStr(info) + "\n"s, MessageType::BOLD);
	}
	if ((_paused && !resumed) || !_connected) {
		if (_connected) _reconnections++;
		_connected = Clock::now();
	}
	_paused.reset();
	_startDifficulty = info.difficulty;
	_primorial = _top.primorial = _miner.primorialStr();
	_lanes = _miner.fermatLanesStr();
	_pattern = configuration.pattern;
	_rule = {info.patternMin, info.primeCountMin};
	_height = info.height;
	_source = info.source;
	_keepStats = true;
	if (!_top.candidatesPerSecond) _top.gpus = _gpus.entries(_miner, _gpus.readings()); // No rates until the first refresh
	_updateResults(info, _averageShown());
	_updateMining(info);
	_show();
	_refreshed = Clock::now();
}

// Logs the line about a retune, a reconnection or the end of a pause. The averages exclude the time without mining.
void NetworkMining::_restarted(const ClientInfo &info, const Clock::time_point since, const bool resumed, const std::string &changes) {
	const std::string seconds(Core::doubleToString(_miner.initTimes().stop + Core::timeSince(since), 1) + " s"s);
	std::string event(" Retuned in "s + seconds);
	if (_paused) {
		const auto downtime(Clock::now() - *_paused);
		for (auto *time : {&_statsStart.time, &_statsLast.time, &_averaged, &_miningStart}) *time += downtime;
		for (auto &snapshot : _recent) snapshot.time += downtime;
		_gpus.shiftStats(downtime);
		_hours.shift(downtime);
		_days.shift(downtime);
		event = (resumed ? " Resumed after "s : " Reconnected after "s) + Core::formattedDuration(std::chrono::duration<double>(downtime).count()) + ", restarted in "s + seconds;
	}
	logger.log(_time() + event + " at block "s + std::to_string(info.height) + ": "s + changes + "\n"s);
}

// Handles a new block, or a change to another pool (for a backup pool or for the dev fee).
void NetworkMining::_newBlock(const ClientInfo &info) {
	// The work for the previous block is no longer valid. If only the pool changes, the miner continues the work. It
	// sends the shares to the pool that supplied the job, because that pool is still connected.
	if (_height != info.height) _miner.invalidateWork();
	if (_source == info.source) {
		_blocks++;
		logger.log(_time() + " Block "s + std::to_string(info.height) + ", average "s + Core::doubleToString(Core::timeSince(_miningStart)/static_cast<double>(_blocks), 1)
			+ " s, difficulty "s + _difficultyStr(info) + "\n"s);
	}
	_height = info.height;
	_source = info.source;
	_updateMining(info);
	_show();

	const double factor(_options.restartDifficultyFactor);
	if (!_miner.hasAcceptedPatterns(info.acceptedPatterns)) {
		logger.log("The server does not accept the pattern now. The miner starts again with a different pattern.\n"s);
		_keepStats = false;
		_miner.stop(_keepStats);
	}
	else if (info.difficulty < _startDifficulty/factor || info.difficulty > _startDifficulty*factor || _rule != std::make_pair(info.patternMin, info.primeCountMin))
		_miner.stop(_keepStats); // The next turn starts the miner for the new difficulty or share rule
	else if (auto job = _client->getJob()) {
		job->clearPreviousJobs = true;
		_miner.addJob(*job);
	}
}

std::vector<uint64_t> NetworkMining::_totals() const {
	const ResultCounts total(_client->totalResultCounts());
	if (_pool) return {total.accepted, total.refused(), total.stale};
	return {total.blocks, total.orphaned, total.stale, total.rejected};
}

Telemetry::ShareRule NetworkMining::_shareRule(const ClientInfo &info) const {
	if (_pool && info.patternMin.size() == _pattern.size()) return {info.patternMin, info.primeCountMin};
	return Telemetry::poolShareRule(_pattern.size());
}

double NetworkMining::_coinsPerDay(const Telemetry::Rates &rates) const {
	const double blockReward(50./static_cast<double>(1 << _height/840000));
	return rates.blocksPerDay*blockReward*(!_pools || _pools->feeApplies() ? 1. - _options.devFee/100. : 1.);
}

std::string NetworkMining::_ratesNote() const {
	if (!_pool) return " | difficulty "s + Core::doubleToString(_top.difficulty, 3);
	return " | "s + std::to_string(_client->shares() - _client->rejectedShares()) + "/"s + std::to_string(_client->shares()) + " shares accepted"s + (_pools->devFeeActive() ? " | dev fee period"s : ""s);
}

std::vector<std::string> NetworkMining::_averageLines() const {
	if (!_pool) return {};
	const ResultCounts total(_client->totalResultCounts());
	std::vector<std::string> lines{"Pool: "s + std::to_string(total.accepted) + " accepted, "s + std::to_string(total.rejected) + " rejected, "s + std::to_string(total.stale) + " stale"s
		+ (total.unanswered > 0 ? ", "s + std::to_string(total.unanswered) + " unanswered"s : ""s) + ", connected "s + Display::duration(_connected ? Core::timeSince(*_connected) : 0.)
		+ ", "s + std::to_string(_reconnections) + (_reconnections == 1 ? " reconnection"s : " reconnections"s)};
	if (_pools->devFee()) lines.push_back(_pools->devFeeSummary());
	return lines;
}

void NetworkMining::_show() {
	_top.uptime = Core::timeSince(programStart);
	_top.connected.reset();
	if (_pool && _connected && !_paused) _top.connected = Core::timeSince(*_connected);
	if (_pools && _pools->devFeeActive()) _top.connected = _pools->devFeeMined(); // The time in this dev fee period
	Mining::_show();
	if (_api) _api->show(_top, _options.gpuSettings);
}

void NetworkMining::_updateMining(const ClientInfo &info) {
	_top.status = _pools && _pools->devFeeActive() ? "DEV FEE"s : "MINING"s;
	_top.server = _client->server();
	_top.height = info.height;
	_top.difficulty = _raised(info.difficulty);
}

void NetworkMining::_updateTop(const ClientInfo &info, const Rates &rates) {
	_top.coinsPerDay = rates.recent.enoughPrimes ? std::optional<double>(_coinsPerDay(rates.recent)) : std::nullopt;
	_updateResults(info, rates.average);
}

void NetworkMining::_updateResults(const ClientInfo &info, const Telemetry::Rates &average) {
	const auto counts(_client->resultCounts());
	for (auto &gpu : _top.gpus) {
		const ResultCounts count(gpu.number < counts.size() ? counts[gpu.number] : ResultCounts());
		gpu.found = _pool ? count.accepted : count.blocks;
		gpu.rejected = count.refused(); // Shows immediately that a GPU has a problem
	}
	_top.blocksFound = _client->totalResultCounts().blocks;

	const auto now(Clock::now());
	const std::vector<uint64_t> totals(_shownTotals = _totals());
	_hours.add(now, totals);
	_days.add(now, totals);
	for (size_t i(0) ; i < _top.shares.size() ; i++) { // The first window is the whole run
		const double window(_pool ? Display::shareWindows[i] : Display::blockWindows[i]);
		const Telemetry::History::Change change(i == 0 ? Telemetry::History::Change{totals, false} : (window > 86400. ? _days : _hours).change(now, totals, window));
		if (_pool) _top.shares[i] = {change.totals[0], change.totals[1], change.totals[2], change.partial};
		else {
			_top.blocks[i] = {change.totals[0], change.totals[1], change.totals[2], change.totals[3], std::nullopt, change.partial};
			if (average.enoughPrimes) _top.blocks[i].expected = average.blocksPerDay*(i == 0 ? average.seconds : std::min(window, _hours.seconds(now)))/86400.;
		}
	}
	if (_pool) _updateShareRatio(info, _client->acceptedByLength());
}

// The accepted shares by length, and the r that results from them. The pools use the same calculation for their share
// rule (7 members, n and n + 2 mandatory, at least 5 primes). Each other member is prime with probability q = 1/r, so
// 5-shares/6-shares = s = 2(1 - q)/q, and r = (s + 2)/2. As on Stelo.xyz, this r is available from 100 6-shares. The
// dashboard shows it next to the r that the miner expects from the prime table.
void NetworkMining::_updateShareRatio(const ClientInfo &info, const std::vector<uint64_t> &sharesByLength) {
	const auto shares([&sharesByLength](const uint32_t length) {return length < sharesByLength.size() ? sharesByLength[length] : 0;});
	_top.shareMinimum = info.primeCountMin;
	_top.sharesByLength.clear();
	for (uint32_t length(info.primeCountMin) ; length <= info.primeCountTarget ; length++) _top.sharesByLength.push_back(shares(length));
	_top.rCheck.reset();
	_top.rCheckSixes.reset();
	if (info.primeCountTarget == 7 && info.primeCountMin == 5 && info.patternMin == std::vector<bool>{true, true, false, false, false, false, false}) {
		const double fives(static_cast<double>(shares(5))), sixes(static_cast<double>(shares(6)));
		_top.rCheckSixes = shares(6);
		if (sixes >= 100.) _top.rCheck = std::make_pair((fives/sixes + 2.)/2., 1./std::sqrt(sixes));
	}
	_top.expectedR = _gpus.expectedRatio(_miner, _top.difficulty);
	_top.tableLimit = _gpus.tableLimits(_miner);
}

// Handles Ctrl+C, a closed window or terminal, and kill on Linux. It runs on its own thread, so that it can wait for
// locks that other threads hold.
static void stop(const int signal) {
	logger.display().end(); // Resets the scroll region. The next lines are plain text
	logger.log("\nSignal "s + std::to_string(signal) + " received. waveMiner stops now.\n"s, MessageType::WARNING);
	gpus.restoreTuning(); // This is first, because Windows permits a closed window 5 s at most
	if (!miner.inited()) { // There is no mining to end, because waveMiner starts or waits for a server or for Enter
		flushConsole();
		std::_Exit(0);
	}
	running = false;
}

#ifdef _WIN32
static BOOL WINAPI consoleEvent(const DWORD event) {
	stop(static_cast<int>(event));
	for (int i(0) ; i < 400 && !ended ; i++) Sleep(10); // When this returns, Windows ends the process of a closed window
	return TRUE;
}

static void catchSignals() {
	if (!SetConsoleCtrlHandler(consoleEvent, TRUE)) logger.log("Windows did not register the handler for Ctrl+C. If you press Ctrl+C, waveMiner stops, but it does not restore the GPU tuning. In this case, run waveMiner --reset-gpu-tuning.\n"s, MessageType::ERROR);
}
#else
static void catchSignals() { // Called before any other thread starts, because new threads inherit the blocked signals
	std::signal(SIGPIPE, SIG_IGN); // A write to a closed connection then returns an error
	sigset_t signals;
	sigemptyset(&signals);
	sigaddset(&signals, SIGINT);
	sigaddset(&signals, SIGTERM);
	struct sigaction closing; // For a closed terminal. Under nohup, the signal is ignored
	if (sigaction(SIGHUP, nullptr, &closing) == 0 && closing.sa_handler != SIG_IGN) sigaddset(&signals, SIGHUP);
	pthread_sigmask(SIG_BLOCK, &signals, nullptr);
	std::thread([signals]() {
		for (int signal ; sigwait(&signals, &signal) == 0 ; ) stop(signal);
	}).detach();
}
#endif

static std::shared_ptr<Client> makeClient(const Options &options) {
	if (options.mode == "Solo") return std::make_shared<SoloClient>(options);
	if (options.mode == "Pool") return std::make_shared<Pools>(options);
	if (options.mode == "Search") return std::make_shared<SearchClient>(options);
	return std::make_shared<BMClient>(options);
}

int main(int argc, char **argv) {
	const std::string command(argc == 2 ? argv[1] : "");
	if (command == "--list-opencl-devices") return listOpenCLDevices();
	if (command == "--reset-gpu-tuning") return resetGPUTuning();
#ifdef _WIN32
	// With normal priority, Windows responds slowly while the CPU mines with all threads.
	SetPriorityClass(GetCurrentProcess(), BELOW_NORMAL_PRIORITY_CLASS);
#endif
	catchSignals();
	logProgram();
	if (command == "help") return showHelp();

	Options options;
	std::string messages;
	if (!readSettings(argc, argv, options, messages)) {
		waitForUser();
		return 2;
	}
	startLog(options, messages);
	if (options.filePrimeTableLimit > 1) return writePrimeTable(options.filePrimeTableLimit);
	if (!logMode(options)) {
		waitForUser();
		return 0;
	}
	try {gpus.select(options);}
	catch (const std::exception &e) {
		logger.log(e.what() + "\n"s, MessageType::ERROR);
		waitForUser();
		return 2;
	}
	client = makeClient(options);
	client->setGPUs(options.miningConfig.openCL); // A result names its GPU, or its worker thread if the CPU mines
	const bool network(options.mode == "Solo" || options.mode == "Pool");
	const int exitCode(network ? NetworkMining(options).run() : OfflineMining(options, miner, gpus, running, client).run());
	logger.display().end();
	gpus.restoreTuning();
	logger.logDebug("At exit: "s + hostUsageStr() + "\n"s);
	ended = true;
	return exitCode;
}
