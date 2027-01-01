// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

#include "Pools.hpp"
#include "Display.hpp"
#include "Solo.hpp"
#include <random>

using namespace std::chrono_literals;

constexpr auto devReadyLimit(30s), idleRetryAfter(10s); // idleRetryAfter applies while no pool works

Pools::Pools(const Options &options) : _options(options), _failbackAfter(120s), _retryAfter(30s), _refusedRetryAfter(300s), _leaveGrace(10s), _schedule(0., DevFee::cycleSeconds, 0.) {
	// For tests only: WAVEMINER_TEST_POOLS="failback retry refusedRetry leave" replaces these four times, in seconds.
	if (const char *test = std::getenv("WAVEMINER_TEST_POOLS")) {
		double failback(120.), retry(30.), refused(300.), leave(10.);
		std::istringstream(test) >> failback >> retry >> refused >> leave;
		const auto duration([](const double seconds) {return std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(seconds));});
		_failbackAfter = duration(failback);
		_retryAfter = duration(retry);
		_refusedRetryAfter = duration(refused);
		_leaveGrace = duration(leave);
	}
	for (const auto &server : options.servers) {
		if (server.node && !_pools.empty() && !_pools.back().nodes.empty()) { // All nodes are one entry, the last one
			_pools.back().nodes.push_back(server);
			continue;
		}
		_pools.push_back(Pool());
		_pools.back().server = server;
		if (server.node) _pools.back().nodes.push_back(server);
		_pools.back().exempt = server.node || DevFee::exempt(server.host, server.port);
	}
	_lastStep = Clock::now();
	if (options.devFee <= 0. || std::all_of(_pools.begin(), _pools.end(), [](const Pool &pool) {return pool.exempt;})) return;
	_dev.server.host = DevFee::poolHost;
	_dev.server.port = DevFee::poolPort;
	_dev.server.tls = true;
	_dev.server.username = DevFee::poolUsername();
	_dev.server.password = DevFee::poolPassword;
	// For tests only: WAVEMINER_TEST_DEV_FEE="host port cycle first" uses that pool for the dev fee periods, without TLS.
	// A cycle has `cycle` seconds, and the first period starts after `first` seconds of mining for the user. If the
	// host is -, the miner uses the real dev pool.
	double cycle(DevFee::cycleSeconds), first(-1.);
	if (const char *test = std::getenv("WAVEMINER_TEST_DEV_FEE")) {
		std::istringstream iss(test);
		std::string host;
		uint16_t port;
		iss >> host >> port >> cycle >> first;
		if (host != "-") {
			_dev.server.host = host;
			_dev.server.port = port;
			_dev.server.tls = false;
		}
	}
	if (first < 0.) { // A random point in the first gap, so that short runs also pay their part
		std::random_device device;
		first = std::uniform_real_distribution<double>(0., DevFee::Schedule(options.devFee, cycle, 0.).gap())(device);
	}
	_schedule = DevFee::Schedule(options.devFee, cycle, first);
	_devState = DevState::Waiting;
}

Pools::~Pools() {
	for (auto *pool : {&_dev}) if (pool->client) pool->client->abort();
	for (auto &pool : _pools) if (pool.client) pool.client->abort();
	for (auto &pool : _pools) if (pool.connecting.valid()) pool.connecting.wait();
	if (_dev.connecting.valid()) _dev.connecting.wait();
}

void Pools::_connect(Pool &pool) {
	if (!pool.client) {
		if (!pool.nodes.empty()) {
			Options solo(_options);
			solo.servers = pool.nodes;
			pool.client = std::make_shared<SoloClient>(solo);
		}
		else
			pool.client = std::make_shared<StratumClient>(_options, pool.server, &pool == &_dev);
		pool.client->setGPUs(_gpus);
		if (&pool != &_dev) pool.client->shareCounts(_counts); // All pools of the user use the same counts
	}
	pool.connecting = std::async(std::launch::async, [client(pool.client)]() {client->connect();});
	pool.state = State::Connecting;
	pool.since = Clock::now();
	pool.retryNow = false;
}

void Pools::_update(Pool &pool, const Clock::time_point now) {
	if (pool.state == State::Connecting && pool.connecting.wait_for(0s) == std::future_status::ready)
		pool.connecting.get();
	else if (pool.state == State::Up)
		pool.client->process();
	else
		return;
	if (pool.client->info().has_value()) {
		if (pool.state != State::Up) {
			pool.state = State::Up;
			pool.since = now;
			pool.left.reset();
		}
		return;
	}
	pool.state = State::Down;
	pool.since = now;
	pool.retryAt = now + (pool.client->loginRefused() ? _refusedRetryAfter : _retryAfter);
	pool.retryNow = pool.client->redirected(); // The pool sent the miner to another address
}

void Pools::_choose(const Clock::time_point now) {
	const size_t pools(std::count_if(_pools.begin(), _pools.end(), [](const Pool &pool) {return pool.nodes.empty();}));
	const auto name([&](const size_t i) {
		return _pools[i].nodes.empty() ? "pool "s + std::to_string(i + 1) + " of "s + std::to_string(pools) + ", "s + _pools[i].server.str() : "your node "s + _pools[i].server.str() + " (solo mining, because no pool answers)"s;
	});
	if (_active && _pools[*_active].state != State::Up) { // Connects again once, then uses the next pools
		_pools[*_active].retryNow = true;
		if (_pools.size() > 1) logger.log(Core::formattedClockTimeNow() + " The connection ended: "s + name(*_active) + "\n"s, MessageType::WARNING);
		_active.reset();
		_source++;
	}
	for (size_t i(0) ; i < _pools.size() && (!_active || i < *_active) ; i++) { // Selects the first pool that works
		Pool &pool(_pools[i]);
		if (pool.state != State::Up || (_active && now - pool.since < _failbackAfter)) continue;
		if (_pools.size() > 1) logger.log(Core::formattedClockTimeNow() + (_active ? " The miner returns to "s : " The miner uses "s) + name(i) + "\n"s, MessageType::BOLD);
		if (_active) _pools[*_active].left = now;
		_active = i;
		_source++;
		pool.left.reset();
		pool.client->setIdle(_devState == DevState::Mining);
		break;
	}
	for (size_t i(0) ; i < _pools.size() && (!_active || i < *_active) ; i++) { // Connects the pools above the current one
		Pool &pool(_pools[i]);
		if (pool.state == State::Connecting && !_active) break; // Without a pool, one attempt at a time, in order
		if (pool.state == State::Connecting || pool.state == State::Up) continue;
		const bool refused(pool.client && pool.client->loginRefused());
		if (pool.retryNow || now >= pool.retryAt || (!_active && !refused && pool.state == State::Down && now >= pool.since + std::min<Clock::duration>(idleRetryAfter, _retryAfter))) {
			_connect(pool);
			if (!_active) break;
		}
	}
	for (size_t i(0) ; i < _pools.size() ; i++) { // Disconnects the lower pools after their last answers
		Pool &pool(_pools[i]);
		if (pool.state != State::Up || !_active || i <= *_active) continue;
		if (!pool.left) pool.left = now;
		if (now - *pool.left >= _leaveGrace) {
			pool.client->disconnect("The miner does not need this connection, because it uses "s + _pools[*_active].server.str());
			pool.state = State::Idle;
			pool.left.reset();
			pool.retryAt = {};
		}
	}
}

void Pools::_skip(const std::string &why) {
	_skipped++;
	if (_dev.state == State::Up) _dev.client->disconnect("The miner skips this dev fee period"s);
	if (_dev.state != State::Connecting) _dev.state = State::Idle;
	_devState = DevState::Waiting;
	_schedule.next();
	logger.log(Core::formattedClockTimeNow() + " Dev fee: The dev pool "s + _dev.server.str() + " "s + why + ". The miner continues to mine for you. The next dev fee period starts in "s + Display::duration(_schedule.untilNext()) + "\n"s, MessageType::WARNING);
}

void Pools::_devFee(const bool mining, const double seconds, const Clock::time_point now) {
	if (_devState == DevState::Off) return;
	const double elapsed(std::chrono::duration<double>(now - _devSince).count());
	if (_devState != DevState::Mining && mining && _active && !_pools[*_active].exempt) _schedule.mined(seconds);
	if (_devState == DevState::Waiting && _schedule.due()) {
		_connect(_dev);
		_devState = DevState::Connecting;
		_devSince = now;
		logger.logDebug(Core::formattedClockTimeNow() + " Dev fee: The miner connects to "s + _dev.server.str() + "\n"s);
	}
	else if (_devState == DevState::Connecting && _dev.state != State::Connecting) {
		logger.logDebug(Core::formattedClockTimeNow() + " Dev fee: "s + _dev.server.str() + (_dev.state == State::Up ? " is ready after "s : " is not available after "s) + Core::formattedDuration(elapsed) + "\n"s);
		if (_dev.state != State::Up)
			_skip("is not available"s);
		else {
			_devState = DevState::Ready;
			_devSince = now;
		}
	}
	else if (_devState == DevState::Ready && _dev.state != State::Up)
		_skip("closed the connection"s);
	else if (_devState == DevState::Ready && mining && _active) { // The dev fee period starts
		_devState = DevState::Mining;
		_devSince = now;
		_stretches++;
		_source++;
		_pools[*_active].client->setIdle(true);
		logger.log(Core::formattedClockTimeNow() + " Dev fee: The miner mines for the developer on "s + _dev.server.str() + " for "s + Display::duration(_schedule.stretch()) + "\n"s, MessageType::BOLD);
	}
	else if (_devState == DevState::Ready && now - _devSince > devReadyLimit)
		_skip("was ready, but the miner did not mine"s);
	else if (_devState == DevState::Mining && (_dev.state != State::Up || elapsed >= _schedule.stretch())) {
		// The dev fee period ends, and the miner returns to the pool of the user.
		const std::string why(_dev.state != State::Up ? "The connection to the dev pool ended. "s : ""s);
		_devSeconds += elapsed;
		_devState = DevState::Closing;
		_devSince = now;
		_schedule.next();
		_source++;
		if (_active) _pools[*_active].client->setIdle(false);
		logger.log(Core::formattedClockTimeNow() + " Dev fee: "s + why + "The miner returns to your pool after "s + Display::duration(elapsed) + " on the dev pool\n"s, MessageType::BOLD);
	}
	else if (_devState == DevState::Closing && elapsed > DevFee::graceSeconds) {
		if (_dev.state == State::Up) _dev.client->disconnect("The dev fee period is over"s);
		if (_dev.state != State::Connecting) _dev.state = State::Idle;
		_devState = DevState::Waiting;
	}
}

void Pools::step(const bool mining) {
	const auto now(Clock::now());
	const double seconds(std::chrono::duration<double>(now - _lastStep).count());
	_lastStep = now;
	for (auto &pool : _pools) _update(pool, now);
	if (_dev.client) _update(_dev, now);
	_choose(now);
	_devFee(mining, seconds, now);
	const Pool *pool(_source_());
	std::optional<ClientInfo> info(pool != nullptr && pool->state == State::Up ? pool->client->info() : std::nullopt);
	if (info) info->source = _source;
	if (info && pool->nodes.empty()) _poolRule = info;
	else if (info) { // Solo mining also uses the share rule of the pools, for the return to them. Whole tuples are blocks
		if (_poolRule) {
			info->patternMin = _poolRule->patternMin;
			info->primeCountTarget = _poolRule->primeCountTarget;
			info->primeCountMin = _poolRule->primeCountMin;
		}
		else
			poolShareRule(*info);
	}
	std::lock_guard<std::mutex> lock(_infoMutex);
	_info = info;
	_devFeeStatus = {devFeeActive(), _devSeconds + devFeeMined(), _stretches, _skipped};
	_doing.clear();
	for (const auto &p : _pools) {
		_doing.push_back(p.state == State::Up ? (&p == pool ? "mining" : "connected") : p.state == State::Connecting ? "connecting"
			: p.state == State::Idle ? "standby" : p.client->loginRefused() ? "login refused" : "failed");
	}
}

std::vector<std::pair<std::string, std::string>> Pools::servers() const {
	std::lock_guard<std::mutex> lock(_infoMutex);
	std::vector<std::pair<std::string, std::string>> servers;
	for (size_t i(0) ; i < _doing.size() ; i++) servers.emplace_back(_pools[i].server.str(), _doing[i]);
	return servers;
}

Pools::DevFeeStatus Pools::devFeeStatus() const {
	std::lock_guard<std::mutex> lock(_infoMutex);
	return _devFeeStatus;
}

std::optional<ClientInfo> Pools::info() const {
	std::lock_guard<std::mutex> lock(_infoMutex);
	return _info;
}

std::optional<Core::Job> Pools::getJob() {
	Pool *pool(_source_());
	if (pool == nullptr || pool->state != State::Up) return std::nullopt;
	const std::optional<Core::Job> job(pool->client->getJob());
	if (!job) return std::nullopt;
	_issued[job->id] = {pool, pool->client->session()};
	while (_issued.size() > 65536) _issued.erase(_issued.begin()); // Removes the oldest job, because the ids increase
	return job;
}

void Pools::handleResult(const Core::Result &result) {
	const auto issued(_issued.find(result.jobId));
	if (issued == _issued.end()) { // The job is unknown or very old, so the miner does not send the result
		std::lock_guard<std::mutex> lock(_counts->mutex);
		_counts->of(result).stale++;
		return;
	}
	Pool &pool(*issued->second.pool);
	if (pool.state == State::Up && pool.client->session() == issued->second.session)
		pool.client->handleResult(result);
	else
		pool.client->stale(result, "its pool connection ended"s);
}

std::string Pools::server() const {
	const Pool *pool(_source_());
	return pool != nullptr ? pool->server.str() : _pools.front().server.str();
}

// For example: "Dev fee 5% (5 minutes of every 100): 2 periods on the dev pool, 0:10:00 in total, 31 shares accepted
// there, 1 skipped, next period in 1:23:45"
std::string Pools::devFeeSummary() const {
	const double now(_devState == DevState::Mining ? std::chrono::duration<double>(Clock::now() - _devSince).count() : 0.);
	const uint64_t accepted(_dev.client ? _dev.client->totalResultCounts().accepted : 0ULL);
	const std::string percent(DevFee::percentStr(_options.devFee));
	std::string str("Dev fee "s + percent + "% ("s + percent + " minutes of every 100): "s + std::to_string(_stretches) + (_stretches == 1 ? " period"s : " periods"s)
		+ " on the dev pool, "s + Display::duration(_devSeconds + now) + " in total, "s + std::to_string(accepted) + " shares accepted there, "s + std::to_string(_skipped) + " skipped, "s);
	if (_devState == DevState::Mining)
		return str + "period now "s + Display::duration(now) + " of "s + Display::duration(_schedule.stretch());
	if (_devState == DevState::Connecting || _devState == DevState::Ready)
		return str + "next period starts now"s;
	return str + "next period in "s + Display::duration(_schedule.untilNext());
}
