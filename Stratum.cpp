// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT
// Contains parts of rieMiner, (c) 2017-2025 Pttn and contributors (https://riecoin.xyz/rieMiner), MIT license

#include "Stratum.hpp"
#include <random>

constexpr const char *userAgent("waveMiner/" versionShort);
constexpr double firstJobTimeOut(15.), silenceTimeOut(120.); // In seconds

static Connection::Options serverOf(const Server &login, const std::string &proxy) {
	Connection::Options server;
	server.host = login.host;
	server.port = login.port;
	server.tls = login.tls;
	server.verify = login.tlsVerify;
	server.pin = login.tlsPin;
	server.proxy = proxy;
	return server;
}

StratumClient::StratumClient(const Options &options, const Server &login, const bool devFee) : _options(options), _login(login), _devFee(devFee), _server(serverOf(login, options.proxy)) {
	_extraNonce2 = std::random_device()();
}

void StratumClient::stale(const Core::Result &share, const std::string &why) {
	{
		std::lock_guard<std::mutex> lock(_counts->mutex);
		_counts->of(share).stale++;
	}
	_log(Core::formattedClockTimeNow() + " Share not sent: "s + finder(share) + ", "s + std::to_string(share.primeCount) + " primes (stale: "s + why + ")\n"s, MessageType::WARNING);
}

void StratumClient::_log(const std::string &message, const MessageType &type) const {
	if (_devFee) _logDebug(message);
	else logger.log(message, type);
}
void StratumClient::_logPlain(const std::string &message, const MessageType &type) const {
	if (_devFee) _logDebug(message);
	else logger.logPlain(message, type);
}
void StratumClient::_logDebug(const std::string &message) const {
	if (!_devFee) {
		logger.logDebug(message);
		return;
	}
	_devFeeLine += message; // Adds the label only to complete lines
	if (_devFeeLine.empty() || _devFeeLine.back() != '\n') return;
	logger.logDebug("Dev pool: "s + _devFeeLine);
	_devFeeLine.clear();
}

bool StratumClient::_send(const nlohmann::json &message) {
	const std::string line(message.dump());
	if (message.value("method", ""s) == "mining.authorize") { // The debug file must not contain the password
		nlohmann::json shown(message);
		if (shown["params"].size() > 1) shown["params"][1] = "<"s + std::to_string(_login.password.size()) + " characters>"s;
		_logDebug("Sending: "s + shown.dump() + "\n"s);
	}
	else
		_logDebug("Sending: "s + line + "\n"s);
	if (_connection && _connection->send(line)) return true;
	_end(_connection ? _connection->error() : "The miner is not connected"s);
	return false;
}

void StratumClient::_end(const std::string &reason, const MessageType &type) {
	if (_connection) _connection->close();
	_state = State::Closed;
	_connected = false;
	_endReason = reason;
	{
		std::lock_guard<std::mutex> lock(_jobMutex);
		_template.reset();
	}
	_log(Core::formattedClockTimeNow() + " "s + server() + ": "s + reason + "\n"s, type);
	_endSession();
}

void StratumClient::_endSession() {
	_jobs.clear();
	if (!_submissions.empty()) {
		{
			std::lock_guard<std::mutex> lock(_counts->mutex);
			for (const auto &submission : _submissions) _counts->of(submission.second.share).unanswered++;
		}
		_log(Core::formattedClockTimeNow() + " "s + std::to_string(_submissions.size()) + (_submissions.size() == 1 ? " share"s : " shares"s) + " received no answer before the connection ended\n"s, MessageType::WARNING);
		_submissions.clear();
	}
	std::vector<Core::Result> found;
	{
		std::lock_guard<std::mutex> lock(_sharesMutex);
		found.swap(_found);
	}
	if (!found.empty()) {
		{
			std::lock_guard<std::mutex> lock(_counts->mutex);
			for (const auto &share : found) _counts->of(share).stale++;
		}
		_log(Core::formattedClockTimeNow() + " "s + std::to_string(found.size()) + (found.size() == 1 ? " share was"s : " shares were"s) + " not sent, because the connection ended (stale)\n"s, MessageType::WARNING);
	}
}

void StratumClient::connect() {
	if (_connected) return;
	_endSession();
	if (!resultCounts().empty()) _logDebug("Shares so far: "s + resultCountsStr() + "\n"s);
	_state = State::Closed;
	_loginRefused = false;
	_redirected = false;
	_connection = std::make_unique<Connection>(_server);
	if (!_connection->open()) {
		std::string reason("The miner could not connect: "s + _connection->error());
		if (_server.tls && _connection->error().rfind("certificate refused", 0) == 0) {
			const std::string pin(_connection->probePin());
			if (!pin.empty()) reason += ". Ask the operator of the pool to confirm the key below. Then add this line below the Host line of the pool: TLSPin = "s + pin;
		}
		_server = serverOf(_login, _options.proxy); // Returns to the configured server after a redirection
		_end(reason, MessageType::ERROR);
		return;
	}
	_log(Core::formattedClockTimeNow() + " Connected to "s + server() + " ("s + _connection->address() + (_server.tls ? (_server.pin.empty() ? (_server.verify ? ", TLS, certificate verified"s : ", TLS, certificate NOT checked"s) : ", TLS, pinned key"s) : ", no TLS"s) + ")\n"s,
	     _server.tls && _server.verify ? MessageType::NORMAL : MessageType::WARNING);
	_lastMessage = std::chrono::steady_clock::now();
	_subscribeId = _nextRequestId++;
	_state = State::Subscribing;
	if (!_send({{"id", _subscribeId}, {"method", "mining.subscribe"}, {"params", {userAgent}}})) return;
	const auto start(std::chrono::steady_clock::now());
	while (_state != State::Closed) {
		process();
		if (_state == State::Ready && info().has_value()) {
			_connected = true;
			_session++;
			return;
		}
		if (_abort) {
			_end("The miner stops and does not wait for this pool"s);
			return;
		}
		if (Core::timeSince(start) > firstJobTimeOut) {
			_end("The pool sent no job in the first "s + Core::doubleToString(firstJobTimeOut, 0) + " s after the connection"s, MessageType::ERROR);
			return;
		}
		std::this_thread::sleep_for(std::chrono::milliseconds(20));
	}
}

void StratumClient::process() {
	if (_state == State::Closed || !_connection) return;
	_sendShares();
	if (_state == State::Closed) return;
	std::vector<std::string> lines;
	const Connection::Status status(_connection->receive(lines));
	for (const auto &line : lines) {
		_lastMessage = std::chrono::steady_clock::now();
		_logDebug("Received: "s + line + "\n"s);
		_message(line);
		if (_state == State::Closed) return;
	}
	// Some pools do not answer an incorrect login. They only close the connection.
	if (status == Connection::Status::Closed && _state == State::LoggingIn) {
		_loginRefused = true;
		_end("The pool closed the connection at the login as "s + _login.username + ". Check Username and Password. Some pools need only the address, without .worker."s, MessageType::ERROR);
	}
	else if (status == Connection::Status::Closed)
		_end("The pool closed the connection"s);
	else if (status == Connection::Status::Failed)
		_end(_connection->error(), MessageType::ERROR);
	else if (!_idle && Core::timeSince(_lastMessage) > silenceTimeOut)
		_end("The pool sent no data for "s + Core::doubleToString(silenceTimeOut, 0) + " s, and the miner ends this connection"s);
}

void StratumClient::_message(const std::string &line) {
	nlohmann::json message;
	try {
		message = nlohmann::json::parse(line);
	}
	catch (...) {
		_end("The pool sent invalid JSON: "s + line.substr(0, 200), MessageType::ERROR);
		return;
	}
	if (!message.is_object()) {
		_end("The pool sent an invalid message: "s + line.substr(0, 200), MessageType::ERROR);
		return;
	}
	if (message.contains("method") && message["method"].is_string())
		_request(message["method"], message.contains("params") ? message["params"] : nlohmann::json::array(), message.contains("id") ? message["id"] : nlohmann::json());
	else
		_reply(message);
}

void StratumClient::_request(const std::string &method, const nlohmann::json &params, const nlohmann::json &id) {
	if (method == "mining.notify")
		_notify(params);
	else if (method == "client.show_message") {
		if (params.is_array() && !params.empty() && params[0].is_string())
			_log("Message from the pool: \""s + params[0].get<std::string>() + "\"\n"s, MessageType::BOLD);
	}
	else if (method == "client.reconnect")
		_reconnect(params);
	else if (method == "client.get_version") {
		if (!id.is_null()) _send({{"id", id}, {"result", userAgent}, {"error", nullptr}});
	}
	else
		_logDebug("The miner ignores this method from the pool: "s + method + "\n"s);
}

// Reads a job of the pool. The parameters of mining.notify on Riecoin pools are [job id, previous block hash (the bytes
// of each 4-byte word reversed), coinbase 1, coinbase 2, merkle branches, version, nBits, nTime, clean jobs, PoW
// version, accepted patterns].
void StratumClient::_notify(const nlohmann::json &params) {
	const auto text([&params](const size_t i) {return params.is_array() && params.size() > i && params[i].is_string() ? params[i].get<std::string>() : ""s;});
	const auto hexNumber([&text](const size_t i, const size_t maxDigits) -> std::optional<uint64_t> {
		const std::string digits(text(i));
		if (digits.empty() || digits.size() > maxDigits || !std::all_of(digits.begin(), digits.end(), [](unsigned char c) {return std::isxdigit(c);})) return std::nullopt;
		return std::stoull(digits, nullptr, 16);
	});
	Template t;
	t.id = text(0);
	const std::optional<Riecoin::Hash> previous(Riecoin::hashFromHex(text(1)));
	const std::optional<Riecoin::Bytes> coinbase1(Riecoin::fromHex(text(2))), coinbase2(Riecoin::fromHex(text(3)));
	const std::optional<uint64_t> version(hexNumber(5, 8)), bits(hexNumber(6, 8)), time(hexNumber(7, 16));
	bool valid(!t.id.empty() && previous && coinbase1 && coinbase2 && version && bits && time && params.size() >= 11 && params[4].is_array() && params[9].is_number_integer() && params[10].is_array());
	if (valid) {
		for (const auto &branch : params[4]) {
			const std::optional<Riecoin::Hash> hash(branch.is_string() ? Riecoin::hashFromHex(branch.get<std::string>()) : std::nullopt);
			if (!hash) valid = false;
			else t.branches.push_back(*hash);
		}
		for (const auto &pattern : params[10]) {
			if (!pattern.is_array() || pattern.empty() || !std::all_of(pattern.begin(), pattern.end(), [](const nlohmann::json &gap) {return gap.is_number_unsigned();})) valid = false;
			else t.info.acceptedPatterns.push_back(pattern.get<std::vector<uint64_t>>());
		}
	}
	// The height is the first push in the input script of the coinbase (BIP 34). It follows the version, the input
	// count, the previous output and the script size.
	std::optional<uint32_t> height;
	if (valid && coinbase1->size() >= 43) {
		const uint8_t push((*coinbase1)[42]);
		if (push >= 0x51 && push <= 0x60) height = push - 0x50U;
		else if (push >= 1 && push <= 4 && coinbase1->size() >= 43U + push) {
			height = 0;
			for (uint8_t i(0) ; i < push ; i++) *height |= static_cast<uint32_t>((*coinbase1)[43 + i]) << (8*i);
		}
	}
	if (!valid || !height || t.info.acceptedPatterns.empty()) {
		_end("The pool sent an invalid job (mining.notify "s + params.dump().substr(0, 300) + ")"s, MessageType::ERROR);
		return;
	}
	t.info.powVersion = params[9].get<int32_t>();
	if (t.info.powVersion != 1) {
		_end("The pool uses PoW version "s + std::to_string(t.info.powVersion) + ", but this miner does not support it. This version of waveMiner is probably outdated."s, MessageType::ERROR);
		return;
	}
	t.header.previous = *previous;
	for (size_t i(0) ; i < t.header.previous.size() ; i += 4) std::reverse(t.header.previous.begin() + i, t.header.previous.begin() + i + 4);
	t.header.version = static_cast<uint32_t>(*version);
	t.header.bits = static_cast<uint32_t>(*bits);
	t.header.time = *time;
	t.coinbase1 = *coinbase1;
	t.coinbase2 = *coinbase2;
	t.info.height = *height;
	poolShareRule(t.info);
	t.info.difficulty = Riecoin::difficulty(t.header.bits);
	t.info.targetOffsetBits = static_cast<uint32_t>(t.info.difficulty) - 264U;
	std::lock_guard<std::mutex> lock(_jobMutex);
	_template = t;
}

// Reads client.reconnect [host, port, wait]. The miner ignores the wait. It accepts only a server of the same domain,
// and it uses the same TLS settings.
void StratumClient::_reconnect(const nlohmann::json &params) {
	std::string host(_server.host);
	uint16_t port(_server.port);
	try {
		if (params.is_array() && params.size() > 0 && params[0].is_string() && !params[0].get<std::string>().empty()) host = params[0].get<std::string>();
		if (params.is_array() && params.size() > 1) {
			const uint64_t number(params[1].is_string() ? std::stoull(params[1].get<std::string>()) : params[1].get<uint64_t>());
			if (number == 0 || number > 65535) throw std::out_of_range("port");
			port = static_cast<uint16_t>(number);
		}
	}
	catch (...) {
		_log("The miner ignores an invalid client.reconnect from the pool: "s + params.dump() + "\n"s, MessageType::WARNING);
		return;
	}
	const auto domain([](std::string name) { // Returns the last two labels of a name, or an unchanged address
		std::transform(name.begin(), name.end(), name.begin(), [](unsigned char c) {return std::tolower(c);});
		while (!name.empty() && name.back() == '.') name.pop_back();
		if (name.find_first_not_of("0123456789.") == std::string::npos || name.find(':') != std::string::npos) return name;
		const size_t last(name.rfind('.'));
		const size_t before(last == std::string::npos || last == 0 ? std::string::npos : name.rfind('.', last - 1));
		return before == std::string::npos ? name : name.substr(before + 1);
	});
	if (domain(host) != domain(_server.host)) {
		_log("The pool asked the miner to connect to "s + host + ":"s + std::to_string(port) + ". The miner ignores this, because it is a different domain.\n"s, MessageType::WARNING);
		return;
	}
	_server.host = host;
	_server.port = port;
	_end("The pool asked the miner to connect to "s + server(), MessageType::NORMAL);
	_redirected = true;
}

void StratumClient::_reply(const nlohmann::json &message) {
	const std::optional<uint64_t> id(message.contains("id") && message["id"].is_number_unsigned() ? std::optional<uint64_t>(message["id"].get<uint64_t>()) : std::nullopt);
	if (_state == State::Subscribing && id == _subscribeId) { // [subscriptions, extra nonce 1, extra nonce 2 size]
		const nlohmann::json result(message.contains("result") ? message["result"] : nlohmann::json());
		const std::optional<Riecoin::Bytes> extraNonce1(result.is_array() && result.size() >= 3 && result[1].is_string() ? Riecoin::fromHex(result[1].get<std::string>()) : std::nullopt);
		if (!extraNonce1 || !result[2].is_number_unsigned() || result[2].get<uint64_t>() < 1 || result[2].get<uint64_t>() > 16) {
			_end("The pool sent an invalid answer to mining.subscribe: "s + message.dump().substr(0, 300), MessageType::ERROR);
			return;
		}
		_extraNonce1 = *extraNonce1;
		_extraNonce2Size = result[2].get<size_t>();
		_logDebug("Subscribed: extra nonce 1 "s + Riecoin::hex(_extraNonce1) + ", extra nonce 2 of "s + std::to_string(_extraNonce2Size) + " bytes\n"s);
		_loginId = _nextRequestId++;
		_state = State::LoggingIn;
		_send({{"id", _loginId}, {"method", "mining.authorize"}, {"params", {_login.username, _login.password}}});
	}
	else if (_state == State::LoggingIn && id == _loginId) {
		if (message.contains("result") && message["result"] == true) {
			_state = State::Ready;
			_log(Core::formattedClockTimeNow() + " Logged in to "s + server() + " as "s + _login.username + "\n"s, MessageType::SUCCESS);
		}
		else {
			_loginRefused = true;
			_end("The pool refused the login as "s + _login.username + " ("s + shareReply(message).reason + "). Check Username and Password."s, MessageType::ERROR);
		}
	}
	else {
		// The answer to a share. Some pools answer with a different id, but in order. An unknown id therefore means the
		// oldest share that waits.
		auto submission(id ? _submissions.find(*id) : _submissions.end());
		if (submission == _submissions.end() && !_submissions.empty()) {
			_logDebug("The answer has an unknown id. The miner uses it for the oldest share that has no answer ("s + std::to_string(_submissions.begin()->first) + ")\n"s);
			submission = _submissions.begin();
		}
		if (submission == _submissions.end()) {
			_logDebug("The miner ignores an answer without a request\n"s);
			return;
		}
		_shareReply(submission->second, message);
		_submissions.erase(submission);
	}
}

// Shows and counts the answer of the pool to a share, for the GPU that found it.
void StratumClient::_shareReply(const Submission &submission, const nlohmann::json &reply) {
	const ShareReply answer(shareReply(reply));
	const auto &share(submission.share);
	const bool block(share.primeCount >= submission.primeCountTarget);
	const std::string tuple(std::to_string(share.primeCount) + " of "s + std::to_string(submission.primeCountTarget));
	{
		std::lock_guard<std::mutex> lock(_counts->mutex);
		auto &counts(_counts->of(share));
		if (answer.accepted) {
			counts.accepted++;
			if (block) counts.blocks++;
			if (_counts->acceptedByLength.size() <= share.primeCount) _counts->acceptedByLength.resize(share.primeCount + 1U);
			_counts->acceptedByLength[share.primeCount]++;
		}
		else {
			counts.rejected++;
			_counts->failed++;
			if (answer.stale) {
				counts.rejectedStale++;
				counts.stale++;
			}
		}
	}
	if (block && _devFee)
		logger.log(Core::formattedClockTimeNow() + " Dev pool: Block found by "s + finder(share) + ": "s + tuple + (answer.accepted ? ", accepted by the dev pool\n"s : ", "s + answer.refusal("the dev pool"s) + "\n"s),
		           answer.accepted ? MessageType::SUCCESS : MessageType::WARNING);
	else if (block)
		_log(Core::formattedClockTimeNow() + " Block found by "s + finder(share) + ": "s + tuple + (answer.accepted ? ", accepted by the pool\n"s : ", "s + answer.refusal() + "\n"s),
		     answer.accepted ? MessageType::SUCCESS : MessageType::WARNING);
	else if (answer.accepted) { // Highlights a share one prime short of a block. The dashboard counts all by length
		const std::string line(Core::formattedClockTimeNow() + " Share accepted: "s + finder(share) + ", "s + tuple + "\n"s);
		if (share.primeCount + 1U >= submission.primeCountTarget)
			_log(line, MessageType::HIGHLIGHT);
		else
			_logPlain(line, MessageType::DIM);
	}
	else
		_log(Core::formattedClockTimeNow() + (answer.stale ? " Share stale: "s : " Share invalid: "s) + finder(share) + ", "s + tuple + (answer.stale ? " ("s : " (rejected by the pool: "s) + answer.reason + ")\n"s, answer.stale ? MessageType::WARNING : MessageType::ERROR);
}

// Sends each share for its job. A share is stale if its job ended because of a new block or a new connection.
void StratumClient::_sendShares() {
	std::vector<Core::Result> found;
	{
		std::lock_guard<std::mutex> lock(_sharesMutex);
		found.swap(_found);
	}
	for (const auto &share : found) {
		const auto job(std::find_if(_jobs.begin(), _jobs.end(), [&share](const Job &j) {return j.id == share.jobId;}));
		if (job == _jobs.end() || _state != State::Ready) {
			stale(share, "its job ended"s);
			continue;
		}
		if (share.primeCount < job->primeCountMin) { // The pool refuses shares below its minimum
			_logDebug("The miner did not send a share with "s + std::to_string(share.primeCount) + " primes, because the pool needs "s + std::to_string(job->primeCountMin) + "\n"s);
			continue;
		}
		{
			std::lock_guard<std::mutex> lock(_counts->mutex);
			_counts->sent++;
		}
		_logDebug(Core::formattedClockTimeNow() + " "s + std::to_string(share.primeCount) + "-share found by "s + finder(share) + "\n"s);
		char time[17];
		std::snprintf(time, sizeof(time), "%016llx", static_cast<unsigned long long>(job->header.time));
		const uint64_t id(_nextRequestId++);
		const std::array<uint8_t, 32> offset(Riecoin::offset(share.primorialNumber, share.primorialFactor, share.primorialOffset, _options.difficultyOffset));
		_submissions[id] = {share, job->primeCountTarget};
		if (!_send({{"id", id}, {"method", "mining.submit"}, {"params", {_login.username, job->poolId, Riecoin::hex(job->extraNonce2), time, Riecoin::hex(Riecoin::reversed(offset))}}}))
			return; // _end counted this share as unanswered
	}
}

std::optional<Core::Job> StratumClient::getJob() {
	std::unique_lock<std::mutex> lock(_jobMutex);
	if (!_template.has_value()) return std::nullopt;
	const Template t(*_template);
	lock.unlock();
	Job job{newJobId(), t.id, t.header, {}, t.info.height, t.info.primeCountTarget, t.info.primeCountMin};
	for (size_t i(0) ; i < _extraNonce2Size ; i++) job.extraNonce2.push_back(static_cast<uint8_t>((_extraNonce2 >> (8*(i % 8))) & 255));
	_extraNonce2++;
	Riecoin::Bytes coinbase(t.coinbase1);
	coinbase.insert(coinbase.end(), _extraNonce1.begin(), _extraNonce1.end());
	coinbase.insert(coinbase.end(), job.extraNonce2.begin(), job.extraNonce2.end());
	coinbase.insert(coinbase.end(), t.coinbase2.begin(), t.coinbase2.end());
	job.header.merkleRoot = Riecoin::merkleRoot(Riecoin::sha256d(coinbase), t.branches);
	// After a new block, the shares for the previous jobs are stale.
	if (!_jobs.empty() && _jobs.back().height != job.height) _jobs.clear();
	_jobs.push_back(job);
	return Core::Job{false, job.id, Riecoin::target(job.header, _options.difficultyOffset)};
}

std::optional<ClientInfo> StratumClient::info() const {
	std::lock_guard<std::mutex> lock(_jobMutex);
	if (!_template.has_value() || _state != State::Ready) return std::nullopt;
	return _template->info;
}
