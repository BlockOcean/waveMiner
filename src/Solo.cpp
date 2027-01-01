// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

#include "Solo.hpp"
#include <future>
#include <random>

using namespace std::chrono_literals;

constexpr auto resendEvery(1s);
// For tests only: WAVEMINER_TEST_SOLO="check retry" replaces these two times, in seconds.
static std::chrono::steady_clock::duration checkEvery(30s), retryAfter(10s);
constexpr auto pollInterval(10ms); // As in rieMiner
constexpr long templateMs(10000), checkMs(5000), submitMs(10000);
const std::string coinbaseTag("/waveMiner" versionShort "/"); // The name and the version

static size_t appendBody(char *data, size_t size, size_t count, void *body) {
	static_cast<std::string*>(body)->append(data, size*count);
	return size*count;
}

static int stopTransfer(void *stop, curl_off_t, curl_off_t, curl_off_t, curl_off_t) {
	return static_cast<const std::atomic<bool>*>(stop)->load() ? 1 : 0; // A value that is not 0 ends the transfer
}

NodeRpc::Answer NodeRpc::call(const std::string &method, const nlohmann::json &params, const long timeoutMs) {
	Answer answer;
	if (_curl == nullptr) {
		answer.failure = "curl did not start"s;
		return answer;
	}
	std::string login(_server.username + ":"s + _server.password);
	if (!_server.cookie.empty()) {
		std::ifstream file(_server.cookie);
		if (!file || !std::getline(file, login)) {
			answer.failure = "waveMiner could not read the cookie file "s + _server.cookie + ". Make sure that the node runs and that the path is correct."s;
			return answer;
		}
	}
	const std::string url("http://"s + _server.host + ":"s + std::to_string(_server.port) + "/"s), request(nlohmann::json{{"jsonrpc", "2.0"}, {"id", 0}, {"method", method}, {"params", params}}.dump());
	std::string body;
	curl_easy_reset(_curl);
	curl_easy_setopt(_curl, CURLOPT_URL, url.c_str());
	curl_easy_setopt(_curl, CURLOPT_POSTFIELDS, request.c_str());
	curl_easy_setopt(_curl, CURLOPT_POSTFIELDSIZE, static_cast<long>(request.size()));
	curl_slist *headers(curl_slist_append(nullptr, "Content-Type: application/json"));
	curl_easy_setopt(_curl, CURLOPT_HTTPHEADER, headers);
	curl_easy_setopt(_curl, CURLOPT_USERPWD, login.c_str());
	curl_easy_setopt(_curl, CURLOPT_TIMEOUT_MS, timeoutMs);
	curl_easy_setopt(_curl, CURLOPT_CONNECTTIMEOUT_MS, std::min(timeoutMs, 5000L));
	curl_easy_setopt(_curl, CURLOPT_NOSIGNAL, 1L);
	curl_easy_setopt(_curl, CURLOPT_TCP_KEEPALIVE, 1L);
	curl_easy_setopt(_curl, CURLOPT_WRITEFUNCTION, appendBody);
	curl_easy_setopt(_curl, CURLOPT_WRITEDATA, &body);
	curl_easy_setopt(_curl, CURLOPT_NOPROGRESS, 0L);
	curl_easy_setopt(_curl, CURLOPT_XFERINFOFUNCTION, stopTransfer);
	curl_easy_setopt(_curl, CURLOPT_XFERINFODATA, &_stop);
	if (!_proxy.empty()) curl_easy_setopt(_curl, CURLOPT_PROXY, _proxy.c_str());
	const CURLcode code(curl_easy_perform(_curl));
	curl_slist_free_all(headers);
	if (code != CURLE_OK) {
		answer.failure = curl_easy_strerror(code);
		return answer;
	}
	long status(0);
	curl_easy_getinfo(_curl, CURLINFO_RESPONSE_CODE, &status);
	if (status == 401 || status == 403) {
		answer.failure = "The node refused the login. Check Username and Password, or Cookie."s;
		return answer;
	}
	try {
		const nlohmann::json reply(nlohmann::json::parse(body));
		answer.result = reply.contains("result") ? reply["result"] : nlohmann::json();
		answer.error = reply.contains("error") ? reply["error"] : nlohmann::json();
		answer.reached = reply.is_object() && (reply.contains("result") || reply.contains("error"));
	}
	catch (...) {}
	if (!answer.reached) answer.failure = "The answer is invalid (HTTP "s + std::to_string(status) + "): "s + body.substr(0, 200);
	return answer;
}

static std::string networkOf(const std::string &chain) {
	return chain == "main" ? "ric"s : chain == "test" ? "tric"s : chain == "regtest" ? "rric"s : ""s;
}

SoloClient::SoloClient(const Options &options) : _options(options),
	_payoutScript(Riecoin::decodeAddress(options.payoutAddress) ? Riecoin::decodeAddress(options.payoutAddress)->script : Riecoin::Bytes()),
	_devFeeScript(Riecoin::decodeAddress(DevFee::address)->script),
	_payoutNetwork(Riecoin::decodeAddress(options.payoutAddress) ? Riecoin::decodeAddress(options.payoutAddress)->network : ""s) {
	if (const char *test = std::getenv("WAVEMINER_TEST_SOLO")) {
		double check(30.), retry(10.);
		std::istringstream(test) >> check >> retry;
		checkEvery = std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(check));
		retryAfter = std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(retry));
	}
	for (const auto &server : options.servers) {
		_nodes.push_back(Node());
		_nodes.back().server = server;
		_nodes.back().rpc = std::make_unique<NodeRpc>(server, options.proxy, _stop);
		_nodes.back().submitRpc = std::make_unique<NodeRpc>(server, options.proxy, _stop);
	}
}

SoloClient::~SoloClient() {
	_stop = true;
	if (_thread.joinable()) _thread.join();
}

void SoloClient::connect() {
	if (_aborted) return;
	if (!_thread.joinable()) {
		_stop = false;
		_thread = std::thread(&SoloClient::_run, this);
	}
	const auto start(Clock::now());
	while (!info().has_value() && Clock::now() - start < 15s && !_aborted) std::this_thread::sleep_for(20ms);
	_connected = info().has_value();
	if (_connected) _session++;
}

void SoloClient::disconnect(const std::string &reason) {
	_stop = true;
	if (_thread.joinable()) _thread.join();
	{
		std::lock_guard<std::mutex> lock(_mutex);
		_template.reset();
	}
	_connected = false;
	logger.log(Core::formattedClockTimeNow() + " Solo mining on "s + _nodes.front().server.str() + " stopped: "s + reason + "\n"s);
}

std::string SoloClient::server() const {
	std::lock_guard<std::mutex> lock(_mutex);
	return _nodes[_template ? _template->node : 0].server.str();
}

std::vector<std::pair<std::string, std::string>> SoloClient::servers() const {
	std::lock_guard<std::mutex> lock(_mutex);
	std::vector<std::pair<std::string, std::string>> servers;
	for (size_t i(0) ; i < _nodes.size() ; i++)
		servers.emplace_back(_nodes[i].server.str(), _template && _template->node == i ? "mining"s : _nodes[i].problem.empty() ? "standby"s : "failed"s);
	return servers;
}

void SoloClient::_failed(Node &node, const std::string &why) {
	if (_stop) return; // The miner stops and interrupted the call
	std::lock_guard<std::mutex> lock(_mutex);
	node.retryAt = Clock::now() + retryAfter;
	if (why == node.problem) return;
	node.problem = why;
	logger.log(Core::formattedClockTimeNow() + " Node "s + node.server.str() + ": "s + why + "\n"s, MessageType::WARNING);
}

bool SoloClient::_check(Node &node) {
	const NodeRpc::Answer chain(node.rpc->call("getblockchaininfo", nlohmann::json::array(), checkMs)), address(node.rpc->call("validateaddress", {_options.payoutAddress}, checkMs));
	if (!chain.reached || !address.reached) {
		_failed(node, "The miner could not verify the payout address. "s + (!chain.reached ? chain.failure : address.failure));
		return false;
	}
	std::string network, script;
	try {
		network = networkOf(chain.result.at("chain").get<std::string>());
		if (address.result.at("isvalid").get<bool>()) script = address.result.at("scriptPubKey").get<std::string>();
	}
	catch (...) {}
	if (network == _payoutNetwork && script == Riecoin::hex(_payoutScript)) {
		std::lock_guard<std::mutex> lock(_mutex);
		node.checked = true;
		return true;
	}
	{
		std::lock_guard<std::mutex> lock(_mutex);
		node.refused = true;
	}
	logger.log(Core::formattedClockTimeNow() + " Node "s + node.server.str() + " is not used, because "s + (network != _payoutNetwork ? "it is on a different network ("s + chain.result.value("chain", "?"s) + ") than the payout address"s
		: "it reads a different payout address ("s + (script.empty() ? "invalid"s : script) + " instead of "s + Riecoin::hex(_payoutScript) + ")"s) + "\n"s, MessageType::ERROR);
	return false;
}

// Requests a template from the node. Returns nothing if the node failed.
std::optional<SoloClient::Template> SoloClient::_fetch(const size_t i, const long timeoutMs) {
	Node &node(_nodes[i]);
	if (!node.checked && !_check(node)) return std::nullopt;
	const NodeRpc::Answer answer(node.rpc->call("getblocktemplate", nlohmann::json::array({{{"rules", _options.rules}}}), timeoutMs));
	if (!answer.reached || !answer.error.is_null()) {
		_failed(node, "The miner received no block template. "s + (answer.reached ? (answer.error.contains("message") ? answer.error["message"].dump() : answer.error.dump()) : answer.failure));
		return std::nullopt;
	}
	Template t;
	t.node = i;
	try {
		const nlohmann::json &r(answer.result);
		t.header.version = r.at("version").get<uint32_t>();
		const std::optional<Riecoin::Hash> previous(Riecoin::hashFromHex(r.at("previousblockhash").get<std::string>()));
		const std::optional<Riecoin::Bytes> bits(Riecoin::fromHex(r.at("bits").get<std::string>()));
		if (!previous || !bits || bits->size() != 4) throw std::invalid_argument("hex");
		t.header.previous = Riecoin::reversed(*previous);
		t.header.time = r.at("curtime").get<uint64_t>();
		t.header.bits = (uint32_t{(*bits)[0]} << 24) | (uint32_t{(*bits)[1]} << 16) | (uint32_t{(*bits)[2]} << 8) | (*bits)[3];
		t.coinbaseValue = r.at("coinbasevalue").get<uint64_t>();
		std::vector<Riecoin::Hash> witnessIds{Riecoin::Hash{}};
		for (const auto &transaction : r.at("transactions")) {
			const std::optional<Riecoin::Hash> id(Riecoin::hashFromHex(transaction.at("txid").get<std::string>())), witnessId(Riecoin::hashFromHex(transaction.at("hash").get<std::string>()));
			const std::string data(transaction.at("data").get<std::string>());
			if (!id || !witnessId || !Riecoin::fromHex(data)) throw std::invalid_argument("transaction");
			t.txIds.push_back(Riecoin::reversed(*id));
			witnessIds.push_back(Riecoin::reversed(*witnessId));
			t.transactionsHex += data;
		}
		t.txCount = t.txIds.size();
		t.witnessCommitment = Riecoin::witnessCommitment(witnessIds);
		if (r.contains("default_witness_commitment") && r["default_witness_commitment"].get<std::string>() != Riecoin::hex(t.witnessCommitment))
			logger.logDebug("Node "s + node.server.str() + ": Its witness commitment "s + r["default_witness_commitment"].get<std::string>() + " is different from that of the miner, "s + Riecoin::hex(t.witnessCommitment) + "\n"s);
		t.info.height = r.at("height").get<uint32_t>();
		t.info.powVersion = r.at("powversion").get<int32_t>();
		t.info.acceptedPatterns = r.at("patterns").get<decltype(t.info.acceptedPatterns)>();
	}
	catch (...) {
		_failed(node, "The block template is invalid: "s + answer.result.dump().substr(0, 300));
		return std::nullopt;
	}
	if (t.info.powVersion != 1 || t.info.acceptedPatterns.empty() || t.info.acceptedPatterns[0].empty()) {
		_failed(node, "The node uses PoW version "s + std::to_string(t.info.powVersion) + " or sends no patterns, but this miner does not support that. This version of waveMiner is probably outdated."s);
		return std::nullopt;
	}
	t.info.primeCountTarget = t.info.acceptedPatterns[0].size();
	t.info.primeCountMin = t.info.primeCountTarget; // Solo mining accepts only whole tuples
	t.info.patternMin = std::vector<bool>(t.info.primeCountTarget, true);
	t.info.difficulty = Riecoin::difficulty(t.header.bits);
	t.info.targetOffsetBits = static_cast<uint32_t>(t.info.difficulty) - 264U;
	std::lock_guard<std::mutex> lock(_mutex);
	node.height = t.info.height;
	node.retryAt = {};
	if (!node.problem.empty()) {
		logger.log(Core::formattedClockTimeNow() + " Node "s + node.server.str() + " answers again\n"s);
		node.problem.clear();
	}
	return t;
}

// Returns the first node that works and is not behind the other nodes.
std::optional<size_t> SoloClient::_best() const {
	std::lock_guard<std::mutex> lock(_mutex);
	const auto now(Clock::now());
	std::optional<uint32_t> highest;
	for (const auto &node : _nodes)
		if (!node.refused && node.height && now >= node.retryAt && (!highest || *node.height > *highest)) highest = node.height;
	for (size_t i(0) ; i < _nodes.size() ; i++)
		if (!_nodes[i].refused && _nodes[i].height && now >= _nodes[i].retryAt && *_nodes[i].height >= *highest) return i;
	return std::nullopt;
}

void SoloClient::_run() {
	auto nextCheck(Clock::now());
	std::optional<size_t> current;
	while (!_stop) {
		if (Clock::now() >= nextCheck) { // Checks the nodes that the miner does not use
			for (size_t i(0) ; i < _nodes.size() && !_stop ; i++) {
				if (!current || i != *current) _fetch(i, checkMs);
			}
			nextCheck = Clock::now() + checkEvery;
		}
		const std::optional<size_t> best(_best());
		if (!best) {
			{
				std::lock_guard<std::mutex> lock(_mutex);
				_template.reset();
			}
			current.reset();
			for (int i(0) ; i < 20 && !_stop ; i++) std::this_thread::sleep_for(50ms);
			nextCheck = Clock::now();
			continue;
		}
		if (best != current) {
			if (current || _nodes.size() > 1) logger.log(Core::formattedClockTimeNow() + " Block templates from node "s + _nodes[*best].server.str() + "\n"s, MessageType::BOLD);
			current = best;
		}
		std::optional<Template> t(_fetch(*current, templateMs));
		if (t) {
			std::lock_guard<std::mutex> lock(_mutex);
			_template = std::move(t);
		}
		else nextCheck = Clock::now(); // The node failed, so the miner checks the other nodes immediately
		std::this_thread::sleep_for(pollInterval);
	}
}

std::optional<ClientInfo> SoloClient::info() const {
	std::lock_guard<std::mutex> lock(_mutex);
	if (!_template) return std::nullopt;
	return _template->info;
}

std::optional<Core::Job> SoloClient::getJob() {
	std::unique_lock<std::mutex> lock(_mutex);
	if (!_template) return std::nullopt;
	const Template t(*_template);
	lock.unlock();
	Job job{newJobId(), t.header, ""s, t.txCount + 1U, t.info.height, t.info.primeCountTarget, DevFee::split(t.coinbaseValue, _options.devFee)};
	Riecoin::Bytes tag(coinbaseTag.begin(), coinbaseTag.end());
	const uint32_t random(std::random_device{}()); // So that two miners do not work on the same block
	for (int i(0) ; i < 4 ; i++) tag.push_back(static_cast<uint8_t>(random >> (8*i)));
	const Riecoin::Coinbase coinbase(Riecoin::coinbase(t.info.height, tag, DevFee::coinbaseOutputs(job.pay, _payoutScript, _devFeeScript), t.witnessCommitment));
	job.transactionsHex = Riecoin::hex(coinbase.transaction) + t.transactionsHex;
	std::vector<Riecoin::Hash> ids{coinbase.id};
	ids.insert(ids.end(), t.txIds.begin(), t.txIds.end());
	job.header.merkleRoot = Riecoin::merkleRoot(ids);
	if (!_jobs.empty() && _jobs.back().height != job.height) _jobs.clear();
	_jobs.push_back(job);
	Core::Job coreJob;
	coreJob.id = job.id;
	coreJob.target = Riecoin::target(job.header, _options.difficultyOffset);
	return coreJob;
}

void SoloClient::_submit(Pending &block) {
	const std::string found(" Block found by "s + finder(block.result) + ": "s + std::to_string(block.result.primeCount) + " of "s + std::to_string(block.job.primeCountTarget)
		+ (block.job.pay.fee > 0U ? ", paying "s + DevFee::coinsStr(block.job.pay.miner) + " RIC to you and "s + DevFee::coinsStr(block.job.pay.fee) + " RIC dev fee"s : ""s));
	std::vector<bool> refused;
	{
		std::lock_guard<std::mutex> lock(_mutex);
		for (const auto &node : _nodes) refused.push_back(node.refused);
	}
	std::vector<std::future<NodeRpc::Answer>> sending;
	for (size_t i(0) ; i < _nodes.size() ; i++) {
		Node &node(_nodes[i]);
		if (refused[i]) {
			sending.push_back(std::async(std::launch::deferred, []() {NodeRpc::Answer a; a.failure = "The miner does not use this node"s; return a;}));
			continue;
		}
		sending.push_back(std::async(std::launch::async, [&node, &block]() {return node.submitRpc->call("submitblock", {block.hex}, submitMs);}));
	}
	std::vector<std::string> accepted, rejected, silent;
	bool inconclusive(false);
	for (size_t i(0) ; i < _nodes.size() ; i++) {
		const NodeRpc::Answer answer(sending[i].get());
		const std::string name(_nodes[i].server.str());
		const std::string result(answer.result.is_string() ? answer.result.get<std::string>() : ""s);
		if (!answer.reached)
			silent.push_back(name + " ("s + answer.failure + ")"s);
		else if (answer.error.is_null() && (answer.result.is_null() || result == "duplicate" || result == "inconclusive" || result == "duplicate-inconclusive")) {
			accepted.push_back(name + (answer.result.is_null() ? ""s : " ("s + result + ")"s));
			inconclusive = inconclusive || result.find("inconclusive") != std::string::npos;
		}
		else
			rejected.push_back(name + " ("s + (answer.error.is_null() ? (result.empty() ? answer.result.dump() : result) : answer.error.dump()) + ")"s);
	}
	const auto list([](const std::vector<std::string> &names) {
		std::string text;
		for (const auto &name : names) text += (text.empty() ? ""s : ", "s) + name;
		return text;
	});
	if (!silent.empty()) logger.logDebug("Block "s + std::to_string(block.job.height) + ": no answer from "s + list(silent) + "\n"s);
	if (!accepted.empty()) {
		{
			std::lock_guard<std::mutex> lock(_counts->mutex);
			_counts->of(block.result).accepted++;
			_counts->of(block.result).blocks++;
		}
		Riecoin::Header header(block.job.header);
		header.offset = Riecoin::offset(block.result.primorialNumber, block.result.primorialFactor, block.result.primorialOffset, _options.difficultyOffset);
		_sentBlocks.push_back({block.job.height, Riecoin::hex(Riecoin::reversed(header.hash())), block.result});
		logger.log(Core::formattedClockTimeNow() + found + ", accepted by "s + (_nodes.size() == 1 ? "the node"s : list(accepted)) + (rejected.empty() ? ""s : ", rejected by "s + list(rejected))
			+ (inconclusive ? ". A different block came first, and this block can become orphaned"s : ""s) + "\n"s, inconclusive || !rejected.empty() ? MessageType::WARNING : MessageType::SUCCESS);
	}
	else if (!rejected.empty()) {
		{
			std::lock_guard<std::mutex> lock(_counts->mutex);
			_counts->of(block.result).rejected++;
		}
		logger.log(Core::formattedClockTimeNow() + found + ", rejected by "s + list(rejected) + "\n"s, MessageType::ERROR);
	}
	else {
		std::optional<uint32_t> height;
		{
			std::lock_guard<std::mutex> lock(_mutex);
			if (_template) height = _template->info.height;
		}
		if (height && *height > block.job.height) { // The chain has passed the height of the block
			{
				std::lock_guard<std::mutex> lock(_counts->mutex);
				_counts->of(block.result).stale++;
			}
			logger.log(Core::formattedClockTimeNow() + found + ", but no node answered before the next block (stale)\n"s, MessageType::ERROR);
		}
		else {
			if (!block.tried) logger.log(Core::formattedClockTimeNow() + found + ", but no node answered. The miner sends it again every second.\n"s, MessageType::ERROR);
			block.tried = true;
			block.lastTry = Clock::now();
			return;
		}
	}
	block.tried = true;
	block.lastTry = {}; // process() removes the block, because hex is empty
	block.hex.clear();
}

void SoloClient::process() {
	std::vector<Core::Result> found;
	{
		std::lock_guard<std::mutex> lock(_foundMutex);
		found.swap(_found);
	}
	for (const auto &result : found) {
		const auto job(std::find_if(_jobs.begin(), _jobs.end(), [&result](const Job &j) {return j.id == result.jobId;}));
		if (job != _jobs.end() && result.primeCount < job->primeCountTarget) continue; // A share for a pool, not a block
		logger.log(Core::formattedClockTimeNow() + " "s + std::to_string(result.primeCount) + "-tuple found by "s + finder(result) + "\n"s, MessageType::BOLD);
		logger.log("Base prime: "s + result.result.get_str() + "\n"s);
		if (job == _jobs.end()) { // The job ended, so the network would orphan the block
			{
				std::lock_guard<std::mutex> lock(_counts->mutex);
				_counts->of(result).stale++;
			}
			logger.log(Core::formattedClockTimeNow() + " Block not sent: "s + finder(result) + " found it too late, after a new block (stale)\n"s, MessageType::WARNING);
			continue;
		}
		Riecoin::Header header(job->header);
		header.offset = Riecoin::offset(result.primorialNumber, result.primorialFactor, result.primorialOffset, _options.difficultyOffset);
		_pending.push_back({result, *job, Riecoin::hex(header.bytes()) + Riecoin::hex(Riecoin::compactSize(job->txCount)) + job->transactionsHex, {}, false});
	}
	for (auto &block : _pending)
		if (!block.tried || Clock::now() - block.lastTry >= resendEvery) _submit(block);
	_pending.erase(std::remove_if(_pending.begin(), _pending.end(), [](const Pending &block) {return block.hex.empty();}), _pending.end());
	_checkSentBlocks();
}

// At each new block, checks the accepted blocks that have another block on top. A block is orphaned if the node reports
// that it is not in its chain (confirmations -1). The checks of a block end when it is 6 deep, or if the node does not
// know its hash.
void SoloClient::_checkSentBlocks() {
	uint32_t height;
	size_t node;
	{
		std::lock_guard<std::mutex> lock(_mutex);
		if (!_template) return;
		height = _template->info.height; // Of the next block. The tip of the chain is one lower
		node = _template->node;
	}
	if (_sentBlocks.empty() || height == _checkedHeight) return;
	_checkedHeight = height;
	for (auto sent(_sentBlocks.begin()) ; sent != _sentBlocks.end() ; ) {
		if (height < sent->height + 2U) { // There is no block on top of it
			sent++;
			continue;
		}
		const NodeRpc::Answer answer(_nodes[node].submitRpc->call("getblockheader", {sent->hash}, checkMs));
		if (!answer.reached) {
			sent++;
			continue;
		}
		if (!answer.error.is_null() || !answer.result.is_object() || !answer.result.contains("confirmations")) {
			logger.logDebug("Block "s + std::to_string(sent->height) + " ("s + sent->hash + ") not checked: "s + answer.error.dump() + "\n"s);
			sent = _sentBlocks.erase(sent);
			continue;
		}
		const int64_t confirmations(answer.result["confirmations"].get<int64_t>());
		if (confirmations < 0) {
			{
				std::lock_guard<std::mutex> lock(_counts->mutex);
				auto &counts(_counts->of(sent->result));
				if (counts.accepted > 0) counts.accepted--;
				if (counts.blocks > 0) counts.blocks--;
				counts.orphaned++;
			}
			logger.log(Core::formattedClockTimeNow() + " Block "s + std::to_string(sent->height) + " found by "s + finder(sent->result) + " is orphaned, because the network uses a different block at this height\n"s, MessageType::WARNING);
			sent = _sentBlocks.erase(sent);
		}
		else if (confirmations >= 6) {
			logger.logDebug("Block "s + std::to_string(sent->height) + " ("s + sent->hash + ") is "s + std::to_string(confirmations) + " blocks deep\n"s);
			sent = _sentBlocks.erase(sent);
		}
		else
			sent++;
	}
}
