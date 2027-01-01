// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT
// Contains parts of rieMiner, (c) 2017-2025 Pttn and contributors (https://riecoin.xyz/rieMiner), MIT license

// The interface between the miner and the source of its work, which also receives the results. The clients of pools and
// nodes (Stratum.hpp, Solo.hpp, Pools.hpp) and of the offline modes (Benchmark.hpp) implement it. This file also
// contains the parts that they have in common.
#ifndef HEADER_Client_hpp
#define HEADER_Client_hpp

#include <algorithm>
#include <atomic>
#include <cctype>
#include <curl/curl.h> // For Solo.hpp
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <optional>
#include <random>
#include <string>
#include <vector>
#include "Riecoin.hpp"
#include "Core.hpp"
#include "main.hpp"

// The data that the miner needs for a block. patternMin and primeCountMin apply to the shares of a pool. A tuple with
// primeCountTarget primes is a block. The miner can use the last targetOffsetBits bits for offsets.
struct ClientInfo {
	uint32_t height{0}; // Changes with each block
	int32_t powVersion{1};
	std::vector<std::vector<uint64_t>> acceptedPatterns; // For each pattern, the gaps between its members, from 0
	std::vector<bool> patternMin; // The members that must be prime
	uint32_t primeCountTarget{0}, primeCountMin{0};
	double difficulty{0.};
	uint32_t targetOffsetBits{0};
	uint64_t source{0}; // Changes when the miner changes to another pool
};

// The share rule of the pools. n and n + 2 must be prime. The number of primes must be (members - 2) or more, and at
// least 4.
inline void poolShareRule(ClientInfo &info) {
	const size_t members(info.acceptedPatterns.empty() ? 0U : info.acceptedPatterns[0].size());
	info.patternMin = std::vector<bool>(members, false);
	for (size_t i(0) ; i < std::min<size_t>(2, members) ; i++) info.patternMin[i] = true;
	info.primeCountTarget = members;
	info.primeCountMin = std::max(static_cast<int>(members) - 2, 4);
}

// The answers of the pool or the node to the results of a GPU (or a worker thread).
// - rejected: refused by the pool or the node for any reason. rejectedStale counts those that the pool called stale.
// - stale: rejected as stale, not sent because the job had ended, or (solo) not answered before the next block.
// - unanswered: sent, but the connection ended before the answer.
// - blocks: accepted, and every member is prime (the tuple of the network).
// - orphaned: accepted by the node, but replaced later in the chain. `accepted` and `blocks` do not include these
//   blocks.
struct ResultCounts {
	uint64_t accepted{0}, rejected{0}, rejectedStale{0}, stale{0}, unanswered{0}, blocks{0}, orphaned{0};
	// The rejected results that were not stale. This is the red number of a GPU, and "Rejected" in the totals.
	uint64_t refused() const {return rejected - rejectedStale;}
	void add(const ResultCounts &other) {
		accepted += other.accepted;
		orphaned += other.orphaned;
		rejected += other.rejected;
		rejectedStale += other.rejectedStale;
		stale += other.stale;
		unanswered += other.unanswered;
		blocks += other.blocks;
	}
};

// The reply of a Stratum pool to a share. If the pool refused the share, it contains the reason (the message of the
// error, or else its text). It also shows whether the pool called the share stale (code 21, "Job not found", or a stale
// or old job).
struct ShareReply {
	bool accepted{false}, stale{false};
	std::string reason;
	// A refused share is either stale (correct, but its job had ended) or invalid (which can be a sign of a faulty
	// GPU).
	std::string refusal(const std::string &pool = "the pool"s) const {return stale ? "stale ("s + reason + ")"s : "invalid (rejected by "s + pool + ": "s + reason + ")"s;}
};
inline ShareReply shareReply(const nlohmann::json &reply) {
	ShareReply r;
	const nlohmann::json result(reply.contains("result") ? reply["result"] : nlohmann::json()), error(reply.contains("error") ? reply["error"] : nlohmann::json());
	r.accepted = result.is_boolean() && result.get<bool>();
	if (r.accepted) return r;
	int64_t code(0);
	if (error.is_array()) {
		if (error.size() > 0 && error[0].is_number_integer()) code = error[0].get<int64_t>();
		r.reason = error.size() > 1 && error[1].is_string() ? error[1].get<std::string>() : error.dump();
	}
	else if (error.is_object()) {
		if (error.contains("code") && error["code"].is_number_integer()) code = error["code"].get<int64_t>();
		r.reason = error.contains("message") && error["message"].is_string() ? error["message"].get<std::string>() : error.dump();
	}
	else if (error.is_string())
		r.reason = error.get<std::string>();
	else if (!error.is_null())
		r.reason = error.dump();
	else
		r.reason = "no reason given"s;
	std::string lower(r.reason);
	std::transform(lower.begin(), lower.end(), lower.begin(), [](unsigned char c) {return std::tolower(c);});
	r.stale = code == 21 || lower.find("stale") != std::string::npos || lower.find("job not found") != std::string::npos || lower.find("old job") != std::string::npos;
	return r;
}

// The answers to the results, per GPU (or worker thread). All pools of the user use the same counts, also after a new
// connection or a change to another pool.
struct Counts {
	mutable std::mutex mutex;
	std::vector<ResultCounts> perThread;
	std::vector<uint64_t> acceptedByLength; // [k]: accepted shares with k primes
	uint64_t sent{0}, failed{0}; // The shares sent, and those that the pool rejected
	ResultCounts &of(const Core::Result &result) { // The caller must hold the mutex
		if (perThread.size() <= result.threadId) perThread.resize(result.threadId + 1U);
		return perThread[result.threadId];
	}
};

// The main loop calls process() at each turn, getJob() when the miner needs work, and handleResult() for each result.
class Client {
protected:
	mutable std::mutex _jobMutex; // Protects the job, because a pool connects on a background thread
	bool _gpus{false}; // True if the threadId of a result is its GPU, false if it is its worker thread
	std::shared_ptr<Counts> _counts{std::make_shared<Counts>()}; // Also used after a new connection
public:
	virtual ~Client() {}
	virtual void process() {}
	virtual std::optional<ClientInfo> info() const = 0; // Empty if there is no server to mine for
	virtual std::optional<Core::Job> getJob() = 0; // Empty if the connection to the server ended
	virtual void handleResult(const Core::Result&) {}
	void setGPUs(const bool gpus) {_gpus = gpus;}
	void shareCounts(const std::shared_ptr<Counts> &counts) {_counts = counts;}
	std::string finder(const Core::Result &result) const {return (_gpus ? "GPU "s : "worker thread "s) + std::to_string(result.threadId);}
	std::vector<ResultCounts> resultCounts() const { // Per GPU (or worker thread)
		std::lock_guard<std::mutex> lock(_counts->mutex);
		return _counts->perThread;
	}
	std::vector<uint64_t> acceptedByLength() const {
		std::lock_guard<std::mutex> lock(_counts->mutex);
		return _counts->acceptedByLength;
	}
	uint64_t shares() const { // Sent
		std::lock_guard<std::mutex> lock(_counts->mutex);
		return _counts->sent;
	}
	uint64_t rejectedShares() const {
		std::lock_guard<std::mutex> lock(_counts->mutex);
		return _counts->failed;
	}
	ResultCounts totalResultCounts() const {
		ResultCounts total;
		for (const auto &counts : resultCounts()) total.add(counts);
		return total;
	}
	// "GPU 0: 12 accepted, 1 rejected (1 stale), 0 unanswered, 0 blocks | GPU 1: ...", for the debug file.
	std::string resultCountsStr() const {
		std::string str;
		const auto counts(resultCounts());
		for (size_t i(0) ; i < counts.size() ; i++) {
			const auto &c(counts[i]);
			str += (i ? " | "s : ""s) + (_gpus ? "GPU "s : "worker thread "s) + std::to_string(i) + ": "s + std::to_string(c.accepted) + " accepted, "s + std::to_string(c.rejected) + " rejected ("s
				+ std::to_string(c.stale) + " stale), "s + std::to_string(c.unanswered) + " unanswered, "s + std::to_string(c.blocks) + " blocks"s;
		}
		return str;
	}
	// Returns true if the pattern starts with an accepted pattern. The server then accepts its tuples.
	static bool accepts(const std::vector<uint64_t> &accepted, const std::vector<uint64_t> &pattern) {
		return accepted.size() <= pattern.size() && std::equal(accepted.begin(), accepted.end(), pattern.begin());
	}
	// Selects the pattern to mine, and logs the accepted patterns. It returns `given` if `given` starts with an
	// accepted pattern. Otherwise, it selects one of the accepted patterns at random.
	static std::vector<uint64_t> choosePattern(const std::vector<std::vector<uint64_t>> &accepted, const std::vector<uint64_t> &given) {
		logger.log("The server accepts these patterns:\n"s);
		bool compatible(false);
		for (size_t i(0) ; i < accepted.size() ; i++) {
			const bool start(accepts(accepted[i], given));
			logger.log("\t"s + std::to_string(i) + " - "s + Core::formatContainer(accepted[i]) + (start ? " <- compatible"s : ""s) + "\n"s);
			compatible = compatible || start;
		}
		if (compatible || accepted.empty()) return given;
		std::random_device device;
		const size_t chosen(std::uniform_int_distribution<size_t>(0, accepted.size() - 1)(device));
		logger.log("ConstellationPattern is not set, or the server does not accept it. The miner selected pattern "s + std::to_string(chosen) + " at random.\n"s);
		return accepted[chosen];
	}
	// Returns a new job id, which is unique for all clients. The job of a result therefore identifies the client and
	// the connection.
	static uint32_t newJobId() {
		static std::atomic<uint32_t> next(0);
		return next++;
	}
};

// A client of a pool or of nodes. The miner uses it directly, or the scheduler of pools (Pools.hpp) connects it in the
// background and then reads the state of its connection.
class NetworkedClient : public Client {
protected:
	bool _connected{false};
public:
	virtual void connect() = 0; // Can wait for the server
	bool connected() const {return _connected;} // True if the server has also sent work
	virtual std::string server() const = 0;
	virtual void disconnect(const std::string&) {} // The miner does not need the connection
	virtual void abort() {} // Stops a connection attempt when the miner exits
	virtual void setIdle(bool) {} // True while the miner uses another server. Then this server has no time-out
	virtual bool loginRefused() const {return false;}
	virtual bool redirected() const {return false;} // If true, connect immediately to the new address
	virtual uint64_t session() const {return 0;} // The number of connections that received work
	virtual void stale(const Core::Result &result, const std::string &why) { // Counts and logs a result that was not sent
		{
			std::lock_guard<std::mutex> lock(_counts->mutex);
			_counts->of(result).stale++;
		}
		logger.log(Core::formattedClockTimeNow() + " Result not sent: "s + finder(result) + ", "s + std::to_string(result.primeCount) + " primes (stale: "s + why + ")\n"s, MessageType::WARNING);
	}
};

#endif
