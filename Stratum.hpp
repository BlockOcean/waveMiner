// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

// A client for a Riecoin Stratum pool over TCP or TLS. It uses Stratum V1 with the additions of Riecoin pools.
// mining.notify also contains the PoW version and the accepted patterns, and mining.submit sends the nOffset.
// connect() subscribes, logs in, and then waits up to 15 s for the first job. The client stores the current job of the
// pool and counts its answers. It sends only the shares for jobs of the current connection.
// The connection ends if it fails, if the pool refuses the login, or if the pool sends invalid data. It also ends if
// the pool sends no message for 120 s, but not while the miner mines on another pool. The client follows
// client.reconnect only to a server of the same domain, with the same TLS settings.
// The messages of the dev pool (devFee) appear only in the debug file, with a label. A block found on the dev pool also
// appears on the screen.
#ifndef HEADER_Stratum_hpp
#define HEADER_Stratum_hpp

#include "Client.hpp"
#include "Connection.hpp"
#include <atomic>
#include <future>

class StratumClient : public NetworkedClient {
	const Options _options; // The proxy and the difficulty offset
	const Server _login; // The configured server with its TLS settings and login
	const bool _devFee;
	Connection::Options _server; // The configured server, or the one from client.reconnect
	bool _redirected{false};
	std::atomic<bool> _abort{false};
	uint64_t _session{0}; // The number of connections that received a job
	std::unique_ptr<Connection> _connection;
	enum class State {Closed, Subscribing, LoggingIn, Ready} _state{State::Closed};
	std::string _endReason;
	bool _loginRefused{false}, _idle{false};
	std::chrono::steady_clock::time_point _lastMessage;
	uint64_t _nextRequestId{0}, _subscribeId{0}, _loginId{0};
	Riecoin::Bytes _extraNonce1;
	size_t _extraNonce2Size{0};
	uint64_t _extraNonce2{0}; // Increases with each job, from a random start value
	struct Template { // The current job of the pool
		std::string id;
		Riecoin::Header header;
		Riecoin::Bytes coinbase1, coinbase2;
		std::vector<Riecoin::Hash> branches;
		ClientInfo info;
	};
	std::optional<Template> _template;
	struct Job { // A job that the miner received
		uint32_t id;
		std::string poolId;
		Riecoin::Header header;
		Riecoin::Bytes extraNonce2;
		uint32_t height, primeCountTarget, primeCountMin;
	};
	std::vector<Job> _jobs; // Of the current block and connection
	std::mutex _sharesMutex;
	std::vector<Core::Result> _found; // The shares that the next process() sends
	struct Submission { // A share that waits for the answer of the pool
		Core::Result share;
		uint32_t primeCountTarget;
	};
	std::map<uint64_t, Submission> _submissions; // By request id
	mutable std::string _devFeeLine;

	void _log(const std::string&, const MessageType& = MessageType::NORMAL) const;
	void _logPlain(const std::string&, const MessageType& = MessageType::NORMAL) const;
	void _logDebug(const std::string&) const;
	bool _send(const nlohmann::json&);
	void _end(const std::string &reason, const MessageType& = MessageType::WARNING);
	void _message(const std::string&);
	void _request(const std::string &method, const nlohmann::json &params, const nlohmann::json &id);
	void _notify(const nlohmann::json &params);
	void _reconnect(const nlohmann::json &params);
	void _reply(const nlohmann::json &message);
	void _shareReply(const Submission&, const nlohmann::json &reply);
	void _sendShares();
	void _endSession(); // Counts the shares without an answer and the shares that were not sent
public:
	StratumClient(const Options &options, const Server &server, const bool devFee = false);
	void connect() override;
	void process() override;
	std::optional<ClientInfo> info() const override; // Empty until the pool sends a job
	std::optional<Core::Job> getJob() override;
	void handleResult(const Core::Result &share) override {
		std::lock_guard<std::mutex> lock(_sharesMutex);
		_found.push_back(share);
	}
	// While the miner mines on the dev pool, this pool can be silent, so the time-out does not apply. The time-out
	// starts again when the miner returns to this pool.
	void setIdle(const bool idle) override {
		_idle = idle;
		if (!idle) _lastMessage = std::chrono::steady_clock::now();
	}
	std::string server() const override {return (_server.tls ? "stratum+ssl://"s : ""s) + _server.host + ":"s + std::to_string(_server.port);}
	const std::string& endReason() const {return _endReason;} // Why the last connection ended
	bool loginRefused() const override {return _loginRefused;}
	bool redirected() const override {return _redirected;} // The last connection ended because of client.reconnect
	uint64_t session() const override {return _session;}
	void disconnect(const std::string &reason) override {if (_state != State::Closed) _end(reason, MessageType::NORMAL);}
	void abort() override {_abort = true;}
	void stale(const Core::Result&, const std::string &why) override; // Counts and logs a share that was not sent
};

#endif
