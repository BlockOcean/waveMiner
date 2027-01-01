// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

// Solo mining on the Riecoin Core nodes of the user, through their RPC. Host and the keys after it specify the nodes,
// in order of priority.
// - The block templates come from the first node that works and is not behind the other nodes. A node works if it
//   answers getblocktemplate, which requires that it is synchronized and has peers.
// - A background thread requests a new template every 10 ms, as in rieMiner. The miner does not use a long poll. If the
//   miner abandoned a long poll, it would occupy one of the 16 RPC threads of the node until the next block.
// - The miner checks the other nodes every 30 s. After a failure, it does not use the node for 10 s, unless the node
//   answers a check. While no node works, the miner checks all nodes every second.
// - Before the miner uses a node, it checks two conditions. The node must be on the network of the payout address (ric,
//   tric or rric). The node must also read this address in the same way as the miner. The miner never uses a node that
//   fails this check.
// - The miner sends a block to all nodes at the same time. The block is accepted if one node accepts it, and rejected
//   if all nodes that answered refused it. While no node answers, the miner sends the block again every second until
//   the chain passes its height. The result is then stale, and the miner does not count it as a block.
// - At each new block, the miner checks the accepted blocks (getblockheader) until they are 6 deep or orphaned.
#ifndef HEADER_Solo_hpp
#define HEADER_Solo_hpp

#include "Client.hpp"
#include <atomic>
#include <thread>

// JSON-RPC to a node over HTTP. It uses Username and Password, or the cookie file of the node. It reads this file for
// each call, because the node writes a new one at each start.
class NodeRpc {
	const Server _server;
	const std::string _proxy;
	const std::atomic<bool> &_stop;
	CURL *_curl;
public:
	struct Answer {
		bool reached{false}; // True if the node sent a JSON-RPC answer
		nlohmann::json result, error;
		std::string failure; // Why there is no answer
	};
	NodeRpc(const Server &server, const std::string &proxy, const std::atomic<bool> &stop) : _server(server), _proxy(proxy), _stop(stop), _curl(curl_easy_init()) {}
	~NodeRpc() {if (_curl) curl_easy_cleanup(_curl);}
	NodeRpc(const NodeRpc&) = delete;
	NodeRpc& operator=(const NodeRpc&) = delete;
	Answer call(const std::string &method, const nlohmann::json &params, long timeoutMs);
};

class SoloClient : public NetworkedClient {
	using Clock = std::chrono::steady_clock;
	const Options _options;
	const Riecoin::Bytes _payoutScript, _devFeeScript;
	const std::string _payoutNetwork;
	std::atomic<bool> _stop{false}, _aborted{false};
	uint64_t _session{0};
	struct Node {
		Server server;
		std::unique_ptr<NodeRpc> rpc, submitRpc; // For the template thread, and for the main thread
		bool checked{false}, refused{false}; // The result of the check of the payout address
		std::optional<uint32_t> height; // Of its last template
		Clock::time_point retryAt;
		std::string problem; // The last failure, which the miner shows only once
	};
	std::vector<Node> _nodes;
	struct Template {
		size_t node;
		Riecoin::Header header;
		uint64_t coinbaseValue;
		std::vector<Riecoin::Hash> txIds;
		std::string transactionsHex;
		size_t txCount; // Without the coinbase
		Riecoin::Bytes witnessCommitment;
		ClientInfo info;
	};
	mutable std::mutex _mutex; // Protects _template and the states of the nodes
	std::optional<Template> _template;
	std::thread _thread;
	void _run(); // The template thread
	std::optional<Template> _fetch(size_t node, long timeoutMs);
	bool _check(Node&); // Checks the network of the node, and how the node reads the payout address
	void _failed(Node&, const std::string &why);
	std::optional<size_t> _best() const;
	struct Job {
		uint32_t id;
		Riecoin::Header header;
		std::string transactionsHex; // With the coinbase
		size_t txCount; // With the coinbase
		uint32_t height, primeCountTarget;
		DevFee::Split pay;
	};
	std::vector<Job> _jobs; // Of the current block
	std::mutex _foundMutex;
	std::vector<Core::Result> _found;
	struct Pending { // A block that is not sent, or that no node answered
		Core::Result result;
		Job job;
		std::string hex;
		Clock::time_point lastTry;
		bool tried{false};
	};
	std::vector<Pending> _pending;
	void _submit(Pending&); // Sends the block. process() then removes it if it is answered or stale
	struct SentBlock { // An accepted block. The miner checks it at each new block until it is 6 deep or orphaned
		uint32_t height;
		std::string hash; // In the byte order that nodes show
		Core::Result result;
	};
	std::vector<SentBlock> _sentBlocks;
	uint32_t _checkedHeight{0};
	void _checkSentBlocks();
public:
	SoloClient(const Options&);
	~SoloClient();
	void connect() override; // Starts the template thread, then waits up to 15 s for the first template
	void process() override; // Sends the blocks found, and checks the accepted blocks
	std::optional<ClientInfo> info() const override;
	std::optional<Core::Job> getJob() override;
	void handleResult(const Core::Result &result) override {
		std::lock_guard<std::mutex> lock(_foundMutex);
		_found.push_back(result);
	}
	std::string server() const override; // The node that sends the templates
	// The nodes of the user with their status: mining (the miner uses its templates), failed or standby.
	std::vector<std::pair<std::string, std::string>> servers() const;
	uint64_t session() const override {return _session;}
	void disconnect(const std::string &reason) override; // Stops the template thread, when a pool works again
	void abort() override {_aborted = true; _stop = true;}
};

#endif
