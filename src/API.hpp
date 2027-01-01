// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

// The API (APIPort). It provides the state of the miner as JSON (GET /stats) and for Prometheus (GET /metrics). It also
// reads and changes the settings of the GPUs (GET and POST /settings), and accepts the commands POST /pause, /resume
// and /restart. The main loop only sends the data of the dashboard to the API, and executes the waiting commands at
// each turn. A client therefore never delays mining. No answer contains a username, a password or the payout address.
#ifndef HEADER_API_hpp
#define HEADER_API_hpp

#include <chrono>
#include <functional>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>
#include "Client.hpp"
#include "GPUs.hpp"
#include "HTTPServer.hpp"

class API {
public:
	struct Command {
		enum class Action {Pause, Resume, Restart, Change} action;
		std::optional<uint16_t> gpu; // For Pause and Resume. Empty for all GPUs
		std::map<std::string, std::string> settings; // For Change: the per-GPU settings, as in the settings file
		std::string text; // For the log, for example "/pause?gpu=1 from 192.168.1.7"
	};
	API(const Options&, const std::shared_ptr<Client>&, const GPUs&); // Throws std::runtime_error if it cannot start
	uint16_t port() const {return _server.port();}
	void show(const Display::State&, const std::map<std::string, std::string> &gpuSettings);
	// Executes the waiting commands on the thread of the caller. `miner` executes one command. It returns the answer,
	// or throws the reason for a failure.
	void run(const std::function<std::string(const Command&)> &miner);
private:
	const std::shared_ptr<Client> _client;
	const GPUs &_gpus; // For the sensors
	const double _devFee;
	std::mutex _mutex; // Protects the members below, except _server
	Display::State _state;
	std::chrono::steady_clock::time_point _shown{std::chrono::steady_clock::now()};
	std::map<std::string, std::string> _settings;
	std::vector<std::pair<Command, std::promise<HTTPServer::Response>>> _commands;
	HTTPServer _server; // The last member, because its thread uses the others
	std::future<HTTPServer::Response> _answer(const HTTPServer::Request&);
	nlohmann::ordered_json _stats();
};

#endif
