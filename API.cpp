// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

#include "API.hpp"
#include <algorithm>
#include <cctype>
#include <sstream>
#include <stdexcept>
#include "GPUSettings.hpp"
#include "GPUTuning.hpp"
#include "Pools.hpp"
#include "Solo.hpp"

using Json = nlohmann::ordered_json;

constexpr size_t maxCommands(16); // Commands that wait for the main loop

template <class T> static Json reading(const std::optional<T> &value) {return value ? Json(*value) : Json(nullptr);}

static std::string trimmed(const std::string &text) {
	const size_t first(text.find_first_not_of(" \t\r\n"));
	return first == std::string::npos ? ""s : text.substr(first, text.find_last_not_of(" \t\r\n") - first + 1);
}

// The lists in the JSON, with the labels that identify their items in Prometheus.
static const std::map<std::string, std::vector<std::string>> labelKeys{{"gpus", {"gpu", "name"}}, {"servers", {"priority", "server"}}, {"members", {"member"}}};

static std::string labels(const Json &item, const std::vector<std::string> &keys) {
	std::string str;
	for (const auto &key : keys) {
		str += (str.empty() ? "{"s : ","s) + key + "=\""s;
		for (const char c : item[key].is_string() ? item[key].get<std::string>() : item[key].dump()) str += c == '"' || c == '\\' ? "\\"s + c : std::string(1, c);
		str += '"';
	}
	return str + "}"s;
}

// Adds each number and each boolean value of the JSON as a Prometheus metric. The lines of one metric are together, as
// Prometheus requires. For example,
// "gpus": [{"gpu": 0, "name": "RX 5700 XT", "power_watts": 180}] becomes
// waveminer_gpu_power_watts{gpu="0",name="RX 5700 XT"} 180
static void addMetrics(std::map<std::string, std::string> &metrics, const Json &object, const std::string &prefix, const std::string &itsLabels = ""s) {
	for (const auto &[key, value] : object.items()) {
		const std::string name(prefix + "_"s + key);
		if (value.is_object())
			addMetrics(metrics, value, name, itsLabels);
		else if (value.is_array()) {
			for (Json item : value) {
				const std::vector<std::string> &keys(labelKeys.at(key));
				const std::string itemLabels(labels(item, keys));
				for (const auto &label : keys) item.erase(label);
				addMetrics(metrics, item, name.substr(0, name.size() - 1), itemLabels); // gpus -> gpu
			}
		}
		else if (value.is_boolean() || value.is_number_integer() || (value.is_number() && std::isfinite(value.get<double>())))
			metrics[name] += name + itsLabels + " "s + (value.is_boolean() ? std::to_string(value.get<bool>()) : value.dump()) + "\n"s;
	}
}

static std::string metricsText(const Json &stats) {
	std::map<std::string, std::string> metrics;
	addMetrics(metrics, stats, "waveminer"s);
	std::string text("waveminer_info"s + labels(stats, {"miner", "mode"}) + " 1\n"s);
	for (const auto &[name, lines] : metrics) text += lines;
	return text;
}

// Returns the settings that the API can change during mining, as lines of a settings file.
static std::string settingsText(const std::map<std::string, std::string> &settings) {
	std::string text;
	const auto add([&](const std::string &key) {text += key + " = "s + (settings.count(key) ? settings.at(key) : "Auto"s) + "\n"s;});
	for (const auto &key : GPUTuning::keys) add(key);
	for (const auto &key : GPUSettings::keys) add(key);
	return text;
}

static std::map<std::string, std::string> parseSettings(const std::string &text) {
	std::map<std::string, std::string> settings;
	std::istringstream lines(text);
	for (std::string line ; std::getline(lines, line) ;) {
		line = trimmed(line);
		if (line.empty() || line[0] == '#') continue;
		const auto setting(keyAndValue(line));
		if (!setting || setting->second.empty() || std::any_of(line.begin(), line.end(), [](const unsigned char c) {return std::iscntrl(c);}))
			throw std::runtime_error("'"s + line + "' is not a setting. Use the format Setting = Value."s);
		const std::string key(GPUSettings::currentName(setting->first));
		if (!GPUTuning::perGPU(key) && !GPUSettings::perGPU(key))
			throw std::runtime_error("You cannot change '"s + key + "' while the miner mines. GET /settings shows the settings that you can change. Change the other settings in the settings file."s);
		settings[key] = setting->second;
	}
	if (settings.empty()) throw std::runtime_error("The request contains no setting. Send lines such as GPUPowerLimit = -10"s);
	return settings;
}

// "gpu=1" selects GPU 1. An empty query selects all GPUs.
static std::optional<uint16_t> parseGPU(const std::string &query) {
	if (query.empty()) return std::nullopt;
	const std::string number(query.rfind("gpu=", 0) == 0 ? query.substr(4) : ""s);
	if (number.empty() || number.size() > 4 || !std::all_of(number.begin(), number.end(), [](const unsigned char c) {return std::isdigit(c);}))
		throw std::runtime_error("The miner does not understand '?"s + query + "'. For one GPU, use ?gpu=1"s);
	return static_cast<uint16_t>(std::stoi(number));
}

API::API(const Options &options, const std::shared_ptr<Client> &client, const GPUs &gpus) : _client(client), _gpus(gpus), _devFee(options.devFee),
	_server(options.apiPort, options.apiPassword, options.apiNetworks, [this](const HTTPServer::Request &request) {return _answer(request);}) {}

void API::show(const Display::State &state, const std::map<std::string, std::string> &gpuSettings) {
	std::lock_guard<std::mutex> lock(_mutex);
	_state = state;
	_shown = std::chrono::steady_clock::now();
	_settings = gpuSettings;
}

void API::run(const std::function<std::string(const Command&)> &miner) {
	decltype(_commands) commands;
	{
		std::lock_guard<std::mutex> lock(_mutex);
		commands.swap(_commands);
	}
	for (auto &[command, answer] : commands) {
		HTTPServer::Response response;
		try {response.body = trimmed(miner(command)) + "\n"s;}
		catch (const std::exception &e) {response = {400, e.what() + "\n"s};}
		logger.log(Core::formattedClockTimeNow() + " API: "s + command.text + ": "s + response.body, MessageType::WARNING);
		answer.set_value(response);
	}
}

std::future<HTTPServer::Response> API::_answer(const HTTPServer::Request &request) {
	using Action = Command::Action;
	static const std::map<std::string, Action> actions{{"/pause", Action::Pause}, {"/resume", Action::Resume}, {"/restart", Action::Restart}, {"/settings", Action::Change}};
	std::promise<HTTPServer::Response> answer;
	std::future<HTTPServer::Response> future(answer.get_future());
	const auto action(actions.find(request.path));
	const bool get(request.method == "GET"), page(request.path == "/stats" || request.path == "/metrics" || request.path == "/settings");
	try {
		if (request.method == "POST" && action != actions.end()) {
			Command command{action->second, std::nullopt, {}, request.path};
			if (command.action == Action::Change) command.settings = parseSettings(request.body);
			else if (command.action != Action::Restart) command.gpu = parseGPU(request.query);
			if (command.gpu) command.text += "?"s + request.query;
			for (const auto &[key, value] : command.settings) command.text += ", "s + key + " = "s + value;
			command.text += " from "s + request.client;
			std::lock_guard<std::mutex> lock(_mutex);
			if (_commands.size() < maxCommands) _commands.emplace_back(std::move(command), std::move(answer));
			else answer.set_value({503, "The miner is busy. Try again later.\n"s});
		}
		else if (get && request.path == "/stats")
			answer.set_value({200, _stats().dump(2, ' ', false, Json::error_handler_t::replace) + "\n"s, "application/json"});
		else if (get && request.path == "/metrics")
			answer.set_value({200, metricsText(_stats()), "text/plain; version=0.0.4; charset=utf-8"});
		else if (get && page) {
			std::lock_guard<std::mutex> lock(_mutex);
			answer.set_value({200, settingsText(_settings)});
		}
		else if (page || action != actions.end())
			answer.set_value({405, page ? "Use GET\n"s : "Use POST\n"s});
		else
			answer.set_value({404, "This address does not exist. Use GET /stats, /metrics or /settings, or use POST /pause, /resume, /restart or /settings.\n"s});
	}
	catch (const std::exception &e) {answer.set_value({400, e.what() + "\n"s});}
	return future;
}

Json API::_stats() {
	Display::State state;
	double age;
	{
		std::lock_guard<std::mutex> lock(_mutex);
		state = _state;
		age = std::chrono::duration<double>(std::chrono::steady_clock::now() - _shown).count();
	}
	const auto pools(std::dynamic_pointer_cast<Pools>(_client));
	const auto solo(std::dynamic_pointer_cast<SoloClient>(_client));
	const bool mining(state.status == "MINING" || state.status == "DEV FEE" || state.status == "RETUNING");
	// The rate is 0 while mining does not run, because the dashboard still contains the last rate.
	const auto rate([](const bool running, const std::optional<double> &value) {return running ? reading(value) : Json(0);});
	std::transform(state.status.begin(), state.status.end(), state.status.begin(), [](const unsigned char c) {return std::tolower(c);});
	Json stats{{"miner", state.version}, {"mode", state.mode}, {"status", state.status}, {"mining", mining}, {"paused", state.status == "paused"},
		{"uptime_seconds", state.uptime + age}, {"connected_seconds", state.connected ? Json(*state.connected + age) : Json(nullptr)},
		{"height", reading(state.height)}, {"difficulty", state.difficulty}, {"primorial", state.primorial},
		{"candidates_per_second", rate(mining, state.candidatesPerSecond)}, {"prime_tests_per_second", rate(mining, state.testsPerSecond)},
		{"blocks_per_day", rate(mining, state.blocksPerDay)}, {"coins_per_day", rate(mining, state.coinsPerDay)},
		{"r", reading(state.r)}, {"expected_r", reading(state.expectedR)}};
	const ResultCounts total(_client->totalResultCounts());
	if (pools) stats["shares"] = {{"accepted", total.accepted}, {"rejected", total.refused()}, {"stale", total.stale}};
	stats["blocks"] = {{"found", total.blocks}, {"expected", reading(state.blocksExpected)}};
	if (solo) stats["blocks"].update({{"orphaned", total.orphaned}, {"stale", total.stale}, {"rejected", total.rejected}});
	stats["servers"] = Json::array();
	for (const auto &[server, status] : pools ? pools->servers() : solo ? solo->servers() : std::vector<std::pair<std::string, std::string>>())
		stats["servers"].push_back({{"priority", stats["servers"].size() + 1}, {"server", server}, {"status", status}, {"mining", mining && status == "mining"}, {"up", status == "mining" || status == "connected"}});
	stats["dev_fee"] = {{"percent", _devFee}};
	if (pools) {
		const Pools::DevFeeStatus fee(pools->devFeeStatus());
		stats["dev_fee"].update({{"active", fee.active}, {"seconds", fee.seconds}, {"stretches", fee.stretches}, {"skipped", fee.skipped}});
	}
	stats["members"] = Json::array();
	for (size_t i(0) ; i < state.members.size() ; i++)
		stats["members"].push_back({{"member", state.members[i]}, {"r", reading(i < state.memberR.size() ? state.memberR[i] : std::nullopt)}});
	stats["gpus"] = Json::array();
	const std::vector<ResultCounts> counts(_client->resultCounts());
	const std::vector<GPUSensors::Reading> sensors(_gpus.readings());
	for (size_t i(0) ; i < state.gpus.size() ; i++) {
		const Display::GPU &gpu(state.gpus[i]);
		const bool runs(mining && gpu.stopped.empty() && !gpu.paused);
		const ResultCounts count(gpu.number < counts.size() ? counts[gpu.number] : ResultCounts());
		const GPUSensors::Reading sensor(i < sensors.size() ? sensors[i] : GPUSensors::Reading());
		Json entry{{"gpu", gpu.number}, {"name", gpu.name}, {"mining", runs}, {"paused", gpu.paused}, {"stopped", gpu.stopped.empty() ? Json(nullptr) : Json(gpu.stopped)},
			{"candidates_per_second", rate(runs, gpu.candidatesPerSecond)}, {"blocks_per_day", rate(runs, gpu.blocksPerDay)}, {"r", reading(gpu.r)}};
		if (pools) entry["shares"] = {{"accepted", count.accepted}, {"rejected", count.refused()}, {"stale", count.stale}};
		entry["blocks"] = count.blocks;
		entry["temperature"] = {{"edge_celsius", reading(sensor.edge)}, {"hotspot_celsius", reading(sensor.hotspot)}, {"memory_celsius", reading(sensor.memory)}};
		entry.update({{"power_watts", reading(sensor.power)}, {"fan_percent", reading(sensor.fanPercent)}, {"fan_rpm", reading(sensor.fanRPM)},
			{"core_clock_mhz", reading(sensor.coreClock)}, {"memory_clock_mhz", reading(sensor.memoryClock)}, {"memory_used_bytes", reading(sensor.vramUsed)}});
		stats["gpus"].push_back(entry);
	}
	return stats;
}
