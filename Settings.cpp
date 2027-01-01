// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

#include "Settings.hpp"
#include <algorithm>
#include <climits>
#include <curl/curl.h>
#include <fstream>
#include <functional>
#include <iterator>
#include <limits>
#include <sstream>
#include "GPUSettings.hpp"
#include "GPUTuning.hpp"
#include "main.hpp"

namespace {
// Reads the value of a setting. If the value is invalid, it returns the text that follows the message "'<value>' is not
// a valid value for <key>. ". Otherwise, it returns an empty text.
using Reader = std::function<std::string(const std::string&)>;

Reader text(std::string &option) {
	return [&option](const std::string &value) {
		option = value;
		return ""s;
	};
}

// yes() enables the option only for "Yes". unlessNo() disables the option only for "No".
Reader yes(bool &option) {
	return [&option](const std::string &value) {
		option = value == "Yes";
		return ""s;
	};
}
Reader unlessNo(bool &option) {
	return [&option](const std::string &value) {
		option = value != "No";
		return ""s;
	};
}

// These functions read numbers. The option receives `wrong` if the value is not a number or is beyond the limit
// (INT32_MAX for whole, LLONG_MAX for large, and the range of the option's type). Without the parameter `wrong`, the
// option receives its default. For a number beyond the limits, the miner also shows a message.
Reader real(double &option, const double wrong) {
	return [&option, wrong](const std::string &value) {
		try {option = std::stod(value);}
		catch (const std::exception&) {option = wrong;}
		return ""s;
	};
}
Reader real(double &option) {return real(option, option);}
template <class T> Reader integer(T &option, const uint64_t wrong, const long long largest) {
	return [&option, wrong, largest](const std::string &value) {
		const unsigned long long typeMax(std::numeric_limits<T>::max());
		const long long highest(typeMax < static_cast<unsigned long long>(largest) ? static_cast<long long>(typeMax) : largest),
		                lowest(std::numeric_limits<T>::is_signed ? -largest - 1 : 0);
		try {
			const long long number(std::stoll(value));
			if (number >= lowest && number <= highest) {
				option = static_cast<T>(number);
				return ""s;
			}
		}
		catch (const std::out_of_range&) {}
		catch (const std::exception&) {
			option = static_cast<T>(wrong);
			return ""s;
		}
		option = static_cast<T>(wrong);
		return "The miner uses the default value. To change it, specify a number from "s + std::to_string(lowest) + " to "s + std::to_string(highest) + "."s;
	};
}
template <class T> Reader whole(T &option) {return integer(option, option, INT32_MAX);}
template <class T> Reader large(T &option, const uint64_t wrong) {return integer(option, wrong, LLONG_MAX);}
template <class T> Reader large(T &option) {return large(option, option);}

template <class T> Reader list(std::vector<T> &option) { // Separated by commas or spaces, until the first invalid item
	return [&option](std::string value) {
		std::replace(value.begin(), value.end(), ',', ' ');
		std::istringstream items(value);
		option.assign(std::istream_iterator<T>(items), {});
		return ""s;
	};
}

template <class T> Reader choice(T &option, const std::vector<std::pair<std::string, T>> &choices) {
	return [&option, choices](const std::string &value) {
		std::string names;
		for (size_t i(0) ; i < choices.size() ; i++) {
			if (choices[i].first == value) {
				option = choices[i].second;
				return ""s;
			}
			names += (i == 0 ? ""s : i + 1 < choices.size() ? ", "s : " and "s) + choices[i].first;
		}
		return "The possible values are "s + names + "."s;
	};
}

// Returns the folder of the running executable, or the current folder if the system does not provide it.
std::filesystem::path executableFolder() {
	std::error_code error;
#ifdef _WIN32
	std::wstring name(32768, L'\0');
	const DWORD size(GetModuleFileNameW(nullptr, name.data(), static_cast<DWORD>(name.size())));
	if (size > 0 && size < name.size()) return std::filesystem::path(name.substr(0, size)).parent_path();
#else
	const auto name(std::filesystem::read_symlink("/proc/self/exe", error));
	if (!error) return name.parent_path();
#endif
	return std::filesystem::current_path(error);
}

// Reads Host: a name, an address, or the address of a pool as pools show it. The prefix is stratum+tcp:// (without
// TLS), stratum+ssl:// or stratum+tls:// (with TLS), or http:// for a node. If there is no :port, Port applies. Returns
// false if the value has none of these forms.
bool readHost(const std::string &value, Server &server) {
	const std::unique_ptr<CURLU, decltype(&curl_url_cleanup)> url(curl_url(), curl_url_cleanup);
	if (!url || curl_url_set(url.get(), CURLUPART_URL, value.c_str(), CURLU_NON_SUPPORT_SCHEME | CURLU_GUESS_SCHEME) != CURLUE_OK) return false;
	const auto part([&url](const CURLUPart which) {
		char *text(nullptr);
		if (curl_url_get(url.get(), which, &text, 0) != CURLUE_OK) return ""s;
		const std::string part(text);
		curl_free(text);
		return part;
	});
	const std::string host(part(CURLUPART_HOST)), port(part(CURLUPART_PORT)), scheme(value.find("://") == std::string::npos ? "stratum+tcp"s : part(CURLUPART_SCHEME));
	const bool tls(scheme == "stratum+ssl" || scheme == "stratum+tls"), node(scheme == "http");
	if (host.empty() || (!tls && !node && scheme != "stratum+tcp")) return false;
	server.host = host;
	server.tls = tls;
	server.node = node;
	if (!port.empty()) server.port = static_cast<uint16_t>(std::stoi(port));
	return true;
}

// The table of the settings: each key, with the function that reads and stores its value. Options and
// Core::Configuration define the defaults. GPUSettings.hpp and GPUTuning.hpp list the per-GPU settings.
std::map<std::string, Reader> table(Options &o) {
	Core::Configuration &s(o.miningConfig);
	const auto server([&o](const std::function<void(Server&, const std::string&)> &set) { // For the last Host
		return [&o, set](const std::string &value) {
			set(o.servers.back(), value);
			return ""s;
		};
	});
	const auto login([&server](std::string Server::*part) {
		return server([part](Server &s, const std::string &value) {
			s.*part = value;
			s.loginGiven = true;
		});
	});
	const auto device([&o](uint16_t &number) {
		return [&o, read = whole(number)](const std::string &value) {
			o.openCLDeviceSet = true;
			return read(value);
		};
	});
	return {
		{"Mode", choice<std::string>(o.mode, {{"Solo", "Solo"}, {"Pool", "Pool"}, {"Benchmark", "Benchmark"}, {"Search", "Search"}})},
		{"Host", [&o, another = false](const std::string &value) mutable { // Each Host after the first one adds a server
			if (another) o.servers.push_back(Server());
			another = true;
			return readHost(value, o.servers.back()) ? ""s : "Specify a name or an address. For a pool, you can add the prefix stratum+tcp://, stratum+ssl:// or stratum+tls://. For a node, you can add the prefix http://."s;
		}},
		{"Port", [&o](const std::string &value) {
			Server &s(o.servers.back());
			s.port = Server().port;
			return whole(s.port)(value);
		}},
		{"Username", login(&Server::username)},
		{"Password", login(&Server::password)},
		{"Cookie", login(&Server::cookie)},
		{"TLSPin", server([](Server &s, const std::string &value) {s.tlsPin = value;})},
		{"TLSVerify", server([](Server &s, const std::string &value) {unlessNo(s.tlsVerify)(value);})},
		{"PayoutAddress", text(o.payoutAddress)},
		{"Proxy", text(o.proxy)},
		{"Rules", list(o.rules)},
		{"DifficultyOffset", whole(o.difficultyOffset)},
		{"RestartDifficultyFactor", real(o.restartDifficultyFactor)},
		{"DevFee", [&o](const std::string &value) {
			const std::optional<double> percent(DevFee::parsePercent(value));
			o.devFee = percent.value_or(o.devFee);
			return percent ? ""s : "Specify a percentage from 0 to 100 (0 disables the dev fee). The dev fee remains at "s + DevFee::percentStr(o.devFee) + "%."s;
		}},
		{"ConstellationPattern", list(s.pattern)},
		{"PrimorialOffsets", list(s.primorialOffsets)},
		// GPUs
		{"ComputeBackend", choice<bool>(s.openCL, {{"CPU", false}, {"OpenCL", true}})},
		{"OpenCLDevices", [&o](const std::string &value) {
			o.openCLDevices = value;
			return ""s;
		}},
		{"OpenCLPlatform", device(s.openCLPlatform)},
		{"OpenCLDevice", device(s.openCLDevice)},
		{"OpenCLProgramCache", [&s](const std::string &value) {
			s.openCLProgramCache = value != "No" ? executableFolder()/"opencl-cache" : std::filesystem::path();
			return ""s;
		}},
		{"OpenCLProgramBuildAhead", unlessNo(s.openCLProgramBuildAhead)},
		{"OpenCLDataErrorRecovery", unlessNo(s.openCLDataErrorRecovery)},
		{"OpenCLGPURestartLimit", large(s.openCLGPURestartLimit)},
		{"SieveBits", whole(s.sieveBits)},
		{"SieveIterations", whole(s.sieveIterations)},
		{"SieveWorkers", whole(s.sieveWorkers)},
		// CPU
		{"Threads", whole(s.threads)},
		{"CPUFermat", choice<std::optional<CPUFermat::Engine>>(s.cpuFermat, {{"Auto", std::nullopt}, {"GMP", CPUFermat::Engine::GMP}, {"IFMA", CPUFermat::Engine::IFMA}})},
		{"CPUSieveISA", choice<std::optional<CPUSieve::ISA>>(s.cpuSieveISA, {{"Auto", std::nullopt}, {"SSE2", CPUSieve::ISA::Base}, {"AVX", CPUSieve::ISA::AVX},
			{"AVX2", CPUSieve::ISA::AVX2}, {"AVX512", CPUSieve::ISA::AVX512}})},
		// Statistics and output
		{"RefreshInterval", real(o.refreshInterval)},
		{"StatsAverageInterval", real(o.statsAverageInterval)},
		{"APIPort", whole(o.apiPort)},
		{"APIPassword", text(o.apiPassword)},
		{"APINetworks", text(o.apiNetworks)},
		{"RawOutput", yes(o.rawOutput)},
		{"AsciiBorders", yes(o.asciiBorders)},
		{"LogDebug", yes(o.logDebug)},
		// Benchmark and Search
		{"Difficulty", real(o.difficulty)},
		{"BenchmarkBlockInterval", real(o.benchmarkBlockInterval)},
		{"BenchmarkTimeLimit", real(o.benchmarkTimeLimit, 86400.)},
		{"BenchmarkPrimeCountLimit", large(o.benchmarkPrimeCountLimit, 1000000)},
		{"BenchmarkNetworkOffsets", yes(o.benchmarkNetworkOffsets)},
		{"TupleLengthMin", whole(o.tupleLengthMin)},
		{"TuplesFile", text(o.tuplesFile)},
		{"KeepRunning", yes(o.keepRunning)},
		{"GeneratePrimeTableFileUpTo", large(o.filePrimeTableLimit)}};
}

void readLine(const std::string &line, std::map<std::string, Reader> &readers, Options &options, std::string &messages) {
	if (line.empty() || line[0] == '#') return;
	const auto setting(keyAndValue(line));
	if (!setting) {
		messages += "The line '"s + line + "' has no '=', and the miner ignores it. Enter each setting as Key = Value.\n"s;
		return;
	}
	const auto &[written, value](*setting);
	const std::string key(GPUSettings::currentName(written));
	if (key != written) messages += "The setting '"s + written + "' has a new name: '"s + key + "'. The old name also works.\n"s;
	const auto reader(readers.find(key));
	if (reader != readers.end()) {
		const std::string wrong(reader->second(value));
		if (!wrong.empty()) messages += "'"s + value + "' is not a valid value for "s + key + ". "s + wrong + "\n"s;
	}
	else if (GPUSettings::perGPU(key) || GPUTuning::perGPU(key)) options.gpuSettings[key] = value;
	else messages += "The setting '"s + key + "' is unknown, and the miner ignores it. Check the spelling in examples/reference.conf.\n"s;
}

// Adapts the servers to the mode, and completes the login of each server.
void checkServers(Options &options, std::string &messages) {
	const bool pool(options.mode == "Pool"), solo(options.mode == "Solo");
	std::vector<Server> servers;
	for (Server server : options.servers) {
		if (!servers.empty()) {
			const Server &previous(servers.back());
			if (!server.loginGiven) {
				server.username = previous.username;
				server.password = previous.password;
				server.cookie = previous.cookie;
			}
			if (pool && previous.node && !server.node) {
				messages += "The miner ignores the pool "s + server.str() + " because it comes after a node. List all pools before the nodes (http://).\n"s;
				continue;
			}
		}
		if (solo) server.node = false; // In Solo mode, all servers are nodes
		if (solo && server.tls) {
			messages += "Riecoin nodes do not support TLS. In Solo mode, the miner connects to "s + server.host + " without TLS.\n"s;
			server.tls = false;
		}
		if (!server.tlsPin.empty() && server.tlsPin.rfind("sha256//", 0) != 0) {
			messages += "The TLSPin '"s + server.tlsPin + "' is invalid, and the miner ignores it. A TLSPin starts with sha256//. The miner displays it when it refuses the certificate of a pool.\n"s;
			server.tlsPin.clear();
		}
		servers.push_back(server);
	}
	options.servers = servers;
	// There is no dev fee if the first pool belongs to the developer. This also applies while that pool does not work
	// and the miner uses a backup pool or a node.
	if (pool && DevFee::exempt(servers[0].host, servers[0].port)) options.devFee = 0.;
}
}

std::optional<std::pair<std::string, std::string>> keyAndValue(const std::string &line) {
	const size_t equals(line.find('='));
	if (equals == std::string::npos) return std::nullopt;
	constexpr const char *spaces(" \t\n\v\f\r");
	std::string key(line, 0, equals), value(line, equals + 1);
	key.erase(key.find_last_not_of(spaces) + 1);
	value.erase(0, value.find_first_not_of(spaces));
	return std::make_pair(key, value);
}

bool readSettings(const int argc, char **argv, Options &options, std::string &messages) {
	options.miningConfig.openCLProgramCache = executableFolder()/"opencl-cache";
	const std::string path(argc > 1 ? argv[1] : "waveMiner.conf");
	std::vector<std::string> lines;
	if (std::ifstream file{path}) {
		logger.log("Settings from the file "s + path + "\n"s);
		for (std::string line ; std::getline(file, line) ; ) {
			if (!line.empty() && line.back() == '\r') line.pop_back(); // A file with Windows line ends, on Linux
			lines.push_back(line);
		}
	}
	else if (argc <= 2) {
		logger.log("waveMiner cannot read the settings file "s + path + ", and there are no settings on the command line.\nCopy a file from examples/ to waveMiner.conf. "s
		           "README.md and examples/reference.conf explain all settings.\n"s, MessageType::WARNING);
		return false;
	}
	if (argc > 2) {
		logger.log("Settings from the command line: "s + std::to_string(argc - 2) + "\n"s);
		lines.insert(lines.end(), argv + 2, argv + argc);
	}
	auto readers(table(options));
	for (const auto &line : lines) readLine(line, readers, options, messages);
	options.difficultyOffset = std::min<uint16_t>(options.difficultyOffset, 2047);
	options.restartDifficultyFactor = std::max(options.restartDifficultyFactor, 1.);
	options.difficulty = std::min(std::max(options.difficulty, 128.), 4294967296.);
	checkServers(options, messages);
	// The GPUs receive their own values when the miner knows them (GPUSettings::select). The CPU uses only this per-GPU
	// setting, and receives it here.
	const auto tableLimit(options.gpuSettings.find("PrimeTableLimit"));
	if (!options.miningConfig.openCL && tableLimit != options.gpuSettings.end()) large(options.miningConfig.primeTableLimit)(tableLimit->second);
	if ((options.mode == "Benchmark" || options.mode == "Search") && options.miningConfig.pattern.empty())
		options.miningConfig.pattern = {0, 2, 4, 2, 4, 6, 2};
	return true;
}
