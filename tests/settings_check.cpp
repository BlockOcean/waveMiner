// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

// Tests how waveMiner reads the settings file and the command line. settings_expected.txt contains the options and the
// messages for each case below. It lists only the options that are different from the defaults, which are the first
// case.
// The test also reads the files in examples/. No line in these files may cause a message, and the values in
// reference.conf must be the defaults.
// Usage: settings-check <repository> [--print <file>]. With --print, the program writes the present results of the
// cases to the file, in the format of settings_expected.txt.
#include <iostream>
#include <regex>
#include "main.hpp"

namespace {
struct Read {
	bool ok;
	std::vector<std::string> options; // "name = value"
	std::string messages;
};

template<class T> std::string text(const T &value) {
	std::ostringstream stream;
	stream << std::boolalpha << std::setprecision(17) << value;
	return stream.str();
}

std::vector<std::string> describe(const Options &o) {
	const Core::Configuration &s(o.miningConfig);
	std::vector<std::string> lines{
		"mode = "s + o.mode, "proxy = "s + o.proxy, "payoutAddress = "s + o.payoutAddress, "rules = "s + Core::formatContainer(o.rules),
		"difficultyOffset = "s + text(o.difficultyOffset), "restartDifficultyFactor = "s + text(o.restartDifficultyFactor), "devFee = "s + text(o.devFee),
		"openCL = "s + text(s.openCL), "openCLDevices = "s + o.openCLDevices.value_or("(unset)"), "openCLDeviceSet = "s + text(o.openCLDeviceSet),
		"openCLPlatform = "s + text(s.openCLPlatform), "openCLDevice = "s + text(s.openCLDevice), "openCLAllowCpuForTesting = "s + text(s.openCLAllowCpuForTesting),
		"openCLDataErrorRecovery = "s + text(s.openCLDataErrorRecovery), "openCLGPURestartLimit = "s + text(s.openCLGPURestartLimit),
		"openCLProgramCache = "s + s.openCLProgramCache.filename().string() + (s.openCLProgramCache.is_absolute() ? " (absolute)"s : ""s),
		"openCLProgramBuildAhead = "s + text(s.openCLProgramBuildAhead), "gpus = "s + text(s.gpus.size()),
		"threads = "s + text(s.threads), "cpuFermat = "s + (s.cpuFermat ? text(static_cast<int>(*s.cpuFermat)) : "Auto"s),
		"cpuSieveISA = "s + (s.cpuSieveISA ? text(static_cast<int>(*s.cpuSieveISA)) : "Auto"s), "primeTableLimit = "s + text(s.primeTableLimit),
		"sieveBits = "s + text(s.sieveBits), "sieveIterations = "s + text(s.sieveIterations), "sieveWorkers = "s + text(s.sieveWorkers),
		"pattern = "s + Core::formatContainer(s.pattern), "primorialOffsets = "s + Core::formatContainer(s.primorialOffsets),
		"refreshInterval = "s + text(o.refreshInterval), "statsAverageInterval = "s + text(o.statsAverageInterval), "apiPort = "s + text(o.apiPort),
		"apiPassword = "s + o.apiPassword, "apiNetworks = "s + o.apiNetworks,
		"rawOutput = "s + text(o.rawOutput), "asciiBorders = "s + text(o.asciiBorders), "logDebug = "s + text(o.logDebug), "difficulty = "s + text(o.difficulty), "benchmarkBlockInterval = "s + text(o.benchmarkBlockInterval),
		"benchmarkTimeLimit = "s + text(o.benchmarkTimeLimit), "benchmarkPrimeCountLimit = "s + text(o.benchmarkPrimeCountLimit),
		"benchmarkNetworkOffsets = "s + text(o.benchmarkNetworkOffsets), "tupleLengthMin = "s + text(o.tupleLengthMin), "tuplesFile = "s + o.tuplesFile,
		"keepRunning = "s + text(o.keepRunning), "filePrimeTableLimit = "s + text(o.filePrimeTableLimit)};
	for (size_t i(0) ; i < o.servers.size() ; i++) {
		const Server &server(o.servers[i]);
		lines.push_back("server "s + std::to_string(i + 1) + " = "s + server.str() + ", verify "s + text(server.tlsVerify) + ", pin '"s + server.tlsPin + "', login '"s
			+ server.username + "' '"s + server.password + "' '"s + server.cookie + "'"s);
	}
	for (const auto &setting : o.gpuSettings) lines.push_back("per GPU: "s + setting.first + " = "s + setting.second);
	return lines;
}

// Returns what waveMiner reads from `arguments`. The first argument is the settings file.
Read read(std::vector<std::string> arguments) {
	arguments.insert(arguments.begin(), "waveMiner");
	std::vector<char*> argv;
	for (auto &argument : arguments) argv.push_back(argument.data());
	Options options;
	Read read;
	read.ok = readSettings(static_cast<int>(argv.size()), argv.data(), options, read.messages);
	read.options = describe(options);
	return read;
}

struct Case {
	std::string name, file; // The text of the settings file. If it is empty, there is no file
	std::vector<std::string> arguments;
};

std::vector<Case> cases() {
	std::vector<Case> cases{
		{"defaults", "# Nothing set\n", {}},
		{"no file, no settings", "", {}},
		{"no file, command line", "", {"Mode=Pool", "Host = pool.example.org", "Port= 5000", "Password=a = b"}},
		{"the command line comes after the file", "Mode = Solo\nThreads = 4\nDifficulty = 1200\n", {"Threads=8", "Mode=Pool"}},
		{"lines", "Threads = 4\r\n\n#Threads = 5\n # Threads = 6\n  Threads = 7\nThreads\nThreads: 8\nTHREADS = 9\nSieveBits\t =\t 25 \n=1\n   \nTuplesFile = my tuples.txt # here\nProxy=", {}},
		{"an old name", "OpenCLSieveDeepPrimeLimit = 536870912\n", {}},
		{"per GPU", "PrimeTableLimit = Auto, 4294967295\nOpenCLBatchSize = 65536 , 32768\nGPUPowerLimit = -10\nGPUFan = Auto\nOpenCLDevices = 0, 03:00.0\nPrimeTableLimit = 7\n", {}},
		{"one device", "OpenCLPlatform = 1\nOpenCLDevice = 2\n", {}},
		{"CPU", "ComputeBackend = CPU\nPrimeTableLimit = 16777216\nCPUFermat = IFMA\nCPUSieveISA = AVX2\n", {}},
		{"CPU, a wrong table limit", "ComputeBackend = CPU\nPrimeTableLimit = Auto\n", {}},
		{"several pools", "Mode = Pool\nUsername = first\nHost = one.example.org\nPort = 1111\nPassword = x\nHost = stratum+ssl://two.example.org:2222\nHost = stratum+tls://three.example.org\n"
			"Port = 3333\nTLSPin = sha256//abc=\nUsername = third\nHost = [::1]:4444\nTLSVerify = No\nHost = http://node.example.org:28332\nCookie = /home/user/.cookie\n", {}},
		{"the developer's pool first", "Mode = Pool\nDevFee = 5\nHost = stratum+ssl://stratum.blockocean.com:28336\nUsername = u\nHost = stratum+tcp://one.example.org:1\n", {}},
		{"the developer's pool as the backup", "Mode = Pool\nHost = stratum+tcp://one.example.org:1\nUsername = u\nHost = stratum+ssl://stratum.blockocean.com:28336\n", {}},
		{"Windows line ends", "Mode = Pool\r\nHost = stratum+ssl://pool.example.org:5001\r\nUsername = u\r\nPassword = p q \r\n", {}},
		{"a pool after a node", "Mode = Pool\nHost = http://127.0.0.1\nUsername = node\nHost = stratum+tcp://one.example.org:1\nHost = two.example.org\nUsername = two\nHost = http://three.example.org\n", {}},
		{"API", "APIPort = 2001\nAPIPassword = open = sesame\r\nAPINetworks = 192.168.1.0/24, 10.0.5.0/24\n", {}},
		{"several nodes", "Mode = Solo\nHost = http://one.example.org:1\nUsername = u\nPassword = p\nHost = stratum+ssl://two.example.org:2\nRules = segwit, mweb\nPayoutAddress = ric1p\n", {}},
		{"wrong hosts", "Mode = Pool\nHost = https://one.example.org\nHost =\nHost = two example\nHost = three.example.org:99999\nHost = four.example.org:x\nHost = user:pass@five.example.org:5\nHost = six.example.org/path\n", {}},
		{"a wrong pin", "Mode = Pool\nHost = stratum+ssl://one.example.org:1\nTLSPin = abc=\n", {}},
		{"Benchmark's pattern", "Mode = Benchmark\nConstellationPattern = 0, 2, 4\n", {}},
		{"Solo has no pattern of its own", "Mode = Solo\n", {}},
		{"wrong then right, right then wrong", "Mode = Pol\nMode = Search\nBenchmarkTimeLimit = x\nBenchmarkTimeLimit = 5\nThreads = 3\nThreads = x\nRefreshInterval = 3\nRefreshInterval = x\n", {}}};
	const auto add([&cases](const std::vector<std::string> &names, const std::vector<std::string> &values) {
		for (const auto &name : names) {
			for (const auto &value : values) cases.push_back({name + " ="s + value, name + " = "s + value + "\n"s, {}});
		}
	});
	add({"Port", "Threads", "OpenCLPlatform", "OpenCLDevice", "OpenCLGPURestartLimit", "GeneratePrimeTableFileUpTo", "SieveWorkers", "SieveBits", "SieveIterations", "DifficultyOffset", "TupleLengthMin",
		"BenchmarkPrimeCountLimit", "APIPort"}, {"", "x", "-1", "12x", "+7", "2.9", "70000", "3000000000", "5000000000", "99999999999999999999"});
	add({"RestartDifficultyFactor", "RefreshInterval", "StatsAverageInterval", "Difficulty", "BenchmarkBlockInterval", "BenchmarkTimeLimit"}, {"", "x", "-1", "0", "1.5x", ".5", "1e3", "1e10", "1e999", "nan"});
	add({"TLSVerify", "OpenCLDataErrorRecovery", "OpenCLProgramCache", "OpenCLProgramBuildAhead", "BenchmarkNetworkOffsets", "RawOutput", "AsciiBorders", "LogDebug", "KeepRunning"}, {"", "Yes", "No", "yes", "no", "Yes "});
	add({"ConstellationPattern", "PrimorialOffsets"}, {"", "0,2,4", "0 2 , 4", "0, 2, x, 4", "0, -2", "1, 99999999999999999999, 3"});
	add({"Rules"}, {"", "a,b", " a ,, b c "});
	add({"Mode"}, {"", "Pool", "Solo", "Search", "Benchmark", "pool", "Pool "});
	add({"ComputeBackend"}, {"", "CPU", "OpenCL", "GPU"});
	add({"CPUFermat"}, {"", "Auto", "GMP", "IFMA", "gmp"});
	add({"CPUSieveISA"}, {"", "Auto", "SSE2", "AVX", "AVX2", "AVX512", "SSE"});
	add({"DevFee"}, {"", "0", "2.5", "5%", "100", "101", "-1", "x"});
	return cases;
}

std::string load(const std::filesystem::path &path) {
	std::ifstream file(path, std::ios::binary);
	return std::string(std::istreambuf_iterator<char>(file), {});
}

std::string print(const std::string &name, const Read &read, const std::vector<std::string> &defaults) {
	std::string out("== "s + name + (read.ok ? "\n"s : " (waveMiner stops)\n"s));
	for (const auto &line : read.options) {
		if (std::find(defaults.begin(), defaults.end(), line) == defaults.end()) out += line + "\n"s;
	}
	std::istringstream messages(read.messages);
	for (std::string line ; std::getline(messages, line) ; ) out += "> "s + line + "\n"s;
	return out;
}
}

int main(int argc, char **argv) {
	const std::filesystem::path repository(argc > 1 ? argv[1] : "."), written("settings-check.conf");
	std::cin.setstate(std::ios::eofbit); // The miner must not wait for the Enter key
	std::vector<std::string> defaults;
	std::string given;
	for (const auto &c : cases()) {
		std::filesystem::remove(written);
		if (!c.file.empty()) std::ofstream(written, std::ios::binary) << c.file;
		std::vector<std::string> arguments{written.string()};
		arguments.insert(arguments.end(), c.arguments.begin(), c.arguments.end());
		const Read result(read(arguments));
		given += print(c.name, result, defaults);
		if (defaults.empty()) defaults = result.options;
	}
	std::string failures;
	for (const auto &entry : std::filesystem::directory_iterator(repository/"examples")) {
		if (entry.path().extension() != ".conf") continue;
		const Read result(read({entry.path().string()}));
		if (!result.ok || !result.messages.empty()) failures += entry.path().filename().string() + ": "s + result.messages + "\n"s;
	}
	// Reads reference.conf again with all its settings enabled. A line with a setting is "# Key = value". An
	// explanation can follow after two spaces.
	std::istringstream reference(load(repository/"examples"/"reference.conf"));
	std::ofstream settings(written);
	const std::regex setting("# (\\w+) =(| [^ ]+(?: [^ ]+)*)(?:  .*)?");
	size_t count(0);
	for (std::string line ; std::getline(reference, line) ; ) {
		std::smatch match;
		if (!std::regex_match(line, match, setting)) continue;
		settings << match[1] << " =" << match[2] << "\n";
		count++;
	}
	settings.close();
	const Read all(read({written.string()}));
	std::filesystem::remove(written);
	if (count < 60 || !all.messages.empty()) failures += "The reference: "s + std::to_string(count) + " settings read\n"s + all.messages;
	for (const auto &line : all.options) {
		if (std::find(defaults.begin(), defaults.end(), line) == defaults.end() && line != "openCLDevices = All" && line != "openCLDeviceSet = true" && line.rfind("per GPU: ", 0) != 0)
			failures += "The reference's default is not the miner's: "s + line + "\n"s;
	}
	flushConsole();
	if (argc > 3 && std::string(argv[2]) == "--print") {
		std::ofstream(argv[3], std::ios::binary) << given;
		return 0;
	}
	std::istringstream expected(load(repository/"tests"/"settings_expected.txt")), now(given);
	std::string wanted, got, name;
	while (static_cast<bool>(std::getline(expected, wanted)) | static_cast<bool>(std::getline(now, got))) {
		if (wanted.rfind("== ", 0) == 0) name = wanted;
		if (wanted != got) {
			failures += name + ": expected '"s + wanted + "', got '"s + got + "'\n"s;
			break;
		}
		wanted.clear();
		got.clear();
	}
	if (!failures.empty()) {
		std::cerr << "FAIL settings: " << failures;
		return 1;
	}
	std::cout << "PASS settings: every case as expected, the examples give no message, the reference lists the defaults\n";
	return 0;
}
