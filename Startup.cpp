// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

#include "Startup.hpp"
#include <algorithm>
#include <cmath>
#include <curl/curl.h>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include "GPUSensors.hpp"
#include "GPUTuning.hpp"
#include "Riecoin.hpp"
#include "main.hpp"

int listOpenCLDevices() {
	try {
		auto devices(OpenCL::devices());
		GPUSensors::readFreeMemory(devices);
		std::vector<OpenCL::DeviceInfo> gpus;
		std::copy_if(devices.begin(), devices.end(), std::back_inserter(gpus), [](const auto &device) {return device.gpuNumber.has_value();});
		GPUSensors sensors(gpus);
		const auto readings(sensors.read());
		const auto tuning(GPUTuning::backend(gpus));
		size_t gpu(0);
		for (const auto &device : devices) {
			if (device.gpuNumber)
				std::cout << "GPU " << *device.gpuNumber << ": " << device.boardName << ", PCI " << (device.pci ? device.pci->text() : "unknown"s)
					<< ", " << device.computeUnits << " compute units, " << Core::doubleToString(static_cast<double>(device.globalMemory)/1073741824., 2)
					<< " GiB" << (device.freeMemory ? " ("s + Core::doubleToString(static_cast<double>(*device.freeMemory)/1073741824., 2) + " free)"s : ""s)
					<< ", " << device.localMemory/1024 << " KiB local memory\n";
			std::cout << "Platform " << device.platform << ", device " << device.device << ": " << device.name << " | "
				<< (device.gpu ? "GPU"s : "CPU/other (test only)"s) << (device.sameAs ? ", the same as GPU "s + std::to_string(*device.sameAs) : ""s) << "\n  "
				<< device.platformName << " | " << device.version << " | driver " << device.driver << "\n  " << device.capabilities() << "\n";
			if (!device.gpuNumber) continue;
			std::string why;
			const auto table(tuning ? tuning->read(gpu, why) : std::nullopt);
			std::cout << "  Auto: " << OpenCL::autoSettings(device, Core::pipelineOptions({})).text() << "\n"
				<< "  Sensors" << (sensors.source(gpu).empty() ? ": "s + sensors.description(gpu) : " ("s + sensors.source(gpu) + "): "s + readings[gpu].text()) << "\n"
				<< "  Tuning" << (tuning ? " ("s + tuning->name() + ")"s : ""s) << ": " << (table ? GPUTuning::describe(*table, readings[gpu].memoryClock) : "none ("s + why + ")"s) << "\n";
			gpu++;
		}
		if (devices.empty()) std::cerr << "waveMiner did not find an OpenCL device. Install the OpenCL driver of your GPU.\n";
		return devices.empty() ? 1 : 0;
	}
	catch (const std::exception &e) {
		std::cerr << e.what() << "\n";
		return 1;
	}
}

int resetGPUTuning() {
	const auto tuning(GPUTuning::backend());
	const auto lines(GPUTuning::reset(*tuning));
	for (const auto &line : lines) std::cout << line << "\n";
	if (lines.empty()) std::cout << "waveMiner did not find an AMD GPU\n";
	return 0;
}

int showHelp() {
	logger.log("Usage: waveMiner [settings file] [settings]\n"
	           "If you do not specify a settings file, waveMiner reads waveMiner.conf.\n"
	           "In the file, enter one setting on each line, as Key = Value.\n"
	           "On the command line, use quotes if a setting contains spaces.\n"
	           "The settings on the command line override those in the file.\n"
	           "README.md and examples/reference.conf explain all settings. The folder examples/ has files that you can copy.\n"
	           "Examples:\n"
	           "\twaveMiner\n"
	           "\twaveMiner Benchmark.conf\n"
	           "\twaveMiner SoloMining.conf GPUPowerLimit=-10 \"RefreshInterval = 10\"\n"
	           "\twaveMiner none Mode=Pool Host=mining.example.com Port=5000 Username=username.worker Password=password\n"
	           "\t\tMines without a settings file. There must be no file with the name \"none\".\n"
	           "\twaveMiner --list-opencl-devices\n"
	           "\t\tShows the GPUs and the values that Auto selects for them.\n"
	           "\twaveMiner --reset-gpu-tuning\n"
	           "\t\tSets the clocks, the power limit and the fan of all AMD GPUs to the defaults of the driver.\n"s);
	waitForUser();
	return 0;
}

int writePrimeTable(const uint64_t limit) {
	logger.log("waveMiner calculates the primes up to "s + std::to_string(limit) + " and saves them in "s + primeTableFile + "...\n"s);
	const std::vector<uint64_t> primes(Core::generatePrimeTable(limit));
	std::ofstream file(primeTableFile, std::ios::binary);
	file.write(reinterpret_cast<const char*>(primes.data()), static_cast<std::streamsize>(primes.size()*sizeof(primes[0])));
	file.close();
	if (file) logger.log(std::to_string(primes.size()) + " primes saved. To mine, remove GeneratePrimeTableFileUpTo from your settings.\n"s, MessageType::SUCCESS);
	else logger.log("waveMiner could not write the file "s + primeTableFile + "\n"s, MessageType::ERROR);
	return 0;
}

static std::string memoryStr(const double bytes) {
	if (bytes < 1.) return "unknown"s;
	const std::vector<std::string> units{"MiB", "GiB", "TiB"};
	double size(bytes/1048576.);
	size_t unit(0);
	for ( ; size > 1024. && unit + 1 < units.size() ; unit++) size /= 1024.;
	return Core::doubleToString(size, 3) + " "s + units[unit];
}

static std::string bestInstructions() {
	if (Core::sysInfo.hasAVX512()) return CPUFermat::ifmaSupported() ? "AVX-512 with IFMA"s : "AVX-512"s;
	return Core::sysInfo.hasAVX2() ? "AVX2"s : Core::sysInfo.hasAVX() ? "AVX"s : "none"s;
}

static std::string version(const int major, const int minor, const int patch) {
	return std::to_string(major) + "."s + std::to_string(minor) + "."s + std::to_string(patch);
}

void logProgram() {
	logger.log(versionString ", Riecoin GPU miner by ziiip and contributors\n"
	           "Started as a fork of rieMiner by Pttn: https://riecoin.xyz/rieMiner\n"
	           "Free software under the GNU GPL version 3 or later, with no warranty. See COPYRIGHT and LICENSE.\n"
	           "Riecoin Whitepaper: https://riecoin.xyz/Whitepaper\n"
	           "For help, run: waveMiner help\n"s);
	logger.hr();
	logger.log(
#ifdef __clang__
	           "Clang "s + __clang_version__
#else
	           "G++ "s + version(__GNUC__, __GNUC_MINOR__, __GNUC_PATCHLEVEL__) + " - https://gcc.gnu.org/"s
#endif
	           + "\nGMP "s + version(__GNU_MP_VERSION, __GNU_MP_VERSION_MINOR, __GNU_MP_VERSION_PATCHLEVEL) + " - https://gmplib.org/\n"s
	           + "Curl "s + LIBCURL_VERSION + " - https://curl.haxx.se/\n"s
	           + "NLohmann Json "s + version(NLOHMANN_JSON_VERSION_MAJOR, NLOHMANN_JSON_VERSION_MINOR, NLOHMANN_JSON_VERSION_PATCH) + " - https://json.nlohmann.me/\n"s);
	logger.hr();
	const std::string architecture(Core::sysInfo.getCpuArchitecture());
	logger.log("Built for "s + Core::sysInfo.getOs() + " on "s + architecture + "\n"s
	           + "Processor: "s + Core::sysInfo.getCpuBrand() + (architecture == "x64" ? ", best SIMD instructions: "s + bestInstructions() : ""s) + "\n"s
	           + "Memory: "s + memoryStr(static_cast<double>(Core::sysInfo.getPhysicalMemory())) + "\n"s);
	logger.hr();
}

void startLog(const Options &options, const std::string &messages) {
	logger.display().setRaw(options.rawOutput);
	logger.display().setAsciiBorders(options.asciiBorders);
	if (options.logDebug) logger.log("Debug file: "s + logger.startDebugFile() + " (to disable it, set LogDebug = No)\n"s);
	else logger.noDebugFile();
	if (!messages.empty()) logger.log(messages, MessageType::WARNING);
}

static void logBenchmark(const Options &options) {
	logger.log("Benchmark Mode at difficulty "s + Core::doubleToString(options.difficulty) + "\n"s);
	if (options.benchmarkBlockInterval > 0.) logger.log("\tBlock interval: "s + Core::doubleToString(options.benchmarkBlockInterval) + " s\n"s);
	if (options.benchmarkTimeLimit > 0.) logger.log("\tTime limit: "s + Core::doubleToString(options.benchmarkTimeLimit) + " s\n"s);
	if (options.benchmarkPrimeCountLimit > 0) logger.log("\tPrime (1-tuple) count limit: "s + std::to_string(options.benchmarkPrimeCountLimit) + "\n"s);
	if (options.benchmarkNetworkOffsets) logger.log("\tOffsets: network width (Difficulty - 264 bits, as pools and nodes allow)\n"s);
}

static void logSearch(const Options &options) {
	const double digits(options.difficulty*std::log10(2.)), exponent(std::floor(digits));
	logger.log("Search Mode at difficulty "s + Core::doubleToString(options.difficulty) + " (numbers around "s + Core::doubleToString(std::pow(10., digits - exponent)) + "*10^"s
		+ Core::doubleToString(exponent) + ") - Good luck!\n"s);
}

// The dev fee: its percentage, its recipient and how to disable it.
static std::string devFeeStr(const Options &options) {
	const bool solo(options.mode == "Solo");
	const std::string percent(DevFee::percentStr(options.devFee));
	const auto exempt([](const Server &server) {return DevFee::exempt(server.host, server.port);});
	if (!solo && exempt(options.servers[0])) return "Dev fee: none, because your first pool is on "s + DevFee::exemptDomain + "\n"s;
	if (options.devFee <= 0.) return "Dev fee: off (DevFee = 0)\n"s;
	return "Dev fee: "s + percent + (solo ? "%. Each block pays this part of its reward to the developer of waveMiner, at "s + DevFee::address
		: "%. For "s + percent + " minutes of every 100, the miner mines for the developer of waveMiner. It uses the pool "s + DevFee::poolHost + ":"s + std::to_string(DevFee::poolPort) + " with the username "s
			+ DevFee::poolUsername() + (std::any_of(options.servers.begin(), options.servers.end(), exempt) ? ". There is no dev fee while the miner uses a pool on "s + DevFee::exemptDomain : ""s)) + ". To disable the dev fee, set DevFee = 0.\n"s;
}

// Returns the proxy address without the user name and the password, so that the log does not show them.
static std::string withoutLogin(std::string proxy) {
	const size_t scheme(proxy.find("://")), start(scheme == std::string::npos ? 0 : scheme + 3), at(proxy.rfind('@'));
	if (at != std::string::npos && at >= start) proxy.replace(start, at + 1 - start, "(login hidden)@");
	return proxy;
}

static void logServers(const Options &options) {
	const bool solo(options.mode == "Solo");
	const size_t count(options.servers.size());
	logger.log((solo ? "Solo mining with "s : "Pool mining with "s) + (count == 1 ? (solo ? "this node"s : "this pool"s) : "these "s + std::to_string(count) + (solo ? " nodes"s : " servers"s) + ", in the order of priority"s) + ":\n"s);
	for (size_t i(0) ; i < count ; i++) {
		const Server &server(options.servers[i]);
		const bool unchecked(server.tls && !server.tlsVerify && server.tlsPin.empty());
		std::string line("\t"s + (count > 1 ? std::to_string(i + 1) + ". "s : ""s) + server.str());
		if (server.tls) line += unchecked ? ", TLS without a check of the certificate (TLSVerify = No)"s : server.tlsPin.empty() ? ", TLS"s : ", TLS with the pinned key "s + server.tlsPin;
		if ((solo || server.node) && !server.cookie.empty()) line += ", cookie "s + server.cookie;
		else line += ", username "s + server.username + ", password length "s + std::to_string(server.password.size());
		if (server.node) line += " (solo mining when no pool answers)"s;
		logger.log(line + "\n"s, unchecked ? MessageType::WARNING : MessageType::NORMAL);
	}
	if (!options.proxy.empty()) logger.log("Proxy: "s + withoutLogin(options.proxy) + "\n"s);
}

static bool logPayout(const Options &options) {
	if (options.payoutAddress.empty()) { // There is no default, because blocks must pay the user
		logger.log("PayoutAddress is not set. For solo mining, set it to your Riecoin address, which starts with ric1p or ric1q.\n"s, MessageType::ERROR);
		return false;
	}
	logger.log("Payout address: "s + options.payoutAddress + "\n"s);
	const std::optional<Riecoin::Address> payout(Riecoin::decodeAddress(options.payoutAddress));
	if (!payout) {
		logger.log("The payout address is invalid. Check PayoutAddress. A Riecoin address starts with ric1p or ric1q.\n"s, MessageType::ERROR);
		return false;
	}
	logger.log("ScriptPubKey:   "s + Riecoin::hex(payout->script) + "\n"s);
	if (!options.rules.empty()) logger.log("Consensus Rules: "s + Core::formatContainer(options.rules) + "\n"s);
	return true;
}

// Returns the first setting that still has a value from the example files, for example YOUR_RIECOIN_ADDRESS, with its value.
static std::optional<std::pair<std::string, std::string>> placeholder(const Options &options) {
	std::vector<std::pair<std::string, std::string>> values{{"PayoutAddress", options.payoutAddress}};
	for (const auto &server : options.servers)
		values.insert(values.end(), {{"Host", server.host}, {"Username", server.username}, {"Password", server.password}});
	for (const auto &value : values)
		if (value.second.rfind("YOUR_", 0) == 0) return value;
	return std::nullopt;
}

bool logMode(const Options &options) {
	if (options.mode == "Benchmark") logBenchmark(options);
	else if (options.mode == "Search") logSearch(options);
	else {
		logServers(options);
		for (const auto &server : options.servers) {
			if (server.port == 0) {
				logger.log("The server "s + server.host + " has the port 0. Add the port to Host, or set Port below Host. Then start the miner again.\n"s, MessageType::ERROR);
				return false;
			}
		}
		if (const auto setting = placeholder(options)) {
			logger.log(setting->first + " has the example value "s + setting->second + ", and the miner cannot mine with it. Replace it with your own value in the settings file. Then start the miner again.\n"s, MessageType::ERROR);
			return false;
		}
		const bool nodes(std::any_of(options.servers.begin(), options.servers.end(), [](const Server &server) {return server.node;}));
		if ((options.mode == "Solo" || nodes) && !logPayout(options)) return false;
		logger.log(devFeeStr(options), MessageType::BOLD);
		if (options.difficultyOffset > 0) logger.log("Difficulty Offset "s + std::to_string(options.difficultyOffset) + " (+ "s + std::to_string(32*options.difficultyOffset) + ")\n"s);
		logger.log("The miner retunes when the difficulty changes by a factor of "s + Core::doubleToString(options.restartDifficultyFactor) + "\n"s);
	}
	if (options.refreshInterval > 0.)
		logger.log("Stats: rates over the last "s + Core::doubleToString(options.refreshInterval) + " s"s
			+ (options.statsAverageInterval > 0. ? ", averages since the start every "s + Core::doubleToString(options.statsAverageInterval) + " s"s : ""s) + "\n"s);
	return true;
}
