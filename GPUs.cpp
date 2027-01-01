// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

#include "GPUs.hpp"
#include <algorithm>
#include <cstdlib>
#include <set>
#include <stdexcept>
#include "GPUSettings.hpp"
#include "main.hpp"

// The name of the GPU without "AMD Radeon " or "Radeon ", or its gfx target if it has no name.
static std::string shortName(const OpenCL::DeviceInfo &device) {
	const std::string name(device.boardName.empty() ? device.name : device.boardName);
	for (const auto &brand : {"AMD Radeon "s, "Radeon "s}) {
		if (name.rfind(brand, 0) == 0) return name.substr(brand.size());
	}
	return name;
}

void GPUs::select(Options &options) {
	if (!options.miningConfig.openCL) return;
	_devices = OpenCL::devices();
	// For tests only. With WAVEMINER_TEST_CPU_DEVICES=1, the miner uses the OpenCL devices of the CPU (PoCL) as if they
	// were GPUs. If WAVEMINER_TEST_SYSFS (Sysfs.hpp) is also set, they have the PCI addresses 01:00.0, 02:00.0 and so on.
	const char *test(std::getenv("WAVEMINER_TEST_CPU_DEVICES"));
	if (test && test == "1"s) {
		for (auto &device : _devices) device.gpu = true;
		if (std::getenv("WAVEMINER_TEST_SYSFS")) {
			for (size_t i(0) ; i < _devices.size() ; i++) _devices[i].pci = OpenCL::PciLocation{0, static_cast<uint32_t>(i + 1), 0, 0};
		}
		OpenCL::numberGPUs(_devices);
		options.miningConfig.openCLAllowCpuForTesting = true;
	}
	GPUSensors::readFreeMemory(_devices); // At this point, because the tables of the miner later use most of the memory
	const std::vector<std::string> lines(configure(options));
	const auto &gpus(options.miningConfig.gpus);
	logger.log("The miner uses "s + std::to_string(gpus.size()) + (gpus.size() == 1 ? " GPU"s : " GPUs"s) + ":\n"s);
	for (const auto &line : lines) logger.log("\t"s + line + "\n"s);

	for (const auto &gpu : gpus) {
		_selected.push_back(*std::find_if(_devices.begin(), _devices.end(), [&gpu](const auto &device) {return device.platform == gpu.openCLPlatform && device.device == gpu.openCLDevice;}));
		_selected.back().gpuNumber = gpu.gpuNumber;
		_gpus.push_back({*gpu.gpuNumber, shortName(_selected.back()), {}, {}});
	}
	_sensors = std::make_unique<GPUSensors>(_selected);
	for (size_t i(0) ; i < _gpus.size() ; i++) logger.log("\tGPU "s + std::to_string(_gpus[i].number) + " sensors: "s + _sensors->description(i) + "\n"s);
	_sensors->start(options.refreshInterval);
	try {tune(options);}
	catch (const std::exception &e) {logger.log(e.what() + "\n"s, MessageType::WARNING);} // They then mine without tuning
}

std::vector<std::string> GPUs::configure(Options &options) const {
	const bool anyVendor(options.miningConfig.openCLAllowCpuForTesting);
	const auto selection(GPUSettings::select(options.miningConfig, _devices, options.openCLDevices, options.openCLDeviceSet, options.gpuSettings, anyVendor));
	std::string errors(selection.errors);
	GPUTuning::requests(options.gpuSettings, selection.gpus.size(), errors);
	if (!errors.empty()) throw std::runtime_error(errors.substr(0, errors.find_last_not_of('\n') + 1));
	options.miningConfig.gpus = selection.gpus;
	for (const auto &warning : selection.warnings) logger.log(warning + "\n"s, MessageType::WARNING);
	return selection.lines;
}

void GPUs::tune(const Options &options) {
	std::string errors;
	const auto requests(GPUTuning::requests(options.gpuSettings, _gpus.size(), errors));
	const bool any(std::any_of(requests.begin(), requests.end(), [](const auto &request) {return request.any();}));
	auto backend(any ? GPUTuning::backend(_selected) : nullptr);
	std::lock_guard<std::mutex> lock(_tuningMutex);
	_restoreTuning();
	_tuning.reset();
	if (!any) return;
	const std::vector<std::string> names(_tuningNames());
	for (size_t i(0) ; i < _gpus.size() ; i++) {
		if (requests[i].any()) logger.log("\t"s + names[i] + " tuning: "s + requests[i].text() + " (the miner sets this after the start)\n"s);
	}
	_tuning = std::make_unique<GPUTuning::Session>(std::move(backend), requests, names);
}

void GPUs::checkTuning(const std::map<std::string, std::string> &gpuSettings) const {
	std::string errors;
	const auto requests(GPUTuning::requests(gpuSettings, _gpus.size(), errors));
	const auto backend(errors.empty() ? GPUTuning::backend(_selected) : nullptr);
	if (backend) errors = GPUTuning::refusals(*backend, requests, _tuningNames());
	if (!errors.empty()) throw std::runtime_error(errors + "The miner did not change the settings"s);
}

std::vector<std::string> GPUs::_tuningNames() const {
	std::vector<std::string> names;
	for (const auto &gpu : _gpus) names.push_back("GPU "s + std::to_string(gpu.number));
	return names;
}

std::vector<std::string> GPUs::applyTuning(const Core::Instance &miner) {
	std::lock_guard<std::mutex> lock(_tuningMutex);
	if (!_tuning) return {};
	const auto lines(_tuning->apply([&miner](const size_t gpu) {return miner.gpuStopped(gpu).has_value();}));
	if (lines.empty()) return {};
	logger.log("GPU tuning ("s + _tuning->backendName() + "). The miner restores the previous values when it stops:\n"s);
	for (const auto &line : lines) logger.log("\t"s + line + "\n"s);
	if (_tuning->applied()) {
		logger.log("After "s + GPUTuning::leftBy + ", the GPU can still have this tuning. To reset it, "s + GPUTuning::resetHint + ".\n"s, MessageType::WARNING);
		_checkTuningAt = std::chrono::steady_clock::now() + std::chrono::seconds(5);
	}
	return lines;
}

std::vector<std::string> GPUs::changedTuning() {
	std::lock_guard<std::mutex> lock(_tuningMutex);
	if (!_tuning || !_checkTuningAt || std::chrono::steady_clock::now() < *_checkTuningAt) return {};
	_checkTuningAt.reset();
	return _tuning->changed();
}

static void logRestored(const GPUTuning::Session::Restored &restored) {
	for (const auto &[worked, line] : restored) logger.log(line + "\n"s, worked ? MessageType::NORMAL : MessageType::ERROR);
}

void GPUs::restoreStoppedTuning(const Core::Instance &miner) {
	std::lock_guard<std::mutex> lock(_tuningMutex);
	for (size_t i(0) ; _tuning && i < _gpus.size() ; i++) {
		if (miner.gpuStopped(i)) logRestored(_tuning->restore(i));
	}
}

void GPUs::restoreTuning() {
	std::lock_guard<std::mutex> lock(_tuningMutex);
	_restoreTuning();
}

void GPUs::_restoreTuning() {
	if (_tuning) logRestored(_tuning->restoreAll());
}

void GPUs::startStats(Core::Instance &miner) {
	for (size_t i(0) ; i < _gpus.size() ; i++) {
		_gpus[i].start = _gpus[i].last = Telemetry::snapshot(miner, i);
		_gpus[i].rLevel = 0;
	}
}

void GPUs::shiftStats(const std::chrono::steady_clock::duration &downtime) {
	for (auto &gpu : _gpus) {
		gpu.start.time += downtime;
		gpu.last.time += downtime;
	}
}

std::vector<Display::GPU> GPUs::names() const {
	std::vector<Display::GPU> entries(_gpus.size());
	for (size_t i(0) ; i < _gpus.size() ; i++) {
		entries[i].number = _gpus[i].number;
		entries[i].name = _gpus[i].name;
	}
	return entries;
}

std::vector<Display::GPU> GPUs::entries(Core::Instance &miner, const std::vector<GPUSensors::Reading> &readings, const std::optional<Telemetry::ShareRule> &rule) {
	std::vector<Display::GPU> entries(names());
	for (size_t i(0) ; i < _gpus.size() ; i++) {
		if (rule) {
			const Telemetry::Snapshot now(Telemetry::snapshot(miner, i));
			if (!Telemetry::continues(_gpus[i].last, now)) _gpus[i].start = _gpus[i].last = now;
			const Telemetry::Rates rates(Telemetry::measure(_gpus[i].last, now, *rule));
			if (miner.gpuPaused(i)) _gpus[i].start.time += now.time - _gpus[i].last.time; // The average excludes the pause
			_gpus[i].last = now;
			entries[i].candidatesPerSecond = rates.candidatesPerSecond;
			if (rates.enoughPrimes) entries[i].blocksPerDay = rates.blocksPerDay;
		}
		entries[i].paused = miner.gpuPaused(i);
		if (const auto reason = miner.gpuStopped(i)) entries[i].stopped = reason->empty() ? "no reason given"s : *reason;
		if (i >= readings.size()) continue;
		entries[i].edge = readings[i].edge;
		entries[i].hotspot = readings[i].hotspot;
		entries[i].power = readings[i].power;
		entries[i].chipPower = readings[i].powerKind == GPUSensors::Reading::Power::Chip;
	}
	return entries;
}

std::vector<std::string> GPUs::checkRatios(const Core::Instance &miner, std::vector<Display::GPU> &entries, const double difficulty) {
	std::vector<std::string> lines;
	for (size_t i(0) ; i < _gpus.size() ; i++) {
		GPU &gpu(_gpus[i]);
		const Telemetry::Ratios ratios(Telemetry::ratios(gpu.start, gpu.last));
		const std::optional<double> expected(Telemetry::expectedRatio(difficulty, miner.primeTableLimit(i)));
		entries[i].r = ratios.effective;
		entries[i].rLevel = Telemetry::ratioLevel(ratios, expected, std::chrono::duration<double>(gpu.last.time - gpu.start.time).count());
		if (entries[i].rLevel <= gpu.rLevel) continue;
		gpu.rLevel = entries[i].rLevel;
		lines.push_back("GPU "s + std::to_string(gpu.number) + " finds fewer primes than expected. Its r is "s + Core::doubleToString(*ratios.effective, 2) + ", but the expected r is "s + Core::doubleToString(*expected, 2)
			+ " for a prime table up to "s + Telemetry::limitStr(miner.primeTableLimit(i)) + " (+"s + Telemetry::percent(*ratios.effective / *expected - 1.) + ")"s);
	}
	return lines;
}

std::optional<double> GPUs::expectedRatio(const Core::Instance &miner, const double difficulty) const {
	// The limit of each table, and the candidates that its GPU tested since the start.
	std::vector<std::pair<uint64_t, uint64_t>> tables;
	for (size_t i(0) ; i < _gpus.size() ; i++) {
		const auto tested([](const Telemetry::Snapshot &snapshot) {return snapshot.tuples.empty() ? 0 : snapshot.tuples[0];});
		tables.push_back({miner.primeTableLimit(i), tested(_gpus[i].last) - tested(_gpus[i].start)});
	}
	if (tables.empty()) tables.push_back({miner.primeTableLimit(), 0});
	return Telemetry::expectedRatio(difficulty, tables);
}

std::string GPUs::tableLimits(const Core::Instance &miner) const {
	if (_gpus.empty()) return Telemetry::limitStr(miner.primeTableLimit());
	std::set<uint64_t> limits;
	for (size_t i(0) ; i < _gpus.size() ; i++) limits.insert(miner.primeTableLimit(i));
	return Telemetry::limitStr(*limits.begin()) + (limits.size() > 1 ? " to "s + Telemetry::limitStr(*limits.rbegin()) : ""s);
}

std::vector<std::string> GPUs::averages(Core::Instance &miner, const Telemetry::ShareRule &rule) const {
	std::vector<std::string> lines;
	for (size_t i(0) ; _gpus.size() > 1 && i < _gpus.size() ; i++)
		lines.push_back("GPU "s + std::to_string(_gpus[i].number) + " average: "s + Telemetry::format(Telemetry::measure(_gpus[i].start, Telemetry::snapshot(miner, i), rule)));
	return lines;
}
