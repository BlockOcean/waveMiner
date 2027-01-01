// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

// The GPUs that mine together, with their settings, sensors, tuning and statistics. The GPUs have the order of
// Core::Configuration::gpus. There are no GPUs when the CPU mines.
#ifndef HEADER_GPUs_hpp
#define HEADER_GPUs_hpp

#include <chrono>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>
#include "Display.hpp"
#include "GPUSensors.hpp"
#include "GPUTuning.hpp"
#include "Settings.hpp"
#include "Telemetry.hpp"

class GPUs {
	struct GPU {
		uint16_t number; // The number in --list-opencl-devices
		std::string name; // Without the brand, for example "RX 5700 XT"
		Telemetry::Snapshot start, last; // For the averages, and for the rates since the last refresh
		uint8_t rLevel{0}; // The highest level that the miner logged
	};
	std::vector<GPU> _gpus;
	std::vector<OpenCL::DeviceInfo> _devices, _selected; // All devices found at the start, and the selected GPUs
	std::unique_ptr<GPUSensors> _sensors; // A separate thread reads them
	std::mutex _tuningMutex; // Necessary because Ctrl+C restores the tuning from a separate thread
	std::unique_ptr<GPUTuning::Session> _tuning; // Empty if no GPU has a tuning setting
	std::optional<std::chrono::steady_clock::time_point> _checkTuningAt; // When to check the applied tuning, or empty
	void _restoreTuning();
	std::vector<std::string> _tuningNames() const; // "GPU 0", ...
public:
	// If one of the next three functions fails, it throws std::runtime_error with the reason and does not change the
	// settings.
	// Selects the GPUs once, at the start, and logs them with their settings (configure), sensors and tuning (tune).
	void select(Options &options);
	// Verifies options.gpuSettings and stores the settings of the GPUs in options.miningConfig for the next start of
	// the miner. This is also permitted during mining, if the GPUs stay the same. Returns the lines that show the
	// settings of each GPU.
	std::vector<std::string> configure(Options &options) const;
	// Prepares the tuning in options.gpuSettings for applyTuning. configure must verify these values first. This is
	// also permitted during mining. The miner then first restores the values from before the previous tuning.
	void tune(const Options &options);
	// Throws an error with the reason if a GPU cannot accept the tuning in these settings, for example because a value
	// is out of range. It does not change the GPU.
	void checkTuning(const std::map<std::string, std::string> &gpuSettings) const;

	// Applies the tuning of each GPU after the GPU started. Returns one line for each GPU that has a tuning. The miner
	// restores the previous values when the GPU stops, at exit and after Ctrl+C.
	std::vector<std::string> applyTuning(const Core::Instance&);
	// Checks the tuning once, 5 seconds after the miner applied it. Returns one line for each setting that another
	// program changed.
	std::vector<std::string> changedTuning();
	void restoreStoppedTuning(const Core::Instance&);
	void restoreTuning();

	std::vector<GPUSensors::Reading> readings() const {return _sensors ? _sensors->latest() : std::vector<GPUSensors::Reading>();}
	std::string sensorsStr(const std::vector<GPUSensors::Reading> &readings) const {return _sensors && _sensors->any() ? _sensors->text(readings) : ""s;}

	void startStats(Core::Instance&); // Starts the averages
	void shiftStats(const std::chrono::steady_clock::duration &downtime); // Leaves out a time without a connection
	std::vector<Display::GPU> names() const; // The entries of the dashboard before the miner starts
	// The entries of the dashboard, without the number of results. With `rule`, they have the rates since the previous
	// call.
	std::vector<Display::GPU> entries(Core::Instance&, const std::vector<GPUSensors::Reading>&, const std::optional<Telemetry::ShareRule> &rule = {});
	// Compares the r of each GPU since the start with the expected r for its prime table (Telemetry::ratioLevel). Call
	// it after entries(). It writes the r and the level to the entry of the GPU. It returns a line for the log when a
	// GPU reaches a higher level.
	std::vector<std::string> checkRatios(const Core::Instance&, std::vector<Display::GPU>&, double difficulty);
	// The expected r of all GPUs together, after a call of entries(). Each GPU has its own prime table. Without GPUs,
	// it is the expected r for the prime table of the CPU.
	std::optional<double> expectedRatio(const Core::Instance&, double difficulty) const;
	// The limits of the prime tables, for example "2^33" or "2^32 to 2^33".
	std::string tableLimits(const Core::Instance&) const;
	// "GPU n average: <the rates since the start>" for each GPU. The result is empty if fewer than two GPUs mine.
	std::vector<std::string> averages(Core::Instance&, const Telemetry::ShareRule&) const;
};

#endif
