// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

// The tuning of the GPUs: the power limit, the core clock, the memory clock and the fan of each GPU. As with the
// settings in GPUSettings, the user specifies one value for all GPUs or one value for each GPU. With Auto, the default,
// the miner does not change the GPU.
// After the OpenCL device of a GPU starts, the miner compares the values with the ranges that the driver reports. If
// all values are valid, the miner applies them and shows the values that the driver then reports. If not, the miner
// refuses the tuning of this GPU and shows the reason.
// The miner restores the previous values at exit, also after Ctrl+C, and when the GPU stops.
// The class Backend is the interface to the driver. On Windows, it uses Overdrive8 of AMD's ADL (ADL.hpp). On Linux, it
// uses the files of the amdgpu driver (AmdgpuTuning.hpp). The tests use a simulated driver.
#ifndef HEADER_GPUTuning_hpp
#define HEADER_GPUTuning_hpp

#include <algorithm>
#include <array>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>
#include "OpenCL.hpp"

namespace GPUTuning {
// The names of the settings. Each one accepts one value for each GPU, like GPUSettings::keys.
inline const std::array<const char*, 5> keys{"GPUPowerLimit", "GPUCoreClockMax", "GPUCoreClockOffset", "GPUMemoryClockMax", "GPUFan"};
inline bool perGPU(const std::string &key) {
	return std::find(keys.begin(), keys.end(), key) != keys.end();
}
// What can leave the tuning applied, and what resets it in addition to --reset-gpu-tuning.
#ifdef _WIN32
inline const std::string leftBy("a crash or a power failure"), otherReset("use Adrenalin (Performance, Tuning, Reset)");
#else
inline const std::string leftBy("a crash"), otherReset("restart the PC");
#endif
inline const std::string resetHint(otherReset + " or run waveMiner --reset-gpu-tuning");

// The tuning of one GPU. An empty value means Auto, and the miner then does not change the GPU.
struct Request {
	std::optional<int> powerLimit; // Change from the default of the GPU in %, as Adrenalin shows it
	// In MHz. The driver accepts either a maximum for the core clock or an offset (RDNA4).
	std::optional<int> coreClockMax, coreClockOffset;
	std::optional<int> memoryClockMax; // In MHz, as the driver counts them
	std::optional<int> fan; // A fixed speed in %, which Overdrive8 receives as a flat fan curve
	bool any() const {return powerLimit || coreClockMax || coreClockOffset || memoryClockMax || fan;}
	std::string text() const; // "GPUPowerLimit -10 %, GPUFan 60 %"
};
// Converts the values of the settings, as the user wrote them, to one request for each GPU. `errors` receives a message
// for each invalid value and for each list with an incorrect number of values. Errors stop the miner at the start.
// During mining, the miner then refuses the change.
std::vector<Request> requests(const std::map<std::string, std::string> &values, size_t gpus, std::string &errors);

// The Overdrive8 settings and features that the miner uses, from adl_defines.h of the ADL SDK (ADLOD8SettingId and
// ADLOD8FeatureControl).
namespace OD8 {
enum Setting : int {
	gfxclkFmax = 0, gfxclkFmin = 1, gfxclkFreq3 = 6, uclkFmax = 8, powerPercentage = 9, fanZeroRPMControl = 15,
	fanCurveTemperature1 = 19, fanCurveSpeed1 = 20, fanCurveSpeed5 = 28, // Temperature n at 17 + 2n, speed n at 18 + 2n
	uclkFmin = 34, optimizedPowerMode = 36, count = 77};
enum Feature : int {
	gfxclkLimits = 1 << 0, gfxclkCurve = 1 << 1, uclkMax = 1 << 2, powerLimit = 1 << 3, fanZeroRPM = 1 << 9, fanCurve = 1 << 13,
	optimizedGPUPowerMode = 1 << 16};
constexpr int fanCurvePoints = 5;
constexpr int manualPowerMode = 3; // The Overdrive8 sample of the SDK sets this power mode before it tunes a GPU
}

// The Overdrive8 settings of one GPU, as its driver reports them.
struct Table {
	struct Range {int minimum{0}, maximum{0}, initial{0};}; // initial: the default of the driver
	int capabilities{0}; // The bits of OD8::Feature
	// Features that the driver reports as not adjustable at present. The miner only shows them.
	int notAdjustable{0};
	std::vector<Range> ranges; // By setting
	std::vector<int> values; // The present values, by setting
	// True for the amdgpu driver of Linux. This driver has no capability bits, and `capabilities` then has the features
	// that its files support.
	bool amdgpu{false};
	// For each setting that the miner cannot set at present, the reason and the remedy, by the name of the setting
	// (Linux).
	std::map<std::string, std::string> obstacles;
	bool has(const int feature) const {return (capabilities & feature) == feature;}
	bool known(const int setting) const {return setting >= 0 && static_cast<size_t>(setting) < ranges.size() && static_cast<size_t>(setting) < values.size();}
};

// The interface to the driver. It has one entry for each GPU that the miner uses, in the same order. For a reset, it
// has one entry for each AMD GPU of the PC.
class Backend {
public:
	virtual ~Backend() = default;
	virtual std::string name() const = 0; // "ADL Overdrive8", "amdgpu"
	virtual size_t size() const = 0;
	virtual std::string card(size_t card) const = 0; // "AMD Radeon RX 5700 XT, PCI 03:00.0"
	// Returns an empty value and the reason if the GPU has no tuning.
	virtual std::optional<Table> read(size_t card, std::string &why) = 0;
	// Writes only these settings. The other settings do not change.
	virtual bool write(size_t card, const std::map<int, int> &values, std::string &why) = 0;
	// Resets these settings to the defaults of the driver, or all settings if the list is empty.
	virtual bool reset(size_t card, const std::vector<int> &settings, std::string &why) = 0;
};
// The backend of the operating system for these GPUs. It finds them by their PCI addresses.
std::unique_ptr<Backend> backend(const std::vector<OpenCL::DeviceInfo> &gpus);
// The backend of the operating system for all AMD GPUs of the PC, for a reset.
std::unique_ptr<Backend> backend();

// Returns the ranges and the present values for --list-opencl-devices, for example "GPUPowerLimit -50..50 % (now 0 %),
// ...". `memoryClock` is the memory clock in MHz that the sensors show. With it, the text can state how the value of
// Overdrive8 relates to this clock.
std::string describe(const Table &table, std::optional<double> memoryClock = std::nullopt);
// Returns one line with the reason for each GPU that cannot accept its request. The result is empty if all GPUs can
// accept their requests. The function does not write to the driver. `names` has the name of each GPU.
std::string refusals(Backend &backend, const std::vector<Request> &requests, const std::vector<std::string> &names);
// Resets all GPUs of the backend to the defaults of the driver. Returns one line with the changes for each GPU.
std::vector<std::string> reset(Backend &backend);

// The tuning of the GPUs during mining. It is thread-safe, because a signal handler can restore the values while the
// miner runs.
class Session {
public:
	// `requests` and `names` ("GPU 0") have one entry for each GPU, in the same order as the backend.
	Session(std::unique_ptr<Backend> backend, const std::vector<Request> &requests, const std::vector<std::string> &names);
	~Session(); // Restores each tuning that is still applied
	std::string backendName() const {return _backend->name();}
	// Applies the request of each GPU once. It does not apply the request if `skip` returns true for the GPU, because
	// the GPU stopped. Returns one line for each GPU with a request. The line has the previous values and the values
	// that the driver then reports. If the tuning is refused, the line has the reason, and the GPU keeps its previous
	// values.
	std::vector<std::string> apply(const std::function<bool(size_t)> &skip = {});
	bool applied() const; // True if the tuning of at least one GPU is applied
	std::vector<std::string> changed(); // One line for each applied setting that another program changed
	using Restored = std::vector<std::pair<bool, std::string>>; // Whether each restore was successful, and a line
	// Restores the values that GPU `gpu` had before the miner applied the tuning, because the GPU stopped. If the
	// driver controlled the fan with its automatic curve, it controls the fan again. A setting that another program
	// changed after the miner keeps its value. The result is empty if no tuning was applied to the GPU.
	Restored restore(size_t gpu);
	// Restores the values of all GPUs at exit or after a signal. After this, the miner cannot apply a tuning again.
	// Returns one line for each restored GPU.
	Restored restoreAll();
	struct Step { // One write to the driver, with settings of one feature
		std::string key;
		std::map<int, int> values;
	};
private:
	struct GPU {
		Request request;
		std::string name;
		bool tried{false}, applied{false};
		bool automaticFan{false}; // The driver controlled the fan before, and must control it again after a restore
		std::vector<Step> steps; // The applied steps
		std::map<int, int> original; // The previous values of the settings in `steps`
		std::optional<Table> set; // What the driver reported immediately after the miner applied the tuning
	};
	std::unique_ptr<Backend> _backend;
	std::vector<GPU> _gpus;
	mutable std::mutex _mutex;
	bool _closed{false};
	// Call it with _mutex locked. Returns true if the restore was successful, and a line.
	std::pair<bool, std::string> _restore(size_t gpu, const std::string &when);
};
}

#endif
