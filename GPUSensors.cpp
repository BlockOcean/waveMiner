// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

#include "GPUSensors.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <sstream>
#include "ADL.hpp"
#include "Sysfs.hpp"

using namespace std::string_literals;
using Sysfs::number;

// A reading as a whole number, for example "65", or "-" if the reading is empty.
static std::string whole(const std::optional<double> &value) {
	return value ? std::to_string(std::llround(*value)) : "-"s;
}

std::string GPUSensors::Reading::text() const {
	std::ostringstream vram;
	if (vramUsed) vram << std::fixed << std::setprecision(2) << static_cast<double>(*vramUsed)/1073741824.;
	else vram << "-";
	const std::string powerName(powerKind == Power::Chip ? "chip"s : (powerKind == Power::Board ? "board"s : "power"s));
	return "edge "s + whole(edge) + " C, hotspot "s + whole(hotspot) + " C, memory "s + whole(memory) + " C, fan "s + whole(fanPercent) + "% "s + whole(fanRPM) + " RPM, "s
		+ powerName + " "s + whole(power) + " W, core "s + whole(coreClock) + " MHz, memory "s + whole(memoryClock) + " MHz, VRAM "s + vram.str() + " GiB used"s;
}

std::string GPUSensors::Reading::temperature() const {
	if (hotspot) return "hotspot "s + whole(hotspot) + " C"s;
	if (edge) return "edge "s + whole(edge) + " C"s;
	return ""s;
}

#ifdef _WIN32
// The ADL declarations for the sensors. ADL.hpp names their source.
namespace Adl {
struct SingleSensorData { // ADLSingleSensorData
	int supported, value;
};
struct PMLogDataOutput { // ADLPMLogDataOutput
	int size;
	SingleSensorData sensors[256]; // ADL_PMLOG_MAX_SENSORS
};
static_assert(sizeof(PMLogDataOutput) == 2052, "ADL's ADLPMLogDataOutput takes 2052 bytes");
// The indexes from ADL_PMLOG_SENSORS. Clocks are in MHz, temperatures in °C, and power in W. asicPower is the power of
// the chip. boardPower is the power of the whole board, which newer GPUs report. The fan is in RPM, and in % of its
// maximum RPM. This percentage is not the value that the user sets in Adrenalin or Afterburner. An RX 5700 XT that is
// set to 50% reports 66%. Thus, the miner does not show it.
enum PMLogSensor {
	clockGFX = 1, clockMemory = 2, temperatureEdge = 8, temperatureMemory = 9, fanRPM = 14, fanPercentage = 15,
	asicPower = 23, temperatureHotspot = 27, boardPower = 73};
constexpr int pmLogUsed[] = {clockGFX, clockMemory, temperatureEdge, temperatureMemory, fanRPM, fanPercentage, asicPower, temperatureHotspot, boardPower};
// Overdrive 5 is the older interface. The temperature is in millidegrees, and the clocks are in units of 10 kHz.
struct Temperature { // ADLTemperature
	int iSize, iTemperature;
};
struct FanSpeedValue { // ADLFanSpeedValue
	int iSize, iSpeedType, iFanSpeed, iFlags;
};
constexpr int fanSpeedPercent = 1, fanSpeedRPM = 2; // ADL_DL_FANCTRL_SPEED_TYPE_PERCENT and _RPM
struct PMActivity { // ADLPMActivity
	int iSize, iEngineClock, iMemoryClock, iVddc, iActivityPercent, iCurrentPerformanceLevel, iCurrentBusSpeed, iCurrentBusLanes, iMaximumBusLanes, iReserved;
};
}

// ADL with the functions for the sensors.
struct GPUSensors::Library : Adl::Library {
	int (*pmLog)(Adl::Context, int, Adl::PMLogDataOutput*){nullptr};
	int (*vramUsage)(Adl::Context, int, int*){nullptr}; // The used memory of the GPU itself, in MB
	int (*temperature)(Adl::Context, int, int, Adl::Temperature*){nullptr};
	int (*fanSpeed)(Adl::Context, int, int, Adl::FanSpeedValue*){nullptr};
	int (*activity)(Adl::Context, int, Adl::PMActivity*){nullptr};
	Library() {
		load(pmLog, "ADL2_New_QueryPMLogData_Get");
		// ADL2_Adapter_VRAMUsage_Get is not suitable. On an idle RX 5700 XT, it reports about 13 GB more.
		load(vramUsage, "ADL2_Adapter_DedicatedVRAMUsage_Get");
		load(temperature, "ADL2_Overdrive5_Temperature_Get");
		load(fanSpeed, "ADL2_Overdrive5_FanSpeed_Get");
		load(activity, "ADL2_Overdrive5_CurrentActivity_Get");
	}
};
#else
struct GPUSensors::Library {};
#endif

GPUSensors::GPUSensors(const std::vector<OpenCL::DeviceInfo> &gpus, const std::optional<std::filesystem::path> &sysfs) {
	for (const auto &gpu : gpus) {
		Card card;
		card.number = gpu.gpuNumber;
		card.pci = gpu.pci;
		card.chipPower = gpu.name.rfind("gfx10", 0) == 0;
		_cards.push_back(card);
	}
#ifdef _WIN32
	if (!sysfs) { // ADL has the adapters of each GPU by PCI address
		_library = std::make_unique<Library>();
		Library &adl(*_library);
		const auto pmLogReads([&adl](int adapter) {
			Adl::PMLogDataOutput log{};
			if (!adl.pmLog || adl.pmLog(adl.context, adapter, &log) != Adl::ok) return false;
			return std::any_of(std::begin(Adl::pmLogUsed), std::end(Adl::pmLogUsed), [&log](int sensor) {return log.sensors[sensor].supported != 0;});
		});
		const auto overdrive5Reads([&adl](int adapter) {
			Adl::Temperature temperature{sizeof(Adl::Temperature), 0};
			return adl.temperature && adl.temperature(adl.context, adapter, 0, &temperature) == Adl::ok;
		});
		for (auto &card : _cards) {
			if (!card.pci) {
				card.where = "the PCI address is unknown"s;
				continue;
			}
			if (!adl.error.empty()) {
				card.where = adl.error;
				continue;
			}
			const std::vector<int> adapters(adl.adaptersAt(*card.pci));
			// Selects the first adapter of the GPU that reads the PMLog sensors. If there is none, it selects the first
			// adapter that reads the Overdrive 5 sensors.
			if (const auto adapter = std::find_if(adapters.begin(), adapters.end(), pmLogReads) ; adapter != adapters.end()) {
				card.source = "ADL PMLog"s;
				card.adapter = *adapter;
			}
			else if (const auto adapter = std::find_if(adapters.begin(), adapters.end(), overdrive5Reads) ; adapter != adapters.end()) {
				card.source = "ADL Overdrive5"s;
				card.adapter = *adapter;
			}
			if (adapters.empty())
				card.where = "ADL has no adapter at PCI "s + card.pci->text();
			else if (card.source.empty())
				card.where = "ADL cannot read sensors at PCI "s + card.pci->text();
			else
				card.where = "adapter "s + std::to_string(card.adapter);
		}
		return;
	}
#endif
	// On Linux, and in tests that specify a folder, the readings come from the hwmon folder of the GPU.
	for (auto &card : _cards) {
		if (!card.pci) {
			card.where = "the PCI address is unknown"s;
			continue;
		}
		card.device = Sysfs::device(sysfs.value_or(Sysfs::root()), *card.pci);
		card.hwmon = Sysfs::hwmon(card.device);
		if (card.hwmon.empty()) {
			card.where = "no hwmon folder in "s + card.device.string();
			continue;
		}
		card.source = "hwmon"s;
		card.where = card.hwmon.string();
	}
}

GPUSensors::~GPUSensors() { // The thread must end before _library is destroyed
	{
		std::lock_guard<std::mutex> lock(_latestMutex);
		_stop = true;
	}
	_stopCondition.notify_all();
	if (_thread.joinable()) _thread.join();
}

bool GPUSensors::any() const {
	return std::any_of(_cards.begin(), _cards.end(), [](const Card &card) {return !card.source.empty();});
}

std::string GPUSensors::source(const size_t gpu) const {
	return gpu < _cards.size() ? _cards[gpu].source : ""s;
}

std::string GPUSensors::description(const size_t gpu) const {
	if (gpu >= _cards.size()) return ""s;
	const Card &card(_cards[gpu]);
	return (card.source.empty() ? "none"s : card.source) + " ("s + card.where + ")"s;
}

// The hwmon files of amdgpu (Documentation/gpu/amdgpu in the Linux source). Temperatures are in millidegrees, the fan
// speed is in RPM and as a PWM value, power is in microwatts, and clocks are in Hz. The used GPU memory is in the
// folder of the device, in bytes.
GPUSensors::Reading GPUSensors::_readHwmon(const Card &card) const {
	Reading reading;
	const std::filesystem::path &h(card.hwmon);
	bool labelled(false);
	for (int i(1) ; i <= 8 ; i++) { // The labels are edge, junction and mem
		std::ifstream labelFile(h/("temp"s + std::to_string(i) + "_label"s));
		std::string label;
		if (!(labelFile >> label)) continue;
		labelled = true;
		const auto value(number(h/("temp"s + std::to_string(i) + "_input"s)));
		if (!value) continue;
		if (label == "edge") reading.edge = *value/1000.;
		else if (label == "junction") reading.hotspot = *value/1000.;
		else if (label == "mem") reading.memory = *value/1000.;
	}
	if (!labelled) { // Some kernels have no labels, and temp1 is then the edge
		if (const auto value = number(h/"temp1_input")) reading.edge = *value/1000.;
	}
	reading.fanRPM = number(h/"fan1_input");
	// The fan speed in % comes from pwm1, which is from 0 to pwm1_max (255). If pwm1_enable is 0, nothing controls the
	// fan, and it turns at full speed.
	const auto fanControl(number(h/"pwm1_enable")), pwm(number(h/"pwm1")), pwmMax(number(h/"pwm1_max"));
	if (fanControl && *fanControl == 0.)
		reading.fanPercent = 100.;
	else if (pwm)
		reading.fanPercent = *pwm*100./(pwmMax && *pwmMax > 0. ? *pwmMax : 255.);
	auto power(number(h/"power1_average"));
	if (!power) power = number(h/"power1_input"); // Newer kernels have this file for some GPUs
	if (power) {
		reading.power = *power/1e6;
		reading.powerKind = card.chipPower ? Reading::Power::Chip : Reading::Power::Unknown;
	}
	if (const auto clock = number(h/"freq1_input")) reading.coreClock = *clock/1e6; // sclk
	if (const auto clock = number(h/"freq2_input")) reading.memoryClock = *clock/1e6; // mclk
	if (const auto used = number(card.device/"mem_info_vram_used")) reading.vramUsed = static_cast<uint64_t>(*used);
	return reading;
}

// Reads the PMLog sensors, which are whole numbers in °C, RPM, W and MHz, or else the Overdrive 5 sensors. ADL reports
// the used GPU memory in MB.
GPUSensors::Reading GPUSensors::_readAdl(const Card &card) {
	Reading reading;
#ifdef _WIN32
	Library &adl(*_library);
	if (card.source == "ADL PMLog") {
		Adl::PMLogDataOutput log{};
		if (adl.pmLog(adl.context, card.adapter, &log) == Adl::ok) {
			const auto sensor([&log](int index) {return log.sensors[index].supported ? std::optional<double>(log.sensors[index].value) : std::nullopt;});
			reading.edge = sensor(Adl::temperatureEdge);
			reading.hotspot = sensor(Adl::temperatureHotspot);
			reading.memory = sensor(Adl::temperatureMemory);
			reading.fanRPM = sensor(Adl::fanRPM);
			if ((reading.power = sensor(Adl::boardPower)))
				reading.powerKind = Reading::Power::Board;
			else if ((reading.power = sensor(Adl::asicPower)))
				reading.powerKind = Reading::Power::Chip;
			reading.coreClock = sensor(Adl::clockGFX);
			reading.memoryClock = sensor(Adl::clockMemory);
		}
	}
	else {
		Adl::Temperature temperature{sizeof(Adl::Temperature), 0};
		if (adl.temperature(adl.context, card.adapter, 0, &temperature) == Adl::ok)
			reading.edge = temperature.iTemperature/1000.;
		if (adl.fanSpeed) {
			Adl::FanSpeedValue fan{sizeof(Adl::FanSpeedValue), Adl::fanSpeedPercent, 0, 0};
			if (adl.fanSpeed(adl.context, card.adapter, 0, &fan) == Adl::ok)
				reading.fanPercent = fan.iFanSpeed;
			fan = {sizeof(Adl::FanSpeedValue), Adl::fanSpeedRPM, 0, 0};
			if (adl.fanSpeed(adl.context, card.adapter, 0, &fan) == Adl::ok)
				reading.fanRPM = fan.iFanSpeed;
		}
		Adl::PMActivity activity{};
		activity.iSize = sizeof(Adl::PMActivity);
		if (adl.activity && adl.activity(adl.context, card.adapter, &activity) == Adl::ok) {
			reading.coreClock = activity.iEngineClock/100.;
			reading.memoryClock = activity.iMemoryClock/100.;
		}
	}
	int vram(0);
	if (adl.vramUsage && adl.vramUsage(adl.context, card.adapter, &vram) == Adl::ok && vram >= 0)
		reading.vramUsed = static_cast<uint64_t>(vram) << 20;
#else
	(void) card;
#endif
	return reading;
}

std::vector<GPUSensors::Reading> GPUSensors::read() {
	std::lock_guard<std::mutex> lock(_readMutex);
	std::vector<Reading> readings;
	for (const auto &card : _cards)
		readings.push_back(card.source.empty() ? Reading() : (card.source == "hwmon" ? _readHwmon(card) : _readAdl(card)));
	return readings;
}

void GPUSensors::start(const double seconds) {
	if (_thread.joinable() || !any() || !(seconds > 0.)) return;
	_thread = std::thread([this, seconds] {
		const std::chrono::duration<double> interval(seconds);
		while (true) {
			std::vector<Reading> readings(read());
			std::unique_lock<std::mutex> lock(_latestMutex);
			_latest = std::move(readings);
			if (_stopCondition.wait_for(lock, interval, [this] {return _stop;})) break;
		}
	});
}

std::vector<GPUSensors::Reading> GPUSensors::latest() const {
	std::lock_guard<std::mutex> lock(_latestMutex);
	return _latest.empty() ? std::vector<Reading>(_cards.size()) : _latest;
}

std::string GPUSensors::text(const std::vector<Reading> &readings) const {
	std::string text;
	for (size_t i(0) ; i < _cards.size() ; i++) {
		text += (i > 0 ? " | "s : ""s) + "GPU "s + std::to_string(_cards[i].number.value_or(static_cast<unsigned>(i))) + " "s;
		text += _cards[i].source.empty() || i >= readings.size() ? "none"s : readings[i].text();
	}
	return text;
}

void GPUSensors::readFreeMemory(std::vector<OpenCL::DeviceInfo> &devices, const std::optional<std::filesystem::path> &sysfs) {
	const auto readings(GPUSensors(devices, sysfs).read());
	for (size_t i(0) ; i < devices.size() ; i++) {
		auto &device(devices[i]);
		if (!device.gpuNumber) continue;
		if (readings[i].vramUsed && *readings[i].vramUsed <= device.globalMemory) device.freeMemory = device.globalMemory - *readings[i].vramUsed;
		else device.freeMemory = OpenCL::runtimeFreeMemory(device);
	}
}
