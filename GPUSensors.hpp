// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

// The sensors of the GPUs that mine: temperatures, fan, power, clocks and used GPU memory. The miner only reads them. A
// separate thread reads them once in each refresh interval, so that the mining threads never wait for a reading.
// The miner finds the readings of a GPU only by its PCI address, and never by its name or its position in a list. Thus,
// it does not confuse identical GPUs.
// On Linux, the readings come from the hwmon files of amdgpu in /sys, which do not require root access. On Windows,
// they come from AMD's ADL (atiadlxx.dll, which comes with the driver). The miner loads ADL at run time, because the
// miner must also run without it.
#ifndef HEADER_GPUSensors_hpp
#define HEADER_GPUSensors_hpp

#include <condition_variable>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>
#include "OpenCL.hpp"

class GPUSensors {
public:
	// The readings of one GPU. A reading is empty if the GPU or its driver does not supply it, and the miner then shows
	// "-".
	struct Reading {
		std::optional<double> edge, hotspot, memory; // In °C. Edge of the chip, hotspot (junction) and GPU memory
		std::optional<double> fanPercent, fanRPM;
		std::optional<double> power; // In W
		// RDNA1 and RDNA2 report the power of the chip (ASIC), and not of the whole board.
		enum class Power {Unknown, Chip, Board} powerKind{Power::Unknown};
		std::optional<double> coreClock, memoryClock; // In MHz
		std::optional<uint64_t> vramUsed; // In bytes
		// "edge 65 C, hotspot 80 C, memory 70 C, fan 45% 1500 RPM, chip 180 W, core 1900 MHz, memory 875 MHz,
		// VRAM 5.21 GiB used"
		std::string text() const;
		std::string temperature() const; // "hotspot 80 C", or "edge 65 C" without a hotspot, else empty
	};
	// `gpus` are the GPUs to read, and the readings have the same order. If `sysfs` is set, the miner reads the hwmon
	// files under this folder instead of the sensors of the system (for the tests).
	GPUSensors(const std::vector<OpenCL::DeviceInfo> &gpus, const std::optional<std::filesystem::path> &sysfs = std::nullopt);
	~GPUSensors();
	size_t size() const {return _cards.size();}
	bool any() const; // True if at least one GPU has readings
	std::string source(size_t gpu) const; // "hwmon", "ADL PMLog" or "ADL Overdrive5". Empty if the GPU has no readings
	std::string description(size_t gpu) const; // "hwmon (/sys/bus/pci/devices/0000:03:00.0/hwmon/hwmon2)" or "none (why)"
	std::vector<Reading> read(); // Reads all GPUs on the thread of the caller
	void start(double seconds); // Starts a thread that reads every `seconds`, if a GPU has readings
	std::vector<Reading> latest() const; // The last readings of the thread. They are empty until the first reading
	std::string text(const std::vector<Reading> &readings) const; // "GPU 0 <readings> | GPU 1 none"
	// Sets `freeMemory` of each numbered GPU. This is the GPU memory that no program uses. If the used memory is
	// unknown, the value comes from the OpenCL runtime of the GPU. Call it before the miner allocates GPU memory.
	static void readFreeMemory(std::vector<OpenCL::DeviceInfo> &devices, const std::optional<std::filesystem::path> &sysfs = std::nullopt);
private:
	struct Card {
		std::optional<unsigned> number; // The number in --list-opencl-devices
		std::optional<OpenCL::PciLocation> pci;
		std::string source, where; // If source is empty, the GPU has no readings, and where has the reason
		std::filesystem::path device, hwmon; // Linux: the folder of the GPU in /sys, and its hwmon folder
		bool chipPower{false}; // Linux: hwmon reports the power of the chip (gfx10, RDNA1 and RDNA2)
		int adapter{-1}; // Windows: its ADL adapter
	};
	struct Library; // ADL on Windows
	std::vector<Card> _cards;
	std::unique_ptr<Library> _library;
	std::mutex _readMutex; // Permits only one read at a time
	mutable std::mutex _latestMutex;
	std::vector<Reading> _latest;
	std::condition_variable _stopCondition;
	bool _stop{false};
	std::thread _thread;
	Reading _readHwmon(const Card&) const;
	Reading _readAdl(const Card&);
};

#endif
