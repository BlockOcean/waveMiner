// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

// GPU tuning on Linux. The miner uses the files of the amdgpu kernel driver in the folder of the GPU under /sys
// (docs.kernel.org/gpu/amdgpu/thermal.html). Only root can write these files, unless a udev rule permits it for the
// user (examples/90-waveminer-tuning.rules).
// - Power limit: power1_cap of hwmon, in microwatts.
// - Fan: pwm1_enable (1 for a fixed speed, 2 for control by the driver) and pwm1 (0 to 255) of hwmon. The RX 7000 and
//   later GPUs have gpu_od/fan_ctrl instead, where a fixed speed is a flat curve.
// - Clocks: pp_od_clk_voltage. The core clock has a maximum, or an offset on the RX 9000.
// The clocks and gpu_od belong to the overdrive function of the driver. It is disabled unless the driver option
// ppfeaturemask enables it. The overdrive files accept commands. The miner first writes the values, or "r" for the
// defaults. Then it writes "c" (commit) to apply them.
// A restore writes the exact value that the miner read before, and not its rounded value in %.
#ifndef HEADER_AmdgpuTuning_hpp
#define HEADER_AmdgpuTuning_hpp

#ifndef _WIN32
#include "GPUTuning.hpp"
#include "Sysfs.hpp"

namespace GPUTuning {
class AmdgpuBackend : public Backend {
public:
	// Writes one command to a file, in one write as the driver requires. Returns the error number of the system, or 0
	// if the driver accepted the command.
	using Writer = std::function<int(const std::filesystem::path&, const std::string&)>;
	static int writeFile(const std::filesystem::path &file, const std::string &command);

	// `root` is /sys. The tests use a simulated folder and their own writer.
	AmdgpuBackend(const std::filesystem::path &root, const std::vector<OpenCL::DeviceInfo> &gpus, const Writer &writer = writeFile);
	AmdgpuBackend(const std::filesystem::path &root, const Writer &writer = writeFile); // All GPUs of the driver
	std::string name() const override {return "amdgpu";}
	size_t size() const override {return _cards.size();}
	std::string card(const size_t card) const override {return _cards[card].name;}
	std::optional<Table> read(size_t card, std::string &why) override;
	bool write(size_t card, const std::map<int, int> &values, std::string &why) override;
	bool reset(size_t card, const std::vector<int> &settings, std::string &why) override;
private:
	struct Card {
		std::string name;
		std::filesystem::path device, hwmon; // Its folders. They are empty without a PCI address or a driver
		bool curveFan{false}; // RX 7000 and later, which have no fixed speed with pwm1
		// The start of the overdrive command for the core clock. It is "s 1 " for a maximum, or "s " for an offset.
		std::string coreCommand;
		std::map<int, double> capsRead; // The values read from power1_cap, by their change from the default in %
		std::map<int, std::pair<int, int>> pwmsRead; // The values read from pwm1_enable and pwm1, by the speed in %
	};
	std::filesystem::path _root;
	Writer _writer;
	std::vector<Card> _cards;
	void _readPower(Card&, Table&) const;
	void _readFan(Card&, Table&) const;
	void _readFanCurve(const Card&, Table&) const;
	void _readClocks(Card&, Table&) const;
	bool _setPower(const Card&, int percent, std::string &why) const;
	bool _setFan(const Card&, const std::map<int, int> &values, std::string &why) const;
	// Why the GPU has no overdrive files. The reason is that overdrive is disabled, or else `otherwise`.
	std::string _noOverdrive(const std::string &otherwise) const;
	bool _commit(const std::filesystem::path &file, const std::vector<std::string> &commands, std::string &why) const;
	bool _put(const std::filesystem::path &file, const std::string &command, std::string &why) const;
};
}
#endif

#endif
