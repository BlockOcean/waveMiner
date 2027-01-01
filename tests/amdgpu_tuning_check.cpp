// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

// Tests the GPU tuning on Linux with a fake /sys folder. The struct Driver executes the commands as the amdgpu driver
// does. The test verifies these rules:
// - A setting reaches the files of its GPU in the units of the driver, and the other files stay unchanged.
// - At the end, every file has its earlier content again, byte for byte. This also applies if a write fails.
// - The miner reports a setting that it cannot apply before it writes anything.
#include "AmdgpuTuning.hpp"
#include <cstdio>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <unistd.h>

using namespace std::string_literals;
using std::filesystem::path;
using GPUTuning::AmdgpuBackend;

static void require(bool value, const std::string &message) {
	if (!value) throw std::runtime_error(message);
}
static void requireText(const std::string &text, const std::string &expected) {
	require(text == expected, "got:\n"s + text + "\nexpected:\n"s + expected);
}
static std::string joined(const std::vector<std::string> &lines) {
	std::string text;
	for (const auto &line : lines) text += line + "\n"s;
	return text;
}
// Returns the lines. Also verifies that the result of each restore agrees with its line.
static std::string joined(const GPUTuning::Session::Restored &restored) {
	std::string text;
	for (const auto &[worked, line] : restored) {
		require(worked == (line.find("could not") == std::string::npos), "whether it worked: "s + line);
		text += line + "\n"s;
	}
	return text;
}

static const path root("amdgpu-tuning-sysfs");
static path card(const int bus) {return root/"bus"/"pci"/"devices"/("0000:0"s + std::to_string(bus) + ":00.0"s);}
static path hwmon(const int bus) {return card(bus)/"hwmon"/("hwmon"s + std::to_string(bus));}

static void put(const path &file, const std::string &content) {
	std::filesystem::create_directories(file.parent_path());
	std::ofstream stream(file);
	stream << content << "\n";
	require(static_cast<bool>(stream), "cannot write "s + file.string());
}
static std::string get(const path &file) {
	std::ifstream stream(file);
	std::string text((std::istreambuf_iterator<char>(stream)), std::istreambuf_iterator<char>());
	while (!text.empty() && text.back() == '\n') text.pop_back();
	return text;
}
static std::map<std::string, std::string> files() { // The content of each file, by path
	std::map<std::string, std::string> all;
	for (const auto &entry : std::filesystem::recursive_directory_iterator(root)) {
		if (entry.is_regular_file()) all[entry.path().string()] = get(entry.path());
	}
	return all;
}

static void powerFiles(const int bus, const int watts, const int minimum, const int maximum, const int initial) {
	put(hwmon(bus)/"name", "amdgpu");
	put(hwmon(bus)/"power1_cap", std::to_string(watts) + "000000"s);
	put(hwmon(bus)/"power1_cap_min", std::to_string(minimum) + "000000"s);
	put(hwmon(bus)/"power1_cap_max", std::to_string(maximum) + "000000"s);
	put(hwmon(bus)/"power1_cap_default", std::to_string(initial) + "000000"s);
}
static std::string fanCurveText(const std::vector<std::string> &points) {
	std::string text("OD_FAN_CURVE:\n");
	for (size_t i(0) ; i < points.size() ; i++) text += std::to_string(i) + ": "s + points[i] + "\n"s;
	return text + "OD_RANGE:\nFAN_CURVE(hotspot temp): 25C 100C\nFAN_CURVE(fan speed): 15% 100%"s;
}
static const std::string unsetCurve(fanCurveText({"0C 0%", "0C 0%", "0C 0%", "0C 0%", "0C 0%"}));
static path fanFile(const int bus, const std::string &name) {return card(bus)/"gpu_od"/"fan_ctrl"/name;}

static path clockFile(const int bus) {return card(bus)/"pp_od_clk_voltage";}
static const std::string rdna1Clocks("OD_SCLK:\n0: 800Mhz\n1: 2100Mhz\nOD_MCLK:\n1: 875MHz\nOD_VDDC_CURVE:\n0: 800MHz 711mV\n1: 1450MHz 801mV\n2: 2100MHz 1190mV\n"
	"OD_RANGE:\nSCLK:     800Mhz       2150Mhz\nMCLK:     625Mhz        950Mhz\nVDDC_CURVE_SCLK[0]:     800Mhz       2150Mhz");
static const std::string rdna4Clocks("OD_SCLK_OFFSET:\n0Mhz\nOD_MCLK:\n0: 97Mhz\n1: 1259MHz\nOD_VDDGFX_OFFSET:\n0mV\n"
	"OD_RANGE:\nSCLK_OFFSET:    -500Mhz       1000Mhz\nMCLK:      97Mhz       1500Mhz\nVDDGFX_OFFSET:    -200mv          0mv");

// Creates two GPUs with automatic fan control. The GPU at 03:00.0 is an RX 5700 XT (RDNA1), and its power limit is
// already lower than the default. The GPU at 04:00.0 is an RX 9070 XT (RDNA4), and its fan has a curve.
static void cards() {
	std::filesystem::remove_all(root);
	put(root/"module"/"amdgpu"/"parameters"/"ppfeaturemask", "0xfff7ffff");
	powerFiles(3, 201, 0, 253, 220);
	put(hwmon(3)/"pwm1_enable", "2");
	put(hwmon(3)/"pwm1", "90");
	put(clockFile(3), rdna1Clocks);
	powerFiles(4, 304, 213, 334, 304);
	put(hwmon(4)/"pwm1", "76"); // Read-only on this GPU
	put(clockFile(4), rdna4Clocks);
	put(fanFile(4, "fan_curve"), unsetCurve);
	put(fanFile(4, "fan_zero_rpm_enable"), "FAN_ZERO_RPM_ENABLE:\n1\nOD_RANGE:\nZERO_RPM_ENABLE: 0 1");
	put(root/"bus"/"pci"/"devices"/"0000:00:1f.0"/"vendor", "0x8086"); // Not a GPU
}
static std::vector<OpenCL::DeviceInfo> gpus() {
	std::vector<OpenCL::DeviceInfo> gpus(2);
	gpus[0].name = "gfx1010:xnack-";
	gpus[0].pci = OpenCL::PciLocation{0, 3, 0, 0};
	gpus[1].name = "gfx1201";
	gpus[1].pci = OpenCL::PciLocation{0, 4, 0, 0};
	return gpus;
}
static const std::vector<std::string> names{"GPU 0"s, "GPU 1"s};

// Executes the commands as the driver does, and shows their results in the files. It refuses the commands in `refuse`.
struct Driver {
	std::vector<std::string> commands; // All received commands, for example "pwm1_enable 1"
	std::vector<std::string> refuse;
	std::map<std::string, std::string> applied; // The content of the overdrive files at their last commit
	int operator()(const path &file, const std::string &command) {
		const std::string name(file.filename().string());
		commands.push_back(name + " "s + command);
		if (std::find(refuse.begin(), refuse.end(), commands.back()) != refuse.end() || !std::filesystem::exists(file)) return EINVAL;
		if (name == "pwm1") {
			if (get(file.parent_path()/"pwm1_enable") != "1") return EINVAL;
			put(file, std::to_string(std::stoi(command)*100/255*255/100)); // Stored as a whole percentage
		}
		else if (name == "power1_cap" || name == "pwm1_enable") {
			put(file, command);
			if (name == "pwm1_enable" && command == "2") put(file.parent_path()/"pwm1", "90");
		}
		else return overdrive(file, name, command);
		return 0;
	}
	int overdrive(const path &file, const std::string &name, const std::string &command) {
		if (command == "c") {
			applied[file.string()] = get(file);
			return 0;
		}
		std::smatch part;
		if (name == "pp_od_clk_voltage") {
			const bool rdna1(file == clockFile(3));
			if (command == "r") put(file, rdna1 ? rdna1Clocks : rdna4Clocks);
			else if (std::regex_match(command, part, std::regex(rdna1 ? "s 1 (\\d+)" : "s (-?\\d+)")))
				put(file, std::regex_replace(get(file), std::regex(rdna1 ? "(OD_SCLK:\n0: \\d+Mhz\n1: )\\d+" : "(OD_SCLK_OFFSET:\n)-?\\d+"), "$01"s + part[1].str()));
			else if (std::regex_match(command, part, std::regex("m 1 (\\d+)")))
				put(file, std::regex_replace(get(file), std::regex("(OD_MCLK:\n(0: \\d+Mhz\n)?1: )\\d+"), "$01"s + part[1].str()));
			else return EINVAL;
		}
		else if (name == "fan_curve") {
			if (command == "r") put(file, unsetCurve);
			else if (!std::regex_match(command, part, std::regex("([0-4]) (\\d+) (\\d+)")) || std::stoi(part[2]) < 25 || std::stoi(part[2]) > 100 || std::stoi(part[3]) < 15 || std::stoi(part[3]) > 100) return EINVAL;
			else put(file, std::regex_replace(get(file), std::regex(part[1].str() + ": \\d+C \\d+%"), part[1].str() + ": "s + part[2].str() + "C "s + part[3].str() + "%"s));
		}
		else if (name == "fan_zero_rpm_enable") put(file, std::regex_replace(get(file), std::regex("ENABLE:\n\\d"), "ENABLE:\n"s + (command == "r" ? "1"s : command)));
		return 0;
	}
	bool committed() const { // True if the driver applied everything that the files show
		return std::all_of(applied.begin(), applied.end(), [](const auto &file) {return get(file.first) == file.second;});
	}
};

static std::vector<GPUTuning::Request> requests(const std::map<std::string, std::string> &values) {
	std::string errors;
	const auto requests(GPUTuning::requests(values, 2, errors));
	require(errors.empty(), errors);
	return requests;
}
static GPUTuning::Session session(const std::map<std::string, std::string> &values, const AmdgpuBackend::Writer &writer = AmdgpuBackend::writeFile) {
	return {std::make_unique<AmdgpuBackend>(root, gpus(), writer), requests(values), names};
}
static std::string refusals(const std::map<std::string, std::string> &values) {
	AmdgpuBackend backend(root, gpus());
	return GPUTuning::refusals(backend, requests(values), names);
}
static std::string described(const size_t gpu) {
	AmdgpuBackend backend(root, gpus());
	std::string why;
	const auto table(backend.read(gpu, why));
	return table ? GPUTuning::describe(*table) : why;
}

static void power() {
	cards();
	const auto before(files());
	requireText(described(0), "GPUPowerLimit -100..15 % (now -9 %), GPUCoreClockMax 800..2150 MHz (now 2100 MHz), GPUMemoryClockMax 625..950 MHz (now 875, "
		"the clock of the memory controller. With GDDR6, Adrenalin shows twice this value), GPUFan 0..100 % (a fixed speed, now automatic)");
	// 213 W is 29.9 % below the default of 304 W, and 334 W is 9.9 % above it. The range has only whole percentages
	// between these limits.
	requireText(described(1), "GPUPowerLimit -29..9 % (now 0 %), GPUCoreClockOffset -500..1000 MHz (now 0 MHz), GPUMemoryClockMax 97..1500 MHz (now 1259, "
		"the clock of the memory controller. With GDDR6, Adrenalin shows twice this value), GPUFan 15..100 % (a fixed speed, zero RPM off, now automatic)");
	{
		auto tuning(session({{"GPUPowerLimit", "-10, Auto"}}));
		require(files() == before, "nothing written before the GPUs start");
		requireText(joined(tuning.apply()), "GPU 0: GPUPowerLimit -9 % -> -10 %\n");
		auto expected(before);
		expected[(hwmon(3)/"power1_cap").string()] = "198000000";
		require(files() == expected, "198 of 220 W, and nothing else changed");
		requireText(joined(tuning.restoreAll()), "GPU 0 tuning restored: GPUPowerLimit -10 % -> -9 %\n");
		require(files() == before, "201 W again, not -9 % of 220 W");
	}
	{
		auto tuning(session({{"GPUPowerLimit", "15, -7"}}));
		tuning.apply();
		require(get(hwmon(3)/"power1_cap") == "253000000" && get(hwmon(4)/"power1_cap") == "283000000", "each card its own limit, in whole W");
		requireText(joined(tuning.restore(1)), "GPU 1 tuning restored (the GPU stopped): GPUPowerLimit -7 % -> 0 %\n");
		require(get(hwmon(3)/"power1_cap") == "253000000", "the other GPU keeps its limit");
	}
	require(files() == before, "restored at the session's end");
	requireText(refusals({{"GPUPowerLimit", "16, -30"}}), "GPU 0: GPUPowerLimit 16 % is not in the range of this GPU (-100..15 %)\nGPU 1: GPUPowerLimit -30 % is not in the range of this GPU (-29..9 %)\n");
	require(files() == before, "a refusal writes nothing");
}

static void fan() {
	cards();
	const auto before(files());
	{ // Both fans were automatic, and the driver must control them again
		Driver driver;
		auto tuning(session({{"GPUFan", "60, 45"}}, std::ref(driver)));
		requireText(joined(tuning.apply()), "GPU 0: GPUFan automatic -> 60 %\nGPU 1: GPUFan automatic -> 45 %, zero RPM off\n");
		require(get(hwmon(3)/"pwm1_enable") == "1" && get(hwmon(3)/"pwm1") == "153", "60 % of 255, by hand");
		require(get(fanFile(4, "fan_curve")) == fanCurveText({"25C 45%", "43C 45%", "62C 45%", "81C 45%", "100C 45%"}) && driver.applied.size() == 2 && driver.committed(), "a flat curve, committed");
		requireText(joined(tuning.restoreAll()), "GPU 0 tuning restored: GPUFan 60 % -> automatic\nGPU 1 tuning restored: GPUFan 45 %, zero RPM off -> automatic\n");
		require(files() == before && driver.committed(), "the driver controls the fans again");
	}
	// The user already set a fixed speed for one fan, and a curve without zero RPM for the other fan. The miner must
	// restore these settings, and not the control by the driver.
	put(hwmon(3)/"pwm1_enable", "1");
	put(hwmon(3)/"pwm1", "114");
	put(fanFile(4, "fan_curve"), fanCurveText({"30C 20%", "50C 30%", "70C 45%", "85C 70%", "95C 100%"}));
	put(fanFile(4, "fan_zero_rpm_enable"), "FAN_ZERO_RPM_ENABLE:\n0\nOD_RANGE:\nZERO_RPM_ENABLE: 0 1");
	const auto byHand(files());
	{
		Driver driver;
		auto tuning(session({{"GPUFan", "80"}}, std::ref(driver)));
		requireText(joined(tuning.apply()), "GPU 0: GPUFan 45 % -> 80 %\nGPU 1: GPUFan curve 20..100 %, zero RPM off -> 80 %, zero RPM off\n");
	}
	require(files() == byHand, "the speeds set before");
	put(hwmon(3)/"pwm1_enable", "0"); // Nothing controls the fan, and it turns at full speed
	const auto full(files());
	{
		Driver driver;
		auto tuning(session({{"GPUFan", "80, Auto"}}, std::ref(driver)));
		requireText(joined(tuning.apply()), "GPU 0: GPUFan 100 % -> 80 %\n");
	}
	require(get(hwmon(3)/"pwm1_enable") == "0" && files().size() == full.size(), "full speed again");
	requireText(refusals({{"GPUFan", "Auto, 10"}}), "GPU 1: GPUFan 10 % is not in the range of this GPU (15..100 %)\n");
	// Linux versions before 6.13 have a fan curve, but no file for zero RPM.
	cards();
	std::filesystem::remove(fanFile(4, "fan_zero_rpm_enable"));
	Driver driver;
	auto tuning(session({{"GPUFan", "Auto, 50"}}, std::ref(driver)));
	requireText(joined(tuning.apply()), "GPU 1: GPUFan automatic -> 50 %\n");
}

static void clocks() {
	cards();
	// The user already set an offset. The miner must restore this offset, and not the default.
	put(clockFile(4), std::regex_replace(rdna4Clocks, std::regex("OFFSET:\n0Mhz"), "OFFSET:\n-50Mhz"));
	const auto before(files());
	{
		Driver driver;
		auto tuning(session({{"GPUCoreClockMax", "1800, Auto"}, {"GPUCoreClockOffset", "Auto, -200"}, {"GPUMemoryClockMax", "850, 1200"}}, std::ref(driver)));
		requireText(joined(tuning.apply()), "GPU 0: GPUCoreClockMax 2100 MHz -> 1800 MHz, GPUMemoryClockMax 875 MHz -> 850 MHz\n"
			"GPU 1: GPUCoreClockOffset -50 MHz -> -200 MHz, GPUMemoryClockMax 1259 MHz -> 1200 MHz\n");
		const std::string clocks("pp_od_clk_voltage ");
		require(driver.commands == std::vector<std::string>{clocks + "s 1 1800", clocks + "c", clocks + "m 1 850", clocks + "c", clocks + "s -200", clocks + "c", clocks + "m 1 1200", clocks + "c"},
			"only the maximums or the offset, each committed");
		requireText(joined(tuning.restoreAll()), "GPU 0 tuning restored: GPUCoreClockMax 1800 MHz -> 2100 MHz, GPUMemoryClockMax 850 MHz -> 875 MHz\n"
			"GPU 1 tuning restored: GPUCoreClockOffset -200 MHz -> -50 MHz, GPUMemoryClockMax 1200 MHz -> 1259 MHz\n");
		require(files() == before && driver.committed(), "the clocks set before, not the defaults");
	}
	requireText(refusals({{"GPUCoreClockMax", "2200, 2500"}}), "GPU 0: GPUCoreClockMax 2200 MHz is not in the range of this GPU (800..2150 MHz)\n"
		"GPU 1: GPUCoreClockMax: The driver of this GPU uses an offset for the core clock. Use GPUCoreClockOffset (-500..1000 MHz)\n");
	// GPUs up to Vega 64 have clock levels. For an RX 9000, some versions of Linux show only the limits of the offset.
	put(clockFile(3), "OD_SCLK:\n0:        852Mhz        800mV\n1:       1590Mhz       1200mV\nOD_MCLK:\n0:        167Mhz        800mV\n1:        945Mhz       1100mV\nOD_RANGE:\n"
		"SCLK:     852MHz       2400MHz\nMCLK:     167MHz       1500MHz\nVDDC:     800mV        1200mV");
	put(clockFile(4), std::regex_replace(rdna4Clocks, std::regex("OFFSET:\n0Mhz"), "OFFSET:\n0: -500Mhz\n1: 1000Mhz"));
	requireText(refusals({{"GPUCoreClockMax", "1500, Auto"}, {"GPUCoreClockOffset", "Auto, -200"}}),
		"GPU 0: GPUCoreClockMax: The driver of this GPU uses clock levels with voltages, and not a maximum clock. GPUPowerLimit also decreases the clocks.\n"
		"GPU 1: GPUCoreClockOffset: This version of Linux does not show the earlier offset of the core clock. Thus waveMiner cannot restore it. Use Linux 6.14 or newer.\n");
	requireText(refusals({{"GPUMemoryClockMax", "900, 1200"}}), "GPU 0: GPUMemoryClockMax: The driver of this GPU uses clock levels with voltages, and not a maximum clock. GPUPowerLimit also decreases the clocks.\n");
	// First, overdrive is enabled, but the driver has no clocks for this GPU. Then, overdrive is disabled.
	std::filesystem::remove(clockFile(3));
	requireText(refusals({{"GPUMemoryClockMax", "850, Auto"}}), "GPU 0: GPUMemoryClockMax: There is no file "s + clockFile(3).string() + ". The driver does not support clock control for this GPU.\n"s);
	put(root/"module"/"amdgpu"/"parameters"/"ppfeaturemask", "0xfff7bfff");
	requireText(described(0), "GPUPowerLimit -100..15 % (now -9 %), GPUFan 0..100 % (a fixed speed, now automatic)\n    GPUCoreClockMax, GPUCoreClockOffset, GPUMemoryClockMax: "
		"Overdrive is off. Enable it with amdgpu.ppfeaturemask=0xfff7ffff as the README describes (Power, clocks and fans).");
}

// Another program changes the tuning, for example a power service that writes its own limit again and again.
static void changedByOthers() {
	cards();
	Driver driver;
	auto tuning(session({{"GPUPowerLimit", "-20, -5"}, {"GPUFan", "Auto, 60"}}, std::ref(driver)));
	tuning.apply();
	require(tuning.changed().empty(), "changed by no one: "s + joined(tuning.changed()));
	put(hwmon(3)/"power1_cap", "150000000");
	put(fanFile(4, "fan_curve"), unsetCurve);
	requireText(joined(tuning.changed()), "GPU 0: Another program changed GPUPowerLimit to -32 %. waveMiner set it to -20 % before. Disable this function in the other program, or remove the setting from waveMiner.\n"
		"GPU 1: Another program changed GPUFan to automatic. waveMiner set it to 60 %, zero RPM off before. Disable this function in the other program, or remove the setting from waveMiner.\n");
	driver.commands.clear();
	requireText(joined(tuning.restoreAll()), "GPU 0: GPUPowerLimit stays at -32 %, because another program changed it from -20 %\n"
		"GPU 1 tuning restored: GPUPowerLimit -5 % -> 0 %, GPUFan automatic. GPUFan stays at automatic, because another program changed it from 60 %, zero RPM off\n");
	require(get(hwmon(3)/"power1_cap") == "150000000" && driver.commands == std::vector<std::string>{"fan_zero_rpm_enable r", "fan_zero_rpm_enable c", "power1_cap 304000000"},
		"only what was still waveMiner's is written back");
	// If the miner cannot read a file at the end, this does not mean that another program changed the setting. The
	// miner must then still write the earlier value, and must report the problem.
	cards();
	auto unread(session({{"GPUPowerLimit", "-20, Auto"}}));
	unread.apply();
	put(hwmon(3)/"power1_cap_max", "");
	require(unread.changed().empty(), "unreadable, not changed");
	require(joined(unread.restoreAll()).find("GPU 0: waveMiner could not restore the tuning (GPUPowerLimit)") == 0 && get(hwmon(3)/"power1_cap") == "201000000", "written back without a look at it");
}

static void automatic() {
	cards();
	const auto before(files());
	size_t writes(0);
	auto tuning(session({{"GPUPowerLimit", "Auto"}}, [&writes](const path&, const std::string&) {writes++; return 0;}));
	require(tuning.apply().empty() && tuning.restoreAll().empty() && writes == 0 && files() == before, "Auto must leave the cards alone");
}

static void obstacles() {
	cards();
	if (geteuid() != 0) { // The root user can write to every file
		std::filesystem::permissions(hwmon(3)/"power1_cap", std::filesystem::perms::owner_read);
		const std::string reason("waveMiner cannot write "s + (hwmon(3)/"power1_cap").string() + " (Permission denied). Grant access as the README describes (Power, clocks and fans), or start waveMiner with sudo."s);
		requireText(refusals({{"GPUPowerLimit", "-10"}}), "GPU 0: GPUPowerLimit: "s + reason + "\n"s);
		require(described(0).find("GPUPowerLimit -100..15 % (now -9 %), ") == 0 && described(0).find("\n    GPUPowerLimit: "s + reason) != std::string::npos, described(0));
		auto tuning(session({{"GPUPowerLimit", "-10"}}));
		requireText(joined(tuning.apply()), "GPU 0: waveMiner did not change the tuning. GPUPowerLimit: "s + reason + "\nGPU 1: GPUPowerLimit 0 % -> -10 %\n"s);
	}
	cards();
	std::filesystem::remove(hwmon(3)/"power1_cap_default");
	requireText(refusals({{"GPUPowerLimit", "-10"}}), "GPU 0: GPUPowerLimit: There is no power limit in "s + (hwmon(3)/"power1_cap_default").string()
		+ ". The driver does not support it for this GPU, or Linux is older than 5.15.\n"s);
	std::filesystem::remove(hwmon(3)/"pwm1_enable");
	requireText(refusals({{"GPUFan", "50, Auto"}}), "GPU 0: GPUFan: There are no files pwm1_enable and pwm1 in "s + hwmon(3).string() + ". The driver does not support fan control for this GPU.\n"s);
	std::filesystem::remove_all(card(4)/"gpu_od");
	requireText(refusals({{"GPUFan", "Auto, 50"}}), "GPU 1: GPUFan: There is no file "s + fanFile(4, "fan_curve").string() + ". The RX 7000 and newer GPUs need Linux 6.7 or newer.\n"s);
	put(root/"module"/"amdgpu"/"parameters"/"ppfeaturemask", "0xfff7bfff");
	requireText(refusals({{"GPUFan", "Auto, 50"}}), "GPU 1: GPUFan: Overdrive is off. Enable it with amdgpu.ppfeaturemask=0xfff7ffff as the README describes (Power, clocks and fans).\n");
	std::filesystem::remove_all(card(3)/"hwmon");
	requireText(refusals({{"GPUPowerLimit", "-10, Auto"}}), "GPU 0: there is no hwmon folder in "s + card(3).string() + ", because the amdgpu driver does not control this GPU\n"s);
}

static void failures() {
	cards();
	const auto before(files());
	const std::string file((hwmon(4)/"power1_cap").string());
	bool stuck(false);
	const AmdgpuBackend::Writer writer([&](const path &target, const std::string &command) {
		return stuck || command == "274000000" ? EINVAL : AmdgpuBackend::writeFile(target, command);
	});
	auto refused(session({{"GPUPowerLimit", "Auto, -10"}}, writer));
	requireText(joined(refused.apply()), "GPU 1: The driver refused the tuning (GPUPowerLimit: waveMiner could not write '274000000' to "s + file + " (Invalid argument)). The miner restored the previous values.\n"s);
	require(files() == before && !refused.applied(), "a refused limit changes nothing");
	auto tuning(session({{"GPUPowerLimit", "Auto, -5"}}, writer));
	tuning.apply();
	stuck = true;
	requireText(joined(tuning.restoreAll()), "GPU 1: waveMiner could not restore the tuning (GPUPowerLimit: waveMiner could not write '304000000' to "s + file
		+ " (Invalid argument)). To reset it, restart the PC or run waveMiner --reset-gpu-tuning\n"s);
}

// The driver refuses a command for the fan. The miner sets the fan after the power limit, thus it must undo the power
// limit and the completed part of the fan setting.
static void halfway() {
	for (const auto &[gpu, refused] : std::vector<std::pair<size_t, std::string>>{{0, "pwm1 204"}, {1, "fan_curve 3 81 80"}, {1, "fan_curve c"}, {1, "fan_zero_rpm_enable 0"}}) {
		cards();
		const auto before(files());
		Driver driver;
		driver.refuse = {refused};
		auto tuning(session({{"GPUPowerLimit", gpu == 0 ? "5, Auto" : "Auto, 5"}, {"GPUFan", gpu == 0 ? "80, Auto" : "Auto, 80"}}, std::ref(driver)));
		const std::string line(joined(tuning.apply()));
		if (refused == "fan_curve c") { // The restore also needs this commit. Thus it fails, and the miner reports this
			require(line.find("GPU 1: The driver refused the tuning (GPUFan: waveMiner could not write 'c' to ") == 0, line);
			require(get(hwmon(4)/"power1_cap") == "304000000", "the power limit still came back");
			continue;
		}
		require(line.find(names[gpu] + ": The driver refused the tuning (GPUFan: waveMiner could not write '"s + refused.substr(refused.find(' ') + 1) + "' to "s) == 0 && line.find(" The miner restored the previous values.\n") != std::string::npos, line);
		require(files() == before && !tuning.applied(), "undone after "s + refused);
	}
}

static void reset() {
	cards();
	Driver driver;
	{ // After a crash, the GPUs keep their settings
		AmdgpuBackend backend(root, gpus(), std::ref(driver));
		std::string why;
		for (size_t i(0) ; i < 2 ; i++) backend.read(i, why);
		std::map<int, int> curve{{GPUTuning::OD8::powerPercentage, -20}, {GPUTuning::OD8::fanZeroRPMControl, 0}};
		for (int point(0) ; point < GPUTuning::OD8::fanCurvePoints ; point++) {
			curve[GPUTuning::OD8::fanCurveTemperature1 + 2*point] = 30 + 10*point;
			curve[GPUTuning::OD8::fanCurveSpeed1 + 2*point] = 40;
		}
		require(backend.write(1, curve, why), why);
		curve.erase(GPUTuning::OD8::fanZeroRPMControl);
		curve[GPUTuning::OD8::gfxclkFmax] = 1500;
		curve[GPUTuning::OD8::uclkFmax] = 700;
		require(backend.write(0, curve, why), why);
	}
	AmdgpuBackend backend(root, std::ref(driver));
	requireText(joined(GPUTuning::reset(backend)), "AMD GPU, PCI 0000:03:00.0: Reset to the defaults of the driver: GPUPowerLimit -20 % -> 0 %, GPUCoreClockMax 1500 MHz -> 2100 MHz, GPUMemoryClockMax 700 MHz -> 875 MHz, GPUFan 40 % -> automatic\n"
		"AMD GPU, PCI 0000:04:00.0: Reset to the defaults of the driver: GPUPowerLimit -20 % -> 0 %, GPUCoreClockOffset 0 MHz, GPUMemoryClockMax 1259 MHz, GPUFan 40 %, zero RPM off -> automatic\n");
	const auto now(files());
	cards();
	auto defaults(files());
	defaults[(hwmon(3)/"power1_cap").string()] = "220000000";
	require(now == defaults && driver.committed(), "the driver's defaults");
	if (geteuid() != 0) { // Without write access, the miner resets the other settings and shows a remedy
		cards();
		put(hwmon(3)/"pwm1_enable", "1");
		std::filesystem::permissions(hwmon(3)/"power1_cap", std::filesystem::perms::owner_read);
		AmdgpuBackend locked(root);
		const std::string lines(joined(GPUTuning::reset(locked)));
		require(lines.find("PCI 0000:03:00.0: waveMiner could not reset this GPU (waveMiner could not write '220000000' to "s + (hwmon(3)/"power1_cap").string() + " (Permission denied, start waveMiner with sudo)). To reset it, restart the PC\n"s) != std::string::npos, lines);
		require(get(hwmon(3)/"pwm1_enable") == "2", "the fan was not reset");
	}
}

int main() {
	try {
		power();
		fan();
		clocks();
		changedByOthers();
		automatic();
		obstacles();
		failures();
		halfway();
		reset();
		std::filesystem::remove_all(root);
	}
	catch (const std::exception &e) {
		std::fprintf(stderr, "amdgpu-tuning: %s\n", e.what());
		return 1;
	}
	std::printf("amdgpu-tuning: every setting written in the driver's units and restored exactly, obstacles and failures told\n");
	return 0;
}
