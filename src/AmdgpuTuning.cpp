// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

#include "AmdgpuTuning.hpp"
#ifndef _WIN32
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <sstream>
#include <unistd.h>

using namespace std::string_literals;
using std::filesystem::path;

namespace GPUTuning {
namespace {
constexpr int absent(INT_MIN); // The value of a setting that the GPU does not have
constexpr int automatic(-1); // The fan speed while the driver controls the fan. It is also the default

void set(Table &table, const int setting, const Table::Range &range, const int value) {
	table.ranges[setting] = range;
	table.values[setting] = value;
}

// If the miner cannot write the file, this function adds the reason to the obstacles of the setting `key`.
void checkWritable(Table &table, const std::string &key, const path &file) {
	if (access(file.c_str(), W_OK) != 0)
		table.obstacles[key] = "waveMiner cannot write "s + file.string() + " ("s + std::strerror(errno) + "). Grant access as the README describes (Power, clocks and fans), or start waveMiner with sudo."s;
}

path clocks(const path &device) {return device/"pp_od_clk_voltage";}
path fanCurve(const path &device) {return device/"gpu_od"/"fan_ctrl"/"fan_curve";}
path fanZeroRPM(const path &device) {return device/"gpu_od"/"fan_ctrl"/"fan_zero_rpm_enable";}

// Reads the numbers of an overdrive file, by section and line. For example, "1: 45C 30%" under "OD_FAN_CURVE:" becomes
// "OD_FAN_CURVE 1" with {45, 30}. "1" under "FAN_ZERO_RPM_ENABLE:" becomes "FAN_ZERO_RPM_ENABLE" with {1}.
using Numbers = std::map<std::string, std::vector<int>>;
Numbers overdrive(const path &file) {
	Numbers numbers;
	std::ifstream stream(file);
	std::string section;
	for (std::string line ; std::getline(stream, line) ;) {
		const size_t colon(line.find(':'));
		const std::string name(colon == std::string::npos ? ""s : line.substr(0, colon));
		std::istringstream words(line.substr(colon == std::string::npos ? 0 : colon + 1));
		std::vector<int> values;
		for (std::string word ; words >> word ;) values.push_back(std::atoi(word.c_str())); // atoi ignores the unit
		if (values.empty()) section = name;
		else numbers[section + (name.empty() ? ""s : " "s + name)] = values;
	}
	return numbers;
}
// Returns the numbers of the line if it has exactly `count` numbers, else an empty list.
std::vector<int> line(const Numbers &numbers, const std::string &name, const size_t count) {
	const auto found(numbers.find(name));
	return found != numbers.end() && found->second.size() == count ? found->second : std::vector<int>();
}
}

int AmdgpuBackend::writeFile(const path &file, const std::string &command) {
	const int descriptor(open(file.c_str(), O_WRONLY | O_TRUNC | O_CLOEXEC));
	if (descriptor < 0) return errno;
	const auto written(::write(descriptor, command.data(), command.size()));
	const int error(written < 0 ? errno : written < static_cast<ssize_t>(command.size()) ? EIO : 0);
	close(descriptor);
	return error;
}

AmdgpuBackend::AmdgpuBackend(const path &root, const std::vector<OpenCL::DeviceInfo> &gpus, const Writer &writer) : _root(root), _writer(writer) {
	for (const auto &gpu : gpus) {
		Card card;
		card.name = "PCI "s + (gpu.pci ? gpu.pci->text() : "unknown"s);
		if (gpu.pci) card.device = Sysfs::device(root, *gpu.pci);
		card.hwmon = Sysfs::hwmon(card.device);
		card.curveFan = gpu.name.rfind("gfx11", 0) == 0 || gpu.name.rfind("gfx12", 0) == 0;
		_cards.push_back(card);
	}
}

AmdgpuBackend::AmdgpuBackend(const path &root, const Writer &writer) : _root(root), _writer(writer) {
	std::error_code error;
	for (std::filesystem::directory_iterator entry(Sysfs::devices(root), error), end ; !error && entry != end ; entry.increment(error)) {
		Card card;
		card.name = "AMD GPU, PCI "s + entry->path().filename().string();
		card.device = entry->path();
		card.hwmon = Sysfs::hwmon(card.device);
		std::string driver;
		if (std::ifstream(card.hwmon/"name") >> driver && driver == "amdgpu") _cards.push_back(card);
	}
	std::sort(_cards.begin(), _cards.end(), [](const Card &a, const Card &b) {return a.device < b.device;});
}

std::optional<Table> AmdgpuBackend::read(const size_t c, std::string &why) {
	Card &card(_cards[c]);
	if (card.hwmon.empty()) {
		why = card.device.empty() ? "the PCI address is unknown"s : "there is no hwmon folder in "s + card.device.string() + ", because the amdgpu driver does not control this GPU"s;
		return std::nullopt;
	}
	Table table;
	table.amdgpu = true;
	table.ranges.resize(OD8::count);
	table.values.resize(OD8::count, absent);
	_readPower(card, table);
	_readFan(card, table);
	_readClocks(card, table);
	return table;
}

void AmdgpuBackend::_readPower(Card &card, Table &table) const {
	const std::string key("GPUPowerLimit");
	std::map<std::string, double> caps;
	for (const auto &file : {"power1_cap_default"s, "power1_cap_min"s, "power1_cap_max"s, "power1_cap"s}) {
		const auto cap(Sysfs::number(card.hwmon/file));
		if (!cap || (caps.empty() && *cap <= 0.)) {
			table.obstacles[key] = "There is no power limit in "s + (card.hwmon/file).string() + ". The driver does not support it for this GPU, or Linux is older than 5.15."s;
			return;
		}
		caps[file] = *cap;
	}
	const auto percent([initial = caps["power1_cap_default"]](const double cap) {return (cap - initial)*100./initial;});
	const int lowest(std::ceil(percent(caps["power1_cap_min"]))), highest(std::floor(percent(caps["power1_cap_max"]))), now(std::lround(percent(caps["power1_cap"])));
	table.capabilities |= OD8::powerLimit;
	set(table, OD8::powerPercentage, {lowest, highest, 0}, now);
	card.capsRead[now] = caps["power1_cap"];
	checkWritable(table, key, card.hwmon/"power1_cap");
}

// The table has the format of Overdrive8 on Windows, which uses a fan curve. A fixed speed is the same at each point.
void AmdgpuBackend::_readFan(Card &card, Table &table) const {
	const std::string key("GPUFan");
	if (std::filesystem::exists(fanCurve(card.device))) return _readFanCurve(card, table);
	const auto mode(Sysfs::number(card.hwmon/"pwm1_enable")), pwm(Sysfs::number(card.hwmon/"pwm1"));
	if (card.curveFan) table.obstacles[key] = _noOverdrive("There is no file "s + fanCurve(card.device).string() + ". The RX 7000 and newer GPUs need Linux 6.7 or newer."s);
	else if (!mode || !pwm) table.obstacles[key] = "There are no files pwm1_enable and pwm1 in "s + card.hwmon.string() + ". The driver does not support fan control for this GPU."s;
	if (table.obstacles.count(key)) return;
	// In mode 0, nothing controls the fan, and it turns at full speed.
	const int speed(*mode == 0. ? 100 : *mode == 1. ? static_cast<int>(std::lround(*pwm*100./255.)) : automatic);
	card.pwmsRead[speed] = {static_cast<int>(*mode), static_cast<int>(*pwm)};
	table.capabilities |= OD8::fanCurve;
	for (int point(0) ; point < OD8::fanCurvePoints ; point++) {
		set(table, OD8::fanCurveTemperature1 + 2*point, {0, 0, 0}, 0);
		set(table, OD8::fanCurveSpeed1 + 2*point, {0, 100, automatic}, speed);
	}
	checkWritable(table, key, card.hwmon/"pwm1_enable");
	checkWritable(table, key, card.hwmon/"pwm1");
}

// While the driver controls the fan, the points of the curve are not in the permitted ranges ("0C 0%"). The table then
// has temperatures at equal distances, so that the miner can set a curve with them.
void AmdgpuBackend::_readFanCurve(const Card &card, Table &table) const {
	const std::string key("GPUFan");
	const Numbers numbers(overdrive(fanCurve(card.device)));
	const auto temperatures(line(numbers, "OD_RANGE FAN_CURVE(hotspot temp)", 2)), speeds(line(numbers, "OD_RANGE FAN_CURVE(fan speed)", 2));
	std::vector<std::vector<int>> points;
	for (int point(0) ; point < OD8::fanCurvePoints ; point++) points.push_back(line(numbers, "OD_FAN_CURVE "s + std::to_string(point), 2));
	if (temperatures.empty() || speeds.empty() || std::any_of(points.begin(), points.end(), [](const auto &point) {return point.empty();})) {
		table.obstacles[key] = "There is no fan curve in "s + fanCurve(card.device).string();
		return;
	}
	const bool unset(std::any_of(points.begin(), points.end(), [&](const auto &point) {return point[0] < temperatures[0] || point[1] < speeds[0];}));
	for (int point(0) ; point < OD8::fanCurvePoints ; point++) {
		const int temperature(unset ? temperatures[0] + point*(temperatures[1] - temperatures[0])/(OD8::fanCurvePoints - 1) : points[point][0]);
		set(table, OD8::fanCurveTemperature1 + 2*point, {temperatures[0], temperatures[1], temperature}, temperature);
		set(table, OD8::fanCurveSpeed1 + 2*point, {speeds[0], speeds[1], automatic}, unset ? automatic : points[point][1]);
	}
	table.capabilities |= OD8::fanCurve;
	checkWritable(table, key, fanCurve(card.device));
	if (const auto zeroRPM = line(overdrive(fanZeroRPM(card.device)), "FAN_ZERO_RPM_ENABLE", 1) ; !zeroRPM.empty()) { // From Linux 6.13
		table.capabilities |= OD8::fanZeroRPM;
		set(table, OD8::fanZeroRPMControl, {0, 1, zeroRPM[0]}, zeroRPM[0]);
		checkWritable(table, key, fanZeroRPM(card.device));
	}
}

// The format of pp_od_clk_voltage:
// - "OD_SCLK:" with "0: 800Mhz" and "1: 2100Mhz" is the lowest and the highest core clock. "OD_MCLK:" is the same for
//   the memory clock.
// - "OD_RANGE:" has the ranges of these clocks.
// - The RX 9000 has "OD_SCLK_OFFSET:" with "0Mhz".
// - GPUs up to Vega 64 have a list of clock levels with their voltages, for example "7: 1590Mhz 1200mV".
void AmdgpuBackend::_readClocks(Card &card, Table &table) const {
	const path file(clocks(card.device));
	const Numbers numbers(overdrive(file));
	const auto feature([&](const std::string &key, const int capability, const int setting, const std::vector<int> &now, const std::vector<int> &range) {
		if (now.empty() || range.empty()) return false;
		table.capabilities |= capability;
		set(table, setting, {range[0], range[1], now[0]}, now[0]); // The driver does not report its default
		checkWritable(table, key, file);
		return true;
	});
	const bool memory(feature("GPUMemoryClockMax", OD8::uclkMax, OD8::uclkFmax, line(numbers, "OD_MCLK 1", 1), line(numbers, "OD_RANGE MCLK", 2)));
	const bool maximum(feature("GPUCoreClockMax", OD8::gfxclkLimits, OD8::gfxclkFmax, line(numbers, "OD_SCLK 1", 1), line(numbers, "OD_RANGE SCLK", 2)));
	const bool offset(feature("GPUCoreClockOffset", OD8::gfxclkLimits, OD8::gfxclkFmax, line(numbers, "OD_SCLK_OFFSET", 1), line(numbers, "OD_RANGE SCLK_OFFSET", 2)));
	card.coreCommand = offset ? "s "s : "s 1 "s;
	std::string reason;
	if (!std::filesystem::exists(file)) reason = _noOverdrive("There is no file "s + file.string() + ". The driver does not support clock control for this GPU."s);
	else if (numbers.count("OD_SCLK_OFFSET 1")) reason = "This version of Linux does not show the earlier offset of the core clock. Thus waveMiner cannot restore it. Use Linux 6.14 or newer."s;
	else if (!line(numbers, "OD_SCLK 1", 2).empty()) reason = "The driver of this GPU uses clock levels with voltages, and not a maximum clock. GPUPowerLimit also decreases the clocks."s;
	else reason = "This setting is not in "s + file.string() + ". The driver does not support it for this GPU."s;
	if (!maximum && !offset) table.obstacles["GPUCoreClockMax"] = table.obstacles["GPUCoreClockOffset"] = reason;
	if (!memory) table.obstacles["GPUMemoryClockMax"] = reason;
}

std::string AmdgpuBackend::_noOverdrive(const std::string &otherwise) const {
	constexpr unsigned long overdrive(0x4000), usual(0xfff7bfff); // PP_OVERDRIVE_MASK, and the default of the driver
	std::string text;
	std::ifstream(_root/"module"/"amdgpu"/"parameters"/"ppfeaturemask") >> text;
	const unsigned long mask(std::strtoul(text.c_str(), nullptr, 0));
	if (mask & overdrive) return otherwise;
	std::ostringstream option;
	option << "amdgpu.ppfeaturemask=0x" << std::hex << ((mask ? mask : usual) | overdrive);
	return "Overdrive is off. Enable it with "s + option.str() + " as the README describes (Power, clocks and fans)."s;
}

bool AmdgpuBackend::write(const size_t c, const std::map<int, int> &values, std::string &why) {
	const Card &card(_cards[c]);
	for (const auto &[setting, value] : values) {
		bool done(true);
		if (setting == OD8::powerPercentage) done = _setPower(card, value, why);
		else if (setting == OD8::fanCurveSpeed1) done = _setFan(card, values, why); // Also writes the other points
		else if (setting == OD8::gfxclkFmax) done = _commit(clocks(card.device), {card.coreCommand + std::to_string(value)}, why);
		else if (setting == OD8::uclkFmax) done = _commit(clocks(card.device), {"m 1 "s + std::to_string(value)}, why);
		else if (setting == OD8::fanZeroRPMControl) done = _commit(fanZeroRPM(card.device), {std::to_string(value)}, why);
		if (!done) return false;
	}
	return true;
}

bool AmdgpuBackend::reset(const size_t c, const std::vector<int> &settings, std::string &why) {
	const Card &card(_cards[c]);
	const auto asked([&settings](const int setting) {return settings.empty() || std::find(settings.begin(), settings.end(), setting) != settings.end();});
	std::string failed; // After an error, the miner still resets the other settings
	if (const auto initial = Sysfs::number(card.hwmon/"power1_cap_default") ; initial && asked(OD8::powerPercentage))
		_put(card.hwmon/"power1_cap", std::to_string(std::llround(*initial)), failed);
	if (asked(OD8::gfxclkFmax) && std::filesystem::exists(clocks(card.device)))
		_commit(clocks(card.device), {"r"}, failed);
	if (asked(OD8::fanCurveSpeed1) && (std::filesystem::exists(fanCurve(card.device)) || std::filesystem::exists(card.hwmon/"pwm1_enable")))
		_setFan(card, {{OD8::fanCurveSpeed1, automatic}}, failed);
	if (asked(OD8::fanZeroRPMControl) && std::filesystem::exists(fanZeroRPM(card.device)))
		_commit(fanZeroRPM(card.device), {"r"}, failed);
	why = failed;
	return failed.empty();
}

bool AmdgpuBackend::_setPower(const Card &card, const int percent, std::string &why) const {
	const auto read(card.capsRead.find(percent));
	double cap(0.);
	if (read != card.capsRead.end()) cap = read->second;
	else cap = std::round(Sysfs::number(card.hwmon/"power1_cap_default").value_or(0.)*(100. + percent)/1e8)*1e6; // The driver uses whole W
	return _put(card.hwmon/"power1_cap", std::to_string(std::llround(cap)), why);
}

bool AmdgpuBackend::_setFan(const Card &card, const std::map<int, int> &values, std::string &why) const {
	const int speed(values.at(OD8::fanCurveSpeed1));
	if (std::filesystem::exists(fanCurve(card.device))) {
		if (speed == automatic) return _commit(fanCurve(card.device), {"r"}, why);
		std::vector<std::string> points;
		for (int point(0) ; point < OD8::fanCurvePoints ; point++)
			points.push_back(std::to_string(point) + " "s + std::to_string(values.at(OD8::fanCurveTemperature1 + 2*point)) + " "s + std::to_string(values.at(OD8::fanCurveSpeed1 + 2*point)));
		return _commit(fanCurve(card.device), points, why);
	}
	const auto read(card.pwmsRead.find(speed));
	const auto [mode, pwm] = read != card.pwmsRead.end() ? read->second : speed == automatic ? std::pair<int, int>(2, 0) : std::pair<int, int>(1, std::lround(speed*2.55));
	if (!_put(card.hwmon/"pwm1_enable", std::to_string(mode), why)) return false;
	if (mode != 1) return true;
	if (!_put(card.hwmon/"pwm1", std::to_string(pwm), why)) return false;
	// The GPU rounds down the value that it receives and the value that it reports. To read the same value again, the
	// miner must sometimes write a value that is higher by 1.
	if (pwm == 255 || Sysfs::number(card.hwmon/"pwm1").value_or(pwm) >= pwm) return true;
	return _put(card.hwmon/"pwm1", std::to_string(pwm + 1), why);
}

bool AmdgpuBackend::_commit(const path &file, const std::vector<std::string> &commands, std::string &why) const {
	return std::all_of(commands.begin(), commands.end(), [&](const std::string &command) {return _put(file, command, why);}) && _put(file, "c", why);
}

bool AmdgpuBackend::_put(const path &file, const std::string &command, std::string &why) const {
	const int error(_writer(file, command));
	if (error == 0) return true;
	why += (why.empty() ? ""s : ", "s) + "waveMiner could not write '"s + command + "' to "s + file.string() + " ("s + std::strerror(error) + (error == EACCES ? ", start waveMiner with sudo)"s : ")"s);
	return false;
}
}
#endif
