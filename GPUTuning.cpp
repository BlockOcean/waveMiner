// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

#include "GPUTuning.hpp"
#include <charconv>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <tuple>
#include "ADL.hpp"
#include "AmdgpuTuning.hpp"
#include "GPUSettings.hpp"

using namespace std::string_literals;

#ifdef _WIN32
// The Overdrive8 declarations. ADL.hpp names their source.
namespace Adl {
struct OD8SingleInitSetting { // ADLOD8SingleInitSetting
	int featureID, minValue, maxValue, defaultValue;
};
struct OD8InitSetting { // ADLOD8InitSetting
	int count, overdrive8Capabilities;
	OD8SingleInitSetting od8SettingTable[GPUTuning::OD8::count];
};
struct OD8CurrentSetting { // ADLOD8CurrentSetting
	int count;
	int Od8SettingTable[GPUTuning::OD8::count];
};
struct OD8SingleSetSetting { // ADLOD8SingleSetSetting
	int value, requested, reset; // requested: 1 sets the setting. reset: 1 selects the default of the driver
};
struct OD8SetSetting { // ADLOD8SetSetting
	int count;
	OD8SingleSetSetting od8SettingTable[GPUTuning::OD8::count];
};
static_assert(sizeof(OD8InitSetting) == 1240 && sizeof(OD8CurrentSetting) == 312 && sizeof(OD8SetSetting) == 928, "ADL's Overdrive8 structures with OD8_COUNT 77 (ADL SDK 18.1)");
}
#endif

namespace GPUTuning {
namespace {
// The features, in the order of `keys`.
enum class Feature {powerLimit, coreClockMax, coreClockOffset, memoryClockMax, fan};
constexpr std::array<Feature, 5> features{Feature::powerLimit, Feature::coreClockMax, Feature::coreClockOffset, Feature::memoryClockMax, Feature::fan};
std::string key(const Feature feature) {return keys[static_cast<size_t>(feature)];}
std::string unit(const Feature feature) {return feature == Feature::powerLimit || feature == Feature::fan ? " %"s : " MHz"s;}
template <class R> auto& field(R &request, const Feature feature) { // The value of the feature in the request
	switch (feature) {
		case Feature::powerLimit: return request.powerLimit;
		case Feature::coreClockMax: return request.coreClockMax;
		case Feature::coreClockOffset: return request.coreClockOffset;
		case Feature::memoryClockMax: return request.memoryClockMax;
		default: return request.fan;
	}
}
std::optional<int> asked(const Request &request, const Feature feature) {return field(request, feature);}
std::optional<Feature> feature(const std::string &name) {
	for (const auto f : features) {
		if (key(f) == name) return f;
	}
	return std::nullopt;
}

// Converts "-10", "+5" or, with `percent`, "60%" to a whole number. The result is empty if the text is not valid.
std::optional<int> number(std::string text, const bool percent) {
	if (percent && !text.empty() && text.back() == '%') text.pop_back();
	while (!text.empty() && (text.back() == ' ' || text.back() == '\t')) text.pop_back();
	if (!text.empty() && text[0] == '+') text.erase(0, 1);
	int value(0);
	const auto parsed(std::from_chars(text.data(), text.data() + text.size(), value));
	if (text.empty() || parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size()) return std::nullopt;
	return value;
}

int speedSetting(const int point) {return OD8::fanCurveSpeed1 + 2*point;} // Point 0 to 4
int temperatureSetting(const int point) {return OD8::fanCurveTemperature1 + 2*point;}
// True if the driver uses an offset for the core clock (RDNA4), and not a maximum. The range of an offset starts below
// 0, or it starts at 0 and the default is 0. The default of a maximum is the clock of the GPU.
bool coreOffset(const Table &table) {
	const auto &range(table.ranges[OD8::gfxclkFmax]);
	return range.minimum < 0 || (range.minimum == 0 && range.initial == 0);
}
// True if the GPU has the settings of the feature.
bool available(const Table &table, const Feature feature) {
	switch (feature) {
		case Feature::powerLimit: return table.has(OD8::powerLimit) && table.known(OD8::powerPercentage);
		case Feature::coreClockMax: return table.has(OD8::gfxclkLimits) && table.known(OD8::gfxclkFmax) && !coreOffset(table);
		case Feature::coreClockOffset: return table.has(OD8::gfxclkLimits) && table.known(OD8::gfxclkFmax) && coreOffset(table);
		case Feature::memoryClockMax: return table.has(OD8::uclkMax) && table.known(OD8::uclkFmax);
		default: return table.has(OD8::fanCurve) && table.known(OD8::fanCurveSpeed5);
	}
}
// The setting that contains the value of the feature. For the fan, this is the first speed of its curve.
int setting(const Feature feature) {
	switch (feature) {
		case Feature::powerLimit: return OD8::powerPercentage;
		case Feature::coreClockMax: case Feature::coreClockOffset: return OD8::gfxclkFmax;
		case Feature::memoryClockMax: return OD8::uclkFmax;
		default: return OD8::fanCurveSpeed1;
	}
}
std::string rangeText(const Table &table, const int setting) {
	return std::to_string(table.ranges[setting].minimum) + ".."s + std::to_string(table.ranges[setting].maximum);
}
// The settings of the fan. These are the temperatures and speeds of its curve, and zero RPM if the GPU supports it.
std::vector<int> fanSettings(const Table &table) {
	std::vector<int> settings;
	for (int point(0) ; point < OD8::fanCurvePoints ; point++) {
		settings.push_back(temperatureSetting(point));
		settings.push_back(speedSetting(point));
	}
	if (table.has(OD8::fanZeroRPM) && table.known(OD8::fanZeroRPMControl)) settings.push_back(OD8::fanZeroRPMControl);
	return settings;
}
// True if the driver controls the fan with its automatic curve. All settings of the fan then have the defaults of the
// driver.
bool automaticFan(const Table &table) {
	const auto settings(fanSettings(table));
	return std::all_of(settings.begin(), settings.end(), [&table](const int s) {return table.known(s) && table.values[s] == table.ranges[s].initial;});
}
// True if the fan has a flat curve with the speed `speed` in %.
bool flatFan(const Table &table, const int speed) {
	for (int point(0) ; point < OD8::fanCurvePoints ; point++) {
		if (!table.known(speedSetting(point)) || table.values[speedSetting(point)] != speed) return false;
	}
	return true;
}
// The present value of the feature, for example "-10 %" or "1800 MHz". For the fan, this is one of these texts:
// - "automatic" if the driver controls the fan with its automatic curve
// - "60 %" for a flat curve, or "curve 20..65 %" for a different curve. If the GPU supports zero RPM, ", zero RPM on"
//   or ", zero RPM off" follows.
std::string valueText(const Table &table, const Feature feature) {
	if (feature != Feature::fan) return std::to_string(table.values[setting(feature)]) + unit(feature);
	if (automaticFan(table)) return "automatic"s;
	int lowest(INT_MAX), highest(INT_MIN);
	for (int point(0) ; point < OD8::fanCurvePoints ; point++) {
		lowest = std::min(lowest, table.values[speedSetting(point)]);
		highest = std::max(highest, table.values[speedSetting(point)]);
	}
	std::string text(lowest == highest ? std::to_string(lowest) + " %"s : "curve "s + std::to_string(lowest) + ".."s + std::to_string(highest) + " %"s);
	if (table.has(OD8::fanZeroRPM) && table.known(OD8::fanZeroRPMControl))
		text += ", zero RPM "s + (table.values[OD8::fanZeroRPMControl] ? "on"s : "off"s);
	return text;
}

// Returns an empty text if the value is in the range of the setting, else the reason for the refusal.
std::string outside(const Table &table, const int setting, const int value, const Feature feature) {
	const auto &range(table.ranges[setting]);
	if (value >= range.minimum && value <= range.maximum) return ""s;
	return key(feature) + " "s + std::to_string(value) + unit(feature) + " is not in the range of this GPU ("s + rangeText(table, setting) + unit(feature) + ")"s;
}

// Returns the writes that set the request on the GPU. Each write has settings of one feature, as in the Overdrive8
// sample of the ADL SDK. If the GPU cannot accept the request, the result is empty, and `why` has the reason.
std::vector<Session::Step> plan(const Table &table, const Request &request, std::string &why) {
	std::vector<Session::Step> steps;
	// RDNA1 has a curve for the core clock. Later GPUs need the minimum and the maximum in the same write.
	const bool curve(table.has(OD8::gfxclkCurve));
	for (const auto f : features) {
		const auto value(asked(request, f));
		if (!value) continue;
		if (const auto obstacle = table.obstacles.find(key(f)) ; obstacle != table.obstacles.end()) {
			why = key(f) + ": "s + obstacle->second;
			return {};
		}
		if (!available(table, f)) {
			if ((f == Feature::coreClockMax || f == Feature::coreClockOffset) && table.has(OD8::gfxclkLimits) && table.known(OD8::gfxclkFmax))
				why = key(f) + ": The driver of this GPU uses "s + (coreOffset(table) ? "an offset for the core clock. Use GPUCoreClockOffset ("s : "a maximum for the core clock. Use GPUCoreClockMax ("s)
					+ rangeText(table, OD8::gfxclkFmax) + " MHz)"s;
			else
				why = key(f) + ": The driver does not support "s + (f == Feature::powerLimit ? "a power limit"s : (f == Feature::memoryClockMax ? "memory clock control"s : (f == Feature::fan ? "a fan curve"s : "core clock control"s))) + " for this GPU"s;
			return {};
		}
		Session::Step step{key(f), {}};
		if (f == Feature::fan) {
			for (int point(0) ; point < OD8::fanCurvePoints ; point++) { // The temperatures stay, and all speeds are equal
				if (!(why = outside(table, speedSetting(point), *value, f)).empty()) return {};
				step.values[temperatureSetting(point)] = table.values[temperatureSetting(point)];
				step.values[speedSetting(point)] = *value;
			}
			steps.push_back(step);
			if (table.has(OD8::fanZeroRPM) && table.known(OD8::fanZeroRPMControl) && table.values[OD8::fanZeroRPMControl] != 0)
				steps.push_back({key(f), {{OD8::fanZeroRPMControl, 0}}}); // The fan then also turns when the GPU is cool
			continue;
		}
		const int s(setting(f));
		if (!(why = outside(table, s, *value, f)).empty()) return {};
		step.values[s] = *value;
		if (s == OD8::gfxclkFmax && curve && table.known(OD8::gfxclkFreq3)) { // The sample also moves the top point of the curve
			if (!(why = outside(table, OD8::gfxclkFreq3, *value, f)).empty()) return {};
			step.values[OD8::gfxclkFreq3] = *value;
		}
		else if (s == OD8::gfxclkFmax && !curve && table.known(OD8::gfxclkFmin)) // The sample also sends the minimum unchanged
			step.values[OD8::gfxclkFmin] = table.values[OD8::gfxclkFmin];
		else if (s == OD8::uclkFmax && !curve && table.known(OD8::uclkFmin))
			step.values[OD8::uclkFmin] = table.values[OD8::uclkFmin];
		steps.push_back(step);
	}
	// GPUs with power modes (RDNA2 and later) must first change to the manual mode, as in the sample.
	if (!steps.empty() && table.has(OD8::optimizedGPUPowerMode) && table.known(OD8::optimizedPowerMode) && table.values[OD8::optimizedPowerMode] != OD8::manualPowerMode)
		steps.insert(steps.begin(), Session::Step{""s, {{OD8::optimizedPowerMode, OD8::manualPowerMode}}});
	return steps;
}

// The name of the setting in a step, and its value, for the messages. The step for the power mode has an empty key.
std::string name(const std::string &key) {return key.empty() ? "power mode"s : key;}
std::string valueText(const Table &table, const std::string &key) {
	const auto f(feature(key));
	return f ? valueText(table, *f) : std::to_string(table.values[OD8::optimizedPowerMode]);
}

// True if the settings of the step still have the written values, or the values that the driver used instead (`set`).
// If not, another program changed them. A feature that the driver does not report in `now` does not count as changed.
bool holds(const Session::Step &step, const Table &set, const Table &now) {
	const auto f(feature(step.key));
	if (f && !available(now, *f)) return true;
	return std::all_of(step.values.begin(), step.values.end(), [&](const auto &value) {
		return now.known(value.first) && (now.values[value.first] == value.second || now.values[value.first] == set.values[value.first]);
	});
}

// Describes the features in `steps` with their values before and after, for example "GPUPowerLimit 0 % -> -10 %, ...".
// If the driver reports a value that is not the written value, the text also shows the value of `request`.
std::string changes(const Table &before, const Table &after, const std::vector<Session::Step> &steps, const Request *request) {
	std::string text;
	std::vector<std::string> shown;
	for (const auto &step : steps) {
		if (std::find(shown.begin(), shown.end(), step.key) != shown.end()) continue;
		shown.push_back(step.key);
		bool differs(false);
		for (const auto &other : steps) {
			if (other.key != step.key) continue;
			for (const auto &[s, value] : other.values) differs = differs || !after.known(s) || after.values[s] != value;
		}
		const auto f(feature(step.key));
		const std::string was(valueText(before, step.key)), now(valueText(after, step.key));
		text += (text.empty() ? ""s : ", "s) + name(step.key) + " "s + (was == now ? now : was + " -> "s + now);
		if (request && differs && f && asked(*request, *f))
			text += " (asked "s + std::to_string(*asked(*request, *f)) + unit(*f) + ")"s;
	}
	return text;
}
}

std::string Request::text() const {
	std::string text;
	for (const auto f : features) {
		if (const auto value = asked(*this, f))
			text += (text.empty() ? ""s : ", "s) + key(f) + " "s + std::to_string(*value) + unit(f);
	}
	return text;
}

std::vector<Request> requests(const std::map<std::string, std::string> &values, const size_t gpus, std::string &errors) {
	std::vector<Request> requests(gpus);
	for (const auto f : features) {
		const auto value(values.find(key(f)));
		if (value == values.end()) continue;
		const auto items(GPUSettings::list(value->second));
		if (items.size() != 1 && items.size() != gpus) {
			errors += key(f) + " has "s + std::to_string(items.size()) + " values, but the number of GPUs is "s + std::to_string(gpus) + ". Specify one value for all GPUs, or one value for each GPU.\n"s;
			continue;
		}
		for (size_t i(0) ; i < gpus ; i++) {
			std::string item(items[items.size() == 1 ? 0 : i]);
			std::transform(item.begin(), item.end(), item.begin(), [](unsigned char c) {return std::tolower(c);});
			if (item == "auto") continue;
			const auto parsed(number(item, unit(f) == " %"));
			if (!parsed || (f == Feature::fan && (*parsed < 0 || *parsed > 100))) {
				errors += "'"s + items[items.size() == 1 ? 0 : i] + "' is not a valid value for "s + key(f) + ". Specify Auto or "s
					+ (f == Feature::fan ? "a fan speed in % (0 to 100)"s : (f == Feature::powerLimit ? "a whole number (in %)"s : "a whole number (in MHz)"s)) + ".\n"s;
				break;
			}
			field(requests[i], f) = *parsed;
		}
	}
	return requests;
}

std::string describe(const Table &table, const std::optional<double> memoryClock) {
	std::string text;
	for (const auto f : features) {
		if (!available(table, f)) continue;
		const int s(setting(f));
		text += (text.empty() ? ""s : ", "s) + key(f) + " "s + rangeText(table, s) + unit(f);
		if (f == Feature::memoryClockMax) { // Overdrive8 can use half of the clock that Adrenalin and the sensors show
			const double ratio(memoryClock && table.values[s] > 0 ? *memoryClock/table.values[s] : 0.);
			text += " (now "s + std::to_string(table.values[s]) + (table.amdgpu ? ", the clock of the memory controller. With GDDR6, Adrenalin shows twice this value"s
				: ratio > 1.8 && ratio < 2.2 ? ", half of the memory clock that the sensors show, "s + std::to_string(std::lround(*memoryClock)) + " MHz"s
				: (ratio > 0.9 && ratio < 1.1 ? ", as the sensors show"s : ". Compare it with the memory clock in Adrenalin"s)) + ")"s;
		}
		else if (f == Feature::fan)
			text += (table.amdgpu ? " (a fixed speed"s : " (a flat fan curve"s) + (table.has(OD8::fanZeroRPM) && table.known(OD8::fanZeroRPMControl) ? ", zero RPM off"s : ""s) + ", now "s + valueText(table, f) + ")"s;
		else
			text += " (now "s + valueText(table, f) + ")"s;
	}
	if (table.amdgpu) {
		std::map<std::string, std::string> reasons; // The names of the settings for each reason
		for (const auto &[name, reason] : table.obstacles) reasons[reason] += (reasons[reason].empty() ? ""s : ", "s) + name;
		if (text.empty()) text = "none"s;
		for (const auto &[reason, names] : reasons) text += "\n    "s + names + ": "s + reason;
		return text;
	}
	char bits[64];
	std::snprintf(bits, sizeof(bits), "capabilities 0x%x", static_cast<unsigned>(table.capabilities));
	return (text.empty() ? "no power limit, clocks or fan curve"s : text) + " | "s + bits
		+ (table.notAdjustable ? ", not adjustable now 0x"s + [&table] {char hex[16]; std::snprintf(hex, sizeof(hex), "%x", static_cast<unsigned>(table.notAdjustable)); return std::string(hex);}() : ""s);
}

std::vector<std::string> reset(Backend &backend) {
	std::vector<std::string> lines;
	for (size_t i(0) ; i < backend.size() ; i++) {
		std::string why;
		const auto before(backend.read(i, why));
		if (!before) {
			lines.push_back(backend.card(i) + ": There is nothing to reset ("s + why + ")"s);
			continue;
		}
		if (!backend.reset(i, {}, why)) {
			lines.push_back(backend.card(i) + ": waveMiner could not reset this GPU ("s + why + "). To reset it, "s + otherReset);
			continue;
		}
		const auto after(backend.read(i, why));
		std::vector<Session::Step> shown; // All features of the GPU
		for (const auto f : features) {
			if (available(*before, f)) shown.push_back({key(f), {}});
		}
		if (before->known(OD8::optimizedPowerMode) && before->has(OD8::optimizedGPUPowerMode)) shown.push_back({""s, {}});
		lines.push_back(backend.card(i) + ": Reset to the defaults of the driver"s + (after ? (shown.empty() ? ""s : ": "s + changes(*before, *after, shown, nullptr)) : " (waveMiner could not read the new values: "s + why + ")"s));
	}
	return lines;
}

std::string refusals(Backend &backend, const std::vector<Request> &requests, const std::vector<std::string> &names) {
	std::string lines;
	for (size_t i(0) ; i < std::min(requests.size(), backend.size()) ; i++) {
		if (!requests[i].any()) continue;
		std::string why;
		const auto table(backend.read(i, why));
		if (!table || plan(*table, requests[i], why).empty()) lines += names[i] + ": "s + why + "\n"s;
	}
	return lines;
}

Session::Session(std::unique_ptr<Backend> backend, const std::vector<Request> &requests, const std::vector<std::string> &names) : _backend(std::move(backend)) {
	for (size_t i(0) ; i < requests.size() ; i++) {
		GPU gpu;
		gpu.request = requests[i];
		gpu.name = i < names.size() ? names[i] : "GPU "s + std::to_string(i);
		_gpus.push_back(gpu);
	}
}

Session::~Session() {
	restoreAll();
}

std::vector<std::string> Session::apply(const std::function<bool(size_t)> &skip) {
	std::lock_guard<std::mutex> lock(_mutex);
	std::vector<std::string> lines;
	for (size_t i(0) ; i < _gpus.size() && !_closed ; i++) {
		GPU &gpu(_gpus[i]);
		if (gpu.tried || !gpu.request.any() || i >= _backend->size()) continue;
		gpu.tried = true;
		if (skip && skip(i)) {
			lines.push_back(gpu.name + ": waveMiner did not set the tuning, because the GPU stopped"s);
			continue;
		}
		std::string why;
		const auto before(_backend->read(i, why));
		const auto steps(before ? plan(*before, gpu.request, why) : std::vector<Step>());
		if (steps.empty()) {
			lines.push_back(gpu.name + ": waveMiner did not change the tuning. "s + why);
			continue;
		}
		std::map<int, int> original;
		for (const auto &step : steps) {
			for (const auto &value : step.values) original[value.first] = before->values[value.first];
		}
		size_t written(0);
		while (written < steps.size() && _backend->write(i, steps[written].values, why)) written++;
		gpu.steps.assign(steps.begin(), steps.begin() + std::min(written + 1, steps.size()));
		gpu.original = original;
		gpu.automaticFan = gpu.request.fan && automaticFan(*before);
		gpu.applied = true;
		if (written < steps.size()) { // After a refused write, the miner undoes this write and the writes before it
			const std::string refused(gpu.name + ": The driver refused the tuning ("s + name(steps[written].key) + ": "s + why + ")."s);
			const auto undone(_restore(i, ""s));
			lines.push_back(refused + (undone.first ? " The miner restored the previous values."s : " "s + undone.second));
			continue;
		}
		const auto after(_backend->read(i, why));
		gpu.set = after;
		lines.push_back(gpu.name + ": "s + (after ? changes(*before, *after, steps, &gpu.request) : gpu.request.text() + " (waveMiner could not read the new values: "s + why + ")"s));
		// The fan already had this fixed speed, probably from an earlier run. The miner restores this speed when it
		// stops.
		if (gpu.request.fan && !gpu.automaticFan && flatFan(*before, *gpu.request.fan))
			lines.push_back(gpu.name + ": The fan was at "s + std::to_string(*gpu.request.fan) + " % before the start. Thus it stays at this speed when the miner stops. If this speed is from an earlier run, "s
				+ "run waveMiner --reset-gpu-tuning. Then the driver controls the fan again."s);
	}
	return lines;
}

bool Session::applied() const {
	std::lock_guard<std::mutex> lock(_mutex);
	return std::any_of(_gpus.begin(), _gpus.end(), [](const GPU &gpu) {return gpu.applied;});
}

std::vector<std::string> Session::changed() {
	std::lock_guard<std::mutex> lock(_mutex);
	std::vector<std::string> lines;
	for (size_t i(0) ; i < _gpus.size() ; i++) {
		const GPU &gpu(_gpus[i]);
		std::string why;
		const auto now(gpu.applied && gpu.set ? _backend->read(i, why) : std::nullopt);
		if (!now) continue;
		std::map<std::string, std::string> changes; // By key, because the fan can have two steps
		for (const auto &step : gpu.steps) {
			if (!holds(step, *gpu.set, *now)) changes[step.key] = name(step.key) + " to "s + valueText(*now, step.key) + ". waveMiner set it to "s + valueText(*gpu.set, step.key) + " before"s;
		}
		for (const auto &change : changes)
			lines.push_back(gpu.name + ": Another program changed "s + change.second + ". Disable this function in the other program, or remove the setting from waveMiner."s);
	}
	return lines;
}

Session::Restored Session::restore(const size_t gpu) {
	std::lock_guard<std::mutex> lock(_mutex);
	if (gpu >= _gpus.size() || !_gpus[gpu].applied) return {};
	return {_restore(gpu, " (the GPU stopped)"s)};
}

Session::Restored Session::restoreAll() {
	std::lock_guard<std::mutex> lock(_mutex);
	_closed = true;
	Restored restored;
	for (size_t i(0) ; i < _gpus.size() ; i++) {
		if (_gpus[i].applied) restored.push_back(_restore(i, ""s));
	}
	return restored;
}

// Writes the previous values of the steps, with the last step first. If the driver controlled the fan with its
// automatic curve, the miner resets the fan, so that the driver controls it again. A setting that another program
// changed keeps its value. The line is "GPU n tuning restored: ...", or it shows what the miner could not restore. The
// miner tries this only once. After a failure, the user must use --reset-gpu-tuning.
std::pair<bool, std::string> Session::_restore(const size_t i, const std::string &when) {
	GPU &gpu(_gpus[i]);
	gpu.applied = false;
	std::string why, failed;
	const auto before(_backend->read(i, why));
	std::map<std::string, std::string> others; // By key
	for (auto step(gpu.steps.begin()) ; before && gpu.set && step != gpu.steps.end() ;) {
		if (holds(*step, *gpu.set, *before)) {
			step++;
			continue;
		}
		others[step->key] = name(step->key) + " stays at "s + valueText(*before, step->key) + ", because another program changed it from "s + valueText(*gpu.set, step->key);
		step = gpu.steps.erase(step);
	}
	std::string left;
	for (const auto &other : others) left += ". "s + other.second;
	if (gpu.steps.empty()) return {true, gpu.name + ": "s + left.substr(2)};
	for (size_t s(gpu.steps.size()) ; s-- > 0 ;) {
		std::map<int, int> values;
		for (const auto &value : gpu.steps[s].values) values[value.first] = gpu.original.at(value.first);
		std::vector<int> settings;
		for (const auto &value : values) settings.push_back(value.first);
		if (!(gpu.automaticFan && gpu.steps[s].key == key(Feature::fan) ? _backend->reset(i, settings, why) : _backend->write(i, values, why)))
			failed = why;
	}
	const auto after(_backend->read(i, why));
	if (!after)
		return {false, gpu.name + ": waveMiner restored the tuning, but it could not read the new values ("s + why + "). If the GPU still has your tuning, "s + resetHint};
	std::vector<std::string> different;
	for (const auto &[s, value] : gpu.original) {
		if (!after->known(s) || after->values[s] != value) {
			const auto f(std::find_if(gpu.steps.begin(), gpu.steps.end(), [s = s](const Step &step) {return step.values.count(s) > 0;}));
			if (f != gpu.steps.end() && std::find(different.begin(), different.end(), name(f->key)) == different.end()) different.push_back(name(f->key));
		}
	}
	if (!different.empty()) {
		std::string names;
		for (const auto &setting : different) names += (names.empty() ? ""s : ", "s) + setting;
		return {false, gpu.name + ": waveMiner could not restore the tuning ("s + names + (failed.empty() ? ""s : ": "s + failed) + "). To reset it, "s + resetHint};
	}
	return {true, gpu.name + " tuning restored"s + when + ": "s + (before ? changes(*before, *after, gpu.steps, nullptr) : "as before"s) + left};
}

#ifdef _WIN32
namespace {
// For example "ADL2_Overdrive8_Setting_Set returned the ADL error -8 (not supported)".
std::string adlError(const std::string &function, const int code) {
	std::string text("error");
	if (code == -3) text = "invalid parameter";
	else if (code == -8) text = "not supported";
	else if (code == -10) text = "adapter disabled";
	else if (code == -23) text = "start waveMiner as administrator";
	else if (code == -26) text = "driver busy";
	else if (code == -27) text = "GPU in use";
	return function + " returned the ADL error "s + std::to_string(code) + " ("s + text + ")"s;
}

// ADL with the functions for Overdrive8. The miner prefers the X2 and X3 functions, because their lists have a variable
// length. The number of Overdrive8 settings is not the same in all versions of the SDK and the driver.
struct Overdrive8 : Adl::Library {
	int (*caps)(Adl::Context, int, int*, int*, int*){nullptr}; // ADL2_Overdrive_Caps: supported, enabled, version
	int (*initX2)(Adl::Context, int, int*, int*, Adl::OD8SingleInitSetting**){nullptr};
	int (*init)(Adl::Context, int, Adl::OD8InitSetting*){nullptr};
	int (*currentX3)(Adl::Context, int, int*, int*, int**, int){nullptr};
	int (*currentX2)(Adl::Context, int, int*, int**){nullptr};
	int (*current)(Adl::Context, int, Adl::OD8CurrentSetting*){nullptr};
	int (*set)(Adl::Context, int, Adl::OD8SetSetting*, Adl::OD8CurrentSetting*){nullptr};
	Overdrive8() {
		load(caps, "ADL2_Overdrive_Caps");
		load(initX2, "ADL2_Overdrive8_Init_SettingX2_Get");
		load(init, "ADL2_Overdrive8_Init_Setting_Get");
		load(currentX3, "ADL2_Overdrive8_Current_SettingX3_Get");
		load(currentX2, "ADL2_Overdrive8_Current_SettingX2_Get");
		load(current, "ADL2_Overdrive8_Current_Setting_Get");
		load(set, "ADL2_Overdrive8_Setting_Set");
	}
};

class AdlBackend : public Backend {
	struct Card {
		std::string name, why; // why: the reason if the GPU has no Overdrive8
		int adapter{-1};
		// From ADL2_Overdrive_Caps. The miner shows it when the driver refuses a setting.
		bool enabled{true};
		int count{0}; // The number of settings from the driver, at most OD8::count
	};
	Overdrive8 _adl;
	std::vector<Card> _cards;
	// Selects the first ADL adapter of the GPU that supports Overdrive8 or a later version. If there is none, card.why
	// receives the reason.
	void _find(Card &card, const std::vector<int> &adapters) {
		if (!_adl.caps || !_adl.set || (!_adl.initX2 && !_adl.init) || (!_adl.currentX3 && !_adl.currentX2 && !_adl.current)) {
			card.why = "atiadlxx.dll does not have the Overdrive8 functions"s;
			return;
		}
		std::string other;
		for (const int adapter : adapters) {
			int supported(0), enabled(0), version(0);
			if (_adl.caps(_adl.context, adapter, &supported, &enabled, &version) != Adl::ok) continue;
			if (supported && version >= 8) {
				card.adapter = adapter;
				card.enabled = enabled != 0;
				return;
			}
			other = "Overdrive "s + std::to_string(version) + (supported ? ""s : " not supported"s);
		}
		card.why = adapters.empty() ? "ADL has no adapter at "s + card.name : (other.empty() ? "ADL does not show an Overdrive version"s : "ADL shows "s + other + ", but waveMiner needs Overdrive8"s);
	}
public:
	AdlBackend(const std::vector<OpenCL::DeviceInfo> &gpus) {
		for (const auto &gpu : gpus) {
			Card card;
			card.name = "PCI "s + (gpu.pci ? gpu.pci->text() : "unknown"s);
			if (!_adl.error.empty()) card.why = _adl.error;
			else if (!gpu.pci) card.why = "the PCI address is unknown"s;
			else _find(card, _adl.adaptersAt(*gpu.pci));
			_cards.push_back(card);
		}
	}
	AdlBackend() { // Each GPU once, by its PCI address
		if (!_adl.error.empty()) {
			Card card;
			card.name = "ADL"s;
			card.why = _adl.error;
			_cards.push_back(card);
		}
		std::vector<std::tuple<int, int, int>> slots;
		for (const auto &adapter : _adl.adapters) {
			const std::tuple<int, int, int> slot(adapter.iBusNumber, adapter.iDeviceNumber, adapter.iFunctionNumber);
			if (adapter.iBusNumber < 0 || std::find(slots.begin(), slots.end(), slot) != slots.end()) continue;
			slots.push_back(slot);
			const OpenCL::PciLocation pci{0, static_cast<uint32_t>(adapter.iBusNumber), static_cast<uint32_t>(adapter.iDeviceNumber), static_cast<uint32_t>(adapter.iFunctionNumber)};
			Card card;
			card.name = std::string(adapter.strAdapterName) + ", PCI "s + pci.text();
			_find(card, _adl.adaptersAt(pci));
			_cards.push_back(card);
		}
	}
	std::string name() const override {return "ADL Overdrive8"s;}
	size_t size() const override {return _cards.size();}
	std::string card(const size_t card) const override {return card < _cards.size() ? _cards[card].name : ""s;}
	std::optional<Table> read(const size_t c, std::string &why) override {
		if (c >= _cards.size() || _cards[c].adapter < 0) {
			why = c < _cards.size() ? _cards[c].why : "this GPU does not exist"s;
			return std::nullopt;
		}
		Card &card(_cards[c]);
		Table table;
		int result(Adl::ok);
		if (_adl.initX2) { // The ranges and the defaults
			int capabilities(0), count(OD8::count);
			Adl::OD8SingleInitSetting *list(nullptr);
			result = _adl.initX2(_adl.context, card.adapter, &capabilities, &count, &list);
			if (result == Adl::ok && list && count > 0) {
				table.capabilities = capabilities;
				for (int i(0) ; i < count ; i++) table.ranges.push_back({list[i].minValue, list[i].maxValue, list[i].defaultValue});
			}
			std::free(list);
		}
		if (table.ranges.empty() && _adl.init) {
			Adl::OD8InitSetting init{};
			init.count = OD8::count;
			result = _adl.init(_adl.context, card.adapter, &init);
			if (result == Adl::ok) {
				table.capabilities = init.overdrive8Capabilities;
				for (int i(0) ; i < (init.count > 0 && init.count <= OD8::count ? init.count : static_cast<int>(OD8::count)) ; i++)
					table.ranges.push_back({init.od8SettingTable[i].minValue, init.od8SettingTable[i].maxValue, init.od8SettingTable[i].defaultValue});
			}
		}
		if (table.ranges.empty()) {
			why = adlError("ADL2_Overdrive8_Init_Setting(X2)_Get"s, result);
			return std::nullopt;
		}
		// The present values. The values of the X2 function have priority, because the sample of the SDK uses this
		// function. The next choices are the X3 function and then the function with a list of fixed length. Only the X3
		// function also reports the features that are not adjustable at present.
		std::vector<int> x3;
		if (_adl.currentX3) {
			int notAdjustable(0), count(OD8::count);
			int *list(nullptr);
			if (_adl.currentX3(_adl.context, card.adapter, &notAdjustable, &count, &list, 0) == Adl::ok && list && count > 0) {
				table.notAdjustable = notAdjustable;
				x3.assign(list, list + count);
			}
			std::free(list);
		}
		if (_adl.currentX2) {
			int count(OD8::count);
			int *list(nullptr);
			result = _adl.currentX2(_adl.context, card.adapter, &count, &list);
			if (result == Adl::ok && list && count > 0) table.values.assign(list, list + count);
			std::free(list);
		}
		if (table.values.empty()) table.values = x3;
		if (table.values.empty() && _adl.current) {
			Adl::OD8CurrentSetting current{};
			current.count = OD8::count;
			result = _adl.current(_adl.context, card.adapter, &current);
			if (result == Adl::ok)
				table.values.assign(current.Od8SettingTable, current.Od8SettingTable + (current.count > 0 && current.count <= OD8::count ? current.count : static_cast<int>(OD8::count)));
		}
		if (table.values.empty()) {
			why = adlError("ADL2_Overdrive8_Current_Setting(X2)_Get"s, result);
			return std::nullopt;
		}
		card.count = std::min({static_cast<int>(table.ranges.size()), static_cast<int>(table.values.size()), static_cast<int>(OD8::count)});
		return table;
	}
	bool write(const size_t c, const std::map<int, int> &values, std::string &why) override {
		if (c >= _cards.size() || _cards[c].adapter < 0 || _cards[c].count <= 0) {
			why = "waveMiner could not read the Overdrive8 settings of the GPU"s;
			return false;
		}
		const Card &card(_cards[c]);
		Adl::OD8SetSetting set{};
		set.count = card.count;
		for (const auto &[setting, value] : values) {
			if (setting < 0 || setting >= set.count) {
				why = "the driver does not support the Overdrive8 setting "s + std::to_string(setting) + ", because it has only "s + std::to_string(set.count) + " settings"s;
				return false;
			}
			set.od8SettingTable[setting] = {value, 1, 0};
		}
		Adl::OD8CurrentSetting current{};
		current.count = set.count;
		const int result(_adl.set(_adl.context, card.adapter, &set, &current));
		if (result < Adl::ok) {
			why = adlError("ADL2_Overdrive8_Setting_Set"s, result) + (card.enabled ? ""s : ", and Overdrive is not enabled"s);
			return false;
		}
		return true;
	}
	// Sets `requested` and `reset` to 1 for each setting, as the sample of the SDK does for all settings.
	bool reset(const size_t c, const std::vector<int> &settings, std::string &why) override {
		const auto table(read(c, why));
		if (!table) return false;
		const Card &card(_cards[c]);
		Adl::OD8SetSetting set{};
		set.count = card.count;
		for (int i(0) ; i < set.count ; i++) {
			if (settings.empty() || std::find(settings.begin(), settings.end(), i) != settings.end())
				set.od8SettingTable[i] = {table->ranges[i].initial, 1, 1};
		}
		Adl::OD8CurrentSetting current{};
		current.count = set.count;
		const int result(_adl.set(_adl.context, card.adapter, &set, &current));
		if (result < Adl::ok) {
			why = adlError("ADL2_Overdrive8_Setting_Set"s, result) + (card.enabled ? ""s : ", and Overdrive is not enabled"s);
			return false;
		}
		return true;
	}
};
}
#endif

std::unique_ptr<Backend> backend(const std::vector<OpenCL::DeviceInfo> &gpus) {
#ifdef _WIN32
	return std::make_unique<AdlBackend>(gpus);
#else
	return std::make_unique<AmdgpuBackend>(Sysfs::root(), gpus);
#endif
}

std::unique_ptr<Backend> backend() {
#ifdef _WIN32
	return std::make_unique<AdlBackend>();
#else
	return std::make_unique<AmdgpuBackend>(Sysfs::root());
#endif
}
}
