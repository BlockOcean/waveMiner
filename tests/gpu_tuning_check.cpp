// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

// Tests the GPU tuning with a simulated Overdrive8 driver. The first GPU is like RDNA 1. It has a maximum and a curve
// for the core clock, a power limit of +5 %, and a fan curve with zero RPM. The second GPU is like RDNA 4. It has an
// offset for the core clock and power modes. The third GPU does not support Overdrive8.
// With Auto, the miner must not change the GPUs. The miner must refuse values outside the ranges of the driver before
// it writes anything, and it must change only the specified features.
// The miner must restore the previous values, and not the defaults. This applies to the exit, to a stop of the GPU
// and to the thread of a signal handler. If the driver controlled the fan with its automatic curve, the driver must
// control the fan again. If the fan already had a fixed speed, the miner must report it. If the driver refuses a
// write, the GPU must keep its previous values.
#include "GPUTuning.hpp"
#include <cstdio>
#include <set>
#include <stdexcept>
#include <thread>

using namespace std::string_literals;
using GPUTuning::OD8::Setting;

static void require(bool value, const std::string &message) {
	if (!value) throw std::runtime_error(message);
}
static bool contains(const std::string &text, const std::string &part) {return text.find(part) != std::string::npos;}
static std::string joined(const std::vector<std::string> &lines) {
	std::string text;
	for (const auto &line : lines) text += line + "\n"s;
	return text;
}
// Returns the lines, and verifies that each line agrees with the reported success or failure.
static std::string joined(const GPUTuning::Session::Restored &restored) {
	std::string text;
	for (const auto &[worked, line] : restored) {
		require(worked == (line.find("could not") == std::string::npos), "whether it worked: "s + line);
		text += line + "\n"s;
	}
	return text;
}

// A driver that accepts settings within their ranges. It does not check the power mode, because the sample of the SDK
// sets it without a check.
class Fake : public GPUTuning::Backend {
public:
	struct Card {
		std::string name;
		std::optional<GPUTuning::Table> table;
		std::string why; // The reason if there is no table
		std::vector<std::map<int, int>> writes; // All requested writes, also the refused writes
		// The numbers (from 0) of the writes that the driver refuses. For applyThenRefuse, the driver applies the
		// values and then reports a failure.
		std::set<size_t> refuse, applyThenRefuse;
		std::map<int, int> adjust; // Settings for which the driver uses this value instead of the requested value
		size_t reads{0}, resets{0};
		std::vector<std::vector<int>> settingResets; // Each reset of only some settings
	};
	std::vector<Card> cards;
	std::mutex mutex;
	std::string name() const override {return "Fake Overdrive8"s;}
	size_t size() const override {return cards.size();}
	std::string card(const size_t c) const override {return cards[c].name;}
	std::optional<GPUTuning::Table> read(const size_t c, std::string &why) override {
		std::lock_guard<std::mutex> lock(mutex);
		cards[c].reads++;
		if (!cards[c].table) why = cards[c].why;
		return cards[c].table;
	}
	bool write(const size_t c, const std::map<int, int> &values, std::string &why) override {
		std::lock_guard<std::mutex> lock(mutex);
		Card &card(cards[c]);
		const size_t number(card.writes.size());
		card.writes.push_back(values);
		if (!card.table) return false;
		if (card.refuse.count(number)) {
			why = "refused"s;
			return false;
		}
		for (const auto &[s, value] : values) {
			const auto &range(card.table->ranges.at(s));
			if (s != Setting::optimizedPowerMode && (value < range.minimum || value > range.maximum)) {
				why = "out of range"s;
				return false;
			}
		}
		for (const auto &[s, value] : values) card.table->values.at(s) = card.adjust.count(s) ? card.adjust.at(s) : value;
		if (card.applyThenRefuse.count(number)) {
			why = "partly taken"s;
			return false;
		}
		return true;
	}
	bool reset(const size_t c, const std::vector<int> &settings, std::string &why) override {
		std::lock_guard<std::mutex> lock(mutex);
		Card &card(cards[c]);
		if (!card.table) {
			why = card.why;
			return false;
		}
		if (settings.empty()) card.resets++;
		else card.settingResets.push_back(settings);
		for (size_t i(0) ; i < card.table->values.size() ; i++) {
			if (settings.empty() || std::find(settings.begin(), settings.end(), static_cast<int>(i)) != settings.end())
				card.table->values[i] = card.table->ranges[i].initial;
		}
		return true;
	}
};

// A backend that forwards all calls to a simulated driver. This driver continues to exist after the session ends.
class Forward : public GPUTuning::Backend {
	Fake &_fake;
public:
	Forward(Fake &fake) : _fake(fake) {}
	std::string name() const override {return _fake.name();}
	size_t size() const override {return _fake.size();}
	std::string card(const size_t c) const override {return _fake.card(c);}
	std::optional<GPUTuning::Table> read(const size_t c, std::string &why) override {return _fake.read(c, why);}
	bool write(const size_t c, const std::map<int, int> &values, std::string &why) override {return _fake.write(c, values, why);}
	bool reset(const size_t c, const std::vector<int> &settings, std::string &why) override {return _fake.reset(c, settings, why);}
};

static void set(GPUTuning::Table &table, const int s, const int minimum, const int maximum, const int initial, const int now) {
	table.ranges[s] = {minimum, maximum, initial};
	table.values[s] = now;
}
// Like an RX 5700 XT: core clock maximum with its curve, memory clock, power limit (at +5 %), fan curve and zero RPM
static GPUTuning::Table rdna1() {
	using namespace GPUTuning::OD8;
	GPUTuning::Table t;
	t.capabilities = gfxclkLimits | gfxclkCurve | uclkMax | powerLimit | fanZeroRPM | fanCurve;
	t.ranges.resize(count);
	t.values.resize(count);
	set(t, gfxclkFmax, 800, 2150, 2032, 2032);
	set(t, gfxclkFmin, 800, 2150, 800, 800);
	set(t, gfxclkFreq3, 800, 2150, 2032, 2032);
	set(t, uclkFmax, 625, 930, 875, 875);
	set(t, powerPercentage, -50, 50, 0, 5);
	const int temperatures[]{35, 50, 65, 80, 95}, speeds[]{20, 30, 45, 60, 75};
	for (int point(0) ; point < fanCurvePoints ; point++) {
		set(t, fanCurveTemperature1 + 2*point, 25, 100, temperatures[point], temperatures[point]);
		set(t, fanCurveSpeed1 + 2*point, 20, 100, speeds[point], speeds[point]);
	}
	set(t, fanZeroRPMControl, 0, 1, 1, 1);
	return t;
}
// Like an RX 9070 XT: core clock offset, memory clock maximum and minimum, power limit, fan curve and power modes
static GPUTuning::Table rdna4() {
	using namespace GPUTuning::OD8;
	GPUTuning::Table t;
	t.capabilities = gfxclkLimits | uclkMax | powerLimit | fanZeroRPM | fanCurve | optimizedGPUPowerMode;
	t.ranges.resize(count + 3); // A newer driver with more settings
	t.values.resize(count + 3);
	set(t, gfxclkFmax, -500, 1000, 0, 0);
	set(t, gfxclkFmin, -500, 1000, 0, 0);
	set(t, uclkFmax, 2400, 2800, 2518, 2518);
	set(t, uclkFmin, 97, 2800, 97, 97);
	set(t, powerPercentage, -30, 10, 0, 0);
	for (int point(0) ; point < fanCurvePoints ; point++) {
		set(t, fanCurveTemperature1 + 2*point, 25, 100, 40 + 10*point, 40 + 10*point);
		set(t, fanCurveSpeed1 + 2*point, 15, 100, 30 + 10*point, 30 + 10*point);
	}
	set(t, fanZeroRPMControl, 0, 1, 1, 0);
	set(t, optimizedPowerMode, 0, 3, 1, 1);
	return t;
}

// Three GPUs: RDNA 1, RDNA 4 and one without Overdrive8
static std::unique_ptr<Fake> fake() {
	auto backend(std::make_unique<Fake>());
	backend->cards.resize(3);
	backend->cards[0].name = "RX 5700 XT"s;
	backend->cards[0].table = rdna1();
	backend->cards[1].name = "RX 9070 XT"s;
	backend->cards[1].table = rdna4();
	backend->cards[2].name = "Old card"s;
	backend->cards[2].why = "Overdrive 7, not Overdrive8"s;
	return backend;
}
static const std::vector<std::string> names{"GPU 0"s, "GPU 1"s, "GPU 2"s};

static std::vector<GPUTuning::Request> requests(const std::map<std::string, std::string> &values, size_t gpus = 3) {
	std::string errors;
	const auto r(GPUTuning::requests(values, gpus, errors));
	require(errors.empty(), "unexpected errors: "s + errors);
	return r;
}

static void parsing() {
	std::string errors;
	auto r(GPUTuning::requests({{"GPUPowerLimit", "-10"}, {"GPUFan", "Auto, 60%"}, {"GPUCoreClockMax", "auto, +1800"}, {"GPUMemoryClockMax", "Auto"}}, 2, errors));
	require(errors.empty() && r.size() == 2, "parsing: "s + errors);
	require(r[0].powerLimit == -10 && r[1].powerLimit == -10, "one value for every GPU");
	require(!r[0].fan && r[1].fan == 60 && !r[0].coreClockMax && r[1].coreClockMax == 1800 && !r[0].memoryClockMax && !r[1].memoryClockMax, "one value per GPU, Auto unset");
	require(!r[0].coreClockOffset && r[1].text() == "GPUPowerLimit -10 %, GPUCoreClockMax 1800 MHz, GPUFan 60 %"s, "request text: "s + r[1].text());
	require(!GPUTuning::requests({}, 2, errors)[0].any() && errors.empty(), "no keys: nothing set");
	GPUTuning::requests({{"GPUCoreClockOffset", "-100, 0, 5"}}, 2, errors);
	require(contains(errors, "GPUCoreClockOffset has 3 values, but the number of GPUs is 2"), "a list of the wrong length: "s + errors);
	errors.clear();
	GPUTuning::requests({{"GPUFan", "120"}}, 2, errors);
	require(contains(errors, "'120' is not a valid value for GPUFan. Specify Auto or a fan speed in % (0 to 100)"), "fan above 100 %: "s + errors);
	errors.clear();
	GPUTuning::requests({{"GPUMemoryClockMax", "fast"}}, 1, errors);
	require(contains(errors, "'fast' is not a valid value for GPUMemoryClockMax. Specify Auto or a whole number (in MHz)"), "unparsable: "s + errors);
	errors.clear();
	GPUTuning::requests({{"GPUCoreClockMax", "1800%"}}, 1, errors);
	require(!errors.empty(), "% is not a MHz unit");
	for (const auto key : GPUTuning::keys)
		require(GPUTuning::perGPU(key), "a tuning key is per GPU"s);
	require(!GPUTuning::perGPU("PrimeTableLimit"), "other keys are not tuning keys");
}

static void autoLeavesAlone() {
	auto backend(fake());
	Fake &f(*backend);
	GPUTuning::Session session(std::move(backend), requests({{"GPUPowerLimit", "Auto"}}), names);
	require(session.apply().empty() && !session.applied(), "Auto: nothing applied");
	require(session.restoreAll().empty(), "Auto: nothing restored");
	for (const auto &card : f.cards)
		require(card.reads == 0 && card.writes.empty(), "Auto: the card is not even read: "s + card.name);
}

static void onlySetFeatures() {
	auto backend(fake());
	Fake &f(*backend);
	const auto before0(*f.cards[0].table), before1(*f.cards[1].table);
	GPUTuning::Session session(std::move(backend), requests({{"GPUPowerLimit", "-10, Auto, Auto"}, {"GPUCoreClockOffset", "Auto, -200, Auto"}, {"GPUFan", "Auto, 70, Auto"}}), names);
	const std::string lines(joined(session.apply()));
	require(session.applied(), "applied");
	require(f.cards[0].writes == std::vector<std::map<int, int>>{{{Setting::powerPercentage, -10}}}, "RDNA1: only the power limit written");
	auto expected(before0.values);
	expected[Setting::powerPercentage] = -10;
	require(f.cards[0].table->values == expected, "RDNA1: nothing else changed");
	require(contains(lines, "GPU 0: GPUPowerLimit 5 % -> -10 %\n"), "the line says what was and what the driver now reports:\n"s + lines);
	// On RDNA 4, the miner first sets the manual power mode. Then it writes the offset, with the same minimum, and a
	// flat fan curve with the same temperatures. Zero RPM is already disabled.
	const auto &w(f.cards[1].writes);
	require(w.size() == 3 && w[0] == std::map<int, int>{{Setting::optimizedPowerMode, 3}}
		&& w[1] == std::map<int, int>{{Setting::gfxclkFmax, -200}, {Setting::gfxclkFmin, 0}}, "RDNA4 writes");
	for (int point(0) ; point < GPUTuning::OD8::fanCurvePoints ; point++)
		require(w[2].at(Setting::fanCurveSpeed1 + 2*point) == 70 && w[2].at(Setting::fanCurveTemperature1 + 2*point) == 40 + 10*point, "a flat fan curve");
	require(contains(lines, "GPU 1: power mode 1 -> 3, GPUCoreClockOffset 0 MHz -> -200 MHz, GPUFan curve 30..70 %, zero RPM off -> 70 %, zero RPM off\n"), "RDNA4 line:\n"s + lines);
	require(!contains(lines, "GPU 2"), "Auto GPU: no line:\n"s + lines);
	// At exit, the miner restores the previous values, for example the power limit of +5 % and not the default of
	// 0 %. It restores the power mode last.
	const std::string restored(joined(session.restoreAll()));
	require(f.cards[0].table->values == before0.values && f.cards[1].table->values == before1.values, "originals restored");
	require(f.cards[1].writes.back() == std::map<int, int>{{Setting::optimizedPowerMode, 1}}, "the power mode restored last");
	require(contains(restored, "GPU 0 tuning restored: GPUPowerLimit -10 % -> 5 %\n") && contains(restored, "GPU 1 tuning restored: power mode 3 -> 1, GPUCoreClockOffset -200 MHz -> 0 MHz"),
		"restore lines:\n"s + restored);
	require(!session.applied() && session.restoreAll().empty(), "restored once");
}

static void rdna1Features() {
	auto backend(fake());
	Fake &f(*backend);
	const auto before(*f.cards[0].table);
	GPUTuning::Session session(std::move(backend), requests({{"GPUCoreClockMax", "1800"}, {"GPUMemoryClockMax", "850"}, {"GPUFan", "60"}}, 1), names);
	const std::string lines(joined(session.apply()));
	const auto &w(f.cards[0].writes);
	require(w.size() == 4 && w[0] == std::map<int, int>{{Setting::gfxclkFmax, 1800}, {Setting::gfxclkFreq3, 1800}} && w[1] == std::map<int, int>{{Setting::uclkFmax, 850}}
		&& w[3] == std::map<int, int>{{Setting::fanZeroRPMControl, 0}}, "RDNA1: the curve's top point with the maximum, the memory maximum alone, zero RPM off after the curve");
	require(contains(lines, "GPU 0: GPUCoreClockMax 2032 MHz -> 1800 MHz, GPUMemoryClockMax 875 MHz -> 850 MHz, GPUFan automatic -> 60 %, zero RPM off\n"), "line:\n"s + lines);
	// The automatic curve of the driver controlled the fan. Thus, the miner resets the curve and zero RPM, and it
	// writes the previous clocks.
	const size_t writes(w.size());
	const std::string restored(joined(session.restoreAll()));
	require(f.cards[0].table->values == before.values, "RDNA1 restored");
	require(f.cards[0].settingResets.size() == 2 && f.cards[0].settingResets[0] == std::vector<int>{Setting::fanZeroRPMControl} && f.cards[0].settingResets[1].size() == 10 && f.cards[0].resets == 0
		&& w.size() == writes + 2, "the fan reset to the driver's curve, the clocks written");
	require(contains(restored, "GPU 0 tuning restored: GPUCoreClockMax 1800 MHz -> 2032 MHz, GPUMemoryClockMax 850 MHz -> 875 MHz, GPUFan 60 %, zero RPM off -> automatic\n"), "restore line:\n"s + restored);
	// The fan already has a flat curve at the specified speed, for example from an earlier run or from MSI
	// Afterburner. The miner must report this. At exit, it must restore this speed, and it must not reset the fan.
	auto leftover(fake());
	Fake &l(*leftover);
	for (int point(0) ; point < GPUTuning::OD8::fanCurvePoints ; point++) l.cards[0].table->values[Setting::fanCurveSpeed1 + 2*point] = 49;
	l.cards[0].table->values[Setting::fanZeroRPMControl] = 0;
	const auto kept(*l.cards[0].table);
	GPUTuning::Session again(std::move(leftover), requests({{"GPUFan", "49"}}, 1), names);
	const std::string leftoverLines(joined(again.apply()));
	require(contains(leftoverLines, "GPU 0: GPUFan 49 %, zero RPM off\nGPU 0: The fan was at 49 % before the start. Thus it stays at this speed when the miner stops. If this speed is from an earlier run, run waveMiner --reset-gpu-tuning. Then the driver controls the fan again.\n"),
		"leftover fan:\n"s + leftoverLines);
	again.restoreAll();
	require(l.cards[0].table->values == kept.values && l.cards[0].settingResets.empty(), "a leftover fan restored as it was");
	auto other(fake());
	GPUTuning::Session notLeftover(std::move(other), requests({{"GPUFan", "49"}}, 1), names);
	require(!contains(joined(notLeftover.apply()), "before the start"), "no leftover note for an automatic fan");
}

static void refusals() {
	auto backend(fake());
	Fake &f(*backend);
	// If one value is out of range, the miner refuses the tuning of this GPU before it writes anything. Here, the fan
	// speed is below the minimum of the curve (20 %). It also refuses the incorrect type of core clock setting and a
	// GPU without Overdrive8.
	GPUTuning::Session session(std::move(backend), requests({{"GPUPowerLimit", "-10, -60, -10"}, {"GPUFan", "10, Auto, Auto"}}), names);
	const std::string lines(joined(session.apply()));
	require(contains(lines, "GPU 0: waveMiner did not change the tuning. GPUFan 10 % is not in the range of this GPU (20..100 %)\n"), "fan out of range:\n"s + lines);
	require(contains(lines, "GPU 1: waveMiner did not change the tuning. GPUPowerLimit -60 % is not in the range of this GPU (-30..10 %)\n"), "power out of range:\n"s + lines);
	require(contains(lines, "GPU 2: waveMiner did not change the tuning. Overdrive 7, not Overdrive8\n"), "no Overdrive8:\n"s + lines);
	for (const auto &card : f.cards)
		require(card.writes.empty(), "refused: nothing written to "s + card.name);
	require(!session.applied() && session.apply().empty(), "tried once");
	auto kinds(fake());
	Fake &k(*kinds);
	GPUTuning::Session wrong(std::move(kinds), requests({{"GPUCoreClockOffset", "-100, Auto, Auto"}, {"GPUCoreClockMax", "Auto, 2500, Auto"}}), names);
	const std::string kindLines(joined(wrong.apply()));
	require(contains(kindLines, "GPU 0: waveMiner did not change the tuning. GPUCoreClockOffset: The driver of this GPU uses a maximum for the core clock. Use GPUCoreClockMax (800..2150 MHz)\n")
		&& contains(kindLines, "GPU 1: waveMiner did not change the tuning. GPUCoreClockMax: The driver of this GPU uses an offset for the core clock. Use GPUCoreClockOffset (-500..1000 MHz)\n"),
		"core clock kinds:\n"s + kindLines);
	require(k.cards[0].writes.empty() && k.cards[1].writes.empty(), "wrong kind: nothing written");
	// A GPU whose Overdrive8 has no fan curve
	auto noFan(fake());
	noFan->cards[0].table->capabilities &= ~GPUTuning::OD8::fanCurve;
	GPUTuning::Session fanless(std::move(noFan), requests({{"GPUFan", "50"}}, 1), names);
	require(contains(joined(fanless.apply()), "GPUFan: The driver does not support a fan curve for this GPU"), "no fan curve");
}

// The check before a change during mining. It must report the values that a GPU does not accept, and it must not
// write anything.
static void refusedBefore() {
	const auto backend(fake());
	require(GPUTuning::refusals(*backend, requests({}), names).empty(), "Auto was refused");
	require(GPUTuning::refusals(*backend, requests({{"GPUPowerLimit", "-10, -10, Auto"}}), names).empty(), "what the cards can take was refused");
	const std::string lines(GPUTuning::refusals(*backend, requests({{"GPUPowerLimit", "-95, -10, -10"}}), names));
	require(lines == "GPU 0: GPUPowerLimit -95 % is not in the range of this GPU (-50..50 %)\nGPU 2: Overdrive 7, not Overdrive8\n", "the refusals:\n"s + lines);
	for (const auto &card : backend->cards) require(card.writes.empty(), "the check wrote to "s + card.name);
}

// Another program changes a setting during mining. The miner must report this. At exit, it must keep the value of the
// other program and restore the other settings.
static void changedByOthers() {
	auto backend(fake());
	Fake &f(*backend);
	const auto before0(*f.cards[0].table), before1(*f.cards[1].table);
	f.cards[1].adjust = {{Setting::powerPercentage, -9}}; // The driver changes this value, and not another program
	GPUTuning::Session session(std::move(backend), requests({{"GPUPowerLimit", "-10, -10, Auto"}, {"GPUFan", "60, Auto, Auto"}}), names);
	require(session.changed().empty(), "nothing applied: nothing changed");
	session.apply();
	require(session.changed().empty(), "nothing changed: "s + joined(session.changed()));
	f.cards[0].table->values[Setting::powerPercentage] = 0;
	require(joined(session.changed()) == "GPU 0: Another program changed GPUPowerLimit to 0 %. waveMiner set it to -10 % before. Disable this function in the other program, or remove the setting from waveMiner.\n",
		"changed:\n"s + joined(session.changed()));
	f.cards[1].adjust.clear();
	const std::string restored(joined(session.restoreAll()));
	require(restored == "GPU 0 tuning restored: GPUFan 60 %, zero RPM off -> automatic. GPUPowerLimit stays at 0 %, because another program changed it from -10 %\n"
		"GPU 1 tuning restored: power mode 3 -> 1, GPUPowerLimit -9 % -> 0 %\n", "restored:\n"s + restored);
	auto expected(before0.values);
	expected[Setting::powerPercentage] = 0;
	require(f.cards[0].table->values == expected && f.cards[1].table->values == before1.values, "the other program's value stays, the fan is given back");
	require(session.changed().empty() && session.restoreAll().empty(), "nothing applied any more");
}

static void driverRefusals() {
	// The driver refuses the fan curve. The miner must restore the power limit that it wrote before.
	auto backend(fake());
	Fake &f(*backend);
	const auto before(*f.cards[0].table);
	f.cards[0].refuse = {1};
	GPUTuning::Session session(std::move(backend), requests({{"GPUPowerLimit", "-10"}, {"GPUFan", "60"}}, 1), names);
	const std::string lines(joined(session.apply()));
	require(contains(lines, "GPU 0: The driver refused the tuning (GPUFan: refused). The miner restored the previous values.\n"), "refused write:\n"s + lines);
	require(f.cards[0].table->values == before.values && !session.applied(), "the card as it was");
	const size_t writes(f.cards[0].writes.size());
	require(session.restoreAll().empty() && f.cards[0].writes.size() == writes, "nothing more to restore");
	// The driver applies the curve but reports a failure, and then it refuses the restore. The fan had a curve of the
	// user, so the miner writes this curve instead of a reset. The miner must report the failure and explain how to
	// reset the GPU.
	auto partly(fake());
	Fake &p(*partly);
	p.cards[0].table->values[Setting::fanCurveSpeed1] = 25;
	p.cards[0].applyThenRefuse = {1};
	p.cards[0].refuse = {2};
	GPUTuning::Session stuck(std::move(partly), requests({{"GPUPowerLimit", "-10"}, {"GPUFan", "60"}}, 1), names);
	const std::string stuckLines(joined(stuck.apply()));
	require(contains(stuckLines, "GPU 0: The driver refused the tuning (GPUFan: partly taken). GPU 0: waveMiner could not restore the tuning (GPUFan: refused). To reset it, "s + GPUTuning::resetHint)
		&& contains(stuckLines, "waveMiner --reset-gpu-tuning"), "undo refused:\n"s + stuckLines);
	require(p.cards[0].table->values[Setting::powerPercentage] == 5, "the power limit still came back");
	// The driver uses another value than the requested value. The miner must show this.
	auto adjusting(fake());
	adjusting->cards[0].adjust = {{Setting::powerPercentage, -8}};
	GPUTuning::Session adjusted(std::move(adjusting), requests({{"GPUPowerLimit", "-10"}}, 1), names);
	require(contains(joined(adjusted.apply()), "GPU 0: GPUPowerLimit 5 % -> -8 % (asked -10 %)"), "adjusted by the driver");
}

static void stopsAndSignals() {
	auto backend(fake());
	Fake &f(*backend);
	const auto before0(*f.cards[0].table), before1(*f.cards[1].table);
	GPUTuning::Session session(std::move(backend), requests({{"GPUPowerLimit", "-10"}}), names);
	// GPU 1 stopped before the miner applied its tuning, so the miner must skip it.
	const std::string lines(joined(session.apply([](size_t gpu) {return gpu == 1;})));
	require(contains(lines, "GPU 1: waveMiner did not set the tuning, because the GPU stopped\n") && f.cards[1].reads == 0 && f.cards[1].writes.empty(), "a stopped GPU is skipped:\n"s + lines);
	// GPU 0 stops. The miner must restore its values only once.
	const std::string stopped(joined(session.restore(0)));
	require(contains(stopped, "GPU 0 tuning restored (the GPU stopped): GPUPowerLimit -10 % -> 5 %") && f.cards[0].table->values == before0.values, "restored on a stop:\n"s + stopped);
	const size_t writes(f.cards[0].writes.size());
	require(session.restore(0).empty() && session.restoreAll().empty() && f.cards[0].writes.size() == writes, "restored once");
	// The thread of a signal handler and the exit restore the values at the same time. Each GPU must be restored only
	// once. After this, the miner must not apply a tuning.
	auto both(fake());
	Fake &b(*both);
	GPUTuning::Session racing(std::move(both), requests({{"GPUPowerLimit", "-10, -20, Auto"}}), names);
	racing.apply();
	GPUTuning::Session::Restored handler, exit;
	std::thread signal([&] {handler = racing.restoreAll();});
	exit = racing.restoreAll();
	signal.join();
	require(handler.size() + exit.size() == 2 && b.cards[0].writes.size() == 2 && b.cards[1].writes.size() == 4, "each card restored once (GPU 1 with its power mode)");
	require(b.cards[0].table->values == before0.values && b.cards[1].table->values == before1.values, "originals after the race");
	auto late(fake());
	Fake &l(*late);
	GPUTuning::Session closed(std::move(late), requests({{"GPUPowerLimit", "-10"}}), names);
	closed.restoreAll(); // A signal before the start of the GPUs
	require(closed.apply().empty() && l.cards[0].writes.empty(), "after a signal, nothing applied");
	// The destructor of the session restores the values that are still applied. Forward permits the test to read the
	// simulated driver after this.
	const auto kept(fake());
	{
		GPUTuning::Session ending(std::make_unique<Forward>(*kept), requests({{"GPUPowerLimit", "-10"}}, 1), names);
		ending.apply();
		require(kept->cards[0].table->values[Setting::powerPercentage] == -10, "applied");
	}
	require(kept->cards[0].table->values == before0.values, "restored at the session's end");
}

static void listing() {
	const std::string one(GPUTuning::describe(rdna1(), 1742.));
	require(one == "GPUPowerLimit -50..50 % (now 5 %), GPUCoreClockMax 800..2150 MHz (now 2032 MHz), GPUMemoryClockMax 625..930 MHz (now 875, half of the memory clock that the sensors show, 1742 MHz), "
		"GPUFan 20..100 % (a flat fan curve, zero RPM off, now automatic) | capabilities 0x220f"s, "RDNA1 line: "s + one);
	const std::string four(GPUTuning::describe(rdna4(), 2518.));
	require(contains(four, "GPUCoreClockOffset -500..1000 MHz (now 0 MHz)") && !contains(four, "GPUCoreClockMax") && contains(four, "(now 2518, as the sensors show)"), "RDNA4 line: "s + four);
	require(contains(GPUTuning::describe(rdna1(), std::nullopt), "(now 875. Compare it with the memory clock in Adrenalin)"), "unknown unit");
	auto fromZero(rdna1()), offsetFromZero(rdna4());
	fromZero.ranges[Setting::gfxclkFmax].minimum = 0;
	offsetFromZero.ranges[Setting::gfxclkFmax].minimum = 0;
	require(contains(GPUTuning::describe(fromZero), "GPUCoreClockMax 0..2150 MHz") && contains(GPUTuning::describe(offsetFromZero), "GPUCoreClockOffset 0..1000 MHz"),
		"a maximum from 0 (its default the card's clock) and an offset from 0 (default 0)");
	GPUTuning::Table none;
	none.ranges.resize(GPUTuning::OD8::count);
	none.values.resize(GPUTuning::OD8::count);
	none.notAdjustable = 0x48;
	require(GPUTuning::describe(none) == "no power limit, clocks or fan curve | capabilities 0x0, not adjustable now 0x48"s, "a card without features: "s + GPUTuning::describe(none));
}

static void reset() {
	auto backend(fake());
	backend->cards[0].table->values[Setting::powerPercentage] = -10;
	const auto lines(joined(GPUTuning::reset(*backend)));
	require(backend->cards[0].resets == 1 && backend->cards[1].resets == 1, "every card reset");
	require(backend->cards[0].table->values[Setting::powerPercentage] == 0 && backend->cards[0].table->values[Setting::fanZeroRPMControl] == 1, "the driver's defaults");
	require(contains(lines, "RX 5700 XT: Reset to the defaults of the driver: GPUPowerLimit -10 % -> 0 %, GPUCoreClockMax 2032 MHz, GPUMemoryClockMax 875 MHz, GPUFan automatic\n")
		&& contains(lines, "RX 9070 XT: Reset to the defaults of the driver: GPUPowerLimit 0 %, GPUCoreClockOffset 0 MHz, GPUMemoryClockMax 2518 MHz, GPUFan curve 30..70 %, zero RPM off -> automatic, power mode 1\n")
		&& contains(lines, "Old card: There is nothing to reset (Overdrive 7, not Overdrive8)\n"), "reset lines:\n"s + lines);
}

int main() {
	try {
		parsing();
		autoLeavesAlone();
		onlySetFeatures();
		rdna1Features();
		refusals();
		refusedBefore();
		changedByOthers();
		driverRefusals();
		stopsAndSignals();
		listing();
		reset();
	}
	catch (const std::exception &e) {
		std::fprintf(stderr, "gpu-tuning: %s\n", e.what());
		return 1;
	}
	std::printf("gpu-tuning: parsing, Auto, set features only, automatic and leftover fans, ranges, driver refusals, stops, signals, listing and reset as expected\n");
	return 0;
}
