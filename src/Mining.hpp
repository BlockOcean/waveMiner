// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

// Mining, from the first job to the exit code. This class contains the parts that mining for pools and nodes (main.cpp)
// and the Benchmark and Search modes (OfflineMining.hpp) have in common. A loop sends work to the miner and collects
// its results. At every RefreshInterval, it shows the rates since the previous refresh. At every StatsAverageInterval,
// it logs the averages since the start.
#ifndef HEADER_Mining_hpp
#define HEADER_Mining_hpp

#include <atomic>
#include <chrono>
#include <deque>
#include <string>
#include <vector>
#include "Client.hpp"
#include "GPUs.hpp"

class Mining {
public:
	using Clock = std::chrono::steady_clock;
	Mining(Options&, Core::Instance&, GPUs&, std::atomic<bool> &running);
	virtual ~Mining() = default;
	virtual int run(); // Mines until `running` is false (Ctrl+C) or mining ends by itself. Returns the exit code
protected:
	Options &_options; // The GPU settings can change during mining (GPUs::configure). They apply at the next start
	Core::Instance &_miner;
	GPUs &_gpus;
	std::atomic<bool> &_running;
	Clock::time_point _miningStart;
	Telemetry::Snapshot _statsStart, _statsLast; // The counters at the start of the averages, and at the last refresh
	std::deque<Telemetry::Snapshot> _recent; // At the last refreshes, for the average on the dashboard
	Clock::time_point _refreshed, _averaged; // The last times when the miner showed the rates and the averages
	Display::State _top; // The dashboard

	struct Rates { // At a refresh
		Telemetry::Rates now, recent, average; // Since the previous refresh, over averageWindow, since the start
	};
	virtual void _turn() = 0;
	virtual void _show() {logger.display().show(_top);}
	virtual std::string _time() const = 0; // At the start of each line
	virtual Telemetry::ShareRule _shareRule(const ClientInfo&) const = 0;
	virtual void _updateTop(const ClientInfo&, const Rates&) = 0; // The part of the dashboard that depends on the mode
	virtual std::string _ratesNote() const = 0; // After the rates
	virtual std::string _averageNote(const Telemetry::Rates&) const {return ""s;} // After the averages
	virtual std::vector<std::string> _averageLines() const {return {};} // Below the averages

	// Initializes the miner. If `quiet` is false, it also logs the parameters. If it fails, it logs the reasons and
	// returns false.
	bool _init(const Core::Configuration&, const ClientInfo&, bool quiet = false);
	void _giveUp(); // Ends the program, because mining cannot start
	void _startThreads(Core::Job);
	void _startStats(); // Starts the averages
	void _refresh(const ClientInfo&); // Only if RefreshInterval has passed
	// Returns the stats from `_statsStart` to `to`: r per member, the discarded work, the errors that the GPUs
	// recovered from, and the averages per GPU. It also contains the line `blocks` if this is not empty.
	std::vector<std::string> _details(const ClientInfo&, const Telemetry::Snapshot &to, const Telemetry::Rates&, const std::string &blocks = {}) const;
private:
	bool _check(); // Logs the errors of the GPUs. False if they ended mining
	bool _failed{false};
	void _showRates(const Telemetry::Snapshot &now, const Rates&); // On the dashboard
	void _logRates(const Telemetry::Snapshot &now, const Telemetry::Rates&, const std::string &sensors);
	void _logAverages(const ClientInfo&, const Telemetry::Snapshot &now, const Telemetry::Rates&);
};

#endif
