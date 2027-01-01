// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

// The Benchmark and Search modes, which mine without a server. Benchmark.hpp creates the work.
// Benchmark: at BenchmarkTimeLimit or BenchmarkPrimeCountLimit, the miner shows the averages of the run and the tuples
// found.
// Search: the miner shows and saves every tuple that it finds. It stops at the first tuple with the whole pattern,
// unless KeepRunning is enabled.
#ifndef HEADER_OfflineMining_hpp
#define HEADER_OfflineMining_hpp

#include "Mining.hpp"

class OfflineMining : public Mining {
	const bool _benchmark;
	const std::shared_ptr<Client> _client;
	uint32_t _height{0};
	std::vector<uint64_t> _found; // Whole tuples by GPU (or worker thread)
	double _elapsed() const {return Core::timeSince(_miningStart);}
	void _results(const ClientInfo&);
	void _showSearchEnd();
protected:
	void _turn() override;
	void _show() override {
		_top.uptime = _elapsed();
		Mining::_show();
	}
	std::string _time() const override {return Core::formattedTime(_elapsed());}
	Telemetry::ShareRule _shareRule(const ClientInfo &info) const override {return Telemetry::poolShareRule(info.primeCountTarget);} // The share rule of the pools
	void _updateTop(const ClientInfo&, const Rates&) override;
	std::string _ratesNote() const override {return " | difficulty "s + Core::doubleToString(_options.difficulty);}
public:
	OfflineMining(Options&, Core::Instance&, GPUs&, std::atomic<bool> &running, const std::shared_ptr<Client>&);
	int run() override;
};

#endif
