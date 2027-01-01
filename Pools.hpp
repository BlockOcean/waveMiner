// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

// Pool mode. This scheduler manages the pools of the user, in their order of priority, and the dev fee periods on the
// dev pool. The miner mines on the first pool that works. Another pool connects in the background, and only when it is
// necessary:
// - If the connection to the current pool ends, the miner immediately connects to it again, once. If this fails, the
//   miner connects to the next pools in their order.
// - While the miner uses a pool with a lower priority, it attempts to connect to the higher pools every 30 s. It
//   returns to a higher pool when that pool has worked for 2 minutes. The lower pool remains connected for 10 s, so
//   that it can answer the last shares.
// - The miner connects to a failed pool again after 30 s, or after 10 s while no pool works. After a refused login, it
//   waits 5 minutes.
// The miner sends a share only on the connection that supplied its job. If that connection ended, the share is stale.
// Nodes after the pools (Host = http://...) are the last entry of the list. The miner uses them for solo mining
// (Solo.hpp) when no pool answers. A block then pays the payout address, and the dev fee comes from the reward of the
// block. The share rule of the pools still applies.
// Dev fee (DevFee.hpp): the miner mines DevFee minutes of every 100 on the dev pool. Time on nodes and on pools at
// blockocean.com does not count. The dev pool connects in the background when a dev fee period is due. If the miner
// cannot connect to it, the miner skips the period and does not add it later. The pool of the user remains connected
// during a dev fee period.
#ifndef HEADER_Pools_hpp
#define HEADER_Pools_hpp

#include "Stratum.hpp"

class Pools : public NetworkedClient {
	using Clock = std::chrono::steady_clock;
	enum class State {Idle, Connecting, Up, Down};
	struct Pool {
		Server server;
		std::vector<Server> nodes; // For solo mining. Empty if this entry is a pool
		bool exempt{false}; // The time on this pool does not count for the dev fee
		std::shared_ptr<NetworkedClient> client;
		std::future<void> connecting;
		State state{State::Idle};
		Clock::time_point since, retryAt; // The start of the current state, and the time of the next attempt
		std::optional<Clock::time_point> left; // When the miner changed to another pool
		bool retryNow{false}; // Connect immediately after the end of a connection during mining, or after a redirection
	};
	const Options _options;
	Clock::duration _failbackAfter, _retryAfter, _refusedRetryAfter, _leaveGrace;
	std::vector<Pool> _pools; // The pools of the user
	std::optional<size_t> _active; // The current pool of the user
	Pool _dev;
	enum class DevState {Off, Waiting, Connecting, Ready, Mining, Closing} _devState{DevState::Off};
	DevFee::Schedule _schedule;
	Clock::time_point _devSince, _lastStep;
	double _devSeconds{0.};
	uint64_t _stretches{0}, _skipped{0}, _source{0}; // _source increases at each change of pools, for the miner
	struct Issued { // The pool and the connection of a job
		Pool *pool;
		uint64_t session;
	};
	std::map<uint32_t, Issued> _issued;
public:
	struct DevFeeStatus {
		bool active{false}; // True during a dev fee period
		double seconds{0.}; // The total of all dev fee periods
		uint64_t stretches{0}, skipped{0};
	};
private:
	mutable std::mutex _infoMutex; // Protects the next three members. step() updates them, and other threads can read them
	std::vector<const char*> _doing; // The status of each pool of the user
	DevFeeStatus _devFeeStatus;
	std::optional<ClientInfo> _info; // Of the current pool
	std::optional<ClientInfo> _poolRule; // The share rule of the last pool, which also applies during solo mining

	void _connect(Pool&);
	void _update(Pool&, Clock::time_point now); // After the connection attempt, or while the pool is connected
	void _choose(Clock::time_point now);
	void _devFee(bool mining, double seconds, Clock::time_point now);
	void _skip(const std::string &why);
	Pool* _source_() {return _devState == DevState::Mining ? &_dev : _active ? &_pools[*_active] : nullptr;}
	const Pool* _source_() const {return _devState == DevState::Mining ? &_dev : _active ? &_pools[*_active] : nullptr;}
public:
	Pools(const Options&);
	Pools(const Pools&) = delete;
	Pools& operator=(const Pools&) = delete;
	~Pools();
	void connect() {}
	void step(bool mining); // For each turn of the main loop. `mining` is true while the miner runs
	std::optional<ClientInfo> info() const;
	std::optional<Core::Job> getJob();
	void handleResult(const Core::Result&);
	std::string server() const; // The current pool, or the first pool if there is none
	bool devFeeActive() const {return _devState == DevState::Mining;}
	// The number of seconds in the current dev fee period.
	double devFeeMined() const {return devFeeActive() ? std::chrono::duration<double>(Clock::now() - _devSince).count() : 0.;}
	bool devFee() const {return _devState != DevState::Off;}
	bool feeApplies() const {return _devState != DevState::Off && _active && !_pools[*_active].exempt;}
	std::string devFeeSummary() const;
	// The pools of the user with their status: mining, connected, connecting, login refused, failed or standby.
	std::vector<std::pair<std::string, std::string>> servers() const;
	DevFeeStatus devFeeStatus() const;
};

#endif
