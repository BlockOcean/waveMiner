// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

#pragma once
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <gmpxx.h>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
#include "CPUFermat.hpp"
#include "CPUSieve.hpp"

// The CPU miner. The sieve (CPUSieve) finds the candidates, and the Fermat test (CPUFermat) tests them. For each job, a
// coordinator thread starts the two steps of the sieve (remainders, then presieve) as parallel tasks. Then it starts
// one chain of sieve tasks for each primorial offset, which sieves the segments in order. The survivors of each segment
// become check batches.
// The worker threads execute the presieve steps first, then sieve segments, then checks. If many checks wait, they
// execute checks before sieve segments. Two jobs can be in progress, because the checks of the previous job keep the
// workers busy during the presieve of the next job. The miner adapts the number of checks that can remain at the start
// of the next job. It increases this number if the workers had no work during the presieve, and decreases it if too
// many checks remained. The number must be small, because the remaining checks are lost when a new block arrives.
namespace CPUMiner {

struct Job {
	uint32_t id{0};
	mpz_class target{0};
	uint64_t generation{0}; // Value of Hooks::generation when the miner took the job
};

// A candidate n = M + o + P*f with at least the minimum length. The length is the number of primes among its members,
// tested in order. M is the first multiple of P above the target of the job.
struct Found {
	uint32_t jobId{0};
	uint16_t thread{0}; // The worker that tested the candidate
	mpz_class base{0}; // n
	uint32_t length{0};
	uint64_t factor{0}; // f
	uint64_t offset{0}; // o
};

struct Setup {
	CPUSieve::Setup sieve; // Its primes, offsets, members and geometry. init sets the inverses
	std::vector<bool> required; // For each member: true if the candidate ends when the member is not prime
	uint32_t lengthTarget{0}, lengthMin{0}; // Primes of a complete tuple, and the minimum for a result
	uint32_t threads{1};
	CPUFermat::Engine fermat{CPUFermat::Engine::GMP};
};

struct Hooks {
	std::function<bool(Job&)> nextJob; // Obtains the next job. Returns false if there is none, and does not wait
	// The generation of the work. A new block increases it before the call of invalidate().
	std::function<uint64_t()> generation;
	std::function<void(const Found&)> found;
	// Entry n is the number of candidates that reached the length n, from 0 to the number of members.
	std::function<void(const std::vector<uint64_t>&)> counts;
	std::function<void(const std::string&)> failed; // The miner cannot continue
};

class Miner {
public:
	~Miner();
	// Calculates P^-1 mod p for the sieving primes and prepares the sieve. Returns false and a message if the setup is
	// not supported or if there is not enough memory.
	bool init(const Setup &setup, std::string &error);
	void start(const Hooks &hooks);
	void stop(); // Ends the threads, waits for them and drops the queued work
	void invalidate(); // For a new block: ends all jobs in progress and drops their queued work
	bool running() const {return _running;}
	CPUSieve::ISA isa() const {return _sieve.isa();}
	std::string describe() const {return _sieve.describe();}
	uint64_t slowJobs() const {return _slowJobs;} // Jobs that needed the slower remainders of GMP
	std::string timesStr() const; // How the workers used their time since start
	double inverseSeconds() const {return _inverseSeconds;}
private:
	static constexpr uint32_t batchSize = 64; // Candidates in a check batch
	struct Round { // A job in progress
		std::atomic<bool> live{false};
		uint32_t jobId{0};
		mpz_class M{0};
		std::atomic<uint32_t> stepsLeft{0}, chainsLeft{0};
		std::atomic<uint64_t> checksLeft{0}; // Check batches that wait or run
	};
	enum class Kind {Remainders, Presieve, Sieve, Check};
	struct Task {
		Kind kind;
		uint8_t round;
		uint32_t index; // The number of a step task, or of the primorial offset for sieve and check tasks
		uint32_t segment; // For sieve and check tasks
		uint32_t count; // For check tasks: the number of candidates
		std::array<uint32_t, batchSize> positions; // For check tasks: the positions in the segment
	};

	void _coordinate();
	void _work(uint16_t id);
	void _runStep(const Task &task);
	void _runSieve(const Task &task);
	void _runCheck(const Task &task, uint16_t id);
	bool _waitUntil(const std::function<bool()> &condition); // Returns false if the miner stopped
	void _finished(); // Wakes the coordinator
	void _dropDead(); // Removes the queued tasks of ended jobs. The caller must hold _mutex
	void _fail(const std::string &message, Round &round); // Ends the round. The miner accepts no more jobs

	Setup _setup;
	CPUSieve::Engine _sieve;
	std::vector<uint32_t> _inverses;
	std::vector<std::vector<uint64_t>> _bitmaps; // One segment for each offset
	uint64_t _segmentSize{0};
	double _inverseSeconds{0.};
	Hooks _hooks;

	std::array<Round, 2> _rounds;
	std::mutex _mutex;
	std::condition_variable _taskReady, _taskDone;
	std::deque<Task> _steps, _sieves, _checks;
	std::atomic<bool> _running{false}, _failed{false};
	bool _inSteps{false}; // The coordinator waits for the steps of a job
	bool _dryInSteps{false}; // A worker found no task during these steps
	uint64_t _minChecksInSteps{0};
	uint64_t _backlogLimit{0}; // Check batches that can remain when the next job starts
	std::atomic<uint64_t> _slowJobs{0};
	std::thread _coordinator;
	std::vector<std::thread> _workers;

	mutable std::mutex _timesMutex;
	std::chrono::steady_clock::time_point _start;
	std::array<double, 3> _seconds{}; // Presieve (both steps), sieve, check
};
}
