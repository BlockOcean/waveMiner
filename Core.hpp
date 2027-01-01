// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT
// Contains parts of rieMiner, (c) 2017-2025 Pttn and contributors (https://riecoin.xyz/rieMiner), MIT license

// Core finds the prime tuples. For the target of a job, it searches the candidates target + offset + primorial*factor
// for those whose pattern members are primes. The search runs on the GPUs (OpenCL::Device) or on the CPU (CPUMiner).
// The main loop transfers the jobs from the client to Core and the results from Core to the client.
#ifndef HEADER_Core_hpp
#define HEADER_Core_hpp

#include <atomic>
#include <condition_variable>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <gmpxx.h>
#include <iostream>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#include "CPUMiner.hpp"
#include "Format.hpp"
#include "OpenCL.hpp"
#include "PrimeTable.hpp"
#include "SysInfo.hpp"

using namespace std::chrono_literals;
using namespace std::string_literals;

namespace Core {
// A queue of functions for one thread, which executes them in order.
class WorkQueue {
	std::deque<std::function<void()>> _work;
	std::mutex _mutex;
	std::condition_variable _added;
public:
	void push(std::function<void()> work) {
		{
			std::lock_guard<std::mutex> lock(_mutex);
			_work.push_back(std::move(work));
		}
		_added.notify_one();
	}
	std::function<void()> pop() { // Waits while the queue is empty
		std::unique_lock<std::mutex> lock(_mutex);
		_added.wait(lock, [this] {return !_work.empty();});
		auto work(std::move(_work.front()));
		_work.pop_front();
		return work;
	}
	size_t size() {
		std::lock_guard<std::mutex> lock(_mutex);
		return _work.size();
	}
};

// What the miner searches, and how. These are the settings of the user, and the main loop adds what the client
// requires: the pattern, its rule and the widths. If a value is 0, unset or empty, init selects it, unless its comment
// states otherwise.
struct Configuration {
	uint16_t threads{0}; // CPU threads
	uint16_t sieveWorkers{0}; // Number of primorial offsets that the miner searches for each job
	// cpuFermat is the Fermat test of the CPU miner (CPUFermat): GMP, or IFMA on CPUs with AVX-512 IFMA. cpuSieveISA
	// specifies the vector instructions of the CPU sieve. If a value is unset (Auto), the miner selects the best one
	// that the CPU supports.
	std::optional<CPUFermat::Engine> cpuFermat;
	std::optional<CPUSieve::ISA> cpuSieveISA;
	bool openCL{true};
	bool openCLAllowCpuForTesting{false}; // Only for tests. No setting enables it
	uint16_t openCLPlatform{0}, openCLDevice{0};
	uint64_t openCLBatchSize{65536}, openCLReservoirMaxAgeMs{250}, openCLPoolCapacity{0}, openCLPoolTargetFill{32768}, openCLPoolMaxAgeMs{500};
	// The maximum age for the survivor pools from the third member on. If it is unset (Auto), openCLPoolMaxAgeMs
	// applies.
	std::optional<uint64_t> openCLPoolLateMaxAgeMs;
	uint32_t openCLCommandWindow{4};
	// While the last tests of a reservation run, the GPU starts the sieve of the next reservation (the parameter `next`
	// of OpenCL::Device::runPipeline). This results in 1.06% more blocks per day on an RX 9070 XT, and no change on an
	// RX 5700 XT.
	bool openCLReservationOverlap{true};
	// After a data error, the GPU discards the run and continues with the next job. If too many errors occur
	// (Instance::gpuDataErrorLimit), the GPU stops. If this value is false, the GPU stops at the first error.
	bool openCLDataErrorRecovery{true};
	// After any other error, for example a failed launch or a driver error, only the affected GPU restarts. This value
	// is the maximum number of restarts within Instance::gpuRestartWindow. If it is 0, the GPU stops at the first
	// error.
	uint32_t openCLGPURestartLimit{3};
	// The folder for the built OpenCL programs (OpenCLProgramCache). If it is empty, the miner builds the programs from
	// source at every start.
	std::filesystem::path openCLProgramCache;
	// With a program cache, the miner builds the programs for the next narrower and wider candidates in the background
	// (OpenCLProgramBuildAhead).
	bool openCLProgramBuildAhead{true};
	uint32_t openCLSegmentBits{24}, openCLExponentBits{128}, openCLPRPLocalSize{32};
	// 0 (Auto) keeps the choice of the kernel. On gfx10 to gfx12 GPUs, programs with one lane use 4 waves for wide
	// candidates (OpenCL::autoPrpWaves).
	uint32_t openCLPRPWaves{0};
	// The number of lanes of a Fermat test, which the miner selects for the candidate width at each retune. With
	// OpenCLPRPLanes = Auto (0), a GPU uses one lane below 1795 bits, 2 lanes from 1795 bits, and 4 lanes above 3592
	// bits. gfx9 GPUs use one lane above 3592 bits. The values 1, 2, 4 and 8 specify the number of lanes from
	// OpenCLPRPLanesFrom bits (0 for every width). If a width needs more lanes, the miner doubles the number. With
	// Auto, a nonzero OpenCLPRPLanesFrom replaces the limit of 1795 bits. After each fetch, the kernel uses the digits
	// for OpenCLPRPLanesReuse big columns.
	uint32_t openCLPRPLanes{0}, openCLPRPLanesFrom{0}, openCLPRPLanesReuse{1};
	uint32_t openCLPipelineDepth{2};
	uint32_t openCLSieveFarRounds{0}, openCLSieveFarStage{0};
	uint32_t openCLSieveNearSplit{0}, openCLSieveFarSplit{0};
	// The bucket fills skip the hits in words in which the slice primes left no survivor
	// (OpenCL::PipelineOptions::sieveDeadWords).
	bool openCLSieveDeadWords{false};
	// The big-prime sieve uses the primes of the table above this value (OpenCLBigPrimeStart). 0 disables the big-prime
	// sieve. If it is enabled, PrimeTableLimit can be up to 2^34 - 1.
	uint64_t openCLSieveDeepPrimeLimit{0};
	uint64_t openCLSieveWindowSegments{2};
	uint64_t primeTableLimit{0}; // The largest prime that the sieve can use
	uint64_t sieveBits{0}, sieveIterations{0}; // Each offset has sieveIterations*2^sieveBits factors
	std::vector<uint64_t> pattern{}; // The gaps between the members. The first value is 0
	std::vector<bool> patternMin{}; // The members that must be prime
	std::vector<uint64_t> primorialOffsets{};
	uint32_t primeCountTarget{0}, primeCountMin{0}; // The primes of a complete tuple, and the minimum for a result
	uint64_t initialBits{0}, initialTargetBits{0}; // In bits: the width of the candidates and of the offsets
	// The GPUs that mine together, with one Configuration for each GPU. Core uses its device (openCLPlatform,
	// openCLDevice), its OpenCL settings and its PrimeTableLimit. If the list is empty, Core uses one GPU with the
	// values above.
	std::vector<Configuration> gpus{};
	// Only in `gpus`: the number of the GPU in messages and results (--list-opencl-devices). If it is unset, the
	// position in `gpus` is the number.
	std::optional<uint16_t> gpuNumber{};
};

// The pipeline options that the settings of a GPU specify.
OpenCL::PipelineOptions pipelineOptions(const Configuration &configuration);

// The miner searches from `target` upwards. A change of another parameter, for example the pattern, requires a new
// init.
struct Job {
	bool clearPreviousJobs{false}; // A new block arrived, so the previous jobs end immediately
	uint32_t id{0};
	mpz_class target;
};

// A tuple with enough primes. The primorial is the product of the first primorialNumber primes.
// result = target rounded up to a multiple of the primorial + primorialOffset + primorialFactor*primorial
struct Result {
	uint32_t jobId;
	uint16_t threadId; // The CPU thread, or the number of the GPU, that found the tuple
	mpz_class result;
	uint32_t primeCount;
	uint16_t primorialNumber;
	uint64_t primorialFactor, primorialOffset;
};

mpz_class u64ToMpz(uint64_t value); // On Windows, the integer parameters of GMP have only 32 bits

// The duration of each init step in seconds, and the duration of the stop before it. A skipped step has the value 0.
// All GPUs execute their steps at the same time, so the value of a step is the time of the slowest GPU. deepPrimes is
// the time that the PC needs to generate the primes above 2^32 for the big-prime sieve.
struct InitTimes {
	double stop{0}, openCLSetup{0}, primeTable{0}, deepPrimes{0}, inverses{0}, upload{0}, plan{0}, total{0};
	bool openCLReused{false}, tableReused{false};
};

// A data error, a restart or a stop of a GPU. `message` is a line for the log. `details` contains the values of the
// failed check for the debug file, or it is empty.
struct GPURecovery {
	std::string message, details;
};

// The miner. init prepares it, and startThreads starts to mine the jobs that addJob adds. After stop, init can prepare
// it again. If the OpenCL settings are the same, the GPUs keep their programs and prime tables, so that a retune is
// short.
class Instance {
	// The parameters of the search, which init selects.
	uint16_t _threads{0}, _sieveWorkers{0};
	// The gaps between the members, and the distance of each member from the first member.
	std::vector<uint64_t> _pattern, _patternCumulative;
	std::vector<bool> _patternMin; // The members that must be prime
	uint16_t _primeCountTarget{0}, _primeCountMin{0};
	std::vector<uint64_t> _primorialOffsets; // The miner uses the first _sieveWorkers offsets
	// _factorMax is the number of primorial factors for each offset.
	uint64_t _sieveBits{0}, _sieveIterations{0}, _factorMax{0};
	std::vector<uint32_t> _primes32; // The prime table of the PC. With GPUs, init keeps only its first primes
	uint64_t _primeTableLimit{0}, _nPrimes{0}, _largestPrime{0};
	bool _primeTableFromFile{false};
	mpz_class _primorial; // The product of the first _primorialNumber primes
	uint64_t _primorialNumber{0};
	std::vector<std::string> _initMessages; // The reasons why the last init failed
	InitTimes _initTimes;

	std::atomic<bool> _inited{false}; // The thread for Ctrl+C reads it
	bool _keepStats{false};
	std::atomic<bool> _running{false};
	std::mutex _failureMutex;
	std::string _failure;
	std::mutex _jobMutex;
	std::deque<Job> _jobs; // The jobs that wait. Protected by _jobMutex
	std::mutex _resultMutex;
	std::vector<Result> _results;
	std::mutex _countsLock;
	std::vector<uint64_t> _tupleCounts; // Index n counts the tested candidates with at least n primes
	uint64_t _publishedSievePositions{0};

	bool _openCL{false}; // True if the GPUs mine, false if the CPU mines
	// The CPU miner and its Fermat test. They are used only if the CPU mines.
	std::unique_ptr<CPUMiner::Miner> _cpuMiner;
	CPUFermat::Engine _cpuFermat{CPUFermat::Engine::GMP};
	// A GPU that mines. It contains the OpenCL device with its context, its queues, its programs and the prime table in
	// the GPU memory. It also contains the settings of the last setup, the threads, the counters and the data errors.
	// The Instance contains what the GPUs share: the jobs, the first primes of the prime table, the totals and the
	// results.
	struct GPU {
		uint16_t index{0}; // The position in Configuration::gpus
		uint16_t number{0}; // The number of the GPU in messages and results
		std::unique_ptr<OpenCL::Device> device;
		Configuration configuration; // The settings of the last setup
		OpenCL::PipelineOptions options;
		OpenCL::TableReport tableReport; // From the last init
		bool reused{false}, tableReused{false}; // True if the device, or its prime table, is from the previous init
		// The durations in the last init: setupSeconds for the device (programs and self-test), tableSeconds for the
		// prime table.
		double setupSeconds{0.}, tableSeconds{0.};
		std::mutex profileMutex;
		// carriedProfile contains the runs before a retune or a reconnection, so that the averages continue.
		OpenCL::Profile profile, carriedProfile;
		std::deque<std::chrono::steady_clock::time_point> dataErrorTimes; // Within gpuDataErrorWindow
		std::deque<std::chrono::steady_clock::time_point> restartTimes; // Within gpuRestartWindow
		std::vector<uint64_t> tupleCounts; // Protected by _countsLock, like the totals
		uint64_t publishedSievePositions{0};
		std::thread thread, verifyThread;
		WorkQueue verifyTasks; // The checks of its receipts with GMP, in order
		// If a GPU fails while other GPUs mine, only this GPU stops. It stays stopped until reviveGPUs, or until an
		// init in which all GPUs are stopped.
		std::atomic<bool> stopped{false};
		std::string stopReason; // Protected by _gpuRecoveryMutex
		// An odd value means that the GPU is paused. The pause continues when the miner restarts. When the value
		// changes, the current run ends permanently.
		std::atomic<uint64_t> pauses{0};
	};
	std::vector<std::unique_ptr<GPU>> _gpus;
	uint64_t _jobBits{0}; // The candidate width at the last init: difficulty + 1 bits
	// The number of lanes of the Fermat tests of a GPU at the job width, for example "1 lane".
	std::string lanesStr(const GPU &gpu) const {
		const unsigned lanes(gpu.device ? gpu.device->prpLanesFor(_jobBits) : 1U);
		return std::to_string(lanes) + (lanes == 1 ? " lane"s : " lanes"s);
	}
	// _release keeps the device of each GPU (programs, queues and the prime table in the GPU memory) and the first
	// primes of the table. The next init uses them if the OpenCL settings are the same, which is usual for a restart.
	struct RetainedGPU {
		std::unique_ptr<OpenCL::Device> device;
		Configuration configuration;
		uint64_t primeTableLimit{0};
	};
	struct Retained {
		std::vector<RetainedGPU> gpus;
		uint64_t primeTableLimit{0}, primes{0}, largestPrime{0};
		std::vector<uint32_t> head;
	} _retained;
	// A reservation is one primorial offset of a job. Each GPU receives a new reservation when it is free.
	// invalidateWork ends the current job and all reservations in progress.
	struct Reservation {
		uint32_t jobId;
		mpz_class base; // The candidate with factor 0
		// `pauses` is the value of GPU::pauses when the GPU received the reservation.
		uint64_t offset, generation, pauses;
	};
	std::optional<Job> _dealtJob;
	uint32_t _dealtOffsets{0};
	uint64_t _dealtGeneration{0};
	std::atomic<uint64_t> _workGeneration{0};
	// The recovery from data errors of the GPUs (OpenCL::DeviceDataError), and the restarts of the GPUs.
	bool _openCLDataErrorRecovery{true};
	mutable std::mutex _gpuRecoveryMutex; // Also protects dataErrorTimes, restartTimes and stopReason of the GPUs
	uint64_t _gpuDataErrors{0}; // Recovered errors since the creation of the Instance
	uint32_t _openCLGPURestartLimit{3};
	uint64_t _gpuRestarts{0}; // Since the creation of the Instance
	std::vector<GPURecovery> _gpuRecoveries;

	// The steps of init. A step that fails throws an exception.
	void _chooseSearch(const Configuration &configuration);
	void _openGPUs(const Configuration &configuration);
	void _prepareTable(const Configuration &configuration);
	void _choosePrimorial(uint64_t targetBits);
	void _initGPUPipeline();
	void _initCPUMiner(const Configuration &configuration);
	void _keepGPUs(const std::vector<std::exception_ptr> &errors, const std::string &step);
	void _release(); // The opposite of init

	CPUMiner::Hooks _cpuHooks();
	void _startGPU(GPU &gpu);
	// Returns no value if there is no job, or if the GPU is stopped or paused.
	std::optional<Reservation> _takeReservation(const GPU &gpu);
	// True if the GPU must end its work on a reservation of this generation.
	bool _ended(const GPU &gpu, const uint64_t generation) const {
		return !_running || gpu.stopped || _workGeneration != generation;
	}
	// True if the GPU must drop its run. A pause also ends the run. _verify uses _ended instead, so that it completes
	// the receipts from before a pause.
	bool _dropped(const GPU &gpu, const uint64_t generation, const uint64_t pauses) const {
		return _ended(gpu, generation) || gpu.pauses != pauses;
	}
	void _manageGPUJobs(GPU &gpu);
	void _verify(GPU &gpu, const Reservation &reservation, const OpenCL::Receipt &receipt);
	void _recoverGPUDataError(GPU &gpu, const std::string& error, const std::string& details);
	void _restartGPU(GPU &gpu, const std::string& error, size_t bits);
	void _stopGPU(GPU &gpu, const std::string &reason, const std::string &failure, const std::string &details = ""s);
	void _recordFailure(const std::string& message);

	// Returns "GPU n: " for the messages of the GPU at position `gpu`, or an empty text if there is only one GPU.
	std::string _gpuPrefix(const size_t gpu) const {
		if (_gpus.size() > 1 && gpu < _gpus.size()) return "GPU "s + std::to_string(_gpus[gpu]->number) + ": "s;
		return ""s;
	}
public:
	// If init fails, inited() returns false and initMessages() returns the reason.
	void init(const Configuration &configuration);
	void startThreads(); // Requires a successful init
	void stopThreads();
	// With keepStats, the counters continue after the next init if the pattern has the same number of members.
	void stop(bool keepStats = true);
	bool inited() {return _inited;}
	bool running() {return _running;}
	std::vector<std::string> initMessages() const {return _initMessages;}

	void addJob(const Job &job);
	uint64_t availableJobs(); // The jobs that have not started
	void invalidateWork(); // Ends the work in progress, for example because of a new block
	// True if the pattern starts with one of the accepted patterns.
	bool hasAcceptedPatterns(const std::vector<std::vector<uint64_t>> &accepted) const;
	std::vector<Result> getResults(); // The results since the last call
	std::vector<uint64_t> getTupleCounts();
	std::string failure() {
		std::lock_guard<std::mutex> lock(_failureMutex);
		return _failure;
	}
	// A GPU stops after more than gpuDataErrorLimit data errors within gpuDataErrorWindow.
	static constexpr size_t gpuDataErrorLimit{3};
	static constexpr std::chrono::minutes gpuDataErrorWindow{10};
	static constexpr std::chrono::minutes gpuRestartWindow{60}; // For Configuration::openCLGPURestartLimit
	uint64_t gpuRestarts() {
		std::lock_guard<std::mutex> lock(_gpuRecoveryMutex);
		return _gpuRestarts;
	}
	uint64_t gpuDataErrorRecoveries() {
		std::lock_guard<std::mutex> lock(_gpuRecoveryMutex);
		return _gpuDataErrors;
	}
	// The data errors, the restarts and the stops of the GPUs since the last call.
	std::vector<GPURecovery> takeGPURecoveries() {
		std::lock_guard<std::mutex> lock(_gpuRecoveryMutex);
		return std::exchange(_gpuRecoveries, {});
	}
	size_t gpuCount() const {return _gpus.size();}
	// The number of the GPU at position `gpu`.
	uint16_t gpuNumber(const size_t gpu) const {return gpu < _gpus.size() ? _gpus[gpu]->number : static_cast<uint16_t>(gpu);}
	// The counters of the published receipts and of the discarded work in the current run. They are for the GPU at
	// position `gpu`, or for all GPUs.
	OpenCL::Profile openCLProfile(const std::optional<size_t> gpu = std::nullopt) {
		OpenCL::Profile p;
		for (const auto &g : _gpus) {
			if (gpu && g->index != *gpu) continue;
			std::lock_guard<std::mutex> lock(g->profileMutex);
			p.add(g->profile);
		}
		return p;
	}
	// The counters for the statistics. They contain the runs that ended with a retune (stop with keepStats) and the
	// current run, so that the averages continue. The function first adds the two profiles of each GPU, in the same way
	// as startThreads, and then adds the GPUs. Thus the totals immediately after a retune are identical to the totals
	// before it, to the last bit. In a different order, a time could round to a lower value. Telemetry::continues
	// restarts the averages when a value decreases.
	OpenCL::Profile openCLRunProfile(const std::optional<size_t> gpu = std::nullopt) {
		OpenCL::Profile p;
		for (const auto &g : _gpus) {
			if (gpu && g->index != *gpu) continue;
			OpenCL::Profile run;
			{
				std::lock_guard<std::mutex> lock(g->profileMutex);
				run = g->carriedProfile;
				run.add(g->profile);
			}
			p.add(run);
		}
		return p;
	}
	// The number of survivors that wait in each survivor pool (from the second member on). Empty if no GPU is in use.
	std::vector<uint32_t> openCLPoolCounts(const std::optional<size_t> gpu = std::nullopt) {
		std::vector<uint32_t> counts;
		for (const auto &g : _gpus) {
			if ((gpu && g->index != *gpu) || !g->device) continue;
			const auto waiting(g->device->survivorPoolCounts(static_cast<unsigned>(_pattern.size())));
			counts.resize(std::max(counts.size(), waiting.size()));
			for (size_t i(0) ; i < waiting.size() ; i++) counts[i] += waiting[i];
		}
		return counts;
	}
	// The reason why the GPU at position `gpu` stopped, or no value if it did not stop. If other GPUs mine, only the
	// GPU that failed stops.
	std::optional<std::string> gpuStopped(const size_t gpu) const {
		std::lock_guard<std::mutex> lock(_gpuRecoveryMutex);
		if (gpu >= _gpus.size() || !_gpus[gpu]->stopped) return std::nullopt;
		return _gpus[gpu]->stopReason;
	}
	// A paused GPU drops its run and receives no work until it resumes. Its device, its prime table and its counters
	// stay.
	void pauseGPU(const size_t gpu, const bool paused) {
		if (gpu >= _gpus.size() || gpuPaused(gpu) == paused) return;
		_gpus[gpu]->pauses++;
		if (_gpus[gpu]->device) _gpus[gpu]->device->notifyCancellation();
	}
	bool gpuPaused(const size_t gpu) const {return gpu < _gpus.size() && _gpus[gpu]->pauses % 2 == 1;}
	// Permits the stopped GPUs to mine again. Call it between stop and init.
	void reviveGPUs() {
		for (auto &gpu : _gpus) gpu->stopped = false;
	}
	// The published tuple counts and sieve positions of one GPU. benchmarkCounters returns the values for all GPUs.
	std::pair<std::vector<uint64_t>, uint64_t> gpuCounters(const size_t gpu) {
		std::lock_guard<std::mutex> lock(_countsLock);
		if (gpu >= _gpus.size()) return {};
		return {_gpus[gpu]->tupleCounts, _gpus[gpu]->publishedSievePositions};
	}
	// The report of the last init.
	OpenCL::TableReport openCLTableReport(const size_t gpu = 0) const {return gpu < _gpus.size() ? _gpus[gpu]->tableReport : OpenCL::TableReport{};}
	OpenCL::ProgramReport openCLProgramReport(const size_t gpu = 0) const {return gpu < _gpus.size() && _gpus[gpu]->device ? _gpus[gpu]->device->programReport() : OpenCL::ProgramReport{};}
	InitTimes initTimes() const {return _initTimes;}
	// The limit of the prime table in the last init. If the GPU has its own limit, it is returned. Otherwise, the
	// function returns the limit of the miner.
	uint64_t primeTableLimit(const std::optional<size_t> gpu = std::nullopt) const {
		if (gpu && *gpu < _gpus.size() && _gpus[*gpu]->configuration.primeTableLimit) return _gpus[*gpu]->configuration.primeTableLimit;
		return _primeTableLimit;
	}
	// The duration of the last init of each GPU, for example "GPU 0 3.21 s (device 2.80 s, table 0.41 s), GPU 1 ...".
	std::string gpuInitStr() const {
		std::string str;
		for (const auto &gpu : _gpus) {
			const auto seconds([](double s) {return doubleToString(s, 2) + " s"s;});
			str += (str.empty() ? ""s : ", "s) + "GPU "s + std::to_string(gpu->number) + " "s + (gpu->stopped ? "stopped"s
				: seconds(gpu->setupSeconds + gpu->tableSeconds) + " (device "s + seconds(gpu->setupSeconds) + ", table "s + seconds(gpu->tableSeconds) + ")"s);
		}
		return str;
	}
	std::string initTimesStr() const {
		const auto seconds([](double s) {return doubleToString(s, 3) + " s"s;});
		return "stop "s + seconds(_initTimes.stop) + ", OpenCL setup "s + seconds(_initTimes.openCLSetup) + (_initTimes.openCLReused ? " (reused)"s : ""s)
			+ ", prime table "s + seconds(_initTimes.primeTable) + (_initTimes.tableReused ? " (kept in device memory)"s : ""s)
			+ (_initTimes.deepPrimes > 0. ? ", primes past 2^32 "s + seconds(_initTimes.deepPrimes) : ""s)
			+ ", inverses "s + seconds(_initTimes.inverses) + (_openCL ? " (GPU)"s : ""s) + ", table upload "s + seconds(_initTimes.upload)
			+ ", plan "s + seconds(_initTimes.plan) + ", total "s + seconds(_initTimes.total);
	}
	std::vector<uint64_t> patternOffsets() const {return _patternCumulative;}

	// _verify changes the sieve positions and the tuple counts together, under one lock. The benchmark calculates its
	// rates from these consistent values, because the profile changes at a different time.
	std::pair<std::vector<uint64_t>, std::optional<uint64_t>> benchmarkCounters() {
		std::lock_guard<std::mutex> lock(_countsLock);
		return {_tupleCounts, _openCL ? std::optional<uint64_t>(_publishedSievePositions) : std::nullopt};
	}

	// How the CPU miner used its time since its threads started. Empty if the CPU does not mine.
	std::string cpuTaskTimesStr() const {return _cpuMiner ? _cpuMiner->timesStr() : ""s;}

	std::string paramsStr() const; // The values that init selected, for the log
	// The durations of the init steps and the details of the GPUs, for the debug file.
	std::string detailsStr() const {
		std::string str("\tInit steps: "s + initTimesStr() + "\n"s);
		for (const auto &gpu : _gpus) {
			if (gpu->device)
				str += "\tGPU "s + std::to_string(gpu->number) + ": "s + gpu->device->details() + "\n"s;
		}
		return str;
	}
	// The largest prime of the primorial, for example "617#".
	std::string primorialStr() const {return _inited ? std::to_string(_primes32[_primorialNumber - 1]) + "#"s : "-"s;}
	// The number of lanes of the Fermat tests at the job width, for example "1 lane". If the GPUs differ, the text
	// lists each GPU, for example "GPU 1: 1 lane, GPU 2: 2 lanes".
	std::string fermatLanesStr() const {
		std::string all, first;
		bool same(true);
		for (const auto &gpu : _gpus) {
			if (gpu->stopped || !gpu->device) continue;
			const std::string lanes(lanesStr(*gpu));
			if (first.empty()) first = lanes;
			same = same && lanes == first;
			all += (all.empty() ? ""s : ", "s) + "GPU "s + std::to_string(gpu->number) + ": "s + lanes;
		}
		return first.empty() ? "-"s : same ? first : all;
	}
};
}

#endif
