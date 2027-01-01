// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT
// Contains parts of rieMiner, (c) 2017-2025 Pttn and contributors (https://riecoin.xyz/rieMiner), MIT license

#include "Core.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>
#include "PrimorialOffsets.hpp"

namespace Core {
// With GPUs, the PC keeps only this number of primes. A primorial has at most 65535 primes, so they are always
// sufficient.
constexpr uint64_t primeTableHead(65536);
constexpr size_t maxSieveWorkers(64);

mpz_class u64ToMpz(const uint64_t value) {
	mpz_class number;
	mpz_import(number.get_mpz_t(), 1, -1, sizeof(value), 0, 0, &value);
	return number;
}

void Instance::init(const Configuration &configuration) {
	_initMessages.clear();
	if (_inited) {
		_initMessages.push_back("The miner is already initialized. Stop it before you initialize it again.\n"s);
		return;
	}
	const auto start(std::chrono::steady_clock::now());
	_initTimes = InitTimes{_initTimes.stop};
	_failure.clear();
	_openCL = configuration.openCL;
	try {
		_chooseSearch(configuration);
		_openGPUs(configuration);
		_prepareTable(configuration);
		_choosePrimorial(configuration.initialTargetBits);
		if (_openCL) _initGPUPipeline();
		else _initCPUMiner(configuration);
		_inited = true;
	}
	catch (const std::bad_alloc&) {
		_initMessages.push_back("There is not enough memory. Set a lower PrimeTableLimit.\n"s);
	}
	catch (const std::exception &error) {
		_initMessages.push_back(error.what() + "\n"s);
	}
	_retained = {};
	if (!_inited) {
		for (auto &gpu : _gpus) gpu->device.reset();
	}
	_initTimes.total = timeSince(start);
}

// Calculates SieveWorkers = Auto for the CPU, which is the part of the threads that the sieve needs. This part
// decreases for longer candidates, because their Fermat tests need more of the time. It decreases more slowly for
// longer patterns.
static size_t cpuSieveWorkers(const size_t members, const uint64_t targetBits, const uint16_t threads, const CPUFermat::Engine fermat) {
	constexpr std::array<double, 7> fall{0.0059, 0.0037, 0.0021, 0.0013, 0.00088, 0.00065, 0.00053}; // 4 to 10 members
	if (members < 4) return 1;
	double share(std::min(1., std::exp(-fall[std::min(members - 4, fall.size() - 1)]*(static_cast<double>(targetBits) - 40.))));
	// The tests are faster with IFMA, so the sieve needs a larger part of the threads.
	constexpr double ifmaSpeedup(2.7);
	if (fermat == CPUFermat::Engine::IFMA) share /= share + (1. - share)/ifmaSpeedup;
	return static_cast<size_t>(std::ceil(share*threads));
}

// Calculates PrimeTableLimit = Auto for the CPU. GPUSettings calculates it for the GPUs. Longer candidates need a
// higher limit, but longer patterns need a lower limit. The prime table and the lists must fit in an eighth of the
// memory.
static uint64_t automaticTableLimit(const size_t members, const uint64_t bits, const uint16_t threads) {
	uint64_t limit(std::pow(bits, 6.)/std::pow(2., 3.*members + 7.));
	if (threads > 32) limit = limit*32/threads;
	const uint64_t memory(sysInfo.getPhysicalMemory()), unknown(uint64_t(1) << 33);
	return std::min(limit, std::clamp((memory > 0 ? memory : unknown)/8, uint64_t(1) << 26, uint64_t(1) << 32));
}

// Selects the pattern, its primorial offsets, the number of sieve workers and the size of the sieve.
void Instance::_chooseSearch(const Configuration &configuration) {
	_threads = configuration.threads > 0 ? configuration.threads : std::max(1U, std::thread::hardware_concurrency());
	_cpuFermat = configuration.cpuFermat.value_or(CPUFermat::best());
	if (!_openCL && _cpuFermat == CPUFermat::Engine::IFMA && !CPUFermat::ifmaSupported())
		throw std::invalid_argument("CPUFermat is IFMA, but this CPU does not have AVX-512 IFMA, or the operating system does not support AVX-512. Set CPUFermat = Auto.");

	_pattern = configuration.pattern;
	_patternCumulative.resize(_pattern.size());
	std::partial_sum(_pattern.begin(), _pattern.end(), _patternCumulative.begin());
	_patternMin = configuration.patternMin;
	_primeCountTarget = configuration.primeCountTarget;
	_primeCountMin = configuration.primeCountMin;
	_jobBits = configuration.initialBits + 1;

	_primorialOffsets = configuration.primorialOffsets.empty() ? builtInOffsets(_pattern, configuration.initialBits) : configuration.primorialOffsets;
	if (_primorialOffsets.empty())
		throw std::invalid_argument("There are no built-in primorial offsets for this pattern. Set PrimorialOffsets.");
	size_t workers(configuration.sieveWorkers);
	if (workers == 0) workers = _openCL ? 2 : cpuSieveWorkers(_pattern.size(), configuration.initialTargetBits, _threads, _cpuFermat);
	workers = std::min({workers, _threads - size_t(1), maxSieveWorkers, _primorialOffsets.size()});
	_sieveWorkers = static_cast<uint16_t>(std::max<size_t>(workers, 1));

	// Auto selects 2^35 factors for each offset on the GPUs and 2^28 on the CPU. The CPU sieve is fastest with segments
	// of 2^22 positions.
	_sieveBits = configuration.sieveBits > 0 ? configuration.sieveBits : _openCL ? 25 : 22;
	if (_sieveBits < 6 || _sieveBits > 31)
		throw std::invalid_argument("SieveBits = " + std::to_string(_sieveBits) + " is invalid. Specify a number from 6 to 31, or 0 for the automatic value.");
	_sieveIterations = configuration.sieveIterations > 0 ? configuration.sieveIterations : _openCL ? 1024 : std::max<uint64_t>(1, (uint64_t(1) << 28) >> _sieveBits);
	if (_sieveIterations > (_openCL ? UINT64_MAX : UINT32_MAX) >> _sieveBits)
		throw std::invalid_argument("SieveIterations = " + std::to_string(_sieveIterations) + " with SieveBits = " + std::to_string(_sieveBits) + " is too large. A reservation must have less than "
			+ (_openCL ? "2^64 positions." : "2^32 positions on the CPU."));
	_factorMax = _sieveIterations << _sieveBits;
}

// Executes `setup` for all GPUs that are not stopped, at the same time and each in its own thread. Returns the
// exception of each GPU, which is null if there was no error.
template <class GPUs, class Setup>
static std::vector<std::exception_ptr> forEachGPU(GPUs &gpus, Setup setup) {
	std::vector<std::exception_ptr> errors(gpus.size());
	std::vector<std::thread> threads;
	for (size_t i(0) ; i < gpus.size() ; i++) {
		if (gpus[i]->stopped) continue;
		threads.emplace_back([&, i] {
			try {setup(*gpus[i]);}
			catch (...) {errors[i] = std::current_exception();}
		});
	}
	for (auto &thread : threads) thread.join();
	return errors;
}

// True if both configurations have the same settings for the OpenCL device, its programs and its pipeline. Then the
// next init can use the device again. _prepareTable compares PrimeTableLimit.
static bool sameOpenCLSetup(const Configuration &a, const Configuration &b) {
	const auto key([](const Configuration &c) {
		return std::tie(c.openCL, c.openCLAllowCpuForTesting, c.openCLPlatform, c.openCLDevice, c.openCLBatchSize, c.openCLReservoirMaxAgeMs,
			c.openCLPoolCapacity, c.openCLPoolTargetFill, c.openCLPoolMaxAgeMs, c.openCLPoolLateMaxAgeMs, c.openCLCommandWindow,
			c.openCLSegmentBits, c.openCLExponentBits, c.openCLPRPLocalSize, c.openCLPRPWaves, c.openCLPRPLanes, c.openCLPRPLanesFrom, c.openCLPRPLanesReuse, c.openCLPipelineDepth,
			c.openCLSieveFarRounds, c.openCLSieveFarStage,
			c.openCLSieveNearSplit, c.openCLSieveFarSplit, c.openCLSieveDeadWords, c.openCLSieveDeepPrimeLimit,
			c.openCLSieveWindowSegments);
	});
	return key(a) == key(b);
}

// Creates the OpenCL devices of the GPUs, and builds and tests their programs. If the settings of a GPU did not change,
// it uses the device from the last init again.
void Instance::_openGPUs(const Configuration &configuration) {
	if (!_openCL) {
		_gpus.clear();
		return;
	}
	if (configuration.initialBits >= OpenCL::Device::maxBits)
		throw std::invalid_argument("The GPUs can test candidates of up to " + std::to_string(OpenCL::Device::maxBits) + " bits. For larger candidates, set ComputeBackend = CPU.");
	const auto configurations(configuration.gpus.empty() ? std::vector<Configuration>{configuration} : configuration.gpus);
	// If the number of GPUs changed, the statistics cannot continue.
	if (_gpus.size() != configurations.size()) {
		_keepStats = false;
		_gpus.clear();
		for (size_t i(0) ; i < configurations.size() ; i++) {
			_gpus.push_back(std::make_unique<GPU>());
			_gpus.back()->index = static_cast<uint16_t>(i);
		}
	}
	// A GPU that stopped stays stopped. But if all GPUs are stopped, they all start again.
	const bool allStopped(std::all_of(_gpus.begin(), _gpus.end(), [](const auto &gpu) {return gpu->stopped.load();}));
	for (auto &gpu : _gpus) {
		gpu->number = configurations[gpu->index].gpuNumber.value_or(gpu->index);
		if (allStopped) gpu->stopped = false;
		gpu->tableReport = {};
		gpu->reused = gpu->tableReused = false;
	}
	for (const auto &gpu : _gpus) {
		const auto &c(configurations[gpu->index]);
		const auto refuse([this, &gpu](const std::string &why) {throw std::invalid_argument(_gpuPrefix(gpu->index) + why);});
		// With the big-prime sieve, the prime table can end at up to 2^34 - 1. The PC generates the primes above 2^32
		// separately (_initGPUPipeline).
		if (c.primeTableLimit > (c.openCLSieveDeepPrimeLimit ? (uint64_t(1) << 34) - 1 : uint64_t(1) << 32))
			refuse("PrimeTableLimit = " + std::to_string(c.primeTableLimit) + " is too large. The largest value is 4294967296 (2^32), or 17179869183 (2^34 - 1) with the big-prime sieve (OpenCLBigPrimeStart).");
		if (!c.openCLBatchSize || c.openCLBatchSize > OpenCL::Device::maxBatchSize)
			refuse("OpenCLBatchSize = " + std::to_string(c.openCLBatchSize) + " is invalid. Specify a number from 1 to " + std::to_string(OpenCL::Device::maxBatchSize) + ".");
		if (!c.openCLPipelineDepth || !c.openCLCommandWindow)
			refuse("OpenCLPipelineDepth and OpenCLCommandWindow must be 1 or more.");
	}
	_openCLDataErrorRecovery = configuration.openCLDataErrorRecovery;
	_openCLGPURestartLimit = configuration.openCLGPURestartLimit;

	// The setup of all GPUs runs at the same time. A GPU waits for a different GPU only if both need the same program.
	const auto setupStart(std::chrono::steady_clock::now());
	_retained.gpus.resize(_gpus.size());
	_keepGPUs(forEachGPU(_gpus, [&](GPU &gpu) {
		const auto start(std::chrono::steady_clock::now());
		gpu.tableSeconds = 0.;
		const auto &c(configurations[gpu.index]);
		auto &kept(_retained.gpus[gpu.index]);
		gpu.reused = kept.device && sameOpenCLSetup(kept.configuration, c);
		if (gpu.reused)
			gpu.device = std::move(kept.device);
		else {
			kept = {}; // Releases the GPU memory of the previous device first
			gpu.device = std::make_unique<OpenCL::Device>(c.openCLPlatform, c.openCLDevice, configuration.openCLAllowCpuForTesting);
			gpu.device->setPRPWaves(c.openCLPRPWaves);
			gpu.device->setPRPLanes(c.openCLPRPLanes, c.openCLPRPLanesFrom, c.openCLPRPLanesReuse);
			gpu.device->setProgramCache(configuration.openCLProgramCache);
			gpu.device->setProgramBuildAhead(configuration.openCLProgramBuildAhead);
			// The self-test builds and tests the program for the width of the jobs.
			gpu.device->selfTest(std::max<unsigned>(static_cast<unsigned>(_jobBits), 32));
		}
		gpu.configuration = c;
		gpu.setupSeconds = timeSince(start);
	}), "OpenCL initialization failed");
	_initTimes.openCLReused = std::all_of(_gpus.begin(), _gpus.end(), [](const auto &gpu) {return gpu->stopped || gpu->reused;});
	_initTimes.openCLSetup = timeSince(setupStart);
}

// Creates the prime table in the memory of the PC. It ends at the highest limit of the GPUs, or at the limit of the CPU
// miner. A GPU without its own limit uses PrimeTableLimit or the automatic limit. If all GPUs keep their device and
// their limit, the table is already in their memory, and the PC does not create it again.
void Instance::_prepareTable(const Configuration &configuration) {
	const uint64_t limit(configuration.primeTableLimit > 0 ? configuration.primeTableLimit : automaticTableLimit(_pattern.size(), configuration.initialBits, _threads));
	if (!_openCL && limit > uint64_t(1) << 32)
		throw std::invalid_argument("PrimeTableLimit = " + std::to_string(limit) + " is too large for the CPU sieve. The largest value is 4294967296 (2^32).");
	_primeTableLimit = _openCL ? 0 : limit;
	bool kept(_openCL);
	for (auto &gpu : _gpus) {
		if (gpu->stopped) continue;
		uint64_t &own(gpu->configuration.primeTableLimit);
		if (own == 0) own = limit;
		_primeTableLimit = std::max(_primeTableLimit, own);
		gpu->tableReused = gpu->reused && _retained.gpus[gpu->index].primeTableLimit == own;
		kept = kept && gpu->tableReused;
	}
	_initTimes.tableReused = kept && _retained.primeTableLimit == _primeTableLimit && !_retained.head.empty();
	if (_initTimes.tableReused) {
		_primes32 = std::move(_retained.head);
		_nPrimes = _retained.primes;
		_largestPrime = _retained.largestPrime;
		return;
	}
	PrimeTable table(loadPrimeTable(std::min<uint64_t>(_primeTableLimit, UINT32_MAX)));
	_primes32 = std::move(table.primes);
	_nPrimes = _primes32.size();
	_largestPrime = _primes32.empty() ? 0 : _primes32.back();
	_primeTableFromFile = table.fromFile;
	_initTimes.primeTable = table.seconds;
}

// Selects the largest primorial with which the difference between each candidate and the target fits in targetBits
// bits. If the primorial has more primes, fewer candidates have a small prime factor.
void Instance::_choosePrimorial(const uint64_t targetBits) {
	const mpz_class limit(((mpz_class(1) << targetBits) - 1)/u64ToMpz(_factorMax));
	_primorial = 1;
	_primorialNumber = 0;
	while (_primorialNumber < _primes32.size() && _primorial*_primes32[_primorialNumber] < limit)
		_primorial *= _primes32[_primorialNumber++];
	// The nonce of a result has 16 bits for the number of primes.
	if (_primorialNumber == 0 || _primorialNumber > UINT16_MAX)
		throw std::invalid_argument("There is no primorial of 1 to 65535 primes for offsets of " + std::to_string(targetBits) + " bits, SieveBits = " + std::to_string(_sieveBits) + " and SieveIterations = " + std::to_string(_sieveIterations)
			+ ". Set a higher difficulty, or a lower SieveBits or SieveIterations.");
}

// Prepares the CPU miner (CPUMiner). It has one sieve for each of the first _sieveWorkers primorial offsets. The sieves
// use the primes of the table that are not in the primorial.
void Instance::_initCPUMiner(const Configuration &configuration) {
	const uint64_t initialBits(configuration.initialBits);
	CPUMiner::Setup setup;
	CPUSieve::Setup &sieve(setup.sieve);
	sieve.primes = _primes32.data();
	sieve.first = _primorialNumber;
	sieve.count = _nPrimes;
	sieve.offsets.assign(_primorialOffsets.begin(), _primorialOffsets.begin() + _sieveWorkers);
	sieve.members = _patternCumulative;
	sieve.sieveBits = static_cast<uint32_t>(_sieveBits);
	sieve.segments = static_cast<uint32_t>(_sieveIterations);
	// The CPU sieve calculates the remainders fast from k = M/P. M is the target rounded up to a multiple of P, with
	// about initialBits bits. The limit for the length of k has a reserve of 4%, because the difficulty can increase
	// until the miner restarts (RestartDifficultyFactor). For a longer k, the sieve uses the slower remainders of GMP.
	sieve.primorial = _primorial;
	const uint64_t kBits(initialBits + initialBits/25 + 2 - std::min<uint64_t>(initialBits, mpz_sizeinbase(_primorial.get_mpz_t(), 2) - 1));
	sieve.maxDigits = 2*static_cast<uint32_t>((kBits + 63)/64); // In 32-bit digits, for complete 64-bit limbs
	sieve.offsetsPerTask = 8;
	sieve.tasksWanted = 4U*_threads;
	sieve.threads = _threads;
	sieve.isa = configuration.cpuSieveISA;
	setup.required = _patternMin;
	setup.lengthTarget = _primeCountTarget;
	setup.lengthMin = _primeCountMin;
	setup.threads = _threads;
	setup.fermat = _cpuFermat;
	auto miner(std::make_unique<CPUMiner::Miner>());
	std::string error;
	if (!miner->init(setup, error)) throw std::runtime_error("CPU sieve: " + error);
	_cpuMiner = std::move(miner);
	_initTimes.inverses = _cpuMiner->inverseSeconds();
}

OpenCL::PipelineOptions pipelineOptions(const Configuration &c) {
	OpenCL::PipelineOptions options;
	options.batchSize = c.openCLBatchSize; options.segmentBits = c.openCLSegmentBits;
	options.exponentBits = c.openCLExponentBits;
	options.prpLocalSize = c.openCLPRPLocalSize;
	options.pipelineDepth = c.openCLPipelineDepth;
	options.commandWindow = c.openCLCommandWindow;
	options.reservoirMaxAgeMs = c.openCLReservoirMaxAgeMs;
	options.poolCapacity = c.openCLPoolCapacity;
	options.poolTargetFill = c.openCLPoolTargetFill;
	options.poolMaxAgeMs = c.openCLPoolMaxAgeMs;
	options.poolLateMaxAgeMs = c.openCLPoolLateMaxAgeMs;
	options.sieveWindowSegments = c.openCLSieveWindowSegments;
	options.sieveFarRounds = c.openCLSieveFarRounds;
	options.sieveFarStage = c.openCLSieveFarStage;
	options.sieveNearSplit = c.openCLSieveNearSplit;
	options.sieveFarSplit = c.openCLSieveFarSplit;
	options.sieveDeadWords = c.openCLSieveDeadWords;
	options.sieveDeepPrimeLimit = c.openCLSieveDeepPrimeLimit;
	options.sieveDeepTableLimit = c.primeTableLimit > UINT32_MAX ? c.primeTableLimit : 0;
	return options;
}

// Prepares the pipelines of the GPUs. This is the last step of init with GPUs.
void Instance::_initGPUPipeline() {
	if (_pattern.empty() || _pattern[0] || _pattern.size() != _patternMin.size())
		throw std::invalid_argument("The pattern is invalid for the GPUs. It must start with 0.");
	for (auto &gpu : _gpus) gpu->options = pipelineOptions(gpu->configuration);
	// The PC generates the primes above 2^32 only once, for all GPUs that upload a prime table with such primes.
	uint64_t deepTo(0);
	for (const auto &gpu : _gpus) {
		if (!gpu->stopped && !gpu->tableReused && gpu->options.sieveDeepPrimeLimit && gpu->configuration.primeTableLimit > UINT32_MAX)
			deepTo = std::max(deepTo, gpu->configuration.primeTableLimit);
	}
	std::unique_ptr<OpenCL::DeepSieve> deepSieve;
	if (deepTo) {
		deepSieve = std::make_unique<OpenCL::DeepSieve>(UINT32_MAX, deepTo);
		_initTimes.deepPrimes = deepSieve->seconds;
	}
	// Each GPU receives the primes of the table up to its limit only once. Then it calculates the inverses of the
	// primorial.
	std::vector<double> upload(_gpus.size()), configurePlan(_gpus.size());
	_keepGPUs(forEachGPU(_gpus, [&](GPU &gpu) {
		const auto start(std::chrono::steady_clock::now());
		if (!gpu.tableReused) {
			const size_t count(std::upper_bound(_primes32.begin(), _primes32.end(), std::min<uint64_t>(gpu.configuration.primeTableLimit, UINT32_MAX)) - _primes32.begin());
			gpu.device->configureTable(_primes32, gpu.options, count, deepSieve.get());
			const auto report(gpu.device->tableReport());
			upload[gpu.index] = report.uploadSeconds;
			configurePlan[gpu.index] = report.planSeconds;
		}
		gpu.device->setPrimorial(_primorialNumber);
		gpu.tableReport = gpu.device->tableReport();
		gpu.tableSeconds = timeSince(start);
	}), "GPU pipeline initialization failed");
	deepSieve.reset();
	double inverses(0.), plan(0.);
	uint64_t deepGenerated(0), deepLargest(0);
	for (auto &gpu : _gpus) {
		if (gpu->stopped) continue;
		_initTimes.upload = std::max(_initTimes.upload, upload[gpu->index]);
		_initTimes.plan = std::max(_initTimes.plan, configurePlan[gpu->index]);
		inverses = std::max(inverses, gpu->tableReport.inverseSeconds);
		plan = std::max(plan, gpu->tableReport.planSeconds);
		deepGenerated = std::max(deepGenerated, gpu->tableReport.deepGenerated);
		deepLargest = std::max(deepLargest, gpu->tableReport.deepLargest);
	}
	// The PC keeps only the first primes of the table, for the primorial. The counters describe the largest table,
	// which can also contain primes above 2^32 for the big-prime sieve.
	if (!_initTimes.tableReused) {
		_primes32.resize(std::min<size_t>(_primes32.size(), primeTableHead));
		_primes32.shrink_to_fit();
		_nPrimes += deepGenerated;
		if (deepGenerated) _largestPrime = deepLargest;
	}
	_initTimes.inverses = inverses;
	_initTimes.plan += plan;
}

void Instance::startThreads() {
	// The counters cannot continue if the number of members changed.
	const bool keepStats(std::exchange(_keepStats, false) && _tupleCounts.size() == _pattern.size() + 1);
	if (!keepStats) {
		std::lock_guard<std::mutex> lock(_countsLock);
		_tupleCounts.assign(_pattern.size() + 1, 0);
		_publishedSievePositions = 0;
		for (auto &gpu : _gpus) {
			gpu->tupleCounts = _tupleCounts;
			gpu->publishedSievePositions = 0;
		}
	}
	for (auto &gpu : _gpus) {
		std::lock_guard<std::mutex> lock(gpu->profileMutex);
		if (keepStats) gpu->carriedProfile.add(gpu->profile); // After a retune or a reconnection
		else gpu->carriedProfile = {};
		gpu->profile = {};
	}
	_running = true;
	if (_cpuMiner) _cpuMiner->start(_cpuHooks());
	for (auto &gpu : _gpus) {
		if (!gpu->stopped) _startGPU(*gpu);
	}
}

// The functions with which the CPU miner receives jobs and returns its results.
CPUMiner::Hooks Instance::_cpuHooks() {
	CPUMiner::Hooks hooks;
	hooks.nextJob = [this](CPUMiner::Job &next) { // Reads the job and its generation under one lock
		std::lock_guard<std::mutex> lock(_jobMutex);
		if (_jobs.empty()) return false;
		next = {_jobs.front().id, _jobs.front().target, _workGeneration};
		_jobs.pop_front();
		return true;
	};
	hooks.generation = [this] {return _workGeneration.load();};
	hooks.found = [this](const CPUMiner::Found &found) {
		std::lock_guard<std::mutex> lock(_resultMutex);
		_results.push_back({found.jobId, found.thread, found.base, found.length, static_cast<uint16_t>(_primorialNumber), found.factor, found.offset});
	};
	hooks.counts = [this](const std::vector<uint64_t> &counts) {
		std::lock_guard<std::mutex> lock(_countsLock);
		for (size_t i(0) ; i < counts.size() && i < _tupleCounts.size() ; i++) _tupleCounts[i] += counts[i];
	};
	hooks.failed = [this](const std::string &message) {_recordFailure(message);};
	return hooks;
}

// Starts the two threads of a GPU. One thread sends reservations to the GPU, and the other thread checks its receipts.
void Instance::_startGPU(GPU &gpu) {
	gpu.verifyThread = std::thread([this, &gpu] {
		while (const auto verify = gpu.verifyTasks.pop()) {
			try {verify();}
			catch (const std::exception &e) {_stopGPU(gpu, e.what(), "GPU verification stopped: "s + e.what());}
		}
	});
	gpu.thread = std::thread(&Instance::_manageGPUJobs, this, std::ref(gpu));
}

void Instance::stopThreads() {
	_running = false;
	invalidateWork();
	if (_cpuMiner) _cpuMiner->stop();
	for (auto &gpu : _gpus) {
		if (gpu->thread.joinable()) gpu->thread.join();
		if (gpu->verifyThread.joinable()) {
			gpu->verifyTasks.push({}); // An empty function ends the thread
			gpu->verifyThread.join();
		}
		if (gpu->stopped) gpu->device.reset();
	}
	std::lock_guard<std::mutex> lock(_jobMutex);
	_dealtJob.reset();
	_jobs.clear();
}

void Instance::stop(const bool keepStats) {
	const auto start(std::chrono::steady_clock::now());
	_keepStats = keepStats;
	if (_running) stopThreads();
	if (!_inited) return;
	_release();
	_initTimes.stop = timeSince(start);
}

void Instance::_release() {
	_inited = false;
	_cpuMiner.reset();
	if (_openCL && failure().empty()) { // Keeps the devices for a restart with the same settings
		for (auto &gpu : _gpus) {
			RetainedGPU kept;
			if (gpu->device) kept = {std::move(gpu->device), gpu->configuration, gpu->configuration.primeTableLimit};
			_retained.gpus.push_back(std::move(kept));
		}
		_retained.primeTableLimit = _primeTableLimit;
		_retained.primes = _nPrimes;
		_retained.largestPrime = _largestPrime;
		_retained.head = std::move(_primes32);
	}
	for (auto &gpu : _gpus) gpu->device.reset();
	_primes32 = {}; // Empties the list, but does not release its memory
}

void Instance::addJob(const Job &job) {
	std::lock_guard<std::mutex> lock(_jobMutex);
	if (job.clearPreviousJobs) {
		_jobs.clear();
		invalidateWork();
	}
	_jobs.push_back(job);
}

uint64_t Instance::availableJobs() {
	std::lock_guard<std::mutex> lock(_jobMutex);
	return _jobs.size();
}

void Instance::invalidateWork() {
	++_workGeneration;
	if (_cpuMiner) _cpuMiner->invalidate();
	for (auto &gpu : _gpus)
		if (gpu->device) gpu->device->notifyCancellation();
}

bool Instance::hasAcceptedPatterns(const std::vector<std::vector<uint64_t>> &accepted) const {
	return std::any_of(accepted.begin(), accepted.end(), [this](const auto &pattern) {
		return pattern.size() <= _pattern.size() && std::equal(pattern.begin(), pattern.end(), _pattern.begin());
	});
}

std::vector<Result> Instance::getResults() {
	std::lock_guard<std::mutex> lock(_resultMutex);
	return std::exchange(_results, {});
}

std::vector<uint64_t> Instance::getTupleCounts() {
	std::lock_guard<std::mutex> lock(_countsLock);
	return _tupleCounts;
}

void Instance::_recordFailure(const std::string& message) {
	{
		std::lock_guard<std::mutex> lock(_failureMutex);
		if (_failure.empty()) _failure = message;
	}
	invalidateWork();
}

// Returns the next primorial offset of the current job, or the first offset of the next job.
std::optional<Instance::Reservation> Instance::_takeReservation(const GPU &gpu) {
	std::lock_guard<std::mutex> lock(_jobMutex);
	const uint64_t pauses(gpu.pauses);
	if (!_running || gpu.stopped || pauses % 2 == 1) return std::nullopt;
	if (!_dealtJob || _dealtGeneration != _workGeneration || _dealtOffsets >= _sieveWorkers) {
		if (_jobs.empty()) return std::nullopt;
		_dealtJob = std::move(_jobs.front());
		_jobs.pop_front();
		_dealtGeneration = _workGeneration;
		_dealtOffsets = 0;
	}
	const mpz_class &target(_dealtJob->target);
	const uint64_t offset(_primorialOffsets[_dealtOffsets++]);
	return Reservation{_dealtJob->id, target + _primorial - target%_primorial + u64ToMpz(offset), offset, _dealtGeneration, pauses};
}

void Instance::_manageGPUJobs(GPU &gpu) {
	// With OpenCLReservationOverlap, `next` is the reservation that the GPU started to sieve during the last run. If a
	// new block or a pause occurs before the next run, the miner drops the reservation and its sieve.
	std::optional<Reservation> next;
	while (_running && failure().empty() && !gpu.stopped) {
		std::optional<Reservation> current(std::exchange(next, std::nullopt));
		if (!current || _dropped(gpu, current->generation, current->pauses)) {
			if (current) gpu.device->discardNext();
			current = _takeReservation(gpu);
		}
		if (!current) {
			std::this_thread::sleep_for(2ms);
			continue;
		}
		const auto cancelled([this, &gpu, generation = current->generation, pauses = current->pauses] {return _dropped(gpu, generation, pauses);});
		OpenCL::Profile reservationProfile;
		const auto keepDiscards([&] { // The receipts do not contain the discarded work
			std::lock_guard<std::mutex> lock(gpu.profileMutex);
			gpu.profile.addDiscards(reservationProfile);
		});
		OpenCL::Device::NextReservation ahead;
		if (gpu.configuration.openCLReservationOverlap) {
			ahead = [&](mpz_class &base, std::function<bool()> &nextCancelled) {
				next = _takeReservation(gpu);
				if (!next) return false;
				base = next->base;
				nextCancelled = [this, &gpu, generation = next->generation, pauses = next->pauses] {return _dropped(gpu, generation, pauses);};
				return true;
			};
		}
		try {
			gpu.device->runPipeline(current->base, _primorial, _factorMax, _patternCumulative, _patternMin,
				_primeCountMin, _primeCountTarget, cancelled, [&](const OpenCL::Receipt &receipt) {
				while (gpu.verifyTasks.size() >= 2 && !cancelled()) std::this_thread::sleep_for(1ms);
				if (cancelled()) return;
				// The task has its own copies, because the GPU continues to use its buffers.
				gpu.verifyTasks.push([this, &gpu, reservation = *current, receipt] {_verify(gpu, reservation, receipt);});
			}, &reservationProfile, ahead);
			keepDiscards();
		} catch (const OpenCL::DeviceDataError& e) {
			keepDiscards();
			_recoverGPUDataError(gpu, e.what(), e.details);
		} catch (const std::exception& e) {
			keepDiscards();
			// The self-test uses the width of the candidates in this run.
			_restartGPU(gpu, e.what(), mpz_sizeinbase(current->base.get_mpz_t(), 2));
		}
	}
	// The cancellation function of the next reservation refers to this Instance.
	if (gpu.device) gpu.device->discardNext();
}

// The same Fermat test with base 2 that the GPUs run, calculated with GMP.
static bool isPrimeFermat(const mpz_class &n) {
	bool prime(false);
	CPUFermat::test(CPUFermat::Engine::GMP, &n, 1, &prime);
	return prime;
}

// Repeats the tests of a receipt with GMP. It tests the tuples, and as an audit also a few candidates that the GPU
// rejected. Then it publishes the results and the counts, unless a new block arrived. If GMP and the GPU disagree, it
// throws an exception.
void Instance::_verify(GPU &gpu, const Reservation &reservation, const OpenCL::Receipt &receipt) {
	if (_ended(gpu, reservation.generation)) return;
	const auto candidate([&](const uint64_t factor) {return mpz_class(reservation.base + _primorial*u64ToMpz(factor));});
	for (const auto &audit : receipt.rejections) {
		if (isPrimeFermat(candidate(audit.factor) + u64ToMpz(_patternCumulative[audit.member]))) throw std::runtime_error("The GPU rejected a number that is prime. The check with GMP found this");
	}
	std::vector<Result> verified;
	for (const auto &potential : receipt.results) {
		const mpz_class n(candidate(potential.factor));
		uint32_t length(0);
		for (size_t member(0) ; member < _pattern.size() ; member++) {
			if (isPrimeFermat(n + u64ToMpz(_patternCumulative[member]))) length++;
			// The candidate ends if a required member is not prime, or if too few members remain for the minimum.
			else if (member == 0 || _patternMin[member] || length + _primeCountTarget < _primeCountMin + member + 1) break;
		}
		if (length != potential.primeCount || length < _primeCountMin)
			throw std::runtime_error("The GPU and GMP found a different number of primes in a tuple");
		verified.push_back({reservation.jobId, gpu.number, n, length, static_cast<uint16_t>(_primorialNumber), potential.factor, reservation.offset});
	}
	{
		std::lock_guard<std::mutex> lock(gpu.profileMutex);
		gpu.profile.add(receipt.profile);
	}
	// While this lock is held, addJob cannot add the job of a new block.
	std::lock_guard<std::mutex> ownership(_jobMutex);
	if (_ended(gpu, reservation.generation)) return;
	{ // The results come first, so that they are available when the counts include them
		std::lock_guard<std::mutex> lock(_resultMutex);
		_results.insert(_results.end(), verified.begin(), verified.end());
	}
	std::lock_guard<std::mutex> lock(_countsLock);
	for (size_t i(0) ; i < receipt.counts.size() ; i++) {
		_tupleCounts[i] += receipt.counts[i];
		gpu.tupleCounts[i] += receipt.counts[i];
	}
	_publishedSievePositions += receipt.profile.sievePositions;
	gpu.publishedSievePositions += receipt.profile.sievePositions;
}

// Restarts a GPU after an error that is not a data error, for example a failed launch or a driver error. The other GPUs
// continue to mine. The GPU drops its run as after a job change. The miner replaces its command queues, sets its
// primorial again and repeats the self-test. Then the GPU continues to mine. Its context, programs, prime table and
// big-prime sieve stay, so the miner does not build a table again. The GPU stops if a restart fails, or if it already
// had openCLGPURestartLimit restarts within gpuRestartWindow. If the limit is 0, it never restarts.
void Instance::_restartGPU(GPU &gpu, const std::string& error, const size_t bits) {
	const auto start(std::chrono::steady_clock::now());
	size_t restarts(0);
	if (_running && !gpu.stopped) {
		std::lock_guard<std::mutex> lock(_gpuRecoveryMutex);
		while (!gpu.restartTimes.empty() && start - gpu.restartTimes.front() >= gpuRestartWindow)
			gpu.restartTimes.pop_front();
		if (gpu.restartTimes.size() < _openCLGPURestartLimit) {
			gpu.restartTimes.push_back(start);
			restarts = gpu.restartTimes.size();
		}
	}
	if (!restarts) {
		const std::string stop(_running && _openCLGPURestartLimit ? error + ", and the GPU already had "s + std::to_string(_openCLGPURestartLimit)
			+ (_openCLGPURestartLimit == 1 ? " restart"s : " restarts"s) + " in "s + std::to_string(gpuRestartWindow.count())
			+ " min, which is the limit (OpenCLGPURestartLimit)"s : error);
		_stopGPU(gpu, stop, "GPU pipeline stopped: "s + stop);
		return;
	}
	try {
		gpu.device->replaceQueues();
		gpu.device->setPrimorial(_primorialNumber);
		gpu.device->selfTest(static_cast<unsigned>(std::max<size_t>(bits, 32)));
	} catch (const std::exception& e) {
		const std::string stop("the restart failed: "s + e.what() + ". The first error was: "s + error);
		_stopGPU(gpu, stop, "GPU pipeline stopped: "s + stop);
		return;
	}
	const auto &info(gpu.device->info());
	std::lock_guard<std::mutex> lock(_gpuRecoveryMutex);
	++_gpuRestarts;
	_gpuRecoveries.push_back({"GPU "s + std::to_string(gpu.number) + (info.pci ? " (PCI "s + info.pci->text() + ")"s : ""s)
		+ " restarted in "s + doubleToString(timeSince(start), 1) + " s. Cause: "s + error + " (restart "s + std::to_string(restarts)
		+ " of "s + std::to_string(_openCLGPURestartLimit) + " in "s + std::to_string(gpuRestartWindow.count()) + " min)"s, ""s});
}

// Handles a data error. The pipeline already discarded the run as after a job change, and _manageGPUJobs continues with
// the next job. If too many errors occur, the GPU stops. If OpenCLDataErrorRecovery = No, it stops at the first error.
void Instance::_recoverGPUDataError(GPU &gpu, const std::string& error, const std::string& details) {
	const auto now(std::chrono::steady_clock::now());
	std::string stop;
	{
		std::lock_guard<std::mutex> lock(_gpuRecoveryMutex);
		while (!gpu.dataErrorTimes.empty() && now - gpu.dataErrorTimes.front() >= gpuDataErrorWindow)
			gpu.dataErrorTimes.pop_front();
		gpu.dataErrorTimes.push_back(now);
		const std::string window(std::to_string(gpuDataErrorWindow.count()) + " min"s);
		if (!_openCLDataErrorRecovery)
			stop = error;
		else if (gpu.dataErrorTimes.size() > gpuDataErrorLimit)
			stop = std::to_string(gpu.dataErrorTimes.size()) + " GPU data errors in "s + window
				+ ", but the limit is "s + std::to_string(gpuDataErrorLimit) + ". The last error was: "s + error;
		else {
			++_gpuDataErrors;
			_gpuRecoveries.push_back({_gpuPrefix(gpu.index) + "GPU data error "s + std::to_string(_gpuDataErrors) + ". The miner discarded this run and continues. Data errors of this GPU in the last "s + window + ": "s
				+ std::to_string(gpu.dataErrorTimes.size()) + ". The miner stops "s + (_gpus.size() > 1 ? "the GPU after "s : "after "s) + std::to_string(gpuDataErrorLimit + 1)
				+ ". Cause: "s + error, details});
		}
	}
	if (!stop.empty()) _stopGPU(gpu, stop, "GPU pipeline stopped: "s + stop, details);
}

// Stops a GPU that failed. If other GPUs mine, only this GPU stops, and its work is dropped as after a job change. The
// miner reports the stop together with the recoveries, with `details` for the debug file. If no other GPU mines, the
// miner stops with this failure.
void Instance::_stopGPU(GPU &gpu, const std::string &reason, const std::string &failure, const std::string &details) {
	size_t mining(0);
	{
		std::lock_guard<std::mutex> lock(_gpuRecoveryMutex);
		if (gpu.stopped) return;
		gpu.stopped = true;
		gpu.stopReason = reason;
		for (const auto &other : _gpus) mining += !other->stopped;
		if (mining)
			_gpuRecoveries.push_back({"GPU "s + std::to_string(gpu.number) + " stopped: "s + reason + ". "s + std::to_string(mining)
				+ (mining == 1 ? " GPU continues"s : " GPUs continue"s) + " to mine"s, details});
	}
	if (gpu.device) gpu.device->notifyCancellation();
	if (!mining) _recordFailure(_gpuPrefix(gpu.index) + failure + (details.empty() ? ""s : "\n\t"s + details));
}

// Checks the errors of a setup step (`errors` has one entry for each GPU). If there are several GPUs, each GPU that
// failed stops, and the miner reports it together with the recoveries. The other GPUs continue. If no GPU is left, or
// if the only GPU failed, the function throws an exception with the messages of all failed GPUs.
void Instance::_keepGPUs(const std::vector<std::exception_ptr> &errors, const std::string &step) {
	std::vector<std::pair<size_t, std::string>> failed;
	for (size_t i(0) ; i < errors.size() ; i++) {
		if (!errors[i]) continue;
		try {std::rethrow_exception(errors[i]);}
		catch (const std::exception &e) {failed.push_back({i, e.what()});}
		catch (...) {failed.push_back({i, "unknown error"s});}
	}
	if (failed.empty()) return;
	size_t mining(0);
	for (const auto &gpu : _gpus) mining += !gpu->stopped;
	mining -= failed.size();
	if (_gpus.size() == 1 || !mining) {
		std::string message;
		for (const auto &[index, error] : failed) message += (message.empty() ? ""s : "\n\t"s) + step + ": "s + _gpuPrefix(index) + error;
		throw std::runtime_error(message);
	}
	std::lock_guard<std::mutex> lock(_gpuRecoveryMutex);
	for (const auto &[index, error] : failed) {
		auto &gpu(*_gpus[index]);
		gpu.device.reset();
		gpu.stopped = true;
		gpu.stopReason = step + ": "s + error;
		_gpuRecoveries.push_back({"GPU "s + std::to_string(gpu.number) + " stopped: "s + gpu.stopReason + ". "s + std::to_string(mining)
			+ (mining == 1 ? " GPU continues"s : " GPUs continue"s) + " to mine"s, ""s});
	}
}

std::string Instance::paramsStr() const {
	if (!_inited) return "The miner is not initialized\n"s;
	std::string str;
	for (const auto &gpu : _gpus) {
		if (const auto reason = gpuStopped(gpu->index)) {
			str += "\tGPU "s + std::to_string(gpu->number) + ": stopped ("s + *reason + ")\n"s;
			continue;
		}
		if (!gpu->device) continue;
		const auto &o(gpu->options);
		str += "\tGPU "s + std::to_string(gpu->number) + ": "s + gpu->device->description() + "\n"s;
		str += "\t\tPrograms: "s + gpu->device->programReport().text() + "\n"s;
		str += "\t\tFermat: "s + lanesStr(*gpu) + " (PRP lanes "s + gpu->device->prpLanesRule() + ")\n"s;
		str += "\t\tPrime Table: "s + std::to_string(gpu->tableReport.primes + gpu->tableReport.deepGenerated) + " entries, to "s
			+ std::to_string(gpu->configuration.primeTableLimit ? gpu->configuration.primeTableLimit : _primeTableLimit) + "\n"s;
		str += "\t\tBatch Size: "s + std::to_string(o.batchSize) + ", Pipeline Depth: "s + std::to_string(o.pipelineDepth)
			+ ", Command Window: "s + std::to_string(o.commandWindow) + "\n"s;
		str += "\t\tSieve Segments: 2^"s + std::to_string(o.segmentBits) + " positions, "s + std::to_string(o.sieveWindowSegments) + " per Window\n"s;
		str += "\t\tSurvivor Pools: "s + std::to_string(OpenCL::resolvedPoolCapacity(o)) + " candidates each, dispatched at "s
			+ std::to_string(o.poolTargetFill ? o.poolTargetFill : o.batchSize) + " or after "s + std::to_string(o.poolMaxAgeMs) + " ms"s
			+ (o.poolLateMaxAgeMs ? " ("s + std::to_string(*o.poolLateMaxAgeMs) + " ms after the first)"s : ""s) + "\n"s;
		if (gpu->tableReport.deepPrimes)
			str += "\t\tBig-Prime Sieve: "s + std::to_string(gpu->tableReport.deepPrimes) + " primes above "s + std::to_string(o.sieveDeepPrimeLimit)
				+ " ("s + std::to_string(gpu->tableReport.deepGenerated) + " generated past 2^32), "s + std::to_string(gpu->tableReport.deepBytes >> 20) + " MiB, built in "s
				+ std::to_string(gpu->tableReport.deepSeconds) + " s\n"s;
	}
	if (!_gpus.empty())
		str += "\tData Error Recovery: "s + (_openCLDataErrorRecovery ? "Yes"s : "No"s) + ", GPU Restarts: "s
			+ (_openCLGPURestartLimit ? "up to "s + std::to_string(_openCLGPURestartLimit) + " per GPU per hour"s : "No"s) + "\n"s;
	str += "\tThreads: "s + (_openCL ? "GPU"s : std::to_string(_threads)) + " ("s + std::to_string(_sieveWorkers) + " Sieve Worker(s))\n"s;
	if (_cpuMiner) {
		str += "\tFermat test: "s + (_cpuFermat == CPUFermat::Engine::IFMA ? "IFMA (AVX-512, 8 numbers per vector)"s : "GMP"s) + "\n"s;
		str += "\tSieve: "s + _cpuMiner->describe() + "\n"s;
	}
	str += "\tConstellation pattern: n + ("s + formatContainer(_patternCumulative) + "), length "s + std::to_string(_pattern.size()) + "\n"s;
	str += "\tPrime Table: "s + std::to_string(_nPrimes) + " entries, largest "s + std::to_string(_largestPrime) + "\n\t\t"s
		+ (_initTimes.tableReused ? "Kept in device memory from the previous initialization"s
			: (_primeTableFromFile ? "Extracted in "s : "Generated in "s) + std::to_string(_initTimes.primeTable) + " s"s) + "\n"s;
	str += "\t\tPrimorial inverses computed "s + (_openCL ? "on the GPU "s : ""s) + "in "s + std::to_string(_initTimes.inverses) + " s\n"s;
	std::string primorial(_primorial.get_str());
	if (primorial.size() >= 18) primorial = "~"s + primorial[0] + "."s + primorial.substr(1, 12) + "*10^"s + std::to_string(primorial.size() - 1);
	str += "\tPrimorial: p"s + std::to_string(_primorialNumber) + "# = "s + primorialStr() + " = "s + primorial + " ("s + std::to_string(mpz_sizeinbase(_primorial.get_mpz_t(), 2)) + " bits)\n"s;
	const uint64_t sieveSize(uint64_t(1) << _sieveBits);
	str += "\tSieve Size: 2^"s + std::to_string(_sieveBits) + " = "s + std::to_string(sieveSize) + " ("s + std::to_string(sieveSize/64) + " words)\n"s;
	str += "\tSieve Iterations: "s + std::to_string(_sieveIterations) + "\n"s;
	str += "\tPrimorial Factor Max: "s + std::to_string(_factorMax) + "\n"s;
	str += "\tPrimorial Offsets: "s + std::to_string(_primorialOffsets.size()) + " entries\n"s;
	return str;
}
}
