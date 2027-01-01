// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

#include "PrimorialOffsets.hpp"
#include "Core.hpp"
#include "Telemetry.hpp"
#include "Checked.hpp"
#include <array>
#include <charconv>
#include <iomanip>
#include <iostream>
#include <map>
#include <set>

// The time limit for a fixture in seconds. 0 selects the default of the fixture, usually 2 minutes. This is sufficient
// for the program builds of a CPU OpenCL runtime on a busy PC. A value on the command line only changes the limit of
// this test, and never cancels work in the miner.
static uint32_t completionTimeoutSeconds = 0;
// --platform N and --device N select the OpenCL device in every mode. --gpus N runs every OpenCL fixture on N devices,
// and the selected device is the first of them. With POCL_DEVICES="cpu cpu", PoCL provides two devices.
static uint16_t openCLPlatform = 0, openCLDevice = 0;
static unsigned gpuCount = 1;
// --program-cache DIR sets the program cache for every start of the miner, and first deletes this folder. The counters
// are the starts that stored programs, that only loaded programs, and that built programs in advance for the next
// sizes.
static std::filesystem::path programCache;
static unsigned storingStarts = 0, cachedStarts = 0, aheadStarts = 0;

struct Expected {
	Core::Job job;
	uint64_t candidates = 0;
	std::map<std::string, uint64_t> results;
	std::map<std::string, uint32_t> lengths;
	std::map<std::string, uint64_t> offsets;
	std::vector<uint64_t> counts;
};

// Returns the configuration to mine with gpuCount devices. It has one copy for each device, with consecutive device
// numbers.
static Core::Configuration withGPUs(Core::Configuration config) {
	config.gpus.clear();
	if (config.openCL && gpuCount > 1) {
		const auto one = config;
		for (unsigned i = 0 ; i < gpuCount ; ++i) {
			config.gpus.push_back(one);
			config.gpus.back().openCLDevice = static_cast<uint16_t>(one.openCLDevice + i);
		}
	}
	return config;
}

// `job` is the job to search. If it is empty, the function selects the first job for which the sieve rejects the factor
// 0.
Expected reference(const Core::Configuration &config, const std::optional<Core::Job> &job = std::nullopt) {
	auto primes = Core::generatePrimeTable(config.primeTableLimit);
	if (primes.size() % 2) primes.pop_back();
	const uint64_t factors = (1ULL << config.sieveBits) * config.sieveIterations;
	const mpz_class limit = ((mpz_class(1) << config.initialTargetBits) - 1) / Core::u64ToMpz(factors);
	mpz_class primorial = 1;
	size_t firstPrime = 0;
	while (firstPrime < primes.size() && primorial * Core::u64ToMpz(primes[firstPrime]) < limit)
		primorial *= Core::u64ToMpz(primes[firstPrime++]);
	const mpz_class offset = Core::u64ToMpz(config.primorialOffsets[0]);
	mpz_class q = (mpz_class(1) << (config.initialBits - 1)) / primorial;
	auto survives = [&](const mpz_class &n) {
		mpz_class member = n;
		for (const auto gap : config.pattern) {
			member += Core::u64ToMpz(gap);
			for (size_t i = firstPrime ; i < primes.size() ; ++i)
				if (mpz_divisible_ui_p(member.get_mpz_t(), primes[i])) return false;
		}
		return true;
	};
	mpz_class base;
	if (job) q = (job->target - 1) / primorial + 1;
	// Selects a job for which the sieve rejects the factor 0, so that the test includes the elimination of the first
	// position.
	else do {
		++q;
		base = q * primorial + offset;
	} while (survives(base));
	Expected result;
	result.counts.resize(config.pattern.size() + 1);
	result.job = {true, 42, (q - 1) * primorial + 1};
	mpz_class exponent, residue, two = 2;
	for (unsigned worker = 0 ; worker < config.sieveWorkers ; ++worker) {
		base = q * primorial + Core::u64ToMpz(config.primorialOffsets[worker]);
		for (uint64_t factor = 0 ; factor < factors ; ++factor) {
			mpz_class n = base + primorial * Core::u64ToMpz(factor);
			if (!survives(n)) continue;
			++result.candidates;
			++result.counts[0];
			uint32_t length = 0;
			mpz_class member = n;
			for (size_t index = 0 ; index < config.pattern.size() ; ++index) {
				member += Core::u64ToMpz(config.pattern[index]);
				exponent = member - 1;
				mpz_powm(residue.get_mpz_t(), two.get_mpz_t(), exponent.get_mpz_t(), member.get_mpz_t());
				if (residue == 1)
					++result.counts[++length];
				else if (!index || config.patternMin[index] || int(length) + int(config.primeCountTarget) - 1 - int(index) < int(config.primeCountMin))
					break;
			}
			if (length >= config.primeCountMin) {
				result.results.emplace(n.get_str(), factor);
				result.lengths.emplace(n.get_str(), length);
				result.offsets.emplace(n.get_str(), config.primorialOffsets[worker]);
			}
		}
	}
	return result;
}

static void checkCompleted(Core::Instance &instance, const Core::Configuration &config,
    const Expected &expected, bool requireAllSlots) {
	const auto start = std::chrono::steady_clock::now();
	const auto timeout = completionTimeoutSeconds ? std::chrono::seconds(completionTimeoutSeconds) : 120s;
	const auto deadline = start + timeout;
	auto nextProgress = start + 5s;
	const auto progress = [&] {
		const auto counts = instance.getTupleCounts();
		const auto elapsed = std::chrono::duration_cast<std::chrono::seconds>(std::chrono::steady_clock::now() - start).count();
		std::string text = "backend=" + std::string(config.openCL ? "OpenCL" : "CPU") +
		    " bits=" + std::to_string(config.initialBits) + " threads=" + std::to_string(config.threads) +
		    " elapsed_s=" + std::to_string(elapsed) + " timeout_s=" + std::to_string(timeout.count()) +
		    " candidates=" + std::to_string(counts.empty() ? 0 : counts[0]) + "/" + std::to_string(expected.candidates);
		if (config.openCL) {
			const auto p = instance.openCLProfile();
			text += " published_batches=" + std::to_string(p.batches) +
			    " published_dispatches=" + std::to_string(p.dispatches) +
			    " published_member_tests=" + std::to_string(p.memberTests) +
			    " published_kernel_s=" + std::to_string(p.kernelSeconds) +
			    " observed_slots=" + std::to_string(p.maxBatchesInFlight) + "/" + std::to_string(config.openCLPipelineDepth);
		}
		return text;
	};
	std::cout << "WAIT completion " << progress() << std::endl;
	while (instance.getTupleCounts()[0] < expected.candidates && instance.failure().empty()) {
		const auto now = std::chrono::steady_clock::now();
		if (now >= deadline) throw std::runtime_error("Work queue did not drain: " + progress());
		if (now >= nextProgress) {
			std::cout << "WAIT completion " << progress() << std::endl;
			nextProgress = now + 5s;
		}
		std::this_thread::sleep_for(2ms);
	}
	if (!instance.failure().empty()) throw std::runtime_error(instance.failure());
	const auto counts = instance.getTupleCounts();
	if (counts != expected.counts)
		throw std::runtime_error("Candidate/prime counts disagree with independent GMP reference");
	std::map<std::string, uint64_t> observed;
	for (const auto &result : instance.getResults()) {
		if (result.jobId != expected.job.id || result.primeCount != expected.lengths.at(result.result.get_str()) ||
		    result.primorialOffset != expected.offsets.at(result.result.get_str()))
			throw std::runtime_error("Result metadata mismatch");
		if (!observed.emplace(result.result.get_str(), result.primorialFactor).second)
			throw std::runtime_error("Duplicate result");
	}
	if (observed != expected.results) throw std::runtime_error("Mining results disagree with independent GMP reference");
	if (config.openCL) {
		const uint64_t expectedPositions = (uint64_t(1) << config.sieveBits) * config.sieveIterations * config.sieveWorkers;
		for (;;) {
			const auto counters = instance.benchmarkCounters();
			if (!counters.second || *counters.second > expectedPositions || counters.first != expected.counts)
				throw std::runtime_error("Timed published counters are unavailable, duplicated or inconsistent with GMP");
			if (*counters.second == expectedPositions) break;
			if (std::chrono::steady_clock::now() >= deadline)
				throw std::runtime_error("Timed published search positions did not cover the complete reservation: positions=" +
				    std::to_string(*counters.second) + "/" + std::to_string(expectedPositions) + " " + progress());
			std::this_thread::sleep_for(2ms);
		}
		// The counters of the GPUs must add up to the totals. If there is a reservation for each GPU, each GPU must
		// have mined.
		uint64_t positions = 0;
		std::vector<uint64_t> counts(expected.counts.size());
		for (size_t gpu = 0 ; gpu < instance.gpuCount() ; ++gpu) {
			const auto own = instance.gpuCounters(gpu);
			if (own.first.size() != counts.size()) throw std::runtime_error("GPU " + std::to_string(gpu) + " has no tuple counters");
			for (size_t i = 0 ; i < counts.size() ; ++i) counts[i] += own.first[i];
			positions += own.second;
			if (config.sieveWorkers >= instance.gpuCount() && !own.second) throw std::runtime_error("GPU " + std::to_string(gpu) + " mined nothing");
			if (instance.openCLProfile(gpu).candidates != own.first[0]) throw std::runtime_error("GPU " + std::to_string(gpu) + " profile and counters differ");
		}
		if (counts != expected.counts || positions != expectedPositions) throw std::runtime_error("The GPUs' counters do not add up to the totals");
	}
	if (config.openCL) {
		const auto profile = instance.openCLProfile();
		if (profile.candidates != expected.candidates || profile.maxBatch > config.openCLBatchSize ||
		    profile.dispatches == 0 || profile.kernelSeconds <= 0 ||
		    profile.maxInFlight > config.openCLCommandWindow)
			throw std::runtime_error("Mining profiling counters disagree with completed job");
		if ((profile.requestedBatchesInFlight != config.openCLPipelineDepth ||
		        profile.maxBatchesInFlight > config.openCLPipelineDepth || !profile.maxBatchesInFlight))
			throw std::runtime_error("Mining independent-slot geometry differs from configuration");
		if (requireAllSlots && (profile.maxBatchesInFlight != config.openCLPipelineDepth || profile.batches < uint64_t(config.openCLPipelineDepth) + 1 || profile.maxBatch != config.openCLBatchSize || profile.memberTests != expected.candidates || profile.activeByMember[0] != expected.candidates))
			throw std::runtime_error("Integrated lifecycle did not achieve all configured full-sized slots with exact physical counts");
		if (!profile.reservoirAppends || profile.maxReservoirCount > config.openCLBatchSize)
			throw std::runtime_error("Runtime reservoir telemetry missing or outside bounds");
		if (!profile.mappedReadbacks &&
		    true)
			throw std::runtime_error("No readback used the mapped host buffer");
	}
	std::cout << "PASS completion " << progress() << std::endl;
}

void run(Core::Configuration config, const Expected &expected, bool requireAllSlots = false) {
	config = withGPUs(config);
	Core::Instance instance;
	instance.init(config);
	if (!instance.inited()) {
		std::string errors;
		for (const auto &message : instance.initMessages()) errors += message;
		throw std::runtime_error(errors);
	}
	instance.addJob(expected.job);
	instance.startThreads();
	try {
		checkCompleted(instance, config, expected, requireAllSlots);
		if (config.openCL && !programCache.empty()) {
			OpenCL::waitForProgramsAhead();
			const auto report = instance.openCLProgramReport();
			if (report.rejected || report.stored != report.built || !report.issues.empty()) throw std::runtime_error("Program cache: " + report.text());
			storingStarts += report.stored > 0;
			cachedStarts += report.loaded > 0 && !report.built;
			aheadStarts += report.ahead > 0;
		}
		// Cancels work and stops while work is outstanding. The miner must not use a work slot again while a GPU batch
		// still refers to it.
		for (uint32_t i = 0 ; i < 12 ; ++i) {
			auto job = expected.job;
			job.id += 1 + i;
			job.target += i * 123456;
			instance.addJob(job);
			std::this_thread::sleep_for(1ms);
		}
		instance.invalidateWork();
		if (requireAllSlots) {
			// Completes the invalidated work, but keeps the configured backend and the buffers of the slots. Discards
			// the results from before the invalidation. For the next job, the miner must publish only results with the
			// new ID of this job.
			instance.stopThreads();
			instance.getResults();
			auto replacement = expected;
			replacement.job.id += 1000;
			instance.addJob(replacement.job);
			instance.startThreads();
			checkCompleted(instance, config, replacement, true);
			instance.invalidateWork();
			std::cout << "PASS: controlled replacement job " << replacement.job.id
			          << " retained exact GMP results/counts after invalidation and worker restart.\n";
		}
		instance.stop(false);
		if (!instance.failure().empty()) throw std::runtime_error(instance.failure());
		if (config.openCL) {
			const auto p = instance.openCLProfile();
			if (p.memberCount != config.pattern.size() || !p.activeByMember[0])
				throw std::runtime_error("Member telemetry disappeared after shutdown");
			if (p.prpLocalSize != config.openCLPRPLocalSize)
				throw std::runtime_error("Runtime lost requested PRP local size");
		}
		// A second initialization also tests the release of the command queues and the kernels.
		instance.init(config);
		if (!instance.inited()) throw std::runtime_error("Reinitialization failed");
		instance.startThreads();
		instance.stop(false);
		if (instance.openCLProfile().candidates != 0)
			throw std::runtime_error("Restart retained previous profiling counters");
	} catch (...) {
		instance.stop(false);
		throw;
	}
}

// Two GPUs with prime tables of different depths share the reservations of a job. One of them uses the big-prime sieve.
// The candidates, primes and results of each GPU must be exactly those that its own table leaves in its reservations. A
// restart must keep both tables.
static void mixedDepths() {
	Core::Configuration config;
	config.openCLAllowCpuForTesting = true;
	config.openCLPlatform = openCLPlatform;
	config.openCLDevice = openCLDevice;
	config.openCLBatchSize = 64;
	config.openCLPoolCapacity = 128;
	config.openCLPoolTargetFill = 64;
	config.openCLSegmentBits = 12;
	config.openCLReservationOverlap = false; // One reservation at a time, so that both GPUs receive some
	config.threads = 9;
	config.sieveWorkers = 8;
	config.sieveBits = 12;
	config.sieveIterations = 1;
	config.pattern = {0, 2, 4};
	config.patternMin = {true, false, false};
	config.primeCountTarget = 3;
	config.primeCountMin = 1;
	config.initialBits = 256;
	config.initialTargetBits = 160;
	config.primorialOffsets = Core::builtInOffsets({0, 2, 4, 2, 4, 6, 2}, 1152);
	config.primorialOffsets.resize(8);
	config.gpus = {config, config};
	// This limit gives an even number of primes. reference() removes the last prime of an odd number, but the miner
	// does this only for its deepest table.
	config.gpus[0].primeTableLimit = 4998;
	config.gpus[1].primeTableLimit = 1200000;
	config.gpus[1].openCLSieveDeepPrimeLimit = 1048576;
	config.gpus[1].openCLDevice = static_cast<uint16_t>(config.openCLDevice + 1);
	for (size_t i = 0 ; i < 2 ; ++i) config.gpus[i].gpuNumber = static_cast<uint16_t>(3 + i); // GPU 3 and GPU 4
	auto depth = [&](size_t gpu, size_t worker) { // One reservation with the prime table of this GPU
		auto one = config;
		one.gpus.clear();
		one.primeTableLimit = config.gpus[gpu].primeTableLimit;
		one.sieveWorkers = 1;
		one.primorialOffsets = {config.primorialOffsets[worker]};
		return one;
	};
	Core::Job job = reference(depth(0, 0)).job;
	Core::Instance instance;
	try {
		for (unsigned start = 0 ; start < 2 ; ++start) {
			instance.init(config);
			if (!instance.inited()) throw std::runtime_error("Mixed depths: " + Core::formatContainer(instance.initMessages()));
			if (instance.primeTableLimit(0) != 4998 || instance.primeTableLimit(1) != 1200000 || instance.primeTableLimit() != 1200000)
				throw std::runtime_error("Mixed depths: a GPU lost its own table limit");
			if (instance.initTimes().tableReused != (start > 0) || instance.openCLTableReport(0).primes >= instance.openCLTableReport(1).primes)
				throw std::runtime_error("Mixed depths: wrong tables, or not kept at the restart");
			instance.startThreads();
			std::set<size_t> mined; // The GPUs that received a reservation
			uint64_t positions = 0;
			for (unsigned round = 0 ; round < 20 && (!round || mined.size() < 2) ; ++round) {
				job.id = 100 * start + round;
				job.target += mpz_class(round) << 200;
				std::array<std::vector<uint64_t>, 2> before;
				for (size_t gpu = 0 ; gpu < 2 ; ++gpu) before[gpu] = instance.gpuCounters(gpu).first;
				instance.addJob(job);
				positions += uint64_t(8) << 12;
				const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(completionTimeoutSeconds ? completionTimeoutSeconds : 200);
				std::map<uint64_t, uint16_t> takers; // For the offset of each reservation, the GPU of its results
				std::map<std::pair<uint16_t, std::string>, uint32_t> found, expected;
				std::array<std::vector<uint64_t>, 2> counts{std::vector<uint64_t>(4), std::vector<uint64_t>(4)}, now;
				bool known = false;
				// The GPUs test the survivors of the last positions after the miner has counted these positions.
				// Therefore, the loop waits until all candidates of each GPU are complete.
				for (;;) {
					const bool searched = *instance.benchmarkCounters().second == positions;
					for (size_t gpu = 0 ; gpu < 2 ; ++gpu) now[gpu] = instance.gpuCounters(gpu).first;
					for (const auto &result : instance.getResults()) {
						const auto taker = takers.emplace(result.primorialOffset, result.threadId).first;
						if (taker->second != result.threadId || (result.threadId != 3 && result.threadId != 4)) throw std::runtime_error("Mixed depths: a reservation mined by two GPUs, or by none");
						if (!found.emplace(std::make_pair(result.threadId, result.result.get_str()), result.primeCount).second) throw std::runtime_error("Mixed depths: a result twice");
					}
					if (searched && !known && takers.size() == 8) {
						known = true;
						for (size_t worker = 0 ; worker < 8 ; ++worker) {
							const size_t gpu = takers.at(config.primorialOffsets[worker]) - 3u;
							mined.insert(gpu);
							const auto exact = reference(depth(gpu, worker), job);
							for (size_t i = 0 ; i < 4 ; ++i) counts[gpu][i] += exact.counts[i];
							for (const auto &[n, length] : exact.lengths) expected[{static_cast<uint16_t>(3 + gpu), n}] = length;
						}
					}
					if (known && now[0][0] - before[0][0] >= counts[0][0] && now[1][0] - before[1][0] >= counts[1][0]) break;
					if (!instance.failure().empty()) throw std::runtime_error(instance.failure());
					for (const auto &recovery : instance.takeGPURecoveries()) throw std::runtime_error("Mixed depths: " + recovery.message + " " + recovery.details);
					if (std::chrono::steady_clock::now() >= deadline)
						throw std::runtime_error("Mixed depths: the job did not end in time, positions " + std::to_string(*instance.benchmarkCounters().second) + " of " + std::to_string(positions)
							+ ", candidates " + std::to_string(now[0][0] - before[0][0]) + " and " + std::to_string(now[1][0] - before[1][0]) + ", expected " + std::to_string(counts[0][0]) + " and " + std::to_string(counts[1][0]));
					std::this_thread::sleep_for(2ms);
				}
				for (size_t gpu = 0 ; gpu < 2 ; ++gpu)
					for (size_t i = 0 ; i < 4 ; ++i)
						if (now[gpu][i] - before[gpu][i] != counts[gpu][i]) throw std::runtime_error("Mixed depths: GPU " + std::to_string(3 + gpu) + " counts " + std::to_string(now[gpu][i] - before[gpu][i])
							+ " tuples of " + std::to_string(i) + ", its own depth leaves " + std::to_string(counts[gpu][i]));
				if (found != expected) throw std::runtime_error("Mixed depths: a GPU's results differ from its own depth's");
				std::cout << "MIXED start " << start << ": candidates " << counts[0][0] << " to 4998 and " << counts[1][0] << " to 1200000, " << found.size() << " results" << std::endl;
			}
			if (mined.size() < 2) throw std::runtime_error("Mixed depths: one GPU took every reservation");
			instance.stop(false);
			if (!instance.failure().empty()) throw std::runtime_error(instance.failure());
		}
	} catch (...) {
		instance.stop(false);
		throw;
	}
	std::cout << "PASS mixed depths: two GPUs with tables to 4998 and 1200000 each found exactly what its own depth leaves, before and after a restart\n";
}

// Compares the memory estimate that Auto uses (OpenCL::estimatedMemory) with the buffers of a GPU that mines. The test
// runs without and with the big-prime sieve and split fills.
static void memoryEstimate() {
	for (const bool deep : {false, true}) {
		Core::Configuration config;
		config.openCLAllowCpuForTesting = true;
		config.openCLPlatform = openCLPlatform;
		config.openCLDevice = openCLDevice;
		config.openCLBatchSize = 4096;
		config.openCLPoolTargetFill = 4096;
		config.threads = 2;
		config.sieveWorkers = 1;
		config.pattern = {0, 2, 4, 2, 4, 6, 2};
		config.patternMin = {true, true, false, false, false, false, false};
		config.primeCountTarget = 7;
		config.primeCountMin = 5;
		config.initialBits = 320;
		config.initialTargetBits = 240;
		config.primeTableLimit = deep ? 268435455 : 67108863;
		config.openCLSieveDeepPrimeLimit = deep ? 67108864 : 0;
		config.openCLSieveFarSplit = deep ? 32 : 0;
		Core::Instance instance;
		instance.init(config);
		if (!instance.inited()) throw std::runtime_error("Memory: " + Core::formatContainer(instance.initMessages()));
		instance.addJob({true, 1, mpz_class(1) << 319});
		instance.startThreads();
		const auto deadline = std::chrono::steady_clock::now() + 400s;
		while (!instance.openCLProfile().batches) {
			if (!instance.failure().empty()) throw std::runtime_error(instance.failure());
			if (std::chrono::steady_clock::now() >= deadline) throw std::runtime_error("Memory: no batch in 400 s");
			std::this_thread::sleep_for(20ms);
		}
		instance.stop(false);
		const double used = double(instance.openCLProfile().peakBufferBytes);
		const auto devices = OpenCL::devices();
		const auto device = std::find_if(devices.begin(), devices.end(), [](const auto &d) { return d.platform == openCLPlatform && d.device == openCLDevice; });
		const double estimate = double(OpenCL::estimatedMemory(*device, Core::pipelineOptions(config), config.primeTableLimit).total);
		std::cout << "MEMORY table to " << config.primeTableLimit << ": buffers " << used / 1048576 << " MiB, estimate " << estimate / 1048576 << " MiB (" << 100 * (estimate / used - 1) << "%)" << std::endl;
		if (estimate < 0.97 * used || estimate > 1.05 * used) throw std::runtime_error("The memory estimate is off by more than 5% (3% below)");
	}
	std::cout << "PASS memory estimate\n";
}

// Restarts a GPU instance with a lower difficulty, a higher difficulty and a different prime table. Each run mines one
// set of reservations, and must agree with the GMP reference. If only the difficulty changes, the restart must keep the
// OpenCL owner and its prime table on the device.
static void retune(Core::Configuration config) {
	Core::Instance instance;
	std::set<uint32_t> primorials;
	auto mine = [&](bool keptOwner, bool keptTable, uint64_t uploads) {
		const auto expected = reference(config);
		instance.init(withGPUs(config));
		if (!instance.inited()) {
			std::string errors;
			for (const auto &message : instance.initMessages()) errors += message;
			throw std::runtime_error(errors);
		}
		const auto times = instance.initTimes();
		const auto table = instance.openCLTableReport();
		std::cout << "RETUNE target_bits=" << config.initialTargetBits << " table_limit=" << config.primeTableLimit
		          << " primorial_count=" << table.primorialCount << " uploads=" << table.uploads << ": " << instance.initTimesStr() << std::endl;
		if (times.openCLReused != keptOwner || times.tableReused != keptTable || table.uploads != uploads)
			throw std::runtime_error("Restart kept the wrong OpenCL state");
		primorials.insert(table.primorialCount);
		instance.addJob(expected.job);
		instance.startThreads();
		checkCompleted(instance, config, expected, false);
		instance.stop(false);
		if (!instance.failure().empty()) throw std::runtime_error(instance.failure());
	};
	try {
		mine(false, false, 1);
		config.initialTargetBits -= 12;
		mine(true, true, 1);
		config.initialTargetBits += 30;
		mine(true, true, 1);
		if (primorials.size() != 3) throw std::runtime_error("Retunes did not change the primorial");
		config.primeTableLimit += 1000;
		mine(true, false, 2);
		config.openCLBatchSize += 1;
		mine(false, false, 1);
	} catch (...) {
		instance.stop(false);
		throw;
	}
	std::cout << "PASS Core retune: restarts at other primorials keep the OpenCL owner and device table, results match GMP\n";
}

// A difficulty retune (stop with keepStats) must keep the stats. The tuple counts and the GPU counters of both runs add
// up, thus the averages continue after the restart. The tests and passes of each member must agree with the tuple
// counts, because both members are mandatory and the miner drops nothing.
static void retuneStats(Core::Configuration config) {
	config.pattern = {0, 2};
	config.patternMin = {true, true};
	config.primeCountMin = config.primeCountTarget = 2;
	Core::Instance instance;
	auto start = [&](const Expected &expected) {
		instance.init(withGPUs(config));
		if (!instance.inited()) {
			std::string errors;
			for (const auto &message : instance.initMessages()) errors += message;
			throw std::runtime_error(errors);
		}
		instance.addJob(expected.job);
		instance.startThreads();
	};
	auto finished = [&](uint64_t candidates) {
		const auto deadline = std::chrono::steady_clock::now() + 120s;
		for (;;) {
			if (!instance.failure().empty()) throw std::runtime_error(instance.failure());
			const auto s = Telemetry::snapshot(instance);
			if (s.tested.size() == 2 && s.tested[0] >= candidates && s.tuples[0] >= candidates) return s;
			if (std::chrono::steady_clock::now() >= deadline) throw std::runtime_error("Retune stats run did not finish");
			std::this_thread::sleep_for(2ms);
		}
	};
	try {
		const auto first = reference(config);
		start(first);
		const auto before = finished(first.candidates);
		instance.stop(true);
		config.initialTargetBits -= 12;
		const auto second = reference(config);
		start(second);
		const auto after = finished(first.candidates + second.candidates);
		if (!Telemetry::continues(before, after)) throw std::runtime_error("A retune reset the averages");
		for (size_t i = 0 ; i < after.tuples.size() ; ++i)
			if (after.tuples[i] != first.counts[i] + second.counts[i]) throw std::runtime_error("Tuple counts of both runs do not add up");
		if (after.tested[0] != after.tuples[0] || after.passed[0] != after.tuples[1] || after.tested[1] != after.tuples[1] || after.passed[1] != after.tuples[2])
			throw std::runtime_error("Per-member tests and passes disagree with the tuple counts: tuples " + std::to_string(after.tuples[0]) + "/" +
			    std::to_string(after.tuples[1]) + "/" + std::to_string(after.tuples[2]) + ", tested " + std::to_string(after.tested[0]) + "/" +
			    std::to_string(after.tested[1]) + ", passed " + std::to_string(after.passed[0]) + "/" + std::to_string(after.passed[1]));
		instance.stop(false);
	} catch (...) {
		instance.stop(false);
		throw;
	}
	std::cout << "PASS Core retune stats: averages continue across a retune, per-member tests and passes match GMP\n";
}

// Retunes must keep the GPU counters exactly, to the last bit. The test reads the counters after a restart, before the
// new run publishes anything, because its threads start before its job. The counters must be equal to those after the
// stop, and the averages must continue. A retune adds the run of each GPU to its stored counters. If the totals are
// then added in a different order, they can be lower because of rounding, and the averages would start again. The test
// has six runs in which both offsets mine. With --gpus 2, two GPUs mine.
static void retuneContinuity(Core::Configuration config) {
	config.pattern = {0, 2};
	config.patternMin = {true, true};
	config.primeCountMin = config.primeCountTarget = 2;
	config.threads = 3; // For two sieve workers, because the limit is threads - 1
	config.sieveWorkers = 2;
	config.primorialOffsets = {114023297140211ULL, 114189340938131ULL};
	const auto expected = reference(config);
	const unsigned runs = 6;
	using P = OpenCL::Profile;
	const std::vector<std::pair<const char*, double P::*>> times{{"kernel", &P::kernelSeconds}, {"root", &P::rootSeconds}, {"sieve", &P::sieveSeconds},
		{"near fill", &P::nearFillSeconds}, {"far fill", &P::farFillSeconds}, {"near split", &P::nearSplitSeconds}, {"far split", &P::farSplitSeconds},
		{"deep step", &P::deepStepSeconds}, {"deep seed", &P::deepSeedSeconds}, {"deep recompute", &P::deepRecomputeSeconds}, {"bucket clear", &P::bucketClearSeconds}, {"dead map", &P::deadMapSeconds},
		{"reservoir", &P::reservoirSeconds}, {"construct", &P::constructSeconds}, {"prime", &P::primeSeconds}, {"compact", &P::compactSeconds}, {"pool", &P::poolSeconds},
		{"host", &P::hostSeconds}, {"pack", &P::packSeconds}, {"upload", &P::uploadSeconds}, {"download", &P::downloadSeconds}, {"host wait", &P::hostWaitSeconds},
		{"enqueue", &P::enqueueSeconds}, {"slot wait", &P::slotWaitSeconds}, {"pool coordinator", &P::poolCoordinatorSeconds}, {"pool backpressure", &P::poolBackpressureSeconds}};
	Core::Instance instance;
	try {
		Telemetry::Snapshot finished; // The stats of the last run, after it published everything
		P stopped; // The counters after the stop of the last run
		uint64_t candidates = 0;
		for (unsigned run = 0 ; run < runs ; ++run) {
			instance.init(withGPUs(config));
			if (!instance.inited()) {
				std::string errors;
				for (const auto &message : instance.initMessages()) errors += message;
				throw std::runtime_error(errors);
			}
			instance.startThreads();
			if (run) {
				const std::string retune = "Retune " + std::to_string(run) + ": ";
				const auto restarted = Telemetry::snapshot(instance);
				const auto profile = instance.openCLRunProfile();
				for (const auto &[name, field] : times) {
					if (profile.*field != stopped.*field) {
						std::ostringstream text;
						text << std::setprecision(17) << retune << "the GPUs' " << name << " seconds changed from " << stopped.*field << " to " << profile.*field;
						throw std::runtime_error(text.str());
					}
				}
				if (restarted.sieveSeconds != finished.sieveSeconds || restarted.fermatSeconds != finished.fermatSeconds || restarted.otherSeconds != finished.otherSeconds)
					throw std::runtime_error(retune + "the stats' GPU kernel time changed");
				if (!Telemetry::continues(finished, restarted)) throw std::runtime_error(retune + "the averages restarted");
			}
			instance.addJob(expected.job);
			candidates += expected.candidates;
			const auto deadline = std::chrono::steady_clock::now() + 120s;
			for (;;) {
				if (!instance.failure().empty()) throw std::runtime_error(instance.failure());
				finished = Telemetry::snapshot(instance);
				if (finished.tested.size() == config.pattern.size() && finished.tested[0] >= candidates && finished.tuples[0] >= candidates) break;
				if (std::chrono::steady_clock::now() >= deadline)
					throw std::runtime_error("Retune continuity run " + std::to_string(run) + " did not finish: " + std::to_string(finished.tuples.empty() ? 0 : finished.tuples[0])
					    + " candidates tested of " + std::to_string(candidates) + ", member tests " + std::to_string(finished.tested.empty() ? 0 : finished.tested[0]));
				std::this_thread::sleep_for(2ms);
			}
			if (finished.tuples[0] != candidates) throw std::runtime_error("Retune continuity: the tuple counts of the runs do not add up");
			instance.stop(true);
			stopped = instance.openCLRunProfile();
		}
		for (size_t gpu = 0 ; gpu < instance.gpuCount() ; ++gpu) {
			if (!instance.gpuCounters(gpu).second) throw std::runtime_error("Retune continuity: GPU " + std::to_string(gpu) + " mined nothing");
		}
		instance.stop(false);
	} catch (...) {
		instance.stop(false);
		throw;
	}
	std::cout << "PASS Core retune continuity, " << gpuCount << " GPU(s): " << runs - 1 << " retunes keep the GPU counters to the bit and the averages continue\n";
}

// Measures the time of restarts on a GPU. An instance with the benchmark settings of the RX 5700 XT mines for `seconds`
// at each difficulty. It restarts with a lower difficulty, a higher difficulty and the first difficulty. The restarts
// are the same as for a difficulty retune (share rule of the pool, offsets of the network, margin factor 1.005). Each
// RETUNE line shows the steps of the restart and the time until the GPU searches new positions.
static void retuneTiming(int argc, char **argv) {
	Core::Configuration c;
	double seconds = 20;
	uint64_t batch = 65536; // Use a smaller value for OpenCL on a CPU
	for (int i = 2 ; i + 1 < argc ; i += 2) {
		const std::string key = argv[i], value = argv[i + 1];
		if (key == "--prime-table-limit")
			c.primeTableLimit = std::stoull(value);
		else if (key == "--seconds")
			seconds = std::stod(value);
		else if (key == "--batch-size")
			batch = std::stoull(value);
		else if (key == "--deep-prime-limit")
			c.openCLSieveDeepPrimeLimit = std::stoull(value);
		else
			throw std::invalid_argument("Usage: core-opencl-check --retune-timing [--platform N] [--device N] [--prime-table-limit N] [--seconds S] [--batch-size N] [--deep-prime-limit N]");
	}
	if (argc % 2) throw std::invalid_argument("Missing value for " + std::string(argv[argc - 1]));
	if (!c.primeTableLimit) c.primeTableLimit = 4294967295ULL;
	c.openCL = true;
	c.openCLAllowCpuForTesting = true;
	c.openCLPlatform = openCLPlatform;
	c.openCLDevice = openCLDevice;
	c.openCLBatchSize = batch;
	c.openCLPipelineDepth = 2;
	c.openCLCommandWindow = 4;
	c.openCLExponentBits = 128;
	c.openCLPRPLocalSize = 32;
	c.openCLPoolCapacity = 2 * batch;
	c.openCLPoolTargetFill = batch / 2;
	c.openCLPoolMaxAgeMs = 500;
	c.openCLReservoirMaxAgeMs = 250;
	c.openCLSegmentBits = 24;
	c.openCLSieveWindowSegments = 2;
	c.openCLSieveFarRounds = 4;
	c.openCLSieveFarStage = 4096;
	c.threads = 4;
	c.sieveWorkers = 2;
	c.sieveBits = 25;
	c.sieveIterations = 512;
	c.pattern = {0, 2, 4, 2, 4, 6, 2};
	c.patternMin = {true, true, false, false, false, false, false};
	c.primeCountTarget = 7;
	c.primeCountMin = 5;
	Core::Instance instance;
	const auto counters = [&] {
		const auto published = instance.benchmarkCounters();
		return std::make_pair(published.second.value_or(0), published.first.empty() ? 0 : published.first[0]);
	};
	std::chrono::steady_clock::time_point restartStart{};
	uint32_t step = 0;
	try {
		for (const uint32_t difficulty : {1152u, 1130u, 1180u, 1152u}) {
			c.initialBits = difficulty;
			c.initialTargetBits = difficulty - 264 - uint32_t(std::ceil(difficulty * 0.005));
			if (step) instance.stop(true);
			const auto initStart = std::chrono::steady_clock::now();
			if (!step) restartStart = initStart;
			instance.init(c);
			if (!instance.inited()) {
				std::string errors;
				for (const auto &message : instance.initMessages()) errors += message;
				throw std::runtime_error(errors);
			}
			const auto table = instance.openCLTableReport();
			instance.addJob({true, step + 1, mpz_class(1) << difficulty});
			const auto before = counters();
			instance.startThreads();
			const double restartSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - restartStart).count();
			const auto started = std::chrono::steady_clock::now();
			double firstPositions = -1;
			while (std::chrono::steady_clock::now() - started < std::chrono::duration<double>(seconds) && instance.failure().empty()) {
				if (firstPositions < 0 && counters().first > before.first)
					firstPositions = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
				std::this_thread::sleep_for(10ms);
			}
			if (!instance.failure().empty()) throw std::runtime_error(instance.failure());
			const double elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count();
			const auto after = counters();
			std::cout << "RETUNE step=" << step << " difficulty=" << difficulty << " primorial_count=" << table.primorialCount
			          << " deep_primes=" << table.deepPrimes << " deep_generated=" << table.deepGenerated
			          << " restart_s=" << restartSeconds << " first_positions_s=" << (firstPositions < 0 ? "none"s : std::to_string(firstPositions))
			          << " positions_per_s=" << double(after.first - before.first) / elapsed
			          << " candidates_per_s=" << double(after.second - before.second) / elapsed << '\n'
			          << "RETUNE step=" << step << " " << instance.initTimesStr() << '\n'
			          << "RETUNE step=" << step << " programs " << instance.openCLProgramReport().text() << std::endl;
			restartStart = std::chrono::steady_clock::now();
			++step;
		}
		instance.stop(false);
	} catch (...) {
		instance.stop(false);
		throw;
	}
	std::cout << "PASS retune timing\n";
}

static void checkConfigurationLimits() {
	auto rejected = [](Core::Configuration config, const std::string &reason) {
		Core::Instance instance;
		instance.init(config);
		std::string errors;
		for (const auto &message : instance.initMessages()) errors += message;
		if (instance.inited() || errors.find(reason) == std::string::npos)
			throw std::runtime_error("Invalid reservation was not rejected: " + errors);
	};
	Core::Configuration config;
	config.openCL = false;
	config.pattern = {0};
	config.patternMin = {true};
	config.primeCountMin = config.primeCountTarget = 1;
	config.primorialOffsets = {114023297140211ULL};
	config.primeTableLimit = 5000;
	config.threads = config.sieveWorkers = 1;
	config.initialBits = 256;
	config.initialTargetBits = 160;
	config.sieveBits = 32;
	rejected(config, "SieveBits");
	config.sieveBits = 6;
	config.sieveIterations = uint64_t(1) << 58;
	rejected(config, "must have less than");
	config.sieveBits = 31;
	config.sieveIterations = 2;
	rejected(config, "2^32 positions on the CPU");
	config.sieveBits = 6;
	config.sieveIterations = 1;
	config.initialTargetBits = 7;
	rejected(config, "There is no primorial");
	config.initialTargetBits = 160;
	config.openCL = true;
	config.primeTableLimit = UINT64_MAX;
	rejected(config, "PrimeTableLimit = 18446744073709551615");
	config.primeTableLimit = 4294967297;
	rejected(config, "4294967296");
	config.openCLSieveDeepPrimeLimit = 2147483648;
	config.primeTableLimit = 17179869184;
	rejected(config, "17179869183");
	config.openCLSieveDeepPrimeLimit = 0;
	config.primeTableLimit = 5000;
	config.openCLBatchSize = UINT64_MAX;
	rejected(config, "18446744073709551615");
	config.openCLBatchSize = 1024;
	config.sieveBits = 6;
	config.sieveIterations = uint64_t(1) << 58;
	rejected(config, "must have less than");
	std::cout << "PASS: invalid shifts, overflowing reservation spans and retained CPU factor width rejected before allocation.\n";
}

int main(int argc, char **argv) {
	try {
		bool cpuOnly = false, overlap = false; // --overlap enables OpenCLReservationOverlap
		int kept = 1;
		for (int i = 1 ; i < argc ; ++i) {
			const std::string arg = argv[i];
			if (arg == "--gpus" && i + 1 < argc) {
				gpuCount = static_cast<unsigned>(OpenCL::parseUnsigned(argv[++i], "--gpus"));
				if (!gpuCount || gpuCount > 16) throw std::invalid_argument("--gpus must be 1..16");
			} else if ((arg == "--platform" || arg == "--device") && i + 1 < argc) {
				const auto index = OpenCL::parseUnsigned(argv[++i], arg.c_str());
				if (index > UINT16_MAX) throw std::invalid_argument(arg + " is too large");
				(arg == "--platform" ? openCLPlatform : openCLDevice) = static_cast<uint16_t>(index);
			} else
				argv[kept++] = argv[i];
		}
		argc = kept;
		if (argc == 2 && std::string(argv[1]) == "--configuration-only") {
			checkConfigurationLimits();
			return 0;
		}
		if ((argc == 2 || (argc == 4 && std::string(argv[2]) == "--timeout-seconds")) && std::string(argv[1]) == "--mixed-depths") {
			if (argc == 4) completionTimeoutSeconds = OpenCL::parseUnsigned(argv[3], "--timeout-seconds");
			mixedDepths();
			return 0;
		}
		if (argc == 2 && std::string(argv[1]) == "--memory") {
			memoryEstimate();
			return 0;
		}
		if (argc == 2 && std::string(argv[1]) == "--sieve-lifecycle") {
			Core::Configuration c;
			c.openCL = false;
			c.openCLAllowCpuForTesting = true;
			c.openCLPlatform = openCLPlatform;
			c.openCLDevice = openCLDevice;
			c.openCLBatchSize = 13;
			c.openCLPipelineDepth = 3;
			c.openCLPoolCapacity = 52;
			c.openCLPoolTargetFill = 13;
			c.openCLSegmentBits = 5;
			c.openCLSieveWindowSegments = 2;
			c.threads = 2;
			c.sieveWorkers = 1;
			c.primeTableLimit = 5000;
			c.sieveBits = 9;
			c.sieveIterations = 2;
			c.pattern = {0};
			c.patternMin = {true};
			c.primeCountMin = c.primeCountTarget = 1;
			c.primorialOffsets = {114023297140211ULL};
			c.initialBits = 256;
			c.initialTargetBits = 160;
			const auto expected = reference(c);
			// The smallest segment of the CPU sieve has 2^10 positions. Therefore, the CPU sieve searches the same 1024
			// positions as one segment.
			auto cpu = c;
			cpu.sieveBits = 10;
			cpu.sieveIterations = 1;
			run(cpu, expected);
			c.openCL = true;
			run(c, expected);
			// Tests the big-prime sieve with the primes of the table above 2^20.
			auto deep = c;
			deep.primeTableLimit = 1200000;
			deep.openCLSieveDeepPrimeLimit = 1048576;
			deep.openCLSegmentBits = 12;
			const auto deepExpected = reference(deep);
			run(deep, deepExpected);
			// Tests OpenCLSieveDeadWords with slices of 2^12 positions, without and with the big-prime sieve.
			auto words = c;
			words.openCLSegmentBits = 12;
			words.openCLSieveDeadWords = true;
			run(words, expected);
			deep.openCLSieveDeadWords = true;
			run(deep, deepExpected);
			std::cout << "PASS Core: CPU/GMP, the GPU sieve, its deep tier and OpenCLSieveDeadWords, verified receipt scopes, 16 windows, cancellation and reinitialization\n";
			retune(c);
			retuneStats(c);
			retuneContinuity(c);
			return 0;
		}
		if (argc >= 2 && std::string(argv[1]) == "--retune-timing") {
			retuneTiming(argc, argv);
			return 0;
		}
		uint32_t local = 0, pipelineDepth = 1, commandWindow = 4, selectedBits = 0, lanesFrom = 0;
		uint64_t batchSize = 0, reservoirAge = 250, poolCapacity = 0, poolTarget = 0, poolAge = 250;
		auto number = [](const char *value) {
			std::string text(value);
			uint64_t result = 0;
			const auto parsed = std::from_chars(text.data(), text.data() + text.size(), result);
			if (text.empty() || text.find_first_not_of("0123456789") != std::string::npos || parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size())
				throw std::invalid_argument("Expected uint64 decimal integer");
			return result;
		};
		auto narrow = [&](const char *value) {
			const auto result = number(value);
			if (result > UINT32_MAX) throw std::invalid_argument("Value exceeds uint32 representation");
			return static_cast<uint32_t>(result);
		};
		for (int i = 1 ; i < argc ; ++i) {
			std::string arg = argv[i];
			if (arg == "--cpu-only")
				cpuOnly = true;
			else if (arg == "--overlap")
				overlap = true;
			else if (arg == "--bits" && i + 1 < argc)
				selectedBits = narrow(argv[++i]);
			else if (arg == "--timeout-seconds" && i + 1 < argc) {
				completionTimeoutSeconds = narrow(argv[++i]);
				if (!completionTimeoutSeconds || completionTimeoutSeconds > 3600)
					throw std::invalid_argument("Diagnostic timeout must be 1..3600 seconds");
			} else if (arg == "--local-size" && i + 1 < argc)
				local = narrow(argv[++i]);
			else if (arg == "--batch-size" && i + 1 < argc)
				batchSize = number(argv[++i]);
			else if (arg == "--pipeline-depth" && i + 1 < argc)
				pipelineDepth = narrow(argv[++i]);
			else if (arg == "--command-window" && i + 1 < argc)
				commandWindow = narrow(argv[++i]);
			else if (arg == "--reservoir-age-ms" && i + 1 < argc)
				reservoirAge = number(argv[++i]);
			else if (arg == "--pool-capacity" && i + 1 < argc)
				poolCapacity = number(argv[++i]);
			else if (arg == "--pool-target-fill" && i + 1 < argc)
				poolTarget = number(argv[++i]);
			else if (arg == "--pool-age-ms" && i + 1 < argc)
				poolAge = number(argv[++i]);
			else if (arg == "--prp-lanes-from" && i + 1 < argc)
				lanesFrom = narrow(argv[++i]);
			else if (arg == "--program-cache" && i + 1 < argc) {
				programCache = argv[++i];
				std::filesystem::remove_all(programCache);
			} else
				throw std::invalid_argument("Usage: core-opencl-check [--platform N] [--device N] [--cpu-only] [--overlap] [--program-cache DIR] [--bits 256|1152] [--timeout-seconds 1..3600] [--local-size N] [--batch-size positive N] [--pipeline-depth N] [--command-window N] [--reservoir-age-ms N] [--pool-capacity N] [--pool-target-fill N] [--pool-age-ms N] [--prp-lanes-from BITS]");
		}
		if (selectedBits && selectedBits != 256 && selectedBits != 1152)
			throw std::invalid_argument("Lifecycle width fixture must be 256 or 1152 bits");
		if (batchSize > UINT32_MAX || pipelineDepth < 1 || !commandWindow)
			throw std::invalid_argument("Invalid lifecycle batch/slot geometry");
		if (!cpuOnly && OpenCL::devices().empty()) return 77;
		Core::Configuration config;
		config.openCLPRPLocalSize = local;
		if (batchSize) config.openCLBatchSize = batchSize;
		config.openCLPipelineDepth = pipelineDepth;
		config.openCLCommandWindow = commandWindow;
		config.openCLReservoirMaxAgeMs = reservoirAge;
		config.openCLPoolCapacity = poolCapacity;
		config.openCLPoolTargetFill = poolTarget;
		config.openCLPoolMaxAgeMs = poolAge;
		config.openCLProgramCache = programCache;
		config.openCLReservationOverlap = overlap;
		config.openCLPRPLanesFrom = lanesFrom;
		config.openCLSegmentBits = 12;
		config.threads = 2;
		config.sieveWorkers = 1;
		config.primeTableLimit = 5000;
		config.sieveBits = 12;
		config.sieveIterations = 2;
		config.pattern = {0};
		config.patternMin = {true};
		config.primeCountMin = config.primeCountTarget = 1;
		config.primorialOffsets = {114023297140211ULL};
		config.initialBits = 256;
		config.initialTargetBits = 160;
		config.openCLAllowCpuForTesting = true;
		config.openCLPlatform = openCLPlatform;
		config.openCLDevice = openCLDevice;
		for (unsigned bits : {256u, 1152u}) {
			if (selectedBits && bits != selectedBits) continue;
			config.initialBits = bits;
			config.initialTargetBits = bits - 96;
			auto expected = reference(config);
			config.openCL = false;
			run(config, expected);
			if (!cpuOnly) {
				config.openCL = true;
				for (unsigned threads : {1u, 3u}) {
					config.threads = threads;
					run(config, expected);
				}
			}
			std::cout << "PASS: " << (cpuOnly ? "CPU" : "CPU and OpenCL") << " queues agree with independent GMP reference at "
			          << bits << " bits (" << expected.candidates << " candidates, " << expected.results.size()
			          << " primes), cancellation and reinitialization; configured GPU batches="
			          << pipelineDepth << 'x' << config.openCLBatchSize << ".\n";
		}
		if (!cpuOnly && pipelineDepth > 1) {
			auto simultaneous = config;
			simultaneous.openCL = true;
			simultaneous.initialBits = 256;
			simultaneous.initialTargetBits = 160;
			simultaneous.sieveIterations = 2;
			const auto requiredCandidates = OpenCL::checkedMultiply(uint64_t(pipelineDepth) + 1,
			    simultaneous.openCLBatchSize, "integrated lifecycle candidate supply");
			Expected supplied;
			for (;;) {
				supplied = reference(simultaneous);
				if (supplied.candidates > requiredCandidates) break;
				if (simultaneous.sieveIterations >= 512)
					throw std::runtime_error("Unable to supply slots+1 full batches for integrated lifecycle");
				simultaneous.sieveIterations *= 2;
			}
			run(simultaneous, supplied, true);
			std::cout << "PASS: supplemental 256-bit integrated " << pipelineDepth
			          << "-slot lifecycle at configured batch=" << simultaneous.openCLBatchSize
			          << ", candidates=" << supplied.candidates << ", iterations=" << simultaneous.sieveIterations
			          << "; achieved all configured active slots, full batches, exact job IDs and GMP accounting.\n";
		}
		// This prime table has primes that are larger than a segment. The CPU sieve stores their hits in lists for each
		// segment. The fixture also tests all seven members of a tuple.
		config.initialBits = 256;
		config.initialTargetBits = 176;
		config.sieveBits = 10;
		config.sieveIterations = 64;
		config.primeTableLimit = 100000;
		config.openCLBatchSize = batchSize ? batchSize : 64;
		config.pattern = {0, 2, 4, 2, 4, 6, 2};
		config.patternMin = std::vector<bool>(7, true);
		config.primeCountTarget = 7;
		config.primorialOffsets = {380284918609481ULL};
		auto tupleExpected = reference(config);
		if (tupleExpected.candidates < 64 || !tupleExpected.counts[1])
			throw std::runtime_error("Tuple regression must exercise multiple tasks and CPU verification: " + std::to_string(tupleExpected.candidates) + " candidates, " + std::to_string(tupleExpected.counts[1]) + " primes");
		for (bool gpu : {false, true}) {
			if (gpu && cpuOnly) continue;
			config.openCL = gpu;
			for (unsigned threads : {1u, 3u}) {
				config.threads = threads;
				run(config, tupleExpected);
			}
		}
		std::cout << "PASS: seven-member tuple sieve and tails, large-prime lists, and zero-index elimination ("
		          << tupleExpected.candidates << " candidates, " << tupleExpected.counts[1] << " base primes).\n";
		// Uses two primorial offsets, and a pattern with optional members and a minimum length of 2. The test compares
		// every result and every counter.
		config.pattern = {0, 2, 4, 2};
		config.patternMin = {true, false, false, false};
		config.primeCountTarget = 4;
		config.primeCountMin = 2;
		config.sieveWorkers = 2;
		config.primorialOffsets = {114023297140211ULL, 114189340938131ULL};
		auto optionalExpected = reference(config);
		if (optionalExpected.results.empty()) throw std::runtime_error("Optional/multiple-offset fixture has no results");
		config.openCL = false;
		run(config, optionalExpected);
		if (!cpuOnly) {
			config.openCL = true;
			run(config, optionalExpected);
		}
		std::cout << "PASS: two primorial offsets, optional members, minimum length two and exact result metadata.\n";
		if (cpuOnly) return 0;
		Core::Instance failing;
		failing.init(config);
		if (!failing.inited()) throw std::runtime_error("Failure-path initialization failed");
		failing.addJob({true, 99, (mpz_class(1) << 4097)});
		failing.startThreads();
		const auto deadline = std::chrono::steady_clock::now() +
		    (completionTimeoutSeconds ? std::chrono::seconds(completionTimeoutSeconds) : 30s);
		while (failing.failure().empty() && std::chrono::steady_clock::now() < deadline)
			std::this_thread::sleep_for(2ms);
		failing.stop(false);
		if (failing.failure().find("4096 bits") == std::string::npos || !failing.getResults().empty())
			throw std::runtime_error("Oversize job did not stop with an explicit error");
		std::cout << "PASS: out-of-range runtime job stops without emitting results.\n";
		if (!programCache.empty()) {
			if (!storingStarts || !cachedStarts || !aheadStarts)
				throw std::runtime_error("Program cache: " + std::to_string(storingStarts) + " storing, " + std::to_string(cachedStarts) + " cached and " + std::to_string(aheadStarts) + " building ahead starts");
			std::cout << "PASS: program cache: " << storingStarts << " starts stored programs, " << cachedStarts << " started from cached programs alone, "
			          << aheadStarts << " built programs ahead.\n";
			std::filesystem::remove_all(programCache);
		}
		return 0;
	} catch (const std::exception &e) {
		std::cerr << "FAIL: " << e.what() << '\n';
		return 1;
	}
}
