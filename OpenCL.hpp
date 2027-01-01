// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

#pragma once
#include <array>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <gmpxx.h>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace OpenCL {
// The PCI address of a GPU: domain, bus, device and function. The driver reports it through an AMD or a Khronos device
// query.
struct PciLocation {
	uint32_t domain = 0, bus = 0, device = 0, function = 0;
	bool operator==(const PciLocation &other) const {
		return domain == other.domain && bus == other.bus && device == other.device && function == other.function;
	}
	std::string text() const; // For example "03:00.0". The text only includes the domain if it is not 0
};
// An entry in the list of OpenCL devices: its position in the list, its properties and its limits.
// devices() assigns a number (gpuNumber) to each GPU, in the order of the list. If more than one platform lists the
// same GPU (the same PCI address), only one of these entries has the number. This is the first entry, or the entry of
// the AMD platform if there is one. In the other entries, sameAs contains the number of the GPU.
struct DeviceInfo {
	unsigned platform, device;
	std::string platformName, name, vendor, driver, version;
	bool gpu;
	std::string extensions;
	uint64_t globalMemory = 0, maxAllocation = 0, localMemory = 0;
	size_t maxWorkGroup = 0;
	unsigned addressBits = 0, computeUnits = 0;
	std::string boardName{}; // The product name from the AMD driver, or name
	std::optional<PciLocation> pci{};
	std::optional<unsigned> gpuNumber{}, sameAs{};
	// The part of globalMemory in bytes that was free when the miner started (GPUSensors::readFreeMemory). Empty if
	// unknown.
	std::optional<uint64_t> freeMemory{};
	std::string capabilities() const;
};
// The number of 32-bit limbs for candidates of `bits` bits. The 4 additional bits are necessary because the lazy
// reduction of the FIPS square needs n < R/16.
unsigned arithmeticLimbs(size_t bits);
// The number of 29-bit digits that Fips29 uses for candidates of up to `bits` bits in `limbs` limbs. This is the
// smallest number that keeps n < R'/16, with R' = 2^(29 digits): ceil((bits + 4) / 29), but at most
// ceil(32 limbs / 29). The result is 0 if more than 62 digits are necessary (above 1794 bits), because the column sums
// of Fips29 could then exceed 2^64. The 32-bit FIPS code tests these candidates.
unsigned arithmeticDigits(size_t bits, unsigned limbs);
// The exponent of the Montgomery radix that the states and the ones of the Fermat test use: 29 * digits, or 32 * limbs
// if digits is 0.
unsigned montgomeryBits(unsigned limbs, unsigned digits);
// The number of digits that the Fermat test on `lanes` lanes (lanes.cl) uses for candidates of up to `bits` bits. This
// is ceil((bits + 4) / 29), rounded up to complete big digits of `lanes` digits. The result is 0 if a lane needs more
// than 62 digits, because the column sums of the lane could then exceed 2^64.
unsigned laneDigits(size_t bits, unsigned lanes);
// With OpenCLPRPLanes = Auto, the Fermat test uses 2 lanes for candidates of this size, in bits, or more. Smaller
// candidates use one lane. Above 3592 bits, 2 lanes are not sufficient, and the test uses 4 lanes. The result is the
// same for all GPU families and all values of OpenCLPRPWaves, so the function does not use its parameters.
unsigned laneSwitchBits(const DeviceInfo &device, unsigned prpWaves);
// The largest number of lanes that Auto uses on this GPU family. Candidates that need more lanes use one lane.
unsigned laneAutoMax(const DeviceInfo &device);
// With OpenCLPRPWaves = Auto, a program with `digits` digits of Fips29 and `lanes` lanes uses this minimum number of
// waves for each SIMD unit. The number depends on the GPU family. With 0, the kernel uses its own value. This is 5
// waves with one lane, and no minimum with more lanes.
unsigned autoPrpWaves(const DeviceInfo &device, unsigned digits, unsigned lanes);

struct PipelineOptions;
std::vector<DeviceInfo> devices();
// Waits until the background thread has no program to build (Device::setProgramBuildAhead). Only the tests use it.
void waitForProgramsAhead();
void numberGPUs(std::vector<DeviceInfo> &devices); // Sets gpuNumber and sameAs. devices() includes this step

// The values that Auto uses for the settings of a GPU. They depend on the properties that the GPU reports. They come
// from measurements on the RX 5700 XT (gfx1010) and the RX 9070 XT (gfx1201).
// RDNA 4 GPUs (gfx12) fill the far buckets for 8 rounds at a time, through groups of 32 slices. Their big-prime sieve
// starts at 2^29. Other GPUs fill the far buckets directly, for 4 rounds at a time. Their big-prime sieve starts at
// 2^31.
// Vega and CDNA GPUs (gfx9) only support waves of 64 work-items. Their Fermat test uses work-groups of 64, because
// work-groups of 32 leave half of each wave idle. It uses one wave for each SIMD unit, because the kernel then does not
// need scratch memory. Other GPUs use work-groups of 32.
// The rules do not depend on the size of the local memory. With 32 KiB, the sieve uses smaller slices. It is not
// measured if groups of slices for the far buckets are then faster on RDNA 1 to RDNA 3 GPUs.
// The prime table is the deepest table whose estimated memory fits in the available memory of the GPU. The first limit
// is 2^33 - 1, because mining was slower with 2^34 on the RX 9070 XT. The limits decrease in steps of 2^28 down to
// 2^32 - 1. Below that, the limits are the powers of 2 down to 2^28, less 1. The last limit applies even if its table
// does not fit.
// The big-prime sieve is disabled if the table ends below its start.
struct AutoSettings {
	// deepStart is the start of the big-prime sieve, also if the table ends below it. The miner needs it if the user
	// specifies PrimeTableLimit.
	uint64_t primeTableLimit = 0, sieveDeepPrimeLimit = 0, deepStart = 0;
	// With 0, the sieve uses up to 4 rounds and direct fills, and autoPrpWaves selects the waves.
	uint32_t sieveFarRounds = 0, sieveFarSplit = 0, prpWaves = 0;
	uint32_t prpLocalSize = 32; // The size of the work-groups of the Fermat test
	uint64_t memory = 0; // The estimated GPU memory in bytes for mining with this table
	std::string text() const;
};
// options contains the settings that determine the sizes of the GPU buffers (Core::pipelineOptions). deepPrimeLimit and
// farSplit contain the values that the user specified for these settings. These values and the number of members in the
// pattern also change the memory estimate.
AutoSettings autoSettings(const DeviceInfo &device, PipelineOptions options, std::optional<uint64_t> deepPrimeLimit = std::nullopt,
    std::optional<uint32_t> farSplit = std::nullopt, unsigned members = 7);
// The estimated GPU memory in bytes for mining with a prime table up to `limit`. The big-prime sieve starts at
// options.sieveDeepPrimeLimit (0 disables it).
// total contains the tables, the buckets of the sieve with the sizes that BucketSieve calculates, the ring of segments,
// and the survivor pools. It was within 2% of six measurements on the RX 5700 XT and the RX 9070 XT, from 3.9 to 15.0
// GB.
// largest is the size of each of the three buffers for the entries of the big-prime sieve, or 0 without this sieve. The
// buffers for the buckets never exceed the largest allocation of the GPU.
struct MemoryEstimate {
	uint64_t total = 0, largest = 0;
};
MemoryEstimate estimatedMemory(const DeviceInfo &device, const PipelineOptions &options, uint64_t limit, unsigned members = 7);
// The GPU memory that Auto can use: the free memory less driverReserve, or 90% of the GPU memory if the free memory is
// unknown.
// The driver uses a part of the reserve for the programs, queues and page tables of the miner (0.1 GiB on the RX 5700
// XT). Windows moves buffers to the memory of the PC before the GPU memory is full. The mining speed then decreases to
// half or less. On the RX 5700 XT (8 GB), this occurs when less than about 0.4 GiB would remain free. The rest of the
// reserve is for other programs, which used up to 0.35 GiB more while the miner ran.
#ifdef _WIN32
constexpr uint64_t driverReserve = uint64_t(1) << 30;
#else
constexpr uint64_t driverReserve = uint64_t(512) << 20;
#endif
uint64_t availableMemory(const DeviceInfo &device);
// The free memory of a GPU in bytes, as its OpenCL runtime reports it. Empty if the runtime does not report it. Only
// the AMD runtime has this query.
std::optional<uint64_t> runtimeFreeMemory(const DeviceInfo &device);

// The odd numbers above the prime table of the host, up to 2^34 - 1. The host sieves them once for the big-prime sieves
// of all GPUs that use primes above 2^32 (configureTable).
// The data consists of complete blocks of 2^24 numbers, from the block that contains `from` + 1 to the block that
// contains `to`. Each block has one bit for each of its odd numbers, starting at (block << 24) + 1. The bit is 1 if the
// number is composite. A range of 2^32 numbers needs 256 MiB.
struct DeepSieve {
	DeepSieve(uint64_t from, uint64_t to);
	uint64_t firstBlock = 0;
	std::vector<std::vector<uint8_t>> blocks;
	double seconds = 0;
};

// Data from the GPU failed a check of the survivor pools on the host. The cause is an error in the memory or the
// arithmetic of the GPU, and not in the settings or the accounting of the host. The miner discards the run, as after a
// change of the job, and the next run can start immediately.
// what() contains the name of the failed check. details contains the values, the slot and the result of a second read.
struct DeviceDataError : std::runtime_error {
	DeviceDataError(const std::string &check, const std::string &values) :
	    std::runtime_error(check), details(values) {}
	std::string details;
};

// The counters of a pipeline run, which are the sums over its receipts. The times of the kernels are the sums of the
// event durations on all queues. The queues run at the same time, so these sums can exceed the elapsed time.
// hostSeconds is the elapsed time on the host and includes all waits. In residues() and runSieve(), it also includes
// program builds.
struct Profile {
	// The published work: the batches of first tests, their candidates, and the positions of the sieve.
	uint64_t batches = 0, candidates = 0, maxBatch = 0, sievePositions = 0, memberTests = 0;
	std::array<uint64_t, 64> activeByMember{};
	unsigned memberCount = 0, minJobBits = 0, maxJobBits = 0, minLimbs = 0, maxLimbs = 0;
	// The times of the kernels for each stage. The stages of the sieve are the roots, the fills, the clears of the
	// buckets, the dead-word map, and the slice kernel (sieveSeconds). The near fills, the far fills, the split fills
	// and the big-prime sieve have separate times.
	uint64_t dispatches = 0, overflowRetries = 0;
	double kernelSeconds = 0, maxKernelSeconds = 0;
	double rootSeconds = 0, sieveSeconds = 0, nearFillSeconds = 0, farFillSeconds = 0, nearSplitSeconds = 0, farSplitSeconds = 0;
	double deepStepSeconds = 0, deepSeedSeconds = 0, deepRecomputeSeconds = 0, bucketClearSeconds = 0, deadMapSeconds = 0;
	double reservoirSeconds = 0, constructSeconds = 0, primeSeconds = 0, compactSeconds = 0, poolSeconds = 0;
	// The host: the transfers, the waits for the command window, and the reads of the status through mapped memory.
	double hostSeconds = 0, packSeconds = 0, uploadSeconds = 0, downloadSeconds = 0, hostWaitSeconds = 0, enqueueSeconds = 0;
	uint64_t hostWaits = 0, maxInFlight = 0, mappedReadbacks = 0; // maxInFlight: pending commands in one queue
	uint64_t bufferBytes = 0, peakBufferBytes = 0, bufferAllocations = 0, allocationFailures = 0;
	// The queues for the Fermat tests: the waits for a free queue, and the wakes of the thread that waits. A completion
	// callback wakes this thread. If the driver does not support callbacks, a waiter thread wakes it.
	uint64_t configuredQueues = 0, requestedBatchesInFlight = 1, maxBatchesInFlight = 0, slotWaits = 0;
	double slotWaitSeconds = 0;
	std::vector<uint32_t> usedArithmeticQueues;
	uint64_t schedulerWakes = 0, schedulerTimeouts = 0, completionNotifications = 0;
	// Commands for which the driver reported an end before the start. The times above do not include them.
	uint64_t invalidTimestamps = 0;
	uint64_t completionCallbackRegistrations = 0, completionWaiterRegistrations = 0, unsupportedCallbacks = 0, completionWaiterThreads = 0;
	// The survivor pools: the candidates that entered and left them, the dispatches, the copies, the flushes for each
	// reason, and the largest occupancy. poolMergedDispatches counts the dispatches with candidates from more than one
	// source batch.
	uint64_t poolInputCandidates = 0, poolOutputCandidates = 0, poolDispatches = 0, poolMergedDispatches = 0;
	uint64_t poolCopies = 0, poolCopyBytes = 0, poolFullFlushes = 0, poolAgeFlushes = 0, poolEndFlushes = 0, poolPressureFlushes = 0;
	uint64_t poolMaxCount = 0, poolMaxReserved = 0, poolMaxCommitted = 0, poolBufferBytes = 0;
	double poolCoordinatorSeconds = 0, poolBackpressureSeconds = 0, poolMaxAgeSeconds = 0;
	std::array<uint64_t, 64> poolDispatchesByMember{}, poolCandidatesByMember{};
	// The reservoir, which collects the candidates of several sieve segments into the batches of the first tests.
	uint64_t reservoirAppends = 0, reservoirCandidates = 0, reservoirFullBatches = 0, reservoirPartialBatches = 0;
	uint64_t reservoirAgeDrains = 0, maxReservoirCount = 0;
	double maxReservoirAgeSeconds = 0;
	// The work that the miner discarded when a reservation was canceled, for example because of a new job. For each
	// member, it consists of the candidates that waited for a test and of those in a test. It also includes the results
	// of the unpublished batches, by length. Member 0 stands for the reservoir and the first tests.
	// A mismatch means that the number of these candidates was different from the remaining counts of the batches. The
	// miner also discards a run after a DeviceDataError, but counts it separately in discardErrors. It does not check
	// such a run for a mismatch, because the counts can contain the incorrect data.
	uint64_t discardEvents = 0, discardMismatches = 0, discardErrors = 0;
	std::array<uint64_t, 64> discardedWaitingByMember{}, discardedTestingByMember{};
	std::array<uint64_t, 65> discardedResultsByLength{};
	// The finished tests of each member and the candidates that passed them, in all dispatches of the survivor pools,
	// published or not. Therefore, job changes do not distort the pass rate of a member (r = tested / passed). The
	// miner reports these counters together with the discarded work, and not in the published receipts.
	std::array<uint64_t, 64> testedByMember{}, passedByMember{};
	// The geometry of the sieve and its number of rounds. add() keeps the largest value of each geometry field.
	uint64_t sieveWindowSpan = 0, sieveEffectiveSpan = 0, sieveBankBytes = 0, sieveRingSegments = 0, sieveFarRounds = 0, sieveFarStage = 0;
	uint64_t sieveNearSplit = 0, sieveFarSplit = 0; // Slices in each coarse bucket, 1 for direct fills
	uint64_t sieveWindows = 0, preparedPositions = 0;
	uint64_t sievedAhead = 0; // Runs whose sieve started during the previous run (NextReservation)
	// The big-prime sieve: its primes, the bits of its buckets, and the hits that each work-group keeps in local
	// memory. deepSteps counts the buckets that the sieve processed. deepRecomputes counts the passes for which it
	// calculated the hits again.
	uint64_t deepPrimes = 0, deepBucketBits = 0, deepStage = 0, deepSteps = 0, deepRecomputes = 0;
	// The launches of the Fermat test (prime_slice): the geometry of the work-groups and the limits of the kernel.
	uint64_t prpDispatches = 0, prpPaddedWorkItems = 0;
	uint64_t minPrpCount = 0, maxPrpCount = 0, minPrpGlobal = 0, maxPrpGlobal = 0;
	unsigned prpLocalSize = 0, prpRequestedLocalSize = 0, prpKernelLimbs = 0, prpRadixBits = 0;
	unsigned prpLanes = 0; // Lanes for each candidate
	uint64_t prpKernelMaxGroup = 0, prpPreferredMultiple = 0, prpLocalBytes = 0, prpPrivateBytes = 0;
	std::string prpKernelName;
	void add(const Profile &other);
	// Adds only the counters of the discarded work and of the finished tests of each member. add() includes them.
	void addDiscards(const Profile &other);
	std::string prpGeometry() const;
};

struct PipelineOptions {
	uint64_t batchSize = 1024;
	uint32_t segmentBits = 20, exponentBits = 64;
	uint32_t pipelineDepth = 1; // The queues for the Fermat tests. Each queue tests one batch at a time
	uint64_t sieveWindowSegments = 8;
	// The segments in each epoch of 32-bit positions. 0 selects the value automatically. The tests use small epochs.
	uint64_t sieveEpochSegments = 0;
	// The entries in each slice bucket. 0 selects the value automatically. The tests use small buckets to cause
	// overflows.
	uint32_t sieveBucketCapacity = 0;
	// The size of a slice in local memory: 2^sieveSliceBits positions. 0 selects 18, or less if the local memory is too
	// small.
	uint32_t sieveSliceBits = 0;
	// The sieve processes the primes up to this limit inside each slice, and larger primes through buckets. 0 selects
	// the number of positions in a slice. With a higher limit, the additional primes have at most one hit for each
	// member in a slice. The tests use different limits.
	uint32_t sieveSlicePrimeLimit = 0;
	// The number of rounds for which the sieve fills the far buckets at one time. 0 selects up to 4. With 1, there are
	// no far buckets, and the sieve fills the hits of all primes in each round.
	uint32_t sieveFarRounds = 0;
	// The primes above this limit are the far primes. 0 selects the number of positions in a round.
	uint32_t sieveFarPrimeLimit = 0;
	// The largest number of prime batches for each work-group in a far fill. 0 selects 8.
	uint32_t sieveFarBatches = 0;
	// The number of far hits that each work-group keeps in local memory. 0 selects up to 4096. With 1, the work-group
	// keeps no hits and visits each prime twice.
	uint32_t sieveFarStage = 0;
	// With split fills, the near fill or the far fill first writes its hits to coarse buckets. Each coarse bucket has
	// this many slices (a power of 2, up to 64). The kernel bucket_split then sorts the hits into the slice buckets. 0
	// and 1 select direct fills. autoSettings selects 32 for the far fills on RDNA 4 GPUs.
	uint32_t sieveNearSplit = 0, sieveFarSplit = 0;
	// The big-prime sieve (OpenCLBigPrimeStart, sieve_deep.cl) processes the primes of the table above this limit.
	// 0 disables it. Each of its primes has one entry in a pool of chunks. For each octave of primes, the entries move
	// through a ring of buckets of 2^27 positions. The sieve writes their hits to the slice buckets of the far fill, or
	// of the near fill if there are no far buckets.
	// The passes must be long enough for the rings to fit in the local memory. The pattern can have up to 8 different
	// offsets, which must be less than the smallest prime of this sieve. The distances between the offsets must be less
	// than 512. BucketSieve::setupDeep verifies these limits.
	uint64_t sieveDeepPrimeLimit = 0;
	// The last prime of the big-prime sieve, at most 2^34 - 1. 0 selects the last prime of the table. With
	// configureTable, the host calculates the primes above the uint32 range of the table. The tests can start this
	// calculation at sieveDeepGenerateFrom. If the table has primes above sieveDeepTableLimit (only in tests), they
	// stay in the other parts of the sieve.
	uint64_t sieveDeepTableLimit = 0, sieveDeepGenerateFrom = 0;
	// The hits that each work-group of the big-prime sieve keeps in local memory. 0 selects up to 2048.
	uint32_t sieveDeepStage = 0;
	// The entries in each chunk of the big-prime sieve, a power of 2 from 16 to 2^20. 0 selects 4096.
	uint32_t sieveDeepChunk = 0;
	// The size of the buckets of the big-prime sieve: 2^sieveDeepBucketBits positions. The largest value is 27.
	// 0 selects 27, or less for shorter passes.
	uint32_t sieveDeepBucketBits = 0;
	// Only for tests. A work-group always writes entries to the spill list if their chunk belongs to a different
	// work-group.
	bool sieveDeepSpillTest = false;
	// Only for tests of the dead-word map. A dead word is a group of 32 positions in which no candidate survives the
	// primes up to sieveDeadCut. This is the limit of the slice primes or of the far primes. Word w of the reservation
	// is bit w % 32 of element w / 32, counted from position 0. The fills of the primes above the limit ignore their
	// hits on dead words (bucket_fill_dead). Without a map, this function is disabled.
	std::shared_ptr<const std::vector<uint32_t>> sieveDeadMap;
	uint32_t sieveDeadCut = 0;
	// With OpenCLSieveDeadWords, the near fill and the far fill ignore their hits on dead words. A dead word is a group
	// of 32 positions in which no candidate survives the slice primes. The GPU creates a map of these words for each
	// far pass, or for each round if there are no far buckets (bucket_dead_map). This needs slices of at least 2^10
	// positions. It is disabled by default, because it was not faster on the RX 5700 XT and the RX 9070 XT.
	bool sieveDeadWords = false;
	uint32_t commandWindow = 4; // The largest number of pending commands in each queue, including transfers
	// The size of the work-groups of the Fermat test. With 0, the driver selects it, or it is 64 if there is more than
	// one lane. launch() compares other values with the limits of the kernel and the GPU.
	uint32_t prpLocalSize = 0;
	// The number of candidates for which the buffer of a sieve segment has space. 0 selects a small buffer. If it
	// overflows, the sieve processes the segment again with space for all its positions.
	uint32_t queueCapacity = 0;
	// Only for tests of complete jobs. The receipts then contain the candidates of the sieve.
	bool captureSieve = false;
	// 0 disables this age limit. The miner checks the age between the sieve segments.
	uint64_t reservoirMaxAgeMs = 250;
	uint64_t poolCapacity = 0, poolTargetFill = 0, poolMaxAgeMs = 250;
	// The age limit for the survivor pools from the third member on. In the pattern 0, 2, 6, 8, 12, 18, 20, this is n +
	// 6 and later. With 0, the miner dispatches their candidates as soon as a slot is free. If it is empty,
	// poolMaxAgeMs applies.
	std::optional<uint64_t> poolLateMaxAgeMs;
	// The first position of the reservation. Only the tests change it, for example to check positions that need 64
	// bits.
	uint64_t factorOrigin = 0;
};
uint64_t resolvedPoolCapacity(const PipelineOptions &options);
// Options for tests and benchmarks. If `active` is empty, all numbers are active. The residues of inactive numbers are
// 0. Additional limbs do not change the modulus. With exponentBits = 0, each launch calculates 64 exponent bits.
struct ResidueOptions {
	uint64_t batchSize = 4096;
	uint32_t exponentBits = 0, commandWindow = 4, limbs = 0;
	uint32_t prpLocalSize = 0;
	// 0 uses the rule of the Device (setPRPLanes). 1, 2, 4 or 8 sets the number of lanes for candidates of all sizes.
	uint32_t lanes = 0;
	std::vector<uint8_t> active;
};
struct Potential {
	uint64_t factor;
	uint32_t primeCount;
};
struct Rejection {
	uint64_t factor;
	uint32_t member;
};
struct Receipt {
	uint32_t slot = 0;
	uint64_t batch = 0;
	std::vector<uint64_t> counts, sieveFactors;
	std::vector<Potential> results;
	std::vector<Rejection> rejections;
	Profile profile;
};

struct SieveReceipt {
	uint64_t origin;
	uint32_t span, count;
	std::vector<uint32_t> factors; // Empty if captureSieve is not set
};

// The prime table on the GPU (configureTable and setPrimorial). Each time is from the last call that executed the step.
struct TableReport {
	// uploads counts all uploads of this Device. The other values are for the current table.
	uint64_t uploads = 0, primes = 0, tileBytes = 0;
	uint32_t primorialCount = 0;
	double uploadSeconds = 0, planSeconds = 0, inverseSeconds = 0;
	// The big-prime sieve: the number of its primes, the number of those that the host calculated, the largest prime,
	// and the size of the buffers in bytes. deepSeconds includes the calculation and the upload.
	uint64_t deepPrimes = 0, deepGenerated = 0, deepLargest = 0, deepBytes = 0;
	double deepSeconds = 0;
};

// The program builds of a Device (setProgramCache).
// rejected: cache files that were not usable, because the key was different, the file was damaged, or the driver
// refused it. The miner built each of these programs from the source.
// shared: programs that a different GPU of this process built at the time when this GPU needed them (the same key). The
// miner created them from the binary of that build. Their seconds include the wait.
// ahead: programs for the next sizes of this GPU that the background thread built and saved (setProgramBuildAhead).
// issues: the file and the reason for each rejected file, each failed save, each refused shared binary, and each failed
// build in the background.
struct ProgramReport {
	std::filesystem::path cache; // Empty if there is no cache
	unsigned built = 0, loaded = 0, stored = 0, rejected = 0, shared = 0, ahead = 0;
	double buildSeconds = 0, loadSeconds = 0, storeSeconds = 0, sharedSeconds = 0, aheadSeconds = 0;
	std::vector<std::string> issues;
	std::string text() const;
};

// One OpenCL device that mines with the GPU pipeline. It contains the context, the queues, the programs, the prime
// table in GPU memory, the sieve, the survivor pools and the Fermat tests. The caller always selects the device
// explicitly. The constructor refuses a device that is not a GPU, unless allowCpu is set.
class Device {
	struct Impl;
	std::unique_ptr<Impl> impl_;

public:
	static constexpr unsigned maxBits = 4096;
	static constexpr uint64_t maxBatchSize = UINT32_MAX; // Counters and identities on the GPU have 32 bits
	Device(unsigned platform, unsigned device, bool allowCpu = false);
	~Device();
	Device(const Device &) = delete;
	Device &operator=(const Device &) = delete;
	// The name, the versions of OpenCL and of the driver, the memory, and the waves and lanes if they are not the
	// default.
	std::string description() const;
	const DeviceInfo &info() const; // The entry in the list of devices
	// The limits, the extensions, and the resources of the Fermat kernel. The resources are only available for 37
	// limbs.
	std::string details() const;
	// Sets the minimum number of waves for each SIMD unit in the kernel prime_slice (OpenCLPRPWaves). With 0,
	// autoPrpWaves selects the number, or the kernel uses its own value. Call this function before the first build of a
	// program.
	void setPRPWaves(unsigned waves);
	// Sets the number of lanes for the Fermat test (OpenCLPRPLanes, OpenCLPRPLanesFrom and OpenCLPRPLanesReuse). The
	// miner applies this rule to the size of the candidates in each job.
	// With lanes = 0 (Auto), candidates of `fromBits` bits or more use 2 lanes, and smaller candidates use one lane. If
	// fromBits is 0, laneSwitchBits supplies this limit. With 1, 2, 4 or 8, candidates of `fromBits` bits or more use
	// this number of lanes (0: all sizes). The number doubles while the size of the candidates needs more lanes.
	// `reuse` is the number of big columns that use each fetched digit. Call this function before the first build of a
	// program. Without a call, the test uses one lane.
	void setPRPLanes(unsigned lanes, unsigned fromBits, unsigned reuse = 1);
	unsigned prpLanesFor(size_t bits) const; // The number of lanes for a job of `bits` bits
	// For example "Auto, 1 lane, 2 from 1795 bits, 4 from 3593 bits, 8 from 7189 bits, one lane with 4 waves from 1505
	// bits".
	std::string prpLanesRule() const;
	// Sets the folder for the binaries of the programs. The miner loads a program from its file if the key of the file
	// matches. The key contains the device, the driver, the hash of the kernel source and the build options. If the key
	// does not match, the miner builds the program from the source and saves it. If the folder is empty (the default),
	// the miner always builds from the source.
	void setProgramCache(const std::filesystem::path &folder);
	// Enables builds in the background for other sizes of candidates. They need a program cache. While the miner uses
	// the program for one size, a thread with low priority builds the programs for the next smaller and larger sizes.
	// It saves them, so that they are in the cache when the difficulty changes. A process builds each program only
	// once. A GPU that needs a program during its build waits for it. This is disabled in a new Device, but the setting
	// OpenCLProgramBuildAhead enables it by default.
	void setProgramBuildAhead(bool enabled);
	// Starts these builds for a job of `bits` bits. runPipeline also starts them for each job.
	void buildAhead(size_t bits);
	ProgramReport programReport() const;
	// Returns the exact residue 2^(n-1) mod n of each number. Refuses n <= 1, even numbers, and numbers outside the
	// supported range, because the function must not truncate a number.
	std::vector<mpz_class> residues(const std::vector<mpz_class> &numbers, Profile *profile = nullptr,
	    const ResidueOptions &options = {});
	// Compares residues with the results of GMP. The numbers are 2^b - 1, 2^b - 3 and the first prime above 2^(b - 1),
	// with b = bits. They need only one program, which the miner also uses for its job.
	// With bits = 0 (for tests), b is 32, 33, 1024, 1152, 1184 and 1280. The numbers then also include small primes,
	// composites and Carmichael numbers. This needs six programs.
	void selfTest(unsigned bits = 0);
	// The thread that supplies the jobs and the thread that stops the miner can call this function. It only wakes the
	// thread that mines, and that thread still checks its own condition for a cancellation. The function does not
	// change the state of the GPU.
	void notifyCancellation();
	// The candidates that wait in the survivor pools of the members 1 to members - 1. Any thread can call this
	// function, because it does not use a lock.
	std::vector<uint32_t> survivorPoolCounts(unsigned members) const;
	// Only for tests. Compares the Montgomery squares of the largest operands on `lanes` lanes with GMP. Returns the
	// number of squares.
	unsigned checkArithmeticCarries(unsigned lanes = 1);
	void configurePipeline(const std::vector<uint32_t> &primes, const std::vector<uint32_t> &inverses,
	    const PipelineOptions &options);
	// Uploads the complete prime table (ascending, from 2) for the sieve once. setPrimorial then excludes the first
	// primes of the table, which are the primes of the primorial, and the GPU calculates the inverses of the primorial.
	// When setPrimorial selects a new primorial, the table, the kernels, the queues and the buffers stay. All jobs must
	// use this primorial.
	// If `count` is set, this GPU only uses the first `count` primes of the table, because the table of the host can be
	// larger. The primes of the big-prime sieve above the table come from `sieve`. If `sieve` does not contain them,
	// the host sieves them for this GPU.
	void configureTable(const std::vector<uint32_t> &primes, const PipelineOptions &options, size_t count = SIZE_MAX, const DeepSieve *sieve = nullptr);
	void setPrimorial(uint32_t count);
	TableReport tableReport() const;
	// Only for tests. The inverse for each prime in the tiles, in the order of the table. The primes of the big-prime
	// sieve are not included. The inverse is 0 for the primes of the primorial.
	std::vector<uint32_t> tableInverses();
	// Only for tests. Each prime of the big-prime sieve with its inverse from the GPU, in ascending order. This reads
	// the complete pool.
	std::vector<std::pair<uint64_t, uint64_t>> deepInverses();
	// Only for tests. The content of the GPU buffer with this name, for example bucketDeadMap.
	std::vector<uint32_t> bufferWords(const std::string &name);
	// Only for tests. Runs the same sieve as runPipeline, but without Fermat tests and without receipts for mining.
	void runSieve(const mpz_class &base, const mpz_class &primorial, uint64_t factorCount,
	    const std::vector<uint64_t> &offsets, const std::function<bool()> &cancelled,
	    const std::function<void(const SieveReceipt &)> &consume, Profile *profile = nullptr);
	// Only for tests. Compares bucket_advance (bucket_reduce) with exact remainders at the limits of its calculation
	// paths.
	void checkBucketReduce();
	// Prepares the Device for the next run after a run that failed with any error from runPipeline. The function waits
	// for the GPU. It then replaces the command queues of the Device, of the pipeline streams and of the sieve, with
	// their kernel objects and buffers. It also discards the sieve of the next reservation. The context, the programs,
	// the prime table and the big-prime sieve do not change. Call setPrimorial before the next run.
	void replaceQueues();
	// Supplies the base of the next reservation and its condition for a cancellation (OpenCLReservationOverlap).
	// Returns false if there is no next reservation yet. The pipeline then asks again later.
	using NextReservation = std::function<bool(mpz_class &base, std::function<bool()> &cancelled)>;
	// Mines one reservation of one job. The job does not change, and this call owns all GPU buffers until it returns.
	// It only publishes complete batches, and it checks for a cancellation between the dispatches.
	// With `next`, the sieve continues with the next reservation while the last tests of this reservation run. This
	// requires the same primorial, pattern, number of positions and size of candidates. The next call with the base of
	// that reservation continues its sieve. A call with a different base, discardNext, a cancellation or an error
	// discards it.
	void runPipeline(const mpz_class &base, const mpz_class &primorial, uint64_t factorCount,
	    const std::vector<uint64_t> &offsets, const std::vector<bool> &mandatory,
	    uint32_t minimum, uint32_t target, const std::function<bool()> &cancelled,
	    const std::function<void(const Receipt &)> &consume, Profile *runProfile = nullptr,
	    const NextReservation &next = {});
	void discardNext(); // Discards the sieve of the next reservation
};
}
