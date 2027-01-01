// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

// The implementation of an OpenCL device (Device::Impl). OpenCL.cpp, OpenCLDeepTable.cpp, OpenCLSieve.cpp and
// OpenCLPools.cpp share it. The miner only uses OpenCL.hpp.
#pragma once
#include "OpenCL.hpp"
#include "Checked.hpp"
#include "OpenCLSieveGeometry.hpp"
#include "OpenCLWait.hpp"
#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>
#include <CL/cl_ext.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <functional>
#include <iomanip>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <vector>

namespace OpenCL {
using Clock = std::chrono::steady_clock;
inline double elapsed(Clock::time_point start) {
	return std::chrono::duration<double>(Clock::now() - start).count();
}
inline void check(cl_int status, const char *operation) {
	if (status != CL_SUCCESS)
		throw std::runtime_error(std::string(operation) + " failed (OpenCL " + std::to_string(status) + ")");
}

// The functions of the OpenCL library, which the miner loads at run time.
struct Api {
	void *library = nullptr; // An HMODULE on Windows
#define OPENCL_FUNCTIONS(X) \
	X(clGetPlatformIDs) \
	X(clGetPlatformInfo) \
	X(clGetDeviceIDs) \
	X(clGetDeviceInfo) \
	X(clCreateContext) \
	X(clRetainContext) \
	X(clReleaseContext) \
	X(clCreateCommandQueue) \
	X(clReleaseCommandQueue) \
	X(clCreateProgramWithSource) \
	X(clCreateProgramWithBinary) \
	X(clBuildProgram) \
	X(clGetProgramBuildInfo) \
	X(clGetProgramInfo) \
	X(clReleaseProgram) \
	X(clCreateKernel) \
	X(clReleaseKernel) \
	X(clCreateBuffer) \
	X(clReleaseMemObject) \
	X(clSetKernelArg) \
	X(clEnqueueWriteBuffer) \
	X(clEnqueueNDRangeKernel) \
	X(clEnqueueReadBuffer) \
	X(clGetEventProfilingInfo) \
	X(clGetEventInfo) \
	X(clRetainEvent) \
	X(clReleaseEvent) \
	X(clWaitForEvents) \
	X(clFinish) \
	X(clFlush) \
	X(clSetEventCallback) \
	X(clEnqueueMarkerWithWaitList) \
	X(clEnqueueFillBuffer) \
	X(clEnqueueCopyBuffer) \
	X(clEnqueueMapBuffer) \
	X(clEnqueueUnmapMemObject) \
	X(clGetKernelWorkGroupInfo) \
	X(clGetExtensionFunctionAddressForPlatform)
#define DECLARE(name) decltype(&::name) name = nullptr;
	OPENCL_FUNCTIONS(DECLARE)
#undef DECLARE
	Api();
	~Api() { close(); }
	void *symbol(const char *name);
	void close();
};

// A program: its build options, its key in the cache, its name in messages, and its file. The key consists of the
// device, the driver, the hash of the kernel source and the options. The file is empty without a cache.
struct ProgramIdentity {
	std::string options, key, name;
	std::filesystem::path file;
};
// The programs that the background thread built for a device (setProgramBuildAhead). The thread also holds this object,
// so it can exist longer than the device.
struct AheadLog {
	std::mutex mutex;
	unsigned built = 0;
	double seconds = 0;
	std::vector<std::string> issues;
};

// The first primes of a table, with the same read functions as a vector.
struct PrimeSpan {
	const uint32_t *first = nullptr;
	size_t count = 0;
	const uint32_t *data() const { return first; }
	size_t size() const { return count; }
	bool empty() const { return !count; }
	const uint32_t *begin() const { return first; }
	const uint32_t *end() const { return first + count; }
	uint32_t back() const { return first[count - 1]; }
	uint32_t operator[](size_t i) const { return first[i]; }
};

struct Device::Impl {
	Api api;
	DeviceInfo description;
	cl_device_id device = nullptr;
	cl_context context = nullptr;
	cl_command_queue queue = nullptr;
	// The streams use the context and the programs of the owner (`shared`). Each stream has its own queue, kernel
	// objects, buffers and pending events. Only the thread that executes the job of the owner calls them.
	Impl *shared = nullptr;
	std::vector<std::unique_ptr<Impl>> streams;
	std::unique_ptr<Impl> sieveQueue; // The queue of the sieve
	bool windowed = true; // False if the ring of sieve segments limits the pending commands, and not commandWindow
	struct BucketSieve;
	// The sieve of the next reservation. It starts during the run of the current reservation (NextReservation) and uses
	// the sieve queue and the segment ring of that run.
	std::shared_ptr<BucketSieve> nextSieve;
	// The candidates that wait in the survivor pool of each member. The statistics thread reads them.
	std::array<std::atomic<uint32_t>, 64> poolWaiting{};
	std::shared_ptr<CompletionSignal> wake = std::make_shared<CompletionSignal>();
	std::shared_ptr<CompletionSignal::Ticket> completion;
	std::unique_ptr<CompletionWaiter> completionWaiter;
	bool callbacksUnsupported = false;
	cl_event notifiedEvent = nullptr;
	uint32_t queueId = 0;
	uint64_t nextBatchId = 0; // Counts the batches of first tests. Receipt::batch contains this number
	bool asynchronous = false;
	Impl &allocationOwner() { return shared ? *shared : *this; }
	struct Kernel {
		cl_kernel handle;
		size_t maxGroup, preferred;
		cl_ulong localBytes, privateBytes;
	};
	std::map<std::pair<unsigned, std::string>, Kernel> kernels;
	std::map<unsigned, cl_program> programs;
	// The number of Fips29 digits in the program for each number of limbs, as the current job requires. useBits sets it
	// in the owner. The keys of `kernels` and `programs` consist of the limbs, the digits and the lanes (programKey).
	std::map<unsigned, unsigned> digitsByLimbs;
	unsigned prpWaves = 0; // OpenCLPRPWaves. With 0, autoPrpWaves selects the waves
	// The Fermat test on more than one lane (lanes.cl). lanesByLimbs contains the number of lanes in the program for
	// each number of limbs. If there is no entry, the program uses one lane. setPRPLanes sets the other values, with
	// prpLanes = 0 for Auto. On an AMD GPU, each lane is a work-item. On other devices (PoCL), one work-item emulates
	// all lanes of its number.
	std::map<unsigned, unsigned> lanesByLimbs;
	unsigned prpLanes = 1, prpLanesFrom = 0, prpLanesReuse = 1;
	// The number of lanes for a job of `bits` bits, from the rule of setPRPLanes. It doubles while the candidates need
	// more lanes.
	unsigned lanesFor(size_t bits) const {
		const auto &owner = shared ? *shared : *this;
		unsigned l = owner.prpLanes;
		if (!l)
			l = bits >= (owner.prpLanesFrom ? owner.prpLanesFrom : laneSwitchBits(description, owner.prpWaves)) ? 2 : 1;
		else if (bits < owner.prpLanesFrom)
			l = 1;
		while (l > 1 && l < 8 && !laneDigits(bits, l)) l *= 2;
		// The candidates need more lanes than Auto uses on this GPU family.
		if (!owner.prpLanes && l > laneAutoMax(description)) l = 1;
		return l;
	}
	ProgramReport programLog; // The builds of the owner. `cache` is the folder of setProgramCache
	mutable std::mutex programMutex; // Protects programLog, which programReport reads during mining
	unsigned digits(unsigned limbs) const {
		const auto &owner = shared ? *shared : *this;
		const auto found = owner.digitsByLimbs.find(limbs);
		return found != owner.digitsByLimbs.end() ? found->second : arithmeticDigits(32 * limbs - 4, limbs);
	}
	unsigned lanes(unsigned limbs) const {
		const auto &owner = shared ? *shared : *this;
		const auto found = owner.lanesByLimbs.find(limbs);
		return found != owner.lanesByLimbs.end() ? found->second : 1;
	}
	bool hardwareLanes() const { return description.gpu && description.name.rfind("gfx", 0) == 0; }
	// The work-items for each number.
	unsigned laneItems(unsigned limbs) const { return hardwareLanes() ? lanes(limbs) : 1; }
	// A program is defined by its limbs, its Fips29 digits (0 for the 32-bit code) and its lanes. The number of waves
	// follows from these values (OpenCLPRPWaves, or autoPrpWaves with Auto). Therefore, each key identifies one program
	// of the device. With one lane, the key is limbs | digits << 16.
	struct ProgramChoice {
		unsigned limbs, digits, lanes;
		unsigned key() const { return limbs | digits << 16 | (lanes - 1) << 24; }
	};
	// Selects the program with `limbs` limbs for a job of `bits` bits. `forced` sets the number of lanes (1, 2, 4 or
	// 8). With 0, lanesFor selects it. The digits follow from the bits and the lanes.
	ProgramChoice choose(unsigned limbs, size_t bits, unsigned forced = 0) const {
		const unsigned l = forced ? forced : lanesFor(bits);
		if (l > 1) {
			const unsigned d = laneDigits(bits, l);
			if (!d) throw std::invalid_argument("Candidates of " + std::to_string(bits) + " bits need more than " + std::to_string(l) + " lanes. Set OpenCLPRPLanes = Auto.");
			return {limbs, d, l};
		}
		return {limbs, arithmeticDigits(bits, limbs), 1};
	}
	unsigned programKey(unsigned limbs) const { return ProgramChoice{limbs, digits(limbs), lanes(limbs)}.key(); }
	unsigned radixBits(unsigned limbs) const { return montgomeryBits(limbs, digits(limbs)); }
	void useBits(unsigned limbs, size_t bits, unsigned forced = 0) {
		auto &owner = allocationOwner();
		const auto choice = choose(limbs, bits, forced);
		if (choice.lanes > 1)
			owner.lanesByLimbs[limbs] = choice.lanes;
		else
			owner.lanesByLimbs.erase(limbs);
		if (choice.digits)
			owner.digitsByLimbs[limbs] = choice.digits;
		else
			owner.digitsByLimbs.erase(limbs);
	}
	const Kernel &kernelInfo(unsigned limbs, const std::string &name) const { return kernels.at({programKey(limbs), name}); }
	// For kernels that do not depend on the size of the candidates. Returns the limbs of a program that already exists,
	// for example from the self-test, or 1 if there is none.
	unsigned anyWidth() const {
		const auto &owner = shared ? *shared : *this;
		for (const auto &program : owner.programs)
			if (programKey(program.first & 0xffff) == program.first) return program.first & 0xffff;
		return 1;
	}
	size_t maxLocalDimension = 0;
	uint32_t prpLocalSize = 0;
	uint64_t memoryUsed = 0, memoryPeak = 0, allocations = 0, reportedAllocations = 0, allocationFailures = 0;
	cl_event dependency = nullptr;
	std::string kernelReport;
	std::mutex mutex;
	explicit Impl(Impl &parent, uint32_t id, bool prep = false); // A stream or the sieve queue of the parent
	Impl(unsigned platform, unsigned index, bool allowCpu);
	~Impl();
	// Returns the build options, the key and the file of a program. The number of waves is OpenCLPRPWaves, or the value
	// of autoPrpWaves.
	ProgramIdentity programIdentity(const ProgramChoice &choice) const;
	// Returns the program for a number of limbs. If a different GPU of this process builds the same program (the same
	// key), this function waits and uses the binary of that build. In other cases, it calls ownProgram.
	cl_program buildProgram(unsigned limbs);
	// Loads the program from the cache file, or builds it from the source. `binary` receives the binary of the program.
	// It is empty if the driver returns none, or if there is no cache and no other GPU waits for it.
	cl_program ownProgram(const ProgramIdentity &id, std::vector<unsigned char> &binary);
	// Loads the program from the cache file and builds it for the device. Returns nullptr if there is no file. If the
	// file is not usable or the driver refuses it, the result is also nullptr, and the report counts a rejected file.
	cl_program loadProgram(const ProgramIdentity &id, std::vector<unsigned char> &binary);
	// Builds the program from the source, and saves it if there is a cache.
	cl_program compileProgram(const ProgramIdentity &id, std::vector<unsigned char> &binary);
	// Builds a program from a binary for this device. If the driver refuses it, the result is nullptr, and `issue`
	// contains the reason.
	cl_program programFromBinary(const std::vector<unsigned char> &binary, const std::string &options, std::string &issue);
	// Starts the builds of setProgramBuildAhead for a job of `bits` bits, when the program for this job exists. This
	// adds the programs for the next smaller and the next larger size of candidates to the queue of the background
	// thread. choose() selects these programs, as for a job. The function has no effect if the program is the same as
	// in the last call.
	bool aheadEnabled = false;
	unsigned aheadWidth = 0; // ProgramChoice::key of the last call
	std::shared_ptr<AheadLog> aheadLog = std::make_shared<AheadLog>();
	void buildAhead(size_t bits);
	cl_kernel kernel(unsigned limbs, const std::string &selected);
	// Creates the queues of the pipeline streams and of the sieve (configure and replaceQueues).
	void makeQueues(const PipelineOptions &options, size_t depth);
	struct Buffer {
		Api &api;
		Impl &owner;
		cl_mem mem;
		size_t bytes;
		Buffer(Impl &impl, size_t size, cl_mem_flags flags) :
		    api(impl.api), owner(impl.allocationOwner()), bytes(size) {
			const auto &caps = impl.description;
			std::string limit;
			if (!size)
				limit = "the size must not be 0";
			else if (size > caps.maxAllocation)
				limit = "the largest buffer of this GPU is " + std::to_string(caps.maxAllocation) + " bytes";
			else if (caps.addressBits < 64 && uint64_t(size) > (uint64_t(1) << caps.addressBits) - 1)
				limit = "the GPU has addresses of only " + std::to_string(caps.addressBits) + " bits";
			else if (owner.memoryUsed > caps.globalMemory || size > caps.globalMemory - owner.memoryUsed)
				limit = "the miner already uses " + std::to_string(owner.memoryUsed) + " of the " + std::to_string(caps.globalMemory) + " bytes of GPU memory. Set a lower PrimeTableLimit";
			if (!limit.empty()) {
				++owner.allocationFailures;
				throw std::runtime_error("The miner cannot allocate a GPU buffer of " + std::to_string(size) + " bytes, because " + limit);
			}
			cl_int status = 0;
			mem = api.clCreateBuffer(impl.context, flags, size, nullptr, &status);
			if (status != CL_SUCCESS) {
				++owner.allocationFailures;
				throw std::runtime_error("The driver did not allocate a GPU buffer of " + std::to_string(size) + " bytes (OpenCL " + std::to_string(status) + "). The miner already uses " + std::to_string(owner.memoryUsed) + " bytes");
			}
			owner.memoryUsed += size;
			owner.memoryPeak = std::max(owner.memoryPeak, owner.memoryUsed);
			++owner.allocations;
		}
		~Buffer() {
			api.clReleaseMemObject(mem);
			owner.memoryUsed -= bytes;
		}
		Buffer(const Buffer &) = delete;
		Buffer &operator=(const Buffer &) = delete;
	};
	// A buffer in host memory (CL_MEM_ALLOC_HOST_PTR) that stays mapped on this queue while the object exists. It
	// receives small results. These are the status of each sieve segment, the flags of the big-prime sieve, and the
	// status, summaries, audits and results of the survivor pools.
	// The AMD runtime recognizes a destination in this buffer, and the GPU copies the data. For a read into pageable
	// memory, the CPU copies the data, and this delays the next command of the queue.
	struct MappedHost {
		Impl &queue;
		Buffer buffer;
		unsigned char *data = nullptr;
		MappedHost(Impl &q, size_t bytes) :
		    queue(q), buffer(q, bytes, CL_MEM_READ_WRITE | CL_MEM_ALLOC_HOST_PTR) {
			cl_int status = 0;
			data = static_cast<unsigned char *>(q.api.clEnqueueMapBuffer(q.queue, buffer.mem, CL_TRUE, CL_MAP_READ | CL_MAP_WRITE,
			    0, bytes, 0, nullptr, nullptr, &status));
			check(status, "map host readback buffer");
		}
		~MappedHost() {
			queue.api.clEnqueueUnmapMemObject(queue.queue, buffer.mem, data, 0, nullptr, nullptr);
			queue.api.clFinish(queue.queue);
		}
		MappedHost(const MappedHost &) = delete;
		MappedHost &operator=(const MappedHost &) = delete;
	};
	std::unique_ptr<MappedHost> hostMirror;
	// Returns the mapped buffer of this queue, with a size of at least `bytes`. If the buffer must grow, the function
	// first waits for all reads into the old buffer.
	unsigned char *mappedHost(size_t bytes) {
		if (!hostMirror || hostMirror->buffer.bytes < bytes) {
			drain();
			hostMirror.reset();
			hostMirror = std::make_unique<MappedHost>(*this, bytes);
		}
		return hostMirror->data;
	}
	std::unique_ptr<Buffer> numbersBuffer, constantsBuffer, outputBuffer;
	size_t bufferCapacity = 0;
	PipelineOptions pipeline;
	bool configured = false;
	struct Tile {
		std::unique_ptr<Buffer> primes, inverses, roots;
		cl_uint count;
		uint32_t first = 0, last = 0;
	};
	std::vector<Tile> tiles;
	// The geometry of the buckets, from configure or setPrimorial. The sieve processes the primes up to smallCut inside
	// each slice of 2^sliceBits positions, and the other primes through buckets. It can fill the buckets of the primes
	// above farCut (from farIndex) for several rounds at a time.
	// The sums of the hits are for each member and each slice. They are separate for the floor and the fraction of
	// span/p, for all bucket primes and for the far primes. deepHits contains the hits of the big-prime sieve, which
	// are all fractions.
	// The size of the segment ring depends on the density of the candidates. For an exact product for each pattern,
	// densityPrimes contains the primes of the table up to densityCut. For larger primes, inversePowers contains the
	// sums of 1/p^k for the series of log(1 - m/p).
	// All indices refer to the tiles. The primes of the sieve start at tableFirst. This is the number of primes in the
	// primorial if the GPU has the complete table, and 0 in other cases. The bucket primes start at
	// bucketIndex = tableFirst + smallCount.
	struct BucketPlan {
		static constexpr uint32_t densityCut = 4096;
		uint32_t sliceBits = 0, smallCut = 0, smallCount = 0, smallLast = 0, bucketFirst = 0, farCut = 0, farIndex = 0;
		uint32_t tableFirst = 0, bucketIndex = 0, firstPrime = 0;
		double floorHits = 0, fractionHits = 0, farFloorHits = 0, farFractionHits = 0, deepHits = 0;
		std::vector<uint32_t> densityPrimes;
		std::array<double, 4> inversePowers{};
	} bucketPlan;
	// The complete prime table on the GPU (configureTable). `totals` contains the sums of the plan from the first
	// small, far and density indices of the table to its end. setPrimorial subtracts the primes of the primorial, which
	// it reads from `head`.
	struct DeviceTable {
		static constexpr size_t headSize = 65536; // Larger than each primorial (at most 65535 primes)
		bool active = false;
		BucketPlan totals;
		uint32_t smallIndex = 0, densityIndex = 0;
		std::vector<uint32_t> head;
		mpz_class primorial; // From the last setPrimorial. 0 if there is none
		TableReport report;
	} table;
	// The big-prime sieve (OpenCLBigPrimeStart, OpenCLDeepTable.cpp). Each of its primes has one entry in a pool of
	// chunks. The buffers deepE0, deepE1 and deepE2 contain the entries, and sieve_deep.cl describes their layout.
	// Each octave has a ring of slots in each of two generations. The buffers deepLists0 and deepLists1 contain the
	// lists of chunks, and deepCounts0 and deepCounts1 contain the counts. The rings of a generation are for buckets of
	// 2^bits positions.
	// For each reservation, the sieve moves the entries of the current generation to the other generation, into the
	// slots of their first hits. setPrimorial keeps the entries (retuneDeep), and configure creates them again.
	struct DeepTable {
		struct Octave {
			uint32_t octave = 0; // Primes in (2^octave, 2^(octave + 1))
			uint64_t count = 0, first = 0, last = 0, firstChunk = 0;
			double inverseSum = 0; // The sum of 1/p
			// For each generation: the number of slots, the chunk identities for each slot, and the first word of the
			// lists and of the counts.
			std::array<uint32_t, 2> slots{}, countBase{};
			std::array<uint64_t, 2> listCap{}, listBase{};
		};
		// The offset in the bucket, the member and the high bits of t fill word 0 of an entry.
		static constexpr uint32_t maxBits = 27;
		bool active = false;
		std::vector<Octave> octaves;
		uint32_t chunkBits = 12, chunks = 0, sink = 0, spillCap = 0, gen = 0;
		std::array<uint32_t, 2> bits{}; // The bucket bits of each generation
		std::array<uint64_t, 2> listWords{}, countWords{};
		uint64_t primes = 0, poolChunksUsed = 0;
		// The ring slots for buckets of 2^bits positions. Their number is larger than the distance to the farthest next
		// bucket.
		static uint32_t slotsFor(uint32_t octave, uint32_t bits) {
			return (uint32_t(1) << (octave + 1 > bits ? octave + 1 - bits : 0)) + 2;
		}
		// An upper limit for the entries that have a hit in a bucket of 2^bits positions. It counts the hits of all
		// members separately.
		static double dueBound(const Octave &o, uint32_t bits, uint32_t members) {
			return std::min(double(o.count), members * std::ldexp(o.inverseSum, int(bits)));
		}
		uint64_t listCapFor(const Octave &o, uint32_t bits, uint32_t slots) const {
			const double due = dueBound(o, bits, 8), chunk = std::ldexp(1.0, int(chunkBits));
			const uint64_t parked = (o.count + (uint64_t(slots) << chunkBits) - 1) / (uint64_t(slots) << chunkBits) + 2;
			return std::max<uint64_t>(parked, uint64_t(std::ceil((1.5 * due + 12 * std::sqrt(due) + 64) / chunk)) + 2);
		}
		// The chunks that a launch needs in addition to those of the live entries. These are the chunks of the source
		// slot with the most due entries, and one partial chunk for each slot of both generations.
		uint64_t slackFor(uint32_t bitsA, uint32_t bitsB) const {
			uint64_t most = 0, partial = 0;
			for (const auto &o : octaves) {
				const double due = dueBound(o, std::max(bitsA, bitsB), 8);
				most = std::max<uint64_t>(most, uint64_t(std::ceil((1.15 * due + 12 * std::sqrt(due) + 64) / std::ldexp(1.0, int(chunkBits)))) + 2);
				partial += slotsFor(o.octave, bitsA) + slotsFor(o.octave, bitsB) + 2;
			}
			return most + partial + 64;
		}
		// Calculates the slots, the capacity of the lists and the first words of each octave in generation g, for
		// buckets of 2^b positions.
		void shape(uint32_t g, uint32_t b) {
			listWords[g] = countWords[g] = 0;
			for (auto &o : octaves) {
				o.slots[g] = slotsFor(o.octave, b);
				o.listCap[g] = listCapFor(o, b, o.slots[g]);
				o.listBase[g] = listWords[g];
				o.countBase[g] = uint32_t(countWords[g]);
				listWords[g] += uint64_t(o.slots[g]) * o.listCap[g];
				countWords[g] += o.slots[g];
			}
			bits[g] = b;
		}
	} deep;
	void configureDeep(const uint32_t *primes, const uint32_t *inverses, size_t count, uint64_t generateFrom, uint64_t generateTo, const DeepSieve *sieve,
	    const PipelineOptions &options, BucketPlan &plan, TableReport &report, Profile &setup);
	void retuneDeep(cl_mem words, cl_uint count, const mpz_class &primorial, Profile &setup);
	std::vector<cl_uint> deepCounts(Impl &queue, Profile &p); // The entries in each slot of the current generation
	std::map<std::string, std::unique_ptr<Buffer>> buffers;
	cl_mem buffer(const std::string &name, size_t bytes) {
		auto &b = buffers[name];
		if (!b || b->bytes < bytes) {
			// A pending command keeps the old buffer in GPU memory, but memoryUsed would not include it.
			drain();
			b = std::make_unique<Buffer>(*this, bytes, CL_MEM_READ_WRITE);
		}
		return b->mem;
	}
	struct Pending {
		cl_event event;
		Profile *profile;
		double *stage;
		bool kernel;
	};
	std::vector<Pending> pending;
	unsigned commandWindow = 4;
	bool ready() {
		if (!dependency) return true;
		if (completion && completion->finished.load(std::memory_order_acquire) && completion->status < 0)
			check(completion->status, "Event completion notification");
		// The event can be complete before the waiter thread has processed its task. The thread has space for only one
		// new task. Therefore, the next use of the thread must wait for this notification, also if the windows are very
		// short.
		if (completionWaiter && completion && !completion->finished.load(std::memory_order_acquire)) return false;
		cl_int status = 0;
		check(api.clGetEventInfo(dependency, CL_EVENT_COMMAND_EXECUTION_STATUS, sizeof(status), &status, nullptr), "query independent queue completion");
		if (status < 0) check(status, "independent queue event");
		return status == CL_COMPLETE;
	}
	static void CL_CALLBACK completedEvent(cl_event, cl_int result, void *data) {
		std::unique_ptr<std::shared_ptr<CompletionSignal::Ticket>> ticket(static_cast<std::shared_ptr<CompletionSignal::Ticket> *>(data));
		(*ticket)->complete(result);
	}
	void flush(Profile &p) {
		const auto start = Clock::now();
		if (dependency && dependency != notifiedEvent) {
			completion = wake->ticket();
			if (!callbacksUnsupported) {
				auto *retained = new std::shared_ptr<CompletionSignal::Ticket>(completion);
				const auto status = api.clSetEventCallback(dependency, CL_COMPLETE, &Impl::completedEvent, retained);
				if (status == CL_SUCCESS)
					++p.completionCallbackRegistrations;
				else {
					delete retained;
					if (status != CL_INVALID_OPERATION) {
						completion->complete(status);
						throw std::runtime_error("clSetEventCallback failed (OpenCL " + std::to_string(status) + ")");
					}
					callbacksUnsupported = true;
					++p.unsupportedCallbacks; // A waiter thread replaces the callbacks
				}
			}
			if (callbacksUnsupported) {
				if (!completionWaiter) completionWaiter = std::make_unique<CompletionWaiter>();
				const cl_event event = dependency;
				check(api.clRetainEvent(event), "retain completion-waiter frontier");
				try {
					completionWaiter->submit([this, event] {
						const cl_int result = api.clWaitForEvents(1, &event);
						api.clReleaseEvent(event);
						return result;
					},
					    completion);
				} catch (...) {
					api.clReleaseEvent(event);
					completion->complete(-1);
					throw;
				}
				++p.completionWaiterRegistrations;
				auto &owner = allocationOwner();
				uint64_t workers = owner.completionWaiter ? 1 : 0;
				for (const auto &stream : owner.streams)
					if (stream && stream->completionWaiter) ++workers;
				p.completionWaiterThreads = std::max(p.completionWaiterThreads, workers);
			}
			notifiedEvent = dependency;
		}
		check(api.clFlush(queue), "submit independent queue");
		p.enqueueSeconds += elapsed(start);
	}
	void waitForCompletion(Profile &p, const std::function<bool()> &cancelled, const std::function<bool()> &isReady) {
		const auto start = Clock::now();
		++p.slotWaits;
		while (true) {
			// Read the generation before the events and the conditions, so that no wake is lost.
			const auto generation = wake->generation();
			if (cancelled() || isReady()) break;
			// A completed command or a cancellation by the miner wakes this thread immediately. The time limit is only
			// necessary for conditions of a caller that sends no notification.
			if (wake->wait(generation, std::chrono::milliseconds(5)))
				++p.schedulerWakes;
			else
				++p.schedulerTimeouts;
		}
		p.slotWaitSeconds += elapsed(start);
	}
	// The destructor of Commands calls this function, also if a cancellation or an exception leaves a batch in the
	// queue. It waits for the queue. It does not use the profile pointers of the commands, because the profiles may not
	// exist at this time.
	void discardPending() noexcept {
		if (!pending.empty()) api.clFinish(queue);
		if (completionWaiter) completionWaiter->waitIdle();
		for (const auto &item : pending) api.clReleaseEvent(item.event);
		pending.clear();
		dependency = notifiedEvent = nullptr;
		completion.reset();
	}
	struct Commands {
		Impl &owner;
		explicit Commands(Impl &d) :
		    owner(d) {}
		~Commands() { owner.discardPending(); }
	};
	// Adds the times of one complete command to its profile. The caller releases the event.
	void account(const Pending &item) {
		cl_ulong startTime = 0, endTime = 0;
		check(api.clGetEventProfilingInfo(item.event, CL_PROFILING_COMMAND_START, sizeof(startTime), &startTime, nullptr), "event start");
		check(api.clGetEventProfilingInfo(item.event, CL_PROFILING_COMMAND_END, sizeof(endTime), &endTime, nullptr), "event end");
		// If the end is earlier than the start, the profiling of the driver failed, but not the command. The statistics
		// do not include its time.
		const bool valid = endTime >= startTime;
		const double seconds = valid ? double(endTime - startTime) * 1e-9 : 0.;
		if (!valid && item.profile) ++item.profile->invalidTimestamps;
		if (item.stage) *item.stage += seconds;
		if (item.kernel) {
			++item.profile->dispatches;
			item.profile->kernelSeconds += seconds;
			item.profile->maxKernelSeconds = std::max(item.profile->maxKernelSeconds, seconds);
		}
	}
	// Accounts for the complete commands at the start of this in-order queue and releases them. It does not wait.
	void retireCompleted() {
		size_t done = 0;
		for ( ; done < pending.size() ; ++done) {
			cl_int status = 0;
			check(api.clGetEventInfo(pending[done].event, CL_EVENT_COMMAND_EXECUTION_STATUS, sizeof(status), &status, nullptr), "query queued command");
			if (status < 0) check(status, "queued command");
			if (status != CL_COMPLETE) break;
		}
		if (done == pending.size()) {
			drain();
			return;
		}
		try {
			for (size_t i = 0 ; i < done ; ++i) account(pending[i]);
		} catch (...) {
			discardPending();
			throw;
		}
		for (size_t i = 0 ; i < done ; ++i) api.clReleaseEvent(pending[i].event);
		pending.erase(pending.begin(), pending.begin() + done);
	}
	void drain() {
		if (pending.empty()) return;
		try {
			auto &p = *pending.back().profile;
			const auto start = Clock::now();
			const auto status = api.clWaitForEvents(1, &dependency);
			p.hostWaitSeconds += elapsed(start);
			++p.hostWaits;
			check(status, "wait for bounded command window");
			if (completionWaiter) completionWaiter->waitIdle();
			if (completion && completion->finished.load(std::memory_order_acquire)) {
				++p.completionNotifications;
				if (completion->status < 0) check(completion->status, "Event callback status");
			}
			for (const auto &item : pending) account(item);
			for (const auto &item : pending) api.clReleaseEvent(item.event);
			pending.clear();
			dependency = notifiedEvent = nullptr;
			completion.reset();
		} catch (...) {
			discardPending();
			throw;
		}
	}
	void queued(cl_event event, Profile &p, double *stage, bool isKernel, Clock::time_point start) {
		// Keep each event until its command is complete, because its times are necessary. This also applies after an
		// error.
		try {
			pending.push_back({event, &p, stage, isKernel});
		} catch (...) {
			api.clFinish(queue);
			api.clReleaseEvent(event);
			throw;
		}

		dependency = event;
		p.enqueueSeconds += elapsed(start);
		if (windowed) p.maxInFlight = std::max(p.maxInFlight, uint64_t(pending.size()));
		if (!asynchronous && pending.size() >= commandWindow) drain();
	}
	void write(cl_mem mem, size_t bytes, const void *data, Profile &p, size_t offset = 0) {
		cl_event event = nullptr;
		const auto start = Clock::now();
		check(api.clEnqueueWriteBuffer(queue, mem, CL_FALSE, offset, bytes, data, dependency ? 1 : 0,
		          dependency ? &dependency : nullptr, &event),
		    "upload pipeline data");
		queued(event, p, &p.uploadSeconds, false, start);
		drain(); // The caller can then change its host memory immediately
	}
	void zero(cl_mem mem, size_t bytes, Profile &p, cl_uint value = 0, size_t offset = 0, double *stage = nullptr) {
		cl_event event = nullptr;
		const auto start = Clock::now();
		check(api.clEnqueueFillBuffer(queue, mem, &value, sizeof(value), offset, bytes,
		          dependency ? 1 : 0, dependency ? &dependency : nullptr, &event),
		    "reset bounded buffer");
		queued(event, p, stage, false, start);
	}
	void copy(cl_mem from, cl_mem to, size_t bytes, Profile &p) {
		cl_event event = nullptr;
		const auto start = Clock::now();
		check(api.clEnqueueCopyBuffer(queue, from, to, 0, 0, bytes, dependency ? 1 : 0, dependency ? &dependency : nullptr, &event), "copy buffer");
		queued(event, p, nullptr, false, start);
	}
	// Returns an event that the caller must release. The event stays valid for other queues when this queue releases
	// its own reference.
	cl_event fence(Profile &p, const std::vector<cl_event> &waits = {}) {
		cl_event event = nullptr;
		const auto start = Clock::now();
		check(api.clEnqueueMarkerWithWaitList(queue, checkedUint(waits.size(), "fence waits"), waits.empty() ? nullptr : waits.data(), &event), "enqueue dependency fence");
		try {
			check(api.clRetainEvent(event), "retain dependency fence");
		} catch (...) {
			api.clFinish(queue);
			api.clReleaseEvent(event);
			throw;
		}
		try {
			queued(event, p, nullptr, false, start);
		} catch (...) {
			api.clReleaseEvent(event);
			throw;
		}
		return event;
	}
	void readAsync(cl_mem mem, size_t bytes, void *data, Profile &p, size_t offset = 0) {
		cl_event event = nullptr;
		const auto start = Clock::now();
		check(api.clEnqueueReadBuffer(queue, mem, CL_FALSE, offset, bytes, data,
		          dependency ? 1 : 0, dependency ? &dependency : nullptr, &event),
		    "enqueue slot readback");
		queued(event, p, &p.downloadSeconds, false, start);
	}
	void read(cl_mem mem, size_t bytes, void *data, Profile &p, size_t offset = 0) {
		cl_event event = nullptr;
		const auto start = Clock::now();
		check(api.clEnqueueReadBuffer(queue, mem, CL_FALSE, offset, bytes, data,
		          dependency ? 1 : 0, dependency ? &dependency : nullptr, &event),
		    "read bounded receipt");
		queued(event, p, &p.downloadSeconds, false, start);
		drain();
	}
	template <class... Args>
	void launch(unsigned limbs, const std::string &name, size_t count,
	    Profile &p, double &stage, const Args &...args) {
		auto k = kernel(limbs, name);
		cl_uint index = 0;
		(check(api.clSetKernelArg(k, index++, sizeof(args), &args), "bind pipeline kernel"), ...);
		const bool prp = name == "prime_slice";
		const auto &limits = kernelInfo(limbs, name);
		size_t local = prp ? prpLocalSize : 0;
		// With more than one lane, each number needs `items` work-items, which must be in the same work-group.
		const unsigned items = prp || name == "square_carry_probe" ? laneItems(limbs) : 1;
		if (items > 1 && !local) local = 64;
		if (local && (local > limits.maxGroup || local > description.maxWorkGroup || local > maxLocalDimension))
			throw std::invalid_argument("OpenCLPRPLocalSize = " + std::to_string(local) + " is too large for this GPU with candidates of " + std::to_string(limbs) + " limbs. Set OpenCLPRPLocalSize = Auto.");
		if (local % items)
			throw std::invalid_argument("OpenCLPRPLocalSize = " + std::to_string(local) + " must be a multiple of the number of lanes (" + std::to_string(items) + ").");
		const uint64_t workItems = checkedMultiply(uint64_t(count), uint64_t(items), "PRP lanes");
		const size_t global = checkedSize(local ? checkedRoundUp(workItems, local, "PRP global") : workItems, "global work size");
		if (description.addressBits < 64 && global > ((uint64_t(1) << description.addressBits) - 1))
			throw std::invalid_argument("A launch of " + std::to_string(global) + " work-items is too large for a GPU with addresses of " + std::to_string(description.addressBits) + " bits");
		cl_event event = nullptr;
		const auto start = Clock::now();
		check(api.clEnqueueNDRangeKernel(queue, k, 1, nullptr, &global, local ? &local : nullptr,
		          dependency ? 1 : 0, dependency ? &dependency : nullptr, &event),
		    "launch pipeline kernel");
		queued(event, p, &stage, true, start);
		if (prp) {
			p.configuredQueues = allocationOwner().streams.size() + 1;
			if (p.usedArithmeticQueues.empty()) p.usedArithmeticQueues.push_back(queueId);
			++p.prpDispatches;
			p.prpLocalSize = local;
			p.prpRequestedLocalSize = prpLocalSize;
			p.prpPaddedWorkItems += global - workItems;
			p.minPrpCount = p.minPrpCount ? std::min(p.minPrpCount, uint64_t(count)) : count;
			p.maxPrpCount = std::max(p.maxPrpCount, uint64_t(count));
			p.minPrpGlobal = p.minPrpGlobal ? std::min(p.minPrpGlobal, uint64_t(global)) : global;
			p.maxPrpGlobal = std::max(p.maxPrpGlobal, uint64_t(global));
			p.prpKernelLimbs = limbs;
			p.prpRadixBits = radixBits(limbs);
			p.prpLanes = lanes(limbs);
			p.prpKernelName = name;
			p.prpKernelMaxGroup = limits.maxGroup;
			p.prpPreferredMultiple = limits.preferred;
			p.prpLocalBytes = limits.localBytes;
			p.prpPrivateBytes = limits.privateBytes;
		}
	}
	struct LocalBytes {
		size_t bytes;
	};
	template <class Arg>
	void bind(cl_kernel k, cl_uint index, const Arg &arg) {
		if constexpr (std::is_same_v<Arg, LocalBytes>)
			check(api.clSetKernelArg(k, index, arg.bytes, nullptr), "bind local memory");
		else
			check(api.clSetKernelArg(k, index, sizeof(arg), &arg), "bind pipeline kernel");
	}
	// Launches a kernel with a specified number of work-groups. This is for kernels whose local memory has a different
	// size in each launch.
	template <class... Args>
	void launchGroups(unsigned limbs, const std::string &name, size_t groups, size_t local,
	    Profile &p, double &stage, const Args &...args) {
		auto k = kernel(limbs, name);
		cl_uint index = 0;
		(bind(k, index++, args), ...);
		const size_t global = checkedSize(checkedMultiply(groups, local, "work-groups"), "global work size");
		cl_event event = nullptr;
		const auto start = Clock::now();
		check(api.clEnqueueNDRangeKernel(queue, k, 1, nullptr, &global, &local,
		          dependency ? 1 : 0, dependency ? &dependency : nullptr, &event),
		    "launch work-group kernel");
		queued(event, p, &stage, true, start);
	}
	// Returns the size of the work-groups for a kernel: `preferred`, or less if the device or the kernel does not
	// permit it.
	size_t groupSize(unsigned limbs, const std::string &name, size_t preferred) {
		kernel(limbs, name);
		const auto &limits = kernelInfo(limbs, name);
		return std::max<size_t>(1, std::min({preferred, limits.maxGroup, description.maxWorkGroup, maxLocalDimension}));
	}
	void run(const std::vector<mpz_class> &numbers, const std::vector<size_t> &indices,
	    unsigned limbs, std::vector<mpz_class> &result, Profile *profile, const ResidueOptions &options) {
		// Limits the size of the buffers and of the launches, also if the caller supplies many numbers.
		const size_t batchLimit = options.batchSize;
		const unsigned sliceBits = options.exponentBits ? options.exponentBits : 64;
		commandWindow = options.commandWindow;
		prpLocalSize = options.prpLocalSize;
		Profile ignored;
		Profile &p = profile ? *profile : ignored;
		Commands commands(*this);
		const auto allocationsBefore = allocations;
		for (size_t start = 0 ; start < indices.size() ; start += batchLimit) {
			cl_uint count = static_cast<cl_uint>(std::min(batchLimit, indices.size() - start));
			const size_t words = checkedBytes(count, limbs, "residue words"), bytes = checkedBytes(words, sizeof(cl_uint), "residue bytes");
			const auto packStart = Clock::now();
			std::vector<cl_uint> input(words), ones(words), output(words), packed(limbs);
			mpz_class one;
			// The size of the largest candidate in bits. The exponent bits above it are 0.
			unsigned bits = 1;
			for (size_t i = 0 ; i < count ; ++i) {
				const auto &n = numbers[indices[start + i]];
				bits = std::max(bits, unsigned(mpz_sizeinbase(n.get_mpz_t(), 2)));
				std::fill(packed.begin(), packed.end(), 0);
				mpz_export(packed.data(), nullptr, -1, sizeof(cl_uint), 0, 0, n.get_mpz_t());
				for (unsigned j = 0 ; j < limbs ; ++j) input[size_t(j) * count + i] = packed[j];
				mpz_set_ui(one.get_mpz_t(), 1);
				mpz_mul_2exp(one.get_mpz_t(), one.get_mpz_t(), radixBits(limbs));
				mpz_mod(one.get_mpz_t(), one.get_mpz_t(), n.get_mpz_t());
				std::fill(packed.begin(), packed.end(), 0);
				mpz_export(packed.data(), nullptr, -1, sizeof(cl_uint), 0, 0, one.get_mpz_t());
				for (unsigned j = 0 ; j < limbs ; ++j) ones[size_t(j) * count + i] = packed[j];
			}
			if (profile) profile->packSeconds += elapsed(packStart);
			if (bytes > bufferCapacity) {
				auto ns = std::make_unique<Buffer>(*this, bytes, CL_MEM_READ_ONLY);
				auto rs = std::make_unique<Buffer>(*this, bytes, CL_MEM_READ_ONLY);
				auto out = std::make_unique<Buffer>(*this, bytes, CL_MEM_READ_WRITE);
				numbersBuffer = std::move(ns);
				constantsBuffer = std::move(rs);
				outputBuffer = std::move(out);
				bufferCapacity = bytes;
			}
			auto &ns = *numbersBuffer;
			auto &rs = *constantsBuffer;
			auto &out = *outputBuffer;
			write(ns.mem, bytes, input.data(), p);
			write(rs.mem, bytes, ones.data(), p);
			std::vector<cl_uint> mask(count, 1);
			if (!options.active.empty())
				for (size_t i = 0 ; i < count ; ++i) mask[i] = options.active[indices[start + i]] != 0;
			cl_mem active = nullptr;
			active = buffer("oracleAlive", checkedBytes(count, 4, "active buffer"));
			write(active, checkedBytes(count, 4, "active buffer"), mask.data(), p);
			write(out.mem, bytes, ones.data(), p);
			for (cl_int top = int(bits) - 1 ; top >= 0 ; ) {
				const cl_int bottom = std::max(0, top - int(sliceBits) + 1);
				launch(limbs, "prime_slice", count, p, p.primeSeconds, ns.mem, out.mem, active, count, top, bottom);
				top = bottom - 1;
			}
			if (options.active.empty())
				launch(limbs, "exact_finish", count, p, p.primeSeconds, ns.mem, out.mem, count);
			else
				launch(limbs, "exact_finish_masked", count, p, p.primeSeconds, ns.mem, out.mem, count, active);
			read(out.mem, bytes, output.data(), p);
			++p.batches;
			p.candidates += count;
			p.maxBatch = std::max(p.maxBatch, uint64_t(count));
			p.bufferBytes = memoryUsed;
			p.peakBufferBytes = memoryPeak;
			for (size_t i = 0 ; i < count ; ++i) {
				for (unsigned j = 0 ; j < limbs ; ++j) packed[j] = output[size_t(j) * count + i];
				if (mask[i]) mpz_import(result[indices[start + i]].get_mpz_t(), limbs, -1, sizeof(cl_uint), 0, 0, packed.data());
			}
		}
		p.bufferAllocations += allocations - allocationsBefore;
	}
	struct SieveSegment {
		uint64_t origin;
		uint32_t span, count;
		cl_mem factors;
	};
	void runPooled(const mpz_class &base, const mpz_class &primorial, uint64_t factorCount,
	    const std::vector<uint64_t> &offsets, const std::vector<bool> &mandatory,
	    uint32_t minimum, uint32_t target, const std::function<bool()> &cancelled,
	    const std::function<void(const Receipt &)> &consume, Profile *runProfile,
	    unsigned limbs, unsigned jobBits, const NextReservation &next);
	// Without inverses, `primes` is a complete table that starts at 2 (configureTable).
	void configure(const PrimeSpan &primes, const std::vector<uint32_t> *inverses, const PipelineOptions &options, const DeepSieve *sieve = nullptr);
	BucketPlan bucketGeometry(const PipelineOptions &options) const;
	// These two functions add the primes with the indices [first, last) to the sums of the plan. addHits adds the
	// bucket hits for each slice of `span` positions and, from the index farFrom, also the far hits. addInversePowers
	// adds 1/p^k for the density of the candidates.
	static void addHits(BucketPlan &plan, const uint32_t *primes, size_t first, size_t last, size_t farFrom, uint64_t span) {
		for (size_t i = first ; i < last ; ++i) {
			const double whole = double(span / primes[i]), fraction = double(span % primes[i]) / primes[i];
			plan.floorHits += whole;
			plan.fractionHits += fraction;
			if (i >= farFrom) {
				plan.farFloorHits += whole;
				plan.farFractionHits += fraction;
			}
		}
	}
	static void addInversePowers(BucketPlan &plan, const uint32_t *primes, size_t first, size_t last) {
		for (size_t i = first ; i < last ; ++i) {
			const double inverse = 1.0 / primes[i];
			double power = inverse;
			for (auto &sum : plan.inversePowers) {
				sum += power;
				power *= inverse;
			}
		}
	}
};
}
