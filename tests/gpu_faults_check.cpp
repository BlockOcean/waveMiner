// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

// Tests what the miner does when one of two GPUs fails while both GPUs mine, and when both GPUs fail. The test
// replaces some OpenCL functions when the loader in OpenCL.cpp searches for them. Except where a case selects both
// GPUs, the faults occur on device 1 of platform 0. The test needs two PoCL devices (POCL_DEVICES="cpu cpu").
// The faults are too many data errors, an allocation failure at the start, and kernel launch errors during runs.
// After a launch error, only the failed GPU restarts. It restarts up to OpenCLGPURestartLimit times in 60 minutes,
// and it stops at the first error if this limit is 0.
// If one GPU stops, the other GPU continues to mine, and GMP confirms its results. If no GPU is left, the miner
// stops. The miner itself has no code that causes faults.
#include <dlfcn.h>
#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>
#include <atomic>
#include <cstring>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace Fault {
static decltype(&::clCreateKernel) kernelReal = nullptr;
static decltype(&::clReleaseKernel) releaseKernelReal = nullptr;
static decltype(&::clSetKernelArg) argReal = nullptr;
static decltype(&::clEnqueueNDRangeKernel) launchReal = nullptr;
static decltype(&::clCreateBuffer) bufferReal = nullptr;
static decltype(&::clCreateCommandQueue) queueReal = nullptr;
static decltype(&::clEnqueueWriteBuffer) writeReal = nullptr;
static decltype(&::clGetCommandQueueInfo) queueInfo = nullptr;
static decltype(&::clGetContextInfo) contextInfo = nullptr;
static decltype(&::clGetPlatformIDs) platformIDs = nullptr;
static decltype(&::clGetDeviceIDs) deviceIDs = nullptr;
static std::mutex mutex; // Protects the maps and the counters below, because both GPUs launch kernels at the same time
static std::map<cl_kernel, std::string> names;
static std::map<cl_kernel, std::map<cl_uint, std::vector<unsigned char>>> args;
// DataError: status[3] of pool_evaluate becomes 4 at member 0, before the run publishes results. This flag means that
// the source of a record is not in the list of its slot.
// Launch: the launch fails with CL_OUT_OF_RESOURCES.
// RunLaunch: a launch of pool_construct fails. This kernel only runs during mining, and not during the setup of a
// restart.
// Allocation: the creation of each buffer on the GPU fails.
enum class Kind { None,
	DataError,
	Launch,
	RunLaunch,
	Allocation };
static std::atomic<Kind> armed{Kind::None};
static std::atomic<bool> everyDevice{false}; // If false, only device 1 has faults
// The number of faults that remain, of faults that occurred, and of allocations that the test refused
static std::atomic<unsigned> pending{0}, injected{0}, allocations{0};
static std::atomic<unsigned> queues{0}; // The number of command queues created on device 1
static void arm(Kind kind, unsigned runs = 1, bool all = false) {
	everyDevice = all;
	injected = 0;
	pending = runs;
	armed = kind;
}
static cl_device_id deviceOne() {
	static cl_device_id one = nullptr;
	std::lock_guard<std::mutex> lock(mutex);
	if (!one) {
		cl_platform_id platform = nullptr;
		cl_device_id ids[2] = {};
		cl_uint count = 0;
		if (platformIDs(1, &platform, nullptr) == CL_SUCCESS && deviceIDs(platform, CL_DEVICE_TYPE_ALL, 2, ids, &count) == CL_SUCCESS && count == 2)
			one = ids[1];
	}
	return one;
}
static bool targeted(cl_device_id device) {
	return everyDevice || device == deviceOne();
}
static bool targetedQueue(cl_command_queue q) {
	cl_device_id device = nullptr;
	return queueInfo(q, CL_QUEUE_DEVICE, sizeof(device), &device, nullptr) == CL_SUCCESS && targeted(device);
}
// Returns true if a fault of this kind remains, and counts it as injected.
static bool take(Kind kind) {
	std::lock_guard<std::mutex> lock(mutex);
	if (armed != kind || !pending) return false;
	if (!--pending) armed = Kind::None;
	++injected;
	return true;
}
static cl_kernel CL_API_CALL kernel(cl_program p, const char *name, cl_int *err) {
	auto k = kernelReal(p, name, err);
	if (k) {
		std::lock_guard<std::mutex> lock(mutex);
		names[k] = name;
	}
	return k;
}
static cl_int CL_API_CALL releaseKernel(cl_kernel k) {
	{
		std::lock_guard<std::mutex> lock(mutex);
		names.erase(k);
		args.erase(k);
	}
	return releaseKernelReal(k);
}
static cl_int CL_API_CALL arg(cl_kernel k, cl_uint i, size_t bytes, const void *value) {
	{
		std::lock_guard<std::mutex> lock(mutex);
		auto &stored = args[k][i];
		if (value)
			stored.assign(static_cast<const unsigned char *>(value), static_cast<const unsigned char *>(value) + bytes);
		else
			stored.clear();
	}
	return argReal(k, i, bytes, value);
}
template <class T>
static T argument(cl_kernel k, cl_uint index) {
	std::lock_guard<std::mutex> lock(mutex);
	T value{};
	const auto &bytes = args[k][index];
	std::memcpy(&value, bytes.data(), std::min(bytes.size(), sizeof(T)));
	return value;
}
static cl_int CL_API_CALL launch(cl_command_queue q, cl_kernel k, cl_uint n, const size_t *off, const size_t *global,
    const size_t *local, cl_uint count, const cl_event *waits, cl_event *out) {
	const Kind kind = armed;
	if (kind == Kind::Launch && targetedQueue(q) && take(Kind::Launch))
		return CL_OUT_OF_RESOURCES;
	std::string name;
	if (kind == Kind::DataError || kind == Kind::RunLaunch) {
		std::lock_guard<std::mutex> lock(mutex);
		name = names[k];
	}
	if (kind == Kind::RunLaunch && name == "pool_construct" && targetedQueue(q) && take(Kind::RunLaunch))
		return CL_OUT_OF_RESOURCES;
	const bool evaluate = kind == Kind::DataError && name == "pool_evaluate" && argument<cl_uint>(k, 6) == 0 && targetedQueue(q);
	const auto result = launchReal(q, k, n, off, global, local, count, waits, out);
	if (result == CL_SUCCESS && evaluate && take(Kind::DataError)) {
		const cl_uint flags = 4;
		if (writeReal(q, argument<cl_mem>(k, 14), CL_TRUE, 12, sizeof(flags), &flags, 0, nullptr, nullptr) != CL_SUCCESS)
			throw std::runtime_error("fault injection transfer failed");
	}
	return result;
}
static cl_mem CL_API_CALL buffer(cl_context context, cl_mem_flags flags, size_t size, void *host, cl_int *err) {
	if (armed == Kind::Allocation) {
		cl_device_id device = nullptr;
		if (contextInfo(context, CL_CONTEXT_DEVICES, sizeof(device), &device, nullptr) == CL_SUCCESS && targeted(device)) {
			++allocations;
			if (err) *err = CL_MEM_OBJECT_ALLOCATION_FAILURE;
			return nullptr;
		}
	}
	return bufferReal(context, flags, size, host, err);
}
static cl_command_queue CL_API_CALL queue(cl_context context, cl_device_id device, cl_command_queue_properties properties, cl_int *err) {
	if (device == deviceOne()) ++queues;
	return queueReal(context, device, properties, err);
}
} // namespace Fault

static void *faultDlsym(void *library, const char *name);
#define dlsym faultDlsym
#include "../src/OpenCL.cpp" // Its library loader uses the replaced dlsym
#undef dlsym
#include "Core.hpp"
#include "pipeline_fixture.hpp"

static void *faultDlsym(void *library, const char *name) {
	void *symbol = ::dlsym(library, name);
	if (!Fault::queueInfo) {
		Fault::queueInfo = reinterpret_cast<decltype(Fault::queueInfo)>(::dlsym(library, "clGetCommandQueueInfo"));
		Fault::contextInfo = reinterpret_cast<decltype(Fault::contextInfo)>(::dlsym(library, "clGetContextInfo"));
		Fault::platformIDs = reinterpret_cast<decltype(Fault::platformIDs)>(::dlsym(library, "clGetPlatformIDs"));
		Fault::deviceIDs = reinterpret_cast<decltype(Fault::deviceIDs)>(::dlsym(library, "clGetDeviceIDs"));
		Fault::writeReal = reinterpret_cast<decltype(Fault::writeReal)>(::dlsym(library, "clEnqueueWriteBuffer"));
	}
#define INTERCEPT(apiName, realName, replacement) \
	if (!std::strcmp(name, #apiName)) { \
		Fault::realName = reinterpret_cast<decltype(Fault::realName)>(symbol); \
		return reinterpret_cast<void *>(&Fault::replacement); \
	}
	INTERCEPT(clCreateKernel, kernelReal, kernel)
	INTERCEPT(clReleaseKernel, releaseKernelReal, releaseKernel)
	INTERCEPT(clSetKernelArg, argReal, arg)
	INTERCEPT(clEnqueueNDRangeKernel, launchReal, launch)
	INTERCEPT(clCreateBuffer, bufferReal, buffer)
	INTERCEPT(clCreateCommandQueue, queueReal, queue)
#undef INTERCEPT
	return symbol;
}

static void contains(const std::string &text, const std::vector<std::string> &parts) {
	for (const auto &part : parts)
		require(text.find(part) != std::string::npos, "Message lacks \"" + part + "\": " + text);
}

// The settings of the miner in data_error_check.cpp, for two GPUs. With one queue, a fault in the first dispatch of
// member 0 discards the run before it publishes results. With two primorial offsets, each job has two reservations.
static Core::Configuration twoGPUs() {
	Core::Configuration c;
	c.openCL = true;
	c.openCLAllowCpuForTesting = true;
	c.openCLBatchSize = 13;
	c.openCLPipelineDepth = 1;
	c.openCLPoolCapacity = 52;
	c.openCLPoolTargetFill = 13;
	c.openCLSegmentBits = 5;
	c.threads = 4; // Two sieve workers need at least three threads
	c.sieveWorkers = 2;
	c.primeTableLimit = 5000;
	c.sieveBits = 10;
	c.sieveIterations = 64;
	c.pattern = {0, 2, 4, 2, 4, 6, 2};
	c.patternMin = std::vector<bool>(7, true);
	c.primeCountTarget = 7;
	c.primeCountMin = 1;
	c.primorialOffsets = {380284918609481ULL, 437163765888581ULL};
	c.initialBits = 256;
	c.initialTargetBits = 160;
	c.openCLReservationOverlap = false; // Only one case enables it
	const auto one = c;
	for (uint16_t device = 0 ; device < 2 ; ++device) {
		c.gpus.push_back(one);
		c.gpus.back().openCLDevice = device;
	}
	return c;
}
static constexpr uint64_t reservation = (uint64_t(1) << 10) * 64; // In positions
static void initialize(Core::Instance &miner, const Core::Configuration &c) {
	miner.init(c);
	if (!miner.inited()) {
		std::string errors;
		for (const auto &message : miner.initMessages())
			errors += message;
		throw std::runtime_error("Miner initialization failed: " + errors);
	}
}
// Adds the jobs `first` to `first + count - 1` and starts the threads. The first job removes the previous jobs.
static void mine(Core::Instance &miner, uint32_t first, uint32_t count) {
	for (uint32_t i = 0 ; i < count ; ++i)
		miner.addJob({i == 0, first + i, (mpz_class(1) << 255) + 12345 + uint64_t(1000003) * (first + i)});
	miner.startThreads();
}
struct Stopping {
	Core::Instance &miner;
	~Stopping() { miner.stop(false); }
};
static uint64_t positions(Core::Instance &miner) {
	const auto counters = miner.benchmarkCounters();
	return counters.second.value_or(0);
}
static void await(Core::Instance &miner, const std::function<bool()> &done, const std::string &what) {
	const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(300);
	while (!done()) {
		if (std::chrono::steady_clock::now() >= deadline) {
			std::string state("positions " + std::to_string(positions(miner)) + ", faults made " + std::to_string(Fault::injected) + ", left " + std::to_string(Fault::pending));
			for (size_t gpu = 0 ; gpu < 2 ; ++gpu)
				state += "; GPU " + std::to_string(gpu) + " positions " + std::to_string(miner.gpuCounters(gpu).second) + (miner.gpuStopped(gpu) ? " stopped: " + *miner.gpuStopped(gpu) : "");
			throw std::runtime_error("Timed out waiting for " + what + " (" + state + "; failure: " + miner.failure() + ")");
		}
		std::this_thread::sleep_for(std::chrono::milliseconds(2));
	}
}
// Verifies with GMP that each result is a tuple with the reported length, and returns the number of results. If
// gpuZero is true, each result must also come from GPU 0.
static size_t confirmed(Core::Instance &miner, const Core::Configuration &c, bool gpuZero = true) {
	const auto results = miner.getResults();
	for (const auto &result : results) {
		uint32_t length = 0;
		mpz_class n = result.result;
		for (size_t m = 0 ; m < c.pattern.size() ; ++m) {
			n += wide(c.pattern[m]);
			if (prime(n)) ++length;
			else break;
		}
		require(length == result.primeCount && (result.threadId == 0 || !gpuZero), "A result GMP does not confirm, or not from GPU 0");
	}
	return results.size();
}
static std::string messages(const std::vector<Core::GPURecovery> &recoveries) {
	std::string text;
	for (const auto &r : recoveries) text += r.message + "\n";
	return text;
}

int main(int argc, char **argv) {
	try {
		require(argc == 1, "Usage: gpu-faults-check (with two OpenCL devices on platform 0)");
		// The library stays loaded for the whole test, so that the addresses of its functions stay valid.
		require(::dlopen("libOpenCL.so.1", RTLD_NOW | RTLD_LOCAL), "OpenCL loader missing");
		const auto devices = OpenCL::devices();
		if (devices.size() < 2 || devices[0].platform != 0 || devices[1].platform != 0) {
			std::cout << "SKIP: needs two OpenCL devices on platform 0 (POCL_DEVICES=\"cpu cpu\")\n";
			return 77;
		}
		const auto c = twoGPUs();
		using Fault::Kind;
		// GPU 1 has more data errors than the limit permits. It recovers from three errors and stops at the fourth
		// error. GPU 0 continues to mine.
		{
			Fault::arm(Kind::DataError, Core::Instance::gpuDataErrorLimit + 1);
			Core::Instance m;
			Stopping stopping{m};
			initialize(m, c);
			mine(m, 1, 10);
			await(m, [&] { return m.gpuStopped(1) && positions(m) == 16 * reservation; }, "GPU 0 to mine on after GPU 1 stopped");
			const auto recoveries = messages(m.takeGPURecoveries());
			require(m.failure().empty() && !m.gpuStopped(0), "The miner or GPU 0 stopped: " + m.failure());
			require(m.gpuCounters(1).second == 0 && m.gpuCounters(0).second == 16 * reservation, "GPU 0 did not mine the other reservations");
			contains(recoveries, {"GPU 1: GPU data error 1. The miner discarded this run and continues. Data errors of this GPU in the last 10 min: 1. The miner stops the GPU after 4. Cause: survivor pool invalid stage status",
			    "GPU 1: GPU data error 3. The miner discarded this run and continues. Data errors of this GPU in the last 10 min: 3",
			    "GPU 1 stopped: 4 GPU data errors in 10 min, but the limit is 3. The last error was: survivor pool invalid stage status",
			    ". 1 GPU continues to mine\n"});
			contains(*m.gpuStopped(1), {"4 GPU data errors in 10 min"});
			const auto found = confirmed(m, c);
			std::cout << "PASS data errors on GPU 1: it stopped, GPU 0 mined 16 reservations (" << found << " results GMP confirms)\n" << recoveries;
		}
		// The allocations of GPU 1 fail at the start. GPU 1 is stopped from the start, and it stays stopped after a
		// retune.
		{
			Fault::arm(Kind::Allocation);
			Core::Instance m;
			Stopping stopping{m};
			initialize(m, c);
			require(m.gpuStopped(1) && !m.gpuStopped(0), "GPU 1 did not stop at the start");
			const auto recoveries = messages(m.takeGPURecoveries());
			contains(recoveries, {"GPU 1 stopped: OpenCL initialization failed: ", ". 1 GPU continues to mine\n"});
			contains(m.paramsStr(), {"\tGPU 1: stopped (OpenCL initialization failed: "});
			mine(m, 20, 2);
			await(m, [&] { return positions(m) == 4 * reservation; }, "GPU 0 to mine both jobs");
			m.stop(true);
			const unsigned tried = Fault::allocations;
			initialize(m, c);
			require(m.gpuStopped(1) && Fault::allocations == tried && m.initTimes().openCLReused, "A retune started the stopped GPU again or did not keep GPU 0");
			mine(m, 30, 1);
			await(m, [&] { return positions(m) == 6 * reservation; }, "GPU 0 to mine after the retune");
			require(m.failure().empty() && m.gpuCounters(1).second == 0, "GPU 1 mined or the miner stopped: " + m.failure());
			Fault::armed = Kind::None;
			std::cout << "PASS allocation failure on GPU 1 at the start: GPU 0 mines, also after a retune that left GPU 1 stopped\n" << recoveries;
		}
		// A launch on GPU 1 fails during a run. The miner discards the reservation of this run and restarts only
		// GPU 1, with new queues but with the same prime table. GPU 0 mines during the restart. Then both GPUs mine
		// the next jobs.
		{
			Core::Instance m;
			Stopping stopping{m};
			initialize(m, c);
			const unsigned queues = Fault::queues;
			Fault::arm(Kind::RunLaunch);
			mine(m, 40, 5);
			await(m, [&] { return m.gpuRestarts() == 1 && positions(m) == 9 * reservation; }, "GPU 1 to restart and GPU 0 to mine on");
			// The queue of the GPU, the queue of its pipeline stream, and the queue of its sieve
			require(Fault::queues == queues + 3, "The restart created " + std::to_string(Fault::queues - queues) + " queues, not 3");
			const uint64_t before = m.gpuCounters(1).second;
			for (uint32_t i = 0 ; i < 10 ; ++i) m.addJob({false, 45 + i, (mpz_class(1) << 255) + 12345 + uint64_t(1000003) * (45 + i)});
			await(m, [&] { return positions(m) == 29 * reservation; }, "both GPUs to mine the next jobs");
			const auto recoveries = messages(m.takeGPURecoveries());
			require(m.failure().empty() && Fault::injected == 1 && !m.gpuStopped(0) && !m.gpuStopped(1), "A GPU or the miner stopped: " + m.failure());
			require(m.gpuCounters(1).second > before && m.gpuCounters(0).second, "GPU 1 did not mine after its restart, or GPU 0 did not mine");
			contains(recoveries, {"GPU 1 restarted in ", " s. Cause: ", " (restart 1 of 3 in 60 min)\n"});
			const auto found = confirmed(m, c, false);
			std::cout << "PASS launch error on GPU 1 during a run: it restarted and mined " << (m.gpuCounters(1).second - before) / reservation
			          << " of the next 20 reservations, GPU 0 the others (" << found << " results GMP confirms)\n" << recoveries;
		}
		// The same fault with OpenCLReservationOverlap. During the failed run, GPU 1 already had its next
		// reservation. It mines this reservation after the restart, and both GPUs continue to mine.
		{
			auto overlap = c;
			for (auto &gpu : overlap.gpus) gpu.openCLReservationOverlap = true;
			Core::Instance m;
			Stopping stopping{m};
			initialize(m, overlap);
			Fault::arm(Kind::RunLaunch);
			mine(m, 140, 5);
			await(m, [&] { return m.gpuRestarts() == 1 && positions(m) == 9 * reservation; }, "GPU 1 to restart with overlap");
			const uint64_t before = m.gpuCounters(1).second;
			for (uint32_t i = 0 ; i < 10 ; ++i) m.addJob({false, 145 + i, (mpz_class(1) << 255) + 12345 + uint64_t(1000003) * (145 + i)});
			await(m, [&] { return positions(m) == 29 * reservation; }, "both GPUs to mine the next jobs with overlap");
			const auto recoveries = messages(m.takeGPURecoveries());
			require(m.failure().empty() && Fault::injected == 1 && !m.gpuStopped(0) && !m.gpuStopped(1), "A GPU or the miner stopped: " + m.failure());
			require(m.gpuCounters(1).second > before, "GPU 1 did not mine after its restart");
			contains(recoveries, {"GPU 1 restarted in ", " (restart 1 of 3 in 60 min)\n"});
			const auto found = confirmed(m, overlap, false);
			std::cout << "PASS launch error on GPU 1 with reservation overlap: it restarted and both mined on (" << found << " results GMP confirms)\n" << recoveries;
		}
		// Launches fail in three runs of GPU 1, and OpenCLGPURestartLimit is 2. GPU 1 restarts twice and stops at the
		// third error.
		{
			auto limited = c;
			limited.openCLGPURestartLimit = 2;
			Core::Instance m;
			Stopping stopping{m};
			initialize(m, limited);
			Fault::arm(Kind::RunLaunch, 3);
			mine(m, 60, 200);
			await(m, [&] { return m.gpuStopped(1).has_value(); }, "GPU 1 to stop at its restart limit");
			const auto recoveries = messages(m.takeGPURecoveries());
			require(m.failure().empty() && Fault::injected == 3 && m.gpuRestarts() == 2 && !m.gpuStopped(0), "Unexpected restarts or stops: " + m.failure());
			contains(recoveries, {"(restart 1 of 2 in 60 min)\n", "(restart 2 of 2 in 60 min)\n",
			    ", and the GPU already had 2 restarts in 60 min, which is the limit (OpenCLGPURestartLimit). 1 GPU continues to mine\n"});
			const uint64_t mined = m.gpuCounters(0).second;
			await(m, [&] { return m.gpuCounters(0).second > mined; }, "GPU 0 to mine on after GPU 1 stopped");
			std::cout << "PASS launch errors in three runs of GPU 1, restart limit 2: two restarts, then it stopped; GPU 0 mines on\n" << recoveries;
		}
		// If OpenCLGPURestartLimit is 0, GPU 1 stops at the first launch error. GPU 0 mines the remaining
		// reservations.
		{
			auto stopping0 = c;
			stopping0.openCLGPURestartLimit = 0;
			Core::Instance m;
			Stopping stopping{m};
			initialize(m, stopping0);
			Fault::arm(Kind::Launch);
			mine(m, 40, 5);
			await(m, [&] { return m.gpuStopped(1) && positions(m) == 9 * reservation; }, "GPU 0 to mine on after the launch error");
			const auto recoveries = messages(m.takeGPURecoveries());
			require(m.failure().empty() && Fault::injected && !m.gpuStopped(0) && !m.gpuRestarts(), "The miner stopped or GPU 1 restarted: " + m.failure());
			contains(recoveries, {"GPU 1 stopped: ", ". 1 GPU continues to mine\n"});
			confirmed(m, c);
			std::cout << "PASS launch error on GPU 1 with restarts off: it stopped, GPU 0 mined the other 9 reservations\n" << recoveries;
		}
		// Each launch on both GPUs fails, also during a restart. When the first GPU stops, the miner continues. When
		// the second GPU stops, the miner stops.
		{
			Core::Instance m;
			Stopping stopping{m};
			initialize(m, c);
			Fault::arm(Kind::Launch, 1000, true);
			mine(m, 50, 2);
			await(m, [&] { return !m.failure().empty(); }, "the miner to stop");
			const auto recoveries = messages(m.takeGPURecoveries());
			Fault::armed = Kind::None;
			contains(recoveries, {" stopped: ", ". 1 GPU continues to mine\n"});
			contains(m.failure(), {": GPU pipeline stopped: "});
			require(m.failure().rfind("GPU 0: ", 0) == 0 || m.failure().rfind("GPU 1: ", 0) == 0, "The failure does not name its GPU: " + m.failure());
			std::cout << "PASS both GPUs failing: " << recoveries << "then the miner stopped: " << m.failure() << '\n';
		}
		// Both GPUs fail at the start. The initialization then fails and reports the error of each GPU.
		{
			Fault::arm(Kind::Allocation, 1, true);
			Core::Instance m;
			m.init(c);
			Fault::armed = Kind::None;
			std::string errors;
			for (const auto &message : m.initMessages()) errors += message;
			require(!m.inited(), "The init did not fail without a GPU");
			contains(errors, {"OpenCL initialization failed: GPU 0: ", "OpenCL initialization failed: GPU 1: "});
			std::cout << "PASS both GPUs failing at the start: " << errors;
		}
		std::cout << "PASS GPU faults: a GPU that fails stops alone and the other mines on; none left stops the miner\n";
		return 0;
	} catch (const std::exception &e) {
		std::cerr << "FAIL: " << e.what() << '\n';
		return 1;
	}
}
