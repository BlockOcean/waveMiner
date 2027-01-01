// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

// Tests data errors of the GPU in the survivor pools. The test replaces some functions that the OpenCL loader loads.
// Before or after a pool kernel, it changes the data on the device with blocking writes. Each error message must
// contain the name of its check and the values, and the next run must still agree with GMP. The miner must discard the
// run, continue with the next job, and stop if the errors repeat. The miner itself has no code that can cause these
// errors.
#include <dlfcn.h>
#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>
#include <atomic>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace Fault {
static decltype(&::clCreateKernel) kernelReal = nullptr;
static decltype(&::clReleaseKernel) releaseKernelReal = nullptr;
static decltype(&::clSetKernelArg) argReal = nullptr;
static decltype(&::clEnqueueNDRangeKernel) launchReal = nullptr;
static decltype(&::clEnqueueReadBuffer) readReal = nullptr;
static decltype(&::clEnqueueWriteBuffer) writeReal = nullptr;
static std::map<cl_kernel, std::string> names;
static std::map<cl_kernel, std::map<cl_uint, std::vector<unsigned char>>> args;
// The types of errors:
// - Flags: status[3] of pool_evaluate is 4.
// - Continuations: status[0] of pool_evaluate is larger than the count.
// - Source: one bit of the source of record 0 changes before pool_evaluate.
// - Summary: the row of the first source has one more input.
// - Construction: the parity flag is set.
enum class Kind { None,
	Flags,
	Continuations,
	Source,
	Summary,
	Construction };
static std::atomic<Kind> armed{Kind::None};
static cl_uint member = 1; // The stage whose data changes (not for Construction)
static std::atomic<unsigned> pending{0}, injected{0}; // The errors that remain, and the errors so far
// Causes the error in the next `runs` matching kernels. Call it only while no pipeline runs.
static void arm(Kind kind, cl_uint stage, unsigned runs = 1) {
	member = stage;
	pending = runs;
	armed = kind;
}
template <class T>
static T argument(cl_kernel k, cl_uint index) {
	T value{};
	const auto &bytes = args[k][index];
	std::memcpy(&value, bytes.data(), std::min(bytes.size(), sizeof(T)));
	return value;
}
static void transfer(cl_int status) {
	if (status != CL_SUCCESS)
		throw std::runtime_error("fault injection transfer failed (OpenCL " + std::to_string(status) + ")");
}
template <class T>
static T load(cl_command_queue q, cl_mem mem, size_t offset) {
	T value{};
	transfer(readReal(q, mem, CL_TRUE, offset, sizeof(T), &value, 0, nullptr, nullptr));
	return value;
}
template <class T>
static void store(cl_command_queue q, cl_mem mem, size_t offset, T value) {
	transfer(writeReal(q, mem, CL_TRUE, offset, sizeof(T), &value, 0, nullptr, nullptr));
}
static cl_kernel CL_API_CALL kernel(cl_program p, const char *name, cl_int *err) {
	auto k = kernelReal(p, name, err);
	if (k)
		names[k] = name;
	return k;
}
static cl_int CL_API_CALL releaseKernel(cl_kernel k) {
	names.erase(k);
	args.erase(k);
	return releaseKernelReal(k);
}
static cl_int CL_API_CALL arg(cl_kernel k, cl_uint i, size_t bytes, const void *value) {
	auto &stored = args[k][i];
	if (value)
		stored.assign(static_cast<const unsigned char *>(value), static_cast<const unsigned char *>(value) + bytes);
	else
		stored.clear();
	return argReal(k, i, bytes, value);
}
static cl_int CL_API_CALL launch(cl_command_queue q, cl_kernel k, cl_uint n, const size_t *off, const size_t *global,
    const size_t *local, cl_uint count, const cl_event *waits, cl_event *out) {
	const auto &name = names[k];
	// pool_evaluate(state, ones, records, next, results, count, member, ..., sources, keys, summary, status)
	const bool evaluate = armed != Kind::None && armed != Kind::Construction && name == "pool_evaluate" &&
	    argument<cl_uint>(k, 6) == member;
	const bool construct = armed == Kind::Construction && name == "pool_construct";
	if (evaluate && armed == Kind::Source) {
		const auto records = argument<cl_mem>(k, 2);
		store(q, records, 8, load<cl_ulong>(q, records, 8) ^ (cl_ulong(1) << 40));
	}
	const auto result = launchReal(q, k, n, off, global, local, count, waits, out);
	if (result != CL_SUCCESS || (!evaluate && !construct))
		return result;
	if (construct)
		store(q, argument<cl_mem>(k, 9), 4, cl_uint(2));
	else if (armed == Kind::Flags)
		store(q, argument<cl_mem>(k, 14), 12, cl_uint(4));
	else if (armed == Kind::Continuations)
		store(q, argument<cl_mem>(k, 14), 0, cl_uint(65536));
	else if (armed == Kind::Summary) {
		const auto summary = argument<cl_mem>(k, 13);
		store(q, summary, 0, load<cl_uint>(q, summary, 0) + 1);
	}
	if (!--pending)
		armed = Kind::None;
	++injected;
	return result;
}
} // namespace Fault

static void *faultDlsym(void *library, const char *name);
#define dlsym faultDlsym
#include "../src/OpenCL.cpp" // Its library loader calls faultDlsym
#undef dlsym
#include "pipeline_fixture.hpp"
#include "Telemetry.hpp"

static void *faultDlsym(void *library, const char *name) {
	void *symbol = ::dlsym(library, name);
#define INTERCEPT(apiName, realName, replacement) \
	if (!std::strcmp(name, #apiName)) { \
		Fault::realName = reinterpret_cast<decltype(Fault::realName)>(symbol); \
		return reinterpret_cast<void *>(&Fault::replacement); \
	}
	INTERCEPT(clCreateKernel, kernelReal, kernel)
	INTERCEPT(clReleaseKernel, releaseKernelReal, releaseKernel)
	INTERCEPT(clSetKernelArg, argReal, arg)
	INTERCEPT(clEnqueueNDRangeKernel, launchReal, launch)
#undef INTERCEPT
	if (!std::strcmp(name, "clEnqueueReadBuffer"))
		Fault::readReal = reinterpret_cast<decltype(Fault::readReal)>(symbol);
	if (!std::strcmp(name, "clEnqueueWriteBuffer"))
		Fault::writeReal = reinterpret_cast<decltype(Fault::writeReal)>(symbol);
	return symbol;
}

static void contains(const std::string &text, const std::vector<std::string> &parts) {
	for (const auto &part : parts)
		require(text.find(part) != std::string::npos, "Message lacks \"" + part + "\": " + text);
}
// Runs the pipeline with one error. The run must stop with a DeviceDataError that contains all expected parts. The
// profile must count its work as discarded because of a data error.
static std::string inject(OpenCL::Device &engine, const Job &job, const OpenCL::PipelineOptions &options,
    Fault::Kind kind, cl_uint member, const std::vector<std::string> &expected) {
	engine.configurePipeline(job.primes, {}, options);
	Fault::arm(kind, member);
	const unsigned before = Fault::injected;
	std::string message;
	OpenCL::Profile p;
	try {
		engine.runPipeline(job.base, job.step, job.count, job.offsets, job.mandatory, job.minimum, job.offsets.size(), [] { return false; }, [](const auto &) {}, &p);
	} catch (const OpenCL::DeviceDataError &e) {
		require(std::string(e.what()).rfind("survivor pool ", 0) == 0 && e.details.rfind(e.what() + 14, 0) == 0,
		    "The error does not name its check before the details");
		message = std::string(e.what()) + "\n\t" + e.details;
	}
	Fault::armed = Fault::Kind::None;
	require(Fault::injected == before + 1, "Fault never reached its kernel");
	require(!message.empty(), "Injected data error did not stop the run");
	contains(message, expected);
	require(p.discardErrors == 1 && !p.discardEvents && !p.discardMismatches,
	    "Data error run not discarded as a data error");
	std::cout << "PASS message: " << message << '\n';
	return message;
}

// The settings of the miner with the GPU pipeline, survivor pools and one queue. If an error occurs in the first launch
// of a run for member 0, the run stops before it publishes a result. The pattern with 7 members fills the later
// survivor pools.
static Core::Configuration minerConfiguration() {
	Core::Configuration c;
	c.openCL = true;
	c.openCLAllowCpuForTesting = true;
	c.openCLBatchSize = 13;
	c.openCLPipelineDepth = 1;
	c.openCLPoolCapacity = 52;
	c.openCLPoolTargetFill = 13;
	c.openCLSegmentBits = 5;
	c.threads = 2;
	c.sieveWorkers = 1;
	c.primeTableLimit = 5000;
	c.sieveBits = 10;
	c.sieveIterations = 64;
	c.pattern = {0, 2, 4, 2, 4, 6, 2};
	c.patternMin = std::vector<bool>(7, true);
	c.primeCountTarget = 7;
	c.primeCountMin = 1;
	c.primorialOffsets = {380284918609481ULL};
	c.initialBits = 256;
	c.initialTargetBits = 160;
	return c;
}
// Starts the miner with the jobs in this order. The first job clears the queue.
static void start(Core::Instance &miner, const Core::Configuration &c, const std::vector<uint32_t> &ids) {
	miner.init(c);
	if (!miner.inited()) {
		std::string errors;
		for (const auto &message : miner.initMessages())
			errors += message;
		throw std::runtime_error("Miner initialization failed: " + errors);
	}
	for (size_t i = 0 ; i < ids.size() ; ++i)
		miner.addJob({i == 0, ids[i], (mpz_class(1) << 255) + 12345});
	miner.startThreads();
}
// Stops the miner at every exit, because the program must not destroy an instance that still runs.
struct Stopping {
	Core::Instance &miner;
	~Stopping() { miner.stop(false); }
};
static void await(const std::function<bool()> &done, const std::string &what) {
	const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(300);
	while (!done()) {
		require(std::chrono::steady_clock::now() < deadline, "Timed out waiting for " + what);
		std::this_thread::sleep_for(std::chrono::milliseconds(2));
	}
}
static std::set<std::pair<std::string, uint32_t>> found(Core::Instance &miner, uint32_t id) {
	std::set<std::pair<std::string, uint32_t>> results;
	for (const auto &result : miner.getResults()) {
		require(result.jobId == id, "Result of job " + std::to_string(result.jobId) + " instead of " + std::to_string(id));
		results.emplace(result.result.get_str(), result.primeCount);
	}
	return results;
}

static void miner() {
	auto c = minerConfiguration();
	const uint64_t positions = (uint64_t(1) << c.sieveBits) * c.sieveIterations * c.sieveWorkers;
	auto stopped = [](Core::Instance &m) {
		return [&m] {
			return !m.failure().empty();
		};
	};
	// Waits until the last job is complete, and verifies that the miner mined nothing else and did not stop. A separate
	// thread verifies the receipts with GMP after the GPU, and a miner that stops drops the receipts that still wait.
	// The miner reports the first tests at the end of their run. When the tuple counts reach this number, no receipt
	// waits. Then an oversize job ("4096 bits") stops the miner.
	auto mined = [&](Core::Instance &m, const std::string &what) {
		await([&] {
			const uint64_t tested = m.openCLProfile().testedByMember[0];
			return !m.failure().empty() || (tested && m.getTupleCounts()[0] == tested && *m.benchmarkCounters().second == positions);
		}, what);
		require(m.failure().empty(), "Miner stopped early: " + m.failure());
		m.addJob({false, 999, mpz_class(1) << 4097});
		await(stopped(m), "the end after " + what);
		require(m.failure().find("4096 bits") != std::string::npos, "Unexpected end after " + what + ": " + m.failure());
		require(*m.benchmarkCounters().second == positions, "Search positions differ from one reservation");
	};
	auto listed = [](const std::vector<uint64_t> &counts) {
		std::string text;
		for (const auto n : counts)
			text += (text.empty() ? "" : " ") + std::to_string(n);
		return text;
	};
	using Fault::Kind;
	// The reference is the job on a miner without errors.
	std::vector<uint64_t> counts;
	std::set<std::pair<std::string, uint32_t>> results;
	{
		Core::Instance clean;
		Stopping stopping{clean};
		start(clean, c, {7});
		mined(clean, "the clean job");
		counts = clean.getTupleCounts();
		results = found(clean, 7);
	}
	require(counts[0] > 2 * c.openCLBatchSize && counts[2], "Miner fixture too small to fill the later pools");
	// One error. The miner must discard the run of the first job, and then mine the complete second job.
	{
		Fault::arm(Kind::Flags, 0);
		Core::Instance m;
		Stopping stopping{m};
		start(m, c, {8, 9});
		mined(m, "mining after a data error");
		require(Fault::pending == 0 && m.gpuDataErrorRecoveries() == 1, "The data error was not recovered once");
		const auto recoveries = m.takeGPURecoveries();
		require(recoveries.size() == 1, "Expected one recovery message");
		require(recoveries[0].message == "GPU data error 1. The miner discarded this run and continues. Data errors of this GPU in the last 10 min: 1. The miner stops after 4. Cause: survivor pool invalid "
		                                 "stage status (a record's source is not in the slot's list)",
		    "Unexpected recovery message: " + recoveries[0].message);
		contains(recoveries[0].details, {"invalid stage status (a record's source is not in the slot's list): continuations ", ", flags 4 (member 0, count "});
		require(m.getTupleCounts() == counts, "Counts after the recovery (" + listed(m.getTupleCounts()) + ") differ from the clean miner (" + listed(counts) + ")");
		require(found(m, 9) == results, "Results after the recovery differ from the clean miner");
		const auto p = m.openCLProfile();
		require(p.discardErrors == 1 && !p.discardEvents && !p.discardMismatches, "Recovered run not discarded once");
		const auto snapshot = Telemetry::snapshot(m);
		require(snapshot.gpuDataErrors == 1 && snapshot.discardErrors == 1 &&
		        Telemetry::formatRecoveries(snapshot).rfind("GPU data errors recovered: 1 since the start", 0) == 0,
		    "Recovery telemetry missing");
		std::cout << "PASS recovery: " << recoveries[0].message << "\n\t" << recoveries[0].details << "\nPASS " << Telemetry::formatRecoveries(snapshot)
		          << "; then " << counts[0] << " candidates and " << results.size() << " results as on a clean miner\n";
	}
	// Repeated errors. The miner must recover from three errors, and must stop at the fourth error within the time
	// window.
	{
		Fault::arm(Kind::Flags, 0, Core::Instance::gpuDataErrorLimit + 1);
		Core::Instance m;
		Stopping stopping{m};
		start(m, c, {10, 11, 12, 13, 14});
		await(stopped(m), "the repeat limit");
		m.stop(false);
		require(Fault::pending == 0 && m.gpuDataErrorRecoveries() == Core::Instance::gpuDataErrorLimit,
		    "The repeat limit did not stop at the fourth error");
		contains(m.failure(), {"GPU pipeline stopped: 4 GPU data errors in 10 min, but the limit is 3. "
		                       "The last error was: survivor pool invalid stage status (a record's source is not in "
		                       "the slot's list)\n\tinvalid stage status (",
		                          ", flags 4 (member 0, count "});
		require(m.takeGPURecoveries().size() == Core::Instance::gpuDataErrorLimit, "Expected three recovery messages");
		require(m.openCLProfile().discardErrors == Core::Instance::gpuDataErrorLimit + 1, "Failed runs not discarded");
		std::cout << "PASS repeat limit: " << m.failure() << '\n';
	}
	// Without the recovery, the first error must stop the miner.
	{
		c.openCLDataErrorRecovery = false;
		Fault::arm(Kind::Flags, 0);
		Core::Instance m;
		Stopping stopping{m};
		start(m, c, {15, 16});
		await(stopped(m), "the stop without recovery");
		m.stop(false);
		require(m.failure().rfind("GPU pipeline stopped: survivor pool invalid stage status (", 0) == 0 &&
		        !m.gpuDataErrorRecoveries() && m.takeGPURecoveries().empty(),
		    "OpenCLDataErrorRecovery = No did not stop at the first error: " + m.failure());
		std::cout << "PASS recovery off: " << m.failure() << '\n';
	}
}

int main(int argc, char **argv) {
	try {
		require(argc == 1, "Usage: data-error-check");
		if (OpenCL::devices().empty())
			return 77;
		OpenCL::Device engine(0, 0, true);
		OpenCL::PipelineOptions o;
		o.batchSize = 7;
		o.pipelineDepth = 2;
		o.poolCapacity = 14;
		o.poolTargetFill = 7;
		o.poolMaxAgeMs = 0;
		o.reservoirMaxAgeMs = 0;
		o.segmentBits = 5;
		o.exponentBits = 64;
		o.commandWindow = 4;
		Job job;
		job.name = "clean run after a data error";
		job.count = 49;
		check(engine, job, o);
		using Fault::Kind;
		const std::string status = "invalid stage status (";
		inject(engine, job, o, Kind::Flags, 1,
		    {status + "a record's source is not in the slot's list): continuations ", ", flags 4 (member 1, count ",
		        " source keys ", ", queue ", ". Second read: the records and the list of sources are correct"});
		check(engine, job, o);
		inject(engine, job, o, Kind::Continuations, 1,
		    {status + "continuations above count): continuations 65536, results ", "(member 1, count "});
		check(engine, job, o);
		inject(engine, job, o, Kind::Source, 1,
		    {status + "a record's source is not in the slot's list)", ", flags 4 (member 1, count ",
		        ". Second read: record 0 (its source is not in the list of the slot) source ",
		        " (different bits: 1, xor 0x10000000000)", ". 1 of "});
		check(engine, job, o);
		inject(engine, job, o, Kind::Summary, 0,
		    {"terminal accounting invalid: source ", " inputs ", ", continuations ", ", terminals ",
		        ", remaining ", "(member 0, count ", ". Second read: the records and the list of sources are correct"});
		check(engine, job, o);
		inject(engine, job, o, Kind::Construction, 0,
		    {"construction overflow/parity error: status 0, flags 2 (member ", ", queue "});
		check(engine, job, o);
		std::cout << "PASS data errors: each names its check, values and slot; the next run matches GMP\n";
		miner();
		std::cout << "PASS GPU data error recovery: the miner discards the run, mines the next job like a clean "
		             "miner, and stops when errors repeat or recovery is off\n";
		return 0;
	} catch (const std::exception &e) {
		std::cerr << "FAIL: " << e.what() << '\n';
		return 1;
	}
}
