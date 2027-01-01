// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

// Tests failures of OpenCL functions with real queues and events. The test replaces some functions when the library
// loader calls dlsym, so it does not run on Windows. The miner itself has no code and no environment variables that
// cause faults.
#include <dlfcn.h>
#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>
#include <atomic>
#include <cstring>

namespace Fault {
static decltype(&::clCreateCommandQueue) createQueue = nullptr;
static decltype(&::clReleaseCommandQueue) releaseQueue = nullptr;
static decltype(&::clSetEventCallback) setCallback = nullptr;
static decltype(&::clWaitForEvents) waitEvents = nullptr;
static decltype(&::clCreateBuffer) createBuffer = nullptr;
static decltype(&::clReleaseMemObject) releaseBuffer = nullptr;
static unsigned queueCalls = 0, failQueueAt = 0, callbackCalls = 0, failCallbackAt = 0;
static unsigned queuesCreated = 0, queuesReleased = 0, buffersCreated = 0, buffersReleased = 0;
static unsigned queueFailures = 0, callbackFailures = 0;
static bool unsupportedCallbacks = false;
static std::atomic<unsigned> waiterCalls{0}, callbacksOutstanding{0}, failWaitAt{0}, waitFailures{0};

static cl_command_queue CL_API_CALL queue(cl_context context, cl_device_id device,
    cl_command_queue_properties properties, cl_int *status) {
	if (++queueCalls == failQueueAt) {
		++queueFailures;
		*status = CL_OUT_OF_RESOURCES;
		return nullptr;
	}
	auto result = createQueue(context, device, properties, status);
	if (result) ++queuesCreated;
	return result;
}
static cl_int CL_API_CALL release(cl_command_queue value) {
	const auto result = releaseQueue(value);
	if (result == CL_SUCCESS) ++queuesReleased;
	return result;
}
struct Callback {
	void(CL_CALLBACK *function)(cl_event, cl_int, void *);
	void *data;
};
static void CL_CALLBACK completed(cl_event event, cl_int status, void *opaque) {
	const auto callback = *static_cast<Callback *>(opaque);
	delete static_cast<Callback *>(opaque);
	--callbacksOutstanding;
	callback.function(event, status, callback.data);
}
static cl_int CL_API_CALL callback(cl_event event, cl_int kind,
    void(CL_CALLBACK *function)(cl_event, cl_int, void *), void *data) {
	if (++callbackCalls == failCallbackAt) {
		++callbackFailures;
		return CL_OUT_OF_RESOURCES;
	}
	if (unsupportedCallbacks) return CL_INVALID_OPERATION;
	auto *state = new Callback{function, data};
	++callbacksOutstanding;
	const auto result = setCallback(event, kind, completed, state);
	if (result != CL_SUCCESS) {
		--callbacksOutstanding;
		delete state;
	}
	return result;
}
static cl_int CL_API_CALL wait(cl_uint count, const cl_event *events) {
	if (++waiterCalls == failWaitAt) {
		++waitFailures;
		return CL_OUT_OF_RESOURCES;
	}
	return waitEvents(count, events);
}
static cl_mem CL_API_CALL buffer(cl_context context, cl_mem_flags flags, size_t bytes,
    void *host, cl_int *status) {
	auto result = createBuffer(context, flags, bytes, host, status);
	if (result) ++buffersCreated;
	return result;
}
static cl_int CL_API_CALL releaseMem(cl_mem value) {
	const auto result = releaseBuffer(value);
	if (result == CL_SUCCESS) ++buffersReleased;
	return result;
}
}

static void *faultDlsym(void *library, const char *name);
#define dlsym faultDlsym
#include "../src/OpenCL.cpp" // Its library loader uses the replaced dlsym
#undef dlsym
#include "pipeline_fixture.hpp"

static void *faultDlsym(void *library, const char *name) {
	void *symbol = ::dlsym(library, name);
#define INTERCEPT(apiName, realName, replacement) \
	if (!std::strcmp(name, #apiName)) { \
		Fault::realName = reinterpret_cast<decltype(Fault::realName)>(symbol); \
		return reinterpret_cast<void *>(&Fault::replacement); \
	}
	INTERCEPT(clCreateCommandQueue, createQueue, queue)
	INTERCEPT(clReleaseCommandQueue, releaseQueue, release)
	INTERCEPT(clSetEventCallback, setCallback, callback)
	INTERCEPT(clWaitForEvents, waitEvents, wait)
	INTERCEPT(clCreateBuffer, createBuffer, buffer)
	INTERCEPT(clReleaseMemObject, releaseBuffer, releaseMem)
#undef INTERCEPT
	return symbol;
}

int main() {
	try {
		if (OpenCL::devices().empty()) return 77;
		{
			{
				OpenCL::Device engine(0, 0, true);
				OpenCL::PipelineOptions options;
				options.batchSize = 7;
				options.pipelineDepth = 5;
				options.segmentBits = 5;
				options.exponentBits = 8;
				options.prpLocalSize = 32;

				options.poolMaxAgeMs = options.reservoirMaxAgeMs = 0;
				const auto liveQueues = Fault::queuesCreated - Fault::queuesReleased;
				Fault::failQueueAt = Fault::queueCalls + 3;
				bool queueFailed = false;
				try {
					engine.configurePipeline({}, {}, options);
				} catch (const std::runtime_error &e) {
					queueFailed = std::string(e.what()).find("create independent arithmetic queue") != std::string::npos;
				}
				require(queueFailed && Fault::queuesCreated - Fault::queuesReleased == liveQueues,
				    "Partial queue creation did not release all earlier child queues");
				Fault::failQueueAt = 0;
				Job job;
				job.name = "restart after partial queue creation failure";
				job.count = 73;
				check(engine, job, options);

				engine.configurePipeline({}, {}, options);
				Fault::failCallbackAt = Fault::callbackCalls + 3;
				bool callbackFailed = false;
				try {
					engine.runPipeline(3, 2, 139, {0, 0, 0}, {true, true, true}, 1, 3, [] { return false; }, [](const auto &) {});
				} catch (const std::runtime_error &e) {
					callbackFailed = std::string(e.what()).find("clSetEventCallback failed") != std::string::npos;
				}
				require(callbackFailed, "Callback failure was not propagated");
				Fault::failCallbackAt = 0;
				job.name = "restart after callback registration failure";
				check(engine, job, options);

				engine.configurePipeline({}, {}, options);
				Fault::failWaitAt = Fault::waiterCalls + 4; // The upload of the quotient for the sieve
				bool waitFailed = false;
				try {
					engine.runPipeline(3, 2, 139, {0, 0, 0}, {true, true, true}, 1, 3, [] { return false; }, [](const auto &) {});
				} catch (const std::runtime_error &e) {
					waitFailed = std::string(e.what()).find("wait for bounded command window") != std::string::npos;
				}
				require(waitFailed, "Event wait failure was not propagated");
				Fault::failWaitAt = 0;
				job.name = "restart after event wait failure";
				check(engine, job, options);

				Fault::unsupportedCallbacks = true;
				job.name = "unsupported callbacks use bounded blocking helpers";
				const auto helpers = check(engine, job, options);
				require(helpers.unsupportedCallbacks && helpers.completionWaiterRegistrations &&
				        helpers.completionWaiterThreads && helpers.completionWaiterThreads <= 6 &&
				        !helpers.completionCallbackRegistrations,
				    "Unsupported callbacks did not use bounded nonpolling completion helpers");
				Fault::unsupportedCallbacks = false;
			}
			require(Fault::queuesCreated == Fault::queuesReleased &&
			        Fault::buffersCreated == Fault::buffersReleased && !Fault::callbacksOutstanding,
			    "Failure/restart/destruction leaked an owned queue, buffer, or callback");
			std::cout << "PASS fault cleanup queues=" << Fault::queuesCreated
			          << '/' << Fault::queuesReleased << " buffers=" << Fault::buffersCreated
			          << '/' << Fault::buffersReleased << '\n';
		}
		require(Fault::queueFailures == 1 && Fault::callbackFailures == 1 && Fault::waitFailures == 1,
		    "Fault fixture did not reach the scheduler");
		std::cout << "PASS partial queue/callback/event failures, helper fallback, exact restart and cleanup\n";
	} catch (const std::exception &e) {
		std::cerr << "FAIL failure fixture: " << e.what() << '\n';
		return 1;
	}
}
