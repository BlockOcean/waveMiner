// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

#include "OpenCLWait.hpp"
#include "Checked.hpp"
#include "OpenCL.hpp"
#include <atomic>
#include <future>
#include <iostream>
#include <stdexcept>
#include <thread>
static void require(bool ok, const char *msg) {
	if (!ok) throw std::runtime_error(msg);
}
int main() {
	try {
		using namespace OpenCL;
		require(checkedRoundUp(65537, 32, "ragged") == 65568, "Ragged rounding truncated");
		require(checkedMultiply(65537, 128 * 4, "bytes") == 33554944, "Wide byte product truncated");
		for (int op = 0 ; op < 3 ; ++op) {
			bool rejected = false;
			try {
				if (op == 0)
					checkedAdd(UINT64_MAX, 1, "add");
				else if (op == 1)
					checkedMultiply(UINT64_MAX, 2, "mul");
				else
					checkedRoundUp(UINT64_MAX, 32, "pad");
			} catch (const std::overflow_error &) { rejected = true; }
			require(rejected, "Overflow not rejected");
		}
		for (uint32_t depth : {1, 2, 3, 9}) {
			PipelineOptions o;
			o.batchSize = 65;
			o.pipelineDepth = depth;
			require(resolvedPoolCapacity(o) == (depth <= 2 ? 130 : 65ULL * (depth + 1)), "Automatic pool capacity changed");
			o.poolCapacity = 999;
			require(resolvedPoolCapacity(o) == 999, "Explicit pool capacity changed");
		}
		require(checkedSize(SIZE_MAX, "host") == SIZE_MAX, "Host size boundary");
		auto signal = std::make_shared<CompletionSignal>();
		auto before = signal->generation();
		signal->notify();
		require(signal->wait(before, std::chrono::milliseconds(0)), "Synchronous completion notification lost");
		for (unsigned i = 0 ; i < 1000 ; ++i) {
			auto g = signal->generation();
			std::thread producer([signal] { signal->notify(); });
			require(signal->wait(g, std::chrono::seconds(1)), "Registration/check/wait race lost wake");
			producer.join();
		}
		auto g = signal->generation();
		require(!signal->wait(g, std::chrono::milliseconds(1)), "No-event timeout reported completion");
		auto token = signal->ticket();
		std::weak_ptr<CompletionSignal> weak = signal;
		signal.reset();
		require(!weak.expired(), "Pending callback lost signal lifetime");
		token->complete(-5);
		token.reset();
		require(weak.expired(), "Callback leaked signal lifetime");
		auto workersSignal = std::make_shared<CompletionSignal>();
		auto failedWorker = workersSignal->ticket();
		{
			std::promise<void> release;
			auto blocker = release.get_future().share();
			CompletionWaiter first, second;
			struct ReleaseOnExit {
				std::promise<void> &p;
				~ReleaseOnExit() {
					try {
						p.set_value();
					} catch (...) {}
				}
			} releaseOnExit{release};
			auto blocked = workersSignal->ticket(), ready = workersSignal->ticket();
			first.submit([blocker] {blocker.wait();return 0; }, blocked);
			auto generation = workersSignal->generation();
			second.submit([] { return 0; }, ready);
			require(workersSignal->wait(generation, std::chrono::seconds(1)), "Independent completion worker did not wake owner");
			require(ready->finished.load() && !blocked->finished.load(), "One queue completion worker blocked another");
			release.set_value();
			// Uses the second waiter again while the thread of its first completion is possibly not idle yet.
			second.submit([]() -> int { throw std::runtime_error("wait error"); }, failedWorker);
		}
		workersSignal->waitIdle();
		require(failedWorker->finished.load() && failedWorker->status < 0, "Completion worker lost a wait error on teardown");
		std::cout << "PASS checked geometry, synchronous notification, 1000 lost-wake races, timeout, error callback lifetime\n";
	} catch (const std::exception &e) {
		std::cerr << "FAIL " << e.what() << '\n';
		return 1;
	}
}
