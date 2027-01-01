// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

#pragma once
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <functional>
#include <stdexcept>
#include <thread>

namespace OpenCL {
// A completion callback does not call OpenCL functions, and it does not use queue or profile pointers. A ticket owns
// the signal object, so that the object stays valid after the scheduler ends. The scheduler must read the generation
// before it checks the events. Otherwise it can miss a notification between the check and the wait.
class CompletionSignal : public std::enable_shared_from_this<CompletionSignal> {
	mutable std::mutex mutex_;
	std::condition_variable cv_;
	uint64_t generation_ = 0, pending_ = 0;

public:
	struct Ticket {
		std::shared_ptr<CompletionSignal> owner;
		std::atomic<bool> finished{false};
		int status = 0;
		std::chrono::steady_clock::time_point when;
		explicit Ticket(std::shared_ptr<CompletionSignal> signal) :
		    owner(std::move(signal)) {}
		void complete(int result) noexcept {
			std::lock_guard<std::mutex> lock(owner->mutex_);
			if (finished.load(std::memory_order_relaxed)) return;
			status = result;
			when = std::chrono::steady_clock::now();
			finished.store(true, std::memory_order_release);
			--owner->pending_;
			++owner->generation_;
			owner->cv_.notify_all();
		}
		~Ticket() {
			if (!finished.load(std::memory_order_acquire)) complete(-1);
		}
	};
	uint64_t generation() const {
		std::lock_guard<std::mutex> lock(mutex_);
		return generation_;
	}
	void notify() {
		std::lock_guard<std::mutex> lock(mutex_);
		++generation_;
		cv_.notify_all();
	}
	std::shared_ptr<Ticket> ticket() {
		auto value = std::make_shared<Ticket>(shared_from_this());
		std::lock_guard<std::mutex> lock(mutex_);
		++pending_;
		return value;
	}
	bool wait(uint64_t previous, std::chrono::steady_clock::duration timeout) {
		std::unique_lock<std::mutex> lock(mutex_);
		return cv_.wait_for(lock, timeout, [&] { return generation_ != previous; });
	}
	void waitIdle() {
		std::unique_lock<std::mutex> lock(mutex_);
		cv_.wait(lock, [&] { return pending_ == 0; });
	}
};
// Used with OpenCL layers that reject event callbacks. Each queue has one permanent thread that waits for its events.
// This thread does not hold the mutex when it calls the driver. The event must remain valid until the wait function
// returns.
class CompletionWaiter {
	struct Task {
		std::function<int()> wait;
		std::shared_ptr<CompletionSignal::Ticket> ticket;
	};
	std::mutex mutex_;
	std::condition_variable cv_;
	Task pending_;
	bool stopping_ = false, active_ = false;
	std::thread thread_;

public:
	CompletionWaiter() :
	    thread_([this] {
		    std::unique_lock<std::mutex> lock(mutex_);
		    for (;;) {
			    cv_.wait(lock, [&] { return stopping_ || bool(pending_.ticket); });
			    if (!pending_.ticket) return;
			    Task task = std::move(pending_);
			    pending_ = {};
			    active_ = true;
			    lock.unlock();
			    int status = -1;
			    try {
				    status = task.wait();
			    } catch (...) {}
			    task.ticket->complete(status);
			    task = {};
			    lock.lock();
			    active_ = false;
			    cv_.notify_all();
		    }
	    }) {}
	void submit(std::function<int()> wait, std::shared_ptr<CompletionSignal::Ticket> ticket) {
		std::lock_guard<std::mutex> lock(mutex_);
		if (stopping_ || pending_.ticket) throw std::logic_error("The thread that waits for the GPU already waits for an event");
		pending_ = {std::move(wait), std::move(ticket)};
		cv_.notify_all();
	}
	void waitIdle() {
		std::unique_lock<std::mutex> lock(mutex_);
		cv_.wait(lock, [&] { return !active_ && !pending_.ticket; });
	}
	~CompletionWaiter() {
		{
			std::lock_guard<std::mutex> lock(mutex_);
			stopping_ = true;
			cv_.notify_all();
		}
		thread_.join();
	}
};
}
