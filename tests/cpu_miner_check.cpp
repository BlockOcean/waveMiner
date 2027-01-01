// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

// Compares the CPU miner (CPUMiner) with plain GMP arithmetic. For a job, the candidates that the sieve keeps, the
// counts by length and the results must be exactly those of the reference. Then a stress test runs the scheduler with
// many jobs, with new blocks (invalidations) at random times from another thread, and with stops and restarts. The
// miner must never hang, and a job after the stress test must still be exact.

#include <atomic>
#include <chrono>
#include <deque>
#include <iostream>
#include <map>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#include "CPUMiner.hpp"

using namespace std::chrono_literals;

namespace {
std::vector<uint32_t> primesBelow(const uint32_t limit) {
	std::vector<bool> composite(limit, false);
	std::vector<uint32_t> primes;
	for (uint32_t i(2) ; i < limit ; i++) {
		if (composite[i]) continue;
		primes.push_back(i);
		for (uint64_t j(uint64_t(i)*i) ; j < limit ; j += i) composite[j] = true;
	}
	return primes;
}

struct Expected {
	std::vector<uint64_t> counts;
	std::map<std::string, uint32_t> results; // The length for each base number
};

// Calculates the reference. It searches every n = M + o + P*f with f < F for which no sieving prime divides a member.
// It calculates the eliminated positions with GMP from the residues of n, f = -(M + o + c)/P mod p. It does not use the
// code of the sieve. It then tests each member with mpz_powm. A candidate ends by the same rule as in the miner.
Expected reference(const CPUMiner::Setup &setup, const mpz_class &target) {
	const CPUSieve::Setup &s(setup.sieve);
	const mpz_class &P(s.primorial);
	const mpz_class M(target + P - (target % P));
	const uint64_t F(uint64_t(s.segments) << s.sieveBits);
	Expected e;
	e.counts.assign(s.members.size() + 1, 0);
	mpz_class n, member, residue, exponent, two(2), prime, inverse;
	for (const uint64_t o : s.offsets) {
		std::vector<bool> eliminated(F, false);
		const mpz_class start(M + mpz_class(std::to_string(o)));
		for (uint64_t i(s.first) ; i < s.count ; i++) {
			const uint64_t p(s.primes[i]);
			prime = static_cast<unsigned long>(p);
			mpz_invert(inverse.get_mpz_t(), P.get_mpz_t(), prime.get_mpz_t());
			const uint64_t pInverse(mpz_get_ui(inverse.get_mpz_t()));
			for (const uint64_t c : s.members) {
				member = start + mpz_class(std::to_string(c));
				const uint64_t r(mpz_tdiv_ui(member.get_mpz_t(), p));
				const uint64_t first(((p - r) % p)*pInverse % p);
				for (uint64_t f(first) ; f < F ; f += p) eliminated[f] = true;
			}
		}
		for (uint64_t f(0) ; f < F ; f++) {
			if (eliminated[f]) continue;
			n = start + P*mpz_class(std::to_string(f));
			e.counts[0]++;
			uint32_t length(0);
			for (uint32_t k(0) ; k < s.members.size() ; k++) {
				member = n + mpz_class(std::to_string(s.members[k]));
				exponent = member - 1;
				mpz_powm(residue.get_mpz_t(), two.get_mpz_t(), exponent.get_mpz_t(), member.get_mpz_t());
				if (residue == 1) e.counts[++length]++;
				else if (k == 0 || setup.required[k] || int64_t(length) + setup.lengthTarget - 1 - int64_t(k) < int64_t(setup.lengthMin)) break;
			}
			if (length >= setup.lengthMin && length > 0) e.results[n.get_str()] = length;
		}
	}
	return e;
}

// Provides the hooks for CPUMiner. It has a queue of jobs for nextJob, and stores the results and the counts.
struct Harness {
	std::mutex mutex;
	std::deque<CPUMiner::Job> jobs;
	std::map<std::string, uint32_t> results;
	std::vector<uint64_t> counts;
	std::atomic<uint64_t> found{0}, generation{0};
	std::string failure;
	CPUMiner::Hooks hooks(const size_t members) {
		counts.assign(members + 1, 0);
		CPUMiner::Hooks h;
		h.nextJob = [this](CPUMiner::Job &job) {
			std::lock_guard<std::mutex> lock(mutex);
			if (jobs.empty()) return false;
			job = jobs.front();
			job.generation = generation;
			jobs.pop_front();
			return true;
		};
		h.generation = [this] {return generation.load();};
		h.found = [this](const CPUMiner::Found &f) {
			std::lock_guard<std::mutex> lock(mutex);
			results[f.base.get_str()] = f.length;
			found++;
		};
		h.counts = [this](const std::vector<uint64_t> &c) {
			std::lock_guard<std::mutex> lock(mutex);
			for (size_t i(0) ; i < c.size() ; i++) counts[i] += c[i];
		};
		h.failed = [this](const std::string &message) {
			std::lock_guard<std::mutex> lock(mutex);
			failure = message;
		};
		return h;
	}
	uint64_t candidates() {
		std::lock_guard<std::mutex> lock(mutex);
		return counts[0];
	}
};

void require(const bool condition, const std::string &message) {
	if (!condition) throw std::runtime_error(message);
}

// Runs one job after a new start and compares it with the reference. With newBlock, the miner first receives another
// job, and a new block arrives before that job starts. The miner must then mine no part of that job.
void exactJob(CPUMiner::Miner &miner, const CPUMiner::Setup &setup, const mpz_class &target, const std::string &label, const bool newBlock = false) {
	const Expected expected(reference(setup, target));
	Harness harness;
	if (newBlock) harness.jobs.push_back({6, target + 777});
	harness.jobs.push_back({7, target});
	CPUMiner::Hooks hooks(harness.hooks(setup.sieve.members.size()));
	hooks.nextJob = [&harness, &miner, take = hooks.nextJob](CPUMiner::Job &job) {
		if (!take(job)) return false;
		if (job.id == 6) {
			harness.generation++;
			miner.invalidate();
		}
		return true;
	};
	miner.start(hooks);
	const auto deadline(std::chrono::steady_clock::now() + 120s);
	while (harness.candidates() < expected.counts[0]) {
		require(std::chrono::steady_clock::now() < deadline, label + ": timed out at " + std::to_string(harness.candidates()) + " of " + std::to_string(expected.counts[0]) + " candidates");
		std::this_thread::sleep_for(5ms);
	}
	std::this_thread::sleep_for(50ms); // More candidates than expected are also an error
	miner.stop();
	require(harness.failure.empty(), label + ": " + harness.failure);
	require(harness.counts == expected.counts, label + ": per-length counts differ from the reference");
	require(harness.results == expected.results, label + ": results differ from the reference (" + std::to_string(harness.results.size()) + " vs " + std::to_string(expected.results.size()) + ")");
	std::cout << "PASS " << label << ": " << expected.counts[0] << " candidates, " << expected.results.size() << " results, counts exact\n";
}
}

int main() {
	try {
		const std::vector<uint32_t> primes(primesBelow(1 << 19)); // Larger than F = 2^18, for far primes
		// P is 47#, and the sieving primes start at 53.
		mpz_class P(1);
		uint32_t first(0);
		while (primes[first] < 53) P *= primes[first++];
		std::vector<CPUFermat::Engine> engines{CPUFermat::Engine::GMP};
		if (CPUFermat::ifmaSupported()) engines.push_back(CPUFermat::Engine::IFMA);
		for (const auto fermat : engines) {
			CPUMiner::Setup setup;
			CPUSieve::Setup &s(setup.sieve);
			s.primes = primes.data();
			s.first = first;
			s.count = primes.size();
			s.primorial = P;
			s.maxDigits = 8;
			s.sieveBits = 14;
			s.segments = 16;
			s.offsetsPerTask = 2;
			s.tasksWanted = 8;
			s.threads = 4;
			setup.threads = 4;
			setup.fermat = fermat;
			const std::string engine(CPUFermat::name(fermat));
			// Rules as in a pool. The first two members are required, and at least 3 of the 7 members must be prime.
			s.members = {0, 2, 6, 8, 12, 18, 20};
			s.offsets = {380284918609481ULL, 437163765888581ULL, 701889794782061ULL}; // Valid for this pattern
			setup.required = {true, true, false, false, false, false, false};
			setup.lengthTarget = 7;
			setup.lengthMin = 3;
			CPUMiner::Miner miner;
			std::string error;
			require(miner.init(setup, error), "init: " + error);
			const mpz_class target(mpz_class(1) << 128);
			exactJob(miner, setup, target, engine + " 7 members, 2 required, minimum 3");
			exactJob(miner, setup, target, engine + " new block as a job starts", true);
			// All members are required, as in solo mining, and there is one offset.
			CPUMiner::Setup solo(setup);
			solo.sieve.offsets = {380284918609481ULL};
			solo.required.assign(7, true);
			solo.lengthMin = 1;
			CPUMiner::Miner soloMiner;
			require(soloMiner.init(solo, error), "init: " + error);
			exactJob(soloMiner, solo, target + 12345, engine + " 7 members all required, minimum 1");

			// The stress test adds jobs continuously. Another thread announces new blocks at random times, and the
			// miner stops and restarts.
			Harness harness;
			std::mt19937_64 random(42);
			const auto stressEnd(std::chrono::steady_clock::now() + 6s);
			uint32_t restarts(0);
			miner.start(harness.hooks(s.members.size()));
			std::atomic<bool> stressing(true);
			std::thread blocks([&] {
				std::mt19937_64 r(7);
				while (stressing) {
					std::this_thread::sleep_for(std::chrono::microseconds(r() % 3000));
					harness.generation++;
					miner.invalidate();
				}
			});
			uint32_t id(100);
			while (std::chrono::steady_clock::now() < stressEnd) {
				{
					std::lock_guard<std::mutex> lock(harness.mutex);
					if (harness.jobs.size() < 2) harness.jobs.push_back({id++, target + mpz_class(std::to_string(random() % 1000000))});
				}
				if (random() % 200 == 0) { // Stops and restarts, as for a difficulty retune
					const auto stopStart(std::chrono::steady_clock::now());
					miner.stop();
					require(std::chrono::steady_clock::now() - stopStart < 10s, "stop took over 10 s");
					miner.start(harness.hooks(s.members.size()));
					restarts++;
				}
				std::this_thread::sleep_for(std::chrono::microseconds(random() % 2000));
			}
			stressing = false;
			blocks.join();
			const auto stopStart(std::chrono::steady_clock::now());
			miner.stop();
			require(std::chrono::steady_clock::now() - stopStart < 10s, "the last stop took over 10 s");
			require(harness.failure.empty(), "stress: " + harness.failure);
			std::cout << "PASS " << engine << " stress: " << id - 100 << " jobs, " << restarts << " restarts, invalidations every 0-3 ms, no hang\n";
			// After the stress test, a job must still be exact.
			exactJob(miner, setup, target + 999, engine + " after the stress");
		}
		std::cout << "PASS\n";
		return 0;
	}
	catch (const std::exception &e) {
		std::cerr << "FAIL: " << e.what() << "\n";
		return 1;
	}
}
