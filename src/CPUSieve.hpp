// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

#pragma once
#include <array>
#include <atomic>
#include <cstdint>
#include <gmpxx.h>
#include <memory>
#include <optional>
#include <string>
#include <vector>

// The sieve of the CPU miner. There is one sieve for each primorial offset o_j. Its candidates are
// n = M + o_j + P*f for f in [0, F), with F = segments*2^sieveBits.
// P is the primorial, and M is the first multiple of P in the job. A sieving prime p eliminates the position f if p
// divides n + c_k for a member c_k of the pattern. This is the case if f = -(M + o_j + c_k)/P (mod p).
// For each offset, the size of a prime determines how the sieve processes it:
//   small  (p < S = 2^sieveBits): The engine stores the next position of each member in the segment. It processes
//          the prime in every segment.
//   bucket (S <= p < F): Each member has one entry (p, next f) in the list of the segment of its next hit. When
//          the sieve processes this segment, it moves the entry to the segment of the following hit.
//   far    (p >= F): Each member has at most one hit in the job. The presieve stores it in the list of its segment.
// A job has three steps. The tasks of one step can run in parallel:
//   1. The remainder tasks calculate A_p = -M/P mod p for every prime (Montgomery, several primes in each vector).
//   2. Each presieve task processes one part of the primes for one group of offsets. It calculates the positions of
//      the small primes and fills the bucket and far lists.
//   3. For each offset, sieve(offset, segment, bitmap) processes the segments in order.
// A step starts only when the previous step is complete. The first step of a job starts only when all tasks of the
// previous job are complete. The coordinator thread of the CPU miner (CPUMiner.cpp) ensures this order.
namespace CPUSieve {

enum class ISA {Base, AVX, AVX2, AVX512}; // Base is SSE2. AVX includes SSE4.2 (Ivy Bridge)
ISA bestISA();
const char* name(ISA isa);

struct Setup {
	const uint32_t *primes{nullptr}; // The prime table
	const uint32_t *inverses{nullptr}; // P^-1 mod p, with the same index as the prime
	uint64_t first{0}, count{0}; // The sieving primes have the indices [first, count). All are less than 2^32 - 4
	std::vector<uint64_t> offsets; // The primorial offsets o_j in any order, with one sieve for each
	std::vector<uint64_t> members; // The cumulative offsets c_k of the pattern, less than 2^32
	uint32_t sieveBits{21}; // A segment has S = 2^sieveBits positions (bits of the bitmap)
	uint32_t segments{128}; // F = segments*S <= 2^32
	uint64_t bucketLimit{0}; // Bucket primes are less than this (0: F). The presieve stores all hits of larger primes
	uint32_t subBlockBits{17}; // The primes below 2^subBlockBits use sub-blocks of 2^subBlockBits bits
	uint32_t midBlockBits{20}; // The next primes, below 2^midBlockBits, use sub-blocks of 2^midBlockBits bits
	// If M is a multiple of the primorial P, as in the miner, the engine calculates the remainders quickly from
	// k = M/P. This requires that k has at most maxDigits digits of 32 bits. For other jobs, the engine uses the slower
	// GMP division.
	mpz_class primorial{0};
	uint32_t maxDigits{0};
	uint32_t offsetsPerTask{4}; // Offsets for each presieve task
	uint32_t tasksWanted{64}; // Approximate number of remainder and presieve tasks, several for each thread
	uint32_t threads{1}; // For the calculation of the tables in init
	std::optional<ISA> isa; // Empty for the best instruction set of the CPU
};

class Engine {
public:
	Engine();
	~Engine();
	// Allocates the tables and lists. Returns false and an error message if the engine does not support the setup.
	bool init(const Setup &setup, std::string &error);
	ISA isa() const;

	// M must be 0 or more. Call this function before the tasks of the job, when no task runs. It returns false if M is
	// not a multiple of P, or if M/P has more than maxDigits digits. This number is counted in complete limbs of 64
	// bits. If the result is false, the remainder tasks use the slower GMP division.
	bool beginJob(const mpz_class &M);
	uint32_t remainderTasks() const;
	void remainders(uint32_t task, const std::atomic<bool> &current);
	uint32_t presieveTasks() const;
	void presieve(uint32_t task, const std::atomic<bool> &current);
	// Clears the bitmap, which has S bits, and sieves one segment of an offset into it. For each eliminated position f,
	// the bit f - segment*S is set. The segments of each offset must be sieved in the order 0, 1, ..., segments - 1.
	void sieve(uint32_t offset, uint32_t segment, uint64_t *bitmap);

	uint64_t memoryBytes() const; // For the remainders, the small primes and the lists
	std::array<double, 3> sieveSeconds() const; // Total time in sieve() for the small, bucket and far primes
	std::string describe() const;
private:
	struct Impl;
	std::unique_ptr<Impl> _impl;
};

std::string presieveProfile(); // With CPUSIEVE_PROFILE: the presieve cycles of each tier since the last call

// The reference for the test of exact results. It calculates the same eliminations with plain GMP arithmetic, one prime
// at a time. Each bitmap receives F bits.
void reference(const Setup &setup, const mpz_class &primorial, const mpz_class &M, std::vector<std::vector<uint64_t>> &bitmaps);
}
