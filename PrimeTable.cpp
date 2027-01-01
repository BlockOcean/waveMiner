// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

#include "PrimeTable.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <stdexcept>
#include "Format.hpp"
#include "OpenCL.hpp"

namespace Core {
// An upper bound for the number of primes up to `limit`: x/(ln x - 1.1), which is valid from x = 60184 (Dusart). At
// 2^32, it is 0.2% above the exact number.
static size_t primeCountBound(const uint64_t limit) {
	const double x(std::max<uint64_t>(limit, 60184));
	return static_cast<size_t>(x/(std::log(x) - 1.1));
}

// Calculates the primes up to `limit` with the sieve that also generates the primes for the big-prime sieve, on up to
// 32 CPU threads.
template <class Prime> static std::vector<Prime> sievePrimes(const uint64_t limit) {
	if (limit >> 34) throw std::invalid_argument("The prime table must end below 2^34");
	std::vector<Prime> primes;
	if (limit < 2) return primes;
	const OpenCL::DeepSieve sieve(0, limit);
	primes.reserve(primeCountBound(limit));
	primes.push_back(2);
	uint64_t first(1); // The odd number of the lowest bit in the byte. The next bits are the next odd numbers
	for (const auto &block : sieve.blocks) {
		for (const uint8_t composite : block) {
			for (uint32_t left(~composite & 0xFF) ; left ; left &= left - 1) {
				const uint64_t p(first + 2*__builtin_ctz(left));
				if (p > limit) return primes;
				if (p > 1) primes.push_back(static_cast<Prime>(p));
			}
			first += 16;
		}
	}
	return primes;
}

// Returns the primes up to `limit` from the file, or an empty list if the last prime in the file is below `limit`.
static std::vector<uint32_t> readPrimes(const uint64_t limit) {
	std::vector<uint32_t> primes;
	std::ifstream file(primeTableFile, std::ios::binary);
	uint64_t last(0);
	file.seekg(-static_cast<std::streamoff>(sizeof(last)), std::ios::end);
	if (!file.read(reinterpret_cast<char*>(&last), sizeof(last)) || last < limit) return primes;
	file.seekg(0);
	primes.reserve(primeCountBound(limit));
	std::vector<uint64_t> part(65536);
	while (file.read(reinterpret_cast<char*>(part.data()), part.size()*sizeof(last)) || file.gcount() > 0) {
		part.resize(file.gcount()/sizeof(last));
		for (const uint64_t p : part) {
			if (p > limit) return primes;
			primes.push_back(static_cast<uint32_t>(p));
		}
	}
	return primes;
}

std::vector<uint64_t> generatePrimeTable(const uint64_t limit) {
	return sievePrimes<uint64_t>(limit);
}

PrimeTable loadPrimeTable(const uint64_t limit) {
	const auto start(std::chrono::steady_clock::now());
	PrimeTable table;
	table.primes = readPrimes(limit);
	table.fromFile = !table.primes.empty();
	if (!table.fromFile) table.primes = sievePrimes<uint32_t>(limit);
	if (table.primes.size()%2 == 1) table.primes.pop_back();
	table.seconds = timeSince(start);
	return table;
}
}
