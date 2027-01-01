// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

// The table of the first primes. The primorial uses the first of them, and the sieves use the primes after them.
#pragma once
#include <cstdint>
#include <vector>

// The file in which GeneratePrimeTableFileUpTo saves a table for later starts. It contains the primes from 2, with 8
// bytes each.
inline constexpr char primeTableFile[]("PrimeTable64.bin");

namespace Core {
std::vector<uint64_t> generatePrimeTable(uint64_t limit); // The primes up to limit, for a limit below 2^34

struct PrimeTable {
	std::vector<uint32_t> primes;
	bool fromFile{false};
	double seconds{0.};
};
// Returns the primes up to `limit` (below 2^32). They are from the file if it contains enough primes. The number of
// primes is always even. If it would be odd, the last prime is not included.
PrimeTable loadPrimeTable(uint64_t limit);
}
