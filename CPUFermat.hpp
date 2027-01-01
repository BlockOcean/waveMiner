// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

#pragma once
#include <cstddef>
#include <cstdint>
#include <gmpxx.h>
#include <string>

// The Fermat test with base 2 on the CPU. n is a probable prime if 2^(n - 1) = 1 (mod n).
// The function mpz_powm of GMP tests one number at a time. The IFMA engine tests up to 8 numbers at the same time with
// AVX-512 IFMA (vpmadd52luq/vpmadd52huq). It uses a Montgomery exponentiation with 52-bit limbs.
namespace CPUFermat {
enum class Engine {GMP, IFMA};

// True if the CPU has AVX-512 F, VL and IFMA, and the operating system saves the AVX-512 registers.
bool ifmaSupported();
Engine best(); // IFMA if the CPU supports it, otherwise GMP
const char* name(Engine engine);
// The IFMA engine tests odd numbers of 2 to maxIfmaBits bits. GMP tests all other numbers.
constexpr uint32_t maxIfmaBits(52*40 - 4);

// Runs the Fermat test with base 2 for `count` odd numbers greater than 1. The numbers can have different sizes.
// probablePrimes[i] is true if 2^(numbers[i] - 1) = 1 (mod numbers[i]).
void test(Engine engine, const mpz_class *numbers, size_t count, bool *probablePrimes);
// Returns the residues 2^(n - 1) mod n, which the exactness check compares with GMP.
void residues(Engine engine, const mpz_class *numbers, size_t count, mpz_class *residues);

// Internal. A batch contains up to 8 numbers, each with `limbs` limbs of 52 bits. Limb j of lane l is at [8*j + l]. At
// the start, x contains the seed 2^top*R mod n. The IFMA kernel replaces it with the canonical residue 2^(n - 1) mod n.
// For p < bitCount, exponentBits[p] contains bit p of the exponent of each lane (bit l for lane l). The kernel uses
// 256-bit vectors if lanes <= 4. It returns false if it does not support the number of limbs or lanes.
struct Batch {
	uint32_t limbs, lanes, bitCount;
	const uint64_t *n, *nPrime; // nPrime[l] = -1/n mod 2^52
	uint64_t *x;
	const uint8_t *exponentBits;
};
bool ifmaKernel(const Batch &batch);
// Prepares the batches for a kernel and reads its results. The kernel is ifmaKernel, or the emulation in the exactness
// check. `residues` or `probablePrimes` can be null.
using Kernel = bool (*)(const Batch&);
void runBatches(const mpz_class *numbers, size_t count, mpz_class *residues, bool *probablePrimes, Kernel kernel);
}
