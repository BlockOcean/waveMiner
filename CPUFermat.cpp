// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

#include "CPUFermat.hpp"
#include <algorithm>
#include <cstring>
#if defined(__x86_64__)
#include <cpuid.h>
#endif

namespace CPUFermat {
static_assert(GMP_NUMB_BITS == 64, "the IFMA engine reads 64-bit GMP limbs");
constexpr uint64_t mask52((uint64_t(1) << 52) - 1);
constexpr uint32_t maxLimbs((maxIfmaBits + 4)/52);
constexpr uint32_t seedBits(6); // The seed 2^top*R mod n contains the 6 leading bits of the exponent

bool ifmaSupported() {
#if defined(__x86_64__)
	static const bool supported([] {
		unsigned int eax, ebx, ecx, edx;
		if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx) || !(ecx & (1U << 27))) // OSXSAVE
			return false;
		uint32_t xcr0Low, xcr0High;
		__asm__ volatile("xgetbv" : "=a"(xcr0Low), "=d"(xcr0High) : "c"(0));
		if ((xcr0Low & 0xE6) != 0xE6) // The operating system saves the SSE, AVX, opmask and both AVX-512 states
			return false;
		if (__get_cpuid_max(0, nullptr) < 7)
			return false;
		__cpuid_count(7, 0, eax, ebx, ecx, edx);
		return (ebx & (1U << 16)) && (ebx & (1U << 21)) && (ebx & (1U << 31)); // AVX512F, AVX512IFMA, AVX512VL
	}());
	return supported;
#else
	return false;
#endif
}

Engine best() {
	return ifmaSupported() ? Engine::IFMA : Engine::GMP;
}

const char* name(const Engine engine) {
	return engine == Engine::IFMA ? "IFMA" : "GMP";
}

static void gmpResidue(const mpz_class &n, mpz_class &residue) {
	static const mpz_class two(2);
	thread_local mpz_class exponent;
	mpz_sub_ui(exponent.get_mpz_t(), n.get_mpz_t(), 1);
	mpz_powm(residue.get_mpz_t(), two.get_mpz_t(), exponent.get_mpz_t(), n.get_mpz_t());
}

static void gmpTest(const mpz_class &n, mpz_class *residue, bool *probablePrime) {
	thread_local mpz_class r;
	gmpResidue(n, r);
	if (residue != nullptr) *residue = r;
	if (probablePrime != nullptr) *probablePrime = r == 1;
}

// Writes z as `limbs` limbs of 52 bits, with a stride of 8.
static void toLimbs52(const mpz_srcptr z, const uint32_t limbs, uint64_t *out) {
	const mp_limb_t *d(mpz_limbs_read(z));
	const size_t size(mpz_size(z));
	for (uint32_t j(0) ; j < limbs ; j++) {
		const uint32_t bit(52*j), w(bit >> 6), s(bit & 63);
		uint64_t v(w < size ? d[w] >> s : 0);
		if (s > 12 && w + 1 < size) v |= d[w + 1] << (64 - s);
		out[8*j] = v & mask52;
	}
}

static void fromLimbs52(const uint64_t *in, const uint32_t limbs, mpz_class &z) {
	const uint32_t words((52*limbs + 63)/64);
	mp_limb_t *d(mpz_limbs_write(z.get_mpz_t(), words));
	std::fill(d, d + words, 0);
	for (uint32_t j(0) ; j < limbs ; j++) {
		const uint32_t bit(52*j), w(bit >> 6), s(bit & 63);
		d[w] |= in[8*j] << s;
		if (s > 12) d[w + 1] |= in[8*j] >> (64 - s);
	}
	mpz_limbs_finish(z.get_mpz_t(), words);
}

static uint64_t negativeInverse52(const uint64_t n0) {
	uint64_t inverse(n0); // Correct in 3 bits for an odd n0. Each Newton step doubles the number of correct bits
	for (int i(0) ; i < 5 ; i++) inverse *= 2 - n0*inverse;
	return (0 - inverse) & mask52;
}

void runBatches(const mpz_class *numbers, const size_t count, mpz_class *residues, bool *probablePrimes, const Kernel kernel) {
	alignas(64) uint64_t n[8*maxLimbs], x[8*maxLimbs], nPrime[8];
	uint8_t exponentBits[maxIfmaBits];
	size_t lanes[8];
	uint32_t laneCount(0), batchLimbs(0);
	thread_local mpz_class exponent, top, seed;
	const auto flush([&] {
		uint32_t exponentBitsMax(0);
		for (uint32_t l(0) ; l < laneCount ; l++) {
			mpz_sub_ui(exponent.get_mpz_t(), numbers[lanes[l]].get_mpz_t(), 1);
			exponentBitsMax = std::max(exponentBitsMax, static_cast<uint32_t>(mpz_sizeinbase(exponent.get_mpz_t(), 2)));
		}
		const uint32_t bitCount(exponentBitsMax - std::min(seedBits, exponentBitsMax));
		std::memset(exponentBits, 0, bitCount);
		for (uint32_t l(0) ; l < laneCount ; l++) {
			const mpz_srcptr number(numbers[lanes[l]].get_mpz_t());
			toLimbs52(number, batchLimbs, n + l);
			nPrime[l] = negativeInverse52(mpz_getlimbn(number, 0));
			mpz_sub_ui(exponent.get_mpz_t(), number, 1);
			mpz_fdiv_q_2exp(top.get_mpz_t(), exponent.get_mpz_t(), bitCount);
			seed = 0;
			mpz_setbit(seed.get_mpz_t(), 52*batchLimbs + mpz_get_ui(top.get_mpz_t()));
			mpz_mod(seed.get_mpz_t(), seed.get_mpz_t(), number);
			toLimbs52(seed.get_mpz_t(), batchLimbs, x + l);
			const mp_limb_t *d(mpz_limbs_read(exponent.get_mpz_t()));
			const uint32_t bits(std::min(bitCount, static_cast<uint32_t>(64*mpz_size(exponent.get_mpz_t()))));
			for (uint32_t p(0) ; p < bits ; p++)
				exponentBits[p] |= ((d[p >> 6] >> (p & 63)) & 1) << l;
		}
		for (uint32_t l(laneCount) ; l < 8 ; l++) { // The unused lanes contain a copy of lane 0
			for (uint32_t j(0) ; j < batchLimbs ; j++) {
				n[8*j + l] = n[8*j];
				x[8*j + l] = x[8*j];
			}
			nPrime[l] = nPrime[0];
		}
		const Batch batch{batchLimbs, laneCount, bitCount, n, nPrime, x, exponentBits};
		const bool done(kernel(batch));
		for (uint32_t l(0) ; l < laneCount ; l++) {
			const size_t i(lanes[l]);
			if (!done)
				gmpTest(numbers[i], residues != nullptr ? &residues[i] : nullptr, probablePrimes != nullptr ? &probablePrimes[i] : nullptr);
			else {
				if (probablePrimes != nullptr) {
					bool one(x[l] == 1);
					for (uint32_t j(1) ; j < batchLimbs && one ; j++) one = x[8*j + l] == 0;
					probablePrimes[i] = one;
				}
				if (residues != nullptr) fromLimbs52(x + l, batchLimbs, residues[i]);
			}
		}
		laneCount = 0;
	});
	for (size_t i(0) ; i < count ; i++) {
		const mpz_srcptr number(numbers[i].get_mpz_t());
		const size_t bits(mpz_sizeinbase(number, 2));
		if (mpz_sgn(number) <= 0 || bits < 2 || bits > maxIfmaBits || mpz_even_p(number)) {
			gmpTest(numbers[i], residues != nullptr ? &residues[i] : nullptr, probablePrimes != nullptr ? &probablePrimes[i] : nullptr);
			continue;
		}
		const uint32_t limbs((bits + 4 + 51)/52); // R = 2^(52*limbs) > 16n
		if (laneCount > 0 && limbs != batchLimbs) flush();
		batchLimbs = limbs;
		lanes[laneCount++] = i;
		if (laneCount == 8) flush();
	}
	if (laneCount > 0) flush();
}

void test(const Engine engine, const mpz_class *numbers, const size_t count, bool *probablePrimes) {
	if (engine == Engine::IFMA && ifmaSupported())
		runBatches(numbers, count, nullptr, probablePrimes, ifmaKernel);
	else {
		for (size_t i(0) ; i < count ; i++)
			gmpTest(numbers[i], nullptr, &probablePrimes[i]);
	}
}

void residues(const Engine engine, const mpz_class *numbers, const size_t count, mpz_class *residues) {
	if (engine == Engine::IFMA && ifmaSupported())
		runBatches(numbers, count, residues, nullptr, ifmaKernel);
	else {
		for (size_t i(0) ; i < count ; i++)
			gmpResidue(numbers[i], residues[i]);
	}
}
}
