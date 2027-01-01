// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

// Compares the CPU Fermat engines with GMP. Each residue 2^(n - 1) mod n must be equal to the result of mpz_powm.
// The engines are:
// - emulated: the IFMA kernel with an emulation of vpmadd52luq and vpmadd52huq in plain C++, for all CPUs
// - ifma: the AVX-512 kernel, for CPUs with IFMA or for Intel SDE
// The numbers are:
// - numbers as in the miner, for both patterns
// - numbers of all sizes near a step of the 52-bit limbs, and the sizes of the network in steps of 1 bit
// - primes, and Mersenne and Fermat numbers (pseudoprimes to base 2, with the residue 1)
// - numbers whose limbs have extreme values
// The batches have 1 to 8 numbers of different sizes.
// --bench shows the microseconds for each test and engine, with one thread and with all threads. --info shows if the
// CPU supports IFMA.

#include "CPUFermat.hpp"
#include <algorithm>
#include <chrono>
#include <functional>
#include <memory>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <map>
#include <random>
#include <string>
#include <thread>
#include <vector>

#define CPUFERMAT_TARGET
#include "CPUFermatKernel.hpp"

namespace {
template <int W>
struct Emulated { // vpmadd52luq and vpmadd52huq in plain C++
	struct T {uint64_t v[W];};
	using Mask = uint8_t;
	static T zero() {return T{};}
	static T set1(const uint64_t v) {T r; for (int l(0) ; l < W ; l++) r.v[l] = v; return r;}
	static T load(const uint64_t *p) {T r; for (int l(0) ; l < W ; l++) r.v[l] = p[l]; return r;}
	static void store(uint64_t *p, const T x) {for (int l(0) ; l < W ; l++) p[l] = x.v[l];}
	static unsigned __int128 product(const uint64_t a, const uint64_t b) {
		return static_cast<unsigned __int128>(a & CPUFermatKernel::mask52)*(b & CPUFermatKernel::mask52);
	}
	static T lo(T acc, const T a, const T b) {for (int l(0) ; l < W ; l++) acc.v[l] += static_cast<uint64_t>(product(a.v[l], b.v[l])) & CPUFermatKernel::mask52; return acc;}
	static T hi(T acc, const T a, const T b) {for (int l(0) ; l < W ; l++) acc.v[l] += static_cast<uint64_t>(product(a.v[l], b.v[l]) >> 52); return acc;}
	static T add(T a, const T b) {for (int l(0) ; l < W ; l++) a.v[l] += b.v[l]; return a;}
	static T shr52(T a) {for (int l(0) ; l < W ; l++) a.v[l] >>= 52; return a;}
	static T and52(T a) {for (int l(0) ; l < W ; l++) a.v[l] &= CPUFermatKernel::mask52; return a;}
	static T doubled(T a, const Mask mask) {for (int l(0) ; l < W ; l++) if ((mask >> l) & 1) a.v[l] += a.v[l]; return a;}
	static Mask mask(const uint8_t bits) {return W == 8 ? bits : bits & ((1 << W) - 1);}
};

bool emulatedKernel(const CPUFermat::Batch &batch) {
	if (batch.limbs < 1 || batch.limbs > CPUFermatKernel::maxLimbs || batch.lanes < 1 || batch.lanes > 8)
		return false;
	if (batch.lanes <= 4)
		CPUFermatKernel::kernelTable<Emulated<4>>()[batch.limbs - 1](batch);
	else
		CPUFermatKernel::kernelTable<Emulated<8>>()[batch.limbs - 1](batch);
	return true;
}

struct Case {
	std::string family;
	std::vector<mpz_class> numbers;
};

std::mt19937_64 rng(0x5eed);
gmp_randclass gmpRandom(gmp_randinit_default);

mpz_class randomBits(const uint32_t bits) { // An odd number of exactly `bits` bits
	mpz_class n(gmpRandom.get_z_bits(bits));
	mpz_setbit(n.get_mpz_t(), bits - 1);
	mpz_setbit(n.get_mpz_t(), 0);
	return n;
}

mpz_class primorial(const uint32_t maxBits) { // The largest primorial with less than maxBits bits
	mpz_class p(1), q(2);
	while (mpz_sizeinbase(mpz_class(p*q).get_mpz_t(), 2) < maxBits) {
		p *= q;
		mpz_nextprime(q.get_mpz_t(), q.get_mpz_t());
	}
	return p;
}

const std::vector<std::vector<uint32_t>> patterns{{0, 2, 6, 8, 12, 18, 20}, {0, 2, 8, 12, 14, 18, 20}};

// Adds members of tuples as in the miner, n = base + primorial*f + offset + pattern member. A prime replaces every
// fourth n, so that members can also be prime.
void addConstellations(std::vector<Case> &cases, const uint32_t bits, const uint32_t count) {
	const mpz_class p(primorial(bits > 300 ? bits - 264 : bits/2));
	for (const auto &pattern : patterns) {
		Case c{"pattern" + std::to_string(pattern[2]) + "-" + std::to_string(bits) + "b", {}};
		mpz_class base(randomBits(bits));
		base -= base % p;
		base += 1; // Odd, because p is even
		for (uint32_t i(0) ; i < count ; i++) {
			mpz_class n(base + p*mpz_class(static_cast<unsigned long>(rng() % 1000000)));
			if (i % 4 == 0) mpz_nextprime(n.get_mpz_t(), n.get_mpz_t());
			for (const auto offset : pattern) {
				mpz_class member(n + offset);
				if (mpz_sizeinbase(member.get_mpz_t(), 2) == bits) c.numbers.push_back(member);
			}
		}
		cases.push_back(c);
	}
}

std::vector<Case> buildCases(const bool quick) {
	std::vector<Case> cases;
	const uint32_t maxBits(CPUFermat::maxIfmaBits);
	{ // All sizes up to 300 bits, then the largest and the smallest sizes for each number of limbs
		Case c{"sizes-small", {}};
		for (uint32_t bits(2) ; bits <= 300 ; bits++)
			for (int i(0) ; i < (quick ? 2 : 6) ; i++) c.numbers.push_back(randomBits(bits));
		cases.push_back(c);
		Case s{"limb-steps", {}};
		for (uint32_t limbs(1) ; limbs <= (maxBits + 4)/52 ; limbs++) {
			for (const int32_t d : {-5, -4, -3, -2, -1, 0, 1}) {
				const int64_t bits(52*static_cast<int64_t>(limbs) + d);
				if (bits < 2 || bits > static_cast<int64_t>(maxBits) + 1) continue;
				for (int i(0) ; i < (quick ? 3 : 10) ; i++) s.numbers.push_back(randomBits(static_cast<uint32_t>(bits)));
			}
		}
		cases.push_back(s);
	}
	{ // The sizes of the network in small steps, and larger sizes near the limits
		Case c{"network-sizes", {}};
		for (uint32_t bits(1000) ; bits <= 1400 ; bits += (quick ? 7 : 1))
			for (int i(0) ; i < (quick ? 2 : 8) ; i++) c.numbers.push_back(randomBits(bits));
		for (uint32_t bits : {1536U, 1600U, 1700U, 1793U, 1794U, 1795U, 1796U, 1800U, 1850U, 1900U, 2000U, 2048U, maxBits - 1, maxBits, maxBits + 1, maxBits + 60})
			for (int i(0) ; i < (quick ? 4 : 16) ; i++) c.numbers.push_back(randomBits(bits));
		cases.push_back(c);
	}
	for (const uint32_t bits : {1024U, 1100U, 1152U, 1153U, 1196U, 1197U, 1250U, 1350U, 1794U, 1795U, 2000U})
		addConstellations(cases, bits, quick ? 24 : 160);
	{ // Primes, which have the residue 1
		Case c{"primes", {}};
		for (const uint32_t bits : {64U, 127U, 128U, 521U, 1000U, 1152U, 1153U, 1200U, 1794U, 1795U, maxBits}) {
			mpz_class n(randomBits(bits));
			for (int i(0) ; i < (quick ? 4 : 12) ; i++) {
				mpz_nextprime(n.get_mpz_t(), n.get_mpz_t());
				if (mpz_sizeinbase(n.get_mpz_t(), 2) <= maxBits + 1) c.numbers.push_back(n);
			}
		}
		cases.push_back(c);
	}
	{ // Pseudoprimes to base 2, and limbs with extreme values
		Case c{"adversarial", {}};
		for (uint32_t k(2) ; k <= maxBits + 1 ; k += (quick ? 13 : 1)) {
			mpz_class m(1);
			m <<= k;
			c.numbers.push_back(m - 1); // Mersenne numbers. 2^(n - 1) = 1 (mod n) if k is prime
			c.numbers.push_back(m + 1);
			if (k > 3) c.numbers.push_back(m - 3);
		}
		for (uint32_t i(1) ; (1U << i) + 1 <= maxBits + 1 ; i++) { // Fermat numbers 2^(2^i) + 1, all with residue 1
			mpz_class f(1);
			f <<= (1U << i);
			c.numbers.push_back(f + 1);
		}
		for (uint32_t limbs(1) ; limbs <= (maxBits + 4)/52 ; limbs++) {
			const uint32_t top(52*limbs - 4); // The largest size for this number of limbs. R = 16*2^top
			mpz_class r(1);
			r <<= top;
			const mpz_class low52(mpz_class(1) << 52);
			for (const mpz_class &n : {mpz_class(r - 1), mpz_class(r - low52 + 1), mpz_class(r/2 + 1), mpz_class(r/2 + low52 - 1), mpz_class((r - 1) - (r - 1) % low52 + 1)})
				if (n > 2 && mpz_odd_p(n.get_mpz_t())) c.numbers.push_back(n);
			// nPrime is 2^52 - 1 for n = 1 mod 2^52, and 1 for n = -1 mod 2^52.
			for (int i(0) ; i < (quick ? 2 : 6) ; i++) {
				mpz_class n(randomBits(top));
				n -= n % low52;
				c.numbers.push_back(n + 1);
				c.numbers.push_back(n - 1);
			}
			for (int i(0) ; i < (quick ? 2 : 6) ; i++) { // Alternates between 52 zero bits and 52 one bits
				mpz_class n(0);
				for (uint32_t j(0) ; j < limbs ; j++)
					if ((j + i) % 2 == 0) n += (low52 - 1) << (52*j);
				n >>= 4;
				if (n > 2) c.numbers.push_back(n | 1);
			}
		}
		cases.push_back(c);
	}
	return cases;
}

// Compares the residues of all cases with GMP. It tests the numbers of each case in groups of 1 to 17, and then all of
// them again in random order. Returns the number of errors.
using Runner = std::function<void(const mpz_class*, size_t, mpz_class*)>;
uint64_t check(const std::string &engineName, const Runner &run, const std::vector<Case> &cases, const std::map<std::string, std::vector<mpz_class>> &expected, uint64_t &tested) {
	uint64_t errors(0);
	for (const auto &c : cases) {
		std::vector<mpz_class> got(c.numbers.size());
		size_t done(0);
		uint32_t size(1);
		while (done < c.numbers.size()) { // Groups of 1, 2, ... 17 numbers, for batches with every number of lanes
			const size_t chunk(std::min<size_t>(size, c.numbers.size() - done));
			run(&c.numbers[done], chunk, &got[done]);
			done += chunk;
			size = size % 17 + 1;
		}
		std::vector<mpz_class> mixed(c.numbers);
		std::shuffle(mixed.begin(), mixed.end(), rng);
		const std::vector<mpz_class> &want(expected.at(c.family));
		for (size_t i(0) ; i < c.numbers.size() ; i++) {
			if (got[i] != want[i]) {
				if (errors < 10)
					std::cout << engineName << " MISMATCH " << c.family << " n = " << c.numbers[i].get_str(16) << ": got " << got[i].get_str(16) << ", GMP " << want[i].get_str(16) << std::endl;
				errors++;
			}
		}
		tested += c.numbers.size();
		// The same numbers in one call and in random order, so that a batch has numbers of different sizes.
		std::vector<mpz_class> gotMixed(mixed.size());
		run(mixed.data(), mixed.size(), gotMixed.data());
		for (size_t i(0) ; i < mixed.size() ; i++) {
			mpz_class r;
			const mpz_class e(mixed[i] - 1);
			mpz_powm(r.get_mpz_t(), mpz_class(2).get_mpz_t(), e.get_mpz_t(), mixed[i].get_mpz_t());
			if (gotMixed[i] != r) {
				if (errors < 10)
					std::cout << engineName << " MISMATCH (mixed) " << c.family << " n = " << mixed[i].get_str(16) << std::endl;
				errors++;
			}
		}
		tested += mixed.size();
	}
	return errors;
}

// Also verifies the results of CPUFermat::test, the function that the miner uses, for one engine.
uint64_t checkBooleans(const CPUFermat::Engine engine, const std::vector<Case> &cases, const std::map<std::string, std::vector<mpz_class>> &expected, uint64_t &tested) {
	uint64_t errors(0);
	for (const auto &c : cases) {
		std::unique_ptr<bool[]> got(new bool[c.numbers.size()]);
		CPUFermat::test(engine, c.numbers.data(), c.numbers.size(), got.get());
		const auto &want(expected.at(c.family));
		for (size_t i(0) ; i < c.numbers.size() ; i++) {
			if (got[i] != (want[i] == 1)) {
				if (errors < 10)
					std::cout << CPUFermat::name(engine) << " TEST MISMATCH " << c.family << " n = " << c.numbers[i].get_str(16) << std::endl;
				errors++;
			}
		}
		tested += c.numbers.size();
	}
	return errors;
}

int bench(const std::vector<uint32_t> &sizes, const double seconds, const uint32_t threads) {
	std::cout << "Microseconds per Fermat test (lower is better), " << threads << " thread(s):" << std::endl;
	for (const uint32_t bits : sizes) {
		std::vector<mpz_class> numbers;
		mpz_class base(randomBits(bits));
		for (int i(0) ; i < 64 ; i++) numbers.push_back(base + 2*i);
		std::cout << "  " << bits << " bits:";
		for (const auto engine : {CPUFermat::Engine::GMP, CPUFermat::Engine::IFMA}) {
			if (engine == CPUFermat::Engine::IFMA && !CPUFermat::ifmaSupported()) {
				std::cout << " IFMA n/a";
				continue;
			}
			std::vector<uint64_t> counts(threads, 0);
			std::vector<std::thread> workers;
			const auto start(std::chrono::steady_clock::now());
			for (uint32_t t(0) ; t < threads ; t++) {
				workers.emplace_back([&, t] {
					bool results[64];
					while (std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() < seconds) {
						CPUFermat::test(engine, numbers.data(), numbers.size(), results);
						counts[t] += numbers.size();
					}
				});
			}
			for (auto &w : workers) w.join();
			const double elapsed(std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
			uint64_t total(0);
			for (const auto c : counts) total += c;
			std::printf(" %s %.1f us (%.0f tests/s)", CPUFermat::name(engine), 1e6*elapsed*threads/static_cast<double>(total), static_cast<double>(total)/elapsed);
		}
		std::cout << std::endl;
	}
	return 0;
}
}

int main(int argc, char **argv) {
	bool quick(false), requireIfma(false), emulated(true), benchMode(false), info(false);
	uint32_t threads(std::thread::hardware_concurrency());
	double seconds(3.);
	std::vector<uint32_t> sizes{1152, 1250, 1794};
	for (int i(1) ; i < argc ; i++) {
		const std::string a(argv[i]);
		if (a == "--quick") quick = true;
		else if (a == "--require-ifma") requireIfma = true;
		else if (a == "--no-emulated") emulated = false;
		else if (a == "--bench") benchMode = true;
		else if (a == "--info") info = true;
		else if (a == "--threads" && i + 1 < argc) threads = std::stoul(argv[++i]);
		else if (a == "--seconds" && i + 1 < argc) seconds = std::stod(argv[++i]);
		else if (a == "--sizes" && i + 1 < argc) {
			sizes.clear();
			std::string list(argv[++i]);
			for (size_t p(0) ; p < list.size() ;) {
				const size_t q(list.find(',', p));
				sizes.push_back(std::stoul(list.substr(p, q - p)));
				p = q == std::string::npos ? list.size() : q + 1;
			}
		}
		else {
			std::cerr << "Usage: cpu-fermat-check [--quick] [--require-ifma] [--no-emulated] | --info | --bench [--threads n] [--seconds s] [--sizes a,b]" << std::endl;
			return 2;
		}
	}
	std::cout << "AVX-512 IFMA: " << (CPUFermat::ifmaSupported() ? "supported" : "not supported") << " on this CPU" << std::endl;
	if (info) return 0;
	if (benchMode) {
		bench(sizes, seconds, 1);
		if (threads > 1) bench(sizes, seconds, threads);
		return 0;
	}
	if (requireIfma && !CPUFermat::ifmaSupported()) {
		std::cout << "FAIL: --require-ifma, but this CPU has no AVX-512 IFMA" << std::endl;
		return 1;
	}
	const auto start(std::chrono::steady_clock::now());
	const std::vector<Case> cases(buildCases(quick));
	std::map<std::string, std::vector<mpz_class>> expected;
	uint64_t numbers(0);
	for (const auto &c : cases) {
		auto &e(expected[c.family]);
		for (const auto &n : c.numbers) {
			mpz_class r;
			const mpz_class exponent(n - 1);
			mpz_powm(r.get_mpz_t(), mpz_class(2).get_mpz_t(), exponent.get_mpz_t(), n.get_mpz_t());
			e.push_back(r);
		}
		numbers += c.numbers.size();
	}
	uint64_t ones(0);
	for (const auto &e : expected) for (const auto &r : e.second) ones += r == 1;
	std::cout << cases.size() << " cases, " << numbers << " numbers (" << ones << " with residue 1)" << std::endl;
	uint64_t errors(0);
	if (emulated) {
		uint64_t tested(0);
		const uint64_t e(check("emulated", [](const mpz_class *n, size_t count, mpz_class *r) {CPUFermat::runBatches(n, count, r, nullptr, emulatedKernel);}, cases, expected, tested));
		std::cout << "emulated IFMA kernel: " << tested << " residues, " << e << " mismatches" << std::endl;
		errors += e;
	}
	if (CPUFermat::ifmaSupported()) {
		uint64_t tested(0);
		uint64_t e(check("ifma", [](const mpz_class *n, size_t count, mpz_class *r) {CPUFermat::residues(CPUFermat::Engine::IFMA, n, count, r);}, cases, expected, tested));
		e += checkBooleans(CPUFermat::Engine::IFMA, cases, expected, tested);
		std::cout << "AVX-512 IFMA kernel: " << tested << " residues and tests, " << e << " mismatches" << std::endl;
		errors += e;
	}
	else
		std::cout << "AVX-512 IFMA kernel: not run (no IFMA on this CPU)" << std::endl;
	{
		uint64_t tested(0);
		const uint64_t e(checkBooleans(CPUFermat::Engine::GMP, cases, expected, tested));
		std::cout << "GMP engine: " << tested << " tests, " << e << " mismatches" << std::endl;
		errors += e;
	}
	std::cout << (errors == 0 ? "PASS" : "FAIL") << " (" << std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count() << " s)" << std::endl;
	return errors == 0 ? 0 : 1;
}
