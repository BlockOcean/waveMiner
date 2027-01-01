// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

// Compares the CPU sieve (CPUSieve) with plain GMP arithmetic.
//   (default)  Verifies every position of every offset. The test uses several geometries of the sieve, several jobs,
//              both patterns with 7 members, and all vector instruction sets of the CPU. The bitmaps of the sieve must
//              be equal to those of the reference (CPUSieve::reference, which uses mpz for one prime at a time). For
//              some positions, the test also calculates the gcd with the product of the sieving primes.
//   --bench    Measures the time of the steps with the sizes for mining. The options are --limit (of the prime table,
//              default 2^32), --bits (21), --segments (128), --offsets (3), --threads (all) and
//              --isa base|avx|avx2|avx512.
#include "CPUSieve.hpp"
#include <algorithm>
#include <chrono>
#include <cstring>
#include <iostream>
#include <map>
#include <mutex>
#include <random>
#include <thread>

namespace {
const std::vector<uint64_t> offsets7a{114023297140211ULL, 114189340938131ULL, 114355384736051ULL, 114521428533971ULL, 145799289681161ULL, 145844141558231ULL, 145888993435301ULL, 145933845312371ULL, 220452326319761ULL, 220469307413891ULL};
const std::vector<uint64_t> offsets7b{226193845148639ULL, 226374233346629ULL, 226554621544619ULL, 226735009742609ULL, 301570107719129ULL, 301713410008259ULL, 301856712297389ULL, 302000014586519ULL, 443216221842839ULL, 443355092154419ULL};
const std::vector<uint64_t> pattern7a{0, 2, 6, 8, 12, 18, 20}, pattern7b{0, 2, 8, 12, 14, 18, 20};

double since(const std::chrono::steady_clock::time_point t) {return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();}

std::vector<uint32_t> primesTo(const uint64_t limit) { // The sieve of Eratosthenes for odd numbers, in segments
	std::vector<uint32_t> primes{2};
	const uint64_t root(static_cast<uint64_t>(std::sqrt(static_cast<double>(limit))) + 1);
	std::vector<uint8_t> small(root + 1, 1);
	std::vector<uint32_t> base;
	for (uint64_t i(3) ; i <= root ; i += 2) {
		if (!small[i]) continue;
		base.push_back(static_cast<uint32_t>(i));
		for (uint64_t m(i*i) ; m <= root ; m += 2*i) small[m] = 0;
	}
	constexpr uint64_t window(uint64_t(1) << 24);
	std::vector<uint8_t> composite(window);
	for (uint64_t low(3) ; low < limit ; low += 2*window) { // The odd numbers low, low + 2, ...
		std::fill(composite.begin(), composite.end(), 0);
		const uint64_t high(std::min(limit, low + 2*window));
		for (const uint64_t q : base) {
			if (q*q >= high) break;
			uint64_t m(std::max(q*q, (low + q - 1)/q*q));
			if (!(m & 1)) m += q;
			for ( ; m < high ; m += 2*q) composite[(m - low)/2] = 1;
		}
		for (uint64_t x(low) ; x < high ; x += 2) {
			if (!composite[(x - low)/2]) primes.push_back(static_cast<uint32_t>(x));
		}
	}
	return primes;
}

struct Table {
	std::vector<uint32_t> primes, inverses;
	mpz_class primorial;
	uint64_t first{0};
};

Table makeTable(const uint64_t limit, const uint32_t primorialPrime, const uint32_t threads) {
	Table t;
	t.primes = primesTo(limit);
	t.primorial = 1;
	while (t.first < t.primes.size() && t.primes[t.first] <= primorialPrime) t.primorial *= t.primes[t.first++];
	t.inverses.assign(t.primes.size(), 0);
	std::vector<std::thread> workers;
	for (uint32_t w(0) ; w < threads ; w++) {
		workers.emplace_back([&, w] {
			mpz_class inverse, prime;
			const uint64_t n(t.primes.size() - t.first), from(t.first + n*w/threads), to(t.first + n*(w + 1)/threads);
			for (uint64_t i(from) ; i < to ; i++) {
				prime = t.primes[i];
				mpz_invert(inverse.get_mpz_t(), t.primorial.get_mpz_t(), prime.get_mpz_t());
				t.inverses[i] = static_cast<uint32_t>(mpz_get_ui(inverse.get_mpz_t()));
			}
		});
	}
	for (auto &worker : workers) worker.join();
	return t;
}

std::vector<CPUSieve::ISA> isas() {
	std::vector<CPUSieve::ISA> list;
	for (const auto isa : {CPUSieve::ISA::Base, CPUSieve::ISA::AVX, CPUSieve::ISA::AVX2, CPUSieve::ISA::AVX512}) {
		CPUSieve::Engine engine;
		CPUSieve::Setup setup;
		static const std::vector<uint32_t> primes{3, 5}, inverses{1, 1};
		setup.primes = primes.data(); setup.inverses = inverses.data(); setup.first = 0; setup.count = 2;
		setup.offsets = {0}; setup.members = {0}; setup.sieveBits = 10; setup.segments = 1; setup.isa = isa;
		std::string error;
		if (engine.init(setup, error)) list.push_back(isa);
	}
	return list;
}

// Runs all tasks of a job on `threads` threads, in random order for each step. Returns the complete bitmap of each
// offset.
std::vector<std::vector<uint64_t>> runJob(CPUSieve::Engine &engine, const CPUSieve::Setup &setup, const mpz_class &M, const uint32_t threads, std::mt19937_64 &random, bool *fast = nullptr) {
	std::atomic<bool> current(true);
	const bool fastRemainders(engine.beginJob(M));
	if (fast != nullptr) *fast = fastRemainders;
	const auto parallel([&](const uint32_t tasks, const auto &run) {
		std::vector<uint32_t> order(tasks);
		for (uint32_t i(0) ; i < tasks ; i++) order[i] = i;
		std::shuffle(order.begin(), order.end(), random);
		std::atomic<uint32_t> next(0);
		std::vector<std::thread> workers;
		for (uint32_t w(0) ; w < threads ; w++) {
			workers.emplace_back([&] {
				for (uint32_t i ; (i = next++) < tasks ; ) run(order[i]);
			});
		}
		for (auto &worker : workers) worker.join();
	});
	parallel(engine.remainderTasks(), [&](const uint32_t task) {engine.remainders(task, current);});
	parallel(engine.presieveTasks(), [&](const uint32_t task) {engine.presieve(task, current);});
	const uint64_t S(uint64_t(1) << setup.sieveBits), words(S/64);
	std::vector<std::vector<uint64_t>> bitmaps(setup.offsets.size(), std::vector<uint64_t>(words*setup.segments));
	parallel(static_cast<uint32_t>(setup.offsets.size()), [&](const uint32_t j) {
		for (uint32_t s(0) ; s < setup.segments ; s++) engine.sieve(j, s, bitmaps[j].data() + s*words);
	});
	return bitmaps;
}

// Creates a table with selected primes for the tests with wide primes. Each entry of `runs` is a start and a number of
// primes from there (mpz_nextprime). The primes are sorted, larger than those of the primorial, and less than 2^32.
Table sparseTable(const std::vector<std::pair<uint64_t, uint32_t>> &runs) {
	Table t;
	t.primes = primesTo(752);
	t.first = t.primes.size();
	t.primorial = 1;
	for (const auto p : t.primes) t.primorial *= p;
	std::vector<uint32_t> chosen;
	mpz_class x;
	for (const auto &run : runs) {
		x = static_cast<unsigned long>(run.first >> 32);
		x <<= 32;
		x += static_cast<unsigned long>(run.first & 0xFFFFFFFFULL);
		for (uint32_t i(0) ; i < run.second ; i++) {
			mpz_nextprime(x.get_mpz_t(), x.get_mpz_t());
			if (mpz_sizeinbase(x.get_mpz_t(), 2) > 32) break;
			chosen.push_back(static_cast<uint32_t>(mpz_get_ui(x.get_mpz_t())));
		}
	}
	std::sort(chosen.begin(), chosen.end());
	chosen.erase(std::unique(chosen.begin(), chosen.end()), chosen.end());
	for (const auto p : chosen) if (p > 751) t.primes.push_back(p);
	t.inverses.assign(t.primes.size(), 0);
	mpz_class inverse, prime;
	for (size_t i(t.first) ; i < t.primes.size() ; i++) {
		prime = t.primes[i];
		mpz_invert(inverse.get_mpz_t(), t.primorial.get_mpz_t(), prime.get_mpz_t());
		t.inverses[i] = static_cast<uint32_t>(mpz_get_ui(inverse.get_mpz_t()));
	}
	return t;
}

struct Geometry {uint32_t bits, segments, offsetsPerTask, tasks, offsets; uint64_t bucketLimit; uint32_t subBlockBits = 17, midBlockBits = 20;};

struct Totals {uint64_t positions{0}, direct{0}, failures{0}, fastJobs{0}, slowJobs{0};};

// Runs `jobs` through an engine with this table, geometry, pattern and instruction set, and compares every position
// with the reference. If there is a sievingProduct, it also verifies some positions of offset 0 of the first job with a
// gcd.
bool check(const Table &table, const Geometry &geometry, const size_t pattern, const CPUSieve::ISA isa, const std::vector<mpz_class> &jobs, const mpz_class *sievingProduct, std::mt19937_64 &random, Totals &totals) {
	CPUSieve::Setup setup;
	setup.primes = table.primes.data();
	setup.inverses = table.inverses.data();
	setup.first = table.first;
	setup.count = table.primes.size();
	const auto &offsets(pattern == 0 ? offsets7a : offsets7b);
	setup.offsets.assign(offsets.begin(), offsets.begin() + geometry.offsets);
	// The differences between the offsets can then also be negative.
	if (geometry.offsets == 5) std::reverse(setup.offsets.begin(), setup.offsets.end());
	setup.members = pattern == 0 ? pattern7a : pattern7b;
	setup.sieveBits = geometry.bits;
	setup.segments = geometry.segments;
	setup.primorial = table.primorial;
	setup.maxDigits = 38;
	setup.offsetsPerTask = geometry.offsetsPerTask;
	setup.tasksWanted = geometry.tasks;
	setup.bucketLimit = geometry.bucketLimit;
	setup.subBlockBits = geometry.subBlockBits;
	setup.midBlockBits = geometry.midBlockBits;
	setup.threads = 4;
	setup.isa = isa;
	CPUSieve::Engine engine;
	std::string error;
	if (!engine.init(setup, error)) {
		std::cout << "FAIL init: " << error << std::endl;
		totals.failures++;
		return false;
	}
	const uint64_t F((uint64_t(1) << setup.sieveBits)*setup.segments);
	bool ok(true);
	for (size_t job(0) ; job < jobs.size() ; job++) {
		if (job == 1) { // The data of an interrupted job must not change the next job
			std::atomic<bool> stopped(false), running(true);
			engine.beginJob(jobs[0] + 2*table.primorial);
			for (uint32_t t(0) ; t < engine.remainderTasks() ; t++) engine.remainders(t, stopped);
			for (uint32_t t(0) ; t < engine.presieveTasks()/2 ; t++) engine.presieve(t, running);
		}
		bool fast(false);
		const auto bitmaps(runJob(engine, setup, jobs[job], 3, random, &fast));
		(fast ? totals.fastJobs : totals.slowJobs)++;
		std::vector<std::vector<uint64_t>> expected;
		CPUSieve::reference(setup, table.primorial, jobs[job], expected);
		for (size_t j(0) ; j < setup.offsets.size() ; j++) {
			uint64_t wrong(0), firstWrong(UINT64_MAX);
			for (uint64_t w(0) ; w < F/64 ; w++) {
				const uint64_t diff(bitmaps[j][w] ^ expected[j][w]);
				if (!diff) continue;
				wrong += static_cast<uint64_t>(__builtin_popcountll(diff));
				firstWrong = std::min(firstWrong, 64*w + static_cast<uint64_t>(__builtin_ctzll(diff)));
			}
			totals.positions += F;
			if (wrong) {
				ok = false;
				totals.failures++;
				std::cout << "MISMATCH " << CPUSieve::name(isa) << " pattern " << pattern << " bits " << geometry.bits << " segments " << geometry.segments
				          << " job " << job << " offset " << j << ": " << wrong << " positions, first " << firstWrong << std::endl;
			}
		}
		if (sievingProduct == nullptr || job != 0) continue;
		// Verifies candidates and random positions of offset 0 directly, with the gcd of each member and the product of
		// the sieving primes.
		std::vector<uint64_t> sample;
		for (uint64_t f(0) ; f < F && sample.size() < 40 ; f++) {
			if (!((bitmaps[0][f >> 6] >> (f & 63)) & 1)) sample.push_back(f);
		}
		for (int r(0) ; r < 40 ; r++) sample.push_back(random() % F);
		mpz_class n, g;
		for (const uint64_t f : sample) {
			bool divisible(false);
			for (const uint64_t c : setup.members) {
				n = static_cast<unsigned long>(setup.offsets[0] >> 32);
				n <<= 32;
				n += static_cast<unsigned long>(setup.offsets[0] & 0xFFFFFFFFULL);
				n += static_cast<unsigned long>(c);
				n += jobs[job];
				n += table.primorial*static_cast<unsigned long>(f);
				mpz_gcd(g.get_mpz_t(), n.get_mpz_t(), sievingProduct->get_mpz_t());
				divisible = divisible || g != 1;
			}
			totals.direct++;
			if (divisible != (((bitmaps[0][f >> 6] >> (f & 63)) & 1) != 0)) {
				ok = false;
				totals.failures++;
				std::cout << "DIRECT MISMATCH " << CPUSieve::name(isa) << " pattern " << pattern << " position " << f << std::endl;
			}
		}
	}
	return ok;
}

int exactness(const bool quick, const std::string &only) {
	const uint64_t limit(quick ? uint64_t(1) << 20 : uint64_t(1) << 22);
	const auto start(std::chrono::steady_clock::now());
	const Table table(makeTable(limit, 751, std::max(1U, std::thread::hardware_concurrency())));
	mpz_class sievingProduct(1); // For the direct verification
	for (uint64_t i(table.first) ; i < table.primes.size() ; i++) sievingProduct *= table.primes[i];
	std::cout << "Prime table to " << limit << ": " << table.primes.size() << " primes, primorial " << table.primes[table.first - 1] << "# ("
	          << mpz_sizeinbase(table.primorial.get_mpz_t(), 2) << " bits), " << since(start) << " s" << std::endl;
	auto list(isas());
	if (!only.empty()) { // --isa base|avx|avx2|avx512 selects only one
		const CPUSieve::ISA wanted(only == "avx512" ? CPUSieve::ISA::AVX512 : only == "avx2" ? CPUSieve::ISA::AVX2 : only == "avx" ? CPUSieve::ISA::AVX : CPUSieve::ISA::Base);
		const bool found(std::find(list.begin(), list.end(), wanted) != list.end());
		list.clear();
		if (found) list.push_back(wanted);
		else {
			std::cout << "FAIL: this CPU does not have " << CPUSieve::name(wanted) << std::endl;
			return 1;
		}
	}
	std::cout << "Instruction sets:";
	for (const auto isa : list) std::cout << " " << CPUSieve::name(isa);
	std::cout << std::endl;
	// The geometries test small, bucket and far primes. One geometry has only 1 segment, thus it has no bucket primes.
	// In another geometry, the last segment ends at the limit of the prime table. In some geometries, the number of
	// offsets is not a multiple of the offsets for each task.
	const std::vector<Geometry> geometries{{12, 64, 4, 16, 6, 0}, {10, 300, 3, 7, 5, 0}, {14, 1, 8, 4, 3, 0}, {11, 2048, 1, 33, 2, 0}, {12, 64, 4, 16, 3, 1 << 14}, {10, 300, 2, 9, 2, 1 << 10}, {14, 64, 8, 12, 4, 0}, {14, 64, 8, 12, 3, 0, 11}, {13, 100, 4, 10, 2, 1 << 15, 10}, {14, 64, 4, 12, 2, 0, 10, 12}};
	// The wide primes go up to the largest prime below 2^32, with some primes of each class, and with primes just below
	// and above 2^31. With F = 2^28, the primes above 2^31 are far primes. With F = 2^32, they are bucket primes, and
	// their next hits can be above 2^32.
	const Table wide(sparseTable({{757, 12}, {(uint64_t(1) << 16) - 300, 40}, {(uint64_t(1) << 24) + 7, 200}, {(uint64_t(1) << 28) - 2000, 100},
		{(uint64_t(1) << 30) + 12345, 300}, {(uint64_t(1) << 31) - 40000, 4000}, {4294967291ULL - 90000, 5000}}));
	const Geometry wideFar{16, 4096, 4, 24, 4, 0}, wideBucket{20, 4096, 2, 12, 1, 0};
	std::cout << "Wide table: " << wide.primes.size() - wide.first << " primes from " << wide.primes[wide.first] << " to " << wide.primes.back() << std::endl;
	std::mt19937_64 random(12345);
	gmp_randclass gmpRandom(gmp_randinit_default);
	gmpRandom.seed(777);
	Totals totals;
	for (const auto isa : list) {
		for (size_t pattern(0) ; pattern < 2 ; pattern++) {
			for (const auto &geometry : geometries) {
				if (quick && geometry.segments > 300) continue;
				// If M is a multiple of P, the engine calculates the remainders quickly from k = M/P. Otherwise, it
				// uses GMP. All geometries have these jobs:
				// - M is a multiple of P near 2^1152, as in mining.
				// - M is P*k, and k has exactly maxDigits digits in which all bits are 1.
				// - M is short and not a multiple of P.
				// The geometries with segments of 2^12 positions also have these jobs:
				// - k has one digit more than maxDigits.
				// - All bits of M are 1, and M is not a multiple of P.
				// - k has maxDigits - 1 digits.
				// - M is 0.
				std::vector<mpz_class> jobs;
				mpz_class target(gmpRandom.get_z_bits(1150));
				target |= mpz_class(1) << 1150;
				jobs.push_back(target + table.primorial - target % table.primorial);
				jobs.push_back(table.primorial*((mpz_class(1) << (32*38)) - 1));
				jobs.push_back(gmpRandom.get_z_bits(70) + 1);
				if (geometry.bits == 12) {
					jobs.push_back(table.primorial*(mpz_class(1) << (32*38 + 5)));
					jobs.push_back((mpz_class(1) << (32*38)) - 1);
					jobs.push_back(table.primorial*((mpz_class(1) << (32*37)) - 12345));
					jobs.push_back(0);
				}
				check(table, geometry, pattern, isa, jobs, &sievingProduct, random, totals);
			}
			// The jobs for the wide primes are:
			// - M is as in mining.
			// - k = M/P is 0 mod a prime above 2^31 (A_p = 0).
			// - For the largest prime, the first member of offset 0 has a hit at f = 0.
			// - All bits of M are 1, so that GMP calculates the remainders.
			const uint32_t big(wide.primes[wide.primes.size() - 2]), last(wide.primes.back());
			const auto &offsets(pattern == 0 ? offsets7a : offsets7b);
			mpz_class o0(static_cast<unsigned long>(offsets[0] >> 32));
			o0 <<= 32;
			o0 += static_cast<unsigned long>(offsets[0] & 0xFFFFFFFFULL);
			std::vector<mpz_class> jobs;
			mpz_class target(gmpRandom.get_z_bits(1150));
			target |= mpz_class(1) << 1150;
			jobs.push_back(target + wide.primorial - target % wide.primorial);
			jobs.push_back(wide.primorial*big*mpz_class(gmpRandom.get_z_bits(80)));
			{ // P*k + o0 = 0 mod last, thus k = -o0/P mod last, plus a multiple of last
				mpz_class inverse, prime(last), k;
				mpz_invert(inverse.get_mpz_t(), wide.primorial.get_mpz_t(), prime.get_mpz_t());
				k = (prime - o0 % prime)*inverse % prime + prime*mpz_class(gmpRandom.get_z_bits(80));
				jobs.push_back(wide.primorial*k);
			}
			jobs.push_back((mpz_class(1) << (32*38)) - 1);
			mpz_class wideProduct(1);
			for (uint64_t i(wide.first) ; i < wide.primes.size() ; i++) wideProduct *= wide.primes[i];
			check(wide, wideFar, pattern, isa, jobs, &wideProduct, random, totals);
			if (!quick && pattern == 0) {
				jobs.resize(2);
				check(wide, wideBucket, pattern, isa, jobs, nullptr, random, totals);
			}
		}
		std::cout << CPUSieve::name(isa) << ": done, " << since(start) << " s" << std::endl;
	}
	std::cout << totals.positions << " positions checked against the reference, " << totals.direct << " directly, " << totals.failures << " mismatches (jobs: "
	          << totals.fastJobs << " with fast remainders, " << totals.slowJobs << " with GMP's)" << std::endl;
	if (!totals.fastJobs || !totals.slowJobs) {
		std::cout << "FAIL: both remainder paths must be checked" << std::endl;
		totals.failures++;
	}
	std::cout << (totals.failures ? "FAIL" : "PASS") << " (" << since(start) << " s)" << std::endl;
	return totals.failures ? 1 : 0;
}

int bench(const std::map<std::string, std::string> &options) {
	const auto get([&](const std::string &key, const uint64_t fallback) {
		const auto it(options.find(key));
		return it == options.end() ? fallback : std::stoull(it->second, nullptr, 0);
	});
	const uint64_t limit(get("limit", uint64_t(1) << 32) - 1);
	const uint32_t threads(static_cast<uint32_t>(get("threads", std::thread::hardware_concurrency())));
	auto start(std::chrono::steady_clock::now());
	const Table table(makeTable(limit, 751, threads));
	std::cout << "Table: " << table.primes.size() << " primes to " << limit << " (" << since(start) << " s)" << std::endl;
	std::vector<uint32_t> bitsList; // --bits 20,21,22 runs each value. F = 2^28 without --segments
	{
		const auto it(options.find("bits"));
		std::string list(it == options.end() ? "21" : it->second);
		for (size_t at(0) ; at < list.size() ; ) {
			const size_t comma(list.find(',', at));
			bitsList.push_back(static_cast<uint32_t>(std::stoul(list.substr(at, comma - at))));
			at = comma == std::string::npos ? list.size() : comma + 1;
		}
	}
	for (const uint32_t bits : bitsList) {
	CPUSieve::Setup setup;
	setup.primes = table.primes.data();
	setup.inverses = table.inverses.data();
	setup.first = table.first;
	setup.count = table.primes.size();
	const uint32_t W(static_cast<uint32_t>(get("offsets", 3)));
	for (uint32_t j(0) ; j < W ; j++) setup.offsets.push_back(offsets7a[j % offsets7a.size()] + (j/offsets7a.size())*1000000007ULL);
	setup.members = pattern7a;
	setup.sieveBits = bits;
	setup.segments = static_cast<uint32_t>(get("segments", (uint64_t(1) << 28) >> bits));
	std::cout << "=== SieveBits " << bits << ", " << setup.segments << " segments" << std::endl;
	setup.primorial = table.primorial;
	setup.maxDigits = 6;
	setup.offsetsPerTask = static_cast<uint32_t>(get("group", 4));
	setup.bucketLimit = get("bucket-limit", 0);
	setup.subBlockBits = static_cast<uint32_t>(get("sub", 17));
	setup.midBlockBits = static_cast<uint32_t>(get("mid", 20));
	setup.tasksWanted = 4*threads;
	setup.threads = threads;
	if (options.count("isa")) {
		const std::string isa(options.at("isa"));
		setup.isa = isa == "avx512" ? CPUSieve::ISA::AVX512 : isa == "avx2" ? CPUSieve::ISA::AVX2 : isa == "avx" ? CPUSieve::ISA::AVX : CPUSieve::ISA::Base;
	}
	CPUSieve::Engine engine;
	std::string error;
	start = std::chrono::steady_clock::now();
	if (!engine.init(setup, error)) {std::cout << "init: " << error << std::endl; return 1;}
	std::cout << "Init " << since(start) << " s: " << engine.describe() << std::endl;
	gmp_randclass gmpRandom(gmp_randinit_default);
	gmpRandom.seed(99);
	const uint64_t S(uint64_t(1) << setup.sieveBits), F(S*setup.segments), words(S/64);
	const int jobs(static_cast<int>(get("jobs", 2)));
	std::array<double, 3> lastSplit{}; // The sieve times of the engine before this job
	for (int job(0) ; job < jobs ; job++) {
		mpz_class target(gmpRandom.get_z_bits(1150));
		target |= mpz_class(1) << 1150;
		const mpz_class M(target + table.primorial - target % table.primorial);
		std::atomic<bool> current(true);
		engine.beginJob(M);
		const auto timed([&](const uint32_t tasks, const auto &run) { // Returns thread-seconds
			std::atomic<uint32_t> next(0);
			std::vector<double> busy(threads, 0.);
			std::vector<std::thread> workers;
			for (uint32_t w(0) ; w < threads ; w++) {
				workers.emplace_back([&, w] {
					const auto t0(std::chrono::steady_clock::now());
					for (uint32_t i ; (i = next++) < tasks ; ) run(i);
					busy[w] = since(t0);
				});
			}
			for (auto &worker : workers) worker.join();
			double sum(0.);
			for (const double b : busy) sum += b;
			return sum;
		});
		auto t0(std::chrono::steady_clock::now());
		const double remainderSeconds(timed(engine.remainderTasks(), [&](const uint32_t t) {engine.remainders(t, current);}));
		const double remainderWall(since(t0));
		t0 = std::chrono::steady_clock::now();
		const double presieveSeconds(timed(engine.presieveTasks(), [&](const uint32_t t) {engine.presieve(t, current);}));
		const double presieveWall(since(t0));
		std::vector<std::vector<uint64_t>> bitmaps(W, std::vector<uint64_t>(words));
		std::vector<uint64_t> survivors(W, 0);
		t0 = std::chrono::steady_clock::now();
		const double sieveSeconds(timed(W, [&](const uint32_t j) {
			for (uint32_t s(0) ; s < setup.segments ; s++) {
				engine.sieve(j, s, bitmaps[j].data());
				for (uint64_t w(0) ; w < words ; w++) survivors[j] += static_cast<uint64_t>(__builtin_popcountll(~bitmaps[j][w]));
			}
		}));
		const double sieveWall(since(t0));
		const auto split(engine.sieveSeconds());
		uint64_t total(0);
		for (const auto c : survivors) total += c;
		const double positions(static_cast<double>(F)*W);
		std::cout << "Job " << job << ": " << positions << " positions, " << total << " candidates (" << static_cast<double>(total)/positions << " per position)" << std::endl;
		std::cout << "  remainders " << remainderSeconds << " thread-s (" << remainderWall << " s), " << 1e9*remainderSeconds/positions << " ns/position, "
		          << 1e9*remainderSeconds/static_cast<double>(setup.count - setup.first) << " ns/prime" << std::endl;
		std::cout << "  presieve " << presieveSeconds << " thread-s (" << presieveWall << " s), " << 1e9*presieveSeconds/positions << " ns/position " << CPUSieve::presieveProfile() << std::endl;
		std::cout << "  sieve " << sieveSeconds << " thread-s (" << sieveWall << " s), " << 1e9*sieveSeconds/positions << " ns/position: small primes "
		          << 1e9*(split[0] - lastSplit[0])/positions << ", bucket " << 1e9*(split[1] - lastSplit[1])/positions << ", far " << 1e9*(split[2] - lastSplit[2])/positions << std::endl;
		lastSplit = split;
		std::cout << "  total " << 1e9*(remainderSeconds + presieveSeconds + sieveSeconds)/positions << " ns/position, memory " << engine.memoryBytes()/1048576 << " MiB" << std::endl;
	}
	}
	return 0;
}
}

int main(int argc, char **argv) {
	std::map<std::string, std::string> options;
	bool benchMode(false), quick(false);
	for (int i(1) ; i < argc ; i++) {
		const std::string arg(argv[i]);
		if (arg == "--bench") benchMode = true;
		else if (arg == "--quick") quick = true;
		else if (arg.rfind("--", 0) == 0 && i + 1 < argc) options[arg.substr(2)] = argv[++i];
		else {std::cerr << "Unknown argument " << arg << std::endl; return 2;}
	}
	return benchMode ? bench(options) : exactness(quick, options.count("isa") ? options.at("isa") : std::string());
}
