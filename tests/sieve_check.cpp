// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

#include "pipeline_fixture.hpp"
#include "Checked.hpp"
#include <atomic>
#include <fstream>
#include <thread>
#include "sieve_arguments.hpp"
using namespace OpenCL;
static std::vector<uint32_t> table(uint32_t limit) {
	std::vector<bool> composite(size_t(limit) + 1);
	for (uint64_t p = 2 ; p * p <= limit ; ++p)
		if (!composite[p])
			for (uint64_t q = p * p ; q <= limit ; q += p) composite[q] = true;
	std::vector<uint32_t> primes;
	for (uint64_t p = 3 ; p <= limit ; p += 2)
		if (!composite[p]) primes.push_back(uint32_t(p));
	return primes;
}
static std::vector<uint32_t> inversesOf(const Job &job) {
	std::vector<uint32_t> inverses;
	for (auto p : job.primes) {
		mpz_class inv, mod = p;
		require(mpz_invert(inv.get_mpz_t(), job.step.get_mpz_t(), mod.get_mpz_t()), "bad inverse");
		inverses.push_back(inv.get_ui());
	}
	return inverses;
}
static void configure(Device &engine, const Job &job, PipelineOptions o) { engine.configurePipeline(job.primes, inversesOf(job), o); }
static std::vector<uint64_t> direct(const Job &j, uint64_t origin) {
	std::vector<uint64_t> out;
	for (uint64_t i = 0 ; i < j.count ; ++i) {
		bool rejected = false;
		for (auto p : j.primes) {
			for (auto offset : j.offsets) {
				const mpz_class n = j.base + j.step * wide(origin + i) + wide(offset);
				if (mpz_divisible_ui_p(n.get_mpz_t(), p)) {
					rejected = true;
					break;
				}
			}
			if (rejected) break;
		}
		if (!rejected) out.push_back(origin + i);
	}
	return out;
}
// The reference sieve on the CPU, with several threads. Bit i of the result is set if no prime of the job divides a
// member at position origin + i. All primes are below 2^32.
static std::vector<uint32_t> referenceSieve(const Job &j, uint64_t origin) {
	const size_t words = checkedSize(j.count / 32 + (j.count % 32 != 0), "reference bitmap");
	std::vector<std::atomic<uint32_t>> composite(words);
	const unsigned threads = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
	std::vector<std::thread> workers;
	for (unsigned t = 0 ; t < threads ; ++t) workers.emplace_back([&, t] {
		for (size_t k = t ; k < j.primes.size() ; k += threads) {
			const uint64_t p = j.primes[k];
			const uint64_t step = mpz_fdiv_ui(j.step.get_mpz_t(), p), base = mpz_fdiv_ui(j.base.get_mpz_t(), p);
			mpz_class inverse, modulus = wide(p), value = wide(step);
			require(mpz_invert(inverse.get_mpz_t(), value.get_mpz_t(), modulus.get_mpz_t()), "reference prime divides the step");
			const uint64_t inv = inverse.get_ui();
			for (auto offset : j.offsets) {
				// i = -(base + offset) / step - origin (mod p)
				const uint64_t residue = (base + offset % p) % p, root = (p - residue) % p * inv % p;
				uint64_t i = (root + p - origin % p) % p;
				for ( ; i < j.count ; i += p) composite[i / 32].fetch_or(1u << (i % 32), std::memory_order_relaxed);
			}
		}
	});
	for (auto &worker : workers) worker.join();
	std::vector<uint32_t> survivors(words);
	for (size_t w = 0 ; w < words ; ++w) survivors[w] = ~composite[w].load();
	if (j.count % 32) survivors.back() &= (1u << (j.count % 32)) - 1;
	return survivors;
}
static std::vector<uint64_t> survivorsOf(const std::vector<uint32_t> &bitmap, uint64_t origin) {
	std::vector<uint64_t> out;
	for (size_t w = 0 ; w < bitmap.size() ; ++w)
		for (uint32_t bits = bitmap[w] ; bits ; bits &= bits - 1) out.push_back(origin + 32 * w + __builtin_ctz(bits));
	return out;
}
static std::vector<uint64_t> factors(Device &engine, const Job &job, PipelineOptions o, Profile *profile = nullptr) {
	Profile own;
	if (!profile) profile = &own;
	o.captureSieve = true;
	configure(engine, job, o);
	std::vector<uint64_t> out;
	uint64_t next = o.factorOrigin;
	engine.runSieve(job.base, job.step, job.count, job.offsets, [] { return false; }, [&](const SieveReceipt &r) {
        require(r.origin==next && r.span && r.count==r.factors.size(),"missing/invalid segment"); next+=r.span;
        for(auto f:r.factors) {require(f<r.span,"padding candidate");out.push_back(r.origin+f);} }, profile);
	require(next - o.factorOrigin == job.count, "incomplete reservation");
	require(profile->mappedReadbacks, "no readback used the mapped host buffer");
	std::sort(out.begin(), out.end());
	require(std::adjacent_find(out.begin(), out.end()) == out.end(), "duplicate factor");
	return out;
}
static void exact(Device &engine, PipelineOptions requested) {
	unsigned cases = 0;
	const std::vector<uint64_t> epochs{0, 2};
	Job j;
	j.base = (mpz_class(1) << 1152) + 12345;
	j.step = 30;
	j.offsets = {0, 2, 2, 6, 18};
	j.mandatory = {true, false, true, false, true};
	j.primes = {7, 11, 31, 37, 127, 257, 1021, 4099, 65537, 4294967291u};
	for (unsigned bits : {5u, 8u, 10u})
		for (uint64_t w : {1, 2, 3, 8, 65}) {
			PipelineOptions o = requested;
			o.segmentBits = bits;
			o.sieveWindowSegments = w;
			o.queueCapacity = 1;
			j.count = (uint64_t(1) << bits) * (w == 65 && bits == 5 ? 66 : 3) + 7;
			for (uint64_t origin : {uint64_t(0), uint64_t(4294967329ULL), UINT64_MAX - j.count}) {
				o.factorOrigin = origin;
				const auto expected = direct(j, origin);
				require(survivorsOf(referenceSieve(j, origin), origin) == expected, "CPU reference sieve vs independent divisibility");
				// The limits of the slice primes: none (1), only some of the primes (31 and 128), and the number of
				// positions in a slice (0, automatic).
				for (uint32_t cutoff : {1u, 31u, 128u, 0u})
					for (uint64_t epoch : epochs) {
						o.sieveSlicePrimeLimit = cutoff;
						o.sieveEpochSegments = epoch;
						Profile p;
						require(factors(engine, j, o, &p) == expected, "Bucket vs independent divisibility");
						require(p.sieveBankBytes && p.sieveWindows, "Bucket path not executed");
						require(!o.sieveDeepPrimeLimit || (p.deepPrimes && p.deepSteps), "deep tier not executed");
						require(p.preparedPositions == j.count, "prepared positions do not partition reservation");
						require(p.sievePositions == j.count && !p.candidates, "producer timing inflated verified candidate accounting");
						++cases;
					}
			}
		}
	PipelineOptions o = requested;
	o.segmentBits = 5;
	o.sieveWindowSegments = 3;
	j.base = 3;
	j.step = 2;
	j.count = 193;
	j.offsets = {0, 2, 4};
	j.mandatory = {true, false, true};
	j.primes = {3};
	require(factors(engine, j, o).empty(), "optional-offset sieve coverage lost");
	++cases;
	j.primes.clear();
	require(factors(engine, j, o) == direct(j, 0), "all survivors lost");
	++cases;
	j.step = 2;
	j.offsets = {0, 0};
	j.primes = table(3700000);
	require(j.primes.size() > 262148, "test failed to span actual prime tiles");
	j.primes.resize(262151);
	// Some candidates are primes at the ends of the tiles. No other prime of the table can eliminate them. A prime
	// above the table must also survive.
	j.base = j.primes[262143];
	mpz_class beyond = j.primes.back();
	mpz_nextprime(beyond.get_mpz_t(), beyond.get_mpz_t());
	const mpz_class distance = beyond - j.base;
	j.count = distance.get_ui() / 2 + 1;
	const auto expected = direct(j, 0);
	require(!expected.empty(), "two-tile fixture must retain observable survivors");
	auto missingSparse = j;
	missingSparse.primes.resize(262146);
	require(direct(missingSparse, 0) != expected, "two-tile fixture cannot observe missing sparse primes");
	auto missingDenseBoundary = j;
	missingDenseBoundary.primes.erase(missingDenseBoundary.primes.begin() + 262145);
	require(direct(missingDenseBoundary, 0) != expected, "two-tile fixture cannot observe missing dense boundary");
	require(factors(engine, j, o) == expected, "multi-tile cutoff split differs from GMP");
	require(survivorsOf(referenceSieve(j, 0), 0) == expected, "multi-tile CPU reference differs from GMP");
	++cases;
	engine.checkBucketReduce();
	std::cout << "PASS exact Bucket cases=" << cases << "; complete factor sets vs GMP and the CPU reference; actual two tiles; epoch root advance exact at reduction edges\n";
}
static void integration(Device &engine, PipelineOptions requested) {
	Job job;
	job.name = "shared producer";
	job.base = (mpz_class(1) << 63) + 12345;
	job.step = 30;
	job.count = 193;
	job.offsets = {0, 2, 2, 6};
	job.mandatory = {true, false, true, false};
	job.primes = {7, 31, 37, 127, 257};
	for (uint32_t depth : {1, 2, 3, 4}) {
		auto o = requested;
		o.segmentBits = 5;
		o.batchSize = 13;
		o.pipelineDepth = depth;
		o.poolCapacity = 65;
		o.poolTargetFill = 13;
		o.poolMaxAgeMs = o.reservoirMaxAgeMs = 0;
		o.sieveWindowSegments = 2;
		o.sieveSlicePrimeLimit = 31;
		o.queueCapacity = 1;
		o.captureSieve = true;
		const auto p = check(engine, job, o);
		require(p.sievePositions == job.count, "lost consumed positions");
	}
	auto o = requested;
	o.segmentBits = 5;
	o.batchSize = 7;
	o.pipelineDepth = 2;
	o.sieveWindowSegments = 2;
	job.base = (mpz_class(1) << 1152) + 12345;
	job.count = 67;
	job.name = "actual 1153-bit construction";
	const auto p = check(engine, job, o);
	require(p.minJobBits == 1153 && p.minLimbs == 37, "wrong candidate width");
}
// A job like a job of the miner, with the width from the arguments. The primorial contains the primes up to 751, or
// fewer primes if the reservation needs more space. `prefix` is the number of these primes. The base is a multiple of
// the primorial plus a 64-bit offset. The job contains the other primes of the table.
static Job primorialJob(const SieveArguments &a, uint32_t &prefix) {
	Job j;
	j.base = (mpz_class(1) << (a.bits - 1)) + 1;
	j.offsets = a.offsets;
	j.mandatory.assign(j.offsets.size(), true);
	j.step = 1;
	mpz_class p = 1;
	uint32_t last = 0;
	prefix = 0;
	const mpz_class room = (mpz_class(1) << a.bits) - 1 - j.base - wide(j.offsets.back());
	while (true) {
		mpz_nextprime(p.get_mpz_t(), p.get_mpz_t());
		if (p > 751 || j.step * p * wide(checkedAdd(a.options.factorOrigin, a.factorCount, "diagnostic end")) > room) break;
		j.step *= p;
		++prefix;
		last = p.get_ui();
	}
	require(mpz_even_p(j.step.get_mpz_t()), "Selected width leaves no even primorial for reservation");
	j.base += wide(114023297140211ULL) - j.base % j.step;
	j.primes = table(a.primeLimit);
	j.primes.erase(j.primes.begin(), std::upper_bound(j.primes.begin(), j.primes.end(), last));
	j.count = a.factorCount;
	return j;
}
// Returns the dead-word map for --sieve-dead-cut. A dead word is a group of 32 positions in which no candidate
// survives the primes up to o.sieveDeadCut. Word w is bit w % 32 of element w / 32, counted from position 0. The map
// comes from a sieve of the job with only these primes.
static std::shared_ptr<const std::vector<uint32_t>> deadMapOf(Device &engine, const Job &j, PipelineOptions o) {
	Job c = j;
	c.primes.erase(std::upper_bound(c.primes.begin(), c.primes.end(), o.sieveDeadCut), c.primes.end());
	const uint32_t cut = o.sieveDeadCut;
	o.sieveDeadCut = 0;
	o.sieveDeadMap.reset();
	o.captureSieve = true;
	configure(engine, c, o);
	auto map = std::make_shared<std::vector<uint32_t>>(checkedSize((j.count + 1023) / 1024, "dead-word map"), ~0u);
	uint64_t next = o.factorOrigin, live = 0;
	engine.runSieve(c.base, c.step, c.count, c.offsets, [] { return false; }, [&](const SieveReceipt &r) {
		require(r.origin == next && r.count == r.factors.size(), "dead-word map: missing segment");
		next += r.span;
		for (const auto f : r.factors) {
			const uint64_t w = (r.origin - o.factorOrigin + f) / 32;
			live += ((*map)[w / 32] >> (w % 32)) & 1;
			(*map)[w / 32] &= ~(uint32_t(1) << (w % 32));
		}
	});
	require(next - o.factorOrigin == j.count, "dead-word map: incomplete reservation");
	const uint64_t words = (j.count + 31) / 32;
	std::cout << "Dead-word map: the primes up to " << cut << " leave " << live << " of " << words << " words live ("
	          << 100.0 * double(words - live) / double(words) << "% dead)\n";
	return map;
}
// With --sieve-only, the options of each --then set run in turn after the first options, with the same job, prime
// table and inverses. Each complete run must find the same number of candidates.
static void production(Device &engine, SieveArguments a, const std::vector<SieveArguments> &sets) {
	for (const auto &s : sets) require(a.sieveOnly && s.bits == a.bits && s.primeLimit == a.primeLimit && s.factorCount == a.factorCount &&
		    s.offsets == a.offsets && s.options.factorOrigin == a.options.factorOrigin,
		"--then sets need --sieve-only and may change only sieve options");
	uint32_t prefix = 0;
	const Job j = primorialJob(a, prefix);
	std::cout << "diagnostic primorial P=0x" << j.step.get_str(16) << " prefix_count=" << prefix << " P_bits=" << mpz_sizeinbase(j.step.get_mpz_t(), 2)
	          << " requested_candidate_bits=" << a.bits << " F=" << j.count << "; fixed diagnostic base, not live mining work\n";
	std::vector<uint32_t> bitmap;
	const auto started = std::chrono::steady_clock::now();
	std::vector<uint32_t> inverses;
	// The dead-word maps by their limit. Each map is calculated only once.
	std::map<uint32_t, std::shared_ptr<const std::vector<uint32_t>>> maps;
	auto withMap = [&](PipelineOptions o) {
		if (o.sieveDeadCut) {
			auto &map = maps[o.sieveDeadCut];
			if (!map) map = deadMapOf(engine, j, o);
			o.sieveDeadMap = map;
		}
		return o;
	};
	uint64_t expected = UINT64_MAX;
	Profile last; // The profile of the last run
	// With --sieve-only and --seconds, this is the end of the series. A run that is not complete at this time is
	// canceled.
	auto timeUp = [&] {
		return a.sieveOnly && a.seconds > 0 && std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count() >= a.seconds;
	};
	// Runs the sieve for the job once. If `same` is set, a complete run must find as many candidates as the first
	// run.
	auto run = [&](PipelineOptions o, bool capture, bool same = true) {
		const auto setup = std::chrono::steady_clock::now();
		if (inverses.empty()) inverses = inversesOf(j);
		o.captureSieve = capture;
		engine.configurePipeline(j.primes, inverses, o);
		Profile profile;
		const double setupSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - setup).count();
		uint64_t survivors = 0, delivered = 0;
		engine.runSieve(j.base, j.step, j.count, j.offsets, timeUp, [&](const SieveReceipt &r) {
            survivors+=r.count;delivered+=r.span;
            if(!capture)return;
            {
                uint64_t count=0;
                for(uint64_t i=0;i<r.span;++i)count+=(bitmap[(r.origin-o.factorOrigin+i)/32]>>((r.origin-o.factorOrigin+i)%32))&1;
                require(count==r.count,"production complete count mismatch");
                std::set<uint32_t> unique;
                for(auto f:r.factors)require(unique.insert(f).second && ((bitmap[(r.origin-o.factorOrigin+f)/32]>>((r.origin-o.factorOrigin+f)%32))&1),"production factor mismatch");
            } }, &profile);
		require(!o.sieveDeepPrimeLimit || (profile.deepPrimes && profile.deepSteps), "deep tier requested but no deep primes or steps");
		require(!o.sieveDeadWords || !delivered || profile.deadMapSeconds > 0, "OpenCLSieveDeadWords requested but no dead-word map built");
		// A run that is canceled before its first segment has no readback.
		require(!delivered || profile.mappedReadbacks, "no readback used the mapped host buffer");
		std::cout << "Sieve producer"
		          << " S=" << (uint64_t(1) << o.segmentBits) << " W=" << o.sieveWindowSegments << " F=" << j.count << " primes=" << j.primes.size()
		          << " requested_span=" << profile.sieveWindowSpan << " effective_span=" << profile.sieveEffectiveSpan << " bank_bytes=" << profile.sieveBankBytes
		          << " windows=" << profile.sieveWindows
		          << " producer_seconds=" << profile.hostSeconds << " roots=" << profile.rootSeconds << " near=" << profile.nearFillSeconds << " far=" << profile.farFillSeconds << " far_rounds=" << profile.sieveFarRounds << " far_stage=" << profile.sieveFarStage
		          << " near_split=" << profile.sieveNearSplit << " far_split=" << profile.sieveFarSplit << " near_split_s=" << profile.nearSplitSeconds << " far_split_s=" << profile.farSplitSeconds
		          << " deep_primes=" << profile.deepPrimes << " deep_bits=" << profile.deepBucketBits << " deep_steps=" << profile.deepSteps << " deep_recomputes=" << profile.deepRecomputes
		          << " deep_step_s=" << profile.deepStepSeconds << " deep_seed_s=" << profile.deepSeedSeconds << " deep_recompute_s=" << profile.deepRecomputeSeconds
		          << " clear=" << profile.bucketClearSeconds << " dead_map=" << profile.deadMapSeconds << " slice=" << profile.sieveSeconds << " compact=" << profile.compactSeconds
		          << " max_kernel_ms=" << profile.maxKernelSeconds * 1000 << " setup_seconds=" << setupSeconds << " actual_bits=" << profile.maxJobBits
		          << " survivors=" << survivors << (delivered == j.count ? "" : " (cancelled)") << '\n';
		require(!a.maxLaunchMs || profile.maxKernelSeconds * 1000 <= a.maxLaunchMs, "Post-launch diagnostic budget exceeded (not preemption)");
		last = profile;
		if (same && delivered == j.count) {
			if (expected == UINT64_MAX) expected = survivors;
			require(survivors == expected, "a complete run found " + std::to_string(survivors) + " survivors, the first one " + std::to_string(expected));
		}
		return survivors;
	};
	if (a.sieveOnly) {
		// Calculate the dead-word maps first, so that the measured runs do not include this time. The first work of
		// the GPU then uses the small tables of these maps.
		withMap(a.options);
		for (const auto &set : sets) withMap(set.options);
		do {
			run(withMap(a.options), false);
			for (size_t s = 0 ; s < sets.size() && !timeUp() ; ++s) {
				std::cout << "Sieve producer set " << s + 1 << ":" << sets[s].label << '\n';
				run(withMap(sets[s].options), false);
			}
		} while (a.seconds > 0 && !timeUp());
		std::cout << "PASS Sieve producer profile; includes setup/roots/build/copy/dense/compact/drain; no verified PRP yield; equal survivors in every complete run\n";
		return;
	}
	bitmap = referenceSieve(j, a.options.factorOrigin);
	const uint64_t reference = run(withMap(a.options), true);
	if (a.options.sieveDeadWords) {
		// Compares the map that the GPU created for the last pass with a map from a sieve that uses only the slice
		// primes. It compares all complete words of the reservation in this pass.
		const auto built = engine.bufferWords("bucketDeadMap");
		const auto &o = a.options;
		const uint64_t pass = last.sieveWindowSpan * std::max<uint64_t>(last.sieveFarRounds, 1), from = (j.count - 1) / pass * pass;
		auto c = o;
		c.sieveDeadWords = false;
		c.sieveDeadCut = o.sieveSlicePrimeLimit ? o.sieveSlicePrimeLimit : uint32_t(1) << std::min(o.sieveSliceBits ? o.sieveSliceBits : 18, o.segmentBits);
		const auto host = deadMapOf(engine, j, c);
		uint64_t dead = 0;
		for (uint64_t w = from / 32 ; w < j.count / 32 ; ++w) {
			const uint64_t v = w - from / 32;
			const bool gpu = (built.at(v / 32) >> (v % 32)) & 1, cpu = ((*host)[w / 32] >> (w % 32)) & 1;
			require(gpu == cpu, "the GPU's dead-word map differs from the slice primes' at word " + std::to_string(w));
			dead += gpu;
		}
		require(dead, "the GPU's dead-word map of the last pass has no dead word");
		std::cout << "PASS OpenCLSieveDeadWords: exact factor set; the last pass's map (" << dead << " of " << j.count / 32 - from / 32
		          << " words dead) equals the slice primes' from the host\n";
	}
	if (a.options.sieveDeadCut) {
		// This map marks all words as dead. The sieve must then find more candidates, which proves that the fills
		// ignore the hits on dead words.
		auto o = a.options;
		o.sieveDeadMap = std::make_shared<const std::vector<uint32_t>>(checkedSize((j.count + 1023) / 1024, "dead-word map"), ~0u);
		const uint64_t all = run(o, false, false);
		require(all > reference, "a dead-word map of dead words only left " + std::to_string(all) + " survivors, the exact one " + std::to_string(reference));
		std::cout << "PASS dead-word map up to " << a.options.sieveDeadCut << ": exact factor set; dropping every fill hit leaves " << all << " survivors\n";
	}
	std::cout << "PASS production complete factor set vs the CPU reference sieve\n";
}
// Returns the positions in [origin, origin + count) at which a prime in (from, to] divides a member. `to` is at most
// 2^34. Without these positions, the candidates of the reference sieve must be the candidates of a big-prime sieve
// that also uses these primes above the table.
static std::set<uint64_t> generatedHits(const Job &j, uint64_t origin, uint64_t from, uint64_t to) {
	std::set<uint64_t> hits;
	const auto small = table(uint32_t(std::sqrt(double(to))) + 2);
	mpz_class p, inverse, root;
	for (uint64_t low = from + 1 ; low <= to ; low += uint64_t(1) << 20) {
		const uint64_t high = std::min(to, low + (uint64_t(1) << 20) - 1);
		std::vector<bool> composite(size_t(high - low) + 1);
		for (const uint32_t q : small)
			for (uint64_t m = std::max(uint64_t(q) * q, (low + q - 1) / q * q) ; m <= high ; m += q) composite[size_t(m - low)] = true;
		for (uint64_t n = low | 1 ; n <= high ; n += 2) {
			if (composite[size_t(n - low)]) continue;
			p = wide(n);
			require(mpz_invert(inverse.get_mpz_t(), j.step.get_mpz_t(), p.get_mpz_t()), "generated prime divides the primorial");
			for (auto offset : j.offsets) {
				// i = -(base + offset) / primorial - origin (mod p)
				root = -(j.base + wide(offset)) * inverse - wide(origin);
				mpz_fdiv_r(root.get_mpz_t(), root.get_mpz_t(), p.get_mpz_t());
				uint64_t i = 0;
				mpz_export(&i, nullptr, -1, 8, 0, 0, root.get_mpz_t());
				for ( ; i < j.count ; i += n) hits.insert(origin + i);
			}
		}
	}
	return hits;
}
// Tests the Bucket sieve with the complete prime table in GPU memory. The test changes to a smaller primorial, to a
// still smaller one and then to a larger one, with only one upload of the table. For each prime of the table, the
// inverse from the GPU must be equal to the inverse from GMP. The complete sets of candidates must be equal to those
// of the reference sieve on the CPU.
// If the big-prime sieve also uses primes above the table (--sieve-deep-table-limit above 2^32), the test removes
// their hits from the reference. With --shared-deep-sieve Yes, these primes come from a sieve on the host, which
// calculates complete blocks around them.
// With --sieve-only, the test only measures the time of the steps and does not compare the results.
static void retune(Device &engine, SieveArguments a) {
	using Clock = std::chrono::steady_clock;
	auto since = [](Clock::time_point t) {
		return std::chrono::duration<double>(Clock::now() - t).count();
	};
	auto primes = table(a.primeLimit);
	primes.insert(primes.begin(), 2);
	const mpz_class top = (mpz_class(1) << (a.bits - 1)) + 1;
	const mpz_class room = (mpz_class(1) << a.bits) - 1 - top - wide(a.offsets.back());
	const mpz_class end = wide(checkedAdd(a.options.factorOrigin, a.factorCount, "diagnostic end"));
	uint32_t largest = 0;
	mpz_class product = 1;
	while (largest < primes.size() && primes[largest] <= 751 && product * primes[largest] * end <= room) product *= primes[largest++];
	require(largest > 10, "Selected width leaves too few primorial primes to retune");
	a.options.captureSieve = !a.sieveOnly;
	const uint64_t generateFrom = std::max(a.options.sieveDeepPrimeLimit, a.options.sieveDeepGenerateFrom ? a.options.sieveDeepGenerateFrom : uint64_t(UINT32_MAX));
	const bool generated = a.options.sieveDeepPrimeLimit && a.options.sieveDeepTableLimit > generateFrom;
	// The shared sieve starts 1.5 blocks before the generated primes. It ends one block after them, but not above
	// 2^34 - 1.
	std::unique_ptr<DeepSieve> shared;
	if (a.sharedDeepSieve) {
		require(generated, "--shared-deep-sieve needs deep primes generated past the table");
		shared = std::make_unique<DeepSieve>(generateFrom - (uint64_t(3) << 23), std::min(a.options.sieveDeepTableLimit + (uint64_t(1) << 24), (uint64_t(1) << 34) - 1));
		require(!shared->blocks.empty(), "empty shared deep sieve");
		std::cout << "RETUNE shared deep sieve blocks=" << shared->blocks.size() << " from block " << shared->firstBlock << " in " << shared->seconds << " s\n";
	}
	auto started = Clock::now();
	engine.configureTable(primes, a.options, SIZE_MAX, shared.get());
	auto report = engine.tableReport();
	std::cout << "RETUNE table primes=" << primes.size() << " tile_bytes=" << report.tileBytes << " upload_s=" << report.uploadSeconds
	          << " plan_s=" << report.planSeconds << " configure_s=" << since(started) << " deep_primes=" << report.deepPrimes << " deep_generated=" << report.deepGenerated
	          << " deep_largest=" << report.deepLargest << " deep_bytes=" << report.deepBytes << " deep_s=" << report.deepSeconds << '\n';
	require(!generated || report.deepGenerated, "no deep primes generated past the table");
	Job j;
	for (const uint32_t count : {largest - 3, largest - 10, largest}) {
		started = Clock::now();
		engine.setPrimorial(count);
		const double setSeconds = since(started);
		report = engine.tableReport();
		require(report.uploads == 1 && report.primorialCount == count && report.primes == primes.size(), "table uploaded again or primorial lost");
		j.step = 1;
		for (uint32_t i = 0 ; i < count ; ++i) j.step *= primes[i];
		j.base = top + wide(114023297140211ULL) - top % j.step;
		j.offsets = a.offsets;
		j.mandatory.assign(j.offsets.size(), true);
		j.count = a.factorCount;
		j.primes.assign(primes.begin() + count, primes.end());
		uint64_t survivors = 0, next = a.options.factorOrigin;
		std::vector<uint64_t> bucket;
		started = Clock::now();
		engine.runSieve(j.base, j.step, j.count, j.offsets, [] { return false; }, [&](const SieveReceipt &r) {
            require(r.origin==next && r.span,"missing segment");next+=r.span;survivors+=r.count;
            for(auto f:r.factors)bucket.push_back(r.origin+f); });
		const double sieveSeconds = since(started);
		require(next - a.options.factorOrigin == j.count, "incomplete reservation");
		std::cout << "RETUNE primorial_count=" << count << " P_bits=" << mpz_sizeinbase(j.step.get_mpz_t(), 2) << " set_primorial_s=" << setSeconds
		          << " inverses_s=" << report.inverseSeconds << " plan_s=" << report.planSeconds << " sieve_s=" << sieveSeconds << " F=" << j.count << " survivors=" << survivors << '\n';
		if (a.sieveOnly) continue;
		// The tiles contain the primes of the table without the primes of the big-prime sieve.
		const auto inverses = engine.tableInverses();
		std::vector<uint32_t> tiles;
		std::vector<uint64_t> deepTable;
		const uint64_t deepTo = a.options.sieveDeepTableLimit ? a.options.sieveDeepTableLimit : primes.back();
		for (auto q : primes) (a.options.sieveDeepPrimeLimit && q > a.options.sieveDeepPrimeLimit && q <= deepTo ? deepTable.push_back(q) : tiles.push_back(q));
		require(inverses.size() == tiles.size(), "device inverse count");
		mpz_class inverse, p;
		for (size_t i = 0 ; i < tiles.size() ; ++i) {
			if (i < count) {
				require(!inverses[i], "primorial prime has a device inverse");
				continue;
			}
			p = tiles[i];
			require(mpz_invert(inverse.get_mpz_t(), j.step.get_mpz_t(), p.get_mpz_t()) && inverse == inverses[i],
			    "device inverse differs from GMP at p=" + std::to_string(tiles[i]));
		}
		// The primes of the big-prime sieve are first the primes of the table in its range, and then the generated
		// primes above the table.
		const auto deep = engine.deepInverses();
		require(deep.size() == report.deepPrimes && deep.size() == deepTable.size() + report.deepGenerated, "deep prime count");
		for (size_t i = 0 ; i < deep.size() ; ++i) {
			p = wide(deep[i].first);
			require(i < deepTable.size() ? deep[i].first == deepTable[i] : deep[i].first > generateFrom && deep[i].first <= a.options.sieveDeepTableLimit && (i == deepTable.size() || deep[i].first > deep[i - 1].first) && mpz_probab_prime_p(p.get_mpz_t(), 25), "deep prime differs at " + std::to_string(i));
			require(mpz_invert(inverse.get_mpz_t(), j.step.get_mpz_t(), p.get_mpz_t()) && inverse == wide(deep[i].second),
			    "device deep inverse differs from GMP at p=" + std::to_string(deep[i].first));
		}
		std::sort(bucket.begin(), bucket.end());
		auto expected = survivorsOf(referenceSieve(j, a.options.factorOrigin), a.options.factorOrigin);
		if (generated) {
			const auto hits = generatedHits(j, a.options.factorOrigin, generateFrom, a.options.sieveDeepTableLimit);
			const auto before = expected.size();
			expected.erase(std::remove_if(expected.begin(), expected.end(), [&](uint64_t f) { return hits.count(f) != 0; }), expected.end());
			std::cout << "RETUNE generated deep primes hit " << hits.size() << " positions, " << before - expected.size() << " of the reference survivors\n";
			require(before > expected.size(), "generated deep primes remove no survivor: the check cannot see them");
		}
		require(expected == bucket, "retuned Bucket factor set differs from the CPU reference");
	}
	bool refused = false;
	try {
		engine.runSieve(j.base, j.step * primes[largest], j.count, j.offsets, [] { return false; }, [](const SieveReceipt &) {});
	} catch (const std::invalid_argument &) { refused = true; }
	require(refused, "a job with another primorial was accepted");
	std::cout << "PASS retune: " << (a.sieveOnly ? "timed only" : "device inverses equal GMP for every table prime, complete factor sets equal the CPU reference")
	          << " for 3 primorials with one table upload\n";
}
// Tests consecutive reservations with the parameter `next` of runPipeline. During the tests of one run, the sieve of
// the next reservation already starts. Each run must have the same candidates, counts and results as the same
// reservation alone. This also applies if the next reservation is available late.
// The next run must start its sieve again in these cases: a different base, a call of discardNext, a cancellation of
// the next reservation or of the run itself, and a wider next base.
static void overlap(Device &engine, const SieveArguments &a) {
	uint32_t prefix = 0;
	Job j = primorialJob(a, prefix);
	auto o = a.options;
	o.captureSieve = true;
	engine.configurePipeline(j.primes, inversesOf(j), o);
	// The reservations of the miner. The base is a multiple of the primorial plus a primorial offset. With this
	// offset, no member has a common factor with the primorial.
	const mpz_class multiple = j.base - j.base % j.step;
	std::vector<mpz_class> bases;
	uint64_t offset = 114023297140211ULL;
	for (size_t k = 0 ; k < 4 ; ++k, offset += 2) {
		for (mpz_class member ; ; offset += 2) {
			bool prime = true;
			for (const auto c : j.offsets) {
				member = wide(offset + c);
				mpz_gcd(member.get_mpz_t(), member.get_mpz_t(), j.step.get_mpz_t());
				prime = prime && member == 1;
			}
			if (prime) break;
		}
		bases.push_back(multiple + wide(offset));
	}
	bases.push_back(multiple * 256 + (bases[0] - multiple)); // 8 bits wider
	struct Outcome {
		std::set<uint64_t> candidates;
		std::vector<uint64_t> counts;
		std::map<uint64_t, uint32_t> results;
		Profile profile;
		bool operator==(const Outcome &other) const { return candidates == other.candidates && counts == other.counts && results == other.results; }
	};
	auto never = [] { return false; };
	auto run = [&](size_t k, const Device::NextReservation &next, const std::function<bool()> &cancel) {
		Outcome out;
		out.counts.assign(j.offsets.size() + 1, 0);
		engine.runPipeline(bases[k], j.step, j.count, j.offsets, j.mandatory, 2, j.offsets.size(), cancel, [&](const Receipt &r) {
			for (size_t i = 0 ; i < r.counts.size() ; ++i) out.counts[i] += r.counts[i];
			for (const auto f : r.sieveFactors) require(out.candidates.insert(f).second, "duplicate candidate");
			for (const auto &result : r.results) require(out.results.emplace(result.factor, result.primeCount).second, "duplicate result");
		}, &out.profile, next);
		return out;
	};
	// Returns a function that supplies base k as the next reservation after `late` requests without a reservation.
	// `cancel` is the cancellation function of this reservation.
	auto nextOf = [&](size_t k, unsigned late, std::function<bool()> cancel) -> Device::NextReservation {
		auto asked = std::make_shared<unsigned>(0);
		return [&bases, k, late, asked, cancel](mpz_class &base, std::function<bool()> &cancelled) {
			if ((*asked)++ < late) return false;
			base = bases[k];
			cancelled = cancel;
			return true;
		};
	};
	std::vector<Outcome> alone;
	uint64_t retries = 0;
	for (size_t k = 0 ; k < 3 ; ++k) {
		alone.push_back(run(k, {}, never));
		require(!alone.back().candidates.empty() && !alone.back().results.empty(), "fixture without candidates or results (" + std::to_string(alone.back().candidates.size()) + " candidates, " + std::to_string(alone.back().results.size()) + " results)");
		retries += alone.back().profile.overflowRetries;
	}
	auto same = [&](const Outcome &out, size_t k, uint64_t ahead, const char *what) {
		require(out == alone[k], std::string(what) + ": the run differs from the reservation run alone");
		require(out.profile.sievedAhead == ahead, std::string(what) + ": sieved ahead " + std::to_string(out.profile.sievedAhead) + ", expected " + std::to_string(ahead));
		retries += out.profile.overflowRetries;
	};
	same(run(0, nextOf(1, 0, never), never), 0, 0, "first of a chain");
	same(run(1, nextOf(2, 2, never), never), 1, 1, "second of a chain, its next late");
	same(run(2, {}, never), 2, 1, "last of a chain");
	run(0, nextOf(1, 0, never), never);
	same(run(2, {}, never), 2, 0, "another base than the next");
	run(0, nextOf(1, 0, never), never);
	engine.discardNext();
	same(run(1, {}, never), 1, 0, "after discardNext");
	bool newBlock = false;
	run(0, nextOf(1, 0, [&] { return newBlock; }), never);
	newBlock = true;
	same(run(1, {}, never), 1, 0, "next reservation cancelled");
	bool handed = false;
	run(0, [&](mpz_class &base, std::function<bool()> &cancelled) {
		base = bases[1];
		cancelled = never;
		return handed = true;
	}, [&] { return handed; });
	same(run(1, {}, never), 1, 0, "run cancelled after the handover");
	same(run(0, nextOf(4, 0, never), never), 0, 0, "wider next base");
	same(run(1, {}, never), 1, 0, "after a wider next base");
	require(!o.sieveBucketCapacity || retries, "overflow fixture without overflow redos");
	std::cout << "PASS overlap: reservations sieved during the run before equal them run alone (chain, late next, other base, discardNext, cancellations, wider base)"
	          << " primorial_count=" << prefix << " candidates=" << alone[0].candidates.size() << " results=" << alone[0].results.size()
	          << " overflow_retries=" << retries << '\n';
}
static void selected(Device &engine, const SieveArguments &a) {
	Job job;
	job.name = "selected arithmetic/pool geometry, bounded dense fixture";
	job.base = (mpz_class(1) << (a.bits - 1)) + 1;
	job.offsets = a.offsets;
	job.mandatory.assign(job.offsets.size(), true);
	job.count = checkedAdd(checkedMultiply(std::max(2u, a.options.pipelineDepth), a.options.batchSize, "selected fixture"), 13, "selected ragged fixture");
	const auto p = check(engine, job, a.options);
	require(p.minJobBits == a.bits && p.prpKernelLimbs == (a.bits + 31) / 32, "Requested candidate width changed");
	std::cout << p.prpGeometry() << "\nRequested geometry maximum kernel_ms=" << p.maxKernelSeconds * 1000
	          << " budget_ms=" << a.maxLaunchMs << " (post-launch measurement, not preemption)\n";
	require(!a.maxLaunchMs || p.maxKernelSeconds * 1000 <= a.maxLaunchMs, "Selected geometry exceeds launch budget");
	std::cout << "PASS selected batch/depth/pool/slice/width controls; fixture F=" << job.count << " active_primes=0; production table/F are checked separately\n";
}
int main(int argc, char **argv) {
	try {
		// The arguments before the first --then, and the arguments of each --then set, which are added to the first
		// arguments.
		std::vector<char *> first{argv[0]};
		std::vector<std::vector<char *>> extra;
		for (int i = 1 ; i < argc ; ++i) {
			if (std::string(argv[i]) == "--then")
				extra.emplace_back();
			else if (extra.empty())
				first.push_back(argv[i]);
			else
				extra.back().push_back(argv[i]);
		}
		SieveArguments a(int(first.size()), first.data());
		std::vector<SieveArguments> sets;
		for (const auto &more : extra) {
			auto set = first;
			set.insert(set.end(), more.begin(), more.end());
			sets.emplace_back(int(set.size()), set.data());
			for (const auto *v : more) sets.back().label += std::string(" ") + v;
		}
		require(sets.empty() || a.suite == "production", "--then needs --suite production");
		Device engine(a.platform, a.device, a.allowCpu);
		std::cout << engine.description() << '\n';
		if (a.suite == "exact")
			exact(engine, a.options);
		else if (a.suite == "integration") {
			integration(engine, a.options);
		} else if (a.suite == "production")
			production(engine, a, sets);
		else if (a.suite == "retune")
			retune(engine, a);
		else if (a.suite == "overlap")
			overlap(engine, a);
		else if (a.suite == "selected")
			selected(engine, a);
		else
			throw std::invalid_argument("Unknown suite " + a.suite);
		return 0;
	} catch (const std::exception &e) {
		std::cerr << "FAIL sieve: " << e.what() << '\n';
		return 1;
	}
}
