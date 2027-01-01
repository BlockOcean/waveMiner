// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

#include "OpenCLDevice.hpp"
#include <atomic>
#include <thread>

namespace OpenCL {
// The table of the big-prime sieve (Impl::DeepTable) has one entry for each prime, in a pool of chunks. The entries are
// arranged by octave, and the chunks of an octave are distributed in turn over the slots of the first generation. For
// each primorial, the entries receive a new t, which is twice the inverse of the primorial mod p. For each reservation,
// the Bucket sieve moves the entries to the other generation (OpenCLSieve.hpp).

static uint32_t floorLog2(uint64_t v) {
	uint32_t b = 0;
	while (v >>= 1) ++b;
	return b;
}

// The CPU sieves primes in blocks of 2^24 numbers, which start at multiples of 2^24. An octave from 2^24 on therefore
// always begins at the start of a block. Each odd number of a block has one bit, which is 1 if the number is composite.
constexpr unsigned deepBlockBits = 24;

// Returns the odd primes up to the square root of `to`, which are sufficient to sieve the blocks up to `to`.
static std::vector<uint32_t> deepSievingPrimes(uint64_t to) {
	const uint32_t root = uint32_t(std::sqrt(double(to))) + 2;
	std::vector<uint32_t> small;
	std::vector<bool> composite(size_t(root) + 1);
	for (uint64_t p = 3 ; p <= root ; p += 2) {
		if (composite[p]) continue;
		small.push_back(uint32_t(p));
		for (uint64_t q = p * p ; q <= root ; q += 2 * p) composite[q] = true;
	}
	return small;
}

// Returns the bits of block b for its odd numbers, which start at (b << 24) + 1.
static std::vector<uint8_t> deepBlock(uint64_t b, const std::vector<uint32_t> &small) {
	const uint64_t start = (b << deepBlockBits) | 1, hi = ((b + 1) << deepBlockBits) - 1, n = (hi - start) / 2 + 1;
	std::vector<uint8_t> composite(size_t((n + 7) / 8));
	for (const uint32_t q : small) {
		const uint64_t square = uint64_t(q) * q;
		if (square > hi) break;
		uint64_t m = std::max(square, (start + q - 1) / q * q);
		if (!(m & 1)) m += q;
		for (uint64_t k = (m - start) / 2 ; k < n ; k += q) composite[size_t(k >> 3)] |= uint8_t(1u << (k & 7));
	}
	return composite;
}

DeepSieve::DeepSieve(uint64_t from, uint64_t to) {
	const auto started = Clock::now();
	if (from >= to || to >> 34) return;
	// The blocks are always complete, so that the range of a GPU can end at any number in the last block.
	const auto small = deepSievingPrimes((((to >> deepBlockBits) + 1) << deepBlockBits) - 1);
	firstBlock = (from + 1) >> deepBlockBits;
	blocks.resize(size_t((to >> deepBlockBits) - firstBlock + 1));
	const size_t threads = std::clamp(std::thread::hardware_concurrency(), 1u, 32u);
	std::atomic<size_t> next{0};
	std::vector<std::thread> workers;
	for (size_t t = 0 ; t < std::min(threads, blocks.size()) ; ++t)
		workers.emplace_back([&] {
			for (size_t i ; (i = next++) < blocks.size() ;) blocks[i] = deepBlock(firstBlock + i, small);
		});
	for (auto &worker : workers) worker.join();
	seconds = elapsed(started);
}

// Finds the odd primes in (from, to] for to < 2^34. Each CPU thread processes one block at a time. It uses the bits of
// the shared sieve if this sieve contains the block. work(primes) runs on the thread of the block. take(result) runs on
// the calling thread, in the order of the blocks.
template <class Work, class Take>
static void deepPrimeBlocks(uint64_t from, uint64_t to, const DeepSieve *shared, Work work, Take take) {
	if (from >= to) return;
	const auto small = deepSievingPrimes(to);
	const unsigned threads = std::clamp(std::thread::hardware_concurrency(), 1u, 32u);
	const uint64_t firstBlock = (from + 1) >> deepBlockBits, lastBlock = to >> deepBlockBits;
	using Result = decltype(work(std::vector<uint64_t>{}));
	for (uint64_t batch = firstBlock ; batch <= lastBlock ; batch += threads) {
		const size_t blocks = size_t(std::min<uint64_t>(threads, lastBlock - batch + 1));
		std::vector<Result> results(blocks);
		std::vector<std::exception_ptr> errors(blocks);
		std::vector<std::thread> workers;
		for (size_t i = 0 ; i < blocks ; ++i)
			workers.emplace_back([&, i] {
				try {
					const uint64_t b = batch + i, lo = std::max(b << deepBlockBits, from + 1), hi = std::min(((b + 1) << deepBlockBits) - 1, to);
					std::vector<uint8_t> own;
					const bool sieved = shared && b >= shared->firstBlock && b - shared->firstBlock < shared->blocks.size();
					if (!sieved) own = deepBlock(b, small);
					const auto &composite = sieved ? shared->blocks[size_t(b - shared->firstBlock)] : own;
					std::vector<uint64_t> primes;
					primes.reserve(size_t(double(hi - lo) * 1.1 / std::log(double(hi))) + 64);
					const uint64_t start = (b << deepBlockBits) | 1;
					for (uint64_t k = (std::max(lo, start) - start + 1) / 2 ; start + 2 * k <= hi ; ++k)
						if (!((composite[size_t(k >> 3)] >> (k & 7)) & 1)) primes.push_back(start + 2 * k);
					results[i] = work(primes);
				} catch (...) { errors[i] = std::current_exception(); }
			});
		for (auto &worker : workers) worker.join();
		for (const auto &error : errors)
			if (error) std::rethrow_exception(error);
		for (auto &result : results) take(result);
	}
}

// Creates the table of the big-prime sieve. The first primes are [primes, primes + count) from the prime table, in
// ascending order. Their inverses are optional. The next primes are those in (generateFrom, generateTo], which are
// larger and which the CPU generates. The function adds the sums of each octave to the plan and creates the pool. The
// entries of each octave are in consecutive chunks, which are distributed over its slots.
void Device::Impl::configureDeep(const uint32_t *primes, const uint32_t *inverses, size_t count, uint64_t generateFrom, uint64_t generateTo,
    const DeepSieve *sieve, const PipelineOptions &o, BucketPlan &plan, TableReport &report, Profile &setup) {
	auto &d = *this;
	auto &t = d.deep;
	const auto started = Clock::now();
	t = {};
	const uint32_t chunk = o.sieveDeepChunk ? o.sieveDeepChunk : 4096;
	if (chunk < 16 || chunk > (uint32_t(1) << 20) || (chunk & (chunk - 1)))
		throw std::invalid_argument("The chunk size of the big-prime sieve must be 0 (automatic) or a power of 2 from 16 to 2^20");
	t.chunkBits = floorLog2(chunk);
	const uint64_t entriesPerChunk = uint64_t(1) << t.chunkBits;
	std::array<double, 4> powers{};
	struct Sums {
		uint32_t octave = 0;
		uint64_t count = 0, first = 0, last = 0;
		double inverseSum = 0;
		std::array<double, 4> powers{};
		void add(uint64_t p) {
			if (!count) {
				octave = floorLog2(p);
				first = p;
			}
			if (floorLog2(p) != octave) throw std::logic_error("A block of primes for the big-prime sieve is in two octaves");
			++count;
			last = p;
			const double inverse = 1.0 / double(p);
			double power = inverse;
			inverseSum += inverse;
			for (auto &sum : powers) {
				sum += power;
				power *= inverse;
			}
		}
	};
	auto merge = [&](const Sums &s) {
		if (!s.count) return;
		if (t.octaves.empty() || t.octaves.back().octave != s.octave) {
			if (!t.octaves.empty() && t.octaves.back().octave > s.octave) throw std::logic_error("The primes of the big-prime sieve are not in the correct order");
			t.octaves.emplace_back();
			t.octaves.back().octave = s.octave;
			t.octaves.back().first = s.first;
		}
		auto &oct = t.octaves.back();
		oct.count += s.count;
		oct.last = s.last;
		oct.inverseSum += s.inverseSum;
		for (size_t k = 0 ; k < powers.size() ; ++k) powers[k] += s.powers[k];
	};
	// The primes of the table come first, one octave at a time. The generated primes follow.
	std::vector<size_t> tableOctaveEnd;
	for (size_t i = 0 ; i < count ; ) {
		Sums s;
		const uint32_t octave = floorLog2(primes[i]);
		for ( ; i < count && floorLog2(primes[i]) == octave ; ++i) s.add(primes[i]);
		merge(s);
		tableOctaveEnd.push_back(i);
	}
	std::vector<uint64_t> tableCounts;
	for (const auto &oct : t.octaves) tableCounts.push_back(oct.count);
	uint64_t generated = 0;
	deepPrimeBlocks(generateFrom, generateTo, sieve, [](const std::vector<uint64_t> &block) {
        Sums s;
        for (const uint64_t p : block) s.add(p);
        return s; }, [&](const Sums &s) { merge(s); generated += s.count; });
	for (const auto &oct : t.octaves) t.primes += oct.count;
	if (!t.primes) return;
	if (t.octaves.front().first <= 4096 || t.octaves.back().last >> 34)
		throw std::invalid_argument("The big-prime sieve needs primes that are more than 4096 and less than 2^34");
	const double span = std::ldexp(1.0, int(plan.sliceBits));
	for (const auto &oct : t.octaves) plan.deepHits += span * oct.inverseSum;
	for (size_t k = 0 ; k < powers.size() ; ++k) plan.inversePowers[k] += powers[k];

	// The pool contains the chunks of each octave, the additional chunks that a launch can use, and the sink chunk. Its
	// size is correct for the buckets of the far passes that the options specify. A reservation with other passes
	// changes the shape of the rings, and it can enlarge the pool.
	const uint64_t pass = (o.sieveFarRounds == 1 ? 1 : o.sieveFarRounds ? o.sieveFarRounds
	                                                                    : 4) *
	        o.sieveWindowSegments
	    << o.segmentBits;
	uint32_t aligned = 0;
	while (aligned < DeepTable::maxBits && !((pass >> aligned) & 1)) ++aligned;
	const uint32_t bits = std::min({DeepTable::maxBits, o.sieveDeepBucketBits ? o.sieveDeepBucketBits : DeepTable::maxBits, aligned});
	uint64_t used = 0;
	for (auto &oct : t.octaves) {
		oct.firstChunk = used;
		used += (oct.count + entriesPerChunk - 1) >> t.chunkBits;
	}
	t.poolChunksUsed = used;
	t.chunks = checkedUint(used + t.slackFor(bits, bits) + 1, "deep pool chunks");
	t.sink = t.chunks - 1;
	t.spillCap = 65536;
	t.shape(0, bits);
	t.shape(1, bits);
	const size_t entryBytes = checkedBytes(uint64_t(t.chunks) << t.chunkBits, 4, "deep entries");
	const cl_mem e0 = d.buffer("deepE0", entryBytes), e1 = d.buffer("deepE1", entryBytes), e2 = d.buffer("deepE2", entryBytes);
	d.zero(e0, entryBytes, setup);
	d.zero(e1, entryBytes, setup);

	// Stores word 2 of each entry, and also t if the inverses of the table are available. This t is less than 2^32.
	for (size_t k = 0, i = 0 ; k < tableOctaveEnd.size() ; ++k) {
		const auto &oct = t.octaves[k];
		const size_t end = tableOctaveEnd[k], at = size_t(oct.firstChunk << t.chunkBits) * 4;
		std::vector<cl_uint> w2, w1;
		for (size_t j = i ; j < end ; ++j) {
			w2.push_back(cl_uint((primes[j] - (uint64_t(1) << oct.octave) - 1) >> 1));
			if (inverses) w1.push_back(cl_uint(2 * uint64_t(inverses[j]) % primes[j]));
		}
		d.write(e2, w2.size() * 4, w2.data(), setup, at);
		if (inverses) d.write(e1, w1.size() * 4, w1.data(), setup, at);
		i = end;
	}
	std::vector<uint64_t> cursor(t.octaves.size());
	for (size_t k = 0 ; k < t.octaves.size() ; ++k) cursor[k] = (t.octaves[k].firstChunk << t.chunkBits) + (k < tableCounts.size() ? tableCounts[k] : 0);
	uint64_t written = 0;
	struct Packed {
		uint32_t octave = 0;
		std::vector<cl_uint> w2;
	};
	deepPrimeBlocks(generateFrom, generateTo, sieve, [](const std::vector<uint64_t> &block) {
        Packed out;
        if (block.empty()) return out;
        out.octave = floorLog2(block.front());
        out.w2.reserve(block.size());
        for (const uint64_t p : block) out.w2.push_back(cl_uint((p - (uint64_t(1) << out.octave) - 1) >> 1));
        return out; }, [&](const Packed &block) {
        if (block.w2.empty()) return;
        size_t k = 0;
        while (k < t.octaves.size() && t.octaves[k].octave != block.octave) ++k;
        if (k == t.octaves.size()) throw std::logic_error("A prime of the big-prime sieve is not in one of the counted octaves");
        d.write(e2, block.w2.size() * 4, block.w2.data(), setup, size_t(cursor[k]) * 4);
        cursor[k] += block.w2.size(); written += block.w2.size(); });
	if (written != generated) throw std::logic_error("The two passes of the big-prime sieve found a different number of primes");

	// In generation 0, chunk i of an octave is in slot i % slots. Generation 1 is empty.
	std::vector<cl_uint> lists(size_t(t.listWords[0]), 0xffffffffu), counts(size_t(t.countWords[0]), 0);
	for (const auto &oct : t.octaves) {
		const uint64_t n = (oct.count + entriesPerChunk - 1) >> t.chunkBits;
		for (uint64_t i = 0 ; i < n ; ++i) {
			const uint64_t slot = i % oct.slots[0];
			lists[size_t(oct.listBase[0] + slot * oct.listCap[0] + i / oct.slots[0])] = cl_uint(oct.firstChunk + i);
			counts[oct.countBase[0] + slot] += cl_uint(std::min(entriesPerChunk, oct.count - (i << t.chunkBits)));
		}
	}
	for (uint32_t g = 0 ; g < 2 ; ++g) {
		const cl_mem l = d.buffer("deepLists" + std::to_string(g), checkedBytes(t.listWords[g], 4, "deep lists"));
		const cl_mem c = d.buffer("deepCounts" + std::to_string(g), checkedBytes(t.countWords[g], 4, "deep counts"));
		if (g) {
			d.zero(l, size_t(t.listWords[g]) * 4, setup, 0xffffffffu);
			d.zero(c, size_t(t.countWords[g]) * 4, setup);
		} else {
			d.write(l, lists.size() * 4, lists.data(), setup);
			d.write(c, counts.size() * 4, counts.data(), setup);
		}
	}
	std::vector<cl_uint> free(t.chunks - 1 - used);
	for (size_t i = 0 ; i < free.size() ; ++i) free[i] = cl_uint(used + i);
	const cl_mem freeIds = d.buffer("deepFree", checkedBytes(t.chunks, 4, "deep free chunks"));
	if (!free.empty()) d.write(freeIds, free.size() * 4, free.data(), setup);
	const cl_uint pool[4] = {cl_uint(free.size()), 0, 0, 0};
	d.write(d.buffer("deepPool", 16), 16, pool, setup);
	d.buffer("deepSpills", checkedBytes(uint64_t(t.spillCap) * 5, 4, "deep spills"));
	d.drain();
	t.gen = 0;
	t.active = true;
	report.deepPrimes = t.primes;
	report.deepGenerated = generated;
	report.deepLargest = t.octaves.back().last;
	report.deepBytes = 3 * uint64_t(entryBytes) + (t.listWords[0] + t.listWords[1] + t.countWords[0] + t.countWords[1] + t.chunks + 4) * 4 + uint64_t(t.spillCap) * 20;
	report.deepSeconds = elapsed(started);
}

std::vector<cl_uint> Device::Impl::deepCounts(Impl &queue, Profile &p) {
	const auto &t = deep;
	std::vector<cl_uint> counts(size_t(t.countWords[t.gen]));
	if (!counts.empty()) queue.read(buffers.at("deepCounts" + std::to_string(t.gen))->mem, counts.size() * 4, counts.data(), p);
	return counts;
}

// Calculates t of each entry for a new primorial, whose words are in GPU memory in little-endian order. Then it
// verifies up to 64 entries of each octave with GMP.
void Device::Impl::retuneDeep(cl_mem words, cl_uint count, const mpz_class &primorial, Profile &setup) {
	auto &d = *this;
	const auto &t = d.deep;
	if (!t.active) return;
	const auto counts = deepCounts(d, setup);
	const cl_mem e0 = d.buffers.at("deepE0")->mem, e1 = d.buffers.at("deepE1")->mem, e2 = d.buffers.at("deepE2")->mem;
	const cl_mem lists = d.buffers.at("deepLists" + std::to_string(t.gen))->mem;
	const unsigned width = d.anyWidth();
	const size_t local = d.groupSize(width, "deep_ring_retune", 256);
	for (const auto &oct : t.octaves)
		for (uint32_t s = 0 ; s < oct.slots[t.gen] ; ++s) {
			const cl_uint n = counts[oct.countBase[t.gen] + s];
			if (n)
				d.launchGroups(width, "deep_ring_retune", (n + local - 1) / local, local, setup, setup.rootSeconds, e0, e1, e2, cl_uint(t.chunkBits),
				    cl_uint(t.sink), lists, cl_ulong(oct.listBase[t.gen] + uint64_t(s) * oct.listCap[t.gen]), n, cl_uint(oct.octave), words, count);
		}
	d.drain();
	for (const auto &oct : t.octaves)
		for (uint32_t s = 0 ; s < oct.slots[t.gen] ; ++s) {
			const cl_uint n = std::min<cl_uint>({counts[oct.countBase[t.gen] + s], 64, cl_uint(1) << t.chunkBits});
			if (!n) continue;
			cl_uint id = 0;
			d.read(lists, 4, &id, setup, size_t(oct.listBase[t.gen] + uint64_t(s) * oct.listCap[t.gen]) * 4);
			std::vector<cl_uint> w0(n), w1(n), w2(n);
			const size_t at = (size_t(id) << t.chunkBits) * 4;
			d.read(e0, n * 4, w0.data(), setup, at);
			d.read(e1, n * 4, w1.data(), setup, at);
			d.read(e2, n * 4, w2.data(), setup, at);
			for (cl_uint i = 0 ; i < n ; ++i) {
				const uint64_t p = (uint64_t(1) << oct.octave) + 1 + 2 * uint64_t(w2[i]), twice = uint64_t(w0[i] >> 30) << 32 | w1[i];
				mpz_class prime, inverse, expected;
				mpz_import(prime.get_mpz_t(), 1, -1, 8, 0, 0, &p);
				if (!mpz_invert(inverse.get_mpz_t(), primorial.get_mpz_t(), prime.get_mpz_t()))
					throw std::runtime_error("The prime " + std::to_string(p) + " of the big-prime sieve divides the primorial");
				expected = 2 * inverse % prime;
				mpz_class actual;
				mpz_import(actual.get_mpz_t(), 1, -1, 8, 0, 0, &twice);
				if (actual != expected) throw std::runtime_error("The GPU calculated an incorrect inverse for the prime " + std::to_string(p) + " of the big-prime sieve");
			}
			break;
		}
}

std::vector<std::pair<uint64_t, uint64_t>> Device::deepInverses() {
	auto &d = *impl_;
	std::lock_guard<std::mutex> lock(d.mutex);
	std::vector<std::pair<uint64_t, uint64_t>> result;
	const auto &t = d.deep;
	if (!t.active) return result;
	Profile p;
	Impl::Commands commands(d);
	const auto counts = d.deepCounts(d, p);
	std::vector<cl_uint> lists(size_t(t.listWords[t.gen]));
	d.read(d.buffers.at("deepLists" + std::to_string(t.gen))->mem, lists.size() * 4, lists.data(), p);
	const size_t entries = size_t(t.chunks) << t.chunkBits;
	std::vector<cl_uint> w0(entries), w1(entries), w2(entries);
	d.read(d.buffers.at("deepE0")->mem, entries * 4, w0.data(), p);
	d.read(d.buffers.at("deepE1")->mem, entries * 4, w1.data(), p);
	d.read(d.buffers.at("deepE2")->mem, entries * 4, w2.data(), p);
	for (const auto &oct : t.octaves)
		for (uint32_t s = 0 ; s < oct.slots[t.gen] ; ++s)
			for (cl_uint j = 0 ; j < counts[oct.countBase[t.gen] + s] ; ++j) {
				const size_t at = size_t(lists[size_t(oct.listBase[t.gen] + uint64_t(s) * oct.listCap[t.gen] + (j >> t.chunkBits))]) << t.chunkBits | (j & ((cl_uint(1) << t.chunkBits) - 1));
				const uint64_t prime = (uint64_t(1) << oct.octave) + 1 + 2 * uint64_t(w2[at]), twice = uint64_t(w0[at] >> 30) << 32 | w1[at];
				result.emplace_back(prime, twice & 1 ? (twice + prime) / 2 : twice / 2);
			}
	std::sort(result.begin(), result.end());
	return result;
}
}
