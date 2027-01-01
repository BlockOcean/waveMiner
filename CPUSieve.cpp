// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

#include "CPUSieve.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <mutex>
#include <sstream>
#include <thread>
#if defined(__linux__)
#include <sys/mman.h>
#endif
#if defined(__x86_64__)
#include <cpuid.h>
#include <immintrin.h>
#endif

namespace CPUSieve {
namespace {
constexpr uint32_t blockPrimes(64); // Primes for each call of the presieve kernel
constexpr uint32_t maxMembers(16);
constexpr uint32_t maxGroup(8); // Maximum number of offsets for each presieve task
constexpr uint64_t mask32(0xFFFFFFFFULL);

#define CPUSIEVE_INLINE inline __attribute__((always_inline))

// Memory blocks of 8 KiB, allocated in chunks of 2 MiB. All lists of one offset share these blocks, because several
// presieve tasks fill lists at the same time. The sieve also reuses the blocks that it releases for the lists that it
// fills. The allocated memory never becomes smaller.
class Pool {
public:
	static constexpr size_t blockBytes = 8192, chunkBlocks = 256;
	Pool() = default;
	Pool(const Pool&) = delete;
	Pool& operator=(const Pool&) = delete;
	~Pool() {
		for (void *chunk : _chunks) freeChunk(chunk);
	}
	void* get() { // Throws std::bad_alloc
		std::lock_guard<std::mutex> lock(_mutex);
		if (_free.empty()) {
			constexpr size_t bytes(blockBytes*chunkBlocks);
			_chunks.reserve(_chunks.size() + 1);
			_free.reserve(_free.size() + chunkBlocks);
#if defined(_WIN32)
			void *chunk(_aligned_malloc(bytes, bytes));
#else
			void *chunk(std::aligned_alloc(bytes, bytes));
#endif
			if (chunk == nullptr) throw std::bad_alloc();
#if defined(__linux__)
			madvise(chunk, bytes, MADV_HUGEPAGE); // Reduces TLB misses when a task fills many lists
#endif
			_chunks.push_back(chunk);
			for (size_t b(chunkBlocks) ; b-- > 0 ;) _free.push_back(static_cast<char*>(chunk) + b*blockBytes);
		}
		void *block(_free.back());
		_free.pop_back();
		return block;
	}
	template <typename E> void put(std::vector<E*> &blocks) {
		if (blocks.empty()) return;
		std::lock_guard<std::mutex> lock(_mutex);
		for (E *block : blocks) _free.push_back(block);
		blocks.clear();
	}
	uint64_t bytes() const {
		std::lock_guard<std::mutex> lock(_mutex);
		return _chunks.size()*blockBytes*chunkBlocks;
	}
private:
	mutable std::mutex _mutex;
	std::vector<void*> _free, _chunks;
	static void freeChunk(void *chunk) {
#if defined(_WIN32)
		_aligned_free(chunk);
#else
		std::free(chunk);
#endif
	}
};

// Stores a line of 64 bytes with non-temporal stores, because the sieve reads the lists much later. The CPU does not
// have to read a line first if the code stores the complete line. The loads and stores have the size of one entry,
// because the entries of the line were stored one by one. A wider load would wait until these stores are in the cache.
template <typename E> CPUSIEVE_INLINE void streamLine(E *destination, const E *source) {
#if defined(__x86_64__)
	static_assert(sizeof(E) == 4 || sizeof(E) == 8, "4- or 8-byte entries");
	if constexpr (sizeof(E) == 4) {
		const int *from(reinterpret_cast<const int*>(source));
		int *to(reinterpret_cast<int*>(destination));
		for (int i(0) ; i < 16 ; i++) _mm_stream_si32(to + i, from[i]);
	}
	else {
		const long long *from(reinterpret_cast<const long long*>(source));
		long long *to(reinterpret_cast<long long*>(destination));
		for (int i(0) ; i < 8 ; i++) _mm_stream_si64(to + i, from[i]);
	}
#else
	std::memcpy(destination, source, 64);
#endif
}
CPUSIEVE_INLINE void streamFence() { // Required before another thread reads the lines that streamLine stored
#if defined(__x86_64__)
	_mm_sfence();
#endif
}

// One list of entries for each segment, in blocks from a Pool. push() adds an entry to the staging line of the list,
// which is a copy of its last cache line. streamLine stores each full line in the list. A task that fills many lists
// therefore has a cache miss and a TLB miss only once for each line, not for each entry. finish() stores the partial
// lines, and it must run before the lists are read. Only one thread at a time can use an object.
template <typename E> class Lists {
public:
	static constexpr size_t blockEntries = Pool::blockBytes/sizeof(E), lineEntries = 64/sizeof(E);
	void setup(const uint32_t lists, Pool *pool) {
		_pool = pool;
		_blocks.assign(lists, {});
		_line.assign(lists, nullptr);
		_end.assign(lists, nullptr);
		_count.assign(lists, 0);
		_stage.assign(lists, Line{});
	}
	CPUSIEVE_INLINE void push(const uint32_t list, const E &e) {
		uint32_t c(_count[list]);
		_stage[list].e[c] = e;
		if (++c == lineEntries) {
			_flushLine(list);
			c = 0;
		}
		_count[list] = c;
	}
	void finish() {
		for (uint32_t list(0) ; list < _count.size() ; list++) {
			if (!_count[list]) continue;
			if (_line[list] == _end[list]) _grow(list);
			std::memcpy(_line[list], _stage[list].e, _count[list]*sizeof(E)); // Later entries complete this line
		}
		streamFence();
	}
	// Calls f(entries, count) for each block of the list. finish() must run first.
	template <class Fn> CPUSIEVE_INLINE void forEach(const uint32_t list, Fn f) const {
		const auto &blocks(_blocks[list]);
		for (size_t i(0) ; i < blocks.size() ; i++)
			f(blocks[i], i + 1 < blocks.size() ? blockEntries : static_cast<size_t>(_line[list] - blocks[i]) + _count[list]);
	}
	void release(const uint32_t list) {
		_pool->put(_blocks[list]);
		_line[list] = _end[list] = nullptr;
		_count[list] = 0;
	}
	void releaseAll() {
		for (uint32_t list(0) ; list < _blocks.size() ; list++) release(list);
	}
private:
	struct alignas(64) Line {E e[lineEntries];};
	Pool *_pool{nullptr};
	std::vector<std::vector<E*>> _blocks;
	std::vector<E*> _line, _end; // The next line to store in the last block, and the end of this block
	std::vector<uint32_t> _count; // Entries in the staging line
	std::vector<Line> _stage;
	void _grow(const uint32_t list) {
		E *block(static_cast<E*>(_pool->get()));
		_blocks[list].push_back(block);
		_line[list] = block;
		_end[list] = block + blockEntries;
	}
	void _flushLine(const uint32_t list) {
		if (_line[list] == _end[list]) _grow(list);
		streamLine(_line[list], _stage[list].e);
		_line[list] += lineEntries;
	}
};

struct alignas(8) Bucket {uint32_t p, f;}; // A prime and its next position in the job, stored as one word of 8 bytes

// Arithmetic modulo primes of 32 bits, in a form that the compiler can vectorize. The 64-bit lanes contain values less
// than 2^32, so that each product is a multiplication of 32x32 -> 64 bits (pmuludq).
CPUSIEVE_INLINE uint64_t lo32(const uint64_t x) {return x & mask32;}
CPUSIEVE_INLINE double toDouble(const uint64_t x) { // x < 2^32
	double d;
	const uint64_t bits(x | 0x4330000000000000ULL); // 2^52 + x
	std::memcpy(&d, &bits, sizeof(d));
	return d - 4503599627370496.;
}
// Returns floor(w*2^32/p) for w < p < 2^32. Shoup's method uses this constant for multiplications by w mod p.
CPUSIEVE_INLINE uint64_t shoupConstant(const uint64_t w, const uint64_t p) {
	const double q(toDouble(w)*4294967296./toDouble(p) + 4503599627370496.); // Rounded to floor or floor + 1
	uint64_t bits;
	std::memcpy(&bits, &q, sizeof(bits));
	const uint64_t qi(lo32(bits - 0x4330000000000000ULL)); // floor <= 2^32 - 2, so that floor + 1 fits
	const int64_t r(static_cast<int64_t>((w << 32) - qi*p));
	return r < 0 ? qi - 1 : qi;
}
// Returns a*w mod p for a, w < 2^32, w < p and wq = shoupConstant(w, p). The value a*w - floor(a*wq/2^32)*p is in
// [0, 2p).
CPUSIEVE_INLINE uint64_t shoupMul(const uint64_t a, const uint64_t w, const uint64_t wq, const uint64_t p) {
	const uint64_t q((lo32(a)*lo32(wq)) >> 32);
	const uint64_t r(lo32(a)*lo32(w) - q*lo32(p));
	const int64_t d(static_cast<int64_t>(r - p));
	return d < 0 ? r : static_cast<uint64_t>(d);
}
CPUSIEVE_INLINE uint64_t addMod64(const uint64_t x, const uint64_t y, const uint64_t p) { // x, y < p
	const int64_t d(static_cast<int64_t>(x + y - p));
	return d < 0 ? x + y : static_cast<uint64_t>(d);
}
CPUSIEVE_INLINE uint64_t subMod64(const uint64_t x, const uint64_t y, const uint64_t p) { // x, y < p
	const int64_t d(static_cast<int64_t>(x - y));
	return d < 0 ? static_cast<uint64_t>(d) + p : static_cast<uint64_t>(d);
}
CPUSIEVE_INLINE uint32_t subMod32(const uint32_t x, const uint32_t y, const uint32_t p) { // x, y < p
	const uint32_t d(x - y);
	return x < y ? d + p : d;
}

// Returns -M/P mod p = -k mod p = -REDC(t*V) for t = k*2^(-32n) mod p (t <= p). The parameter `inverse` is
// 1/p mod 2^32, and v is V.
CPUSIEVE_INLINE uint32_t finishRemainder(const uint64_t t, const uint64_t p, const uint32_t inverse, const uint64_t v) {
	const uint64_t product(t*v); // <= p*(p - 1) < p*2^32
	const uint64_t m(lo32(lo32(product)*inverse));
	const int64_t u(static_cast<int64_t>(product >> 32) - static_cast<int64_t>((m*p) >> 32)); // k mod p, in (-p, p)
	const uint64_t r(u < 0 ? static_cast<uint64_t>(u + static_cast<int64_t>(p)) : static_cast<uint64_t>(u));
	return static_cast<uint32_t>(r == 0 ? 0 : p - r);
}

// Calculates the remainders A = -M/P mod p = -k mod p of L primes. Montgomery reductions of the digits of k, from the
// lowest digit, calculate t = k*2^(-32n) mod p, and t is always at most p. Then REDC(t*V) with V = 2^(32(n + 1)) mod p
// returns k mod p.
template <size_t L> CPUSIEVE_INLINE void remainderLanes(const uint32_t *primes, const uint32_t *vs, uint32_t *out, const uint32_t *digits, const uint32_t n) {
	uint64_t t[L], p[L], negInverse[L], inverse[L];
	for (size_t l(0) ; l < L ; l++) {
		const uint32_t q(primes[l]);
		uint32_t inv((q*3U) ^ 2U); // 1/q mod 2^5
		inv *= 2U - q*inv; // 2^10
		inv *= 2U - q*inv; // 2^20
		inv *= 2U - q*inv; // 2^40
		p[l] = q;
		inverse[l] = inv;
		negInverse[l] = static_cast<uint32_t>(0U - inv);
		t[l] = 0;
	}
	for (uint32_t d(0) ; d < n ; d++) {
		const uint64_t digit(digits[d]);
		for (size_t l(0) ; l < L ; l++) {
			const uint64_t x(t[l] + digit); // t <= p, so x < 2^33
			const uint64_t m(lo32(lo32(x)*negInverse[l]));
			t[l] = (x + m*p[l]) >> 32; // x + m*p <= 2^32*p + 2^32 - 1 < 2^64, and the result is at most p
		}
	}
	for (size_t l(0) ; l < L ; l++) out[l] = finishRemainder(t[l], p[l], static_cast<uint32_t>(inverse[l]), vs[l]);
}

// Processes L primes at the same time. L must provide enough independent vectors to cover the latency of the
// multiplications.
template <size_t L> CPUSIEVE_INLINE void remaindersT(const uint32_t *primes, const uint32_t *vs, uint32_t *out, const size_t count, const uint32_t *digits, const uint32_t n) {
	size_t i(0);
	for ( ; i + L <= count ; i += L) remainderLanes<L>(primes + i, vs + i, out + i, digits, n);
	for ( ; i < count ; i++) remainderLanes<1>(primes + i, vs + i, out + i, digits, n);
}

struct BlockIn {
	const uint32_t *p, *w, *a; // Primes, 1/P mod p, -M/P mod p
	uint32_t n; // <= blockPrimes
};
struct Group {
	uint32_t members, offsets;
	uint64_t c[maxMembers]; // c_k
	uint64_t o[maxGroup]; // o_j
};
struct BlockOut {
	alignas(64) uint32_t f[maxGroup][maxMembers][blockPrimes]; // The first position f_{j,k} of each prime
};

// Calculates the first positions for a block of primes and a group of offsets:
// f_{j,k} = -(M + o_j + c_k)/P mod p = A - o_j/P - c_k/P (mod p)
CPUSIEVE_INLINE void presieveBlockT(const BlockIn &in, const Group &group, BlockOut &out) {
	constexpr uint32_t B(blockPrimes);
	alignas(64) uint64_t p[B], w[B], wq[B], g[B], gq[B], base[B], delta[B], a[B];
	alignas(64) uint32_t p32[B], e32[B], c32[maxMembers][B];
	for (uint32_t i(0) ; i < B ; i++) { // From n on, the largest 32-bit prime, whose results are not used
		p[i] = i < in.n ? in.p[i] : 4294967291U;
		w[i] = i < in.n ? in.w[i] : 1U;
		a[i] = i < in.n ? in.a[i] : 0U;
		p32[i] = static_cast<uint32_t>(p[i]);
	}
	for (uint32_t i(0) ; i < B ; i++) wq[i] = shoupConstant(w[i], p[i]);
	for (uint32_t i(0) ; i < B ; i++) g[i] = lo32(0 - wq[i]*p[i]); // 2^32/P mod p = w*2^32 - wq*p
	for (uint32_t i(0) ; i < B ; i++) gq[i] = shoupConstant(g[i], p[i]);
	for (uint32_t k(0) ; k < group.members ; k++) {
		const uint64_t c(group.c[k]);
		for (uint32_t i(0) ; i < B ; i++) c32[k][i] = static_cast<uint32_t>(shoupMul(c, w[i], wq[i], p[i]));
	}
	// o/P mod p = (o mod 2^32)/P + (o >> 32)*(2^32/P), with o < 2^64
	const auto timesInverse([&](const uint64_t o, uint64_t *r) {
		const uint64_t low(o & mask32), high(o >> 32);
		for (uint32_t i(0) ; i < B ; i++) r[i] = addMod64(shoupMul(low, w[i], wq[i], p[i]), shoupMul(high, g[i], gq[i], p[i]), p[i]);
	});
	uint64_t lastStep(0);
	bool negative(false);
	for (uint32_t j(0) ; j < group.offsets ; j++) {
		if (j == 0) timesInverse(group.o[0], base);
		else { // Add or subtract step/P mod p, and calculate it again only if the step changes
			const bool down(group.o[j] < group.o[j - 1]);
			const uint64_t step(down ? group.o[j - 1] - group.o[j] : group.o[j] - group.o[j - 1]);
			if (j == 1 || step != lastStep || down != negative) {
				timesInverse(step, delta);
				lastStep = step;
				negative = down;
			}
			if (down) {for (uint32_t i(0) ; i < B ; i++) base[i] = subMod64(base[i], delta[i], p[i]);}
			else {for (uint32_t i(0) ; i < B ; i++) base[i] = addMod64(base[i], delta[i], p[i]);}
		}
		for (uint32_t i(0) ; i < B ; i++) e32[i] = static_cast<uint32_t>(subMod64(a[i], base[i], p[i]));
		for (uint32_t k(0) ; k < group.members ; k++) {
			uint32_t *f(out.f[j][k]);
			for (uint32_t i(0) ; i < B ; i++) f[i] = subMod32(e32[i], c32[k][i], p32[i]);
		}
	}
}

// Stores the values less than `limit` without gaps at out, and returns their number. n can have any value. out must
// have space for n + 16 values.
CPUSIEVE_INLINE size_t belowScalar(const uint32_t *v, const size_t n, const uint32_t limit, uint32_t *out) {
	size_t c(0);
	for (size_t i(0) ; i < n ; i++) {
		out[c] = v[i];
		c += v[i] < limit;
	}
	return c;
}

// Marks the hits of the small primes with m = floor(S/p), that is S/(m + 1) < p < S/m. Each member has m hits, and one
// more hit if it is in the segment.
constexpr uint32_t smallBands(15);
template <uint32_t m> void sieveBand(uint64_t *bitmap, const uint32_t *primes, uint32_t *state, const uint64_t count, const uint32_t K, const uint32_t S) {
	const uint32_t mask(S - 1);
	for (uint64_t i(0) ; i < count ; i++) {
		const uint32_t p(primes[i]);
		for (uint32_t kk(0) ; kk < K ; kk++) {
			uint32_t x(state[kk]);
			for (uint32_t t(0) ; t < m ; t++) {
				bitmap[x >> 6] |= uint64_t(1) << (x & 63);
				x += p;
			}
			const uint32_t hit(x < S);
			bitmap[(x & mask) >> 6] |= uint64_t(hit) << (x & 63);
			x += hit*p;
			state[kk] = x - S;
		}
		state += K;
	}
}

// The small primes [from, to) for a block of `size` bits. The indices start at the first sieving prime of the table.
// The states of a prime are the next positions of its members in the block. The primes up to size/16 (before loopEnd)
// use one loop for each member. The larger primes are in bands with the same m = floor(size/p), from
// band[smallBands - m] to band[smallBands - m + 1].
struct SmallRange {
	uint64_t from{0}, to{0}, loopEnd{0};
	uint64_t band[smallBands + 1]{};
	uint32_t size{0};
	// The array `primes` starts at index 0, the first sieving prime.
	void set(const uint32_t *primes, const uint64_t lo, const uint64_t hi, const uint32_t blockSize) {
		from = lo;
		to = hi;
		size = blockSize;
		loopEnd = std::lower_bound(primes + lo, primes + hi, blockSize/16 + 1) - primes; // The bands have p > size/16
		for (uint32_t m(smallBands) ; m >= 1 ; m--) // p > size/(m + 1), that is p >= floor(size/(m + 1)) + 1
			band[smallBands - m] = std::max(loopEnd, static_cast<uint64_t>(std::lower_bound(primes + lo, primes + hi, blockSize/(m + 1) + 1) - primes));
		band[smallBands] = hi;
	}
};
inline void sieveSmall(uint64_t *bitmap, const uint32_t *primes, uint32_t *states, const SmallRange &r, const uint32_t K) {
	const uint32_t size(r.size);
	for (uint64_t i(r.from) ; i < r.loopEnd ; i++) {
		const uint32_t p(primes[i]);
		uint32_t *state(states + i*K);
		for (uint32_t kk(0) ; kk < K ; kk++) {
			uint32_t x(state[kk]);
			while (x < size) {
				bitmap[x >> 6] |= uint64_t(1) << (x & 63);
				x += p;
			}
			state[kk] = x - size;
		}
	}
	for (uint32_t m(smallBands) ; m >= 1 ; m--) {
		const uint64_t from(r.band[smallBands - m]), to(r.band[smallBands - m + 1]);
		if (from >= to) continue;
		switch (m) {
#define CPUSIEVE_BAND(M) case M: sieveBand<M>(bitmap, primes + from, states + from*K, to - from, K, size); break;
			CPUSIEVE_BAND(1) CPUSIEVE_BAND(2) CPUSIEVE_BAND(3) CPUSIEVE_BAND(4) CPUSIEVE_BAND(5) CPUSIEVE_BAND(6) CPUSIEVE_BAND(7) CPUSIEVE_BAND(8)
			CPUSIEVE_BAND(9) CPUSIEVE_BAND(10) CPUSIEVE_BAND(11) CPUSIEVE_BAND(12) CPUSIEVE_BAND(13) CPUSIEVE_BAND(14) CPUSIEVE_BAND(15)
#undef CPUSIEVE_BAND
		}
	}
}

struct Kernels {
	void (*remainders)(const uint32_t*, const uint32_t*, uint32_t*, size_t, const uint32_t*, uint32_t);
	void (*presieveBlock)(const BlockIn&, const Group&, BlockOut&);
	size_t (*below)(const uint32_t*, size_t, uint32_t, uint32_t*); // n must be a multiple of 16
};

#if defined(__x86_64__)
// The shuffles that move the selected lanes of a 4-bit mask (pshufb) or an 8-bit mask (vpermd) to the front.
struct PackTables {
	alignas(16) uint8_t sse[16][16];
	alignas(32) uint32_t avx2[256][8];
	PackTables() {
		for (uint32_t m(0) ; m < 16 ; m++) {
			uint32_t c(0);
			std::memset(sse[m], 0x80, 16);
			for (uint32_t l(0) ; l < 4 ; l++) {
				if (!(m & (1U << l))) continue;
				for (uint32_t b(0) ; b < 4 ; b++) sse[m][4*c + b] = static_cast<uint8_t>(4*l + b);
				c++;
			}
		}
		for (uint32_t m(0) ; m < 256 ; m++) {
			uint32_t c(0);
			for (uint32_t l(0) ; l < 8 ; l++) avx2[m][l] = 0;
			for (uint32_t l(0) ; l < 8 ; l++) {
				if (m & (1U << l)) avx2[m][c++] = l;
			}
		}
	}
};
const PackTables packTables;

namespace isaBase {
#define CPUSIEVE_TARGET
#define CPUSIEVE_BITS 128
#include "CPUSieveKernels.inc"
#undef CPUSIEVE_TARGET
#undef CPUSIEVE_BITS
}
namespace isaAVX { // Sandy Bridge and Ivy Bridge: SSE4.2 and integer vectors of 128 bits
#define CPUSIEVE_TARGET __attribute__((target("avx,sse4.2,popcnt")))
#define CPUSIEVE_BITS 128
#define CPUSIEVE_SSE41
#include "CPUSieveKernels.inc"
#undef CPUSIEVE_TARGET
#undef CPUSIEVE_BITS
#undef CPUSIEVE_SSE41
}
namespace isaAVX2 {
#define CPUSIEVE_TARGET __attribute__((target("avx2,bmi,bmi2,popcnt,lzcnt")))
#define CPUSIEVE_BITS 256
#include "CPUSieveKernels.inc"
#undef CPUSIEVE_TARGET
#undef CPUSIEVE_BITS
}
namespace isaAVX512 {
#define CPUSIEVE_TARGET __attribute__((target("avx512f,avx512vl,avx512bw,avx512dq,avx2,bmi,bmi2,popcnt,lzcnt")))
#define CPUSIEVE_BITS 512
#include "CPUSieveKernels.inc"
#undef CPUSIEVE_TARGET
#undef CPUSIEVE_BITS
}

bool osSaves(const uint32_t mask) {
	unsigned int eax, ebx, ecx, edx;
	if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx) || !(ecx & (1U << 27))) return false; // OSXSAVE
	uint32_t low, high;
	__asm__ volatile("xgetbv" : "=a"(low), "=d"(high) : "c"(0));
	return (low & mask) == mask;
}
#else
void remaindersScalar(const uint32_t *p, const uint32_t *v, uint32_t *o, size_t c, const uint32_t *d, uint32_t n) {remaindersT<16>(p, v, o, c, d, n);}
void presieveScalar(const BlockIn &in, const Group &g, BlockOut &o) {presieveBlockT(in, g, o);}
size_t belowBase(const uint32_t *v, size_t n, uint32_t limit, uint32_t *out) {return belowScalar(v, n, limit, out);}
#endif

Kernels kernels(const ISA isa) {
#if defined(__x86_64__)
	if (isa == ISA::AVX512) return {isaAVX512::remainders, isaAVX512::presieveBlock, isaAVX512::below};
	if (isa == ISA::AVX2) return {isaAVX2::remainders, isaAVX2::presieveBlock, isaAVX2::below};
	if (isa == ISA::AVX) return {isaAVX::remainders, isaAVX::presieveBlock, isaAVX::below};
	return {isaBase::remainders, isaBase::presieveBlock, isaBase::below};
#else
	return {remaindersScalar, presieveScalar, belowBase};
#endif
}

bool supported(const ISA isa) {
#if defined(__x86_64__)
	if (isa == ISA::Base) return true;
	unsigned int eax, ebx, ecx, edx;
	if (!__get_cpuid(1, &eax, &ebx, &ecx, &edx)) return false;
	const bool sse42(ecx & (1U << 20)), popcnt(ecx & (1U << 23)), avx(ecx & (1U << 28)), ssse3(ecx & (1U << 9)), sse41(ecx & (1U << 19));
	if (!(sse42 && sse41 && ssse3 && popcnt && avx && osSaves(0x6))) return false;
	if (isa == ISA::AVX) return true;
	if (__get_cpuid_max(0, nullptr) < 7) return false;
	__cpuid_count(7, 0, eax, ebx, ecx, edx);
	const bool avx2(ebx & (1U << 5)), bmi1(ebx & (1U << 3)), bmi2(ebx & (1U << 8));
	if (!(avx2 && bmi1 && bmi2)) return false;
	if (isa == ISA::AVX2) return true;
	const bool f(ebx & (1U << 16)), dq(ebx & (1U << 17)), bw(ebx & (1U << 30)), vl(ebx & (1U << 31));
	return f && dq && bw && vl && osSaves(0xE6);
#else
	return isa == ISA::Base;
#endif
}

uint64_t powMod(uint64_t base, uint64_t exponent, const uint64_t p) { // base < p < 2^32
	uint64_t result(1 % p);
	while (exponent) {
		if (exponent & 1) result = result*base % p;
		base = base*base % p;
		exponent >>= 1;
	}
	return result;
}
}

ISA bestISA() {
	for (ISA isa : {ISA::AVX512, ISA::AVX2, ISA::AVX})
		if (supported(isa)) return isa;
	return ISA::Base;
}

const char* name(const ISA isa) {
	switch (isa) {
		case ISA::AVX512: return "AVX-512";
		case ISA::AVX2: return "AVX2";
		case ISA::AVX: return "AVX";
		default: return "SSE2";
	}
}

#ifdef CPUSIEVE_PROFILE
std::atomic<uint64_t> profileCycles[8]; // For each tier, the cycles of the kernel and then of the lists
#endif

struct Engine::Impl {
	Setup s;
	ISA isa{ISA::Base};
	Kernels k{};
	uint32_t bits{0}, segments{0}, members{0}, offsets{0};
	uint64_t S{0}, F{0};
	uint64_t smallEnd{0}, bucketEnd{0}, multiEnd{0}; // First index with p >= S, p >= the bucket limit, p >= F
	SmallRange levels[3]; // The small primes for the sub-blocks, the mid blocks and the complete segment
	std::vector<uint32_t> v; // 2^(32(maxDigits + 1)) mod p, at index - first
	std::vector<uint32_t> a; // -M/P mod p, at index - first
	std::vector<uint32_t> digits; // The maxDigits digits of k = M/P, the lowest digit first
	bool fastRemainders{false};
	mpz_class M;
	std::vector<uint64_t> partStart; // The parts + 1 limits of the parts of [first, count)
	uint32_t parts{0}, groups{0}, remainderParts{0};
	struct Offset {
		Pool pool; // The blocks of the lists of this offset
		std::vector<uint32_t> small; // The next position in the segment for each member of the small primes
		Lists<Bucket> buckets; // The bucket primes after their first hit
		std::vector<Lists<Bucket>> firstBuckets; // The first hits of the bucket primes, for each part
		std::vector<Lists<uint32_t>> far; // The hits of all primes from the bucket limit on, for each part
		double seconds[3]{}; // Time in sieve() for the small, bucket and far primes
	};
	std::vector<Offset> offsetData;

	void presieveRange(uint32_t part, uint32_t group, uint64_t from, uint64_t to, const std::atomic<bool> &current);
};

Engine::Engine() : _impl(std::make_unique<Impl>()) {}
Engine::~Engine() = default;
ISA Engine::isa() const {return _impl->isa;}

bool Engine::init(const Setup &setup, std::string &error) {
	Impl &e(*_impl);
	e.s = setup;
	const Setup &s(e.s);
	const auto fail([&](const std::string &message) {error = message; return false;});
	if (s.primes == nullptr || s.inverses == nullptr || s.first >= s.count) return fail("There are no primes for the CPU sieve. Set a higher PrimeTableLimit.");
	if (s.sieveBits < 10 || s.sieveBits > 31) return fail("SieveBits must be a number from 10 to 31 for the CPU sieve.");
	if (s.segments < 1) return fail("SieveIterations must be 1 or more.");
	e.bits = s.sieveBits;
	e.S = uint64_t(1) << s.sieveBits;
	e.segments = s.segments;
	e.F = e.S*s.segments;
	if (e.F > (uint64_t(1) << 32)) return fail("SieveIterations*2^SieveBits must be 2^32 or less for the CPU sieve.");
	if (s.members.empty() || s.members.size() > maxMembers) return fail("The CPU sieve needs a pattern of 1 to " + std::to_string(maxMembers) + " members.");
	for (const auto c : s.members) {if (c >= (uint64_t(1) << 32)) return fail("The offsets of the pattern must be less than 2^32");}
	if (s.offsets.empty()) return fail("There are no primorial offsets for the CPU sieve");
	if (s.primes[s.count - 1] > 4294967291U) return fail("The primes for the CPU sieve must be less than 2^32");
	if (s.offsetsPerTask < 1 || s.offsetsPerTask > maxGroup) return fail("The number of offsets for each task must be from 1 to " + std::to_string(maxGroup));
	e.isa = s.isa.value_or(bestISA());
	if (!supported(e.isa)) return fail(std::string("This CPU does not have ") + name(e.isa) + ". Set CPUSieveISA = Auto.");
	e.k = kernels(e.isa);
	e.members = static_cast<uint32_t>(s.members.size());
	e.offsets = static_cast<uint32_t>(s.offsets.size());
	e.smallEnd = std::lower_bound(s.primes + s.first, s.primes + s.count, e.S) - s.primes;
	if (s.bucketLimit && (s.bucketLimit < e.S || s.bucketLimit > e.F)) return fail("The bucket limit must be from 2^SieveBits to SieveIterations*2^SieveBits");
	e.bucketEnd = std::lower_bound(s.primes + s.first, s.primes + s.count, s.bucketLimit ? s.bucketLimit : e.F) - s.primes;
	e.multiEnd = std::lower_bound(s.primes + s.first, s.primes + s.count, e.F) - s.primes;
	{
		const uint32_t subBits(std::min(s.sieveBits, std::max<uint32_t>(s.subBlockBits, 10))), midBits(std::min(s.sieveBits, std::max(s.midBlockBits, subBits)));
		const uint32_t *primes(s.primes + s.first);
		const uint64_t smallCount(e.smallEnd - s.first);
		const auto below([&](const uint32_t blockBits) {
			return blockBits < s.sieveBits ? static_cast<uint64_t>(std::lower_bound(primes, primes + smallCount, uint64_t(1) << blockBits) - primes) : smallCount;
		});
		const uint64_t subEnd(below(subBits)), midEnd(std::max(subEnd, below(midBits)));
		e.levels[0].set(primes, 0, subEnd, uint32_t(1) << subBits);
		e.levels[1].set(primes, subEnd, midEnd, uint32_t(1) << midBits);
		e.levels[2].set(primes, midEnd, smallCount, static_cast<uint32_t>(e.S));
	}
	const uint64_t n(s.count - s.first);
	try {
		e.a.assign(n, 0);
		e.digits.assign(s.maxDigits, 0);
		if (s.maxDigits) {
			e.v.assign(n, 0);
			const uint32_t threads(std::max<uint32_t>(s.threads, 1));
			std::vector<std::thread> workers;
			for (uint32_t t(0) ; t < threads ; t++) {
				workers.emplace_back([&, t] {
					// The table contains (2^32)^(maxDigits + 1) mod p.
					const uint64_t from(n*t/threads), to(n*(t + 1)/threads), exponent(s.maxDigits + 1);
					uint64_t lastPrime(0), power(0);
					for (uint64_t i(from) ; i < to ; i++) {
						const uint64_t p(s.primes[s.first + i]);
						if (p != lastPrime) power = powMod((uint64_t(1) << 32) % p, exponent, p);
						lastPrime = p;
						e.v[i] = static_cast<uint32_t>(power);
					}
				});
			}
			for (auto &worker : workers) worker.join();
		}
		e.groups = (e.offsets + s.offsetsPerTask - 1)/s.offsetsPerTask;
		// Each part of the primes requires approximately the same time. A small or bucket prime costs one push for each
		// member. A far prime costs the vector calculation and F/p hits for each member.
		e.parts = std::max<uint32_t>(1, (std::max<uint32_t>(s.tasksWanted, 1) + e.groups - 1)/e.groups);
		const auto work([&](const uint64_t i) {
			const double p(s.primes[i]);
			return p < static_cast<double>(e.F) ? 3. : 0.4 + 3.*static_cast<double>(e.F)/p;
		});
		double total(0.);
		for (uint64_t i(s.first) ; i < s.count ; i++) total += work(i);
		e.partStart.assign(1, s.first);
		double done(0.);
		for (uint64_t i(s.first) ; i < s.count && e.partStart.size() < e.parts ; i++) {
			done += work(i);
			if (done >= total*static_cast<double>(e.partStart.size())/e.parts) e.partStart.push_back(i + 1);
		}
		e.partStart.push_back(s.count);
		e.parts = static_cast<uint32_t>(e.partStart.size() - 1);
		e.remainderParts = std::max<uint32_t>(1, s.tasksWanted);
		e.offsetData = std::vector<Impl::Offset>(e.offsets);
		for (auto &o : e.offsetData) {
			o.small.assign((e.smallEnd - s.first)*e.members, 0);
			o.buckets.setup(e.segments, &o.pool);
			o.firstBuckets.resize(e.parts);
			o.far.resize(e.parts);
			for (uint32_t r(0) ; r < e.parts ; r++) {
				o.firstBuckets[r].setup(e.segments, &o.pool);
				o.far[r].setup(e.segments, &o.pool);
			}
		}
	}
	catch (const std::bad_alloc&) {
		return fail("There is not enough memory for the CPU sieve. Set a lower PrimeTableLimit or SieveWorkers.");
	}
	return true;
}

bool Engine::beginJob(const mpz_class &M) {
	Impl &e(*_impl);
	e.M = M;
	// -M/P mod p = -k mod p with k = M/P. This is faster because k has only a few digits, but M has dozens.
	e.fastRemainders = e.s.maxDigits > 0 && mpz_sgn(M.get_mpz_t()) >= 0 && mpz_sgn(e.s.primorial.get_mpz_t()) > 0 && mpz_divisible_p(M.get_mpz_t(), e.s.primorial.get_mpz_t());
	mpz_class k;
	if (e.fastRemainders) {
		mpz_divexact(k.get_mpz_t(), M.get_mpz_t(), e.s.primorial.get_mpz_t());
		e.fastRemainders = 2*mpz_size(k.get_mpz_t()) <= e.s.maxDigits;
	}
	if (e.fastRemainders) {
		const size_t limbs(mpz_size(k.get_mpz_t()));
		std::fill(e.digits.begin(), e.digits.end(), 0);
		for (size_t l(0) ; l < limbs ; l++) {
			const uint64_t limb(mpz_getlimbn(k.get_mpz_t(), l));
			e.digits[2*l] = static_cast<uint32_t>(limb);
			e.digits[2*l + 1] = static_cast<uint32_t>(limb >> 32);
		}
	}
	for (auto &o : e.offsetData) {
		o.buckets.releaseAll();
		for (auto &l : o.firstBuckets) l.releaseAll();
		for (auto &l : o.far) l.releaseAll();
	}
	return e.fastRemainders;
}

uint32_t Engine::remainderTasks() const {return _impl->remainderParts;}

void Engine::remainders(const uint32_t task, const std::atomic<bool> &current) {
	Impl &e(*_impl);
	const uint64_t n(e.s.count - e.s.first), from(n*task/e.remainderParts), to(n*(task + 1)/e.remainderParts);
	constexpr uint64_t chunk(16384);
	for (uint64_t i(from) ; i < to ; i += chunk) {
		if (!current.load(std::memory_order_relaxed)) return;
		const uint64_t end(std::min(to, i + chunk));
		if (e.fastRemainders)
			e.k.remainders(e.s.primes + e.s.first + i, e.v.data() + i, e.a.data() + i, end - i, e.digits.data(), e.s.maxDigits);
		else {
			for (uint64_t j(i) ; j < end ; j++) {
				const uint64_t p(e.s.primes[e.s.first + j]), r(mpz_fdiv_ui(e.M.get_mpz_t(), static_cast<unsigned long>(p)));
				e.a[j] = static_cast<uint32_t>((p - r) % p*e.s.inverses[e.s.first + j] % p);
			}
		}
	}
}

uint32_t Engine::presieveTasks() const {return _impl->parts*_impl->groups;}

void Engine::presieve(const uint32_t task, const std::atomic<bool> &current) {
	Impl &e(*_impl);
	const uint32_t part(task/e.groups), group(task % e.groups);
	const uint64_t from(e.partStart[part]), to(e.partStart[part + 1]);
	// The ranges of the tiers in this part.
	const uint64_t bounds[5] = {from, std::clamp(e.smallEnd, from, to), std::clamp(e.bucketEnd, from, to), std::clamp(e.multiEnd, from, to), to};
	for (int tier(0) ; tier < 4 ; tier++) {
		if (bounds[tier] < bounds[tier + 1]) e.presieveRange(part, group, bounds[tier], bounds[tier + 1], current);
	}
	const uint32_t j0(group*e.s.offsetsPerTask), j1(std::min(e.offsets, j0 + e.s.offsetsPerTask));
	for (uint32_t j(j0) ; j < j1 ; j++) { // Completes the lists for the sieve
		e.offsetData[j].firstBuckets[part].finish();
		e.offsetData[j].far[part].finish();
	}
}

void Engine::Impl::presieveRange(const uint32_t part, const uint32_t groupIndex, const uint64_t from, const uint64_t to, const std::atomic<bool> &current) {
	Group group;
	group.members = members;
	for (uint32_t k(0) ; k < members ; k++) group.c[k] = s.members[k];
	const uint32_t j0(groupIndex*s.offsetsPerTask);
	group.offsets = std::min(s.offsetsPerTask, offsets - j0);
	for (uint32_t j(0) ; j < group.offsets ; j++) group.o[j] = s.offsets[j0 + j];
	thread_local std::unique_ptr<BlockOut> out;
	thread_local std::vector<uint32_t> hits;
	if (!out) out = std::make_unique<BlockOut>();
	hits.resize(maxMembers*blockPrimes + 16);
	const uint32_t K(members), shift(bits);
	const uint32_t tier(to <= smallEnd ? 0 : (to <= bucketEnd ? 1 : (to <= multiEnd ? 3 : 2)));
	for (uint64_t i(from) ; i < to ; i += blockPrimes) {
		if (!current.load(std::memory_order_relaxed)) return;
		const uint32_t n(static_cast<uint32_t>(std::min<uint64_t>(blockPrimes, to - i)));
		const BlockIn in{s.primes + i, s.inverses + i, a.data() + (i - s.first), n};
#ifdef CPUSIEVE_PROFILE
		const uint64_t c0(__rdtsc());
#endif
		k.presieveBlock(in, group, *out);
#ifdef CPUSIEVE_PROFILE
		const uint64_t c1(__rdtsc());
		profileCycles[2*tier].fetch_add(c1 - c0, std::memory_order_relaxed);
		struct Add {uint32_t tier; uint64_t c; ~Add() {profileCycles[2*tier + 1].fetch_add(__rdtsc() - c, std::memory_order_relaxed);}} add{tier, c1};
#endif
		for (uint32_t jj(0) ; jj < group.offsets ; jj++) {
			Offset &o(offsetData[j0 + jj]);
			if (tier == 0) {
				uint32_t *state(o.small.data() + (i - s.first)*K);
				for (uint32_t ii(0) ; ii < n ; ii++)
					for (uint32_t kk(0) ; kk < K ; kk++) state[ii*K + kk] = out->f[jj][kk][ii];
			}
			else if (tier == 1) {
				Lists<Bucket> &lists(o.firstBuckets[part]);
				for (uint32_t kk(0) ; kk < K ; kk++) {
					const uint32_t *f(out->f[jj][kk]);
					for (uint32_t ii(0) ; ii < n ; ii++) lists.push(f[ii] >> shift, Bucket{s.primes[i + ii], f[ii]});
				}
			}
			else if (tier == 3) { // These primes are less than F, so that they can have several hits in the job
				Lists<uint32_t> &lists(o.far[part]);
				const uint64_t end(F);
				for (uint32_t kk(0) ; kk < K ; kk++) {
					const uint32_t *f(out->f[jj][kk]);
					for (uint32_t ii(0) ; ii < n ; ii++) {
						const uint64_t p(s.primes[i + ii]);
						for (uint64_t x(f[ii]) ; x < end ; x += p) lists.push(static_cast<uint32_t>(x >> shift), static_cast<uint32_t>(x));
					}
				}
			}
			else {
				Lists<uint32_t> &lists(o.far[part]);
				if (n < blockPrimes) {
					for (uint32_t kk(0) ; kk < K ; kk++) std::fill(out->f[jj][kk] + n, out->f[jj][kk] + blockPrimes, UINT32_MAX);
				}
				const size_t count(k.below(out->f[jj][0], static_cast<size_t>(K)*blockPrimes, static_cast<uint32_t>(F), hits.data()));
				for (size_t h(0) ; h < count ; h++) lists.push(hits[h] >> shift, hits[h]);
			}
		}
	}
}

void Engine::sieve(const uint32_t offset, const uint32_t segment, uint64_t *bitmap) {
	Impl &e(*_impl);
	Impl::Offset &o(e.offsetData[offset]);
	const uint32_t S(static_cast<uint32_t>(e.S)), K(e.members), shift(e.bits);
	const uint64_t F(e.F);
	const uint32_t mask(S - 1);
	std::memset(bitmap, 0, e.S/8);
	const auto t0(std::chrono::steady_clock::now());
	// The small primes below 2^subBlockBits use sub-blocks of the segment that fit in the L1 cache. Those below
	// 2^midBlockBits use sub-blocks that fit in the L2 cache. The other small primes use the complete segment.
	{
		const uint32_t *primes(e.s.primes + e.s.first);
		uint32_t *state(o.small.data());
		for (const SmallRange &level : e.levels) {
			if (level.from >= level.to) continue;
			const uint32_t words(level.size/64);
			for (uint32_t sub(0) ; sub < S/level.size ; sub++) sieveSmall(bitmap + sub*words, primes, state, level, K);
		}
	}
	const auto t1(std::chrono::steady_clock::now());
	// Marks the hits of the bucket primes, and moves each entry to the segment of its next hit.
	Lists<Bucket> &buckets(o.buckets);
	const auto hitAndMove([&buckets, bitmap, mask, F, shift](const Bucket *entries, const size_t count) {
		uint64_t *const bm(bitmap);
		const uint32_t m(mask), b(shift);
		const uint64_t end(F);
		for (size_t q(0) ; q < count ; q++) {
			const uint32_t f(entries[q].f), p(entries[q].p);
			bm[(f & m) >> 6] |= uint64_t(1) << (f & 63);
			const uint64_t next(uint64_t(f) + p);
			if (next < end) buckets.push(static_cast<uint32_t>(next >> b), Bucket{p, static_cast<uint32_t>(next)});
		}
	});
	buckets.forEach(segment, hitAndMove);
	buckets.release(segment);
	for (auto &lists : o.firstBuckets) {
		lists.forEach(segment, hitAndMove);
		lists.release(segment);
	}
	buckets.finish(); // For the next segments
	const auto t2(std::chrono::steady_clock::now());
	// Marks the hits in the far lists.
	for (auto &lists : o.far) {
		lists.forEach(segment, [bitmap, mask](const uint32_t *entries, const size_t count) {
			uint64_t *const bm(bitmap);
			const uint32_t m(mask);
			for (size_t q(0) ; q < count ; q++) {
				const uint32_t f(entries[q]);
				bm[(f & m) >> 6] |= uint64_t(1) << (f & 63);
			}
		});
		lists.release(segment);
	}
	const auto t3(std::chrono::steady_clock::now());
	o.seconds[0] += std::chrono::duration<double>(t1 - t0).count();
	o.seconds[1] += std::chrono::duration<double>(t2 - t1).count();
	o.seconds[2] += std::chrono::duration<double>(t3 - t2).count();
}

std::array<double, 3> Engine::sieveSeconds() const {
	std::array<double, 3> total{};
	for (const auto &o : _impl->offsetData)
		for (int i(0) ; i < 3 ; i++) total[i] += o.seconds[i];
	return total;
}

uint64_t Engine::memoryBytes() const {
	const Impl &e(*_impl);
	uint64_t bytes(4*(e.v.size() + e.a.size()));
	for (const auto &o : e.offsetData) bytes += 4*o.small.size() + o.pool.bytes();
	return bytes;
}

std::string presieveProfile() {
#ifdef CPUSIEVE_PROFILE
	std::ostringstream text;
	const char *names[4] = {"small", "bucket", "far", "all hits"};
	for (int t(0) ; t < 4 ; t++) text << names[t] << " kernel " << profileCycles[2*t].exchange(0)/1e9 << " Gcycles, lists " << profileCycles[2*t + 1].exchange(0)/1e9 << "; ";
	return text.str();
#else
	return "";
#endif
}

std::string Engine::describe() const {
	const Impl &e(*_impl);
	std::ostringstream s;
	s << name(e.isa) << ", segments of 2^" << e.bits << ", primes below " << e.S << " sieved every segment, to "
	  << e.F << " in buckets, above that once per job (" << e.parts << " parts x " << e.groups << " offset groups)";
	return s.str();
}

void reference(const Setup &setup, const mpz_class &primorial, const mpz_class &M, std::vector<std::vector<uint64_t>> &bitmaps) {
	const uint64_t F((uint64_t(1) << setup.sieveBits)*setup.segments);
	bitmaps.assign(setup.offsets.size(), std::vector<uint64_t>((F + 63)/64, 0));
	mpz_class n, inverse, prime;
	for (uint64_t i(setup.first) ; i < setup.count ; i++) {
		const uint64_t p(setup.primes[i]);
		prime = static_cast<unsigned long>(p);
		// A prime that divides P is not a sieving prime.
		if (!mpz_invert(inverse.get_mpz_t(), primorial.get_mpz_t(), prime.get_mpz_t())) continue;
		const uint64_t pInverse(mpz_get_ui(inverse.get_mpz_t()));
		for (size_t j(0) ; j < setup.offsets.size() ; j++) {
			for (const uint64_t c : setup.members) {
				n = static_cast<unsigned long>(setup.offsets[j] >> 32); // On Windows, unsigned long has 32 bits
				n <<= 32;
				n += static_cast<unsigned long>(setup.offsets[j] & mask32);
				n += static_cast<unsigned long>(c);
				n += M;
				const uint64_t r(mpz_fdiv_ui(n.get_mpz_t(), static_cast<unsigned long>(p)));
				const uint64_t f0((p - r) % p*pInverse % p);
				for (uint64_t f(f0) ; f < F ; f += p) bitmaps[j][f >> 6] |= uint64_t(1) << (f & 63);
			}
		}
	}
}
}
