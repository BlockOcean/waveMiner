// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

// The vector kernels of the CPU sieve. CPUSieve.cpp includes this file once for each instruction set, each time in a
// separate namespace. CPUSIEVE_TARGET is the target attribute of the functions, or it is empty. CPUSIEVE_BITS is 128
// for SSE2 (with the VEX encoding for AVX), 256 for AVX2 and 512 for AVX-512.

#if CPUSIEVE_BITS == 512
struct V {
	using T = __m512i;
	static constexpr size_t lanes = 8; // Lanes of 64 bits
	CPUSIEVE_TARGET static inline T zero() {return _mm512_setzero_si512();}
	CPUSIEVE_TARGET static inline T set1(const uint64_t x) {return _mm512_set1_epi64(static_cast<long long>(x));}
	CPUSIEVE_TARGET static inline T load(const uint64_t *p) {return _mm512_load_si512(p);}
	CPUSIEVE_TARGET static inline void store(uint64_t *p, const T x) {_mm512_store_si512(p, x);}
	CPUSIEVE_TARGET static inline T add(const T a, const T b) {return _mm512_add_epi64(a, b);}
	CPUSIEVE_TARGET static inline T mul(const T a, const T b) {return _mm512_mul_epu32(a, b);}
	CPUSIEVE_TARGET static inline T shr32(const T a) {return _mm512_srli_epi64(a, 32);}
};
#elif CPUSIEVE_BITS == 256
struct V {
	using T = __m256i;
	static constexpr size_t lanes = 4;
	CPUSIEVE_TARGET static inline T zero() {return _mm256_setzero_si256();}
	CPUSIEVE_TARGET static inline T set1(const uint64_t x) {return _mm256_set1_epi64x(static_cast<long long>(x));}
	CPUSIEVE_TARGET static inline T load(const uint64_t *p) {return _mm256_load_si256(reinterpret_cast<const __m256i*>(p));}
	CPUSIEVE_TARGET static inline void store(uint64_t *p, const T x) {_mm256_store_si256(reinterpret_cast<__m256i*>(p), x);}
	CPUSIEVE_TARGET static inline T add(const T a, const T b) {return _mm256_add_epi64(a, b);}
	CPUSIEVE_TARGET static inline T mul(const T a, const T b) {return _mm256_mul_epu32(a, b);}
	CPUSIEVE_TARGET static inline T shr32(const T a) {return _mm256_srli_epi64(a, 32);}
};
#else
struct V {
	using T = __m128i;
	static constexpr size_t lanes = 2;
	CPUSIEVE_TARGET static inline T zero() {return _mm_setzero_si128();}
	CPUSIEVE_TARGET static inline T set1(const uint64_t x) {return _mm_set1_epi64x(static_cast<long long>(x));}
	CPUSIEVE_TARGET static inline T load(const uint64_t *p) {return _mm_load_si128(reinterpret_cast<const __m128i*>(p));}
	CPUSIEVE_TARGET static inline void store(uint64_t *p, const T x) {_mm_store_si128(reinterpret_cast<__m128i*>(p), x);}
	CPUSIEVE_TARGET static inline T add(const T a, const T b) {return _mm_add_epi64(a, b);}
	CPUSIEVE_TARGET static inline T mul(const T a, const T b) {return _mm_mul_epu32(a, b);}
	CPUSIEVE_TARGET static inline T shr32(const T a) {return _mm_srli_epi64(a, 32);}
};
#endif

// The digit loop of remainderLanes for chainVectors vectors of 64-bit lanes, with pmuludq (products of
// 32x32 -> 64 bits). Without these intrinsics, the compilers use slow 32-bit multiplications for the masked products.
constexpr size_t chainVectors(8); // Independent chains, which cover the latency of the multiplications
CPUSIEVE_TARGET void remainders(const uint32_t *primes, const uint32_t *vs, uint32_t *out, const size_t count, const uint32_t *digits, const uint32_t n) {
	constexpr size_t L(V::lanes*chainVectors);
	alignas(64) uint64_t t[L], p[L], negInverse[L];
	size_t i(0);
	for ( ; i + L <= count ; i += L) {
		for (size_t l(0) ; l < L ; l++) {
			const uint32_t q(primes[i + l]);
			uint32_t inv((q*3U) ^ 2U); // 1/q mod 2^5, then 2^10, 2^20, 2^40
			inv *= 2U - q*inv;
			inv *= 2U - q*inv;
			inv *= 2U - q*inv;
			p[l] = q;
			negInverse[l] = static_cast<uint32_t>(0U - inv);
		}
		typename V::T tv[chainVectors], pv[chainVectors], nv[chainVectors];
		for (size_t v(0) ; v < chainVectors ; v++) {
			tv[v] = V::zero();
			pv[v] = V::load(p + v*V::lanes);
			nv[v] = V::load(negInverse + v*V::lanes);
		}
		for (uint32_t d(0) ; d < n ; d++) {
			const typename V::T digit(V::set1(digits[d]));
			for (size_t v(0) ; v < chainVectors ; v++) {
				const typename V::T x(V::add(tv[v], digit));
				const typename V::T m(V::mul(x, nv[v])); // Its low 32 bits are m
				tv[v] = V::shr32(V::add(x, V::mul(m, pv[v])));
			}
		}
		for (size_t v(0) ; v < chainVectors ; v++) V::store(t + v*V::lanes, tv[v]);
		for (size_t l(0) ; l < L ; l++) out[i + l] = finishRemainder(t[l], p[l], static_cast<uint32_t>(0U - static_cast<uint32_t>(negInverse[l])), vs[i + l]);
	}
	for ( ; i < count ; i++) remainderLanes<1>(primes + i, vs + i, out + i, digits, n);
}

CPUSIEVE_TARGET void presieveBlock(const BlockIn &in, const Group &group, BlockOut &out) {presieveBlockT(in, group, out);}

// Stores the values less than `limit` without gaps at out, and returns their number. n must be a multiple of 16. out
// must have space for n + 16 values.
CPUSIEVE_TARGET size_t below(const uint32_t *v, const size_t n, const uint32_t limit, uint32_t *out) {
#if CPUSIEVE_BITS == 512
	const __m512i bound(_mm512_set1_epi32(static_cast<int>(limit - 1)));
	size_t c(0);
	for (size_t i(0) ; i < n ; i += 16) {
		const __m512i x(_mm512_loadu_si512(v + i));
		const __mmask16 mask(_mm512_cmple_epu32_mask(x, bound));
		_mm512_storeu_si512(out + c, _mm512_maskz_compress_epi32(mask, x)); // Compress to memory is slow on Zen 4
		c += static_cast<size_t>(__builtin_popcount(mask));
	}
	return c;
#elif CPUSIEVE_BITS == 256
	const __m256i last(_mm256_set1_epi32(static_cast<int>(limit - 1)));
	size_t c(0);
	for (size_t i(0) ; i < n ; i += 8) {
		const __m256i x(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(v + i)));
		const __m256i in(_mm256_cmpeq_epi32(_mm256_max_epu32(x, last), last)); // x <= limit - 1
		const uint32_t mask(static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(in))));
		const __m256i order(_mm256_load_si256(reinterpret_cast<const __m256i*>(packTables.avx2[mask])));
		_mm256_storeu_si256(reinterpret_cast<__m256i*>(out + c), _mm256_permutevar8x32_epi32(x, order));
		c += static_cast<size_t>(__builtin_popcount(mask));
	}
	return c;
#elif defined(CPUSIEVE_SSE41)
	const __m128i last(_mm_set1_epi32(static_cast<int>(limit - 1)));
	size_t c(0);
	for (size_t i(0) ; i < n ; i += 4) {
		const __m128i x(_mm_loadu_si128(reinterpret_cast<const __m128i*>(v + i)));
		const __m128i in(_mm_cmpeq_epi32(_mm_max_epu32(x, last), last));
		const uint32_t mask(static_cast<uint32_t>(_mm_movemask_ps(_mm_castsi128_ps(in))));
		_mm_storeu_si128(reinterpret_cast<__m128i*>(out + c), _mm_shuffle_epi8(x, _mm_load_si128(reinterpret_cast<const __m128i*>(packTables.sse[mask]))));
		c += static_cast<size_t>(__builtin_popcount(mask));
	}
	return c;
#else
	return belowScalar(v, n, limit, out);
#endif
}
