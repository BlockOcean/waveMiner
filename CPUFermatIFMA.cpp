// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

// The IFMA kernels. Only the functions with CPUFERMAT_TARGET use AVX-512. The other code in this file and in its
// headers runs on any x86-64 CPU. CPUFermat.cpp calls the kernels only if ifmaSupported() returns true.

#include <immintrin.h>

#define CPUFERMAT_TARGET __attribute__((target("avx512f,avx512vl,avx512ifma")))
#include "CPUFermatKernel.hpp"

namespace {
struct Zmm { // 8 lanes
	using T = __m512i;
	using Mask = __mmask8;
	CPUFERMAT_TARGET static inline T zero() {return _mm512_setzero_si512();}
	CPUFERMAT_TARGET static inline T set1(const uint64_t v) {return _mm512_set1_epi64(static_cast<long long>(v));}
	CPUFERMAT_TARGET static inline T load(const uint64_t *p) {return _mm512_loadu_si512(p);}
	CPUFERMAT_TARGET static inline void store(uint64_t *p, const T x) {_mm512_storeu_si512(p, x);}
	CPUFERMAT_TARGET static inline T lo(const T acc, const T a, const T b) {return _mm512_madd52lo_epu64(acc, a, b);}
	CPUFERMAT_TARGET static inline T hi(const T acc, const T a, const T b) {return _mm512_madd52hi_epu64(acc, a, b);}
	CPUFERMAT_TARGET static inline T add(const T a, const T b) {return _mm512_add_epi64(a, b);}
	CPUFERMAT_TARGET static inline T shr52(const T a) {return _mm512_srli_epi64(a, 52);}
	CPUFERMAT_TARGET static inline T and52(const T a) {return _mm512_and_si512(a, set1(CPUFermatKernel::mask52));}
	CPUFERMAT_TARGET static inline T doubled(const T a, const Mask mask) {return _mm512_mask_add_epi64(a, mask, a, a);}
	CPUFERMAT_TARGET static inline Mask mask(const uint8_t bits) {return bits;}
};

struct Ymm { // 4 lanes, for batches of up to 4 numbers
	using T = __m256i;
	using Mask = __mmask8;
	CPUFERMAT_TARGET static inline T zero() {return _mm256_setzero_si256();}
	CPUFERMAT_TARGET static inline T set1(const uint64_t v) {return _mm256_set1_epi64x(static_cast<long long>(v));}
	CPUFERMAT_TARGET static inline T load(const uint64_t *p) {return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));}
	CPUFERMAT_TARGET static inline void store(uint64_t *p, const T x) {_mm256_storeu_si256(reinterpret_cast<__m256i*>(p), x);}
	CPUFERMAT_TARGET static inline T lo(const T acc, const T a, const T b) {return _mm256_madd52lo_epu64(acc, a, b);}
	CPUFERMAT_TARGET static inline T hi(const T acc, const T a, const T b) {return _mm256_madd52hi_epu64(acc, a, b);}
	CPUFERMAT_TARGET static inline T add(const T a, const T b) {return _mm256_add_epi64(a, b);}
	CPUFERMAT_TARGET static inline T shr52(const T a) {return _mm256_srli_epi64(a, 52);}
	CPUFERMAT_TARGET static inline T and52(const T a) {return _mm256_and_si256(a, set1(CPUFermatKernel::mask52));}
	CPUFERMAT_TARGET static inline T doubled(const T a, const Mask mask) {return _mm256_mask_add_epi64(a, mask, a, a);}
	CPUFERMAT_TARGET static inline Mask mask(const uint8_t bits) {return bits & 0xF;}
};
}

bool CPUFermat::ifmaKernel(const Batch &batch) {
	if (batch.limbs < 1 || batch.limbs > CPUFermatKernel::maxLimbs || batch.lanes < 1 || batch.lanes > 8)
		return false;
	if (batch.lanes <= 4)
		CPUFermatKernel::kernelTable<Ymm>()[batch.limbs - 1](batch);
	else
		CPUFermatKernel::kernelTable<Zmm>()[batch.limbs - 1](batch);
	return true;
}
