// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

// The Montgomery exponentiation of the IFMA engine, for a vector type V with 64-bit lanes. Each lane contains one
// number, and vector j contains limb j of all lanes. CPUFermatIFMA.cpp includes this file with the AVX-512 types. The
// exactness check includes it with an emulation of the two instructions in plain C++. The file that includes it must
// define CPUFERMAT_TARGET, the function attributes of the kernels.
//
// Limbs have 52 bits, R = 2^(52N). If there are enough limbs N for R > 16n, the Montgomery product of inputs below 4n
// is below 2n without a final subtraction. The exponentiation has one squaring for each exponent bit and one doubling
// for each set bit, so it needs no comparison. The last product, by 1, is the canonical residue.
//
// V provides:
//   T (vector), Mask (lane bits), zero(), set1(v), load(p), store(p, x), add(a, b), shr52(a), and52(a), mask(bits)
//   lo(acc, a, b): acc + the low 52 bits of the 104-bit product of the low 52 bits of a and b (vpmadd52luq)
//   hi(acc, a, b): acc + the high 52 bits of the same product (vpmadd52huq)
//   doubled(a, mask): 2a in the lanes of mask

#include "CPUFermat.hpp"
#include <array>
#include <utility>

#define CPUFERMAT_UNROLL _Pragma("GCC unroll 64")

namespace CPUFermatKernel {
constexpr uint64_t mask52((uint64_t(1) << 52) - 1);

// Hides the value of a pointer from the optimizer, so that the loads through the pointer stay where they are.
template <class P>
static inline __attribute__((always_inline)) P* opaque(P *p) {
	__asm__ volatile("" : "+r"(p));
	return p;
}

// One row of the product. It calculates t += a*b_i and then t += m*n, with the m that sets the lowest limb of t to
// zero. Then it removes this limb and adds its carry to the next limb. The folds expand all limbs at compile time, so
// that t stays in registers. Each product reads its limb of a or n from memory. opaque() prevents the compiler from
// keeping the limb in a register for both halves, because there are not enough registers.
template <class V, int N, size_t... J>
CPUFERMAT_TARGET static inline __attribute__((always_inline)) void row(typename V::T *t, const typename V::T *a, const typename V::T *n, const typename V::T bi, const typename V::T nPrime, std::index_sequence<J...>) {
	using T = typename V::T;
	const T *aLo(opaque(a)), *aHi(opaque(a)), *nLo(opaque(n)), *nHi(opaque(n));
	((t[J] = V::lo(t[J], aLo[J], bi)), ...);
	const T m(V::lo(V::zero(), t[0], nPrime));
	((t[J + 1] = V::hi(t[J + 1], aHi[J], bi)), ...);
	((t[J] = V::lo(t[J], nLo[J], m)), ...);
	((t[J + 1] = V::hi(t[J + 1], nHi[J], m)), ...);
	t[1] = V::add(t[1], V::shr52(t[0]));
	((t[J] = t[J + 1]), ...);
	t[N] = V::zero();
}

// out = a*b/R mod n, doubled in the lanes of doubleMask. Before the doubling, the result is below 2n for a, b < 4n, and
// below n + 1 for b = 1. The accumulators t are not normalized until the end and stay below 2^61. Each step moves only
// the carry of the limb that it removes. `out` can be a or b.
template <class V, int N>
CPUFERMAT_TARGET static inline void montMul(typename V::T *out, const typename V::T *a, const typename V::T *b, const typename V::T *n, const typename V::T nPrime, const typename V::Mask doubleMask) {
	using T = typename V::T;
	T t[N + 1];
	CPUFERMAT_UNROLL
	for (int j = 0 ; j <= N ; j++) t[j] = V::zero();
	for (int i = 0 ; i < N ; i++)
		row<V, N>(t, a, n, b[i], nPrime, std::make_index_sequence<N>{});
	T carry(V::zero());
	CPUFERMAT_UNROLL
	for (int j = 0 ; j < N ; j++) {
		const T v(V::add(V::doubled(t[j], doubleMask), carry));
		out[j] = V::and52(v);
		carry = V::shr52(v);
	}
}

// Replaces x of the batch (2^top*R mod n) with 2^(n - 1) mod n. It executes the squarings and doublings for the
// remaining bits of the exponent, from bitCount - 1 to 0, and then the product by 1.
template <class V, int N>
CPUFERMAT_TARGET static void powm(const CPUFermat::Batch &batch) {
	using T = typename V::T;
	T n[N], x[N], one[N];
	CPUFERMAT_UNROLL
	for (int j = 0 ; j < N ; j++) {
		n[j] = V::load(batch.n + 8*j);
		x[j] = V::load(batch.x + 8*j);
		one[j] = V::zero();
	}
	one[0] = V::set1(1);
	const T nPrime(V::load(batch.nPrime));
	for (uint32_t p(batch.bitCount) ; p-- > 0 ;)
		montMul<V, N>(x, x, x, n, nPrime, V::mask(batch.exponentBits[p]));
	montMul<V, N>(x, x, one, n, nPrime, V::mask(0));
	CPUFERMAT_UNROLL
	for (int j = 0 ; j < N ; j++) V::store(batch.x + 8*j, x[j]);
}

constexpr uint32_t maxLimbs((CPUFermat::maxIfmaBits + 4)/52);
using Kernel = void (*)(const CPUFermat::Batch&);
template <class V, size_t... I>
static constexpr std::array<Kernel, sizeof...(I)> kernels(std::index_sequence<I...>) {
	return {&powm<V, I + 1>...};
}
// kernelTable<V>()[N - 1] is the exponentiation with N limbs, for N = 1 to maxLimbs.
template <class V>
static const std::array<Kernel, maxLimbs>& kernelTable() {
	static constexpr std::array<Kernel, maxLimbs> table(kernels<V>(std::make_index_sequence<maxLimbs>{}));
	return table;
}
}
