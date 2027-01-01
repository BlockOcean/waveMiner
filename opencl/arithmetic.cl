// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

// Original OpenCL implementation. CGBN concepts were studied, no CUDA code copied.

#if defined(FIPS_WAVES) && defined(__AMDGCN__)
// FIPS_WAVES is the minimum number of waves per SIMD unit for prime_slice. It comes from OpenCLPRPWaves, or from
// autoPrpWaves if the setting does not specify a number. The minimum limits the number of vector registers (VGPRs) of
// the kernel. Therefore it also determines the part of each SIMD unit that remains for the sieve kernels, which run at
// the same time.
#define FIPS_OCCUPANCY __attribute__((amdgpu_waves_per_eu(FIPS_WAVES)))
#elif defined(__AMDGCN__) && !(LANES > 1)
// Fips29 is straight-line C code, so the compiler can reorder it freely. Without a target, the compiler kept 203 VGPRs
// in use, which permits only 4 waves per SIMD unit. Five waves are possible with 173 VGPRs. On an RX 9070 XT, the
// Fermat test alone was faster with more waves, but the sieve kernels had too little of each SIMD unit. The change in
// blocks/d was -4.2% with 7 waves, -5.0% with 8 waves and +1.7% with 5 waves. The reference was Fips29 with one more
// digit.
#define FIPS_OCCUPANCY __attribute__((amdgpu_waves_per_eu(5)))
#else
#define FIPS_OCCUPANCY
#endif
// Montgomery squaring with finely integrated product scanning (FIPS) and lazy reduction. The code here uses 32-bit
// limbs, and Fips29 below uses 29-bit digits.
// The code sums column k of a^2 + m*n in 96-bit accumulators. The accumulator x contains the doubled cross products
// a[i]*a[k-i] (i < k-i). The accumulator c contains the square a[k/2]^2, the carry and the reduction products
// m[j]*n[k-j]. The columns below LIMBS select m[k] so that the low word becomes zero. The upper columns are the result,
// which overwrites the limbs of a that no later column reads.
// The miner selects LIMBS so that n < R/16. If a < 4n, then a^2/R < 2n, and the double of this result stays below
// 4n < R. Therefore no comparison or subtraction is necessary until the exponent slice ends.
// FIPS_MAC calculates {top, acc} += a * b. FIPS_MAC0 sets top to the carry and does not add to it.
#define FIPS_MAC(acc, top, a, b) \
	do { \
		ulong p_ = (ulong)(a) * (b); \
		(acc) += p_; \
		(top) += (acc) < p_; \
	} while (0)
#define FIPS_MAC0(acc, top, a, b) \
	do { \
		ulong p_ = (ulong)(a) * (b); \
		(acc) += p_; \
		(top) = (acc) < p_; \
	} while (0)
#define FIPS_MAC_FIRST(first, acc, top, a, b) \
	do { \
		if (first) \
			FIPS_MAC0(acc, top, a, b); \
		else \
			FIPS_MAC(acc, top, a, b); \
	} while (0)

// When col is a constant, every bound is a constant. Then each loop unrolls completely, and all limb indices are
// constants. FIPS_AT keeps the indices in range in dead code. The code alternates between the x chain and the c chain,
// so that adjacent products are independent. In each column, the first product for c sets the top word of c. This
// product is the square or the first reduction product. At this point c contains only the carry, which fits in 64 bits.
#define FIPS_AT(i) min(max(i, 0), LIMBS - 1)
#define FIPS_COLUMN(k) \
	if ((k) < 2 * LIMBS - 1) { \
		const int col = (k), low = col < LIMBS ? 0 : col - LIMBS + 1; \
		const int cross = (col + 1) / 2 - low; /* number of products a[i]*a[col-i], i < col-i */ \
		ulong x = cross > 0 ? (ulong)a[FIPS_AT(low)] * a[FIPS_AT(col - low)] : 0; \
		uint xt = 0; \
		if (!(col & 1)) FIPS_MAC0(c, ct, a[FIPS_AT(col / 2)], a[FIPS_AT(col / 2)]); \
		_Pragma("unroll") for (int t = 0 ; t < LIMBS ; ++t) { \
			if (t + 1 < cross) FIPS_MAC_FIRST(t == 0, x, xt, a[FIPS_AT(low + 1 + t)], a[FIPS_AT(col - low - 1 - t)]); \
			if (low + t < col && low + t < LIMBS) \
				FIPS_MAC_FIRST(t == 0 && (col & 1), c, ct, m[FIPS_AT(low + t)], n[FIPS_AT(col - low - t)]); \
		} \
		if (cross > 0) { \
			uint x0 = (uint)x, x1 = (uint)(x >> 32); \
			xt = (xt << 1) | (x1 >> 31); \
			x1 = (x1 << 1) | (x0 >> 31); \
			x0 <<= 1; \
			x = ((ulong)x1 << 32) | x0; \
			c += x; \
			ct += xt + (c < x); \
		} \
		if (col < LIMBS) { \
			m[FIPS_AT(col)] = (uint)c * inv; \
			FIPS_MAC(c, ct, m[FIPS_AT(col)], n[0]); \
		} else \
			a[FIPS_AT(col - LIMBS)] = (uint)c; \
		c = (c >> 32) | ((ulong)ct << 32); \
	}
#define FIPS_R4(C, k) C(k) C((k) + 1) C((k) + 2) C((k) + 3)
#define FIPS_R16(C, k) FIPS_R4(C, k) FIPS_R4(C, (k) + 4) FIPS_R4(C, (k) + 8) FIPS_R4(C, (k) + 12)
#define FIPS_R64(C, k) FIPS_R16(C, k) FIPS_R16(C, (k) + 16) FIPS_R16(C, (k) + 32) FIPS_R16(C, (k) + 48)
// On a GPU, the preprocessor expands all columns for widths up to 48 limbs, and for Fips29 up to 62 digits. Wider
// programs execute the same column code in a loop. CPU compilers also use the loop above 16 limbs, because their
// schedulers are slow with one very large block. Therefore the tests on a CPU also verify the column code.
#if (LIMBS <= 48 || (defined(DIGITS) && DIGITS <= 62)) && (defined(__AMDGCN__) || LIMBS <= 16)
#define FIPS_UNROLLED 1
#else
#define FIPS_UNROLLED 0
#endif

// Calculates a = a^2 / R mod n with lazy reduction. On entry a < 4n, and on exit a < 2n.
static inline __attribute__((always_inline)) void fips_square(uint *a, const uint *n, uint inv) {
	uint m[LIMBS], ct;
	ulong c = 0;
#if FIPS_UNROLLED
	FIPS_R64(FIPS_COLUMN, 0)
#if LIMBS > 32
	FIPS_R64(FIPS_COLUMN, 64)
#endif
#else
	for (int k = 0 ; k < 2 * LIMBS - 1 ; ++k) FIPS_COLUMN(k)
#endif
	a[LIMBS - 1] = (uint)c; // The bound permits no higher word
}
// On entry a < 2n, so that 2a < 4n < R fits in the limbs.
static inline __attribute__((always_inline)) void fips_double(uint *a) {
	_Pragma("unroll") for (int j = LIMBS - 1 ; j > 0 ; --j) a[j] = (a[j] << 1) | (a[j - 1] >> 31);
	a[0] <<= 1;
}
// On entry a < 4n, and on exit a is canonical (a < n).
static inline __attribute__((always_inline)) void fips_canonical(uint *a, const uint *n) {
	for (int round = 0 ; round < 3 ; ++round) {
		uint d[LIMBS], borrow = 0;
		_Pragma("unroll") for (int j = 0 ; j < LIMBS ; ++j) {
			ulong s = (ulong)a[j] - n[j] - borrow;
			d[j] = (uint)s;
			borrow = (uint)(s >> 63);
		}
		_Pragma("unroll") for (int j = 0 ; j < LIMBS ; ++j) a[j] = borrow ? a[j] : d[j];
	}
}
static inline uint fips_inverse(uint n0) {
	uint inv = 1;
	for (int i = 0 ; i < 5 ; ++i) inv *= 2 - n0 * inv;
	return 0 - inv; // -n^-1 mod 2^32
}
// Processes the exponent bits top..bottom of n-1. For each bit, the macro squares, and it then doubles if the bit is
// set. It reads the exponent one word at a time and loads the next word in advance.
#define FIPS_EXPONENT(square, twice) \
	do { \
		const int last_ = bottom >> 5; \
		uint word_ = numbers[(size_t)(top >> 5) * count + id]; \
		for (int w_ = top >> 5 ; w_ >= last_ ; --w_) { \
			const uint next_ = w_ > last_ ? numbers[(size_t)(w_ - 1) * count + id] : 0; \
			const uint e_ = w_ ? word_ : word_ - 1; \
			for (int b_ = min(31, top - 32 * w_) ; b_ >= max(0, bottom - 32 * w_) ; --b_) { \
				square; \
				if ((e_ >> b_) & 1u) twice; \
			} \
			word_ = next_; \
		} \
	} while (0)
// x is canonical on entry and on exit.
static inline __attribute__((always_inline)) void fips_slice(uint *x, const uint *n, __global const uint *numbers,
    uint count, size_t id, int top, int bottom) {
	const uint inv = fips_inverse(n[0]);
	FIPS_EXPONENT(fips_square(x, n, inv), fips_double(x));
	fips_canonical(x, n);
}

// The Fermat test with shared lanes (lanes.cl) uses the digits of Fips29 for all widths. The test with one work-item
// uses them up to 62 digits. The miner specifies DIGITS in both cases.
#if LIMBS <= 48 || LANES > 1 || (defined(DIGITS) && DIGITS <= 62)
// Fips29 processes the columns in the same order, but with 29-bit digits, so that no product needs a carry. The GPU
// needs about three more cycles when an addition reads the carry-out of the multiplication immediately before it. With
// v_mad_u64_u32 and then addc, a product needs 7.2 to 7.8 cycles instead of 4.
// In x, the cross products of a column (at most DIGITS/2, each < 2^58) stay below 2^63. In c, the carry, the square and
// the reduction products (at most DIGITS+1 terms) stay below 2^64. Every product is one multiply-add without a carry.
// At the end of a column, T = c + 2x < 2^65. The digit T mod 2^29 comes from the low words. With
// h = (c >> 1) + x < 2^64, the carry is T >> 29 = h >> 28.
// The miner specifies the smallest DIGITS with n < R'/16 for the job, which is ceil((bits + 4) / 29). For example, n
// with 1153 bits needs 40 digits. R' = 2^(29 DIGITS) is the Montgomery radix of the whole test, so the slices do not
// convert the radix. R' can be larger than R = 2^(32 LIMBS), but the states stay below n in both cases.
// Because of these bounds, Fips29 supports up to 62 digits (1794 bits). Wider programs with one lane use the 32-bit
// code above.
#define FIPS29 1
#define DIGIT_MASK 0x1fffffffu
#ifndef DIGITS
#define DIGITS ((32 * LIMBS + 28) / 29)
#endif
#define MONT_BITS (29 * DIGITS)
#define F29_DIGIT(c, x, h) (((uint)(c) + ((uint)(x) << 1)) & DIGIT_MASK)
#define F29_AT(i) min(max(i, 0), DIGITS - 1)
#define F29_COLUMN(k) \
	if ((k) < 2 * DIGITS - 1) { \
		const int col = (k), low = col < DIGITS ? 0 : col - DIGITS + 1; \
		const int cross = (col + 1) / 2 - low; /* number of products a[i]*a[col-i], i < col-i */ \
		ulong x = cross > 0 ? (ulong)a[F29_AT(low)] * a[F29_AT(col - low)] : 0; \
		if (!(col & 1)) c += (ulong)a[F29_AT(col / 2)] * a[F29_AT(col / 2)]; \
		_Pragma("unroll") for (int t = 0 ; t < DIGITS ; ++t) { \
			if (t + 1 < cross) x += (ulong)a[F29_AT(low + 1 + t)] * a[F29_AT(col - low - 1 - t)]; \
			if (low + t < col && low + t < DIGITS) c += (ulong)m[F29_AT(low + t)] * n[F29_AT(col - low - t)]; \
		} \
		if (col < DIGITS) { /* m[col] sets the low 29 bits of the column to zero */ \
			const uint q = (((uint)c + ((uint)x << 1)) * inv) & DIGIT_MASK; \
			m[F29_AT(col)] = q; \
			c += (ulong)q * n[0]; \
		} \
		const ulong h = (c >> 1) + x; \
		if (col >= DIGITS) a[F29_AT(col - DIGITS)] = F29_DIGIT(c, x, h); \
		c = h >> 28; \
	}
// Calculates a = a^2 / R' mod n on digits with lazy reduction. On entry a < 4n, and on exit a < 2n.
static inline __attribute__((always_inline)) void fips29_square(uint *a, const uint *n, uint inv) {
	uint m[DIGITS];
	ulong c = 0;
#if FIPS_UNROLLED
	FIPS_R64(F29_COLUMN, 0)
#if DIGITS > 32
	FIPS_R64(F29_COLUMN, 64)
#endif
#else
	for (int k = 0 ; k < 2 * DIGITS - 1 ; ++k) F29_COLUMN(k)
#endif
	a[DIGITS - 1] = (uint)c; // The bound permits no higher digit
}
// On entry a < 2n. Then 2a < 4n < R'/4 keeps the top digit in range.
static inline __attribute__((always_inline)) void fips29_double(uint *a) {
	_Pragma("unroll") for (int j = DIGITS - 1 ; j > 0 ; --j) a[j] = ((a[j] << 1) | (a[j - 1] >> 28)) & DIGIT_MASK;
	a[0] = (a[0] << 1) & DIGIT_MASK;
}
// Subtracts n from a if a >= n.
static inline __attribute__((always_inline)) void fips29_subtract(uint *a, const uint *n) {
	uint d[DIGITS], borrow = 0;
	_Pragma("unroll") for (int j = 0 ; j < DIGITS ; ++j) {
		const uint s = a[j] - n[j] - borrow;
		d[j] = s & DIGIT_MASK;
		borrow = s >> 31;
	}
	_Pragma("unroll") for (int j = 0 ; j < DIGITS ; ++j) a[j] = borrow ? a[j] : d[j];
}
static inline __attribute__((always_inline)) void fips29_from_limbs(const uint *x, uint *d) {
	_Pragma("unroll") for (int i = 0 ; i < DIGITS ; ++i) {
		const int w = 29 * i / 32, s = 29 * i % 32;
		const uint lo = w < LIMBS ? x[min(w, LIMBS - 1)] : 0, hi = w + 1 < LIMBS ? x[min(w + 1, LIMBS - 1)] : 0;
		d[i] = (uint)((((ulong)hi << 32) | lo) >> s) & DIGIT_MASK;
	}
}
static inline __attribute__((always_inline)) void fips29_to_limbs(const uint *d, uint *x) {
	_Pragma("unroll") for (int j = 0 ; j < LIMBS ; ++j) {
		const int i = 32 * j / 29, s = 32 * j % 29; // Limbs above 29 DIGITS bits are zero
		ulong v = i < DIGITS ? (ulong)d[F29_AT(i)] >> s : 0;
		if (i + 1 < DIGITS) v |= (ulong)d[F29_AT(i + 1)] << (29 - s);
		if (i + 2 < DIGITS) v |= (ulong)d[F29_AT(i + 2)] << (58 - s);
		x[j] = (uint)v;
	}
}
// x contains the state in Montgomery form (x 2^MONT_BITS mod n) in 32-bit limbs. It is canonical on entry and on exit.
static inline __attribute__((always_inline)) void fips29_slice(uint *x, const uint *limbs, __global const uint *numbers,
    uint count, size_t id, int top, int bottom) {
	uint n[DIGITS], a[DIGITS];
	fips29_from_limbs(limbs, n);
	fips29_from_limbs(x, a);
	const uint inv = fips_inverse(limbs[0]) & DIGIT_MASK;
	FIPS_EXPONENT(fips29_square(a, n, inv), fips29_double(a));
	for (int r = 0 ; r < 3 ; ++r) fips29_subtract(a, n);
	fips29_to_limbs(a, x);
}
#else
#define FIPS29 0
#endif
#ifndef MONT_BITS
#define MONT_BITS (32 * LIMBS) // Montgomery radix R = 2^MONT_BITS of the state and ones
#endif
#if MONT_BITS > 32 * LIMBS
// Calculates a / 2 mod n for a < n and an odd n.
static void halve_mod(uint *a, const uint *n) {
	const uint odd = 0 - (a[0] & 1u);
	ulong carry = 0;
	for (int j = 0 ; j < LIMBS ; ++j) {
		carry += (ulong)a[j] + (n[j] & odd);
		a[j] = (uint)carry;
		carry >>= 32;
	}
	for (int j = 0 ; j < LIMBS - 1 ; ++j) a[j] = (a[j] >> 1) | (a[j + 1] << 31);
	a[LIMBS - 1] = (a[LIMBS - 1] >> 1) | ((uint)carry << 31);
}
#endif

__kernel void exact_finish(__global const uint *numbers, __global uint *state, uint count) {
	size_t id = get_global_id(0);
	if (id >= count) return;
	uint n[LIMBS], x[LIMBS], one[LIMBS];
	for (int j = 0 ; j < LIMBS ; ++j) {
		n[j] = numbers[(size_t)j * count + id];
		x[j] = state[(size_t)j * count + id];
		one[j] = j == 0;
	}
	uint inv = 1;
	for (int i = 0 ; i < 5 ; ++i) inv *= 2 - n[0] * inv;
	montgomery(x, x, one, n, 0 - inv);
#if MONT_BITS < 32 * LIMBS
	for (int s = MONT_BITS ; s < 32 * LIMBS ; ++s) double_mod(x, n); // From x 2^MONT_BITS / R back to x
#elif MONT_BITS > 32 * LIMBS
	for (int s = 32 * LIMBS ; s < MONT_BITS ; ++s) halve_mod(x, n);
#endif
	for (int j = 0 ; j < LIMBS ; ++j) state[(size_t)j * count + id] = x[j];
}

// This version of exact_finish converts only the numbers with a nonzero value in `active`. Diagnostic runs use the same
// mask for prime_slice.
__kernel void exact_finish_masked(__global const uint *numbers, __global uint *state,
    uint count, __global const uint *active) {
	size_t id = get_global_id(0);
	if (id >= count || !active[id]) return;
	uint n[LIMBS], x[LIMBS], one[LIMBS];
	for (int j = 0 ; j < LIMBS ; ++j) {
		n[j] = numbers[(size_t)j * count + id];
		x[j] = state[(size_t)j * count + id];
		one[j] = j == 0;
	}
	uint inv = 1;
	for (int i = 0 ; i < 5 ; ++i) inv *= 2 - n[0] * inv;
	montgomery(x, x, one, n, 0 - inv);
#if MONT_BITS < 32 * LIMBS
	for (int s = MONT_BITS ; s < 32 * LIMBS ; ++s) double_mod(x, n); // From x 2^MONT_BITS / R back to x
#elif MONT_BITS > 32 * LIMBS
	for (int s = 32 * LIMBS ; s < MONT_BITS ; ++s) halve_mod(x, n);
#endif
	for (int j = 0 ; j < LIMBS ; ++j) state[(size_t)j * count + id] = x[j];
}

#if !(LANES > 1) // lanes.cl contains the version for more than one lane
// Direct test with the largest operands. It returns a^2 2^-MONT_BITS mod n.
__kernel void square_carry_probe(__global const uint *modulus, __global uint *operand, uint count) {
	if (get_global_id(0) >= count) return;
	uint n[LIMBS], x[LIMBS];
	for (int j = 0 ; j < LIMBS ; ++j) {
		n[j] = modulus[j];
		x[j] = operand[j];
	}
#if FIPS29
	// Calculates a^2/R' (R' = 2^MONT_BITS). The operand is not reduced first, so that lazy inputs reach the square.
	uint nd[DIGITS], a[DIGITS];
	fips29_from_limbs(n, nd);
	fips29_from_limbs(x, a);
	fips29_square(a, nd, fips_inverse(n[0]) & DIGIT_MASK);
	for (int r = 0 ; r < 3 ; ++r) fips29_subtract(a, nd);
	fips29_to_limbs(a, x);
#else
	fips_square(x, n, fips_inverse(n[0]));
	fips_canonical(x, n);
#endif
	for (int j = 0 ; j < LIMBS ; ++j) operand[j] = x[j];
}
#endif
