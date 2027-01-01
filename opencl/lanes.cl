// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

// The Fermat test with shared lanes (OpenCLPRPLanes). LANES work-items test one candidate together if the candidate is
// too wide for the registers of one work-item. This is an original OpenCL implementation, and no CUDA code was copied.
//
// Lane u has the digits u, u + LANES, u + 2 LANES... of a, of n and of the Montgomery quotients m. It needs about
// 3 DIGITS / LANES registers instead of 3 DIGITS.
// The square uses big digits, and each big digit consists of LANES digits. In big column K, each lane multiplies its
// digit of big digit s by the digits of big digit t = K - s in all lanes. The lane reads these digits with an xor of
// the lane number, and rotation r reads from lane u ^ r. The product belongs to column LANES K + u + (u ^ r). Therefore
// each lane sums its own columns and calculates its own carries.
// The column sums of a lane contain about DIGITS / LANES products. With up to 62 digits per lane, the 29-bit digits of
// Fips29 need no carry between the products. This is sufficient for 3,592 bits with 2 lanes, and for more than 4,096
// bits with 4 lanes.
// The lanes exchange only the low digits of each column and add them. Then every lane knows the digit of the column,
// selects the same quotient m and keeps the digits of the result that it owns. In the same chain, every lane adds the
// products of the quotients of the current big digit and the lowest big digit of n.
//
// On AMD GPUs, a work-item is one lane. It reads from other lanes with DPP (xor 1..3 within a quad) or with ds_swizzle
// (xor 4..7). On other devices, for example PoCL in the tests, one work-item emulates the LANES lanes of its candidate
// in order, with the same code. The miner then defines LANES_EMULATED.
#if LANES > 1
#if DIGITS % LANES || DIGITS > 62 * LANES
#error "DIGITS must be a multiple of LANES, at most 62 per lane"
#endif
#if LANES != 2 && LANES != 4 && LANES != 8
#error "LANES must be 2, 4 or 8"
#endif
#define LN_S (DIGITS / LANES) // Number of big digits
#define LN_AT(i) min(max(i, 0), LN_S - 1) // Keeps the index in range, also in dead code
#ifdef LANES_EMULATED
#define LN_PER LANES // Lanes per work-item
#define LN_GET(v, r) ((v)[k ^ (r)])
#else
#ifndef __AMDGCN__
#error "Lanes in work-items need an AMD GPU; other devices take LANES_EMULATED"
#endif
#define LN_PER 1
#define LN_DPP(v, c) ((uint)__builtin_amdgcn_mov_dpp((int)(v), c, 0xf, 0xf, false))
#define LN_SWIZZLE(v, c) ((uint)__builtin_amdgcn_ds_swizzle((int)(v), c))
// Reads v from lane u ^ r. DPP uses quad_perm [1,0,3,2], [2,3,0,1] and [3,2,1,0] for r = 1 to 3. For a larger r,
// ds_swizzle uses its bitmask mode (and 0x1f, xor r).
#define LN_XOR(v, r) ((r) == 0 ? (v) : (r) == 1 ? LN_DPP(v, 0xb1) : (r) == 2 ? LN_DPP(v, 0x4e) : (r) == 3 ? LN_DPP(v, 0x1b) \
	: (r) == 4 ? LN_SWIZZLE(v, 0x101f) : (r) == 5 ? LN_SWIZZLE(v, 0x141f) : (r) == 6 ? LN_SWIZZLE(v, 0x181f) : LN_SWIZZLE(v, 0x1c1f))
#define LN_GET(v, r) LN_XOR((v)[0], r)
#endif
// LN_EACH(M) is M(0) M(1) ... M(LANES - 1), and LN_BITS(M) is M(1) M(2) ... M(LANES / 2). With these macros, the lane
// offsets of the reads are literals from the start. With a loop variable, every DPP and swizzle branch of LN_XOR stays
// in the loop body until the compiler unrolls the loop. With 4 lanes, the compiler then does not unroll the loop over
// the products of some big columns. It indexes a, n and m in scratch memory at run time.
#if LANES == 2
#define LN_EACH(M) M(0) M(1)
#define LN_BITS(M) M(1)
#elif LANES == 4
#define LN_EACH(M) M(0) M(1) M(2) M(3)
#define LN_BITS(M) M(1) M(2)
#else
#define LN_EACH(M) M(0) M(1) M(2) M(3) M(4) M(5) M(6) M(7)
#define LN_BITS(M) M(1) M(2) M(4)
#endif
// k is the lane in the work-item, and u0 + k is the lane of the candidate. If the lanes are emulated, u0 is 0.
#define LN_LOOP for (int k = 0 ; k < LN_PER ; ++k)
// LN_OWN stores the value in v only in the lane `owner`. LN_KEEP forces the compiler to keep the selected value of a
// lane as a separate value. Otherwise the compiler moves the selects into the phis of the loop or to the places that
// use them. It then keeps the possible values of every lane, which needs twice the registers.
#ifdef LANES_EMULATED
#define LN_KEEP(x)
#define LN_OWN(v, owner, value) ((v)[owner] = (value))
#else
#define LN_KEEP(x) __asm__ volatile("" : "+v"(x))
#define LN_OWN(v, owner, value) \
	do { \
		(v)[0] = u0 == (owner) ? (value) : (v)[0]; \
		LN_KEEP((v)[0]); \
	} while (0)
#endif
// LANES_REUSE is the number of big columns that use a digit after one read (OpenCLPRPLanesReuse). A higher value needs
// fewer reads but more registers.
#ifndef LANES_REUSE
#define LANES_REUSE 1
#endif
// The GPU uses straight-line code, because every index must be a constant to keep the arrays in registers. The CPU uses
// loops, because its compilers are slow with very large blocks.
#if defined(__AMDGCN__) && !defined(LANES_EMULATED)
#define LN_UNROLLED 1
#define LN_UNROLL _Pragma("unroll")
#else
#define LN_UNROLLED 0
#define LN_UNROLL
#endif

// LaneSquare (below) is the state of a square that passes from one big column to the next:
//   carry: the carry of each lane into its next column
//   high[d]: the low digit of the lane for column LANES K + d, which the previous big column calculated
//   chain: the carry of the column sums
//   pending[d]: the products m n of the previous big digit for column LANES K + d
//   quotients: the quotients m of the current big column
//   last: the last digit of the result, before it is doubled
//
// The macros below add the products of rotation r in big column K (ln_column). LN_CROSS adds the cross products of
// digits s < t, LN_DIAGONAL adds the diagonal of the square, and LN_REDUCE adds the products m n.
#define LN_CROSS(r) LN_LOOP x[r][k] += (ulong)a[s][k] * LN_GET(a[LN_AT(t)], r);
#define LN_DIAGONAL(r) LN_LOOP c[r][k] += (ulong)a[s][k] * LN_GET(a[s], r);
#define LN_REDUCE(r) LN_LOOP c[r][k] += (ulong)m[s][k] * LN_GET(n[LN_AT(t)], r);
// One step of the exchange that adds the column sums of all lanes. It adds the sums of lane u ^ b.
#define LN_SUMS(b) \
	LN_LOOP { \
		LN_UNROLL for (int d = 0 ; d < LANES ; ++d) other[d][k] = LN_GET(sum[d], b); \
	} \
	LN_LOOP { \
		LN_UNROLL for (int d = 0 ; d < LANES ; ++d) sum[d][k] += other[d][k]; \
	}
typedef struct {
	ulong carry[LN_PER], chain, pending[LANES];
	uint high[LANES][LN_PER], quotients[LANES], last;
} LaneSquare;

// Processes big column K of a = a^2 / R' mod n (R' = 2^(29 DIGITS)). On entry a < 4n. On exit a < 2n, or 2a < 4n if
// `bit` is set.
static inline __attribute__((always_inline)) void ln_column(const int K, uint a[][LN_PER], uint n[][LN_PER],
    uint m[][LN_PER], const uint *nLow, uint inv, uint u0, uint bit, LaneSquare *q) {
	// The products by rotation r. Each product is the digit of the lane in big digit s times the digit of lane u ^ r in
	// big digit t. x contains the cross products (s < t), which are doubled when the lane calculates its digits. c
	// contains the other products.
	ulong x[LANES][LN_PER], c[LANES][LN_PER];
#ifndef LANES_EMULATED
	// Creates new values in the same registers after every LANES_REUSE big columns. Otherwise the compiler keeps each
	// digit that it read (a DPP result) for the next big columns. The registers would then also contain the digits of
	// all other lanes.
	if (K % LANES_REUSE == 0) {
		LN_UNROLL for (int t = 0 ; t < LN_S ; ++t) __asm__ volatile("" : "+v"(a[t][0]), "+v"(n[t][0]));
	}
#endif
	LN_UNROLL for (int r = 0 ; r < LANES ; ++r) LN_LOOP {
		x[r][k] = 0;
		c[r][k] = 0;
	}
	LN_UNROLL for (int s = 0 ; s < LN_S ; ++s) {
		const int t = K - s;
		if (s < t && t < LN_S) {
			LN_EACH(LN_CROSS)
		}
		if (s == t) { // Lanes i and j add a_i a_j and a_j a_i, so each pair counts twice and each square once
			LN_EACH(LN_DIAGONAL)
		}
		// The products m n without the quotients of big column K itself, which the chain below adds.
		if (s < K && t < LN_S) {
			LN_EACH(LN_REDUCE)
		}
	}
	// The products of rotation r belong to column LANES K + u + (u ^ r). This loop orders the sums by column,
	// w = u ^ r.
	LN_UNROLL for (int b = 1 ; b < LANES ; b <<= 1) {
		LN_LOOP {
			const bool swap = (u0 + k) & b;
			LN_UNROLL for (int r = 0 ; r < LANES ; ++r) {
				if (r & b) continue;
				const ulong x0 = x[r][k], x1 = x[r | b][k], c0 = c[r][k], c1 = c[r | b][k];
				x[r][k] = swap ? x1 : x0;
				x[r | b][k] = swap ? x0 : x1;
				c[r][k] = swap ? c1 : c0;
				c[r | b][k] = swap ? c0 : c1;
			}
		}
	}
	// Calculates the digits of the columns LANES K + u + w of the lane in the same way as Fips29. With T = c + 2x, the
	// digit is T mod 2^29 and the carry is T >> 29 = ((c >> 1) + x) >> 28.
	uint low[LANES][LN_PER];
	LN_LOOP {
		ulong carry = q->carry[k];
		LN_UNROLL for (int w = 0 ; w < LANES ; ++w) {
			const ulong cw = c[w][k] + carry, xw = x[w][k];
			low[w][k] = ((uint)cw + ((uint)xw << 1)) & DIGIT_MASK;
			carry = ((cw >> 1) + xw) >> 28;
		}
		q->carry[k] = carry;
	}
	// The digit of the lane for column LANES K + d is low[d - u], which is low after a shift by u.
	uint column[2 * LANES - 1][LN_PER];
	LN_LOOP {
		LN_UNROLL for (int d = 0 ; d < 2 * LANES - 1 ; ++d) column[d][k] = d < LANES ? low[d][k] : 0;
		LN_UNROLL for (int b = 1 ; b < LANES ; b <<= 1) {
			const bool shift = (u0 + k) & b;
			LN_UNROLL for (int d = 2 * LANES - 2 ; d >= 0 ; --d) column[d][k] = shift ? (d >= b ? column[max(d - b, 0)][k] : 0) : column[d][k];
		}
	}
	// Adds the digits of all lanes for each column. For the columns below LANES K + u, the previous big column
	// calculated the digits of the lane (high).
	uint sum[LANES][LN_PER], other[LANES][LN_PER];
	LN_LOOP {
		LN_UNROLL for (int d = 0 ; d < LANES ; ++d) {
			sum[d][k] = column[d][k] + q->high[d][k];
			q->high[d][k] = d < LANES - 1 ? column[LANES + d][k] : 0;
		}
	}
	LN_BITS(LN_SUMS)
	// The chain is the same in every lane. For each column, it calculates the digit, then the quotient or the digit of
	// the result, and then the carry.
	LN_UNROLL for (int d = 0 ; d < LANES ; ++d) {
		ulong D = (ulong)sum[d][0] + q->chain + q->pending[d];
		if (K < LN_S) {
			LN_UNROLL for (int e = 0 ; e < d ; ++e) D += (ulong)q->quotients[e] * nLow[d - e];
			const uint mq = ((uint)D * inv) & DIGIT_MASK;
			q->quotients[d] = mq;
			D += (ulong)mq * nLow[0];
			LN_OWN(m[LN_AT(K)], d, mq);
		} else {
			const uint digit = (uint)D & DIGIT_MASK;
			LN_OWN(a[LN_AT(K - LN_S)], d, bit ? ((digit << 1) | (q->last >> 28)) & DIGIT_MASK : digit);
			q->last = digit;
		}
		q->chain = D >> 29;
	}
	// The products of the quotients that belong to the next big column.
	LN_UNROLL for (int d = 0 ; d < LANES ; ++d) {
		ulong p = 0;
		if (K < LN_S) {
			LN_UNROLL for (int e = d + 1 ; e < LANES ; ++e) p += (ulong)q->quotients[e] * nLow[LANES + d - e];
		}
		q->pending[d] = p;
	}
}
#define LN_COLUMN(K) if ((K) < 2 * LN_S) ln_column(K, a, n, m, nLow, inv, u0, bit, &q);
static inline __attribute__((always_inline)) void ln_square(uint a[][LN_PER], uint n[][LN_PER], uint m[][LN_PER],
    const uint *nLow, uint inv, uint u0, uint bit) {
	LaneSquare q;
	q.chain = 0;
	q.last = 0;
	LN_UNROLL for (int d = 0 ; d < LANES ; ++d) {
		q.pending[d] = 0;
		LN_LOOP q.high[d][k] = 0;
	}
	LN_LOOP q.carry[k] = 0;
#if LN_UNROLLED
	FIPS_R64(LN_COLUMN, 0)
#if LN_S > 32
	FIPS_R64(LN_COLUMN, 64)
#endif
#else
	for (int K = 0 ; K < 2 * LN_S ; ++K) LN_COLUMN(K)
#endif
}
// Subtracts n from a while a >= n (a < 4n). Each lane finds its highest digit in which a and n differ, and then the
// lanes select the highest of these digits. The subtraction passes the borrow from lane to lane. Digit LANES t + e in
// lane e uses the borrow of lane e - 1.
#define LN_KEY_MAX(b) \
	LN_LOOP other[k] = LN_GET(key, b); \
	LN_LOOP key[k] = max(key[k], other[k]);
#define LN_BORROW(e) \
	{ \
		LN_LOOP other[k] = LN_GET(borrow, (e) ^ (((e) + LANES - 1) % LANES)); \
		LN_LOOP { \
			if (u0 + k == (e)) { \
				const uint d = a[t][k] - n[t][k] - other[k]; \
				borrow[k] = d >> 31; \
				if (subtract) a[t][k] = d & DIGIT_MASK; \
			} \
		} \
	}
static inline __attribute__((always_inline)) void ln_canonical(uint a[][LN_PER], const uint n[][LN_PER], uint u0) {
	for (int round = 0 ; round < 3 ; ++round) {
		uint key[LN_PER], other[LN_PER], borrow[LN_PER];
		LN_LOOP {
			key[k] = 0;
			LN_UNROLL for (int t = 0 ; t < LN_S ; ++t)
				if (a[t][k] != n[t][k]) key[k] = (uint)(LANES * t + u0 + k + 1) << 1 | (a[t][k] > n[t][k]);
			borrow[k] = 0;
		}
		LN_BITS(LN_KEY_MAX)
		const bool subtract = !key[0] || (key[0] & 1);
		LN_UNROLL for (int t = 0 ; t < LN_S ; ++t) {
			LN_EACH(LN_BORROW)
		}
	}
}
// Returns digit i of a number in 32-bit limbs. Limb j is at words[j * count + id].
static inline uint ln_digit(__global const uint *words, uint count, size_t id, int i) {
	const int w = 29 * i / 32, s = 29 * i % 32;
	const uint lo = w < LIMBS ? words[(size_t)w * count + id] : 0, hi = w + 1 < LIMBS ? words[(size_t)(w + 1) * count + id] : 0;
	return (uint)((((ulong)hi << 32) | lo) >> s) & DIGIT_MASK;
}
// Loads the digits of the lane. Every lane reads the same limbs, with constant indices and each limb once. It keeps its
// own digit of each big digit.
static inline __attribute__((always_inline)) void ln_load(__global const uint *words, uint count, size_t id, uint u0, uint v[][LN_PER]) {
	LN_UNROLL for (int t = 0 ; t < LN_S ; ++t) {
		uint digit[LANES];
		LN_UNROLL for (int e = 0 ; e < LANES ; ++e) digit[e] = ln_digit(words, count, id, LANES * t + e);
		LN_LOOP {
			v[t][k] = digit[0];
			LN_UNROLL for (int e = 1 ; e < LANES ; ++e) v[t][k] = u0 + k == e ? digit[e] : v[t][k];
			LN_KEEP(v[t][k]);
		}
	}
}
// The lanes combine their digits of limb j, and lane j % LANES stores the limb.
#define LN_OR(b) \
	LN_LOOP other[k] = LN_GET(part, b); \
	LN_LOOP part[k] |= other[k];
static inline __attribute__((always_inline)) void ln_store(const uint a[][LN_PER], __global uint *words, uint count, size_t id, uint u0) {
	LN_UNROLL for (int j = 0 ; j < LIMBS ; ++j) {
		uint part[LN_PER], other[LN_PER];
		LN_LOOP {
			part[k] = 0;
			LN_UNROLL for (int i = 32 * j / 29 ; i <= (32 * j + 31) / 29 && i < DIGITS ; ++i) {
				const int s = 29 * i - 32 * j;
				if (u0 + k == i % LANES) part[k] |= s >= 0 ? a[i / LANES][k] << s : a[i / LANES][k] >> -s;
			}
		}
		LN_BITS(LN_OR)
		LN_LOOP {
			if (u0 + k == j % LANES) words[(size_t)j * count + id] = part[k];
		}
	}
}
// id is the candidate of the work-item, and u0 is the first lane of the work-item.
#define LN_ITEM(id, u0) \
	const size_t id = get_global_id(0) / (LANES / LN_PER); \
	const uint u0 = LN_PER == 1 ? (uint)(get_global_id(0) % LANES) : 0
// Processes the exponent bits top..bottom of n - 1 in the same way as FIPS_EXPONENT.
static inline __attribute__((always_inline)) void ln_slice(__global const uint *numbers, __global uint *state,
    __global const uint *alive, uint count, int top, int bottom) {
	LN_ITEM(id, u0);
	if (id >= count || !alive[id]) return;
	uint a[LN_S][LN_PER], n[LN_S][LN_PER], m[LN_S][LN_PER], nLow[LANES];
	ln_load(numbers, count, id, u0, n);
	ln_load(state, count, id, u0, a);
	LN_UNROLL for (int d = 0 ; d < LANES ; ++d) nLow[d] = ln_digit(numbers, count, id, d);
	const uint inv = fips_inverse(numbers[id]) & DIGIT_MASK;
	const int last = bottom >> 5;
	uint word = numbers[(size_t)(top >> 5) * count + id];
	for (int w = top >> 5 ; w >= last ; --w) {
		const uint next = w > last ? numbers[(size_t)(w - 1) * count + id] : 0;
		const uint e = w ? word : word - 1;
		for (int b = min(31, top - 32 * w) ; b >= max(0, bottom - 32 * w) ; --b) ln_square(a, n, m, nLow, inv, u0, (e >> b) & 1);
		word = next;
	}
	ln_canonical(a, n, u0);
	// The stores use their own address variable. Otherwise the compiler keeps the 64-bit addresses of the limbs from
	// the loads (2 LIMBS registers) during the whole exponent loop.
	size_t at = id;
	LN_KEEP(at);
	ln_store(a, state, count, at, u0);
}
// Direct test with the largest operands. It returns a^2 2^-MONT_BITS mod n.
__kernel void square_carry_probe(__global const uint *modulus, __global uint *operand, uint count) {
	LN_ITEM(id, u0);
	if (id >= count) return;
	uint a[LN_S][LN_PER], n[LN_S][LN_PER], m[LN_S][LN_PER], nLow[LANES];
	ln_load(modulus, 1, 0, u0, n);
	ln_load(operand, 1, 0, u0, a);
	LN_UNROLL for (int d = 0 ; d < LANES ; ++d) nLow[d] = ln_digit(modulus, 1, 0, d);
	ln_square(a, n, m, nLow, fips_inverse(modulus[0]) & DIGIT_MASK, u0, 0);
	ln_canonical(a, n, u0);
	ln_store(a, operand, 1, 0, u0);
}
#endif
