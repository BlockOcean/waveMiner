// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

// This file constructs the candidates and executes the base-2 Fermat test in slices of the exponent.
// OpenCL C 1.2 uses the inline linkage rules of C. If a driver does not inline a plain inline function for wide
// candidates, its call can stay unresolved. Therefore the constructor is always inlined into pool_construct.
static inline __attribute__((always_inline)) void construct_factor(__global const uint *base, __global const uint *primorial,
    ulong factor, ulong offset, size_t id,
    __global uint *numbers, __global uint *ones, __global uint *state,
    uint count, __global uint *status) {
	uint n[LIMBS], x[LIMBS];
	ulong carry = 0;
	uint invalid = 0;
	for (int j = 0 ; j < LIMBS ; ++j) {
		ulong v = (ulong)primorial[j] * (uint)factor + base[j] + carry;
		n[j] = (uint)v;
		carry = v >> 32;
	}
	if (carry) {
		atomic_or(status + 1, 2u);
		invalid = 1;
	}
	carry = 0;
	for (int j = 1 ; j < LIMBS ; ++j) {
		ulong v = (ulong)primorial[j - 1] * (uint)(factor >> 32) + n[j] + carry;
		n[j] = (uint)v;
		carry = v >> 32;
	}
	if (carry || ((factor >> 32) && primorial[LIMBS - 1])) {
		atomic_or(status + 1, 2u);
		invalid = 1;
	}
	carry = offset;
	for (int j = 0 ; j < LIMBS ; ++j) {
		ulong v = (ulong)n[j] + (uint)carry;
		n[j] = (uint)v;
		carry = (carry >> 32) + (v >> 32);
		x[j] = j == 0;
	}
	if (carry || !(n[0] & 1u)) {
		atomic_or(status + 1, 2u);
		invalid = 1;
	}
	int firstBit = 0;
	// If n > 1 is odd and has b bits, then 2^(b-1) < n. Therefore the first b-1 doublings of 1 need no reduction. The
	// code starts at this power and keeps the exact radix 2^MONT_BITS. It calculates b after ALL carries of the
	// construction, also in the padded high limbs. For an invalid candidate and for n = 1, x starts at 1, so that the
	// outputs stay the same as without this shortcut. Never use the status word to decide if a candidate is valid,
	// because all work-items share it.
	if (!invalid) {
		int top = 0;
		uint high = n[0];
		// Loops with fixed indices avoid dynamic indices into private arrays.
		for (int j = 1 ; j < LIMBS ; ++j) {
			if (n[j]) {
				top = j;
				high = n[j];
			}
		}
		if (top > 0 || high > 1u) {
			uint shift = 31u - clz(high); // high is not zero, and shift is 0..31
			firstBit = 32 * top + (int)shift;
			for (int j = 0 ; j < LIMBS ; ++j) x[j] = j == top ? 1u << shift : 0u;
		}
	}
	for (int bit = firstBit ; bit < MONT_BITS ; ++bit) double_mod(x, n);
	for (int j = 0 ; j < LIMBS ; ++j) {
		numbers[(size_t)j * count + id] = n[j];
		ones[(size_t)j * count + id] = state[(size_t)j * count + id] = x[j];
	}
}
#if LANES > 1
__kernel FIPS_OCCUPANCY void prime_slice(__global const uint *numbers, __global uint *state,
    __global const uint *alive, uint count, int top, int bottom) {
	ln_slice(numbers, state, alive, count, top, bottom);
}
#else
__kernel FIPS_OCCUPANCY void prime_slice(__global const uint *numbers, __global uint *state,
    __global const uint *alive, uint count, int top, int bottom) {
	size_t id = get_global_id(0);
	if (id >= count || !alive[id]) return;
	uint n[LIMBS], x[LIMBS];
	for (int j = 0 ; j < LIMBS ; ++j) {
		n[j] = numbers[(size_t)j * count + id];
		x[j] = state[(size_t)j * count + id];
	}
#if FIPS29
	fips29_slice(x, n, numbers, count, id, top, bottom);
#else
	fips_slice(x, n, numbers, count, id, top, bottom);
#endif
	for (int j = 0 ; j < LIMBS ; ++j) state[(size_t)j * count + id] = x[j];
}
#endif
