// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

// These exact Montgomery functions use 32-bit limbs. The kernels use them to construct candidates and to convert the
// results of finished tests. The miner specifies LIMBS in the build options.

int ge(const uint *a, const uint *b) {
	for (int j = LIMBS - 1 ; j >= 0 ; --j) {
		if (a[j] != b[j]) return a[j] > b[j];
	}
	return 1;
}

void subtract(uint *a, const uint *n) {
	ulong borrow = 0;
	for (int j = 0 ; j < LIMBS ; ++j) {
		ulong sub = (ulong)n[j] + borrow;
		uint old = a[j];
		a[j] = old - (uint)sub;
		borrow = (ulong)old < sub;
	}
}

// Montgomery multiplication with coarsely integrated operand scanning (CIOS) and radix 2^32. Each inner sum fits in a
// ulong, because (2^32-1)^2 + 2*(2^32-1) = 2^64-1. The two extra limbs of t keep the overflow, also for a modulus
// immediately below 2^(32*LIMBS).
void montgomery(uint *out, const uint *a, const uint *b,
    const uint *n, uint inverse) {
	uint t[LIMBS + 2];
	for (int j = 0 ; j < LIMBS + 2 ; ++j) t[j] = 0;
	for (int i = 0 ; i < LIMBS ; ++i) {
		ulong carry = 0;
		for (int j = 0 ; j < LIMBS ; ++j) {
			ulong v = (ulong)a[j] * b[i] + t[j] + carry;
			t[j] = (uint)v;
			carry = v >> 32;
		}
		ulong v = (ulong)t[LIMBS] + carry;
		t[LIMBS] = (uint)v;
		t[LIMBS + 1] = (uint)(v >> 32);
		uint m = t[0] * inverse;
		carry = 0;
		for (int j = 0 ; j < LIMBS ; ++j) {
			v = (ulong)m * n[j] + t[j] + carry;
			if (j) t[j - 1] = (uint)v;
			carry = v >> 32;
		}
		v = (ulong)t[LIMBS] + carry;
		t[LIMBS - 1] = (uint)v;
		t[LIMBS] = t[LIMBS + 1] + (uint)(v >> 32);
	}
	if (t[LIMBS] || ge(t, n)) subtract(t, n);
	for (int j = 0 ; j < LIMBS ; ++j) out[j] = t[j];
}

void double_mod(uint *a, const uint *n) {
	uint carry = 0;
	for (int j = 0 ; j < LIMBS ; ++j) {
		uint next = a[j] >> 31;
		a[j] = (a[j] << 1) | carry;
		carry = next;
	}
	if (carry || ge(a, n)) subtract(a, n);
}
