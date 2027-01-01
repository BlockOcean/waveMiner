// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

// The bucket sieve. For each slice, it marks the hits of the small primes in local memory. For larger primes, it routes
// the hits to one bucket per slice. All positions are relative to the origin of an epoch and are below 2^31. Therefore
// the arithmetic for each round and each hit is 32-bit.
//
// Calculates a - b mod p for canonical residues a, b < p, with p > 0. Both subtractions stay in [0, p). Unlike a+p-b,
// they cannot overflow near UINT32_MAX.
static inline uint sieve_submod(uint a, uint b, uint p) {
	return a >= b ? a - b : p - (b - a);
}
// Calculates a + b mod p for canonical a, b < p and any p < 2^32.
static inline uint bucket_addmod(uint a, uint b, uint p) {
	return a >= p - b ? a - (p - b) : a + b;
}
// Calculates g * v mod p with double-and-add. g is a gap between offsets, which is the same for all work-items of a
// launch.
static inline uint bucket_mulmod(ulong g, uint v, uint p) {
	uint acc = 0;
	for (int bit = g ? 63 - (int)clz(g) : -1 ; bit >= 0 ; --bit) {
		acc = bucket_addmod(acc, acc, p);
		if ((g >> bit) & 1) acc = bucket_addmod(acc, v, p);
	}
	return acc;
}
// Calculates v mod q for v <= 2^31. `scaled` is the float (1 - 2^-20) v, which is the same for all work-items.
// - For q > v, the result is v.
// - For q >= 2^12, the function uses a float quotient and one correction. The correction is sufficient, because
//   v / q <= 2^19 and the relative error of the division is below 2^-21. Therefore the scaled quotient lies in
//   (v / q - 1, v / q).
// - For other values of q, it uses the remainder instruction of the hardware.
static inline uint bucket_reduce(uint v, float scaled, uint q) {
	if (q > v) return v;
	if (q < 4096) return v % q;
	const uint r = v - (uint)(scaled / convert_float(q)) * q;
	return r >= q ? r - q : r;
}
// Calculates the inverse of the primorial modulo each prime of the table. The kernel reduces the words of the primorial
// modulo p and then uses the extended Euclidean algorithm with unsigned coefficients. The magnitudes of the
// coefficients are at most p, and their signs alternate. A prime that divides the primorial receives the value 0.
__kernel void bucket_inverses(__global const uint *primes, __global uint *inverses,
    __global const uint *primorial, uint words, uint count) {
	size_t id = get_global_id(0);
	if (id >= count) return;
	const uint p = primes[id];
	ulong r = 0;
	for (int j = (int)words - 1 ; j >= 0 ; --j) r = ((r << 32) | primorial[j]) % p;
	uint a = p, b = (uint)r, x0 = 0, x1 = 1, odd = 1;
	while (b) {
		const uint q = a / b, rest = a - q * b, x = x0 + q * x1;
		a = b;
		b = rest;
		x0 = x1;
		x1 = x;
		odd ^= 1;
	}
	inverses[id] = r ? (odd ? p - x0 : x0) : 0;
}
// Prepares the roots for one epoch of a reservation. roots[id] becomes the first hit of member 0, relative to `origin`.
// The base is q * primorial + remainder with a 64-bit remainder. Therefore the root
// -(q + origin + remainder / primorial) mod p reduces only the short q.
__kernel void bucket_prepare(__global const uint *primes, __global const uint *inverses,
    __global uint *roots, __global const uint *quotient, uint words,
    ulong remainder, uint count, ulong origin) {
	size_t id = get_global_id(0);
	if (id >= count) return;
	uint p = primes[id];
	ulong r = 0;
	for (int j = (int)words - 1 ; j >= 0 ; --j) r = ((r << 32) | quotient[j]) % p;
	r = (r + origin % p + remainder % p * inverses[id]) % p;
	roots[id] = r ? p - (uint)r : 0;
}
// Calculates the roots of the next epoch from the roots of this epoch. The origin moves forward by `span` <= 2^31
// positions.
__kernel void bucket_advance(__global const uint *primes, __global uint *roots, uint count, uint span) {
	size_t id = get_global_id(0);
	if (id >= count) return;
	const uint p = primes[id];
	roots[id] = sieve_submod(roots[id], bucket_reduce(span, convert_float(span) * 0x1.ffffep-1f, p), p);
}
// Creates the table of the small primes. Each entry has the prime, its Barrett constant and one root per member,
// relative to the epoch. The kernel reads the primes of the tile from index `from` and writes the entries from index
// `first`.
__kernel void bucket_prepare_small(__global const uint *primes, __global const uint *inverses,
    __global const uint *roots, __global const ulong *offsets, uint members,
    uint count, uint from, uint first, uint stride, __global uint *smallPrimes,
    __global uint *smallMagic, __global uint *smallRoots) {
	size_t id = get_global_id(0);
	if (id >= count) return;
	const size_t i = (size_t)from + id;
	uint p = primes[i], inv = inverses[i], rho = roots[i], d = 0;
	size_t k = (size_t)first + id;
	smallPrimes[k] = p;
	smallMagic[k] = 0xffffffffu / p;
	for (uint j = 0 ; j < members ; ++j) {
		if (j) d = bucket_addmod(d, bucket_mulmod(offsets[j] - offsets[j - 1], inv, p), p);
		smallRoots[(size_t)j * stride + k] = sieve_submod(rho, d, p);
	}
}
// The number of primes that a work-item processes in each batch of bucket_fill.
#define BUCKET_FILL_PRIMES 4
// The modes of bucket_fill_visit:
//   COUNT: count each hit
//   ROWS: write each hit to the row of its bucket, or to the spill list
//   ROWS_SINGLE: the same as ROWS, for primes that are at least the extent (at most one hit per member)
//   STORE: store each hit at the cursor of its bucket run
#define BUCKET_FILL_COUNT 0
#define BUCKET_FILL_ROWS 1
#define BUCKET_FILL_ROWS_SINGLE 2
#define BUCKET_FILL_STORE 3
// Processes the `mine` primes of a work-group from index `first` once, in batches of lsize * BUCKET_FILL_PRIMES. Each
// mode has its own inlined loops for two reasons:
// - The loops for counting and for rows contain no global stores. On gfx10, each local access after a branch would wait
//   for such stores.
// - The atomic operations of the modes stay separate, so that the counting mode can use atomics that do not return a
//   value.
// The function must be inlined, because the cbs work-group method of PoCL otherwise compiles it incorrectly.
__attribute__((always_inline)) static inline void
bucket_fill_visit(const uint mode, uint lid, uint lsize, __global const uint *primes, __global const uint *inverses,
    __global const uint *roots, size_t first, uint mine, __local const ulong *gaps, uint members,
    uint offset, uint extent, uint sliceBits, uint rowBits, __local uint *tally, __local uint *rows,
    __local uint *spilled, __local uint *list, uint spill, __global uint *entries, uint bucketBase,
    uint capacity) {
	const uint mask = (1u << sliceBits) - 1u;
	const float scaled = convert_float(offset) * 0x1.ffffep-1f;
	for (uint batch = 0 ; batch < mine ; batch += lsize * BUCKET_FILL_PRIMES) {
		// Each prime, twice its inverse (the offsets are even) and the root of member 0, relative to the pass. A
		// missing prime has p = UINT_MAX, twice = 0 and root = UINT_MAX, so that it never has a hit (extent <= 2^31).
		uint p[BUCKET_FILL_PRIMES], twice[BUCKET_FILL_PRIMES], root[BUCKET_FILL_PRIMES];
		for (uint k = 0 ; k < BUCKET_FILL_PRIMES ; ++k) {
			const uint index = batch + k * lsize + lid;
			p[k] = root[k] = UINT_MAX;
			twice[k] = 0;
			if (index < mine) {
				const size_t id = first + index;
				const uint q = primes[id], inv = inverses[id];
				p[k] = q;
				twice[k] = bucket_addmod(inv, inv, q);
				root[k] = sieve_submod(roots[id], bucket_reduce(offset, scaled, q), q);
			}
		}
		uint d[BUCKET_FILL_PRIMES];
		for (uint k = 0 ; k < BUCKET_FILL_PRIMES ; ++k) d[k] = 0;
		for (uint j = 0 ; j < members ; ++j) {
			// Adds half the gap times twice the inverse to d. The small gaps of tuple patterns use repeated additions.
			const ulong gap = gaps[j];
			if (gap <= 8) {
				for (uint g = 0 ; g < (uint)gap ; ++g)
					for (uint k = 0 ; k < BUCKET_FILL_PRIMES ; ++k) d[k] = bucket_addmod(d[k], twice[k], p[k]);
			} else {
				for (uint k = 0 ; k < BUCKET_FILL_PRIMES ; ++k) d[k] = bucket_addmod(d[k], bucket_mulmod(gap, twice[k], p[k]), p[k]);
			}
#pragma unroll
			for (uint k = 0 ; k < BUCKET_FILL_PRIMES ; ++k) {
				const uint q = p[k], x0 = sieve_submod(root[k], d[k], q);
				for (uint x = x0 ; x < extent ; ) {
					const uint b = x >> sliceBits;
					if (mode == BUCKET_FILL_COUNT)
						atomic_inc(tally + b);
					else if (mode == BUCKET_FILL_ROWS || mode == BUCKET_FILL_ROWS_SINGLE) {
						const uint i = atomic_inc(tally + b);
						if (i < (1u << rowBits))
							rows[(b << rowBits) + i] = x & mask;
						else {
							const uint s = atomic_inc(spilled);
							if (s < spill) list[s] = x;
						}
					} else
						entries[(size_t)(bucketBase + b) * capacity + min(atomic_inc(tally + b), capacity - 1)] = x & mask;
					if (mode == BUCKET_FILL_ROWS_SINGLE || extent - x <= q) break;
					x += q;
				}
			}
		}
	}
}
// Routes the hits in [offset, offset + extent) to buckets of 2^sliceBits positions. Each work-group processes `per` of
// the `count` primes from index `start`. It reserves the run of each bucket with one global atomic operation per
// bucket.
// - Without rows (rowBits = 0), the work-group counts its hits per bucket in local memory and reserves the runs. Then
//   it calculates the hits again and stores the positions relative to the slice.
// - With rows of 2^rowBits entries per bucket, the work-group processes its primes only once. It writes each hit to the
//   row of its bucket in local memory. If the row is full, it writes the hit to a list of `spill` entries. Then
//   consecutive work-items copy each row, so that the GPU can combine the stores. If the list overflows, the work-group
//   calculates its hits again and stores them directly.
// The counts continue to increase above `capacity`, so that bucket_slice can report an overflow and the miner can
// process the segment again. Until then, the entries above `capacity` overwrite the last entry of the bucket.
// `single` only has an effect with rows. It specifies that every prime is at least the extent.
// Local memory: `buckets` words. With rows, also (2 + 2^rowBits) * buckets + spill words.
// The kernels below declare the local variables of this function. These are the gaps between offsets, the number of
// hits after the ends of their rows, and the lowest bucket with hits.
__attribute__((always_inline)) static inline void
bucket_fill_body(__global const uint *primes, __global const uint *inverses,
    __global const uint *roots, uint start, uint count,
    __global const ulong *offsets, uint members, uint offset, uint extent,
    uint sliceBits, uint bucketBase, uint buckets, uint capacity,
    __global uint *counts, __global uint *entries, uint per, uint rowBits, uint spill,
    uint single, __local uint *tally, __local ulong *gaps, __local uint *spilled, __local uint *anchor) {
	const uint lid = get_local_id(0), lsize = get_local_size(0), mask = (1u << sliceBits) - 1u;
	const uint width = rowBits ? 1u << rowBits : 0;
	// With rows, local memory also contains the start of the reserved global run of each bucket and the cursor of this
	// run for spilled hits. After these, it contains the rows (positions relative to the slice) and the list of spilled
	// hits.
	__local uint *base = tally + buckets, *cursor = base + buckets, *rows = cursor + buckets, *list = rows + (buckets << rowBits);
	for (uint j = lid ; j < members ; j += lsize) gaps[j] = j ? (offsets[j] - offsets[j - 1]) >> 1 : 0;
	for (uint b = lid ; b < buckets ; b += lsize) tally[b] = 0;
	if (!lid) {
		*spilled = 0;
		*anchor = UINT_MAX;
	}
	barrier(CLK_LOCAL_MEM_FENCE);
	const size_t first = start + (size_t)get_group_id(0) * per;
	const uint mine = (uint)min((size_t)per, count - (first - start));
	if (width && single)
		bucket_fill_visit(BUCKET_FILL_ROWS_SINGLE, lid, lsize, primes, inverses, roots, first, mine, gaps, members, offset, extent, sliceBits,
		    rowBits, tally, rows, spilled, list, spill, entries, bucketBase, capacity);
	else if (width)
		bucket_fill_visit(BUCKET_FILL_ROWS, lid, lsize, primes, inverses, roots, first, mine, gaps, members, offset, extent, sliceBits,
		    rowBits, tally, rows, spilled, list, spill, entries, bucketBase, capacity);
	else
		bucket_fill_visit(BUCKET_FILL_COUNT, lid, lsize, primes, inverses, roots, first, mine, gaps, members, offset, extent, sliceBits,
		    rowBits, tally, rows, spilled, list, spill, entries, bucketBase, capacity);
	barrier(CLK_LOCAL_MEM_FENCE);
	for (uint b = lid ; b < buckets ; b += lsize) {
		const uint n = tally[b], at = n ? atomic_add(counts + bucketBase + b, n) : 0;
		if (!width)
			tally[b] = at;
		else {
			base[b] = at;
			cursor[b] = at + width;
			if (n) atomic_min(anchor, b);
		}
	}
	barrier(CLK_LOCAL_MEM_FENCE);
	if (!width || *spilled > spill) {
		// Calculate the hits again and store them at the cursors of the runs.
		bucket_fill_visit(BUCKET_FILL_STORE, lid, lsize, primes, inverses, roots, first, mine, gaps, members, offset, extent, sliceBits,
		    rowBits, width ? base : tally, rows, spilled, list, spill, entries, bucketBase, capacity);
		return;
	}
	if (*anchor == UINT_MAX) return;
	// Each work-item copies eight slots of the rows at a time. It executes all local reads before the stores, and there
	// is no branch between the stores. The reason is that gfx10 waits for outstanding stores before a memory access
	// that follows a local access across a branch. A slot after the last hit of its row repeats the last hit of the
	// row. In an empty row, a slot repeats the first hit of the anchor, so that every slot stores a value. Entries
	// above `capacity` overwrite the last entry of the bucket. This is permitted, because the miner processes the
	// segment again after an overflow.
	const uint slots = buckets << rowBits, a = *anchor, aBase = base[a];
	for (uint s = lid ; s < slots ; s += 8 * lsize) {
		uint x[8];
		size_t at[8];
		for (uint k = 0 ; k < 8 ; ++k) {
			const uint t = min(s + k * lsize, slots - 1), b = t >> rowBits, n = min(tally[b], width);
			const uint c = n ? b : a, i = n ? min(t & (width - 1), n - 1) : 0;
			x[k] = rows[(c << rowBits) + i];
			at[k] = (size_t)(bucketBase + c) * capacity + min((n ? base[b] : aBase) + i, capacity - 1);
		}
		for (uint k = 0 ; k < 8 ; ++k) entries[at[k]] = x[k];
	}
	for (uint s = lid ; s < *spilled ; s += lsize) {
		const uint x = list[s], b = x >> sliceBits;
		entries[(size_t)(bucketBase + b) * capacity + min(atomic_inc(cursor + b), capacity - 1)] = x & mask;
	}
}
// Executes bucket_fill_body. bucket_reduce calculates `offset` modulo each prime.
__kernel void bucket_fill(__global const uint *primes, __global const uint *inverses,
    __global const uint *roots, uint start, uint count,
    __global const ulong *offsets, uint members, uint offset, uint extent,
    uint sliceBits, uint bucketBase, uint buckets, uint capacity,
    __global uint *counts, __global uint *entries, uint per, uint rowBits, uint spill,
    uint single, __local uint *tally) {
	// Half the gaps between offsets (the offsets are even). Each member step reads them, and members <= 64. With rows,
	// `spilled` is the number of hits after the ends of their rows, and `anchor` is the lowest bucket with hits.
	__local ulong gaps[64];
	__local uint spilled, anchor;
	bucket_fill_body(primes, inverses, roots, start, count, offsets, members, offset, extent, sliceBits, bucketBase, buckets,
	    capacity, counts, entries, per, rowBits, spill, single, tally, gaps, &spilled, &anchor);
}
// The fill with a dead-word map. The setting OpenCLSieveDeadWords enables it, and tests can also specify a map
// (PipelineOptions::sieveDeadMap). This version of bucket_fill ignores the hits on words of 32 positions that the map
// marks as dead. This saves their routing, their stores and their marks in the slice, but each hit needs a lookup in
// the map. Word w after the origin of the map is dead if bit w % 32 of dead[w / 32] is set. The first word of a pass is
// w = deadFirst.
// These functions are copies of the functions above with the lookups added. With one function for both versions, the
// compiler creates different code for bucket_fill.
//
// The number of members whose map words load together. The kernel loads the words for their first hits before it uses
// one of them.
#define BUCKET_DEAD_MEMBERS 8
// Routes one hit at position x of the pass in the same way as bucket_fill_visit.
__attribute__((always_inline)) static inline void
bucket_fill_hit(const uint mode, uint x, uint sliceBits, uint mask, uint rowBits, __local uint *tally, __local uint *rows,
    __local uint *spilled, __local uint *list, uint spill, __global uint *entries, uint bucketBase, uint capacity) {
	const uint b = x >> sliceBits;
	if (mode == BUCKET_FILL_COUNT)
		atomic_inc(tally + b);
	else if (mode == BUCKET_FILL_ROWS || mode == BUCKET_FILL_ROWS_SINGLE) {
		const uint i = atomic_inc(tally + b);
		if (i < (1u << rowBits))
			rows[(b << rowBits) + i] = x & mask;
		else {
			const uint s = atomic_inc(spilled);
			if (s < spill) list[s] = x;
		}
	} else
		entries[(size_t)(bucketBase + b) * capacity + min(atomic_inc(tally + b), capacity - 1)] = x & mask;
}
// Adds half the gap times twice the inverse to d, as bucket_fill_visit does.
__attribute__((always_inline)) static inline void
bucket_fill_shift(ulong gap, uint *d, const uint *twice, const uint *p) {
	if (gap <= 8) {
		for (uint g = 0 ; g < (uint)gap ; ++g)
			for (uint k = 0 ; k < BUCKET_FILL_PRIMES ; ++k) d[k] = bucket_addmod(d[k], twice[k], p[k]);
	} else {
		for (uint k = 0 ; k < BUCKET_FILL_PRIMES ; ++k) d[k] = bucket_addmod(d[k], bucket_mulmod(gap, twice[k], p[k]), p[k]);
	}
}
// This function is bucket_fill_visit with the lookups. It loads the map words for the first hits of BUCKET_DEAD_MEMBERS
// members before it uses one of them. The position UINT_MAX shows that there is no member. For the other hits of a
// prime, the function loads the map words one at a time.
__attribute__((always_inline)) static inline void
bucket_fill_visit_dead(const uint mode, uint lid, uint lsize, __global const uint *primes, __global const uint *inverses,
    __global const uint *roots, size_t first, uint mine, __local const ulong *gaps, uint members,
    uint offset, uint extent, uint sliceBits, uint rowBits, __local uint *tally, __local uint *rows,
    __local uint *spilled, __local uint *list, uint spill, __global uint *entries, uint bucketBase,
    uint capacity, __global const uint *dead, uint deadFirst) {
	const uint mask = (1u << sliceBits) - 1u;
	const float scaled = convert_float(offset) * 0x1.ffffep-1f;
	for (uint batch = 0 ; batch < mine ; batch += lsize * BUCKET_FILL_PRIMES) {
		uint p[BUCKET_FILL_PRIMES], twice[BUCKET_FILL_PRIMES], root[BUCKET_FILL_PRIMES];
		for (uint k = 0 ; k < BUCKET_FILL_PRIMES ; ++k) {
			const uint index = batch + k * lsize + lid;
			p[k] = root[k] = UINT_MAX;
			twice[k] = 0;
			if (index < mine) {
				const size_t id = first + index;
				const uint q = primes[id], inv = inverses[id];
				p[k] = q;
				twice[k] = bucket_addmod(inv, inv, q);
				root[k] = sieve_submod(roots[id], bucket_reduce(offset, scaled, q), q);
			}
		}
		uint d[BUCKET_FILL_PRIMES];
		for (uint k = 0 ; k < BUCKET_FILL_PRIMES ; ++k) d[k] = 0;
		for (uint j0 = 0 ; j0 < members ; j0 += BUCKET_DEAD_MEMBERS) {
			uint x0[BUCKET_DEAD_MEMBERS][BUCKET_FILL_PRIMES], word[BUCKET_DEAD_MEMBERS][BUCKET_FILL_PRIMES];
#pragma unroll
			for (uint i = 0 ; i < BUCKET_DEAD_MEMBERS ; ++i) {
				if (j0 + i < members) bucket_fill_shift(gaps[j0 + i], d, twice, p);
#pragma unroll
				for (uint k = 0 ; k < BUCKET_FILL_PRIMES ; ++k) x0[i][k] = j0 + i < members ? sieve_submod(root[k], d[k], p[k]) : UINT_MAX;
			}
#pragma unroll
			for (uint i = 0 ; i < BUCKET_DEAD_MEMBERS ; ++i)
#pragma unroll
				for (uint k = 0 ; k < BUCKET_FILL_PRIMES ; ++k)
					word[i][k] = x0[i][k] < extent ? dead[(deadFirst + (x0[i][k] >> 5)) >> 5] : 0;
#pragma unroll
			for (uint i = 0 ; i < BUCKET_DEAD_MEMBERS ; ++i)
#pragma unroll
				for (uint k = 0 ; k < BUCKET_FILL_PRIMES ; ++k) {
					const uint q = p[k];
					uint bits = word[i][k];
					for (uint x = x0[i][k] ; x < extent ; ) {
						if (!((bits >> ((deadFirst + (x >> 5)) & 31)) & 1))
							bucket_fill_hit(mode, x, sliceBits, mask, rowBits, tally, rows, spilled, list, spill, entries, bucketBase, capacity);
						if (mode == BUCKET_FILL_ROWS_SINGLE || extent - x <= q) break;
						x += q;
						bits = dead[(deadFirst + (x >> 5)) >> 5];
					}
				}
		}
	}
}
// This function is bucket_fill_body with bucket_fill_visit_dead. The comments in bucket_fill_body also apply here.
__attribute__((always_inline)) static inline void
bucket_fill_body_dead(__global const uint *primes, __global const uint *inverses,
    __global const uint *roots, uint start, uint count,
    __global const ulong *offsets, uint members, uint offset, uint extent,
    uint sliceBits, uint bucketBase, uint buckets, uint capacity,
    __global uint *counts, __global uint *entries, uint per, uint rowBits, uint spill,
    uint single, __local uint *tally, __local ulong *gaps, __local uint *spilled, __local uint *anchor,
    __global const uint *dead, uint deadFirst) {
	const uint lid = get_local_id(0), lsize = get_local_size(0), mask = (1u << sliceBits) - 1u;
	const uint width = rowBits ? 1u << rowBits : 0;
	__local uint *base = tally + buckets, *cursor = base + buckets, *rows = cursor + buckets, *list = rows + (buckets << rowBits);
	for (uint j = lid ; j < members ; j += lsize) gaps[j] = j ? (offsets[j] - offsets[j - 1]) >> 1 : 0;
	for (uint b = lid ; b < buckets ; b += lsize) tally[b] = 0;
	if (!lid) {
		*spilled = 0;
		*anchor = UINT_MAX;
	}
	barrier(CLK_LOCAL_MEM_FENCE);
	const size_t first = start + (size_t)get_group_id(0) * per;
	const uint mine = (uint)min((size_t)per, count - (first - start));
	if (width && single)
		bucket_fill_visit_dead(BUCKET_FILL_ROWS_SINGLE, lid, lsize, primes, inverses, roots, first, mine, gaps, members, offset, extent, sliceBits,
		    rowBits, tally, rows, spilled, list, spill, entries, bucketBase, capacity, dead, deadFirst);
	else if (width)
		bucket_fill_visit_dead(BUCKET_FILL_ROWS, lid, lsize, primes, inverses, roots, first, mine, gaps, members, offset, extent, sliceBits,
		    rowBits, tally, rows, spilled, list, spill, entries, bucketBase, capacity, dead, deadFirst);
	else
		bucket_fill_visit_dead(BUCKET_FILL_COUNT, lid, lsize, primes, inverses, roots, first, mine, gaps, members, offset, extent, sliceBits,
		    rowBits, tally, rows, spilled, list, spill, entries, bucketBase, capacity, dead, deadFirst);
	barrier(CLK_LOCAL_MEM_FENCE);
	for (uint b = lid ; b < buckets ; b += lsize) {
		const uint n = tally[b], at = n ? atomic_add(counts + bucketBase + b, n) : 0;
		if (!width)
			tally[b] = at;
		else {
			base[b] = at;
			cursor[b] = at + width;
			if (n) atomic_min(anchor, b);
		}
	}
	barrier(CLK_LOCAL_MEM_FENCE);
	if (!width || *spilled > spill) {
		bucket_fill_visit_dead(BUCKET_FILL_STORE, lid, lsize, primes, inverses, roots, first, mine, gaps, members, offset, extent, sliceBits,
		    rowBits, width ? base : tally, rows, spilled, list, spill, entries, bucketBase, capacity, dead, deadFirst);
		return;
	}
	if (*anchor == UINT_MAX) return;
	const uint slots = buckets << rowBits, a = *anchor, aBase = base[a];
	for (uint s = lid ; s < slots ; s += 8 * lsize) {
		uint x[8];
		size_t at[8];
		for (uint k = 0 ; k < 8 ; ++k) {
			const uint t = min(s + k * lsize, slots - 1), b = t >> rowBits, n = min(tally[b], width);
			const uint c = n ? b : a, i = n ? min(t & (width - 1), n - 1) : 0;
			x[k] = rows[(c << rowBits) + i];
			at[k] = (size_t)(bucketBase + c) * capacity + min((n ? base[b] : aBase) + i, capacity - 1);
		}
		for (uint k = 0 ; k < 8 ; ++k) entries[at[k]] = x[k];
	}
	for (uint s = lid ; s < *spilled ; s += lsize) {
		const uint x = list[s], b = x >> sliceBits;
		entries[(size_t)(bucketBase + b) * capacity + min(atomic_inc(cursor + b), capacity - 1)] = x & mask;
	}
}
// This kernel is bucket_fill with a dead-word map.
__kernel void bucket_fill_dead(__global const uint *primes, __global const uint *inverses,
    __global const uint *roots, uint start, uint count,
    __global const ulong *offsets, uint members, uint offset, uint extent,
    uint sliceBits, uint bucketBase, uint buckets, uint capacity,
    __global uint *counts, __global uint *entries, uint per, uint rowBits, uint spill,
    uint single, __global const uint *dead, uint deadFirst, __local uint *tally) {
	__local ulong gaps[64];
	__local uint spilled, anchor;
	bucket_fill_body_dead(primes, inverses, roots, start, count, offsets, members, offset, extent, sliceBits, bucketBase, buckets,
	    capacity, counts, entries, per, rowBits, spill, single, tally, gaps, &spilled, &anchor, dead, deadFirst);
}
// Creates the dead-word map for OpenCLSieveDeadWords. The map covers `span` positions from epoch position `offset`,
// with one work-group for each slice. Each work-group marks the slice primes in a bitmap of the slice in local memory,
// as bucket_slice does. Then it sets bit w % 32 of dead[w / 32] for each word w of the pass in which all 32 positions
// are marked. A slice contains complete words of the map, because it has at least 2^10 positions. Words after the span
// are never dead.
__kernel void bucket_dead_map(__global const uint *smallPrimes, __global const uint *smallMagic,
    __global const uint *smallRoots, uint small, uint members, uint sliceBits, uint offset, uint span,
    __global uint *dead, __local uint *bitmap) {
	const uint lid = get_local_id(0), lsize = get_local_size(0), sliceStart = get_group_id(0) << sliceBits;
	const uint extent = min(span - sliceStart, 1u << sliceBits), words = (extent + 31) >> 5;
	for (uint w = lid ; w < words ; w += lsize) bitmap[w] = 0;
	barrier(CLK_LOCAL_MEM_FENCE);
	const uint origin = offset + sliceStart;
	for (uint i = lid ; i < small ; i += lsize) {
		const uint p = smallPrimes[i];
		uint r = origin - mul_hi(origin, smallMagic[i]) * p;
		if (r >= p) r -= p;
		for (uint j0 = 0 ; j0 < members ; j0 += 8) {
			uint first[8];
			for (uint k = 0 ; k < 8 ; ++k) first[k] = j0 + k < members ? smallRoots[(size_t)(j0 + k) * small + i] : 0;
			for (uint k = 0 ; k < 8 ; ++k) {
				if (j0 + k >= members) break;
				for (uint x = sieve_submod(first[k], r, p) ; x < extent ; x += p)
					atomic_or(bitmap + (x >> 5), 1u << (x & 31));
			}
		}
	}
	barrier(CLK_LOCAL_MEM_FENCE);
	for (uint m = lid ; m << 10 < (1u << sliceBits) ; m += lsize) {
		uint bits = 0;
		for (uint k = 0 ; k < 32 ; ++k) {
			const uint w = (m << 5) + k;
			bits |= (w < words && bitmap[w] == ~0u) ? 1u << k : 0;
		}
		dead[(sliceStart >> 10) + m] = bits;
	}
}
// The second step of a split fill. bucket_fill routed the hits to coarse buckets, and each coarse bucket contains
// 2^splitBits buckets. The positions are relative to the coarse bucket. This kernel sorts them into the `buckets`
// buckets of 2^sliceBits positions.
// A work-group processes up to `chunk` entries of one coarse bucket, and each coarse bucket has `parts` work-groups.
// The work-group counts the entries per bucket and reserves the run of each bucket with one global atomic operation.
// Then it sorts the entries by bucket in local memory, and consecutive work-items copy the runs. The work-group reads
// its entries twice and does not keep them across a barrier, because the cbs work-group method of PoCL compiles such
// code incorrectly.
// A coarse count can be larger than coarseCapacity (2^splitBits times `capacity`). Then the kernel adds `capacity` plus
// the excess to the count of each bucket in the coarse bucket. As a result, bucket_slice reports an overflow for each
// of these buckets. The largest reported count is at least the count of the bucket with the most hits.
// Local memory: `chunk` words.
__kernel void bucket_split(__global const uint *coarseCounts, __global const uint *coarseEntries, uint coarseCapacity,
    uint parts, uint chunk, uint splitBits, uint sliceBits, uint buckets,
    __global uint *counts, __global uint *entries, uint capacity, __local uint *stage) {
	const uint lid = get_local_id(0), lsize = get_local_size(0), mask = (1u << sliceBits) - 1u;
	const uint coarse = get_group_id(0) / parts, from = get_group_id(0) % parts * chunk;
	const uint first = coarse << splitBits, width = min(1u << splitBits, buckets - first);
	// For each bucket (splitBits <= 6):
	//   tally: the number of hits
	//   cursor: the sort cursor, which starts at the first sorted slot of the bucket
	//   delta: the start of the reserved run minus the first sorted slot of the bucket
	__local uint tally[64], cursor[64], delta[64];
	const uint total = coarseCounts[coarse], n = min(total, coarseCapacity);
	if (!from && total > coarseCapacity)
		for (uint g = lid ; g < width ; g += lsize) atomic_add(counts + first + g, capacity + (total - coarseCapacity));
	if (from >= n) return;
	const uint m = min(chunk, n - from);
	__global const uint *list = coarseEntries + (size_t)coarse * coarseCapacity + from;
	for (uint g = lid ; g < width ; g += lsize) tally[g] = 0;
	barrier(CLK_LOCAL_MEM_FENCE);
	for (uint e = lid ; e < m ; e += lsize) atomic_inc(tally + (list[e] >> sliceBits));
	barrier(CLK_LOCAL_MEM_FENCE);
	for (uint g = lid ; g < width ; g += lsize) {
		uint before = 0;
		for (uint h = 0 ; h < g ; ++h) before += tally[h];
		const uint hits = tally[g], at = hits ? atomic_add(counts + first + g, hits) : 0;
		cursor[g] = before;
		delta[g] = at - before;
	}
	barrier(CLK_LOCAL_MEM_FENCE);
	for (uint e = lid ; e < m ; e += lsize) {
		const uint x = list[e];
		stage[atomic_inc(cursor + (x >> sliceBits))] = x;
	}
	barrier(CLK_LOCAL_MEM_FENCE);
	// Each work-item copies eight slots at a time, with all local reads before the stores (refer to the copy of the
	// rows in bucket_fill_body). Slots after the end repeat the last slot.
	for (uint s = lid ; s < m ; s += 8 * lsize) {
		uint x[8];
		size_t at[8];
		for (uint k = 0 ; k < 8 ; ++k) {
			const uint t = min(s + k * lsize, m - 1), y = stage[t], g = y >> sliceBits;
			x[k] = y & mask;
			at[k] = (size_t)(first + g) * capacity + min(delta[g] + t, capacity - 1);
		}
		for (uint k = 0 ; k < 8 ; ++k) entries[at[k]] = x[k];
	}
}
// Sieves the slices of a segment, with one work-group for each slice. The work-group marks the small primes and the
// hits from the bucket of the slice in local memory. If farCapacity is not 0, it also marks the hits from the far
// bucket. Then it appends the positions without a mark (relative to the segment) to `factors`, the list of the
// candidates of the segment. It reserves the space in this list with one global atomic operation. The status of the
// segment starts at status[4*statusIndex]:
//   +0: count
//   +1: 1 `factors` overflow, 2 bucket overflow, 4 far bucket overflow
//   +2: count of the largest overflowing bucket
//   +3: count of the largest overflowing far bucket
__kernel void bucket_slice(__global const uint *smallPrimes, __global const uint *smallMagic,
    __global const uint *smallRoots, uint small, uint members,
    __global const uint *counts, __global const uint *entries, uint capacity, uint bucketBase,
    __global const uint *farCounts, __global const uint *farEntries, uint farCapacity, uint farBase,
    uint sliceBits, uint firstSlice, uint offset, uint span,
    uint queueCapacity, __global uint *factors, __global uint *status, uint statusIndex,
    __local uint *bitmap, __local uint *scan) {
	const uint lid = get_local_id(0), lsize = get_local_size(0), group = get_group_id(0);
	const uint sliceStart = (firstSlice + group) << sliceBits;
	const uint extent = min(span - sliceStart, 1u << sliceBits), words = (extent + 31) >> 5;
	__global uint *receipt = status + 4 * (size_t)statusIndex;
	for (uint w = lid ; w < words ; w += lsize) bitmap[w] = 0;
	barrier(CLK_LOCAL_MEM_FENCE);
	const uint origin = offset + sliceStart;
	for (uint i = lid ; i < small ; i += lsize) {
		const uint p = smallPrimes[i];
		uint r = origin - mul_hi(origin, smallMagic[i]) * p;
		if (r >= p) r -= p;
		// Load the roots of up to 8 members together, then mark their hits.
		for (uint j0 = 0 ; j0 < members ; j0 += 8) {
			uint first[8];
			for (uint k = 0 ; k < 8 ; ++k) first[k] = j0 + k < members ? smallRoots[(size_t)(j0 + k) * small + i] : 0;
			for (uint k = 0 ; k < 8 ; ++k) {
				if (j0 + k >= members) break;
				for (uint x = sieve_submod(first[k], r, p) ; x < extent ; x += p)
					atomic_or(bitmap + (x >> 5), 1u << (x & 31));
			}
		}
	}
	// Mark the hits from the bucket of the slice, and then from its far bucket. A count above the capacity sets flag 2
	// (far: 4) and raises receipt[2] (far: receipt[3]). The entries that fit are still marked.
	for (uint tier = 0 ; tier < (farCapacity ? 2u : 1u) ; ++tier) {
		const size_t bucket = tier ? (size_t)farBase + group : (size_t)bucketBase + group;
		const uint limit = tier ? farCapacity : capacity;
		uint hits = (tier ? farCounts : counts)[bucket];
		if (hits > limit) {
			if (!lid) {
				atomic_or(receipt + 1, 2u << tier);
				atomic_max(receipt + 2 + tier, hits);
			}
			hits = limit;
		}
		// Each work-item loads eight independent entries before it marks them, so that several loads are always in
		// progress.
		__global const uint *list = (tier ? farEntries : entries) + bucket * limit;
		uint e = lid;
		for ( ; e + 7 * lsize < hits ; e += 8 * lsize) {
			uint x[8];
			for (uint k = 0 ; k < 8 ; ++k) x[k] = list[e + k * lsize];
			for (uint k = 0 ; k < 8 ; ++k) atomic_or(bitmap + (x[k] >> 5), 1u << (x[k] & 31));
		}
		for ( ; e < hits ; e += lsize) {
			const uint x = list[e];
			atomic_or(bitmap + (x >> 5), 1u << (x & 31));
		}
	}
	barrier(CLK_LOCAL_MEM_FENCE);
	const uint per = (words + lsize - 1) / lsize, w0 = min(lid * per, words), w1 = min(w0 + per, words);
	const uint tail = extent & 31 ? (1u << (extent & 31)) - 1u : ~0u;
	uint found = 0;
	for (uint w = w0 ; w < w1 ; ++w) found += popcount(~bitmap[w] & (w + 1 == words ? tail : ~0u));
	scan[lid] = found;
	barrier(CLK_LOCAL_MEM_FENCE);
	for (uint stride = 1 ; stride < lsize ; stride <<= 1) {
		const uint add = lid >= stride ? scan[lid - stride] : 0;
		barrier(CLK_LOCAL_MEM_FENCE);
		scan[lid] += add;
		barrier(CLK_LOCAL_MEM_FENCE);
	}
	if (lid == lsize - 1) {
		const uint total = scan[lid];
		uint first = total ? atomic_add(receipt, total) : 0;
		if (total && (first > queueCapacity || total > queueCapacity - first)) {
			atomic_or(receipt + 1, 1u);
			first = UINT_MAX;
		}
		scan[lsize] = first;
	}
	barrier(CLK_LOCAL_MEM_FENCE);
	const uint first = scan[lsize];
	if (first == UINT_MAX) return;
	uint pos = first + scan[lid] - found;
	for (uint w = w0 ; w < w1 ; ++w) {
		uint m = ~bitmap[w] & (w + 1 == words ? tail : ~0u);
		while (m) {
			const uint low = m & (0u - m);
			factors[pos++] = sliceStart + w * 32 + (31 - clz(low));
			m ^= low;
		}
	}
}
