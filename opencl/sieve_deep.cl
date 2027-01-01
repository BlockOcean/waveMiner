// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

// The big-prime sieve. It processes the primes above OpenCLBigPrimeStart with a hit list, for prime tables up to 2^34.
// The source of the OpenCL program contains this file after sieve_bucket.cl.
//
// Each prime has one entry. The entry is in the bucket of 2^bits positions that contains the next hit of the prime (any
// member). For p in (2^b, 2^(b+1)), b <= 33, an entry has three words:
//   w0: the hit's offset in its bucket (bits) | its member << bits
//       | (t >> 32) << 30
//   w1: t & 0xffffffff, with t = twice the primorial's inverse mod p
//   w2: (p - 2^b - 1) / 2
// This layout requires bits <= 27. Positions are relative to the origin of the reservation, and the index of the bucket
// is their high part. Byte j of halfGaps is (offset_j - offset_{j-1}) / 2, for members <= 8 with distinct offsets.
static inline ulong deep_addmod(ulong a, ulong b, ulong p) {
	const ulong s = a + b;
	return s >= p ? s - p : s;
}
static inline ulong deep_submod(ulong a, ulong b, ulong p) { return a >= b ? a - b : a + (p - b); }
// Calculates a * b mod p for a, b < p < 2^34. It splits b into two halves of 17 bits.
static inline ulong deep_mulmod(ulong a, ulong b, ulong p) {
	return deep_addmod(((a * (b >> 17)) % p << 17) % p, a * (b & 0x1ffff) % p, p);
}
// Calculates a number mod p < 2^34, 16 bits at a time. The number has `count` words of 32 bits (little-endian).
static inline ulong deep_words_mod(__global const uint *words, uint count, ulong p) {
	ulong r = 0;
	for (int j = (int)count - 1 ; j >= 0 ; --j) {
		r = ((r << 16) | (words[j] >> 16)) % p;
		r = ((r << 16) | (words[j] & 0xffffu)) % p;
	}
	return r;
}
#define DEEP_MEMBERS 8
// Calculates the shifts d_j = (offset_j / 2) * t mod p of the members. The hit of member j is at the hit of member 0
// minus d_j.
static inline void deep_shifts(ulong t, ulong p, uint members, ulong halfGaps, ulong *d) {
	d[0] = 0;
#pragma unroll
	for (uint j = 1 ; j < DEEP_MEMBERS ; ++j) {
		ulong v = d[j - 1];
		if (j < members)
			for (uint g = (uint)(halfGaps >> (8 * j)) & 0xffu ; g ; --g) v = deep_addmod(v, t, p);
		d[j] = v;
	}
}
// Returns the distance from the hit of member k to the next hit of the prime, and the member of this next hit.
static inline ulong deep_next(ulong t, ulong p, uint k, uint members, ulong halfGaps, uint *member) {
	ulong d[DEEP_MEMBERS];
	deep_shifts(t, p, members, halfGaps, d);
	ulong dk = 0;
#pragma unroll
	for (uint j = 1 ; j < DEEP_MEMBERS ; ++j) dk = k == j ? d[j] : dk;
	ulong best = p;
	uint who = k;
#pragma unroll
	for (uint j = 0 ; j < DEEP_MEMBERS ; ++j) {
		const ulong delta = deep_submod(dk, d[j], p);
		const bool closer = j < members && j != k && delta < best;
		best = closer ? delta : best;
		who = closer ? j : who;
	}
	*member = who;
	return best;
}
// Returns the inverse of the primorial mod p (little-endian words), or 0 if p divides the primorial. It uses the
// extended Euclidean algorithm with unsigned coefficients, as bucket_inverses does, but for p < 2^34.
static inline ulong deep_inverse(ulong p, __global const uint *primorial, uint words) {
	const ulong r = deep_words_mod(primorial, words, p);
	ulong a = p, b = r, x0 = 0, x1 = 1;
	uint odd = 1;
	while (b) {
		const ulong q = a / b, rest = a - q * b, x = x0 + q * x1;
		a = b;
		b = rest;
		x0 = x1;
		x1 = x;
		odd ^= 1;
	}
	return r ? (odd ? p - x0 : x0) : 0;
}
// Writes one hit to its hit bucket. The function writes the hit to the row of the bucket in local memory, which has
// 2^rowBits entries. If the row is full, it writes the hit to a list of `spill` entries. If the list is also full, it
// stores the hit directly in the bucket with a global atomic operation. The kernel never calculates the hits again,
// because the entries have then already moved to their next buckets.
// The hit buckets are the slice buckets of the far fill, or of the near fill if there are no far buckets. They can also
// be the coarse buckets for bucket_split, which contain several slices. The counts and the entries have the same layout
// as in bucket_fill. h is relative to the big-prime bucket, and each hit bucket has 2^hitBits positions.
// Local memory (words): (3 + 2^rowBits) * hitBuckets + spill. It contains the count, the start of the reserved run and
// the spill cursor of each hit bucket, then the rows and the list.
static inline void deep_hit(uint h, uint hitBits, uint rowBits, uint spill, __local uint *tally, __local uint *rows,
    __local uint *spilled, __local uint *list, __global uint *hitCounts, __global uint *hitEntries,
    uint hitBase, uint hitCapacity) {
	const uint b = h >> hitBits, mask = (1u << hitBits) - 1u, i = atomic_inc(tally + b);
	if (i < (1u << rowBits)) {
		rows[(b << rowBits) + i] = h & mask;
		return;
	}
	const uint s = atomic_inc(spilled);
	if (s < spill) {
		list[s] = h;
		return;
	}
	atomic_dec(tally + b);
	hitEntries[(size_t)(hitBase + b) * hitCapacity + min(atomic_inc(hitCounts + hitBase + b), hitCapacity - 1)] = h & mask;
}
// Reserves the run of each hit bucket with one global atomic operation per bucket. The caller must first write all hits
// and execute a barrier. `anchor` becomes the lowest bucket with hits.
static inline void deep_rows_reserve(uint lid, uint lsize, uint hitBuckets, uint rowBits, __local uint *tally, __local uint *base,
    __local uint *cursor, __local uint *anchor, __global uint *hitCounts, uint hitBase) {
	for (uint b = lid ; b < hitBuckets ; b += lsize) {
		const uint n = tally[b], at = n ? atomic_add(hitCounts + hitBase + b, n) : 0;
		base[b] = at;
		cursor[b] = at + (1u << rowBits);
		if (n) atomic_min(anchor, b);
	}
}
// Copies the rows in the same way as bucket_fill_body, after the reservation and a barrier. Each work-item copies eight
// slots at a time, with all local reads before the stores. A slot after the last hit of its row repeats the last hit of
// the row. In an empty row, a slot repeats the first hit of the anchor. Then the function stores the hits of the spill
// list at the cursors of the runs.
static inline void deep_rows_copy(uint lid, uint lsize, uint hitBits, uint hitBuckets, uint rowBits, uint spill, uint spilled, uint anchor,
    __local const uint *tally, __local const uint *base, __local uint *cursor, __local const uint *rows,
    __local const uint *list, __global uint *hitEntries, uint hitBase, uint hitCapacity) {
	if (anchor == UINT_MAX) return;
	const uint width = 1u << rowBits, mask = (1u << hitBits) - 1u, slots = hitBuckets << rowBits, aBase = base[anchor];
	for (uint s = lid ; s < slots ; s += 8 * lsize) {
		uint x[8];
		size_t at[8];
		for (uint k = 0 ; k < 8 ; ++k) {
			const uint u = min(s + k * lsize, slots - 1), b = u >> rowBits, n = min(tally[b], width);
			const uint c = n ? b : anchor, i = n ? min(u & (width - 1), n - 1) : 0;
			x[k] = rows[(c << rowBits) + i];
			at[k] = (size_t)(hitBase + c) * hitCapacity + min((n ? base[b] : aBase) + i, hitCapacity - 1);
		}
		for (uint k = 0 ; k < 8 ; ++k) hitEntries[at[k]] = x[k];
	}
	for (uint s = lid ; s < min(spilled, spill) ; s += lsize) {
		const uint h = list[s], b = h >> hitBits;
		hitEntries[(size_t)(hitBase + b) * hitCapacity + min(atomic_inc(cursor + b), hitCapacity - 1)] = h & mask;
	}
}
// ---- The ring and the chunk pool --------------------------------------------
// The entries are in a chunk pool. Each chunk has 2^chunkBits entries, and entry i of chunk c is at c << chunkBits | i
// in e0, e1 and e2. A slot of the ring has a count and a list of chunk IDs. The list contains DEEP_NONE after the
// chunks of the slot. Entry j of the slot is in chunk list[j >> chunkBits], at offset j & mask.
// The IDs of the free chunks are a stack, freeIds[0..top). A launch removes IDs from the top of the stack. Then
// deep_ring_finish adds the chunks of the source slot to the stack.
// The state of the chunk pool has four words:
//   DEEP_TOP: the top of the stack
//   DEEP_POPS: the number of IDs that the launch removed
//   DEEP_SPILLED: the number of entries that the launch spilled
//   DEEP_ERRORS: the error flags, which the kernels never clear
#define DEEP_NONE 0xffffffffu
#define DEEP_TOP 0
#define DEEP_POPS 1
#define DEEP_SPILLED 2
#define DEEP_ERRORS 3
#define DEEP_ERROR_POOL 1u // No free chunk
#define DEEP_ERROR_SPILL 2u // The spill list is full, or the chunk of a spilled entry is missing
#define DEEP_ERROR_LIST 4u // A slot has more entries than its list can hold
// The maximum number of reads that wait for the chunk of another work-group. After these reads, the entries are
// spilled.
#define DEEP_SPIN 4096
static inline ulong deep_prime(uint w2, uint octave) { return (1ul << octave) + 1 + ((ulong)w2 << 1); }
static inline ulong deep_twice(uint w0, uint w1) { return (ulong)(w0 >> 30) << 32 | w1; }
static inline uint deep_entry0(ulong x, uint k, ulong t, uint bits) { return (uint)x | k << bits | (uint)(t >> 32) << 30; }
// Returns the place of entry j of a slot with the chunk IDs `list`. An invalid ID selects the sink chunk of the chunk
// pool.
static inline size_t deep_at(__global const uint *list, uint j, uint chunkBits, uint sink) {
	return (size_t)min(list[j >> chunkBits], sink) << chunkBits | (j & ((1u << chunkBits) - 1u));
}
// Returns the root of member 0, which is its first hit at or after `origin`, relative to `origin`. The base is
// quotient * primorial + remainder, and both numbers are little-endian words. The formula is the same as in
// bucket_prepare. inv is the inverse of the primorial.
static inline ulong deep_root(ulong p, ulong inv, __global const uint *quotient, uint quotientWords,
    __global const uint *remainder, uint remainderWords, ulong origin) {
	ulong r = deep_addmod(deep_words_mod(quotient, quotientWords, p), origin % p, p);
	r = deep_addmod(r, deep_mulmod(deep_words_mod(remainder, remainderWords, p), inv, p), p);
	return r ? p - r : 0;
}
// Returns the first hit of all members and its member. `root` is the root of member 0.
static inline ulong deep_first_hit(ulong root, ulong t, ulong p, uint members, ulong halfGaps, uint *member) {
	ulong d[DEEP_MEMBERS];
	deep_shifts(t, p, members, halfGaps, d);
	ulong first = p;
	uint who = 0;
#pragma unroll
	for (uint j = 0 ; j < DEEP_MEMBERS ; ++j) {
		const ulong x = deep_submod(root, d[j], p);
		const bool earlier = j < members && x < first;
		first = earlier ? x : first;
		who = earlier ? j : who;
	}
	*member = who;
	return first;
}
// Returns the first hit of the entry at or after `origin`, relative to `origin`, and its member. It also returns t and
// p.
static inline ulong deep_reseed(uint w0, uint w1, uint w2, uint octave, uint members, ulong halfGaps,
    __global const uint *quotient, uint quotientWords, __global const uint *remainder,
    uint remainderWords, ulong origin, ulong *twice, ulong *prime, uint *member) {
	const ulong p = deep_prime(w2, octave), t = deep_twice(w0, w1), inv = t & 1 ? (t + p) >> 1 : t >> 1;
	*twice = t;
	*prime = p;
	return deep_first_hit(deep_root(p, inv, quotient, quotientWords, remainder, remainderWords, origin), t, p, members, halfGaps, member);
}
// Obtains chunk c of a slot. The run that contains the first entry of the chunk calls this function. The function
// removes a free ID from the stack and stores it in the list of the slot.
static inline uint deep_claim(__global uint *list, uint c, uint listCap, __global const uint *freeIds, __global uint *pool, uint sink) {
	if (c >= listCap) {
		atomic_or(pool + DEEP_ERRORS, DEEP_ERROR_LIST);
		return DEEP_NONE;
	}
	const uint top = pool[DEEP_TOP], i = atomic_inc(pool + DEEP_POPS);
	const uint id = i < top ? freeIds[top - 1 - i] : DEEP_NONE;
	if (id >= sink) {
		atomic_or(pool + DEEP_ERRORS, DEEP_ERROR_POOL);
		return DEEP_NONE;
	}
	atomic_xchg(list + c, id);
	return id;
}
static inline void deep_spill(__global uint *spills, uint spillCap, __global uint *pool, uint slot, uint index, uint v0, uint v1, uint v2) {
	const uint i = atomic_inc(pool + DEEP_SPILLED);
	if (i >= spillCap) {
		atomic_or(pool + DEEP_ERRORS, DEEP_ERROR_SPILL);
		return;
	}
	__global uint *s = spills + 5 * (size_t)i;
	s[0] = slot;
	s[1] = index;
	s[2] = v0;
	s[3] = v1;
	s[4] = v2;
}
// The common code of deep_ring_step and deep_ring_seed. The work-groups divide the entries of the source slot into
// units of `per` entries (per <= the chunk size).
// - With `seeding`, each entry moves to the slot of its first hit at or after `origin`. Slot g is the slot of bucket g.
//   The function does not write the hits.
// - Without `seeding`, each entry moves to the slot of its next hit after the source bucket. The slot of the bucket
//   that is g buckets later is (dueSlot + g) % ring. deep_hit writes the hits in the source bucket that are below
//   `limit`.
// The function counts the moves per target slot in local memory. It reserves a run in each target slot with one global
// atomic operation. The run that contains the first entry of a new chunk obtains this chunk (at most two chunks per
// run). The function sorts the entries by target in local memory, and consecutive work-items copy them. Word 0 comes
// from local memory, and words 1 and 2 come from the source.
// A run can start inside the chunk of another run. It then waits until the other run stores the chunk ID, for at most
// DEEP_SPIN reads. After that (with spillTest, always), it writes these entries to the spill list, and deep_ring_finish
// stores them.
// Local memory (words): staging (deep_hit, not with `seeding`) + 5 * ring + lsize + per + per rounded up to even
// (2 ushort arrays).
__attribute__((always_inline)) static inline void
deep_ring_body(const bool seeding, __global uint *e0, __global uint *e1, __global uint *e2, uint chunkBits, uint sink,
    __global const uint *source, __global const uint *sourceCount,
    __global uint *lists, __global uint *counts, uint listCap, uint ring, uint dueSlot,
    __global const uint *freeIds, __global uint *pool, __global uint *spills, uint spillCap, uint spillTest,
    uint per, uint octave, uint bits, uint members, ulong halfGaps,
    uint limit, uint hitBits, uint hitBase, uint hitBuckets, uint hitCapacity,
    __global uint *hitCounts, __global uint *hitEntries, uint rowBits, uint spill,
    __global const uint *quotient, uint quotientWords, __global const uint *remainder, uint remainderWords, ulong origin,
    __local uint *stage, __local uint *counters) {
	const uint lid = get_local_id(0), lsize = get_local_size(0), mask = (1u << chunkBits) - 1u;
	const uint total = *sourceCount, staging = seeding ? 0 : hitBuckets;
	const ulong span = 1ul << bits;
	__local uint *tally = stage, *base = tally + staging, *cursor = base + staging, *rows = cursor + staging;
	__local uint *list = rows + (seeding ? 0 : hitBuckets << rowBits), *moveTally = list + (seeding ? 0 : spill);
	__local uint *moveStart = moveTally + ring, *moveBase = moveStart + ring, *chunkA = moveBase + ring, *chunkB = chunkA + ring;
	__local uint *scan = chunkB + ring, *moved = scan + lsize;
	__local ushort *target = (__local ushort *)(moved + per), *order = target + ((per + 1) & ~1u);
	// The counters of the kernel are the hits after the ends of their rows, the lowest bucket with hits, and the moves.
	__local uint *spilled = counters, *anchor = counters + 1, *staged = counters + 2;
	for (uint first = get_group_id(0) * per ; first < total ; first += get_num_groups(0) * per) {
		const uint mine = min(per, total - first);
		for (uint b = lid ; b < staging ; b += lsize) tally[b] = 0;
		for (uint g = lid ; g < ring ; g += lsize) moveTally[g] = 0;
		if (!lid) {
			*spilled = 0;
			*anchor = UINT_MAX;
		}
		barrier(CLK_LOCAL_MEM_FENCE);
		if (seeding) {
			for (uint e = lid ; e < mine ; e += lsize) {
				const size_t at = deep_at(source, first + e, chunkBits, sink);
				ulong t, p;
				uint who;
				const ulong x = deep_reseed(e0[at], e1[at], e2[at], octave, members, halfGaps, quotient, quotientWords,
				    remainder, remainderWords, origin, &t, &p, &who);
				const uint g = (uint)(x >> bits);
				atomic_inc(moveTally + g);
				moved[e] = deep_entry0(x & (span - 1), who, t, bits);
				target[e] = (ushort)g;
			}
		} else {
			// Each work-item processes one hit per iteration. It loads its next entry one entry in advance.
			uint e = lid, w0 = 0, w1 = 0, w2 = 0;
			if (e < mine) {
				const size_t at = deep_at(source, first + e, chunkBits, sink);
				w0 = e0[at];
				w1 = e1[at];
				w2 = e2[at];
			}
			ulong t = 0, p = 0, x = 0;
			uint k = 0;
			bool fresh = true;
			while (e < mine) {
				if (fresh) {
					t = deep_twice(w0, w1);
					p = deep_prime(w2, octave);
					x = w0 & (uint)(span - 1);
					k = (w0 >> bits) & 7u;
					const uint ahead = e + lsize;
					if (ahead < mine) {
						const size_t at = deep_at(source, first + ahead, chunkBits, sink);
						w0 = e0[at];
						w1 = e1[at];
						w2 = e2[at];
					}
					fresh = false;
				}
				if (x < limit) deep_hit((uint)x, hitBits, rowBits, spill, tally, rows, spilled, list, hitCounts, hitEntries, hitBase, hitCapacity);
				uint member;
				const ulong gap = deep_next(t, p, k, members, halfGaps, &member);
				x += gap ? gap : p; // The gap is 0 only for an invalid entry, and p prevents an endless loop
				k = member;
				if (x >= span) {
					const uint g = (uint)(x >> bits);
					atomic_inc(moveTally + g);
					moved[e] = deep_entry0(x & (span - 1), k, t, bits);
					target[e] = (ushort)g;
					e += lsize;
					fresh = true;
				}
			}
		}
		barrier(CLK_LOCAL_MEM_FENCE);
		if (!seeding) deep_rows_reserve(lid, lsize, hitBuckets, rowBits, tally, base, cursor, anchor, hitCounts, hitBase);
		// Each work-item processes a range of target slots. It calculates the prefix sums of the counts, which are the
		// first sorted slots. It reserves the runs and obtains their new chunks. Then the counts become the sort
		// cursors.
		const uint chunk = (ring + lsize - 1) / lsize, g0 = min(lid * chunk, ring), g1 = min(g0 + chunk, ring);
		uint sum = 0;
		for (uint g = g0 ; g < g1 ; ++g) sum += moveTally[g];
		scan[lid] = sum;
		barrier(CLK_LOCAL_MEM_FENCE);
		for (uint stride = 1 ; stride < lsize ; stride <<= 1) {
			const uint add = lid >= stride ? scan[lid - stride] : 0;
			barrier(CLK_LOCAL_MEM_FENCE);
			scan[lid] += add;
			barrier(CLK_LOCAL_MEM_FENCE);
		}
		uint before = scan[lid] - sum;
		for (uint g = g0 ; g < g1 ; ++g) {
			const uint n = moveTally[g];
			uint at = 0, a = DEEP_NONE, b = DEEP_NONE;
			if (n) {
				const uint slot = seeding ? g : (dueSlot + g < ring ? dueSlot + g : dueSlot + g - ring);
				__global uint *slotList = lists + (size_t)slot * listCap;
				at = atomic_add(counts + slot, n);
				const uint c0 = at >> chunkBits, c1 = (at + n - 1) >> chunkBits;
				if (!(at & mask)) a = deep_claim(slotList, c0, listCap, freeIds, pool, sink);
				if (c1 != c0) b = deep_claim(slotList, c1, listCap, freeIds, pool, sink);
			}
			moveStart[g] = before;
			before += n;
			moveBase[g] = at;
			chunkA[g] = a;
			chunkB[g] = b;
			moveTally[g] = 0;
		}
		if (lid == lsize - 1) *staged = scan[lid];
		barrier(CLK_LOCAL_MEM_FENCE);
		for (uint e = lid ; e < mine ; e += lsize) {
			const uint g = target[e];
			order[moveStart[g] + atomic_inc(moveTally + g)] = (ushort)e;
		}
		if (!seeding)
			deep_rows_copy(lid, lsize, hitBits, hitBuckets, rowBits, spill, *spilled, *anchor, tally, base, cursor, rows, list,
			    hitEntries, hitBase, hitCapacity);
		barrier(CLK_LOCAL_MEM_FENCE);
		// A run that starts inside a chunk uses the chunk of an earlier run or of an earlier launch. The ID of this
		// chunk is available at this time, unless the work-group of the earlier run is delayed.
		for (uint g = g0 ; g < g1 ; ++g) {
			const uint at = moveBase[g];
			if (!moveTally[g] || !(at & mask) || (at >> chunkBits) >= listCap) continue;
			const uint slot = seeding ? g : (dueSlot + g < ring ? dueSlot + g : dueSlot + g - ring);
			__global uint *entry = lists + (size_t)slot * listCap + (at >> chunkBits);
			uint id = DEEP_NONE;
			for (uint spin = 0 ; !spillTest && spin < DEEP_SPIN && (id = atomic_or(entry, 0)) == DEEP_NONE ; ++spin) {}
			chunkA[g] = id;
		}
		barrier(CLK_LOCAL_MEM_FENCE);
		// Copy the moved entries, sorted by target. Each work-item copies eight entries at a time, with all loads
		// before the stores. Slots after the end repeat the last slot. Entries without a chunk are stored in the sink
		// chunk of the chunk pool and then in the spill list.
		const uint moves = *staged;
		for (uint s = lid ; s < moves ; s += 8 * lsize) {
			uint v0[8], v1[8], v2[8], to[8], index[8], slots[8];
			size_t from[8];
			for (uint k = 0 ; k < 8 ; ++k) {
				const uint u = min(s + k * lsize, moves - 1), e = order[u], g = target[e];
				slots[k] = seeding ? g : (dueSlot + g < ring ? dueSlot + g : dueSlot + g - ring);
				index[k] = moveBase[g] + u - moveStart[g];
				to[k] = (index[k] >> chunkBits) == (moveBase[g] >> chunkBits) ? chunkA[g] : chunkB[g];
				v0[k] = moved[e];
				from[k] = deep_at(source, first + e, chunkBits, sink);
			}
			for (uint k = 0 ; k < 8 ; ++k) {
				v1[k] = e1[from[k]];
				v2[k] = e2[from[k]];
			}
			for (uint k = 0 ; k < 8 ; ++k) {
				const size_t at = (size_t)min(to[k], sink) << chunkBits | (index[k] & mask);
				e0[at] = v0[k];
				e1[at] = v1[k];
				e2[at] = v2[k];
			}
			for (uint k = 0 ; k < 8 ; ++k)
				if (to[k] == DEEP_NONE && s + k * lsize < moves) deep_spill(spills, spillCap, pool, slots[k], index[k], v0[k], v1[k], v2[k]);
		}
		barrier(CLK_LOCAL_MEM_FENCE);
	}
}
// Processes the big-prime bucket whose entries are in slot dueSlot of the ring. The kernel writes the hits below
// `limit` to the `hitBuckets` buckets of 2^hitBits positions from index hitBase. These are slice buckets, or coarse
// buckets for bucket_split. It moves the entries to the slots of their next buckets. The number of work-groups can have
// any value.
__kernel void deep_ring_step(__global uint *e0, __global uint *e1, __global uint *e2, uint chunkBits, uint sink,
    __global uint *lists, ulong listBase, __global uint *counts, uint countBase, uint listCap, uint ring, uint dueSlot,
    __global const uint *freeIds, __global uint *pool, __global uint *spills, uint spillCap, uint spillTest,
    uint per, uint octave, uint bits, uint members, ulong halfGaps,
    uint limit, uint hitBits, uint hitBase, uint hitBuckets, uint hitCapacity,
    __global uint *hitCounts, __global uint *hitEntries, uint rowBits, uint spill,
    __local uint *stage) {
	__local uint counters[3];
	deep_ring_body(false, e0, e1, e2, chunkBits, sink, lists + listBase + (size_t)dueSlot * listCap, counts + countBase + dueSlot,
	    lists + listBase, counts + countBase, listCap, ring, dueSlot, freeIds, pool, spills, spillCap, spillTest,
	    per, octave, bits, members, halfGaps, limit, hitBits, hitBase, hitBuckets, hitCapacity, hitCounts, hitEntries,
	    rowBits, spill, 0, 0, 0, 0, 0, stage, counters);
}
// Moves the entries of a slot of the other generation (`source`, `sourceCount`) to the slots of their first hits at or
// after `origin`. The buckets have 2^bits positions. The number of work-groups can have any value.
__kernel void deep_ring_seed(__global uint *e0, __global uint *e1, __global uint *e2, uint chunkBits, uint sink,
    __global const uint *source, ulong sourceBase, __global const uint *sourceCount, uint sourceCountBase,
    __global uint *lists, ulong listBase, __global uint *counts, uint countBase, uint listCap, uint ring,
    __global const uint *freeIds, __global uint *pool, __global uint *spills, uint spillCap, uint spillTest,
    uint per, uint octave, uint bits, uint members, ulong halfGaps,
    __global const uint *quotient, uint quotientWords, __global const uint *remainder, uint remainderWords, ulong origin,
    __local uint *stage) {
	__local uint counters[3];
	deep_ring_body(true, e0, e1, e2, chunkBits, sink, source + sourceBase, sourceCount + sourceCountBase,
	    lists + listBase, counts + countBase, listCap, ring, 0, freeIds, pool, spills, spillCap, spillTest,
	    per, octave, bits, members, halfGaps, 0, 0, 0, 0, 0, 0, 0, 0, 0,
	    quotient, quotientWords, remainder, remainderWords, origin, stage, counters);
}
// Completes a step or seed launch, with one work-group. The kernel stores the spilled entries in their slots. The lists
// of these slots start at listBase, which is the destination of the launch. Then it releases the chunks of the source
// slot and empties this slot.
__kernel void deep_ring_finish(__global uint *e0, __global uint *e1, __global uint *e2, uint chunkBits,
    __global const uint *lists, ulong listBase, uint listCap, __global const uint *spills, uint spillCap,
    __global uint *freeIds, __global uint *pool,
    __global uint *source, ulong sourceBase, __global uint *sourceCount, uint sourceCountBase) {
	const uint lid = get_local_id(0), lsize = get_local_size(0), mask = (1u << chunkBits) - 1u;
	const uint spilled = min(pool[DEEP_SPILLED], spillCap);
	for (uint i = lid ; i < spilled ; i += lsize) {
		__global const uint *s = spills + 5 * (size_t)i;
		const uint index = s[1];
		const uint id = (index >> chunkBits) < listCap ? lists[listBase + (size_t)s[0] * listCap + (index >> chunkBits)] : DEEP_NONE;
		if (id == DEEP_NONE) {
			atomic_or(pool + DEEP_ERRORS, DEEP_ERROR_SPILL);
			continue;
		}
		const size_t at = (size_t)id << chunkBits | (index & mask);
		e0[at] = s[2];
		e1[at] = s[3];
		e2[at] = s[4];
	}
	__global uint *chunks = source + sourceBase, *count = sourceCount + sourceCountBase;
	const uint top = pool[DEEP_TOP], from = top - min(pool[DEEP_POPS], top), n = (*count + mask) >> chunkBits;
	for (uint i = lid ; i < n ; i += lsize) {
		freeIds[from + i] = chunks[i];
		chunks[i] = DEEP_NONE;
	}
	barrier(CLK_GLOBAL_MEM_FENCE);
	if (!lid) {
		pool[DEEP_TOP] = from + n;
		pool[DEEP_POPS] = 0;
		pool[DEEP_SPILLED] = 0;
		*count = 0;
	}
}
// Calculates the hits of the `count` entries of one slot, for the positions from `origin` that are below `limit`
// (relative to `origin`). It stores each hit with a global atomic operation in the buckets of 2^hitBits positions from
// hitBase. The miner uses this kernel for a pass whose big-prime buckets the ring has already processed. This occurs
// when the miner processes a segment again or fills buckets again. The kernel does not use the hits in the entries, and
// the entries stay in place.
__kernel void deep_ring_recompute(__global const uint *e0, __global const uint *e1, __global const uint *e2, uint chunkBits, uint sink,
    __global const uint *lists, ulong listBase, uint count, uint octave, uint members, ulong halfGaps,
    __global const uint *quotient, uint quotientWords, __global const uint *remainder, uint remainderWords, ulong origin,
    uint limit, uint hitBits, uint hitBase, uint hitCapacity, __global uint *hitCounts, __global uint *hitEntries) {
	const uint j = get_global_id(0);
	if (j >= count) return;
	const size_t at = deep_at(lists + listBase, j, chunkBits, sink);
	ulong t, p;
	uint k;
	ulong x = deep_reseed(e0[at], e1[at], e2[at], octave, members, halfGaps, quotient, quotientWords, remainder, remainderWords, origin, &t, &p, &k);
	const uint mask = (1u << hitBits) - 1u;
	while (x < limit) {
		const uint b = hitBase + (uint)(x >> hitBits);
		hitEntries[(size_t)b * hitCapacity + min(atomic_inc(hitCounts + b), hitCapacity - 1)] = (uint)x & mask;
		uint next;
		const ulong gap = deep_next(t, p, k, members, halfGaps, &next);
		x += gap ? gap : p; // The gap is 0 only for an invalid entry, and p prevents an endless loop
		k = next;
	}
}
// Calculates t of the `count` entries of one slot for a new primorial (little-endian words).
__kernel void deep_ring_retune(__global uint *e0, __global uint *e1, __global const uint *e2, uint chunkBits, uint sink,
    __global const uint *lists, ulong listBase, uint count, uint octave, __global const uint *primorial, uint words) {
	const uint j = get_global_id(0);
	if (j >= count) return;
	const size_t at = deep_at(lists + listBase, j, chunkBits, sink);
	const ulong p = deep_prime(e2[at], octave), inv = deep_inverse(p, primorial, words), t = deep_addmod(inv, inv, p);
	e1[at] = (uint)t;
	e0[at] = (e0[at] & 0x3fffffffu) | (uint)(t >> 32) << 30;
}
