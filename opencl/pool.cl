// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

// Candidates that continue to the next member never leave the GPU. The miner reads only a summary for each source,
// which is the batch of first tests that contained the candidate. A summary has counters and one audit sample. It does
// not contain the factors or the numbers of the candidates that continue.
typedef struct {
	ulong factor, source;
	uint identity, length;
} PoolRecord;
static inline uint pool_source(__global const ulong *sources, uint count, ulong source) {
	uint lo = 0, hi = count;
	while (lo < hi) {
		uint mid = lo + (hi - lo) / 2;
		if (sources[mid] < source)
			lo = mid + 1;
		else
			hi = mid;
	}
	return lo < count && sources[lo] == source ? lo : count;
}
__kernel void pool_initial(__global const uint *factors, uint begin, ulong origin, __global PoolRecord *records,
    uint pending, uint count, ulong source) {
	size_t id = get_global_id(0);
	if (id >= count)
		return;
	PoolRecord r = {origin + factors[begin + id], source, pending + (uint)id, 0};
	records[pending + id] = r;
}
__kernel void pool_capture(__global const PoolRecord *records, __global ulong *factors, uint count) {
	size_t id = get_global_id(0);
	if (id < count)
		factors[id] = records[id].factor;
}
__kernel void pool_copy(__global const PoolRecord *from, uint begin, __global PoolRecord *to, uint pending,
    uint count) {
	size_t id = get_global_id(0);
	if (id < count)
		to[pending + id] = from[begin + id];
}
__kernel void pool_summary_init(__global uint *summary, uint sourceCount, uint stride) {
	size_t id = get_global_id(0);
	if (id < sourceCount)
		summary[id * stride + 3] = ~0u;
}
__kernel void pool_construct(__global const uint *base, __global const uint *primorial,
    __global const PoolRecord *records, ulong offset, __global uint *numbers,
    __global uint *ones, __global uint *state, __global uint *alive, uint count,
    __global uint *status) {
	size_t id = get_global_id(0);
	if (id >= count)
		return;
	alive[id] = 1;
	construct_factor(base, primorial, records[id].factor, offset, id, numbers, ones, state, count, status);
}
__kernel void pool_evaluate(__global const uint *state, __global const uint *ones,
    __global const PoolRecord *records, __global PoolRecord *next,
    __global PoolRecord *results, uint count, uint member, uint members, uint mandatory,
    uint minimum, uint target, __global const ulong *sources, uint sourceCount,
    __global uint *summary, __global uint *status) {
	size_t lane = get_global_id(0);
	if (lane >= count)
		return;
	PoolRecord r = records[lane];
	uint src = pool_source(sources, sourceCount, r.source);
	if (src == sourceCount) {
		atomic_or(status + 3, 4u);
		return;
	}
	__global uint *row = summary + (size_t)src * (members + 4);
	atomic_inc(row);
	int pass = 1;
	for (int j = 0 ; j < LIMBS ; ++j)
		if (state[(size_t)j * count + lane] != ones[(size_t)j * count + lane])
			pass = 0;
	int keep = 1;
	if (pass) {
		++r.length;
		atomic_inc(row + 3 + r.length);
	} else {
		atomic_min(row + 3, r.identity);
		if (!member || mandatory || (int)r.length + (int)target - 1 - (int)member < (int)minimum)
			keep = 0;
	}
	if (keep && member + 1 < members) {
		next[atomic_inc(status)] = r;
		atomic_inc(row + 1);
	} else {
		atomic_inc(row + 2);
		if (r.length >= minimum)
			results[atomic_inc(status + 1)] = r;
	}
}
__kernel void pool_audit(__global const PoolRecord *records, uint count, uint members,
    __global const ulong *sources, uint sourceCount, __global const uint *summary,
    __global ulong *factors) {
	size_t lane = get_global_id(0);
	if (lane >= count)
		return;
	PoolRecord r = records[lane];
	uint src = pool_source(sources, sourceCount, r.source);
	if (src < sourceCount && r.identity == summary[(size_t)src * (members + 4) + 3])
		factors[src] = r.factor;
}
