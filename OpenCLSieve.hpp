// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

#pragma once
#include "OpenCLDevice.hpp"

namespace OpenCL {
// Produces the segments of the Bucket sieve on a separate queue, up to a complete ring of segments ahead of the
// consumer. For each round of slices, one fill pass over the bucket primes stores each hit in the bucket of its slice.
// Then one bucket_slice launch for each segment marks the small primes and the bucket hits in local memory. It appends
// the remaining positions to the factor buffer of the segment. The primes above the far cut of the plan can have a
// separate fill pass, which runs only once for several rounds. It stores the hits in far buckets, which the slices also
// read. The kernels use positions relative to the origin of an epoch. These positions are less than 2^31, so that
// rounds and hits need no 64-bit division. The big-prime sieve (Impl::DeepTable) adds the hits of its primes to the
// buckets of the far pass. If there is no far pass, it uses the buckets of the round.
struct Device::Impl::BucketSieve {
	struct Slot {
		std::string name;
		cl_mem factors = nullptr;
		cl_uint capacity = 0;
		// Count, overflow flags (1 factors, 2 buckets, 4 far buckets), largest overflowing bucket, largest overflowing
		// far bucket
		std::array<cl_uint, 4> status{};
		cl_uint deepErrors = 0; // The error flags of the big-prime sieve after the segment
		bool settled = false; // The status is verified, and an overflow is corrected
		cl_event read = nullptr, release = nullptr;
	};
	// The ring of segments. If the sieve of the next reservation starts during this reservation (next), it uses the
	// same ring. Segment s of a sieve is segment first + s of the ring. `released` counts the segments of the ring that
	// the consumer released with a fence. The sieve queue reads the status (16 bytes) and the error flags of each slot
	// into its mapped host buffer. Each slot uses statusStride bytes. The CPU copies them into the slot after this read
	// is complete.
	struct Ring {
		std::vector<Slot> slots;
		unsigned char *mapped = nullptr;
		uint64_t released = 0;
	};
	static constexpr uint64_t fillPrimesPerItem = 4; // BUCKET_FILL_PRIMES in sieve_bucket.cl
	Impl &d;
	Impl &q;
	unsigned limbs;
	std::vector<uint64_t> offsetValues;
	cl_mem offsets = nullptr;
	cl_uint members;
	// base = quotient * primorial + remainder, with a remainder of 64 bits. This is possible because the bases of the
	// miner are a multiple of the primorial plus a 64-bit offset. The kernels that calculate the roots therefore reduce
	// only the short quotient and the remainder.
	mpz_class baseValue, primorialValue, quotient;
	uint64_t remainder = 0;
	cl_mem quotientWords = nullptr;
	cl_uint quotientCount = 0;
	uint64_t origin, total;
	// The profile of the run. A sieve that starts during the previous run uses `own` until its run calls adopt().
	Profile own, *profile;
	std::function<bool()> cancelled;
	std::function<void()> service;
	BucketPlan plan;
	uint32_t sliceBits = 0;
	const char *fillKernel = "bucket_fill";
	uint64_t segmentSpan = 0, sliceSpan = 0, slicesPerSegment = 0, segments = 0, slices = 0;
	uint64_t roundSlices = 0, epochSlices = 0, fillBuckets = 0;
	cl_uint queueCapacity = 0, bucketCapacity = 0;
	size_t sliceLocal = 0, fillLocal = 0;
	cl_mem smallPrimes = nullptr, smallMagic = nullptr, smallRoots = nullptr;
	cl_mem counts = nullptr, entries = nullptr, status = nullptr;
	// The far tier contains the primes from plan.farIndex on. One far fill stores their hits for farRounds rounds,
	// which have farSlices slices. The far buckets contain the hits of far round farRound. If farRounds is 0, there is
	// no far tier. A work-group of the far fill processes up to farBatches batches of primes. It collects up to
	// farStage hits in rows in local memory. If farStage is 0, it processes each prime twice and stores the hits
	// directly.
	uint64_t primeCount = 0, farRounds = 0, farSlices = 0, farFillBuckets = 0, farRound = UINT64_MAX;
	cl_uint farCapacity = 0, farBatches = 1, farStage = 0;
	cl_mem farCounts = nullptr, farEntries = nullptr;
	// Split fills. The near (far) fill stores the hits in coarse buckets of 2^nearSplitBits (2^farSplitBits) slices.
	// Their capacity is the capacity of a slice bucket multiplied by the number of slices. bucket_split then sorts the
	// hits into the slice buckets. If the number of bits is 0, the fill stores the hits directly in the slice buckets.
	// Both tiers use the same coarse arrays.
	uint32_t nearSplitBits = 0, farSplitBits = 0;
	cl_uint splitChunk = 0;
	// The dead-word map marks the words of 32 positions in which smaller primes already eliminated all positions. The
	// map comes from the caller (PipelineOptions::sieveDeadMap), or the GPU builds it for each pass (sieveDeadWords,
	// deadBuilt). deadOrigin is the position of its first word in the reservation. deadNear and deadFar specify if the
	// near and far fills drop their hits on dead words.
	cl_mem deadMap = nullptr;
	uint64_t deadOrigin = 0;
	size_t deadLocal = 0;
	bool deadNear = false, deadFar = false, deadBuilt = false;
	size_t splitLocal = 0;
	cl_mem coarseCounts = nullptr, coarseEntries = nullptr;
	// The big-prime sieve. Each octave has a ring of buckets of 2^deepBits positions, which start at the origin of the
	// reservation. setup() assigns all entries to these buckets again. deep_ring_step then processes the buckets in
	// order from deepNext, and stores the hits in hit buckets of 2^deepHitBits positions. The hit buckets belong to the
	// far pass, or to the round if there is no far tier. With a split fill, they are the coarse buckets if each deep
	// bucket contains complete coarse buckets (deepCoarse), and the step runs before bucket_split. In all other cases,
	// they are the slice buckets, and the step runs after the fill and the split.
	// If the rings are already past a pass, for example when a segment is sieved again, deep_ring_recompute calculates
	// the hits of this pass. The kernels use the different offsets of the pattern (deepMembers, halfGaps).
	struct DeepOctave {
		cl_uint per = 0, rowBits = 0, spill = 0, seedPer = 0;
		size_t groups = 0, localBytes = 0, seedBytes = 0;
	};
	bool deep = false, deepFar = false, deepCoarse = false;
	uint32_t deepBits = 0, deepHitBits = 0;
	cl_uint deepMembers = 0, deepHitBuckets = 0, deepStage = 0;
	cl_ulong halfGaps = 0;
	uint64_t deepNext = 0;
	size_t deepLocal = 0, seedLocal = 0, finishLocal = 0;
	std::vector<DeepOctave> deepOctaves;
	cl_mem deepQuotient = nullptr, deepRemainder = nullptr;
	cl_uint deepQuotientCount = 0, deepRemainderCount = 0;
	static constexpr size_t statusStride = 32;
	std::shared_ptr<Ring> ring;
	uint64_t first = 0;
	uint64_t produced = 0, delivered = 0, epoch = UINT64_MAX;
	bool invalid = false, finished = false;
	// The sieve of the next reservation (Impl::nextSieve), which uses the ring of this sieve after the handover. If
	// this run ends normally, `kept` is true and that sieve remains for the next run.
	BucketSieve *successor = nullptr;
	bool kept = false;

	Slot &slotOf(uint64_t s) { return ring->slots[indexOf(s)]; }
	size_t indexOf(uint64_t s) const { return size_t((first + s) % ring->slots.size()); }
	static Impl &queueOf(Impl &owner) {
		if (!owner.sieveQueue) throw std::logic_error("The queue of the sieve does not exist");
		return *owner.sieveQueue;
	}
	void release(cl_event &event) noexcept {
		if (event) {
			d.api.clReleaseEvent(event);
			event = nullptr;
		}
	}
	// Returns the expected fraction of positions that remain after the sieve. This is the product of (1 - m/p) over the
	// primes of the sieve. The number m counts the different residues of the pattern mod p. The product is exact up to
	// the density cut of the plan. For larger primes, the function uses a series of 4 terms, where m is the number of
	// different offsets.
	double candidateDensity() const {
		auto values = offsetValues;
		double logDensity = 0;
		std::vector<uint64_t> residues;
		for (const auto p : plan.densityPrimes) {
			residues.clear();
			for (const auto v : values) residues.push_back(v % p);
			std::sort(residues.begin(), residues.end());
			const auto m = std::unique(residues.begin(), residues.end()) - residues.begin();
			if (uint64_t(m) >= p) return 0;
			logDensity += std::log1p(-double(m) / p);
		}
		std::sort(values.begin(), values.end());
		const double m = double(std::unique(values.begin(), values.end()) - values.begin());
		double power = m;
		for (size_t k = 0 ; k < plan.inversePowers.size() ; ++k, power *= m) logDensity -= power * plan.inversePowers[k] / double(k + 1);
		return std::exp(logDensity);
	}
	// If `previous` is set, this is the sieve of the reservation after that of `previous`. It starts when `previous` is
	// completely sieved (handOver), and it uses the same queue and ring. Then p is nullptr, and the sieve uses its own
	// profile until its run adopts it.
	BucketSieve(Impl &owner, unsigned width, const std::vector<uint64_t> &offsetList, uint64_t factorCount,
	    const mpz_class &base, const mpz_class &primorial, Profile *p, std::function<bool()> cancel,
	    std::function<void()> progress, BucketSieve *previous = nullptr) :
	    d(owner), q(queueOf(owner)), limbs(width), offsetValues(offsetList), members(cl_uint(offsetList.size())),
	    baseValue(base), primorialValue(primorial), origin(owner.pipeline.factorOrigin), total(factorCount),
	    profile(p ? p : &own), cancelled(std::move(cancel)), service(std::move(progress)), plan(owner.bucketPlan) {
		mpz_class rest;
		mpz_fdiv_qr(quotient.get_mpz_t(), rest.get_mpz_t(), base.get_mpz_t(), primorial.get_mpz_t());
		if (mpz_sizeinbase(rest.get_mpz_t(), 2) > 64)
			throw std::invalid_argument("The base of the sieve must be a multiple of the primorial plus a number less than 2^64");
		mpz_export(&remainder, nullptr, -1, 8, 0, 0, rest.get_mpz_t());
		try {
			setup(previous);
		} catch (...) {
			discard();
			throw;
		}
	}
	// Returns true if this sieve belongs to the specified reservation and is not canceled.
	bool continues(const mpz_class &base, const mpz_class &primorial, uint64_t factorCount, const std::vector<uint64_t> &offsetList, unsigned width) {
		return !invalid && base == baseValue && primorial == primorialValue && factorCount == total && offsetList == offsetValues && width == limbs && !cancelled();
	}
	// Sets the profile, the cancellation and the service function of the run that uses this sieve.
	void adopt(Profile &p, std::function<bool()> cancel, std::function<void()> progress) {
		profile = &p;
		cancelled = std::move(cancel);
		service = std::move(progress);
	}
	void setup(BucketSieve *previous) {
		const auto &o = d.pipeline;
		sliceBits = std::min(plan.sliceBits, o.segmentBits);
		segmentSpan = uint64_t(1) << o.segmentBits;
		sliceSpan = uint64_t(1) << sliceBits;
		slicesPerSegment = segmentSpan / sliceSpan;
		segments = total / segmentSpan + (total % segmentSpan != 0);
		slices = total / sliceSpan + (total % sliceSpan != 0);
		// 0 selects a small queue. After an overflow, the segment is sieved again with a capacity of segmentSpan, which
		// is always sufficient.
		queueCapacity = cl_uint(o.queueCapacity ? std::min<uint64_t>(o.queueCapacity, segmentSpan)
		                                        : std::min<uint64_t>(segmentSpan, std::max<uint64_t>(65536, segmentSpan / 64)));
		for (const auto &tile : d.tiles) primeCount += tile.count;
		// The capacity of a slice bucket. The floor part of the number of hits is exact. The fractional part is a sum
		// of Bernoulli trials. Its variance is less than its mean, but the hits of the members are correlated.
		auto capacityFor = [&](double floorHits, double fractionHits) {
			if (o.sieveBucketCapacity) return o.sieveBucketCapacity;
			floorHits = std::max(0.0, floorHits);
			fractionHits = std::max(0.0, fractionHits); // Near sums are differences and can be less than 0
			const double mean = members * (floorHits + fractionHits), spread = 12.0 * members * std::sqrt(fractionHits);
			return checkedUint(uint64_t(std::ceil(mean + spread)) + 256, "bucket capacity");
		};
		// An epoch has at most 2^31 positions. It contains complete segments and complete rounds, or complete far
		// rounds if there is a far tier.
		uint64_t epochSegments = (uint64_t(1) << 31) / segmentSpan;
		if (o.sieveEpochSegments) epochSegments = std::min(epochSegments, o.sieveEpochSegments);
		uint64_t window = std::min(o.sieveWindowSegments, epochSegments);
		const uint64_t budget = std::min(d.description.maxAllocation, d.description.globalMemory / 4);
		// The far tier uses the requested number of rounds, but not more than the epoch, the reservation and the memory
		// budget permit. The default is 4 rounds, which is the best value on an RX 5700 XT with a prime table to 2^31.
		// The far buckets also receive the hits of the big-prime sieve. If there is no far tier, the near buckets
		// receive them.
		const double deepHits = d.deep.active ? plan.deepHits : 0;
		if (plan.farIndex < primeCount && o.sieveFarRounds != 1) {
			const uint64_t windowSlices = window * slicesPerSegment, rounds = slices / windowSlices + (slices % windowSlices != 0);
			farCapacity = capacityFor(plan.farFloorHits, plan.farFractionHits + deepHits);
			farRounds = std::min<uint64_t>({o.sieveFarRounds ? o.sieveFarRounds : 4, epochSegments / window, rounds});
			while (farRounds > 1 && double(farRounds * window * slicesPerSegment) * farCapacity * 4 > double(budget)) farRounds /= 2;
			if (farRounds < 2) farRounds = 0;
		}
		for (;;) {
			bucketCapacity = farRounds ? capacityFor(plan.floorHits - plan.farFloorHits, plan.fractionHits - plan.farFractionHits)
			                           : capacityFor(plan.floorHits, plan.fractionHits + deepHits);
			const uint64_t affordable = std::max<uint64_t>(1, budget / (uint64_t(bucketCapacity) * 4));
			if (window * slicesPerSegment <= affordable)
				roundSlices = window * slicesPerSegment;
			else if (slicesPerSegment <= affordable) {
				window = affordable / slicesPerSegment;
				roundSlices = window * slicesPerSegment;
			} else {
				window = 1;
				for (roundSlices = 1 ; roundSlices * 2 <= affordable ; roundSlices *= 2) {}
			}
			// If a round is shorter than a segment, there is no far tier, and each round processes all bucket primes.
			if (roundSlices >= slicesPerSegment || !farRounds) break;
			farRounds = 0;
		}
		epochSegments -= epochSegments % (window * std::max<uint64_t>(farRounds, 1));
		epochSlices = epochSegments * slicesPerSegment;
		farSlices = farRounds * roundSlices;
		// A coarse bucket has at most as many slices as a fill pass. The value 0 (automatic) disables the split.
		auto bitsFor = [](uint32_t requested, uint64_t passSlices) {
			uint32_t bits = 0;
			while ((uint64_t(2) << bits) <= std::min<uint64_t>(requested ? requested : 1, passSlices)) ++bits;
			return bits;
		};
		nearSplitBits = bitsFor(o.sieveNearSplit, roundSlices);
		farSplitBits = farRounds ? bitsFor(o.sieveFarSplit, farSlices) : 0;
		farBatches = o.sieveFarBatches ? o.sieveFarBatches : 8;
		const uint64_t sliceBytes = uint64_t(bucketCapacity) * 4;
		// The consumer uses the segments in bursts, because each arithmetic slot collects a complete batch. If the ring
		// is too small, the CPU waits for the sieve while the sieve queue is idle. The ring therefore has space for the
		// batches of all slots with a margin of 50%, plus one round and two segments. The maximum is 256 segments or
		// 256 MiB, but the ring always has space for three rounds.
		const uint64_t roundSegments = std::max<uint64_t>(1, roundSlices / slicesPerSegment);
		const uint64_t slotBytes = uint64_t(queueCapacity) * 4;
		const double perSegment = std::max(1.0, double(segmentSpan) * candidateDensity());
		const uint64_t slots = o.pipelineDepth;
		const double burst = std::ceil(1.5 * double(slots) * double(o.batchSize) / perSegment);
		const uint64_t limit = std::max<uint64_t>(3 * roundSegments, std::min<uint64_t>(256, (uint64_t(256) << 20) / slotBytes));
		const size_t ringSegments = checkedSize(std::clamp<uint64_t>(roundSegments + 2 + uint64_t(std::min(burst, 1e9)), 3 * roundSegments, limit), "bucket ring");
		if (previous) {
			if (previous->ring->slots.size() != ringSegments) throw std::logic_error("The sieve of the next reservation needs a different segment ring");
			ring = previous->ring;
			first = previous->first + previous->segments;
		} else {
			ring = std::make_shared<Ring>();
			ring->slots.resize(ringSegments);
			for (size_t i = 0 ; i < ringSegments ; ++i) ring->slots[i].name = "bucketFactors" + std::to_string(i);
			ring->mapped = q.mappedHost(ringSegments * statusStride);
		}
		profile->sieveRingSegments = ringSegments;

		const uint64_t localBytes = d.description.localMemory;
		fillLocal = q.groupSize(limbs, fillKernel, 256);
		sliceLocal = q.groupSize(limbs, "bucket_slice", 256);
		const auto fillStatic = q.kernelInfo(limbs, fillKernel).localBytes;
		const auto sliceStatic = q.kernelInfo(limbs, "bucket_slice").localBytes;
		if (localBytes <= fillStatic + 64 || localBytes < sliceStatic + sliceSpan / 8 + (sliceLocal + 1) * 4)
			throw std::invalid_argument("The sieve needs more local memory than the GPU has (" + std::to_string(localBytes) + " bytes)");
		fillBuckets = std::min<uint64_t>({coarse(roundSlices, nearSplitBits), (localBytes - fillStatic) / 4, 8192});
		const uint64_t fillWords = (localBytes - fillStatic) / 4;
		farFillBuckets = std::min<uint64_t>({std::max<uint64_t>(coarse(farSlices, farSplitBits), 1), fillWords, 8192});
		const uint64_t farWords = fillWords;
		// In addition to the rows, each bucket needs a counter, the start of its run and a cursor. The spill list has
		// an eighth of the entries of the rows, or one entry for each work-item (see fill).
		if (farRounds && o.sieveFarStage != 1 && farWords > 3 * farFillBuckets + fillLocal) {
			const uint64_t room = farWords - 3 * farFillBuckets;
			farStage = cl_uint(std::min<uint64_t>({o.sieveFarStage ? o.sieveFarStage : 4096, room * 8 / 9, room - fillLocal}));
		}
		profile->sieveFarStage = farStage;
		if (nearSplitBits || farSplitBits) {
			splitLocal = q.groupSize(limbs, "bucket_split", 256);
			const auto splitStatic = q.kernelInfo(limbs, "bucket_split").localBytes;
			if (localBytes < splitStatic + 1024) throw std::invalid_argument("The groups of buckets need more local memory than the GPU has (" + std::to_string(localBytes) + " bytes). Set a lower OpenCLSieveNearSplit and OpenCLSieveFarSplit.");
			splitChunk = cl_uint(std::min<uint64_t>(4096, (localBytes - splitStatic) / 4));
		}
		if (o.sieveDeadMap) {
			// A fill can use the map only if all its primes are above the cut of the map.
			if (o.sieveDeadCut != plan.smallCut && o.sieveDeadCut != plan.farCut)
				throw std::invalid_argument("The limit of the dead-word map is " + std::to_string(o.sieveDeadCut) + ", but it must be the limit of the slice primes " +
				    std::to_string(plan.smallCut) + " or of the far primes " + std::to_string(plan.farCut));
			const uint64_t words = (total + 1023) / 1024;
			if (o.sieveDeadMap->size() < words) throw std::invalid_argument("The dead-word map is shorter than the reservation");
			checkedUint((total + 31) / 32, "dead-word map words");
			if (q.groupSize(limbs, "bucket_fill_dead", 256) != fillLocal) throw std::invalid_argument("bucket_fill_dead and bucket_fill have work-groups of different sizes");
			deadNear = o.sieveDeadCut == plan.smallCut;
			deadFar = farRounds != 0;
			deadMap = d.buffer("bucketDeadMap", checkedBytes(words, 4, "dead-word map"));
			q.write(deadMap, size_t(words) * 4, o.sieveDeadMap->data(), *profile);
		} else if (o.sieveDeadWords) {
			// The GPU builds a map from the slice primes for each far pass, or for each round if there is no far tier.
			// Each slice must contain complete words of the map.
			if (sliceBits < 10) throw std::invalid_argument("OpenCLSieveDeadWords needs slices of 2^10 positions or more. Set a higher OpenCLSegmentBits.");
			if (q.groupSize(limbs, "bucket_fill_dead", 256) != fillLocal) throw std::invalid_argument("bucket_fill_dead and bucket_fill have work-groups of different sizes");
			deadLocal = q.groupSize(limbs, "bucket_dead_map", 256);
			if (localBytes < q.kernelInfo(limbs, "bucket_dead_map").localBytes + sliceSpan / 8)
				throw std::invalid_argument("The dead-word map needs more local memory than the GPU has (" + std::to_string(localBytes) + " bytes). Set OpenCLSieveDeadWords = No.");
			deadBuilt = deadNear = true;
			deadFar = farRounds != 0;
			const uint64_t words = (farRounds ? farSlices : roundSlices) * sliceSpan / 1024;
			deadMap = d.buffer("bucketDeadMap", checkedBytes(words, 4, "dead-word map"));
		}
		profile->sieveNearSplit = uint64_t(1) << nearSplitBits;
		profile->sieveFarSplit = farRounds ? uint64_t(1) << farSplitBits : 0;
		if (d.deep.active) setupDeep();

		const uint64_t small = std::max<uint64_t>(plan.smallCount, 1);
		smallPrimes = d.buffer("bucketSmallPrimes", checkedBytes(small, 4, "bucket small primes"));
		smallMagic = d.buffer("bucketSmallMagic", checkedBytes(small, 4, "bucket small primes"));
		smallRoots = d.buffer("bucketSmallRoots", checkedBytes(checkedMultiply(small, members, "bucket small roots"), 4, "bucket small roots"));
		counts = d.buffer("bucketCounts", checkedBytes(roundSlices, 4, "bucket counts"));
		entries = d.buffer("bucketEntries", checkedBytes(checkedMultiply(roundSlices, bucketCapacity, "bucket entries"), 4, "bucket entries"));
		status = d.buffer("bucketStatus", checkedBytes(ring->slots.size(), 16, "bucket status"));
		if (farRounds) {
			farCounts = d.buffer("bucketFarCounts", checkedBytes(farSlices, 4, "far bucket counts"));
			farEntries = d.buffer("bucketFarEntries", checkedBytes(checkedMultiply(farSlices, farCapacity, "far bucket entries"), 4, "far bucket entries"));
		}
		if (nearSplitBits || farSplitBits) {
			coarseCounts = d.buffer("bucketCoarseCounts", checkedBytes(std::max(nearSplitBits ? coarse(roundSlices, nearSplitBits) : 0, farSplitBits ? coarse(farSlices, farSplitBits) : 0), 4, "coarse bucket counts"));
		}

		profile->requestedBatchesInFlight = o.pipelineDepth;
		profile->configuredQueues = d.streams.size() + 1;
		profile->sieveWindowSpan = roundSlices * sliceSpan;
		profile->sieveEffectiveSpan = std::min(roundSlices * sliceSpan, total);
		profile->sieveBankBytes = checkedMultiply(sliceBytes, roundSlices, "bucket bytes") + farSlices * farCapacity * 4 + coarseBytes();
		profile->sieveFarRounds = farRounds;
		// The sieve queue uploads the offsets, the quotient and the remainder after the kernels of the previous run. If
		// this is the sieve of the next reservation, these kernels are already complete.
		offsets = d.buffer("bucketOffsets", checkedBytes(members, 8, "bucket offsets"));
		q.write(offsets, size_t(members) * 8, offsetValues.data(), *profile);
		quotientCount = cl_uint((mpz_sizeinbase(quotient.get_mpz_t(), 2) + 31) / 32);
		std::vector<cl_uint> words(quotientCount, 0);
		mpz_export(words.data(), nullptr, -1, 4, 0, 0, quotient.get_mpz_t());
		quotientWords = d.buffer("bucketQuotient", quotientCount * 4);
		q.write(quotientWords, quotientCount * 4, words.data(), *profile);
		if (deep) {
			// The big-prime sieve calculates its roots from the quotient and the 64-bit remainder.
			const cl_uint remainderWords[2] = {cl_uint(remainder), cl_uint(remainder >> 32)};
			deepRemainder = d.buffer("deepRemainder", 8);
			q.write(deepRemainder, 8, remainderWords, *profile);
			deepQuotient = quotientWords;
			deepQuotientCount = quotientCount;
			deepRemainderCount = 2;
			seedDeep();
		}
		if (nearSplitBits || farSplitBits) prepareSplit(true, true);
		pump();
	}
	// Calculates the geometry of the big-prime sieve for the different offsets of the pattern and for the tier that
	// receives the hits. A deep bucket has 2^deepBits positions. Each pass contains complete deep buckets, and each
	// deep bucket contains complete hit buckets.
	// For each octave, the function calculates the rows of the step, the entries for each work-group and the number of
	// work-groups. The rows have the same layout as in the far fill, with space for 2048 hits by default. The entries
	// of a work-group fill three quarters of the rows, and they are at most one chunk. The number of work-groups is
	// sufficient for the maximum number of due entries.
	void setupDeep() {
		const auto &t = d.deep;
		const auto &o = d.pipeline;
		deep = true;
		auto values = offsetValues;
		std::sort(values.begin(), values.end());
		values.erase(std::unique(values.begin(), values.end()), values.end());
		if (values.size() > 8) throw std::invalid_argument("The big-prime sieve supports patterns with up to 8 different offsets. For this pattern, set OpenCLBigPrimeStart = 0.");
		for (size_t j = 1 ; j < values.size() ; ++j) {
			const uint64_t half = (values[j] - values[j - 1]) / 2;
			if (half > 255) throw std::invalid_argument("The big-prime sieve supports patterns with distances less than 512. For this pattern, set OpenCLBigPrimeStart = 0.");
			halfGaps |= cl_ulong(half) << (8 * j);
		}
		if (values.back() >= t.octaves.front().first) throw std::invalid_argument("The primes of the big-prime sieve must be larger than the offsets of the pattern. Set a higher OpenCLBigPrimeStart.");
		deepMembers = cl_uint(values.size());
		deepFar = farRounds != 0;
		const uint64_t passSpan = (deepFar ? farSlices : roundSlices) * sliceSpan;
		const uint32_t splitBits = deepFar ? farSplitBits : nearSplitBits;
		uint32_t aligned = 0;
		while (!((passSpan >> aligned) & 1)) ++aligned;
		deepBits = std::min({DeepTable::maxBits, o.sieveDeepBucketBits ? o.sieveDeepBucketBits : DeepTable::maxBits, aligned});
		if (deepBits < sliceBits) throw std::invalid_argument("Each bucket of the big-prime sieve must contain complete slices");
		deepCoarse = splitBits && deepBits >= sliceBits + splitBits;
		deepHitBits = sliceBits + (deepCoarse ? splitBits : 0);
		deepHitBuckets = cl_uint(1) << (deepBits - deepHitBits);
		deepLocal = q.groupSize(limbs, "deep_ring_step", 256);
		seedLocal = q.groupSize(limbs, "deep_ring_seed", 256);
		finishLocal = q.groupSize(limbs, "deep_ring_finish", 256);
		const uint64_t localBytes = d.description.localMemory, chunk = uint64_t(1) << t.chunkBits;
		auto words = [&](const char *name) {
			return (localBytes - std::min<uint64_t>(localBytes, q.kernelInfo(limbs, name).localBytes)) / 4;
		};
		const uint64_t stepWords = words("deep_ring_step"), seedWords = words("deep_ring_seed");
		deepStage = o.sieveDeepStage ? o.sieveDeepStage : 2048;
		// The step and seed kernels use five words of local memory for each slot of the ring.
		auto tooLong = [&](uint32_t octave, uint64_t slots) {
			return "The big-prime sieve needs more local memory than the GPU has (" + std::to_string(localBytes) + " bytes) for primes less than 2^" + std::to_string(octave + 1) + ". It has " + std::to_string(slots) + " slots for buckets of 2^" + std::to_string(deepBits) + " positions. Set a higher OpenCLSieveFarRounds or OpenCLSieveWindowSegments.";
		};
		for (const auto &oct : t.octaves) {
			const uint64_t slots = DeepTable::slotsFor(oct.octave, deepBits);
			if (slots > 65535) throw std::invalid_argument("The big-prime sieve needs passes of 2^" + std::to_string(oct.octave - 15) + " positions or more. Set a higher OpenCLSieveFarRounds or OpenCLSieveWindowSegments.");
			// The number of hits of each due entry, for the harmonic mean of the primes in the octave.
			const double ratio = std::ldexp(oct.inverseSum / double(oct.count), int(deepBits));
			const double perHit = ratio >= 1 ? deepMembers * ratio : deepMembers * ratio / (1 - std::pow(1 - ratio, double(deepMembers)));
			DeepOctave g;
			for (uint64_t stage = deepStage ; ; stage /= 2) {
				g.rowBits = 0;
				while ((uint64_t(deepHitBuckets) << (g.rowBits + 1)) <= stage) ++g.rowBits;
				const uint64_t rows = uint64_t(deepHitBuckets) << g.rowBits;
				g.spill = cl_uint(std::max<uint64_t>(deepLocal, rows / 8));
				const uint64_t fixed = (3 + (uint64_t(1) << g.rowBits)) * deepHitBuckets + g.spill + 5 * slots + deepLocal;
				const uint64_t fill = std::max<uint64_t>(1, uint64_t(0.75 * double(rows) / perHit));
				g.per = cl_uint(stepWords > fixed + 2 ? std::min<uint64_t>({(stepWords - fixed - 1) / 2, fill, chunk, 65535}) : 0);
				if (g.per >= std::min<uint64_t>(64, fill) || stage <= 64) {
					if (!g.per) throw std::invalid_argument(tooLong(oct.octave, slots));
					g.localBytes = size_t(fixed + g.per + ((g.per + 1) & ~1u)) * 4;
					break;
				}
			}
			g.groups = size_t(std::max(1.0, std::ceil(DeepTable::dueBound(oct, deepBits, deepMembers) / g.per)));
			const uint64_t seedFixed = 5 * slots + seedLocal;
			g.seedPer = cl_uint(seedWords > seedFixed + 2 ? std::min<uint64_t>({(seedWords - seedFixed - 1) / 2, chunk, 4096}) : 0);
			if (!g.seedPer) throw std::invalid_argument(tooLong(oct.octave, slots));
			g.seedBytes = size_t(seedFixed + g.seedPer + ((g.seedPer + 1) & ~1u)) * 4;
			deepOctaves.push_back(g);
		}
		profile->deepPrimes = t.primes;
		profile->deepBucketBits = deepBits;
		profile->deepStage = deepStage;
	}
	cl_mem deepBuffer(const std::string &name) const { return d.buffers.at(name)->mem; }
	cl_mem deepLists(uint32_t g) const { return deepBuffer("deepLists" + std::to_string(g)); }
	cl_mem deepCountsOf(uint32_t g) const { return deepBuffer("deepCounts" + std::to_string(g)); }
	// Releases the chunks of a slot after a launch that read this slot. First it stores the spilled entries of the
	// launch in the destination lists, which start at listBase.
	void finishDeep(cl_mem lists, uint64_t listBase, uint64_t listCap, cl_mem source, uint64_t sourceBase, cl_mem sourceCounts, uint32_t countIndex, double &stage) {
		const auto &t = d.deep;
		q.launchGroups(limbs, "deep_ring_finish", 1, finishLocal, *profile, stage, deepBuffer("deepE0"), deepBuffer("deepE1"), deepBuffer("deepE2"),
		    cl_uint(t.chunkBits), lists, cl_ulong(listBase), cl_uint(listCap), deepBuffer("deepSpills"), cl_uint(t.spillCap),
		    deepBuffer("deepFree"), deepBuffer("deepPool"), source, cl_ulong(sourceBase), sourceCounts, cl_uint(countIndex));
	}
	// Enlarges the pool to `chunks` chunks. It copies the entries, and adds the new chunks and the old sink to the
	// stack of free chunks. No kernel runs on the sieve queue at this time.
	void growDeep(uint64_t chunks) {
		auto &t = d.deep;
		checkedUint(chunks, "deep pool chunks");
		const size_t old = checkedBytes(uint64_t(t.chunks) << t.chunkBits, 4, "deep entries");
		const size_t bytes = checkedBytes(chunks << t.chunkBits, 4, "deep entries");
		const std::array<std::string, 3> names{"deepE0", "deepE1", "deepE2"};
		std::array<std::unique_ptr<Impl::Buffer>, 3> grown;
		for (size_t i = 0 ; i < names.size() ; ++i) {
			grown[i] = std::make_unique<Impl::Buffer>(d, bytes, CL_MEM_READ_WRITE);
			q.copy(deepBuffer(names[i]), grown[i]->mem, old, *profile);
		}
		cl_uint pool[4];
		q.read(deepBuffer("deepPool"), 16, pool, *profile);
		for (size_t i = 0 ; i < names.size() ; ++i) d.buffers[names[i]] = std::move(grown[i]);
		std::vector<cl_uint> free(size_t(pool[0] + chunks - t.sink - 1));
		if (pool[0]) q.read(deepBuffer("deepFree"), size_t(pool[0]) * 4, free.data(), *profile);
		for (size_t i = pool[0] ; i < free.size() ; ++i) free[i] = cl_uint(t.sink + (i - pool[0]));
		q.write(d.buffer("deepFree", checkedBytes(chunks, 4, "deep free chunks")), free.size() * 4, free.data(), *profile);
		pool[0] = cl_uint(free.size());
		q.write(deepBuffer("deepPool"), 16, pool, *profile);
		t.chunks = cl_uint(chunks);
		t.sink = t.chunks - 1;
	}
	// Moves every entry from the current generation to the other generation, which receives buckets of 2^deepBits
	// positions. The new slot is that of the first hit at or after the origin of the reservation. The CPU first reads
	// the number of entries in each slot.
	void seedDeep() {
		auto &t = d.deep;
		const auto counts = d.deepCounts(q, *profile);
		const uint32_t from = t.gen, to = from ^ 1;
		if (t.bits[to] != deepBits) {
			t.shape(to, deepBits);
			const cl_mem lists = d.buffer("deepLists" + std::to_string(to), checkedBytes(t.listWords[to], 4, "deep lists"));
			const cl_mem slotCounts = d.buffer("deepCounts" + std::to_string(to), checkedBytes(t.countWords[to], 4, "deep counts"));
			q.zero(lists, size_t(t.listWords[to]) * 4, *profile, 0xffffffffu);
			q.zero(slotCounts, size_t(t.countWords[to]) * 4, *profile);
		}
		const uint64_t needed = t.poolChunksUsed + t.slackFor(t.bits[from], deepBits) + 1;
		if (needed > t.chunks) growDeep(needed);
		const cl_mem fromLists = deepLists(from), fromCounts = deepCountsOf(from), toLists = deepLists(to), toCounts = deepCountsOf(to);
		for (size_t k = 0 ; k < t.octaves.size() ; ++k) {
			const auto &oct = t.octaves[k];
			const auto &g = deepOctaves[k];
			for (uint32_t s = 0 ; s < oct.slots[from] ; ++s) {
				const cl_uint n = counts[oct.countBase[from] + s];
				if (!n) continue;
				const uint64_t source = oct.listBase[from] + uint64_t(s) * oct.listCap[from];
				q.launchGroups(limbs, "deep_ring_seed", (n + g.seedPer - 1) / g.seedPer, seedLocal, *profile, profile->deepSeedSeconds,
				    deepBuffer("deepE0"), deepBuffer("deepE1"), deepBuffer("deepE2"), cl_uint(t.chunkBits), cl_uint(t.sink),
				    fromLists, cl_ulong(source), fromCounts, cl_uint(oct.countBase[from] + s),
				    toLists, cl_ulong(oct.listBase[to]), toCounts, cl_uint(oct.countBase[to]), cl_uint(oct.listCap[to]), cl_uint(oct.slots[to]),
				    deepBuffer("deepFree"), deepBuffer("deepPool"), deepBuffer("deepSpills"), cl_uint(t.spillCap), cl_uint(d.pipeline.sieveDeepSpillTest),
				    g.seedPer, cl_uint(oct.octave), cl_uint(deepBits), deepMembers, halfGaps,
				    deepQuotient, deepQuotientCount, deepRemainder, deepRemainderCount, cl_ulong(origin), LocalBytes{g.seedBytes});
				finishDeep(toLists, oct.listBase[to], oct.listCap[to], fromLists, source, fromCounts, oct.countBase[from] + s, profile->deepSeedSeconds);
			}
		}
		t.gen = to;
		deepNext = 0;
	}
	// Stores the hits of deep bucket b, up to the end of the pass, in the hit buckets of the pass, which start at
	// passStart. The entries of each octave move to the buckets of their next hits.
	void stepDeep(uint64_t b, uint64_t passStart, uint64_t extent, cl_mem hitCounts, cl_mem hitEntries, cl_uint hitCapacity) {
		const auto &t = d.deep;
		const uint32_t g = t.gen;
		const uint64_t span = uint64_t(1) << deepBits;
		const cl_uint limit = cl_uint(std::min(span, passStart + extent - b * span)), hitBase = cl_uint((b * span - passStart) >> deepHitBits);
		const cl_mem lists = deepLists(g), counts = deepCountsOf(g);
		for (size_t k = 0 ; k < t.octaves.size() ; ++k) {
			const auto &oct = t.octaves[k];
			const auto &geometry = deepOctaves[k];
			const cl_uint due = cl_uint(b % oct.slots[g]);
			q.launchGroups(limbs, "deep_ring_step", geometry.groups, deepLocal, *profile, profile->deepStepSeconds,
			    deepBuffer("deepE0"), deepBuffer("deepE1"), deepBuffer("deepE2"), cl_uint(t.chunkBits), cl_uint(t.sink),
			    lists, cl_ulong(oct.listBase[g]), counts, cl_uint(oct.countBase[g]), cl_uint(oct.listCap[g]), cl_uint(oct.slots[g]), due,
			    deepBuffer("deepFree"), deepBuffer("deepPool"), deepBuffer("deepSpills"), cl_uint(t.spillCap), cl_uint(d.pipeline.sieveDeepSpillTest),
			    geometry.per, cl_uint(oct.octave), cl_uint(deepBits), deepMembers, halfGaps,
			    limit, cl_uint(deepHitBits), hitBase, deepHitBuckets, hitCapacity, hitCounts, hitEntries, geometry.rowBits, geometry.spill,
			    LocalBytes{geometry.localBytes});
			finishDeep(lists, oct.listBase[g], oct.listCap[g], lists, oct.listBase[g] + uint64_t(due) * oct.listCap[g], counts, oct.countBase[g] + due,
			    profile->deepStepSeconds);
		}
		++profile->deepSteps;
	}
	// Stores the deep hits of the positions [lo, lo + extent) in the hit buckets of the pass, which start at lo. It
	// calculates them from all entries, which remain in their slots. The CPU first reads the number of entries in each
	// slot.
	void recomputeDeep(uint64_t lo, uint64_t extent, cl_mem hitCounts, cl_mem hitEntries, cl_uint hitCapacity) {
		const auto &t = d.deep;
		const auto counts = d.deepCounts(q, *profile);
		const uint32_t g = t.gen;
		const cl_mem lists = deepLists(g);
		const size_t local = q.groupSize(limbs, "deep_ring_recompute", 256);
		for (const auto &oct : t.octaves)
			for (uint32_t s = 0 ; s < oct.slots[g] ; ++s) {
				const cl_uint n = counts[oct.countBase[g] + s];
				if (n)
					q.launchGroups(limbs, "deep_ring_recompute", (n + local - 1) / local, local, *profile, profile->deepRecomputeSeconds,
					    deepBuffer("deepE0"), deepBuffer("deepE1"), deepBuffer("deepE2"), cl_uint(t.chunkBits), cl_uint(t.sink),
					    lists, cl_ulong(oct.listBase[g] + uint64_t(s) * oct.listCap[g]), n, cl_uint(oct.octave), deepMembers, halfGaps,
					    deepQuotient, deepQuotientCount, deepRemainder, deepRemainderCount, cl_ulong(origin + lo),
					    cl_uint(extent), cl_uint(deepHitBits), cl_uint(0), hitCapacity, hitCounts, hitEntries);
			}
		++profile->deepRecomputes;
	}
	// Stores the deep hits of the pass that starts at passStart and has `extent` positions. The rings process their
	// next buckets. If the rings are already past this pass, its hits are calculated again.
	void emitDeep(uint64_t passStart, uint64_t extent, cl_mem hitCounts, cl_mem hitEntries, cl_uint hitCapacity) {
		const uint64_t span = uint64_t(1) << deepBits, first = passStart >> deepBits, last = (passStart + extent + span - 1) >> deepBits;
		if (!(passStart & (span - 1)) && first == deepNext) {
			for (uint64_t b = first ; b < last ; ++b) stepDeep(b, passStart, extent, hitCounts, hitEntries, hitCapacity);
			deepNext = last;
		} else if ((passStart & (span - 1)) || first < deepNext)
			recomputeDeep(passStart, extent, hitCounts, hitEntries, hitCapacity);
		else
			throw std::logic_error("The passes of the big-prime sieve are not in the correct order");
	}
	// Returns the number of coarse buckets of 2^bits slices that contain `count` slices.
	static uint64_t coarse(uint64_t count, uint32_t bits) { return (count + (uint64_t(1) << bits) - 1) >> bits; }
	uint64_t coarseBytes() const {
		uint64_t words = 0;
		if (nearSplitBits) words = coarse(roundSlices, nearSplitBits) * bucketCapacity << nearSplitBits;
		if (farSplitBits) words = std::max(words, coarse(farSlices, farSplitBits) * farCapacity << farSplitBits);
		return words * 4;
	}
	// Allocates the coarse entries for the current capacities. It also clears the slice buckets of the split tiers,
	// during setup and after a larger allocation. The slice kernel reads a bucket with an overflow up to its capacity.
	// An overflow of a coarse bucket sets the overflow flag for all its slice buckets, even if they are not full. The
	// unused entries must therefore be valid positions in the slice. They are zeros or entries of earlier rounds.
	void prepareSplit(bool clearNear, bool clearFar) {
		if (!nearSplitBits && !farSplitBits) return;
		if (nearSplitBits) checkedUint(uint64_t(bucketCapacity) << nearSplitBits, "coarse bucket capacity");
		if (farSplitBits) checkedUint(uint64_t(farCapacity) << farSplitBits, "coarse far bucket capacity");
		coarseEntries = d.buffer("bucketCoarseEntries", checkedSize(coarseBytes(), "coarse bucket entries"));
		if (nearSplitBits && clearNear)
			q.zero(entries, checkedBytes(uint64_t(bucketCapacity) * roundSlices, 4, "bucket entries"), *profile, 0, 0, &profile->bucketClearSeconds);
		if (farSplitBits && clearFar)
			q.zero(farEntries, checkedBytes(uint64_t(farCapacity) * farSlices, 4, "far bucket entries"), *profile, 0, 0, &profile->bucketClearSeconds);
	}
	// Calculates the roots on the GPU relative to the origin of epoch e. It also calculates the table of small primes,
	// which are the primes from plan.tableFirst to plan.bucketIndex. If e is the next epoch, the kernel moves the
	// current roots by the span of an epoch. For all other epochs, it calculates the roots from the base.
	void setEpoch(uint64_t e) {
		if (e == epoch) return;
		const bool advance = epoch != UINT64_MAX && e == epoch + 1;
		epoch = UINT64_MAX;
		const cl_ulong at = origin + e * epochSlices * sliceSpan;
		const cl_uint small = plan.smallCount;
		uint64_t index = 0;
		for (const auto &tile : d.tiles) {
			if (advance)
				q.launch(limbs, "bucket_advance", tile.count, *profile, profile->rootSeconds,
				    tile.primes->mem, tile.roots->mem, tile.count, cl_uint(epochSlices * sliceSpan));
			else
				q.launch(limbs, "bucket_prepare", tile.count, *profile, profile->rootSeconds,
				    tile.primes->mem, tile.inverses->mem, tile.roots->mem, quotientWords, quotientCount, cl_ulong(remainder), tile.count, at);
			const uint64_t from = std::clamp<uint64_t>(plan.tableFirst, index, index + tile.count);
			const uint64_t to = std::clamp<uint64_t>(plan.bucketIndex, index, index + tile.count);
			if (from < to)
				q.launch(limbs, "bucket_prepare_small", to - from, *profile, profile->rootSeconds,
				    tile.primes->mem, tile.inverses->mem, tile.roots->mem, offsets, members, cl_uint(to - from),
				    cl_uint(from - index), cl_uint(from - plan.tableFirst), small, smallPrimes, smallMagic, smallRoots);
			index += tile.count;
		}
		epoch = e;
	}
	// Stores the hits of the table primes [first, last) in the buckets 0 to count - 1, which have 2^bucketBits
	// positions each. The buckets start at the position `at` of the epoch, which is `position` in the reservation. Each
	// launch processes at most `chunk` buckets, because each bucket needs a counter in local memory. If `drop` is true,
	// the fill uses the dead-word map. A work-group processes up to `batches` batches of primes.
	// `staged` is the number of entries for the rows in local memory. If this is sufficient for 4 entries for each
	// bucket, the launch processes each prime only once. The expected hits of a work-group then fill at most three
	// quarters of the rows. If fewer than 32 primes are sufficient for this, the launch uses no rows. A spill list
	// receives the hits past the end of a row. This list has an eighth of the entries of the rows, but at least one
	// entry for each work-item.
	void fill(uint64_t first, uint64_t last, uint64_t at, uint64_t position, bool drop, uint64_t extent, uint64_t count, uint32_t bucketBits,
	    cl_mem bucketCounts, cl_mem bucketEntries, cl_uint capacity, cl_uint batches, cl_uint staged, uint64_t chunk, double &stage) {
		const uint64_t bucketSpan = uint64_t(1) << bucketBits;
		for (uint64_t b = 0 ; b < count ; b += chunk) {
			const uint64_t buckets = std::min(chunk, count - b);
			const cl_uint passOffset = cl_uint(at + b * bucketSpan);
			const cl_uint passExtent = cl_uint(std::min(buckets * bucketSpan, extent - b * bucketSpan));
			cl_uint widthBits = 0;
			while ((buckets << (widthBits + 1)) <= staged) ++widthBits;
			if (widthBits < 2) widthBits = 0;
			const uint64_t slots = widthBits ? buckets << widthBits : 0, spill = std::max<uint64_t>(fillLocal, slots / 8);
			uint64_t index = 0;
			for (size_t t = 0 ; t < d.tiles.size() ; ++t) {
				const auto &tile = d.tiles[t];
				const uint64_t from = std::clamp(first, index, index + tile.count) - index;
				const uint64_t to = std::clamp(last, index, index + tile.count) - index;
				index += tile.count;
				if (from >= to) continue;
				{
					const uint64_t start = from;
					const cl_uint primes = cl_uint(to - from);
					const uint64_t batch = fillLocal * fillPrimesPerItem;
					uint64_t perGroup = batch * batches;
					cl_uint rowBits = 0, single = 0;
					const double smallest = double(std::max<uint64_t>(tile.first, uint64_t(plan.farCut) + 1));
					const uint64_t fit = uint64_t(0.75 * double(slots) * smallest / (double(members) * passExtent));
					if (widthBits && fit >= 32) {
						rowBits = widthBits;
						perGroup = std::min(perGroup, fit);
						single = smallest >= passExtent;
					}
					const auto launch = [&](const char *kernel, auto... dead) {
						q.launchGroups(limbs, kernel, (primes + perGroup - 1) / perGroup, fillLocal, *profile, stage,
						    tile.primes->mem, tile.inverses->mem, tile.roots->mem, cl_uint(start), primes, offsets, members, passOffset, passExtent, cl_uint(bucketBits), cl_uint(b), cl_uint(buckets),
						    capacity, bucketCounts, bucketEntries, cl_uint(perGroup), rowBits, cl_uint(rowBits ? spill : 0), single, dead...,
						    LocalBytes{size_t(buckets + (rowBits ? 2 * buckets + slots + spill : 0)) * 4});
					};
					if (drop)
						launch("bucket_fill_dead", deadMap, cl_uint((position + b * bucketSpan - deadOrigin) / 32));
					else
						launch(fillKernel);
				}
			}
		}
	}
	// Clears the counts of `count` slice buckets and stores the hits of the table primes [first, last) in these
	// buckets. The slices start at the position `at` of the epoch, which is `position` in the reservation. The
	// parameter `drop` has the same meaning as in fill. If splitBits is 0, the fill is direct. Otherwise it uses coarse
	// buckets, which bucket_split sorts. If deepStart is set, it is the position of the slices in the reservation, and
	// the function also adds the hits of the big-prime sieve.
	void route(uint64_t first, uint64_t last, uint64_t at, uint64_t position, bool drop, uint64_t extent, uint64_t count, uint32_t splitBits, cl_mem bucketCounts,
	    cl_mem bucketEntries, cl_uint capacity, cl_uint batches, cl_uint staged, uint64_t chunk, double &stage, double &splitStage,
	    const uint64_t *deepStart = nullptr) {
		q.zero(bucketCounts, checkedBytes(count, 4, "bucket counts"), *profile, 0, 0, &profile->bucketClearSeconds);
		if (!splitBits) {
			fill(first, last, at, position, drop, extent, count, sliceBits, bucketCounts, bucketEntries, capacity, batches, staged, chunk, stage);
			if (deepStart) emitDeep(*deepStart, extent, bucketCounts, bucketEntries, capacity);
			return;
		}
		const uint64_t wide = coarse(count, splitBits);
		const cl_uint coarseCapacity = checkedUint(uint64_t(capacity) << splitBits, "coarse bucket capacity");
		q.zero(coarseCounts, checkedBytes(wide, 4, "coarse bucket counts"), *profile, 0, 0, &profile->bucketClearSeconds);
		fill(first, last, at, position, drop, extent, wide, sliceBits + splitBits, coarseCounts, coarseEntries, coarseCapacity, batches, staged, chunk, stage);
		if (deepStart && deepCoarse) emitDeep(*deepStart, extent, coarseCounts, coarseEntries, coarseCapacity);
		const uint64_t parts = (uint64_t(coarseCapacity) + splitChunk - 1) / splitChunk;
		q.launchGroups(limbs, "bucket_split", checkedMultiply(wide, parts, "split work-groups"), splitLocal, *profile, splitStage,
		    coarseCounts, coarseEntries, coarseCapacity, cl_uint(parts), splitChunk, cl_uint(splitBits), cl_uint(sliceBits), cl_uint(count),
		    bucketCounts, bucketEntries, capacity, LocalBytes{size_t(splitChunk) * 4});
		if (deepStart && !deepCoarse) emitDeep(*deepStart, extent, bucketCounts, bucketEntries, capacity);
	}
	// Used if deadBuilt is true. Builds the dead-word map of the slices [firstSlice, firstSlice + count), which are in
	// the current epoch. The fills of the same pass read this map.
	void buildDead(uint64_t firstSlice, uint64_t count) {
		deadOrigin = firstSlice * sliceSpan;
		q.launchGroups(limbs, "bucket_dead_map", count, deadLocal, *profile, profile->deadMapSeconds,
		    smallPrimes, smallMagic, smallRoots, plan.smallCount, members, cl_uint(sliceBits), cl_uint((firstSlice % epochSlices) * sliceSpan),
		    cl_uint(std::min(count * sliceSpan, total - deadOrigin)), deadMap, LocalBytes{size_t(sliceSpan / 8)});
	}
	// Stores the hits of the far primes for far round r. The slices of its rounds read these hits.
	void fillFar(uint64_t r) {
		farRound = UINT64_MAX;
		const uint64_t firstSlice = r * farSlices, count = std::min(farSlices, slices - firstSlice);
		const uint64_t extent = std::min(count * sliceSpan, total - firstSlice * sliceSpan);
		const uint64_t passStart = firstSlice * sliceSpan;
		if (deadBuilt) buildDead(firstSlice, count);
		route(plan.farIndex, primeCount, (firstSlice % epochSlices) * sliceSpan, passStart, deadFar, extent, count, farSplitBits, farCounts, farEntries,
		    farCapacity, farBatches, farStage, farFillBuckets, profile->farFillSeconds, profile->farSplitSeconds,
		    deep && deepFar ? &passStart : nullptr);
		farRound = r;
	}
	// Launches the fill and slice kernels for the slices [firstSlice, firstSlice + count), which must be in one epoch
	// and in one far round.
	void sieveSlices(uint64_t firstSlice, uint64_t count) {
		setEpoch(firstSlice / epochSlices);
		if (farRounds && firstSlice / farSlices != farRound) fillFar(firstSlice / farSlices);
		const uint64_t at = (firstSlice % epochSlices) * sliceSpan;
		const uint64_t extent = std::min(count * sliceSpan, total - firstSlice * sliceSpan);
		const uint64_t passStart = firstSlice * sliceSpan;
		if (deadBuilt && !farRounds) buildDead(firstSlice, count);
		route(plan.bucketIndex, farRounds ? plan.farIndex : primeCount, at, passStart, deadNear, extent, count, nearSplitBits, counts, entries,
		    bucketCapacity, 1, 0, fillBuckets, profile->nearFillSeconds, profile->nearSplitSeconds, deep && !deepFar ? &passStart : nullptr);
		for (uint64_t s = firstSlice / slicesPerSegment ; s * slicesPerSegment < firstSlice + count ; ++s) {
			const uint64_t segmentFirst = s * slicesPerSegment;
			const uint64_t from = std::max(firstSlice, segmentFirst);
			const uint64_t to = std::min({firstSlice + count, segmentFirst + slicesPerSegment, slices});
			const auto &slot = slotOf(s);
			q.launchGroups(limbs, "bucket_slice", to - from, sliceLocal, *profile, profile->sieveSeconds,
			    smallPrimes, smallMagic, smallRoots, plan.smallCount, members, counts, entries, bucketCapacity, cl_uint(from - firstSlice),
			    farRounds ? farCounts : counts, farRounds ? farEntries : entries, farRounds ? farCapacity : 0,
			    cl_uint(farRounds ? from - farRound * farSlices : 0), cl_uint(sliceBits), cl_uint(from - segmentFirst),
			    cl_uint((segmentFirst % epochSlices) * sliceSpan), segmentLength(s), slot.capacity, slot.factors,
			    status, cl_uint(indexOf(s)), LocalBytes{size_t(sliceSpan / 8)}, LocalBytes{(sliceLocal + 1) * 4});
		}
	}
	cl_uint segmentLength(uint64_t s) const { return cl_uint(std::min(segmentSpan, total - s * segmentSpan)); }
	// Prepares the slot of a segment. If the slot had an earlier segment, the queue waits for the fence with which the
	// consumer released it.
	void beginSegment(uint64_t s) {
		auto &slot = slotOf(s);
		if (slot.release) {
			cl_event gate = q.fence(*profile, {slot.release});
			release(gate);
			release(slot.release);
		}
		release(slot.read);
		if (slot.capacity < queueCapacity) {
			slot.factors = d.buffer(slot.name, checkedBytes(queueCapacity, 4, "bucket factors"));
			slot.capacity = queueCapacity;
		}
		q.zero(status, 16, *profile, 0, indexOf(s) * 16);
	}
	void finishSegment(uint64_t s) {
		auto &slot = slotOf(s);
		unsigned char *const mapped = ring->mapped + indexOf(s) * statusStride;
		if (deep) q.readAsync(deepBuffer("deepPool"), 4, mapped + 16, *profile, 12);
		q.readAsync(status, 16, mapped, *profile, indexOf(s) * 16);
		profile->mappedReadbacks += deep ? 2 : 1;
		slot.read = q.pending.back().event;
		check(d.api.clRetainEvent(slot.read), "retain bucket status read");
	}
	// Adds complete rounds to the queue while the ring has free slots for their segments.
	void pump() {
		bool submitted = false;
		while (produced < slices && !cancelled()) {
			const uint64_t count = std::min(roundSlices, slices - produced);
			const uint64_t firstSegment = produced / slicesPerSegment, lastSegment = (produced + count - 1) / slicesPerSegment;
			if (first + lastSegment >= ring->released + ring->slots.size()) break;
			for (uint64_t s = firstSegment ; s <= lastSegment ; ++s)
				if (s * slicesPerSegment >= produced) beginSegment(s);
			sieveSlices(produced, count);
			for (uint64_t s = firstSegment ; s <= lastSegment ; ++s)
				if (std::min((s + 1) * slicesPerSegment, slices) <= produced + count) finishSegment(s);
			profile->preparedPositions += std::min(count * sliceSpan, total - produced * sliceSpan);
			++profile->sieveWindows;
			produced += count;
			submitted = true;
		}
		if (submitted) check(d.api.clFlush(q.queue), "flush bucket sieve");
	}
	void wait(cl_event event) {
		cl_int state = 0;
		check(d.api.clGetEventInfo(event, CL_EVENT_COMMAND_EXECUTION_STATUS, sizeof(state), &state, nullptr), "query bucket segment");
		if (state < 0) check(state, "bucket segment");
		if (state == CL_COMPLETE) return;
		service();
		check(d.api.clWaitForEvents(1, &event), "wait for bucket segment");
	}
	// Corrects an overflow. When all commands in the queue are complete, the function sieves only this segment again,
	// with a sufficient capacity.
	void redo(uint64_t s) {
		auto &slot = slotOf(s);
		const cl_uint index = cl_uint(indexOf(s)), span = segmentLength(s);
		q.drain();
		while (slot.status[1]) {
			if (slot.status[1] & ~7u) throw std::runtime_error("The GPU returned an invalid result of the sieve");
			++profile->overflowRetries;
			service();
			if (slot.status[1] & 1u) {
				if (slot.capacity >= span) throw std::runtime_error("The sieve found more candidates than positions");
				queueCapacity = cl_uint(segmentSpan);
				slot.factors = d.buffer(slot.name, checkedBytes(queueCapacity, 4, "bucket factors"));
				slot.capacity = queueCapacity;
			}
			const bool growNear = (slot.status[1] & 2u) && slot.status[2] > bucketCapacity;
			const bool growFar = (slot.status[1] & 4u) && slot.status[3] > farCapacity;
			if (growNear) {
				// A segment that was in the queue before an earlier increase of the capacity can fit without another
				// increase.
				bucketCapacity = checkedUint(std::max<uint64_t>(uint64_t(slot.status[2]) + slot.status[2] / 8, uint64_t(bucketCapacity) * 2), "bucket capacity");
				entries = d.buffer("bucketEntries", checkedBytes(checkedMultiply(roundSlices, bucketCapacity, "bucket entries"), 4, "bucket entries"));
				profile->sieveBankBytes = std::max<uint64_t>(profile->sieveBankBytes, (uint64_t(bucketCapacity) * roundSlices + farCapacity * farSlices) * 4);
			}
			if (growFar) {
				farCapacity = checkedUint(std::max<uint64_t>(uint64_t(slot.status[3]) + slot.status[3] / 8, uint64_t(farCapacity) * 2), "far bucket capacity");
				farEntries = d.buffer("bucketFarEntries", checkedBytes(checkedMultiply(farSlices, farCapacity, "far bucket entries"), 4, "far bucket entries"));
				profile->sieveBankBytes = std::max<uint64_t>(profile->sieveBankBytes, (uint64_t(bucketCapacity) * roundSlices + farCapacity * farSlices) * 4);
				farRound = UINT64_MAX; // Fill again with the new capacity
			}
			prepareSplit(growNear, growFar);
			profile->sieveBankBytes = std::max<uint64_t>(profile->sieveBankBytes, (uint64_t(bucketCapacity) * roundSlices + uint64_t(farCapacity) * farSlices) * 4 + coarseBytes());
			q.zero(status, 16, *profile, 0, size_t(index) * 16);
			const uint64_t firstSlice = s * slicesPerSegment, last = std::min(firstSlice + slicesPerSegment, slices);
			for (uint64_t from = firstSlice ; from < last ; from += roundSlices) sieveSlices(from, std::min(roundSlices, last - from));
			q.read(status, 16, slot.status.data(), *profile, size_t(index) * 16);
		}
	}
	// Verifies the status of a segment after its read is complete. An error of the big-prime sieve stops the run. After
	// an overflow, the segment is sieved again.
	void settle(uint64_t s) {
		auto &slot = slotOf(s);
		if (slot.settled) return;
		const unsigned char *mapped = ring->mapped + indexOf(s) * statusStride;
		std::memcpy(slot.status.data(), mapped, 16);
		if (deep) std::memcpy(&slot.deepErrors, mapped + 16, 4);
		if (slot.deepErrors)
			throw std::runtime_error("The big-prime sieve failed with the flags " + std::to_string(slot.deepErrors) + " (1: chunk pool empty, 2: spill list full or chunk missing, 4: slot list full)");
		if (slot.status[1]) redo(s);
		if (slot.status[0] > segmentLength(s) || slot.status[0] > slot.capacity) throw std::runtime_error("The GPU returned an invalid result of the sieve");
		slot.settled = true;
	}
	// Releases the last segment that the consumer received, and then returns the next segment. After the release fence,
	// this sieve or the next sieve on the ring can fill the slot again.
	bool next(SieveSegment &result) {
		if (invalid || finished || cancelled()) return false;
		if (delivered) {
			auto &previous = slotOf(delivered - 1);
			release(previous.release);
			previous.release = d.fence(*profile);
			check(d.api.clFlush(d.queue), "flush bucket slot release");
			++ring->released;
		}
		pump();
		if (successor) successor->pump();
		if (delivered == segments) {
			finished = true;
			return false;
		}
		if (cancelled()) return false;
		const uint64_t s = delivered;
		auto &slot = slotOf(s);
		if (!slot.read) throw std::logic_error("The segment of the sieve is not in the queue");
		wait(slot.read);
		q.retireCompleted();
		settle(s);
		slot.settled = false;
		release(slot.read);
		result = {origin + s * segmentSpan, segmentLength(s), slot.status[0], slot.factors};
		++delivered;
		return true;
	}
	// Returns true if all segments are sieved and their status is read. The queue then contains no work of this
	// reservation.
	bool sieved() {
		if (invalid || produced < slices || cancelled()) return false;
		if (delivered == segments) return true;
		cl_int state = 0;
		check(d.api.clGetEventInfo(slotOf(segments - 1).read, CL_EVENT_COMMAND_EXECUTION_STATUS, sizeof(state), &state, nullptr), "query bucket segment");
		if (state < 0) check(state, "bucket segment");
		return state == CL_COMPLETE;
	}
	// This function must run before the next sieve uses the queue, the ring and the shared data. These data are the
	// roots, the buckets and the generation of the big-prime sieve. The function settles all segments that are not yet
	// delivered, because the correction of an overflow needs the state of this sieve. Then it waits until all commands
	// of this sieve are complete.
	void handOver() {
		for (uint64_t s = delivered ; s < segments ; ++s) settle(s);
		q.drain();
	}
	void drain() {
		check(d.api.clFlush(d.queue), "flush bucket consumer");
		q.drain();
	}
	// Ends this sieve. If the sieve of the next reservation already started and this run ended normally (kept), the
	// queue and the ring remain for that sieve. If the run did not end normally, that sieve is also discarded.
	void discard() noexcept {
		if (invalid) return;
		invalid = true;
		if (successor && kept) {
			d.api.clFlush(d.queue);
			return;
		}
		if (successor && d.nextSieve.get() == successor) d.nextSieve.reset();
		try {
			drain();
		} catch (...) {
			d.api.clFlush(d.queue);
			q.discardPending();
		}
		if (ring)
			for (auto &slot : ring->slots) {
				release(slot.read);
				release(slot.release);
			}
	}
	~BucketSieve() noexcept { discard(); }
};
}
