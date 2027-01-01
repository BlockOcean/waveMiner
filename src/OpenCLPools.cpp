// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

#include "OpenCLSieve.hpp"
#include <bitset>

namespace OpenCL {
// A run processes one reservation, which does not change. The reservation owns all survivor pools, receipts and slots
// of the run.
void Device::Impl::runPooled(const mpz_class &base, const mpz_class &primorial, uint64_t factorCount,
    const std::vector<uint64_t> &offsets, const std::vector<bool> &mandatory,
    cl_uint minimum, cl_uint target, const std::function<bool()> &cancelled,
    const std::function<void(const Receipt &)> &consume, Profile *runProfile,
    unsigned limbs, unsigned jobBits, const NextReservation &nextReservation) {
	// If the previous run started the sieve of this reservation, that sieve continues. Any other sieve is discarded.
	auto ahead = std::move(nextSieve);
	if (ahead && !ahead->continues(base, primorial, factorCount, offsets, limbs))
		ahead.reset();
	const cl_uint members = offsets.size(), capacity = static_cast<cl_uint>(pipeline.batchSize);
	const uint64_t requestedPool = resolvedPoolCapacity(pipeline);
	const uint64_t requestedTarget = pipeline.poolTargetFill ? pipeline.poolTargetFill : pipeline.batchSize;
	if (requestedPool < capacity || requestedPool > UINT32_MAX || !requestedTarget ||
	    requestedTarget > requestedPool)
		throw std::invalid_argument(
		    "The size of the survivor pools is invalid. OpenCLPoolCapacity must not be lower than OpenCLBatchSize or OpenCLPoolTargetFill.");
	const cl_uint poolCapacity = static_cast<cl_uint>(requestedPool),
	              poolTarget = static_cast<cl_uint>(requestedTarget);
	// The numbers of waiting candidates apply only to this run.
	struct ClearWaiting {
		std::array<std::atomic<uint32_t>, 64> &counts;
		void clear() {
			for (auto &count : counts) count.store(0, std::memory_order_relaxed);
		}
		~ClearWaiting() { clear(); }
	} clearWaiting{poolWaiting};
	clearWaiting.clear();
	auto bytes = [](uint64_t count, uint64_t width) -> size_t {
		if (width && count > SIZE_MAX / width)
			throw std::invalid_argument("A buffer for the survivor pools is too large for this PC");
		return static_cast<size_t>(count * width);
	};
	struct Record {
		cl_ulong factor, source;
		cl_uint identity, length;
	};
	static_assert(sizeof(Record) == 24, "CL1.2 PoolRecord host ABI");
	struct Source {
		Receipt receipt;
		Profile profile;
		uint64_t remaining = 0;
	};
	std::map<cl_ulong, Source> sources;
	struct Pool {
		cl_mem records = nullptr, spare = nullptr;
		cl_uint count = 0, reserved = 0;
		std::map<cl_ulong, uint64_t> sources;
		Clock::time_point since;
	};
	std::vector<Pool> pools(members);
	Profile producer, stageMetrics, completed;
	// The tests and passes of every completed dispatch, even if its batch is not published. They are not in the
	// receipts, because each publication adds the producer profile to a receipt. The run reports them once, together
	// with the discarded candidates.
	Profile outcomes;
	const uint64_t failuresAtStart = allocationFailures;
	producer.requestedBatchesInFlight = pipeline.pipelineDepth;
	producer.poolBufferBytes = bytes(uint64_t(members - 1) * poolCapacity, 2 * sizeof(Record));
	producer.memberCount = members;
	producer.minJobBits = producer.maxJobBits = jobBits;
	producer.minLimbs = producer.maxLimbs = limbs;
	enum class Phase {
		Free,
		ZeroSummary,
		InitializeAudit,
		ZeroStatus,
		ZeroConstruction,
		Construct,
		Slice,
		Evaluate,
		Audit,
		ReadStatus,
		StatusReady,
		ReadSummary,
		ReadAudits,
		ReadResults,
		Done
	};
	struct Slot {
		Impl &q;
		Profile p;
		Phase phase = Phase::Free;
		cl_uint member = 0, count = 0, inputPool = 0, next = 0, resultCount = 0;
		cl_int top = 0;
		cl_mem records, nextRecords, results, numbers, ones, state, alive, status, construction,
		    sourceIds = nullptr, summary = nullptr, audits = nullptr;
		std::vector<cl_ulong> keys, auditFactors;
		std::vector<cl_uint> hostSummary;
		std::vector<Record> hostResults;
		cl_uint hostStatus[4]{}, hostConstruction[2]{};
		// The GPU stores the readbacks in the mapped host buffer of the queue. The status is at offset 0 and the
		// construction at offset 16. The summary, the audits and the results follow at the offsets below. The CPU
		// copies the data from there when it needs it.
		unsigned char *mapped = nullptr;
		size_t summaryAt = 0, auditsAt = 0, resultsAt = 0;
		explicit Slot(Impl &stream) :
		    q(stream) {}
		~Slot() { q.discardPending(); }
		bool active() const { return phase != Phase::Free; }
	};
	std::vector<std::unique_ptr<Slot>> slots;
	struct Finish {
		Impl &d;
		Profile *output;
		Profile &producer, &metrics, &completed, &outcomes;
		std::vector<std::unique_ptr<Slot>> &slots;
		std::map<cl_ulong, Source> &sources;
		uint64_t failuresAtStart;
		~Finish() {
			try {
				d.drain();
			} catch (...) {
				d.discardPending();
			}
			for (auto &s : slots) {
				try {
					s->q.drain();
				} catch (...) {
					s->q.discardPending();
				}
			}
			if (output)
				try {
					*output = completed;
					output->add(metrics);
					output->add(producer);
					output->add(outcomes);
					for (const auto &s : slots)
						output->add(s->p);
					// The output also includes the tests of batches that were not published.
					for (const auto &source : sources)
						output->add(source.second.profile);
					output->bufferBytes = d.memoryUsed;
					output->peakBufferBytes = d.memoryPeak;
					output->allocationFailures = d.allocationFailures - failuresAtStart;
				} catch (...) {
				}
		}
	} finish{*this, runProfile, producer, stageMetrics, completed, outcomes, slots, sources, failuresAtStart};
	const auto baseBuf = buffer("poolBase", bytes(limbs, 4)),
	           primBuf = buffer("poolPrimorial", bytes(limbs, 4));
	const auto initial = buffer("poolInitial", bytes(capacity, sizeof(Record))),
	           capture = buffer("poolCapture", bytes(capacity, 8));
	for (cl_uint m = 1 ; m < members ; ++m) {
		auto &pool = pools[m];
		pool.records = buffer("poolRecords" + std::to_string(m), bytes(poolCapacity, sizeof(Record)));
		pool.spare = buffer("poolSpare" + std::to_string(m), bytes(poolCapacity, sizeof(Record)));
	}

	slots.reserve(streams.size());
	for (size_t i = 0 ; i < streams.size() ; ++i) {
		auto slot = std::make_unique<Slot>(*streams[i]);
		auto &s = *slot;
		auto &q = s.q;
		s.records = q.buffer("poolInput", bytes(capacity, sizeof(Record)));
		s.nextRecords = q.buffer("poolNext", bytes(capacity, sizeof(Record)));
		s.results = q.buffer("poolResults", bytes(capacity, sizeof(Record)));
		s.numbers = q.buffer("poolNumbers", bytes(capacity, uint64_t(limbs) * 4));
		s.ones = q.buffer("poolOnes", bytes(capacity, uint64_t(limbs) * 4));
		s.state = q.buffer("poolState", bytes(capacity, uint64_t(limbs) * 4));
		s.alive = q.buffer("poolAlive", bytes(capacity, 4));
		s.status = q.buffer("poolStatus", 16);
		s.construction = q.buffer("poolConstruction", 8);
		for (const auto *name :
		    {"pool_summary_init", "pool_construct", "prime_slice", "pool_evaluate", "pool_audit"})
			q.kernel(limbs, name);
		slots.push_back(std::move(slot));
	}
	std::vector<cl_uint> packed(limbs, 0);
	mpz_export(packed.data(), nullptr, -1, 4, 0, 0, base.get_mpz_t());
	write(baseBuf, bytes(limbs, 4), packed.data(), producer);
	std::fill(packed.begin(), packed.end(), 0);
	mpz_export(packed.data(), nullptr, -1, 4, 0, 0, primorial.get_mpz_t());
	write(primBuf, bytes(limbs, 4), packed.data(), producer);
	auto activeCount = [&] {
		return std::count_if(slots.begin(), slots.end(), [](const auto &s) { return s->active(); });
	};
	// Reads the input records and the source list of a slot again after a failed check. If a record is invalid or the
	// list differs from the list in the memory of the PC, the data changed in GPU memory. If both are correct, the
	// error occurred in the kernels, in their reads, arithmetic or atomic operations.
	auto rereadSlot = [&](Slot &s) {
		std::ostringstream text;
		try {
			std::vector<Record> records(s.count);
			std::vector<cl_ulong> ids(s.keys.size());
			s.q.read(s.records, bytes(s.count, sizeof(Record)), records.data(), s.p);
			s.q.read(s.sourceIds, bytes(ids.size(), 8), ids.data(), s.p);
			uint64_t bad = 0;
			for (cl_uint i = 0 ; i < s.count ; ++i) {
				const auto &r = records[i];
				const bool listed = std::binary_search(s.keys.begin(), s.keys.end(), r.source);
				const auto found = sources.find(r.source);
				std::string why = !listed                           ? "its source is not in the list of the slot"
				    : found == sources.end()                        ? "its source has no open batch"
				    : r.identity >= found->second.receipt.counts[0] ? "its number is larger than its batch"
				    : r.length > s.member                           ? "its length is larger than the member"
				    : r.factor < pipeline.factorOrigin || r.factor - pipeline.factorOrigin >= factorCount
				    ? "its factor is not in the reservation"
				    : "";
				if (why.empty() || bad++)
					continue;
				text << ". Second read: record " << i << " (" << why << ") source " << r.source << " identity " << r.identity
				     << " length " << r.length << " factor " << r.factor;
				if (!listed) {
					// If the most similar source in the list differs in only a few bits, a bit flip is the probable
					// cause. Otherwise the value is random data.
					cl_ulong nearest = s.keys.front();
					for (auto key : s.keys)
						if (std::bitset<64>(key ^ r.source).count() < std::bitset<64>(nearest ^ r.source).count())
							nearest = key;
					text << ", the most similar source in the list is " << nearest << " (different bits: "
					     << std::bitset<64>(nearest ^ r.source).count() << ", xor 0x" << std::hex
					     << (nearest ^ r.source) << std::dec << ')';
				}
			}
			if (bad)
				text << ". " << bad << " of " << s.count << " records are incorrect in the second read";
			const auto differs = std::mismatch(ids.begin(), ids.end(), s.keys.begin()).first;
			if (differs != ids.end())
				text << ". The list of sources on the GPU is different at index " << differs - ids.begin() << ": " << *differs
				     << " instead of " << s.keys[differs - ids.begin()];
			if (!bad && differs == ids.end())
				text << ". Second read: the records and the list of sources are correct";
		} catch (const std::exception &e) {
			text << ". The second read failed: " << e.what();
		}
		return text.str();
	};
	// Creates the error for GPU data that fails a check. The parameter `check` has the form "check: values". The error
	// text contains the check, its values, the slot and the result of the second read. The run is then discarded in the
	// same way as a canceled run.
	bool dataFailed = false;
	auto dataError = [&](Slot &s, const std::string &check) {
		dataFailed = true;
		std::ostringstream text;
		text << check << " (member " << s.member << ", count " << s.count << ", " << s.keys.size() << " source keys";
		if (!s.keys.empty())
			text << ' ' << s.keys.front() << ".." << s.keys.back();
		text << ", queue " << s.q.queueId << ')' << rereadSlot(s);
		return DeviceDataError("survivor pool " + check.substr(0, check.find(": ")), text.str());
	};
	size_t serviceCursor = 0, freeCursor = 0;
	auto freeSlot = [&]() -> Slot * {
		for (size_t n = 0 ; n < slots.size() ; ++n) {
			const size_t index = (freeCursor + n) % slots.size();
			if (!slots[index]->active()) {
				return slots[index].get();
			}
		}
		return nullptr;
	};
	auto room = [&](cl_uint member, cl_uint count) {
		return member + 1 >= members ||
		    uint64_t(pools[member + 1].count) + pools[member + 1].reserved + count <= poolCapacity;
	};
	auto recordOccupancy = [&](const Pool &pool) {
		const uint64_t committed = uint64_t(pool.count) + pool.reserved;
		if (committed > poolCapacity)
			throw std::logic_error("A survivor pool contains more candidates than its capacity");
		const auto member = static_cast<size_t>(&pool - pools.data());
		if (member < poolWaiting.size()) poolWaiting[member].store(pool.count, std::memory_order_relaxed);
		producer.poolMaxCount = std::max(producer.poolMaxCount, uint64_t(pool.count));
		producer.poolMaxReserved = std::max(producer.poolMaxReserved, uint64_t(pool.reserved));
		producer.poolMaxCommitted = std::max(producer.poolMaxCommitted, committed);
	};
	// Counts by length the results of batches that are not published because of a cancellation or a data error.
	auto dropResults = [&](const Receipt &receipt) {
		for (const auto &result : receipt.results)
			++producer.discardedResultsByLength[std::min<size_t>(result.primeCount, producer.discardedResultsByLength.size() - 1)];
	};
	auto lastPublication = Clock::now();
	uint64_t lastAllocations = allocations;
	auto publish = [&](cl_ulong id) {
		auto found = sources.find(id);
		if (found == sources.end() || found->second.remaining)
			throw std::logic_error("A batch was published before all its tests were complete");
		auto &source = found->second;
		drain();
		source.profile.add(stageMetrics);
		stageMetrics = {};
		source.profile.add(producer);
		producer = {};
		producer.requestedBatchesInFlight = pipeline.pipelineDepth;
		++source.profile.batches;
		source.profile.candidates += source.receipt.counts[0];
		source.profile.maxBatch = source.receipt.counts[0];
		source.profile.requestedBatchesInFlight = pipeline.pipelineDepth;
		source.profile.memberCount = members;
		source.profile.minJobBits = source.profile.maxJobBits = jobBits;
		source.profile.minLimbs = source.profile.maxLimbs = limbs;
		source.profile.hostSeconds = elapsed(lastPublication);
		source.profile.bufferBytes = memoryUsed;
		source.profile.peakBufferBytes = memoryPeak;
		source.profile.bufferAllocations = allocations - lastAllocations;
		reportedAllocations = lastAllocations = allocations;
		source.receipt.profile = source.profile;
		completed.add(source.profile);
		source.profile = {};
		if (!cancelled())
			consume(source.receipt);
		else
			dropResults(source.receipt);
		sources.erase(found);
		lastPublication = Clock::now();
	};
	auto prepare = [&](Slot &s, cl_uint member, cl_uint count, const std::vector<cl_ulong> &keys) {
		auto &q = s.q;
		s.member = member;
		s.count = count;
		s.keys = keys;
		s.next = s.resultCount = 0;
		s.hostResults.clear();
		if (keys.size() > UINT32_MAX)
			throw std::invalid_argument("The list of sources of a survivor pool is too long for the kernel");
		const cl_uint keyCount = static_cast<cl_uint>(keys.size());
		if (!keyCount)
			throw std::logic_error("The list of sources of a survivor pool is empty");
		s.sourceIds = q.buffer("poolSourceIds", bytes(keyCount, 8));
		s.summary = q.buffer("poolSummary", bytes(keyCount, uint64_t(members + 4) * 4));
		s.audits = q.buffer("poolAudits", bytes(keyCount, 8));
		s.hostSummary.assign(size_t(keyCount) * (members + 4), 0);
		s.auditFactors.assign(keyCount, 0);
		s.summaryAt = 32;
		s.auditsAt = (s.summaryAt + bytes(bytes(keyCount, members + 4), 4) + 7) & ~size_t(7);
		s.resultsAt = s.auditsAt + bytes(keyCount, 8);
		s.mapped = q.mappedHost(s.resultsAt + bytes(count, sizeof(Record)));
		q.write(s.sourceIds, bytes(keyCount, 8), s.keys.data(), s.p);
		if (member + 1 < members) {
			if (!room(member, count))
				throw std::logic_error("The next survivor pool does not have sufficient space");
			pools[member + 1].reserved += count;
			recordOccupancy(pools[member + 1]);
		}
		freeCursor = q.queueId % slots.size();
		s.phase = Phase::ZeroSummary;
		producer.maxBatchesInFlight = std::max(producer.maxBatchesInFlight, uint64_t(activeCount()));
		++s.p.poolDispatches;
		s.p.poolDispatchesByMember[member]++;
		s.p.poolCandidatesByMember[member] += count;
	};
	auto complete = [&](Slot &s) {
		const auto begin = Clock::now();
		if (s.inputPool) {
			auto &pool = pools[s.inputPool];
			for (size_t k = 0 ; k < s.keys.size() ; ++k) {
				const cl_uint consumed = s.hostSummary[k * (members + 4)];
				if (!consumed)
					continue;
				auto &n = pool.sources.at(s.keys[k]);
				if (consumed > n)
					throw dataError(s, "source count underflow: source " + std::to_string(s.keys[k]) + " consumed " + std::to_string(consumed) + " of " + std::to_string(n) + " waiting");
				n -= consumed;
				if (!n)
					pool.sources.erase(s.keys[k]);
			}
		}
		uint64_t inputs = 0, continuations = 0, terminals = 0, inputSources = 0;
		std::vector<cl_ulong> done;
		for (size_t k = 0 ; k < s.keys.size() ; ++k) {
			const auto *row = s.hostSummary.data() + k * (members + 4);
			if (!row[0])
				continue;
			auto found = sources.find(s.keys[k]);
			if (found == sources.end())
				throw dataError(s, "unknown original source: source " + std::to_string(s.keys[k]) + " has " + std::to_string(row[0]) + " inputs but no open batch");
			auto &source = found->second;
			++inputSources;
			inputs += row[0];
			continuations += row[1];
			terminals += row[2];
			if (uint64_t(row[1]) + row[2] != row[0] || row[2] > source.remaining)
				throw dataError(s, "terminal accounting invalid: source " + std::to_string(s.keys[k]) + " inputs " + std::to_string(row[0]) + ", continuations " + std::to_string(row[1]) + ", terminals " + std::to_string(row[2]) + ", remaining " + std::to_string(source.remaining));
			source.profile.activeByMember[s.member] += row[0];
			source.profile.memberTests += row[0];
			for (cl_uint n = 1 ; n <= members ; ++n)
				source.receipt.counts[n] += row[3 + n];
			if (row[3] != ~0u) {
				if (row[3] >= source.receipt.counts[0])
					throw dataError(s, "invalid audit candidate: source " + std::to_string(s.keys[k]) + " identity " + std::to_string(row[3]) + " of " + std::to_string(source.receipt.counts[0]) + " candidates");
				auto existing = std::find_if(source.receipt.rejections.begin(), source.receipt.rejections.end(),
				    [&](const Rejection &r) { return r.member == s.member; });
				if (existing == source.receipt.rejections.end())
					source.receipt.rejections.push_back({s.auditFactors[k], s.member});
			}
			source.remaining -= row[2];
			if (!source.remaining)
				done.push_back(s.keys[k]);
		}
		if (s.member && inputSources > 1)
			++s.p.poolMergedDispatches;
		if (inputs != s.count || continuations != s.next || terminals + s.next != s.count)
			throw dataError(s, "summary conservation failed: summaries count " + std::to_string(inputs) + " inputs, " + std::to_string(continuations) + " continuations, " + std::to_string(terminals) + " terminals; status counts " + std::to_string(s.next) + " continuations");
		for (size_t i = 0 ; i < s.hostResults.size() ; ++i) {
			const auto &result = s.hostResults[i];
			auto found = sources.find(result.source);
			const char *why = found == sources.end()                 ? "its source has no open batch"
			    : result.identity >= found->second.receipt.counts[0] ? "its number is larger than its batch"
			    : result.length < minimum || result.length > members ? "its length is not between the minimum and the number of members"
			    : result.factor < pipeline.factorOrigin || result.factor - pipeline.factorOrigin >= factorCount
			    ? "its factor is not in the reservation"
			    : nullptr;
			if (why)
				throw dataError(s, "invalid terminal result " + std::to_string(i) + " of " + std::to_string(s.hostResults.size()) + " (" + why + "): source " + std::to_string(result.source) + " identity " + std::to_string(result.identity) + " length " + std::to_string(result.length) + " factor " + std::to_string(result.factor));
			found->second.receipt.results.push_back({result.factor, result.length});
		}
		// Counts the tests and passes of this dispatch only after its data passed the checks above.
		outcomes.testedByMember[s.member] += inputs;
		for (size_t k = 0 ; k < s.keys.size() ; ++k)
			for (cl_uint n = 1 ; n <= members ; ++n)
				outcomes.passedByMember[s.member] += s.hostSummary[k * (members + 4) + 3 + n];
		if (s.member + 1 < members) {
			auto &dest = pools[s.member + 1];
			if (dest.reserved < s.count)
				throw std::logic_error("A survivor pool has less reserved space than the test needs");
			dest.reserved -= s.count;
			if (s.next) {
				if (uint64_t(dest.count) + s.next > poolCapacity)
					throw std::logic_error("The candidates do not fit in the survivor pool");
				if (!dest.count)
					dest.since = Clock::now();
				launch(limbs, "pool_copy", s.next, producer, producer.poolSeconds, s.nextRecords,
				    cl_uint(0), dest.records, dest.count, s.next);
				drain();
				++producer.poolCopies;
				producer.poolCopyBytes += bytes(s.next, sizeof(Record));
				producer.poolInputCandidates += s.next;
				for (size_t k = 0 ; k < s.keys.size() ; ++k) {
					cl_uint n = s.hostSummary[k * (members + 4) + 1];
					if (n)
						dest.sources[s.keys[k]] += n;
				}
				dest.count += s.next;
			}
			recordOccupancy(dest);
		}
		stageMetrics.add(s.p);
		s.p = {};
		s.phase = Phase::Free;
		s.inputPool = 0;
		producer.poolCoordinatorSeconds += elapsed(begin);
		for (auto id : done)
			publish(id);
	};
	auto advance = [&](Slot &s) {
		if (!s.active() || !s.q.ready())
			return false;
		auto &q = s.q;
		auto &p = s.p;
		q.drain();
		bool boundary = false;
		const cl_uint keyCount = s.keys.size(), stride = members + 4;
		while (q.pending.size() < q.commandWindow && !boundary && !cancelled())
			switch (s.phase) {
				case Phase::ZeroSummary:
					q.zero(s.summary, bytes(keyCount, uint64_t(stride) * 4), p);
					s.phase = Phase::InitializeAudit;
					break;
				case Phase::InitializeAudit:
					q.launch(limbs, "pool_summary_init", keyCount, p, p.poolSeconds, s.summary, keyCount,
					    stride);
					s.phase = Phase::ZeroStatus;
					break;
				case Phase::ZeroStatus:
					q.zero(s.status, 16, p);
					s.phase = Phase::ZeroConstruction;
					break;
				case Phase::ZeroConstruction:
					q.zero(s.construction, 8, p);
					s.phase = Phase::Construct;
					break;
				case Phase::Construct:
					q.launch(limbs, "pool_construct", s.count, p, p.constructSeconds, baseBuf, primBuf,
					    s.records, cl_ulong(offsets[s.member]), s.numbers, s.ones, s.state, s.alive, s.count,
					    s.construction);
					s.top = int(jobBits) - 1; // Higher exponent bits are zero for every candidate
					s.phase = Phase::Slice;
					break;
				case Phase::Slice: {
					cl_int bottom = std::max(0, s.top - int(pipeline.exponentBits) + 1);
					q.launch(limbs, "prime_slice", s.count, p, p.primeSeconds, s.numbers, s.state, s.alive,
					    s.count, s.top, bottom);
					s.top = bottom - 1;
					if (s.top < 0)
						s.phase = Phase::Evaluate;
					break;
				}
				case Phase::Evaluate:
					q.launch(limbs, "pool_evaluate", s.count, p, p.compactSeconds, s.state, s.ones,
					    s.records, s.nextRecords, s.results, s.count, s.member, members,
					    cl_uint(mandatory[s.member]), minimum, target, s.sourceIds, keyCount, s.summary,
					    s.status);
					s.phase = Phase::Audit;
					break;
				case Phase::Audit:
					q.launch(limbs, "pool_audit", s.count, p, p.poolSeconds, s.records, s.count, members,
					    s.sourceIds, keyCount, s.summary, s.audits);
					s.phase = Phase::ReadStatus;
					break;
				case Phase::ReadStatus:
					q.readAsync(s.status, 16, s.mapped, p);
					s.phase = Phase::StatusReady;
					boundary = true;
					break;
				case Phase::StatusReady:
					std::memcpy(s.hostStatus, s.mapped, 16);
					if (s.hostStatus[3] || s.hostStatus[0] > s.count || s.hostStatus[1] > s.count) {
						// pool_evaluate: [0] continuations, [1] results, [2] unused, [3] flags (4: unlisted source).
						std::string failed;
						if (s.hostStatus[3] & 4u)
							failed += ", a record's source is not in the slot's list";
						if (s.hostStatus[3] & ~4u)
							failed += ", unknown flags";
						if (s.hostStatus[0] > s.count)
							failed += ", continuations above count";
						if (s.hostStatus[1] > s.count)
							failed += ", results above count";
						throw dataError(s, "invalid stage status (" + failed.substr(2) + "): continuations " + std::to_string(s.hostStatus[0]) + ", results " + std::to_string(s.hostStatus[1]) + ", unused " + std::to_string(s.hostStatus[2]) + ", flags " + std::to_string(s.hostStatus[3]));
					}
					s.next = s.hostStatus[0];
					s.resultCount = s.hostStatus[1];
					s.hostResults.resize(s.resultCount);
					q.readAsync(s.construction, 8, s.mapped + 16, p);
					s.phase = Phase::ReadSummary;
					break;
				case Phase::ReadSummary:
					q.readAsync(s.summary, bytes(keyCount, uint64_t(stride) * 4),
					    s.mapped + s.summaryAt, p);
					s.phase = Phase::ReadAudits;
					break;
				case Phase::ReadAudits:
					q.readAsync(s.audits, bytes(keyCount, 8),
					    s.mapped + s.auditsAt, p);
					s.phase = Phase::ReadResults;
					break;
				case Phase::ReadResults:
					if (s.resultCount)
						q.readAsync(s.results, bytes(s.resultCount, sizeof(Record)),
						    s.mapped + s.resultsAt, p);
					s.phase = Phase::Done;
					boundary = true;
					break;
				case Phase::Done:
					std::memcpy(s.hostConstruction, s.mapped + 16, 8);
					std::memcpy(s.hostSummary.data(), s.mapped + s.summaryAt, bytes(keyCount, uint64_t(stride) * 4));
					std::memcpy(s.auditFactors.data(), s.mapped + s.auditsAt, bytes(keyCount, 8));
					if (s.resultCount)
						std::memcpy(s.hostResults.data(), s.mapped + s.resultsAt, bytes(s.resultCount, sizeof(Record)));
					p.mappedReadbacks += s.resultCount ? 5 : 4;
					if (s.hostConstruction[1])
						throw dataError(s, "construction overflow/parity error: status " + std::to_string(s.hostConstruction[0]) + ", flags " + std::to_string(s.hostConstruction[1]));
					complete(s);
					return true;
				default:
					throw std::logic_error("A slot of the survivor pools is in an unknown phase");
			}
		if (!q.pending.empty())
			q.flush(p);
		return true;
	};
	auto progress = [&] {
		bool made = false;
		const size_t first = serviceCursor;
		serviceCursor = (serviceCursor + 1) % slots.size();
		for (size_t n = 0 ; n < slots.size() && !cancelled() ; ++n)
			made |= advance(*slots[(first + n) % slots.size()]);
		return made;
	};
	auto dispatchPool = [&](bool end, bool pressure) {
		bool made = false;
		while (auto *s = freeSlot()) {
			cl_uint chosen = 0;
			unsigned reason = 0;
			// The loop starts with the last member, because each test moves candidates to the survivor pool of the next
			// member. With the reserved space in that pool, all survivor pools become empty after a limited number of
			// tests, even with only one slot.
			for (cl_uint m = members - 1 ; m > 0 ; --m) {
				auto &pool = pools[m];
				if (!pool.count)
					continue;
				cl_uint n = std::min(capacity, pool.count);
				if (!room(m, n))
					continue;
				bool aged = m > 1 && pipeline.poolLateMaxAgeMs
				    ? elapsed(pool.since) * 1000 >= *pipeline.poolLateMaxAgeMs
				    : pipeline.poolMaxAgeMs && elapsed(pool.since) * 1000 >= pipeline.poolMaxAgeMs;
				if (pool.count >= poolTarget || aged || end || pressure) {
					chosen = m;
					reason = pool.count >= poolTarget ? 1 : aged ? 2
					    : end                                    ? 3
					                                             : 4;
					break;
				}
			}
			if (!chosen)
				break;
			auto &pool = pools[chosen];
			cl_uint take = std::min(capacity, pool.count);
			std::vector<cl_ulong> keys;
			for (const auto &source : pool.sources)
				keys.push_back(source.first);
			producer.poolMaxAgeSeconds = std::max(producer.poolMaxAgeSeconds, elapsed(pool.since));
			if (reason == 1)
				++producer.poolFullFlushes;
			else if (reason == 2)
				++producer.poolAgeFlushes;
			else if (reason == 3)
				++producer.poolEndFlushes;
			else
				++producer.poolPressureFlushes;
			launch(limbs, "pool_copy", take, producer, producer.poolSeconds, pool.records, cl_uint(0),
			    s->records, cl_uint(0), take);
			const cl_uint remainder = pool.count - take;
			if (remainder)
				launch(limbs, "pool_copy", remainder, producer, producer.poolSeconds, pool.records, take,
				    pool.spare, cl_uint(0), remainder);
			drain();
			producer.poolCopies += 1 + uint64_t(remainder != 0);
			producer.poolCopyBytes += bytes(pool.count, sizeof(Record));
			producer.poolOutputCandidates += take;
			std::swap(pool.records, pool.spare);
			pool.count = remainder;
			recordOccupancy(pool);
			s->inputPool = chosen;
			prepare(*s, chosen, take, keys);
			advance(*s);
			made = true;
		}
		return made;
	};
	auto wait = [&] {
		waitForCompletion(producer, cancelled, [&] {
			return std::any_of(slots.begin(), slots.end(),
			    [](const auto &s) { return s->active() && s->q.ready(); });
		});
		if (!cancelled())
			progress();
	};
	cl_uint initialCount = 0;
	cl_ulong initialId = 0;
	auto initialSince = Clock::now();
	// A canceled reservation discards the candidates in the reservoir, in the survivor pools and in tests, and the
	// results of unpublished batches. Each candidate in a survivor pool or in a test belongs to an unpublished batch.
	// The number of these candidates must therefore be equal to the sum of the remaining candidates of these batches. A
	// data error discards the same data, but then the numbers are not compared, because they can be incorrect.
	struct Discards {
		const std::function<bool()> &cancelled;
		const bool &dataFailed;
		std::vector<Pool> &pools;
		std::vector<std::unique_ptr<Slot>> &slots;
		std::map<cl_ulong, Source> &sources;
		cl_uint &initialCount;
		Profile &producer;
		const std::function<void(const Receipt &)> &dropResults;
		~Discards() {
			try {
				if (!dataFailed && !cancelled())
					return;
				uint64_t held = 0, remaining = 0;
				for (size_t m = 1 ; m < pools.size() ; ++m) {
					producer.discardedWaitingByMember[m] += pools[m].count;
					held += pools[m].count;
				}
				for (const auto &s : slots)
					if (s->active()) {
						producer.discardedTestingByMember[s->member] += s->count;
						held += s->count;
					}
				producer.discardedWaitingByMember[0] += initialCount;
				for (const auto &source : sources) {
					remaining += source.second.remaining;
					dropResults(source.second.receipt);
				}
				if (dataFailed)
					++producer.discardErrors;
				else {
					++producer.discardEvents;
					if (held != remaining)
						++producer.discardMismatches;
				}
			} catch (...) {
			}
		}
	};
	const std::function<void(const Receipt &)> drop = dropResults;
	Discards discards{cancelled, dataFailed, pools, slots, sources, initialCount, producer, drop};
	auto submitInitial = [&](bool aged) {
		while (!cancelled()) {
			progress();
			dispatchPool(false, false);
			if (auto *s = freeSlot(); s && room(0, initialCount)) {
				Source source;
				source.remaining = initialCount;
				source.receipt.batch = initialId;
				source.receipt.slot = s->q.queueId - 1;
				source.receipt.counts.resize(members + 1);
				source.receipt.counts[0] = initialCount;
				source.profile.maxReservoirCount = initialCount;
				source.profile.maxReservoirAgeSeconds = elapsed(initialSince);
				if (aged)
					++source.profile.reservoirAgeDrains;
				if (initialCount == capacity)
					++source.profile.reservoirFullBatches;
				else
					++source.profile.reservoirPartialBatches;
				if (pipeline.captureSieve) {
					source.receipt.sieveFactors.resize(initialCount);
					launch(limbs, "pool_capture", initialCount, producer, producer.poolSeconds, initial,
					    capture, initialCount);
					read(capture, bytes(initialCount, 8), source.receipt.sieveFactors.data(), producer);
				}
				launch(limbs, "pool_copy", initialCount, producer, producer.poolSeconds, initial,
				    cl_uint(0), s->records, cl_uint(0), initialCount);
				drain();
				++producer.poolCopies;
				producer.poolCopyBytes += bytes(initialCount, sizeof(Record));
				sources.emplace(initialId, std::move(source));
				prepare(*s, 0, initialCount, {initialId});
				advance(*s);
				initialCount = 0;
				return;
			}
			auto pressure = Clock::now();
			if (!dispatchPool(false, true)) {
				if (!activeCount())
					throw std::logic_error("The survivor pools are full, and no test runs");
				wait();
			}
			producer.poolBackpressureSeconds += elapsed(pressure);
		}
	};
	auto service = [&] {
		progress();
		dispatchPool(false, false);
	};
	std::shared_ptr<BucketSieve> sieve = std::move(ahead);
	if (sieve) {
		sieve->adopt(producer, cancelled, service);
		++producer.sievedAhead;
	} else
		sieve = std::make_shared<BucketSieve>(*this, limbs, offsets, factorCount, base, primorial, &producer, cancelled, service);
	// If nextReservation is set, the sieve of the next reservation (nextSieve) starts when this reservation is
	// completely sieved. It uses the same sieve queue and segment ring, while the tests of this reservation continue.
	// The candidates of both reservations must have the same width. Otherwise the next run sieves its reservation from
	// the beginning.
	bool handed = !nextReservation;
	auto handOver = [&] {
		if (handed || cancelled() || !sieve->sieved())
			return;
		mpz_class nextBase;
		std::function<bool()> nextCancelled;
		if (!nextReservation(nextBase, nextCancelled))
			return;
		handed = true;
		auto wide = [](uint64_t value) {
			mpz_class n;
			mpz_import(n.get_mpz_t(), 1, -1, 8, 0, 0, &value);
			return n;
		};
		const mpz_class maximum = nextBase + primorial * wide(pipeline.factorOrigin + factorCount - 1) + wide(offsets.back());
		if (nextBase <= 1 || mpz_even_p(nextBase.get_mpz_t()) || mpz_sizeinbase(maximum.get_mpz_t(), 2) != jobBits)
			return;
		sieve->handOver();
		nextSieve = std::make_shared<BucketSieve>(*this, limbs, offsets, factorCount, nextBase, primorial, nullptr,
		    [stopped = false, nextCancelled]() mutable { return stopped = stopped || nextCancelled(); }, [] {}, sieve.get());
		sieve->successor = nextSieve.get();
	};
	SieveSegment segment;
	while (true) {
		if (cancelled()) return;
		progress();
		dispatchPool(false, false);
		if (initialCount && pipeline.reservoirMaxAgeMs && elapsed(initialSince) * 1000 >= pipeline.reservoirMaxAgeMs)
			submitInitial(true);
		if (cancelled()) return;
		handOver();
		if (!sieve->next(segment)) break;
		const cl_ulong origin = segment.origin;
		const cl_uint span = segment.span, candidates = segment.count;
		const cl_mem sieveFactors = segment.factors;
		producer.sievePositions += span;
		for (cl_uint begin = 0 ; begin < candidates ; ) {
			if (cancelled())
				return;
			if (!initialCount) {
				initialId = ++nextBatchId;
				initialSince = Clock::now();
			}
			cl_uint take = std::min(capacity - initialCount, candidates - begin);
			launch(limbs, "pool_initial", take, producer, producer.reservoirSeconds, sieveFactors, begin,
			    origin, initial, initialCount, take, initialId);
			initialCount += take;
			begin += take;
			++producer.reservoirAppends;
			producer.reservoirCandidates += take;
			if (initialCount == capacity)
				submitInitial(false);
			progress();
			dispatchPool(false, false);
		}
	}
	if (cancelled())
		return;
	if (initialCount)
		submitInitial(false);
	while (!cancelled()) {
		handOver();
		progress();
		dispatchPool(true, true);
		if (!activeCount()) {
			bool remaining = false;
			for (cl_uint m = 1 ; m < members ; ++m)
				remaining |= pools[m].count != 0;
			if (!remaining)
				break;
			throw std::logic_error("The survivor pools are not empty at the end, and no test runs");
		}
		wait();
	}
	if (cancelled())
		return;
	if (!sources.empty())
		throw std::logic_error("A batch did not become complete in the survivor pools");
	drain();
	// Adds the work that the sieve completed before this run adopted it.
	producer.add(sieve->own);
	sieve->own = {};
	stageMetrics.add(producer);
	producer = {};
	if (stageMetrics.sievePositions || stageMetrics.dispatches || stageMetrics.poolDispatches ||
	    stageMetrics.poolBufferBytes) {
		Receipt empty;
		empty.counts.resize(members + 1);
		empty.profile = stageMetrics;
		completed.add(stageMetrics);
		stageMetrics = {};
		if (!cancelled())
			consume(empty);
	}
	sieve->kept = !cancelled();
}

void Device::runPipeline(const mpz_class &base, const mpz_class &primorial, uint64_t factorCount,
    const std::vector<uint64_t> &offsets, const std::vector<bool> &mandatory,
    uint32_t minimum, uint32_t target, const std::function<bool()> &cancelRequested,
    const std::function<void(const Receipt &)> &consumer, Profile *runProfile, const NextReservation &next) {
	auto &d = *impl_;
	std::lock_guard<std::mutex> lock(d.mutex);
	if (runProfile) *runProfile = {};
	bool stopped = false; // A cancellation is permanent, even if the request ends
	auto cancelled = [&] {
		return stopped = stopped || cancelRequested();
	};
	struct FinalResources {
		Impl &d;
		Profile *p;
		uint64_t failures;
		~FinalResources() {
			if (!p) return;
			p->bufferBytes = d.memoryUsed;
			p->peakBufferBytes = d.memoryPeak;
			p->allocationFailures = d.allocationFailures - failures;
		}
	} finalResources{d, runProfile, d.allocationFailures};
	if (!d.configured) throw std::logic_error("The GPU pipeline is not configured");
	if (d.table.active && primorial != d.table.primorial) throw std::invalid_argument("The job and the prime table on the GPU have different primorials (setPrimorial)");
	if (base <= 1 || mpz_even_p(base.get_mpz_t()) || primorial <= 0 || mpz_odd_p(primorial.get_mpz_t()) ||
	    !factorCount || offsets.empty() || offsets.size() > 64 || offsets.size() != mandatory.size() ||
	    offsets[0] || !minimum || minimum > target || target > offsets.size())
		throw std::invalid_argument("The job, the pattern or the minimum length for the GPU is invalid");
	for (size_t i = 0 ; i < offsets.size() ; ++i)
		if ((offsets[i] & 1) || (i && offsets[i] < offsets[i - 1])) throw std::invalid_argument("The offsets of the pattern are invalid");
	auto wide = [](uint64_t value) {
		mpz_class n;
		mpz_import(n.get_mpz_t(), 1, -1, 8, 0, 0, &value);
		return n;
	};
	if (factorCount > UINT64_MAX - d.pipeline.factorOrigin) throw std::invalid_argument("The reservation is too large for 64 bits");
	const uint64_t factorEnd = d.pipeline.factorOrigin + factorCount;
	validateSieveOptions(d.pipeline);
	mpz_class maximum = base + primorial * wide(factorEnd - 1) + wide(offsets.back());
	if (mpz_sizeinbase(maximum.get_mpz_t(), 2) > maxBits) throw std::invalid_argument("The GPU supports candidates of up to 4096 bits");
	unsigned limbs = arithmeticLimbs(mpz_sizeinbase(maximum.get_mpz_t(), 2));
	d.useBits(limbs, mpz_sizeinbase(maximum.get_mpz_t(), 2));
	d.buildAhead(mpz_sizeinbase(maximum.get_mpz_t(), 2));
	if (mpz_sizeinbase(primorial.get_mpz_t(), 2) > limbs * 32) throw std::invalid_argument("The primorial is larger than the candidates of the job");
	d.runPooled(base, primorial, factorCount, offsets, mandatory, minimum, target, cancelled, consumer,
	    runProfile, limbs, static_cast<unsigned>(mpz_sizeinbase(maximum.get_mpz_t(), 2)), next);
}

void Device::discardNext() {
	auto &d = *impl_;
	std::lock_guard<std::mutex> lock(d.mutex);
	d.nextSieve.reset();
}
}
