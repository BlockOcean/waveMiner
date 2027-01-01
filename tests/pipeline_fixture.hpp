// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

#pragma once
#include "OpenCL.hpp"
#include <algorithm>
#include <chrono>
#include <iostream>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>
#include <thread>

static void require(bool value, const std::string &message) {
	if (!value)
		throw std::runtime_error(message);
}
static mpz_class wide(uint64_t value) {
	mpz_class n;
	mpz_import(n.get_mpz_t(), 1, -1, sizeof(value), 0, 0, &value);
	return n;
}
static bool prime(const mpz_class &n) {
	mpz_class r, e = n - 1, two = 2;
	mpz_powm(r.get_mpz_t(), two.get_mpz_t(), e.get_mpz_t(), n.get_mpz_t());
	return r == 1;
}
struct Job {
	std::string name;
	mpz_class base = 3, step = 2;
	uint64_t count = 0;
	std::vector<uint64_t> offsets{0, 0, 0};
	std::vector<bool> mandatory{true, true, true};
	unsigned minimum = 1;
	std::vector<uint32_t> primes;
};
struct Oracle {
	std::vector<uint64_t> counts;
	std::array<uint64_t, 64> active{}, passed{};
	std::map<uint64_t, uint32_t> results;
	std::set<unsigned> rejected;
};
static Oracle oracle(const Job &job, const std::vector<uint64_t> &factors) {
	Oracle o;
	o.counts.resize(job.offsets.size() + 1);
	for (auto f : factors) {
		++o.counts[0];
		unsigned length = 0;
		for (unsigned m = 0 ; m < job.offsets.size() ; ++m) {
			++o.active[m];
			if (prime(job.base + job.step * wide(f) + wide(job.offsets[m]))) {
				++o.counts[++length];
				++o.passed[m];
			} else {
				o.rejected.insert(m);
				if (!m || job.mandatory[m] || length + job.offsets.size() - m - 1 < job.minimum)
					break;
			}
		}
		if (length >= job.minimum)
			o.results.emplace(f, length);
	}
	return o;
}
static OpenCL::Profile check(OpenCL::Device &engine, Job job, OpenCL::PipelineOptions options,
    bool merge = false, unsigned delay = 0) {
	options.captureSieve = true;
	std::vector<uint32_t> inverses;
	for (auto p : job.primes) {
		mpz_class inverse, modulus = p;
		require(mpz_invert(inverse.get_mpz_t(), job.step.get_mpz_t(), modulus.get_mpz_t()),
		    "Fixture inverse unavailable");
		inverses.push_back(inverse.get_ui());
	}
	engine.configurePipeline(job.primes, inverses, options);
	std::set<uint64_t> seen, batches;
	std::map<uint64_t, uint32_t> results;
	std::vector<uint64_t> totals(job.offsets.size() + 1);
	std::array<uint64_t, 64> activity{};
	OpenCL::Profile p;
	OpenCL::Profile published;
	engine.runPipeline(
	    job.base, job.step, job.count, job.offsets, job.mandatory, job.minimum, job.offsets.size(),
	    [] { return false; },
	    [&](const auto &receipt) {
		    published.add(receipt.profile);
		    require(receipt.counts.size() == totals.size(), "Wrong source receipt tuple width");
		    for (size_t i = 0 ; i < totals.size() ; ++i)
			    totals[i] += receipt.counts[i];
		    if (!receipt.counts[0])
			    return;
		    require(batches.insert(receipt.batch).second, "Duplicate original batch publication");
		    require(receipt.slot < options.pipelineDepth, "Invalid original slot");
		    require(receipt.sieveFactors.size() == receipt.counts[0], "Original candidate capture lost");
		    for (auto f : receipt.sieveFactors)
			    require(f >= options.factorOrigin && f - options.factorOrigin < job.count &&
			            seen.insert(f).second,
			        "Lost/duplicated source candidate");
		    auto expected = oracle(job, receipt.sieveFactors);
		    require(receipt.counts == expected.counts, "Original-batch success counters disagree with GMP");
		    std::map<uint64_t, uint32_t> batchResults;
		    for (const auto &result : receipt.results) {
			    require(batchResults.emplace(result.factor, result.primeCount).second,
			        "Duplicate source result");
			    require(results.emplace(result.factor, result.primeCount).second, "Duplicate global result");
		    }
		    require(batchResults == expected.results, "Original-batch complete results disagree with GMP");
		    std::set<unsigned> audited;
		    for (auto audit : receipt.rejections) {
			    require(expected.rejected.count(audit.member) && audited.insert(audit.member).second,
			        "Duplicate/invalid original audit member");
			    require(std::find(receipt.sieveFactors.begin(), receipt.sieveFactors.end(), audit.factor) !=
			            receipt.sieveFactors.end(),
			        "Audit lost source batch");
			    require(!prime(job.base + job.step * wide(audit.factor) + wide(job.offsets[audit.member])),
			        "GPU rejection audit failed GMP");
		    }
		    require(audited == expected.rejected, "Rejection audit coverage weakened by pooling");
		    for (unsigned m = 0 ; m < 64 ; ++m)
			    activity[m] += expected.active[m];
		    if (delay)
			    std::this_thread::sleep_for(std::chrono::milliseconds(delay));
	    },
	    &p);
	std::vector<uint64_t> factors;
	for (uint64_t i = 0 ; i < job.count ; ++i) {
		auto f = options.factorOrigin + i;
		bool reject = false;
		for (auto p : job.primes)
			for (auto offset : job.offsets) {
				mpz_class n = job.base + job.step * wide(f) + wide(offset);
				if (mpz_divisible_ui_p(n.get_mpz_t(), p))
					reject = true;
			}
		if (!reject)
			factors.push_back(f);
	}
	auto expected = oracle(job, factors);
	require(seen == std::set<uint64_t>(factors.begin(), factors.end()) && totals == expected.counts && results == expected.results,
	    "Whole reservation differs from independent GMP");
	require(p.activeByMember == expected.active &&
	        p.memberTests == std::accumulate(expected.active.begin(), expected.active.end(), uint64_t(0)),
	    "Physical progressive tests disagree with GMP");
	require(p.batches == batches.size() && p.candidates == factors.size(),
	    "Original batch accounting incorrect");
	require(p.preparedPositions == published.preparedPositions && p.sievePositions == published.sievePositions &&
	        p.nearFillSeconds == published.nearFillSeconds,
	    "Preparation/consumption accounting was lost or credited more than once across receipt resets");
	require(p.maxInFlight <= options.commandWindow, "Command window exceeded");
	require(p.mappedReadbacks || !p.poolDispatches,
	    "Mapped status requested but no readback used the mapped host buffer");
	require(p.maxPrpCount <= options.batchSize &&
	        (options.reservoirMaxAgeMs ||
	            p.maxPrpCount == std::min<uint64_t>(factors.size(), options.batchSize)),
	    "Physical batch capacity changed");
	{
		const uint64_t capacity = options.poolCapacity ? options.poolCapacity : options.batchSize * (options.pipelineDepth <= 2 ? 2 : uint64_t(options.pipelineDepth) + 1);
		require(bool(p.poolDispatches) == !factors.empty() && p.poolBufferBytes &&
		        p.poolMaxCount <= capacity && p.poolMaxReserved <= capacity &&
		        p.poolMaxCommitted <= capacity,
		    "Missing/unbounded pool evidence");
		require(p.poolInputCandidates == p.poolOutputCandidates, "Pool continuations not completely drained");
		require(p.poolCandidatesByMember == expected.active, "Pooled physical stage counts disagree with GMP");
		require(p.testedByMember == expected.active && p.passedByMember == expected.passed,
		    "Per-member tests and passes disagree with GMP");
		if (merge)
			require(p.poolMergedDispatches > 0,
			    "One-slot fixture never physically merged different original batches");
	}
	std::cout << "PASS pipeline " << job.name << " slots=" << options.pipelineDepth
	          << " batch=" << options.batchSize
	          << " batches=" << p.batches << " candidates=" << p.candidates
	          << " physical_tests=" << p.memberTests << " achieved_slots=" << p.maxBatchesInFlight
	          << " max_prp=" << p.maxPrpCount << " merged=" << p.poolMergedDispatches << '\n';
	return p;
}
[[maybe_unused]] static void lifecycle(OpenCL::Device &engine, OpenCL::PipelineOptions options) {
	options.batchSize = 7;
	options.poolCapacity = 14;
	options.poolTargetFill = 7;
	options.poolMaxAgeMs = 0;
	options.segmentBits = 5;
	bool occupied = false;
	double maxDrain = 0;
	uint64_t discarded = 0;
	for (unsigned boundary = 1 ; boundary < 1200 && !occupied ; ++boundary) {
		engine.configurePipeline({}, {}, options);
		unsigned probes = 0, receipts = 0;
		bool invalid = false;
		OpenCL::Profile p;
		auto start = std::chrono::steady_clock::now();
		engine.runPipeline(
		    3, 2, 49, {0, 0, 0, 0}, {true, true, true, true}, 1, 4,
		    [&] {
			    if (++probes >= boundary) {
				    if (!invalid)
					    start = std::chrono::steady_clock::now();
				    invalid = true;
			    }
			    return invalid;
		    },
		    [&](const auto &) {
			    require(!invalid, "Stale cancellation publication");
			    ++receipts;
		    },
		    &p);
		if (invalid)
			maxDrain = std::max(
			    maxDrain,
			    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
		occupied = invalid && !receipts && p.poolInputCandidates > p.poolOutputCandidates;
		{
			// The canceled reservation must count as one discard. The candidates in the survivor pools and in the
			// running tests must be exactly the remaining candidates of the batches without a receipt.
			uint64_t dropped = 0;
			for (unsigned m = 0 ; m < 64 ; ++m)
				dropped += p.discardedWaitingByMember[m] + p.discardedTestingByMember[m];
			require(p.discardEvents == (invalid ? 1u : 0u) && !p.discardMismatches, "Cancellation discards not accounted");
			require(!occupied || dropped, "Occupied cancellation discarded nothing");
			discarded += dropped;
		}
	}
	require(occupied, "Cancellation never exercised an occupied pool/slot");
	engine.configurePipeline({}, {}, options);
	bool failed = false;
	uint32_t waiting = 0; // Candidates in the survivor pools when the consumer failed
	OpenCL::Profile p;
	try {
		engine.runPipeline(
		    3, 2, 49, {0, 0, 0}, {true, true, true}, 1, 3, [] { return false; },
		    [&](const auto &) {
			    for (const auto count : engine.survivorPoolCounts(3))
				    waiting += count;
			    if (!waiting)
				    return;
			    throw std::runtime_error("intentional pool consumer failure");
		    },
		    &p);
	} catch (const std::runtime_error &e) {
		if (std::string(e.what()) != "intentional pool consumer failure")
			throw;
		failed = true;
	}
	require(failed, "Consumer failure fixture never reached an occupied callback");
	std::cout << "Consumer failure with " << waiting << " survivors waiting"
	          << ", returned pool input/output " << p.poolInputCandidates << "/" << p.poolOutputCandidates << '\n';
	Job replacement;
	replacement.name = "replacement after occupied cancellation/failure";
	replacement.base = 101;
	replacement.step = 6;
	replacement.count = 29;
	options.factorOrigin = (uint64_t(1) << 40) + 17;
	check(engine, replacement, options);
	options.batchSize = 19;
	options.poolCapacity = 38;
	options.poolTargetFill = 19;
	replacement.count = 57;
	replacement.name = "allocation growth/slow consumer";
	check(engine, replacement, options, false, 1);
	options.poolCapacity = options.batchSize - 1;
	bool rejected = false;
	try {
		engine.configurePipeline({}, {}, options);
	} catch (const std::exception &) {
		rejected = true;
	}
	{
		require(rejected, "Insufficient pool headroom accepted");
		auto huge = options;
		huge.poolCapacity = UINT32_MAX;
		huge.poolTargetFill = 19;
		engine.configurePipeline({}, {}, huge);
		OpenCL::Profile allocation;
		bool resourceFailed = false;
		try {
			engine.runPipeline(
			    3, 2, 19, {0, 0, 0}, {true, true, true}, 1, 3, [] { return false; },
			    [](const auto &) { throw std::runtime_error("Unexpected resource-limited publication"); },
			    &allocation);
		} catch (const std::exception &e) {
			resourceFailed = std::string(e.what()).find("GPU buffer") != std::string::npos ||
			    std::string(e.what()).find("memory") != std::string::npos;
		}
		require(resourceFailed && allocation.allocationFailures,
		    "Device allocation failure not diagnosed/accounted");
		options.poolCapacity = 38;
		replacement.name = "recovery after device allocation failure";
		check(engine, replacement, options);
	}
	std::cout << "PASS pipeline lifecycle occupied cancellation, consumer failure, changed context, allocation "
	             "growth, slow consumer; max fixture drain_ms="
	          << maxDrain << " discarded=" << discarded << '\n';
}
