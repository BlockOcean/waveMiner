// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

#include "Checked.hpp"
#include "pipeline_fixture.hpp"
int main(int argc, char **argv) {
	try {
		unsigned platform = 0, device = 0, requestedBits = 0, lanes = 1, lanesFrom = 0;
		bool cpu = false;
		uint64_t maxLaunchMs = 0;
		OpenCL::PipelineOptions o;
		o.batchSize = 64;
		o.pipelineDepth = 1;
		o.segmentBits = 12;
		o.exponentBits = 64;
		o.commandWindow = 4;
		o.prpLocalSize = 32;
		o.reservoirMaxAgeMs = 0;
		o.poolMaxAgeMs = 0;
		for (int i = 1 ; i < argc ; ++i) {
			std::string a = argv[i];
			if (a == "--allow-cpu") {
				cpu = true;
				continue;
			}
			require(i + 1 < argc, "Missing argument value");
			std::string v = argv[++i];
			{
				require(!v.empty() && v.find_first_not_of("0123456789") == std::string::npos,
				    "Bad unsigned argument");
				uint64_t n = std::stoull(v);
				if (a == "--max-launch-ms")
					maxLaunchMs = n;
				else if (a == "--batch-size")
					o.batchSize = n;
				else if (a == "--pool-capacity")
					o.poolCapacity = n;
				else if (a == "--pool-target-fill")
					o.poolTargetFill = n;
				else if (a == "--pool-max-age-ms")
					o.poolMaxAgeMs = n;
				else if (a == "--pool-late-age-ms")
					o.poolLateMaxAgeMs = n;
				else if (a == "--reservoir-max-age-ms")
					o.reservoirMaxAgeMs = n;
				else {
					require(n <= UINT32_MAX, "Narrow argument exceeds uint32");
					if (a == "--bits") {
						require(n >= 3 && n <= 4096, "Bits must be 3..4096");
						requestedBits = n;
					} else if (a == "--segment-bits")
						o.segmentBits = n;
					else if (a == "--pipeline-depth")
						o.pipelineDepth = OpenCL::checkedUint(n, "--pipeline-depth");
					else if (a == "--local-size")
						o.prpLocalSize = n;
					else if (a == "--slice-bits")
						o.exponentBits = n;
					else if (a == "--window")
						o.commandWindow = n;
					else if (a == "--prp-lanes")
						lanes = n;
					else if (a == "--prp-lanes-from")
						lanesFrom = n;
					else if (a == "--platform")
						platform = n;
					else if (a == "--device")
						device = n;
					else
						throw std::invalid_argument("Unknown argument " + a);
				}
			}
		}
		require(o.batchSize && o.batchSize <= UINT32_MAX, "Invalid requested batch size");
		if (OpenCL::devices().empty())
			return 77;
		OpenCL::Device engine(platform, device, cpu);
		engine.setPRPLanes(lanes, lanesFrom);
		std::cout << engine.description() << "\nRequested geometry batch=" << o.batchSize
		          << " slots=" << o.pipelineDepth
		          << " pool_capacity=" << o.poolCapacity
		          << " pool_target=" << o.poolTargetFill << " pool_age_ms=" << o.poolMaxAgeMs
		          << " reservoir_age_ms=" << o.reservoirMaxAgeMs << " local=" << o.prpLocalSize
		          << " slice=" << o.exponentBits << " window=" << o.commandWindow << '\n';
		Job dense;
		dense.name = "requested full/full/ragged dense tails";
		dense.count = uint64_t(std::max(2u, o.pipelineDepth)) * o.batchSize + 13;
		if (requestedBits) {
			dense.base = (mpz_class(1) << (requestedBits - 1)) + 1;
			dense.name = "requested physical batch/slots and production width";
		}
		auto p = check(engine, dense, o);
		std::cout << "Requested geometry maximum kernel_ms=" << 1000 * p.maxKernelSeconds << " budget_ms=" << maxLaunchMs << " (0 disables; post-launch check, not preemption)\n";
		if (maxLaunchMs && 1000 * p.maxKernelSeconds > maxLaunchMs)
			throw std::runtime_error("Requested geometry exceeded diagnostic kernel-duration budget");
		if (requestedBits) require(p.prpKernelLimbs == OpenCL::arithmeticLimbs(requestedBits), "Requested arithmetic width changed");
		auto small = o;
		small.batchSize = 7;
		small.poolCapacity = 14;
		small.poolTargetFill = 7;
		small.poolMaxAgeMs = 0;
		small.reservoirMaxAgeMs = 0;
		small.segmentBits = 5;
		small.exponentBits = 64;
		Job merge;
		merge.name = "actual cross-original-batch merge";
		merge.count = 49;
		check(engine, merge, small, true);
		Job mixed;
		mixed.name = "mixed optional/mandatory";
		mixed.count = 43;
		mixed.offsets = {0, 2, 4, 6, 8};
		mixed.mandatory = {true, false, false, true, false};
		mixed.minimum = 2;
		check(engine, mixed, small);
		Job late;
		late.name = "32-member very late sparse tails";
		late.count = 35;
		late.step = 6;
		late.offsets.assign(32, 0);
		late.mandatory.assign(32, true);
		check(engine, late, small);
		Job empty;
		empty.name = "empty first-member tails";
		empty.base = 9;
		empty.step = 18;
		empty.count = 17;
		check(engine, empty, small);
		Job sieved;
		sieved.name = "independent complete sieve survivors";
		sieved.base = 101;
		sieved.count = 77;
		sieved.primes = {3, 5, 7};
		sieved.offsets = {0, 2, 6};
		check(engine, sieved, small);
		Job emptySieve;
		emptySieve.name = "empty sieve reservation";
		emptySieve.base = 9;
		emptySieve.step = 6;
		emptySieve.count = 37;
		emptySieve.primes = {5};
		emptySieve.offsets = {0, 2, 4, 6, 8};
		emptySieve.mandatory.assign(5, true);
		check(engine, emptySieve, small);
		Job pseudoprime;
		pseudoprime.name = "base-2 pseudoprime predicate";
		pseudoprime.base = 341;
		pseudoprime.step = 2;
		pseudoprime.count = 21;
		check(engine, pseudoprime, small);
		small.poolCapacity = 7;
		small.poolTargetFill = 7;
		Job pressure = merge;
		pressure.name = "bounded one-batch capacity/backpressure";
		check(engine, pressure, small);
		small.poolCapacity = 14;
		small.poolTargetFill = 13;
		Job aboveBatch = merge;
		aboveBatch.name = "pool target larger than physical batch";
		check(engine, aboveBatch, small);
		small.poolTargetFill = 7;
		small.poolMaxAgeMs = 1;
		Job aged = merge;
		aged.name = "finite-age partial pool flush";
		check(engine, aged, small);
		if (!o.poolLateMaxAgeMs) {
			// In `late`, the survivor pools from the third member on have an age limit of 0. In `never`, no survivor
			// pool has an age limit. The results must be the same, but `late` must have more dispatches of later
			// members, which are smaller.
			auto never = small, late = small;
			never.poolMaxAgeMs = late.poolMaxAgeMs = 0;
			late.poolLateMaxAgeMs = 0;
			Job tails = mixed;
			tails.name = "later pools at once";
			tails.count = 211;
			const auto slow = check(engine, tails, never), fast = check(engine, tails, late);
			uint64_t slowLater = 0, fastLater = 0;
			for (unsigned m = 2 ; m < 64 ; ++m) {
				slowLater += slow.poolDispatchesByMember[m];
				fastLater += fast.poolDispatchesByMember[m];
			}
			std::cout << "Later pool dispatches: never by age " << slowLater << ", at once " << fastLater << '\n';
			require(fastLater > slowLater, "Later pool age did not dispatch the later pools sooner");
		}
		for (unsigned bits : {1152u, 1153u}) {
			Job natural;
			natural.name = "natural " + std::to_string(bits) + "-bit optional tails";
			natural.base = (mpz_class(1) << (bits - 1)) + 1;
			mpz_nextprime(natural.base.get_mpz_t(), natural.base.get_mpz_t());
			natural.count = 21;
			natural.offsets = {0, 0, 2, 6};
			natural.mandatory = {true, false, false, true};
			natural.minimum = 2;
			check(engine, natural, small);
		}
		if (requestedBits) {
			// Tests both patterns of the 7-tuples at the requested width, from a prime. It uses the rule of pools (n
			// and n + 2, at least 5 of 7 members) and the rule of solo mining (all 7 members). The third pattern
			// repeats the first member six times, so that a prime passes six survivor pools.
			const std::vector<std::vector<uint64_t>> patterns{{0, 2, 6, 8, 12, 18, 20}, {0, 2, 8, 12, 14, 18, 20}, {0, 0, 0, 0, 0, 0, 2}};
			for (const auto &pattern : patterns) {
				for (const bool solo : {false, true}) {
					Job tuple;
					tuple.name = std::to_string(requestedBits) + "-bit tuple " + std::to_string(pattern[2]) + std::to_string(pattern[3]) + (solo ? " solo" : " pool");
					tuple.base = (mpz_class(1) << (requestedBits - 1)) + 1;
					mpz_nextprime(tuple.base.get_mpz_t(), tuple.base.get_mpz_t());
					tuple.count = 41;
					tuple.offsets = pattern;
					tuple.mandatory = solo ? std::vector<bool>(7, true) : std::vector<bool>{true, true, false, false, false, false, false};
					tuple.minimum = solo ? 7 : 5;
					const auto profile = check(engine, tuple, small);
					require(profile.prpLanes == engine.prpLanesFor(requestedBits), "Tuple ran on other lanes");
				}
			}
		}
		lifecycle(engine, small);
		std::cout << "PASS independent GMP source batches, complete result sets, exact progressive "
		             "counts, rejection coverage and lifecycle.\n";
		return 0;
	} catch (const std::exception &e) {
		std::cerr << "FAIL: " << e.what() << '\n';
		return 1;
	}
}
