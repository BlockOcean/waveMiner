// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

#include "Checked.hpp"
#include "pipeline_fixture.hpp"

// Finds lost or duplicated work, and state that queues share by mistake, with more than two queues. The fixture
// calculates each result and each receipt with GMP.
int main(int argc, char **argv) {
	try {
		bool allowCpu = false;
		bool productionOnly = false;
		uint64_t productionBatch = 4096;
		unsigned productionSlots = 4, productionBits = 1153;
		unsigned platform = 0, device = 0;
		for (int i = 1 ; i < argc ; ++i) {
			const std::string arg = argv[i];
			if (arg == "--allow-cpu")
				allowCpu = true;
			else if (arg == "--production-only")
				productionOnly = true;
			else if ((arg == "--platform" || arg == "--device") && i + 1 < argc)
				(arg == "--platform" ? platform : device) = OpenCL::checkedUint(OpenCL::parseUnsigned(argv[++i], arg.c_str()), arg.c_str());
			else if ((arg == "--batch-size" || arg == "--pipeline-depth" || arg == "--bits") && i + 1 < argc) {
				const std::string value = argv[++i];
				require(!value.empty() && value.find_first_not_of("0123456789") == std::string::npos,
				    "Invalid unsigned geometry");
				const auto number = std::stoull(value);
				require(number && number <= UINT32_MAX, "Geometry must fit positive OpenCL uint");
				if (arg == "--batch-size")
					productionBatch = number;
				else if (arg == "--pipeline-depth")
					productionSlots = unsigned(number);
				else {
					require(number >= 3 && number <= 4096, "Bits must be 3..4096");
					productionBits = number;
				}
			} else
				throw std::invalid_argument("Unknown queues-check argument " + arg);
		}
		if (OpenCL::devices().empty()) return 77;
		OpenCL::Device engine(platform, device, allowCpu);
		OpenCL::PipelineOptions o;
		o.batchSize = 7;
		o.segmentBits = 5;
		o.exponentBits = 8;
		o.commandWindow = 4;
		o.prpLocalSize = 32;
		o.reservoirMaxAgeMs = o.poolMaxAgeMs = 0;
		if (productionOnly) {
			o.batchSize = productionBatch;
			o.pipelineDepth = productionSlots;
			o.segmentBits = 16;
			o.exponentBits = 256;
			Job production;
			production.name = "requested physical width/slot geometry";
			production.base = (mpz_class(1) << (productionBits - 1)) + 1;
			mpz_nextprime(production.base.get_mpz_t(), production.base.get_mpz_t());
			require(productionBatch <= (UINT64_MAX - 3) / productionSlots, "Fixture candidate count overflow");
			production.count = productionBatch * productionSlots + 3;
			production.offsets = {0, 0, 2, 6};
			production.mandatory = {true, false, false, true};
			production.minimum = 2;
			const auto profile = check(engine, production, o);
			require(profile.prpKernelLimbs == (productionBits + 31) / 32,
			    "Requested candidate width changed");
			std::cout << "PASS explicit geometry bits=" << productionBits << " limbs="
			          << profile.prpKernelLimbs << " requested_slots=" << productionSlots << ' '
			          << profile.prpGeometry() << '\n';
			return 0;
		}
		const unsigned counts[] = {3, 1, 2, 4, 8, 9};
		const uint64_t autoCapacities[] = {28, 14, 14, 35, 63, 70};
		for (bool pooled : {true}) {
			for (unsigned i = 0 ; i < 6 ; ++i) {
				o.pipelineDepth = counts[i];
				o.poolCapacity = 0;
				o.poolTargetFill = 0;
				Job dense;
				dense.name = "dynamic queued complete GMP sets";
				dense.count = 2 * o.batchSize * o.pipelineDepth + 3;
				const auto p = check(engine, dense, o);
				require(p.requestedBatchesInFlight == o.pipelineDepth,
				    "Reported requested slots changed");
				require(p.maxBatchesInFlight && p.maxBatchesInFlight <= o.pipelineDepth,
				    "Observed slot count exceeds owned queues");
				require(p.usedArithmeticQueues.size() == o.pipelineDepth,
				    "Requested arithmetic queue never serviced real candidates");
				require(p.configuredQueues == uint64_t(o.pipelineDepth) + 1,
				    "Allocated queue count does not match configured slots");
				if (pooled) {
					require(p.poolBufferBytes == 96 * autoCapacities[i],
					    "Automatic capacity did not reserve slots plus one batch of headroom");
					require(p.poolMaxReserved >= o.batchSize && p.poolMaxCommitted >= o.batchSize,
					    "Pool reservation occupancy was not reported");
				}
			}
			auto allOptions = o;
			allOptions.batchSize = 1;
			allOptions.pipelineDepth = 9;
			allOptions.poolCapacity = 10;
			allOptions.poolTargetFill = 9;
			Job all;
			all.name = "all-survive simultaneous continuation reservations";
			all.base = 199;
			all.step = 210;
			all.count = 10;
			const auto allProfile = check(engine, all, allOptions);
			require(allProfile.memberTests == 30, "Known ten-prime progression lost a member");
			if (pooled)
				require(allProfile.poolMaxReserved > 1,
				    "All-survive fixture missed simultaneous producers");
			o.pipelineDepth = 9;
			o.poolCapacity = o.batchSize;
			Job pressure;
			pressure.name = "nine producers with one-batch capacity";
			pressure.count = 139;
			const auto pressureProfile = check(engine, pressure, o);
			if (pooled) require(pressureProfile.poolPressureFlushes,
				"Small explicit capacity did not exercise pressure flushing");
			o.poolCapacity = 70;
			Job mixed = pressure;
			mixed.name = "mixed optional and mandatory queues";
			mixed.offsets = {0, 2, 4, 6, 8};
			mixed.mandatory = {true, false, false, true, false};
			mixed.minimum = 2;
			check(engine, mixed, o);
			Job empty = pressure;
			empty.name = "nine queues with no first survivors";
			empty.base = 9;
			empty.step = 18;
			check(engine, empty, o);

			// The test cancels a run only after a few fixed numbers of probes, and not at each possible time. At
			// least one cancellation must occur while a queue tests candidates.
			bool occupied = false;
			for (unsigned boundary : {1u, 64u, 256u}) {
				engine.configurePipeline({}, {}, o);
				unsigned probes = 0;
				bool invalid = false;
				OpenCL::Profile cancelled;
				engine.runPipeline(3, 2, 511, {0, 0, 0}, {true, true, true}, 1, 3, [&] { return invalid = invalid || ++probes >= boundary; }, [&](const auto &) { require(!invalid, "Cancelled work published stale results"); }, &cancelled);
				occupied |= cancelled.discardEvents && cancelled.maxBatchesInFlight;
			}
			require(occupied, "Cancellation fixture never occupied a dynamic queue");
			engine.configurePipeline({}, {}, o);
			bool failed = false;
			try {
				engine.runPipeline(3, 2, 139, {0, 0, 0}, {true, true, true}, 1, 3, [] { return false; }, [](const auto &) { throw std::runtime_error("consumer sentinel"); });
			} catch (const std::runtime_error &e) { failed = std::string(e.what()) == "consumer sentinel"; }
			require(failed, "Consumer exception was swallowed");
			for (unsigned slots : {1u, 4u, 9u, 3u}) {
				o.pipelineDepth = slots;
				Job replacement;
				replacement.name = "reconfigure after cancellation/consumer failure";
				replacement.base = 101;
				replacement.step = 6;
				replacement.count = 29;
				check(engine, replacement, o);
			}
		}
		auto huge = o;
		huge.batchSize = UINT32_MAX;
		huge.poolCapacity = UINT32_MAX;
		huge.poolTargetFill = 1;
		huge.pipelineDepth = 4;
		engine.configurePipeline({}, {}, huge);
		bool resourceFailure = false;
		OpenCL::Profile failed;
		try {
			engine.runPipeline((mpz_class(1) << 4095) + 1, 2, 1, {0, 0}, {true, true}, 1, 2,
			    [] { return false; }, [](const auto &) {}, &failed);
		} catch (const std::runtime_error &e) {
			resourceFailure = std::string(e.what()).find("GPU buffer") != std::string::npos;
		}
		require(resourceFailure && failed.allocationFailures, "Allocation failure not accounted");
		o.pipelineDepth = 4;
		Job recovery;
		recovery.name = "recovery after allocation failure";
		recovery.count = 33;
		check(engine, recovery, o);
		auto overflow = o;
		overflow.batchSize = UINT32_MAX;
		overflow.poolCapacity = 0;
		bool rejected = false;
		try {
			engine.configurePipeline({}, {}, overflow);
		} catch (const std::invalid_argument &) { rejected = true; }
		require(rejected, "Unrepresentable automatic pool capacity accepted");
		std::cout << "PASS dynamic slots 1/2/3/4/8/9, pooled/unpooled, GMP and lifecycle\n";
	} catch (const std::exception &e) {
		std::cerr << "FAIL slots: " << e.what() << '\n';
		return 1;
	}
}
