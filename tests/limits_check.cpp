// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

#include "OpenCL.hpp"
#include "Checked.hpp"
#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <vector>
static void require(bool value, const char *text) {
	if (!value) throw std::runtime_error(text);
}
int main(int argc, char **argv) {
	try {
		unsigned platform = 0, device = 0;
		for (int i = 1 ; i < argc ; ++i) {
			const std::string arg = argv[i];
			if ((arg == "--platform" || arg == "--device") && i + 1 < argc)
				(arg == "--platform" ? platform : device) = OpenCL::checkedUint(OpenCL::parseUnsigned(argv[++i], arg.c_str()), arg.c_str());
			else if (arg != "--allow-cpu")
				throw std::invalid_argument("Usage: limits-check [--allow-cpu] [--platform N] [--device N]");
		}
		OpenCL::Device engine(platform, device, true);
		for (uint64_t count : {65535ull, 65536ull, 65537ull, 70001ull, 131072ull, 262144ull}) {
			OpenCL::ResidueOptions options;
			options.batchSize = count;
			options.exponentBits = 1024;
			options.commandWindow = 9;
			options.prpLocalSize = 17;
			std::vector<mpz_class> numbers(count);
			for (size_t i = 0 ; i < numbers.size() ; ++i) numbers[i] = static_cast<unsigned>(3 + 2 * (i % 127));
			OpenCL::Profile p;
			const auto residues = engine.residues(numbers, &p, options);
			std::vector<mpz_class> expected(127);
			for (unsigned i = 0 ; i < 127 ; ++i) {
				mpz_class n = 3 + 2 * i, e = n - 1, two = 2;
				mpz_powm(expected[i].get_mpz_t(), two.get_mpz_t(), e.get_mpz_t(), n.get_mpz_t());
			}
			for (size_t i = 0 ; i < numbers.size() ; ++i) require(residues[i] == expected[i % 127], "Wide actual dispatch disagreed with GMP");
			require(p.batches == 1 && p.maxBatch == count && p.maxPrpCount == count, "Logical batch was silently tiled");
			require(p.maxPrpGlobal == ((count + 16) / 17) * 17, "Ragged launch lost requested padding");
			require(p.maxInFlight <= 9, "Requested command window exceeded");
			std::cout << "PASS actual-GPU-count=" << count << " global=" << p.maxPrpGlobal << " limbs=1 exact GMP for every lane\n";
		}
		for (uint64_t bad : {uint64_t(UINT32_MAX) + 1, UINT64_MAX}) {
			OpenCL::PipelineOptions options;
			options.batchSize = bad;
			bool rejected = false;
			try {
				engine.configurePipeline({}, {}, options);
			} catch (const std::invalid_argument &e) {
				rejected = std::string(e.what()).find(std::to_string(bad)) != std::string::npos;
			}
			require(rejected, "Unrepresentable batch was not reported with full requested value");
		}
		OpenCL::PipelineOptions oversized;
		oversized.batchSize = oversized.poolCapacity = UINT32_MAX;
		oversized.segmentBits = 5;
		engine.configurePipeline({}, {}, oversized);
		OpenCL::Profile failed;
		bool allocationRejected = false;
		try {
			engine.runPipeline((mpz_class(1) << 4095) + 1, 2, 1, {0}, {true}, 1, 1, [] { return false; }, [](const auto &) {}, &failed);
		} catch (const std::runtime_error &e) {
			std::string reason = e.what();
			allocationRejected = reason.find("cannot allocate a GPU buffer of ") != std::string::npos && reason.find("the largest buffer of this GPU is ") != std::string::npos;
			std::cout << "Resource rejection: " << reason << '\n';
		}
		require(allocationRejected && failed.allocationFailures == 1, "Device-limit failure lost requested bytes/limit or failure telemetry");
		OpenCL::PipelineOptions recovery;
		recovery.batchSize = 1;
		recovery.segmentBits = 5;
		recovery.factorOrigin = UINT64_MAX;
		engine.configurePipeline({}, {}, recovery);
		bool rangeRejected = false;
		try {
			engine.runPipeline(3, 2, 2, {0}, {true}, 1, 1, [] { return false; }, [](const auto &) {});
		} catch (const std::invalid_argument &e) { rangeRejected = std::string(e.what()).find("The reservation is too large") != std::string::npos; }
		require(rangeRejected, "Overflowing factor reservation was accepted");
		require(engine.residues({3, 9}) == std::vector<mpz_class>({1, 4}), "Owner did not recover after resource failure");
		for (unsigned slots : {1u, 2u}) {
			OpenCL::PipelineOptions small;
			small.batchSize = 3;
			small.segmentBits = 5;
			small.pipelineDepth = slots;
			engine.configurePipeline({}, {}, small);
			OpenCL::Profile receipts;
			engine.runPipeline(3, 2, 9, {0, 2}, {true, false}, 1, 2, [] { return false; }, [&](const auto &r) { receipts.add(r.profile); });
			require(receipts.candidates == 9, "Small batches lost candidates");
			bool consumerFailed = false;
			try {
				engine.runPipeline(3, 2, 9, {0, 2}, {true, false}, 1, 2, [] { return false; }, [](const auto &) { throw std::runtime_error("consumer failure"); });
			} catch (const std::runtime_error &e) { consumerFailed = std::string(e.what()) == "consumer failure"; }
			require(consumerFailed, "A consumer failure was not passed on");
			std::cout << "PASS small batches, depth " << slots << '\n';
		}
		std::cout << "PASS pipeline limits\n";
	} catch (const std::exception &e) {
		std::cerr << "FAIL " << e.what() << '\n';
		return 1;
	}
}
