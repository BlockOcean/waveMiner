// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

#pragma once
#include "OpenCLSieveGeometry.hpp"
#include <cmath>
#include <set>
struct SieveArguments {
	OpenCL::PipelineOptions options;
	uint32_t platform = 0, device = 0, bits = 1153, primeLimit = 134217728;
	uint64_t factorCount = 268435456, maxLaunchMs = 0;
	bool allowCpu = false, sieveOnly = false, sharedDeepSieve = false;
	std::string suite = "exact", label; // The label has the arguments of a --then set
	double seconds = 0;
	std::vector<uint64_t> offsets{0, 2, 6, 8, 12, 18, 20};
	std::set<std::string> supplied;
	SieveArguments(int argc, char **argv) {
		for (int i = 1 ; i < argc ; ++i) {
			const std::string k = argv[i];
			supplied.insert(k);
			if (k == "--allow-cpu") {
				allowCpu = true;
				continue;
			}
			if (k == "--sieve-only") {
				sieveOnly = true;
				continue;
			}
			if (i + 1 >= argc) throw std::invalid_argument("Missing value for " + k);
			const std::string v = argv[++i];
			auto boolean = [&]() {
				if (v != "Yes" && v != "No") throw std::invalid_argument(k + " requires Yes or No");
				return v == "Yes";
			};
			if (k == "--offsets") {
				offsets.clear();
				size_t begin = 0;
				do {
					const auto end = v.find(',', begin);
					offsets.push_back(OpenCL::parseUnsigned(v.substr(begin, end - begin), "offset"));
					if (end == std::string::npos) break;
					begin = end + 1;
				} while (true);
				if (offsets.empty() || offsets.front() || offsets.size() > 64) throw std::invalid_argument("Invalid offsets");
				for (size_t j = 0 ; j < offsets.size() ; ++j)
					if ((offsets[j] & 1) || (j && offsets[j] < offsets[j - 1])) throw std::invalid_argument("Offsets must be even and ordered");
			} else if (k == "--suite")
				suite = v;
			else if (k == "--sieve-deep-spill-test")
				options.sieveDeepSpillTest = boolean();
			else if (k == "--shared-deep-sieve")
				sharedDeepSieve = boolean();
			else if (k == "--sieve-dead-words")
				options.sieveDeadWords = boolean();
			else if (k == "--seconds") {
				size_t end = 0;
				seconds = std::stod(v, &end);
				if (end != v.size() || !std::isfinite(seconds) || seconds <= 0) throw std::invalid_argument("Invalid seconds");
			} else {
				const auto n = OpenCL::parseUnsigned(v, k.c_str());
				auto u = [&] {
					return OpenCL::checkedUint(n, k.c_str());
				};
				if (k == "--pipeline-depth")
					options.pipelineDepth = u();
				else if (k == "--batch-size")
					options.batchSize = n;
				else if (k == "--segment-bits")
					options.segmentBits = u();
				else if (k == "--sieve-window-segments")
					options.sieveWindowSegments = n;
				else if (k == "--sieve-epoch-segments")
					options.sieveEpochSegments = n;
				else if (k == "--sieve-bucket-capacity")
					options.sieveBucketCapacity = u();
				else if (k == "--sieve-slice-bits")
					options.sieveSliceBits = u();
				else if (k == "--sieve-slice-prime-limit")
					options.sieveSlicePrimeLimit = u();
				else if (k == "--sieve-far-rounds")
					options.sieveFarRounds = u();
				else if (k == "--sieve-far-prime-limit")
					options.sieveFarPrimeLimit = u();
				else if (k == "--sieve-far-batches")
					options.sieveFarBatches = u();
				else if (k == "--sieve-far-stage")
					options.sieveFarStage = u();
				else if (k == "--sieve-near-split")
					options.sieveNearSplit = u();
				else if (k == "--sieve-far-split")
					options.sieveFarSplit = u();
				else if (k == "--sieve-deep-prime-limit")
					options.sieveDeepPrimeLimit = n;
				else if (k == "--sieve-deep-table-limit")
					options.sieveDeepTableLimit = n;
				else if (k == "--sieve-deep-generate-from")
					options.sieveDeepGenerateFrom = n;
				else if (k == "--sieve-deep-stage")
					options.sieveDeepStage = u();
				else if (k == "--sieve-deep-chunk")
					options.sieveDeepChunk = u();
				else if (k == "--sieve-deep-bucket-bits")
					options.sieveDeepBucketBits = u();
				else if (k == "--sieve-dead-cut")
					options.sieveDeadCut = u();
				else if (k == "--queue-capacity")
					options.queueCapacity = u();
				else if (k == "--platform")
					platform = u();
				else if (k == "--device")
					device = u();
				else if (k == "--bits")
					bits = u();
				else if (k == "--prime-table-limit")
					primeLimit = u();
				else if (k == "--factor-count")
					factorCount = n;
				else if (k == "--factor-origin")
					options.factorOrigin = n;
				else if (k == "--max-launch-ms")
					maxLaunchMs = n;
				else if (k == "--local-size")
					options.prpLocalSize = u();
				else if (k == "--slice-bits" || k == "--exponent-bits")
					options.exponentBits = u();
				else if (k == "--window" || k == "--command-window")
					options.commandWindow = u();
				else if (k == "--pool-capacity")
					options.poolCapacity = n;
				else if (k == "--pool-target-fill")
					options.poolTargetFill = n;
				else if (k == "--pool-max-age-ms" || k == "--pool-age-ms")
					options.poolMaxAgeMs = n;
				else if (k == "--pool-late-age-ms")
					options.poolLateMaxAgeMs = n;
				else if (k == "--reservoir-max-age-ms" || k == "--reservoir-age-ms")
					options.reservoirMaxAgeMs = n;
				else
					throw std::invalid_argument("Unknown argument " + k);
			}
		}
		OpenCL::validateSieveOptions(options);
		if (!factorCount || primeLimit < 3 || bits < 3 || bits > 4096 || !options.batchSize || !options.commandWindow ||
		    !options.exponentBits || options.exponentBits > 4096) throw std::invalid_argument("Invalid diagnostic geometry");
	}
};
