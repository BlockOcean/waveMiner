// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

#include "OpenCL.hpp"
#include "program_cache_file.hpp"
#include <chrono>
#include <iostream>
#include <random>
#include <map>
#include <algorithm>
#include <limits>
#include <cstdint>

// Measures the Fermat test with fixed candidates. The time that residues() measures includes the packing, the
// uploads, the work on the GPU, the waits and the readback. It does not include the warm-up with the compilation, the
// calculations with GMP and the comparisons of the results.
static void diagnostic(OpenCL::Device &engine, uint64_t count, unsigned repeats,
    unsigned bits, unsigned limbs, unsigned width, unsigned window,
    unsigned local, unsigned selectedSlice, uint64_t selectedChunk, const std::string &selectedDensity, uint64_t maxLaunchMs, unsigned lanes,
    uint64_t distinct) {
	std::mt19937 rng(73129);
	std::vector<mpz_class> values(count), expected(count);
	const mpz_class two = 2;
	for (uint64_t i = 0 ; i < count ; ++i) {
		// Use the first candidates again, because GMP needs a long time to calculate the expected results of many
		// candidates.
		if (distinct && i >= distinct) {
			values[i] = values[i % distinct];
			expected[i] = expected[i % distinct];
			continue;
		}
		std::vector<uint32_t> words((bits + 31) / 32);
		for (auto &word : words) word = rng();
		mpz_import(values[i].get_mpz_t(), words.size(), -1, 4, 0, 0, words.data());
		mpz_fdiv_r_2exp(values[i].get_mpz_t(), values[i].get_mpz_t(), bits);
		mpz_setbit(values[i].get_mpz_t(), bits - 1);
		mpz_setbit(values[i].get_mpz_t(), 0);
		const mpz_class exponent = values[i] - 1;
		mpz_powm(expected[i].get_mpz_t(), two.get_mpz_t(), exponent.get_mpz_t(), values[i].get_mpz_t());
	}
	std::cout << "Timing: API includes pack/upload/kernel/waits/readback; GMP and warm-up excluded. "
	             "Queue delay sums overlapping event intervals, not wall time. Default chunk=64.\n";
	std::cout << "Diagnostic launch budget_ms=" << maxLaunchMs << " (0 disables post-launch rejection; kernels cannot be interrupted mid-launch)." << std::endl;
	for (const std::string density : {"dense", "sparse", "late", "empty"}) {
		if (selectedDensity != "all" && selectedDensity != density) continue;
		OpenCL::ResidueOptions options;
		options.limbs = limbs;
		options.commandWindow = window;
		options.prpLocalSize = local;
		options.lanes = lanes;
		auto oracle = expected;
		unsigned activeCount = 0;
		if (density != "dense") options.active.resize(count);
		for (uint64_t i = 0 ; i < count ; ++i) {
			const bool active = density == "dense" || (density == "sparse" && i % 32 == 31) || (density == "late" && i + 1 == count);
			if (!options.active.empty()) options.active[i] = active;
			if (active)
				++activeCount;
			else
				oracle[i] = 0;
		}
		const std::vector<unsigned> slices = selectedSlice ? std::vector<unsigned>{selectedSlice} : std::vector<unsigned>{64, 256};
		for (unsigned slice : slices) {
			options.exponentBits = slice;
			std::vector<uint64_t> chunks{64};
			if (count > 64) chunks.push_back(count);
			if (selectedChunk) chunks = {selectedChunk};
			for (uint64_t chunk : chunks) {
				options.batchSize = chunk;
				const uint64_t actualChunk = std::min(chunk, count);
				auto checkGeometry = [&](const OpenCL::Profile &profile) {
					if (profile.candidates != count || profile.batches != count / chunk + (count % chunk != 0) ||
					    profile.maxBatch != actualChunk || profile.maxPrpCount != actualChunk)
						throw std::runtime_error("Diagnostic actual batch/PRP count differs from requested chunk (silent splitting)");
					if (profile.prpKernelLimbs != width)
						throw std::runtime_error("Diagnostic actual kernel width differs from requested width");
					if (profile.prpLanes != (lanes ? lanes : engine.prpLanesFor(bits)))
						throw std::runtime_error("Diagnostic actual PRP lanes differ from requested lanes");
				};
				OpenCL::Profile warm;
				if (engine.residues(values, &warm, options) != oracle) throw std::runtime_error("Diagnostic warm-up GMP mismatch");
				checkGeometry(warm);
				std::cout << "Warm diagnostic bits=" << bits << " limbs=" << width
				          << " density=" << density << " slice=" << slice << " chunk=" << chunk << " requested_local=" << local
				          << " max_launch_ms=" << 1000 * warm.maxKernelSeconds << std::endl;
				std::cout << warm.prpGeometry() << std::endl;
				// Stop here if the warm-up launch already exceeds the time limit.
				if (maxLaunchMs && warm.maxKernelSeconds * 1000 > maxLaunchMs) throw std::runtime_error("Diagnostic launch exceeded requested --max-launch-ms=" + std::to_string(maxLaunchMs) + "; preserve log or change diagnostic budget/geometry");
				OpenCL::Profile total;
				for (unsigned repeat = 0 ; repeat < repeats ; ++repeat) {
					OpenCL::Profile p;
					const auto actual = engine.residues(values, &p, options);
					if (actual != oracle) throw std::runtime_error("Diagnostic exact GMP mismatch");
					checkGeometry(p);
					total.add(p);
					if (maxLaunchMs && p.maxKernelSeconds * 1000 > maxLaunchMs) throw std::runtime_error("Diagnostic launch exceeded requested --max-launch-ms=" + std::to_string(maxLaunchMs));
				}
				std::cout << "PASS diagnostic bits=" << bits << " limbs=" << width << " lanes=" << total.prpLanes
				          << " density=" << density << " active=" << activeCount << " count=" << count
				          << " slice=" << slice << " chunk=" << chunk << " window=" << window << " repeats=" << repeats
				          << " requested_local=" << local
				          << " actual_max_batch=" << total.maxBatch << " actual_max_prp_count=" << total.maxPrpCount
				          << " api_s=" << total.hostSeconds << " kernel_s=" << total.kernelSeconds
				          << " active_per_kernel_s=" << (total.kernelSeconds ? double(activeCount) * repeats / total.kernelSeconds : 0)
				          << " launches=" << total.dispatches << " host_waits=" << total.hostWaits
				          << " wait_s=" << total.hostWaitSeconds << " enqueue_s=" << total.enqueueSeconds
				          << " max_inflight=" << total.maxInFlight
				          << " max_launch_ms=" << 1000 * total.maxKernelSeconds << std::endl;
				std::cout << total.prpGeometry() << std::endl;
			}
		}
	}
}

int main(int argc, char **argv) {
	try {
		bool allowCpu = false, diagnosticTest = false;
		unsigned bits = 1152, limbs = 0, window = 4;
		unsigned platform = 0, device = 0, repeats = 5;
		uint64_t count = 1024, maxLaunchMs = 500;
		unsigned local = 0, selectedSlice = 0, prpWaves = 0, lanes = 0, lanesReuse = 1;
		bool autoLanes = false; // Set by --lanes auto. The rule of the miner for OpenCLPRPLanes = Auto then applies
		uint64_t selectedChunk = 0, distinct = 0;
		std::string density = "all", programBinary, saveProgramBinary;
		auto wide = [](const char *text) -> uint64_t {
			const std::string value(text);
			if (value.empty() || value.find_first_not_of("0123456789") != std::string::npos)
				throw std::invalid_argument("Expected exact decimal uint64: " + value);
			size_t consumed = 0;
			const auto result = std::stoull(value, &consumed, 10);
			if (consumed != value.size()) throw std::invalid_argument("Invalid unsigned integer: " + value);
			return result;
		};
		auto narrow = [&](const char *text) -> unsigned {
			const auto value = wide(text);
			if (value > std::numeric_limits<unsigned>::max())
				throw std::invalid_argument("Requested value " + std::to_string(value) + " exceeds diagnostic uint32 argument representability");
			return static_cast<unsigned>(value);
		};
		for (int i = 1 ; i < argc ; ++i) {
			std::string arg = argv[i];
			if (arg == "--allow-cpu")
				allowCpu = true;
			else if (arg == "--diagnostic")
				diagnosticTest = true;
			else if (i + 1 < argc && arg == "--bits")
				bits = narrow(argv[++i]);
			else if (i + 1 < argc && arg == "--limbs")
				limbs = narrow(argv[++i]);
			else if (i + 1 < argc && arg == "--window")
				window = narrow(argv[++i]);
			else if (i + 1 < argc && arg == "--local-size")
				local = narrow(argv[++i]);
			else if (i + 1 < argc && arg == "--prp-waves")
				prpWaves = narrow(argv[++i]);
			else if (i + 1 < argc && arg == "--lanes") {
				autoLanes = std::string(argv[i + 1]) == "auto";
				lanes = autoLanes ? (++i, 0) : narrow(argv[++i]);
			}
			else if (i + 1 < argc && arg == "--lanes-reuse")
				lanesReuse = narrow(argv[++i]);
			else if (i + 1 < argc && arg == "--slice-bits")
				selectedSlice = narrow(argv[++i]);
			else if (i + 1 < argc && arg == "--max-launch-ms")
				maxLaunchMs = wide(argv[++i]);
			else if (i + 1 < argc && arg == "--chunk")
				selectedChunk = wide(argv[++i]);
			else if (i + 1 < argc && arg == "--density")
				density = argv[++i];
			else if (i + 1 < argc && arg == "--count")
				count = wide(argv[++i]);
			else if (i + 1 < argc && arg == "--distinct")
				distinct = wide(argv[++i]);
			else if (i + 1 < argc && arg == "--repeats")
				repeats = narrow(argv[++i]);
			else if (i + 1 < argc && arg == "--platform")
				platform = narrow(argv[++i]);
			else if (i + 1 < argc && arg == "--device")
				device = narrow(argv[++i]);
			else if (i + 1 < argc && arg == "--program-binary")
				programBinary = argv[++i];
			else if (i + 1 < argc && arg == "--save-program-binary")
				saveProgramBinary = argv[++i];
			else
				throw std::invalid_argument("Usage: opencl-bench [--allow-cpu] [--diagnostic] [--program-binary FILE] [--save-program-binary FILE] [--bits 2..4096] [--limbs 0..128] [--window N] [--local-size N] [--slice-bits 0..4096] [--chunk N] [--max-launch-ms N (0 disables)] [--density all|dense|sparse|late|empty] [--prp-waves 0..16] [--lanes auto|1|2|4|8] [--lanes-reuse 1..8] [--count N] [--distinct N] [--repeats N] [--platform N] [--device N]");
		}
		if (!count || !repeats || bits < 2 || bits > 4096 ||
		    limbs > 128 || (limbs && limbs < (bits + 31) / 32) || !window)
			throw std::invalid_argument("Diagnostic count/repeats/window must be positive; mathematical width must fit 2..4096 bits/128 limbs");
		if (count > std::numeric_limits<uint32_t>::max() || selectedChunk > std::numeric_limits<uint32_t>::max())
			throw std::invalid_argument("Requested count=" + std::to_string(count) + " chunk=" + std::to_string(selectedChunk) + " exceeds retained OpenCL uint32 candidate/index representability (4294967295)");
		if (count > std::numeric_limits<size_t>::max() / sizeof(mpz_class))
			throw std::invalid_argument("Requested diagnostic count exceeds host vector byte/address representability");
		if (selectedSlice > 4096 ||
		    (density != "all" && density != "dense" && density != "sparse" && density != "late" && density != "empty"))
			throw std::invalid_argument("Invalid diagnostic slice width or density");
		if ((local || selectedSlice || selectedChunk || density != "all" || lanes || autoLanes || lanesReuse > 1 || distinct) && !diagnosticTest)
			throw std::invalid_argument("Geometry controls require --diagnostic");
		if ((!programBinary.empty() || !saveProgramBinary.empty()) && !diagnosticTest)
			throw std::invalid_argument("Program binaries require --diagnostic");
		// --program-binary: the diagnostic uses the program in FILE. This is a code object that was built offline for
		// this GPU with the same build options. The program cache loads it. First, a build from the source stores the
		// program in a new cache folder. Then the binary in this cache file is replaced with FILE, and the measured
		// engine must load it.
		// --save-program-binary: after the diagnostic, the binary of its program is written to FILE.
		const std::filesystem::path cache = "opencl-bench-program-cache";
		const bool cached = !programBinary.empty() || !saveProgramBinary.empty();
		if (cached) std::filesystem::remove_all(cache);
		if (!programBinary.empty()) {
			OpenCL::Device seed(platform, device, allowCpu);
			seed.setPRPWaves(prpWaves);
			seed.setPRPLanes(autoLanes ? 0 : 1, 0, lanesReuse);
			seed.setProgramCache(cache);
			OpenCL::ResidueOptions options;
			options.limbs = limbs;
			options.lanes = lanes;
			options.prpLocalSize = local;
			options.exponentBits = selectedSlice ? selectedSlice : 64;
			seed.residues({(mpz_class(1) << (bits - 1)) + 1}, nullptr, options);
			const auto files = ProgramCacheFile::files(cache);
			if (files.size() != 1) throw std::runtime_error("Expected one stored program, found " + std::to_string(files.size()));
			ProgramCacheFile::write(files[0], ProgramCacheFile::withBinary(ProgramCacheFile::read(files[0]), ProgramCacheFile::read(programBinary)));
		}
		OpenCL::Device engine(platform, device, allowCpu);
		engine.setPRPWaves(prpWaves);
		engine.setPRPLanes(autoLanes ? 0 : 1, 0, lanesReuse);
		if (cached) engine.setProgramCache(cache);
		if (diagnosticTest) {
			std::cout << engine.description() << std::endl;
			// The width of the kernel is the specified width, or the width of the candidates plus the headroom for
			// the arithmetic.
			const unsigned width = limbs ? limbs : OpenCL::arithmeticLimbs(bits);
			diagnostic(engine, count, repeats, bits, limbs, width, window, local, selectedSlice, selectedChunk, density, maxLaunchMs, lanes, distinct);
			if (cached) {
				const auto report = engine.programReport();
				std::cout << "Programs: " << report.text() << std::endl;
				const auto files = ProgramCacheFile::files(cache);
				if (!saveProgramBinary.empty() && files.size() == 1) {
					ProgramCacheFile::write(saveProgramBinary, ProgramCacheFile::split(ProgramCacheFile::read(files[0])).second);
					std::cout << "Program binary saved: " << saveProgramBinary << std::endl;
				}
				std::filesystem::remove_all(cache);
				if (!programBinary.empty() && (report.loaded != 1 || report.built || report.rejected))
					throw std::runtime_error("Program binary " + programBinary + " was not used");
				if (!saveProgramBinary.empty() && files.size() != 1)
					throw std::runtime_error("Expected one stored program, found " + std::to_string(files.size()));
			}
			return 0;
		}
		OpenCL::ResidueOptions bounded;
		bounded.batchSize = 64;
		std::mt19937 rng(73129);
		std::vector<mpz_class> values(count), expected(count);
		const mpz_class two = 2;
		for (uint64_t i = 0 ; i < count ; ++i) {
			uint32_t words[36];
			for (auto &word : words) word = rng();
			words[0] |= 1;
			words[35] |= 0x80000000u;
			mpz_import(values[i].get_mpz_t(), 36, -1, 4, 0, 0, words);
			const mpz_class exponent = values[i] - 1;
			mpz_powm(expected[i].get_mpz_t(), two.get_mpz_t(), exponent.get_mpz_t(), values[i].get_mpz_t());
		}
		if (engine.residues(values, nullptr, bounded) != expected) throw std::runtime_error("Warm-up GMP mismatch");
		std::cout << engine.description() << std::endl;
		OpenCL::Profile total;
		const auto start = std::chrono::steady_clock::now();
		for (unsigned r = 0 ; r < repeats ; ++r) {
			OpenCL::Profile p;
			if (engine.residues(values, &p, bounded) != expected) throw std::runtime_error("Timed GMP mismatch");
			total.add(p);
		}
		const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
		std::cout << "PASS bits=1152 count=" << count << " repeats=" << repeats
		          << " dispatch_cap=64 exact_residues=" << total.candidates << " end_to_end_cps=" << total.candidates / wall
		          << " kernel_cps=" << total.candidates / total.kernelSeconds << " kernel_s=" << total.kernelSeconds
		          << " pack_s=" << total.packSeconds << " upload_s=" << total.uploadSeconds << " read_s=" << total.downloadSeconds
		          << " max_launch_ms=" << 1000 * total.maxKernelSeconds << " buffers=" << total.bufferBytes << '\n';
	} catch (const std::exception &e) {
		std::cerr << "FAIL: " << e.what() << '\n';
		return 1;
	}
}
