// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

#include "OpenCL.hpp"
#include <chrono>
#include <iostream>
#include <random>
#include <stdexcept>

int main(int argc, char **argv) {
	try {
		bool allowCpu = false;
		unsigned platform = 0, device = 0;
		for (int i = 1 ; i < argc ; ++i) {
			std::string arg(argv[i]);
			if (arg == "--allow-cpu")
				allowCpu = true;
			else if ((arg == "--platform" || arg == "--device") && i + 1 < argc) {
				const std::string value(argv[++i]);
				if (value.empty() || value.find_first_not_of("0123456789") != std::string::npos)
					throw std::invalid_argument("Device indices must be nonnegative integers");
				auto index = std::stoul(value);
				if (index > 65535) throw std::invalid_argument("Device index out of range");
				(arg == "--platform" ? platform : device) = static_cast<unsigned>(index);
			} else
				throw std::invalid_argument("Usage: opencl-check [--platform N] [--device N] [--allow-cpu]");
		}
		if (OpenCL::devices().empty()) {
			std::cerr << "SKIP: no OpenCL platform. Install a GPU driver or PoCL for CPU testing.\n";
			return 77;
		}
		OpenCL::Device engine(platform, device, allowCpu);
		std::cout << engine.description() << std::endl;
		engine.selfTest();
		const unsigned fixtures = engine.checkArithmeticCarries();
		std::cout << "PASS: " << fixtures << " direct maximal-operand/partial-width Montgomery squares against GMP.\n";
		std::cout << engine.description() << std::endl;
		std::vector<mpz_class> numbers{3, 5, 7, 9, 15, 341, 561, 645, 1105, 1729, 2047, 2465, 6601};
		std::mt19937_64 random(0x726965636f696eULL);
		for (unsigned bits : {31u, 32u, 33u, 63u, 64u, 65u, 127u, 128u, 129u,
		         256u, 512u, 1023u, 1024u, 1025u, 1100u, 1151u, 1152u, 1153u,
		         1184u, 1216u, 1279u, 1280u, 1281u, 1600u, 2048u, 4095u, 4096u}) {
			for (unsigned i = 0 ; i < 6 ; ++i) {
				mpz_class n = 0;
				for (unsigned j = 0 ; j < (bits + 63) / 64 ; ++j) {
					uint64_t word = random();
					mpz_class chunk;
					mpz_import(chunk.get_mpz_t(), 1, 1, sizeof(word), 0, 0, &word);
					n = (n << 64) + chunk;
				}
				mpz_fdiv_r_2exp(n.get_mpz_t(), n.get_mpz_t(), bits);
				mpz_setbit(n.get_mpz_t(), bits - 1);
				mpz_setbit(n.get_mpz_t(), 0);
				numbers.push_back(n);
				if (i == 0) {
					mpz_nextprime(n.get_mpz_t(), n.get_mpz_t());
					numbers.push_back(n);
				}
			}
			numbers.push_back((mpz_class(1) << bits) - 1);
			numbers.push_back((mpz_class(1) << bits) - 3);
			numbers.push_back((mpz_class(1) << (bits - 1)) + 1);
		}
		// More candidates than one batch can have (4096). This tests the index calculation in the structure-of-arrays
		// layout and an incomplete last batch.
		for (unsigned i = 0 ; i < 4103 ; ++i) numbers.emplace_back(3 + 2 * i);
		const auto start = std::chrono::steady_clock::now();
		OpenCL::Profile profile;
		OpenCL::ResidueOptions bounded;
		bounded.exponentBits = 64;
		auto observed = engine.residues(numbers, &profile, bounded);
		std::cout << "Fips29: " << numbers.size() / profile.kernelSeconds
		          << " mixed-width candidates/kernel-s; max launch " << profile.maxKernelSeconds * 1000 << " ms\n";
		if (profile.candidates != numbers.size() || profile.dispatches < 2 || profile.maxBatch != 4096 ||
		    profile.kernelSeconds <= 0 || profile.maxKernelSeconds <= 0 ||
		    profile.hostSeconds < profile.kernelSeconds || profile.packSeconds <= 0 ||
		    profile.bufferBytes > 3ULL * 4096 * 128 * sizeof(uint32_t))
			throw std::runtime_error("Incorrect OpenCL profiling counters");
		mpz_class base = 2, exponent, expected;
		for (size_t i = 0 ; i < numbers.size() ; ++i) {
			exponent = numbers[i] - 1;
			mpz_powm(expected.get_mpz_t(), base.get_mpz_t(), exponent.get_mpz_t(), numbers[i].get_mpz_t());
			if (observed[i] != expected)
				throw std::runtime_error("Residue mismatch for candidate " + std::to_string(i) + ": " + numbers[i].get_str(16));
		}
		for (const mpz_class &bad : std::vector<mpz_class>{-3, 0, 1, 2, 4, (mpz_class(1) << 4096) + 1}) {
			bool rejected = false;
			try {
				engine.residues({bad});
			} catch (const std::invalid_argument &) { rejected = true; }
			if (!rejected) throw std::runtime_error("Invalid input was not rejected");
		}
		if (!engine.residues({}, &profile).empty() || profile.dispatches || profile.candidates)
			throw std::runtime_error("Empty call did not reset profiling counters");
		const auto fermat = engine.residues({3, 9, 341, 561}, &profile);
		if (fermat != std::vector<mpz_class>{1, 4, 1, 1}) throw std::runtime_error("Fermat residue mismatch");
		if (profile.candidates != 4 || !profile.dispatches || profile.bufferAllocations != 0)
			throw std::runtime_error("Persistent buffers were not reused");
		const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
		std::cout << "PASS: " << numbers.size() << " exact GMP residues, 31..4096-bit boundaries, "
		          << "pseudoprimes, multi-dispatch batches, profiling, buffer reuse and invalid inputs (" << seconds << " s).\n";
		return 0;
	} catch (const std::exception &e) {
		std::cerr << "FAIL: " << e.what() << '\n';
		return 1;
	}
}
