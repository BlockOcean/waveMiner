// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

// Compares the arithmetic of the kernels with independent results from GMP. This finds errors in carries and borrows,
// lost high limbs, incorrect lane masks, and state that is lost between the slices of the exponent.
#include "OpenCL.hpp"
#include "Checked.hpp"
#include <algorithm>
#include <iostream>
#include <random>
#include <stdexcept>

static void require(bool ok, const std::string &message) {
	if (!ok) throw std::runtime_error(message);
}
// Creates odd numbers of exactly `bits` bits, and their residues 2^(n-1) mod n from GMP.
static void candidates(unsigned bits, unsigned count, std::vector<mpz_class> &values, std::vector<mpz_class> &expected) {
	std::mt19937 random(0x1a9e5u + bits);
	values.assign(count, 0);
	expected.assign(count, 0);
	for (unsigned i = 0 ; i < count ; ++i) {
		std::vector<uint32_t> words((bits + 31) / 32);
		for (auto &word : words) word = random();
		mpz_import(values[i].get_mpz_t(), words.size(), -1, 4, 0, 0, words.data());
		mpz_fdiv_r_2exp(values[i].get_mpz_t(), values[i].get_mpz_t(), bits);
		mpz_setbit(values[i].get_mpz_t(), bits - 1);
		mpz_setbit(values[i].get_mpz_t(), 0);
		const mpz_class two = 2, exponent = values[i] - 1;
		mpz_powm(expected[i].get_mpz_t(), two.get_mpz_t(), exponent.get_mpz_t(), values[i].get_mpz_t());
	}
}
// Tests OpenCLPRPLanes = Auto. Verifies the switch points of the GPU families. Just below the switch point of this
// device, a Fermat test must use one lane, and from the switch point, it must use two lanes. GMP verifies both results.
// Above 3592 bits, a test must use four lanes. Also verifies the lanes and the switch point of a manual setting.
static void autoLanes(unsigned platform, unsigned device, bool allowCpu) {
	OpenCL::DeviceInfo info{};
	auto at = [&](const char *name, unsigned waves) {
		info.name = name;
		return OpenCL::laneSwitchBits(info, waves);
	};
	require(at("gfx900", 1) == 1795 && at("gfx1010", 0) == 1795 && at("gfx1010:xnack-", 5) == 1795 && at("gfx1010", 4) == 1795 &&
	        at("gfx1030", 0) == 1795 && at("gfx1100", 0) == 1795 && at("gfx1201", 0) == 1795, "Auto lane switch points differ");
	auto most = [&](const char *name) {
		info.name = name;
		return OpenCL::laneAutoMax(info);
	};
	require(most("gfx900") == 2 && most("gfx906:sramecc+:xnack-") == 2 && most("gfx1010:xnack-") == 8 && most("gfx1201") == 8,
	    "Auto's most lanes differ");
	auto waves = [&](const char *name, unsigned digits, unsigned lanes) {
		info.name = name;
		return OpenCL::autoPrpWaves(info, digits, lanes);
	};
	require(!waves("gfx1010:xnack-", 50, 1) && waves("gfx1010:xnack-", 51, 1) == 4 && !waves("gfx1010", 51, 2) && waves("gfx1030", 62, 1) == 4 &&
	        !waves("gfx1201", 52, 1) && waves("gfx1201", 53, 1) == 4 && waves("gfx1100", 62, 1) == 4 && !waves("gfx1201", 54, 2) &&
	        !waves("gfx900", 62, 1) && !waves("cpu", 62, 1), "Auto waves differ");
	unsigned from = 0;
	for (const auto &d : OpenCL::devices())
		if (d.platform == platform && d.device == device) from = OpenCL::laneSwitchBits(d, 0);
	require(from, "Device not listed");
	OpenCL::Device engine(platform, device, allowCpu);
	engine.setPRPLanes(0, 0);
	require(engine.prpLanesFor(from - 1) == 1 && engine.prpLanesFor(from) == 2 && engine.prpLanesFor(3592) == 2 &&
	        engine.prpLanesFor(3593) == 4 && engine.prpLanesFor(4096) == 4, "Auto lanes differ by width");
	for (const unsigned bits : {from - 1, from}) {
		std::vector<mpz_class> values, expected;
		candidates(bits, 9, values, expected);
		OpenCL::ResidueOptions options;
		options.batchSize = 9;
		options.exponentBits = 128;
		options.prpLocalSize = 32;
		OpenCL::Profile profile;
		require(engine.residues(values, &profile, options) == expected, "Auto lanes GMP residue mismatch at " + std::to_string(bits) + " bits");
		require(profile.prpLanes == (bits < from ? 1u : 2u), "Auto ran " + std::to_string(profile.prpLanes) + " lanes at " + std::to_string(bits) + " bits");
	}
	OpenCL::Device fixed(platform, device, allowCpu), all(platform, device, allowCpu);
	fixed.setPRPLanes(4, 2000);
	all.setPRPLanes(2, 0);
	require(fixed.prpLanesFor(1999) == 1 && fixed.prpLanesFor(2000) == 4 && all.prpLanesFor(33) == 2 && all.prpLanesFor(3593) == 4,
	    "Set lanes differ by width");
	std::cout << "PASS Auto lanes: 1 lane below " << from << " bits and 2 from it on " << engine.description() << "; switch points "
	          << "1795 on gfx9, gfx10, gfx11 and gfx12; set lanes from their width\n";
}

int main(int argc, char **argv) {
	try {
		bool allowCpu = false, autoOnly = false;
		unsigned platform = 0, device = 0, selectedBits = 0,
		         selectedCount = 0, selectedLocal = 0, slice = 64, batch = 0, lanes = 1;
		for (int i = 1 ; i < argc ; ++i) {
			const std::string arg(argv[i]);
			if (arg == "--allow-cpu") {
				allowCpu = true;
				continue;
			}
			if (arg == "--auto-lanes") {
				autoOnly = true;
				continue;
			}
			if (i + 1 == argc) throw std::invalid_argument("Missing value for " + arg);
			const std::string value(argv[++i]);
			const unsigned number = OpenCL::checkedUint(OpenCL::parseUnsigned(value, arg.c_str()), arg.c_str());
			if (arg == "--platform")
				platform = number;
			else if (arg == "--device")
				device = number;
			else if (arg == "--bits")
				selectedBits = number;
			else if (arg == "--count")
				selectedCount = number;
			else if (arg == "--batch-size")
				batch = number;
			else if (arg == "--local-size")
				selectedLocal = number;
			else if (arg == "--slice-bits")
				slice = number;
			else if (arg == "--lanes")
				lanes = number;
			else
				throw std::invalid_argument("Unknown argument " + arg);
		}
		require(selectedBits <= 4096 && slice <= 4096, "Bit controls must be <=4096");
		require(lanes == 1 || lanes == 2 || lanes == 4 || lanes == 8, "Lanes must be 1, 2, 4 or 8");
		if (autoOnly) {
			autoLanes(platform, device, allowCpu);
			return 0;
		}
		{
			OpenCL::Device engine(platform, device, allowCpu);
			std::cout << "BEGIN " << engine.description() << std::endl;
			if (!selectedBits) {
				const unsigned fixtures = engine.checkArithmeticCarries(lanes);
				std::cout << "PASS direct Montgomery square GMP carry/borrow oracle: " << fixtures << " fixtures on " << lanes << " lanes\n";
			}
			// With several lanes, the widths are near the limits of one lane, and go up to the largest width that this
			// number of lanes supports.
			auto widths = selectedBits ? std::vector<unsigned>{selectedBits} : lanes == 1 ? std::vector<unsigned>{31, 33, 128, 257, 1152, 1153}
			                                                                            : std::vector<unsigned>{33, 257, 1153, 1536, 1792, 2048, 2560, 3072, 3592, 4092};
			if (lanes > 1) widths.erase(std::remove_if(widths.begin(), widths.end(), [&](unsigned bits) {return !OpenCL::laneDigits(bits, lanes);}), widths.end());
			uint64_t cases = 0, candidates = 0;
			for (unsigned bits : widths) {
				require(bits >= 2, "Candidate width must be >=2");
				const unsigned limbs = bits == 1152 ? 37 : OpenCL::arithmeticLimbs(bits);
				const unsigned count = selectedCount ? selectedCount : bits < 1000 ? 17
				                                                                   : 9;
				std::vector<mpz_class> values(count), expected(count);
				std::mt19937 random(0x5c001u + bits);
				for (unsigned i = 0 ; i < count ; ++i) {
					std::vector<uint32_t> words((bits + 31) / 32);
					for (auto &word : words) word = random();
					mpz_import(values[i].get_mpz_t(), words.size(), -1, 4, 0, 0, words.data());
					mpz_fdiv_r_2exp(values[i].get_mpz_t(), values[i].get_mpz_t(), bits);
					mpz_setbit(values[i].get_mpz_t(), bits - 1);
					mpz_setbit(values[i].get_mpz_t(), 0);
					if (i % 7 == 0) values[i] = (mpz_class(1) << bits) - 1;
					if (i % 7 == 1) values[i] = (mpz_class(1) << (bits - 1)) + 1;
					if (i % 7 == 2) values[i] = 3; // High limbs of zero, and a different exponent
					if (i % 7 == 3 && bits > 6) values[i] = (mpz_class(1) << bits) - 59;
					const mpz_class two = 2, exponent = values[i] - 1;
					mpz_powm(expected[i].get_mpz_t(), two.get_mpz_t(), exponent.get_mpz_t(), values[i].get_mpz_t());
				}
				auto locals = selectedLocal ? std::vector<unsigned>{selectedLocal} : std::vector<unsigned>{32};
				if (!selectedLocal && bits == 33 && lanes == 1) locals.push_back(3); // Not a power of two
				for (unsigned local : locals) {
					// With every mask, the last work-group is only partly occupied.
					const unsigned masks = bits == 33 || bits == 1153 ? 4 : 1;
					for (unsigned mask = 0 ; mask < masks ; ++mask) {
						OpenCL::ResidueOptions options;
						options.limbs = limbs;
						options.batchSize = batch ? batch : count;
						options.exponentBits = slice;
						options.prpLocalSize = local;
						options.lanes = lanes;
						auto oracle = expected;
						if (mask) {
							options.active.resize(count);
							for (unsigned i = 0 ; i < count ; ++i) {
								options.active[i] = mask == 1 ? i % 3 == 1 : mask == 2 ? i + 1 == count
								                                                       : false;
								if (!options.active[i]) oracle[i] = 0;
							}
						}
						OpenCL::Profile profile;
						const auto observed = engine.residues(values, &profile, options);
						require(observed == oracle, "GMP residue mismatch:"
						                            " bits=" +
						        std::to_string(bits) + " local=" + std::to_string(local) + " mask=" + std::to_string(mask));
						require(profile.candidates == count, "Candidate counter counted GPU threads");
						require(profile.prpKernelName == "prime_slice", "Executed another kernel than prime_slice");
						require(profile.prpLanes == lanes, "Executed another lane count");
						const uint64_t capacity = options.batchSize;
						const uint64_t maxCount = std::min<uint64_t>(count, capacity);
						const uint64_t minCount = count % capacity ? count % capacity : maxCount;
						// The number of work-items for each number under test. On an AMD GPU, each lane is a work-item.
						// On other devices, one work-item emulates all lanes.
						const uint64_t items = profile.maxPrpGlobal >= maxCount * lanes ? lanes : 1;
						require(profile.prpLocalSize == local &&
						        profile.prpKernelLimbs == limbs && profile.minPrpCount == minCount &&
						        profile.maxPrpCount == maxCount && profile.minPrpGlobal == OpenCL::checkedRoundUp(minCount * items, local, "test launch") &&
						        profile.maxPrpGlobal == OpenCL::checkedRoundUp(maxCount * items, local, "test launch"),
						    "Observed launch geometry differs from the physical candidate request");
						++cases;
						candidates += count;
					}
				}
				// Also calculates the residues in one launch without slices. The equal results verify that the state
				// persists between slices, also if the slices do not divide the exponent evenly.
				if (bits == 33 || bits == 1153) {
					OpenCL::ResidueOptions oneLaunch;
					oneLaunch.limbs = limbs;
					oneLaunch.batchSize = count;
					oneLaunch.exponentBits = 4096;
					oneLaunch.prpLocalSize = selectedLocal ? selectedLocal : 32;
					oneLaunch.lanes = lanes;
					require(engine.residues(values, nullptr, oneLaunch) == expected,
					    "Single-slice GMP residue mismatch at width " + std::to_string(bits));
					++cases;
					candidates += count;
				}
				std::cout << "PASS bits=" << bits << " lanes=" << lanes << " limbs=" << limbs
				          << " count=" << count << " cases=" << cases << std::endl;
			}
			OpenCL::Profile empty;
			require(engine.residues({}, &empty).empty() && !empty.candidates && !empty.dispatches,
			    "Empty call submitted work");
			std::cout << "PASS exact GMP candidates=" << candidates << " cases=" << cases
			          << " masks=dense,sparse,last,zero sliced+single-slice; radix uses true limb width\n";
		}
		return 0;
	} catch (const std::exception &error) {
		std::cerr << "FAIL: " << error.what() << '\n';
		return 1;
	}
}
