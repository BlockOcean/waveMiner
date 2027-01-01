// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

// Tests the cache for the binaries of the programs. A start with cached binaries must calculate the same residues as
// a build from the source (the self test, and prime_slice with several slices). A cache file can be out of date,
// damaged or truncated, or the driver can refuse it. The engine must then build the program from the source and
// replace the file.
// --together N: N engines start at the same time, and each engine needs the program for 1153 bits. On one device,
// they have the same cache key. One engine builds the program, and the other engines wait and use its binary, with
// and without a cache. With a cache file, one engine loads it once. With --spread, the engines use N devices,
// starting at `device` (POCL_DEVICES="cpu cpu"). Their keys are different, so each engine builds its own program.
// --ahead: an engine at 1153 bits builds the programs for the next smaller and larger widths (1148 and 1157 bits) in
// advance. At the same time, a second engine starts at 1157 bits. Each program must be built only once, and an engine
// at these widths must load it.
// --ahead-lanes: an engine with Auto lanes at 1794 bits uses one lane and 62 digits. It builds two programs in
// advance. One is the program for 1795 bits, for which Auto selects 2 lanes. The other is the program for 1788 bits
// (56 limbs). An engine at these widths must load both.
#include "OpenCL.hpp"
#include "Checked.hpp"
#include "program_cache_file.hpp"
#include <chrono>
#include <iostream>
#include <map>
#include <random>
#include <thread>

namespace fs = std::filesystem;
using ProgramCacheFile::read;
using ProgramCacheFile::write;

static void require(bool ok, const std::string &message) {
	if (!ok) throw std::runtime_error(message);
}

struct Start {
	std::vector<mpz_class> residues;
	OpenCL::ProgramReport report;
};

int main(int argc, char **argv) {
	try {
		bool allowCpu = false, spread = false, ahead = false, aheadLanes = false;
		unsigned platform = 0, device = 0, together = 0;
		fs::path folder;
		for (int i = 1 ; i < argc ; ++i) {
			const std::string arg(argv[i]);
			if (arg == "--allow-cpu" || arg == "--spread" || arg == "--ahead" || arg == "--ahead-lanes") {
				(arg == "--spread" ? spread : arg == "--ahead" ? ahead : arg == "--ahead-lanes" ? aheadLanes : allowCpu) = true;
				continue;
			}
			if (i + 1 == argc) throw std::invalid_argument("Missing value for " + arg);
			const std::string value(argv[++i]);
			if (arg == "--folder")
				folder = value;
			else if (arg == "--platform")
				platform = OpenCL::checkedUint(OpenCL::parseUnsigned(value, "--platform"), "--platform");
			else if (arg == "--device")
				device = OpenCL::checkedUint(OpenCL::parseUnsigned(value, "--device"), "--device");
			else if (arg == "--together")
				together = OpenCL::checkedUint(OpenCL::parseUnsigned(value, "--together"), "--together");
			else
				throw std::invalid_argument("Unknown argument " + arg);
		}
		require(!folder.empty(), "Usage: program-cache-check --folder DIR [--allow-cpu] [--platform N] [--device N] [--together N [--spread] | --ahead | --ahead-lanes]");
		require(together != 1 && together <= 16, "--together must be 2..16");
		if (OpenCL::devices().empty()) return 77;
		if (spread && OpenCL::devices().size() < device + together) return 77;
		fs::remove_all(folder);
		// Two widths with slices as in mining. The self test adds its own widths.
		std::vector<mpz_class> numbers;
		std::mt19937 random(0xcac4e);
		for (unsigned bits : {33u, 1153u})
			for (unsigned i = 0 ; i < 9 ; ++i) {
				std::vector<uint32_t> words((bits + 31) / 32);
				for (auto &word : words) word = random();
				mpz_class n;
				mpz_import(n.get_mpz_t(), words.size(), -1, 4, 0, 0, words.data());
				mpz_fdiv_r_2exp(n.get_mpz_t(), n.get_mpz_t(), bits);
				mpz_setbit(n.get_mpz_t(), bits - 1);
				mpz_setbit(n.get_mpz_t(), 0);
				if (i == 0) mpz_nextprime(n.get_mpz_t(), n.get_mpz_t());
				numbers.push_back(n);
			}
		std::vector<mpz_class> expected;
		for (const auto &n : numbers) {
			mpz_class r, two = 2, e = n - 1;
			mpz_powm(r.get_mpz_t(), two.get_mpz_t(), e.get_mpz_t(), n.get_mpz_t());
			expected.push_back(r);
		}
		auto start = [&](const fs::path &cache) {
			const auto begin = std::chrono::steady_clock::now();
			OpenCL::Device engine(platform, device, allowCpu);
			engine.setProgramCache(cache);
			engine.selfTest();
			Start result;
			OpenCL::ResidueOptions options;
			options.exponentBits = 128;
			options.prpLocalSize = 32;
			result.residues = engine.residues(numbers, nullptr, options);
			require(result.residues == expected, "Residues differ from GMP");
			result.report = engine.programReport();
			std::cout << "  start " << std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count()
			          << " s: " << result.report.text() << std::endl;
			return result;
		};

		if (ahead) {
			auto engine = [&](bool buildAhead) {
				auto made = std::make_unique<OpenCL::Device>(platform, device, allowCpu);
				made->setProgramCache(folder);
				made->setProgramBuildAhead(buildAhead);
				return made;
			};
			auto show = [](const std::string &name, const OpenCL::ProgramReport &report) {
				std::cout << "  " << name << ": " << report.text().substr(0, report.text().find("; cache ")) << '\n';
				for (const auto &issue : report.issues) std::cout << "    " << issue << '\n';
			};
			std::cout << "Build ahead around 1153 bits (37 limbs, 40 digits) while another engine starts at 1157 bits\n";
			auto first = engine(true);
			first->selfTest(1153);
			first->buildAhead(1153);
			auto second = engine(false);
			second->selfTest(1157); // Builds the program with 37 limbs and 41 digits, waits for it, or loads it
			OpenCL::waitForProgramsAhead();
			const auto a = first->programReport(), b = second->programReport();
			show("1153-bit engine", a);
			show("1157-bit engine", b);
			// Only the background thread builds the program with 36 limbs and 40 digits (1148 bits). Either the
			// background thread or the second engine builds the program with 37 limbs and 41 digits, but only once.
			require(a.built == 1 && a.stored == 1 && a.issues.empty() && b.issues.empty() && b.built + b.shared + b.loaded == 1,
			    "Unexpected builds or issues");
			require(a.ahead + b.built == 2, "Expected 2 builds of the neighbouring programs, found " + std::to_string(a.ahead + b.built));
			require(ProgramCacheFile::files(folder).size() == 3 && ProgramCacheFile::files(folder, ".tmp").empty(), "Cache files: three programs, no temporaries");
			std::cout << "An engine at 1148, 1157 and 1153 bits\n";
			auto third = engine(true);
			for (unsigned bits : {1148u, 1157u, 1153u}) third->selfTest(bits);
			third->buildAhead(1153); // This process already requested these programs
			OpenCL::waitForProgramsAhead();
			const auto c = third->programReport();
			show("engine", c);
			require(c.loaded == 3 && !c.built && !c.shared && !c.ahead && c.issues.empty(), "The programs built ahead were not loaded");
			fs::remove_all(folder);
			std::cout << "PASS: neighbouring programs built once ahead and loaded at their widths\n";
			return 0;
		}
		if (aheadLanes) {
			auto engine = [&] {
				auto made = std::make_unique<OpenCL::Device>(platform, device, allowCpu);
				made->setPRPLanes(0, 0); // Auto
				made->setProgramCache(folder);
				made->setProgramBuildAhead(true);
				return made;
			};
			auto show = [](const std::string &name, const OpenCL::ProgramReport &report) {
				std::cout << "  " << name << ": " << report.text().substr(0, report.text().find("; cache ")) << '\n';
				for (const auto &issue : report.issues) std::cout << "    " << issue << '\n';
			};
			std::cout << "Build ahead around 1794 bits with Auto lanes: one lane to 1794 bits, 2 lanes from 1795\n";
			auto first = engine();
			require(first->prpLanesFor(1794) == 1 && first->prpLanesFor(1795) == 2, "Auto lanes: expected 1 lane at 1794 bits and 2 at 1795");
			first->selfTest(1794);
			first->buildAhead(1794);
			OpenCL::waitForProgramsAhead();
			const auto a = first->programReport();
			show("1794-bit engine", a);
			require(a.built == 1 && a.stored == 1 && a.ahead == 2 && a.issues.empty(), "Expected the 1794-bit build and 2 builds ahead");
			require(ProgramCacheFile::files(folder).size() == 3 && ProgramCacheFile::files(folder, ".tmp").empty(), "Cache files: three programs, no temporaries");
			std::cout << "An engine at 1795 and 1788 bits\n";
			auto second = engine();
			for (unsigned bits : {1795u, 1788u}) second->selfTest(bits);
			const auto b = second->programReport();
			show("engine", b);
			require(b.loaded == 2 && !b.built && !b.shared && b.issues.empty(), "The 2-lane program (1795 bits) and the 1788-bit one were not loaded from the builds ahead");
			fs::remove_all(folder);
			std::cout << "PASS: the programs Auto picks next, 2 lanes included, built ahead and loaded\n";
			return 0;
		}
		if (together) {
			std::vector<mpz_class> wide, wideExpected;
			for (size_t i = 0 ; i < numbers.size() ; ++i)
				if (mpz_sizeinbase(numbers[i].get_mpz_t(), 2) == 1153) {
					wide.push_back(numbers[i]);
					wideExpected.push_back(expected[i]);
				}
			// Starts all engines and returns the sum of their reports.
			auto startTogether = [&](const fs::path &cache) {
				const auto begin = std::chrono::steady_clock::now();
				std::vector<std::unique_ptr<OpenCL::Device>> engines;
				for (unsigned i = 0 ; i < together ; ++i) {
					engines.push_back(std::make_unique<OpenCL::Device>(platform, device + (spread ? i : 0), allowCpu));
					engines.back()->setProgramCache(cache);
				}
				std::vector<std::string> errors(together);
				std::vector<std::thread> threads;
				for (unsigned i = 0 ; i < together ; ++i)
					threads.emplace_back([&, i] {
						try {
							engines[i]->selfTest(1153);
							OpenCL::ResidueOptions options;
							options.exponentBits = 128;
							options.prpLocalSize = 32;
							if (engines[i]->residues(wide, nullptr, options) != wideExpected) errors[i] = "Residues differ from GMP";
						} catch (const std::exception &e) { errors[i] = e.what(); }
					});
				for (auto &thread : threads) thread.join();
				OpenCL::ProgramReport total;
				for (unsigned i = 0 ; i < together ; ++i) {
					require(errors[i].empty(), "Engine " + std::to_string(i) + ": " + errors[i]);
					const auto report = engines[i]->programReport();
					std::cout << "    engine " << i << ": " << report.text() << '\n';
					total.built += report.built;
					total.loaded += report.loaded;
					total.stored += report.stored;
					total.rejected += report.rejected;
					total.shared += report.shared;
				}
				std::cout << "  start " << std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count() << " s: "
				          << total.built << " built, " << total.loaded << " loaded, " << total.shared << " shared, " << total.stored << " stored" << std::endl;
				return total;
			};
			const unsigned others = spread ? 0 : together - 1, builds = spread ? together : 1;
			std::cout << together << (spread ? " devices" : " engines on one device") << " start together without a cache\n";
			const auto plain = startTogether({});
			require(plain.built == builds && plain.shared == others && !plain.loaded && !fs::exists(folder),
			    "Expected " + std::to_string(builds) + " builds and " + std::to_string(others) + " shared programs without a cache");
			std::cout << "First start together: build and store\n";
			const auto first = startTogether(folder);
			require(first.built == builds && first.stored == builds && first.shared == others && !first.loaded && !first.rejected,
			    "Expected " + std::to_string(builds) + " builds and stores and " + std::to_string(others) + " shared programs");
			require(ProgramCacheFile::files(folder).size() == builds && ProgramCacheFile::files(folder, ".tmp").empty(), "Cache files: one per key, no temporaries");
			std::cout << "Cached start together\n";
			const auto cached = startTogether(folder);
			require(!cached.built && cached.loaded == builds && cached.shared == others && !cached.rejected,
			    "Expected " + std::to_string(builds) + " loads and " + std::to_string(others) + " shared programs from the cache");
			fs::remove_all(folder);
			std::cout << "PASS: " << together << (spread ? " devices with their own keys each built once" : " engines with one key built once")
			          << "; " << others << " took another engine's binary per start\n";
			return 0;
		}

		std::cout << "Source builds without a cache\n";
		const auto plain = start({});
		const unsigned programs = plain.report.built;
		require(programs >= 2 && !plain.report.loaded && !plain.report.stored && !fs::exists(folder),
		    "A start without a cache used or wrote one");

		std::cout << "First start: build and store\n";
		const auto first = start(folder);
		require(first.residues == plain.residues, "Stored start differs from the source build");
		require(first.report.built == programs && first.report.stored == programs && !first.report.loaded && !first.report.rejected,
		    "First start did not build and store every program");
		require(ProgramCacheFile::files(folder).size() == programs && ProgramCacheFile::files(folder, ".tmp").empty(), "Cache files: one per program, no temporaries");

		std::cout << "Cached start\n";
		const auto cached = start(folder);
		require(cached.residues == plain.residues, "Cached start differs from the source build");
		require(cached.report.loaded == programs && !cached.report.built && !cached.report.rejected,
		    "Cached start rebuilt a program");

		// Damages each file in a different way, in the order of this list. One start must refuse each file with the
		// correct reason and build its program again. The next start must load all files.
		struct Damage {
			std::string name, reason;
			std::function<std::string(const std::string &)> apply;
		};
		const std::vector<Damage> damages{
		    {"corrupt binary", "the checksum is incorrect", [](const std::string &bytes) {
			     auto copy = bytes;
			     copy[copy.size() - copy.size() / 3] ^= 0x5a;
			     return copy;
		     }},
		    {"truncated file", "the file does not have the correct length", [](const std::string &bytes) {
			     return bytes.substr(0, bytes.size() - 100);
		     }},
		    {"empty file", "the header is not readable", [](const std::string &) {
			     return std::string();
		     }},
		    {"older driver", "the file is for a different driver or program", [](const std::string &bytes) {
			     auto copy = bytes;
			     const auto at = copy.find(" | driver ");
			     require(at != std::string::npos, "Key without a driver");
			     return copy.insert(at + 10, "old ");
		     }},
		    {"older kernel source", "the file is for a different driver or program", [](const std::string &bytes) {
			     auto copy = bytes;
			     const auto at = copy.find(" | source ");
			     require(at != std::string::npos, "Key without a source hash");
			     copy[at + 10] = copy[at + 10] == '0' ? '1' : '0';
			     return copy;
		     }},
		    // The format of this file is correct, but the driver refuses its binary.
		    {"binary refused by the driver", "OpenCL", [](const std::string &bytes) {
			     std::string garbage(4096, '\0');
			     std::mt19937 noise(7);
			     for (auto &c : garbage) c = char(noise());
			     return ProgramCacheFile::withBinary(bytes, garbage);
		     }}};
		std::cout << "Damaged files\n";
		std::map<std::string, const Damage *> damaged;
		const auto files = ProgramCacheFile::files(folder);
		for (size_t i = 0 ; i < files.size() ; ++i) {
			const auto &damage = damages[i % damages.size()];
			write(files[i], damage.apply(read(files[i])));
			damaged[files[i].filename().u8string()] = &damage;
			std::cout << "  " << files[i].filename().u8string() << ": " << damage.name << '\n';
		}
		const auto rebuilt = start(folder);
		require(rebuilt.residues == plain.residues, "Rebuilt start differs from the source build");
		require(rebuilt.report.rejected == programs && rebuilt.report.built == programs && rebuilt.report.stored == programs && !rebuilt.report.loaded && rebuilt.report.issues.size() == programs, "Not every damaged file was rejected, rebuilt and stored");
		for (const auto &issue : rebuilt.report.issues) {
			const auto file = issue.substr(0, issue.find(':'));
			require(damaged.count(file) && issue.find(": Built again, because ") != std::string::npos && issue.find(damaged[file]->reason) != std::string::npos,
			    "Issue '" + issue + "' does not match its damage");
		}
		const auto again = start(folder);
		require(again.residues == plain.residues && again.report.loaded == programs && !again.report.built, "Rebuilt files were not loaded");

		std::cout << "Unwritable cache folder\n";
		const fs::path blocker = folder / "blocker";
		write(blocker, "a file, not a folder");
		const auto unwritable = start(blocker / "cache");
		require(unwritable.residues == plain.residues && unwritable.report.built == programs && !unwritable.report.stored && unwritable.report.issues.size() == programs && unwritable.report.issues[0].find("Not saved") != std::string::npos,
		    "An unwritable cache must only cost the store");
		fs::remove_all(folder);
		std::cout << "PASS: " << programs << " programs; cached starts match source builds; corrupt, truncated, empty, stale and refused files rebuilt\n";
		return 0;
	} catch (const std::exception &error) {
		std::cerr << "FAIL: " << error.what() << '\n';
		return 1;
	}
}
