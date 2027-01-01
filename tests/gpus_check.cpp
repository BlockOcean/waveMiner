// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

// Tests changes of the GPU settings during mining (GPUs.hpp). The test uses all OpenCL devices as GPUs. Invalid
// values must not change anything. Valid values must apply at the next start of the miner, and the counters for the
// averages must continue.
#include "GPUs.hpp"
#include "main.hpp"
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <thread>

static void require(const bool value, const std::string &message) {
	if (!value) throw std::runtime_error(message);
}

template <class F> static std::string failure(const F &f) {
	try {f();}
	catch (const std::exception &e) {return e.what();}
	return "nothing thrown";
}

// Starts the miner with these settings and waits until it has tested candidates.
static void mine(Core::Instance &miner, const Options &options) {
	const uint64_t before(miner.getTupleCounts().empty() ? 0 : miner.getTupleCounts()[0]);
	miner.init(options.miningConfig);
	require(miner.inited(), "the miner did not start: " + Core::formatContainer(miner.initMessages()));
	Core::Job job;
	job.id = 0;
	job.clearPreviousJobs = true;
	job.target = 1;
	job.target <<= 320;
	miner.addJob(job);
	miner.startThreads();
	const auto start(std::chrono::steady_clock::now());
	while (miner.getTupleCounts()[0] <= before) {
		require(miner.failure().empty(), miner.failure());
		require(Core::timeSince(start) < 200., "no candidate tested in 200 s");
		if (miner.availableJobs() == 0) {
			job.clearPreviousJobs = false;
			job.target += mpz_class(1) << 280;
			miner.addJob(job);
		}
		std::this_thread::sleep_for(std::chrono::milliseconds(20));
	}
}

int main() {
	logger.noDebugFile();
	try {
		Options options;
		Core::Configuration &s(options.miningConfig);
		s.pattern = {0, 2, 4, 2, 4, 6, 2};
		s.patternMin = {true, true, false, false, false, false, false};
		s.primeCountTarget = 7;
		s.primeCountMin = 5;
		s.initialBits = 320;
		s.initialTargetBits = 240;
		s.sieveBits = 18;
		s.sieveIterations = 8;
		options.gpuSettings = {{"PrimeTableLimit", "1000000"}, {"OpenCLBigPrimeStart", "0"}, {"OpenCLSegmentBits", "16"}, {"OpenCLBatchSize", "256"}, {"OpenCLPoolTargetFill", "256"}};
		GPUs gpus;
		gpus.select(options);
		require(!s.gpus.empty() && s.gpus[0].openCLBatchSize == 256 && gpus.names().size() == s.gpus.size(), "the settings at the start");
		if (s.gpus.size() == 2) { // Each GPU has its own prime table
			options.gpuSettings["PrimeTableLimit"] = "1000000, 500000";
			gpus.configure(options);
			require(s.gpus[0].primeTableLimit == 1000000 && s.gpus[1].primeTableLimit == 500000, "a prime table per GPU");
		}
		Core::Instance miner;
		mine(miner, options);
		const uint64_t tested(miner.getTupleCounts()[0]);
		gpus.startStats(miner);
		if (s.gpus.size() == 2) {
			const double deep(*Telemetry::expectedRatio(320., 1000000)), shallow(*Telemetry::expectedRatio(320., 500000)), together(gpus.expectedRatio(miner, 320.).value_or(0.));
			require(gpus.tableLimits(miner) == Telemetry::limitStr(500000) + " to " + Telemetry::limitStr(1000000), "the prime tables' limits: " + gpus.tableLimits(miner));
			require(deep < together && together < shallow, "the r expected of both GPUs lies between theirs");
		}
		else if (s.gpus.size() == 1) require(gpus.tableLimits(miner) == Telemetry::limitStr(1000000) && gpus.expectedRatio(miner, 320.) == Telemetry::expectedRatio(320., 1000000), "one GPU's prime table and expected r");

		// Changes during mining. Like the API, the test changes a copy of the options.
		const std::vector<std::pair<std::string, std::string>> wrong{{"OpenCLBatchSize", "x"}, {"OpenCLBatchSize", "1, 2, 3, 4, 5, 6, 7, 8, 9"}, {"GPUFan", "x"}};
		for (const auto &[key, value] : wrong) {
			Options changed(options);
			changed.gpuSettings[key] = value;
			require(failure([&]() {gpus.configure(changed);}).find(key) != std::string::npos && changed.miningConfig.gpus[0].openCLBatchSize == 256, key + " = "s + value + " is refused");
		}
		options.gpuSettings["OpenCLBatchSize"] = "128";
		gpus.configure(options);
		gpus.tune(options); // There is no tuning setting
		require(s.gpus[0].openCLBatchSize == 128 && miner.running() && gpus.names().size() == s.gpus.size(), "the settings changed while mining");
		Options tuned(options);
		tuned.gpuSettings["GPUPowerLimit"] = "-10";
		gpus.configure(tuned);
		require(failure([&]() {gpus.checkTuning(tuned.gpuSettings);}).rfind("GPU 0: ", 0) == 0, "tuning is refused for a device that is no card");
		miner.stop(true);
		mine(miner, options);
		require(miner.paramsStr().find("Batch Size: 128") != std::string::npos, "the new settings are mined with");
		require(miner.getTupleCounts()[0] > tested, "the counts go on");
		miner.stop();
	}
	catch (const std::exception &e) {
		flushConsole();
		std::cerr << "FAIL GPUs: " << e.what() << "\n";
		return 1;
	}
	flushConsole();
	std::cout << "PASS GPUs: settings changed while mining, wrong ones refused\n";
	return 0;
}
