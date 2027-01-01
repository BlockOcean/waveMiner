// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

#include "pipeline_fixture.hpp"
#include "sieve_arguments.hpp"
using namespace OpenCL;
// Tests the ring of factor buffers in the Bucket sieve. The sieve queue fills the buffers before the consumer needs
// them. It must fill a slot again only after the consumer released the previous segment of this slot.
static void bucket(Device &engine, const SieveArguments &a) {
	auto o = a.options;
	o.segmentBits = 5;
	o.sieveWindowSegments = 2;
	o.sieveEpochSegments = 3;
	o.sieveSlicePrimeLimit = 7;
	o.batchSize = 7;
	o.pipelineDepth = 3;
	o.poolCapacity = 28;
	o.poolTargetFill = 7;
	o.poolMaxAgeMs = o.reservoirMaxAgeMs = 0;
	Job job;
	job.name = "bucket ring reused";
	job.count = 2083;
	job.base = (mpz_class(1) << 63) + 12345;
	job.step = 30;
	job.primes = {7, 11, 31, 37, 127, 1021};
	job.offsets = {0, 2, 2, 6};
	job.mandatory = {true, false, true, false};
	{
		// The 66 segments use a smaller ring. If the results are exact (check), the sieve filled no slot before the
		// consumer released it.
		const auto p = check(engine, job, o, false, 1);
		require(p.sieveWindows == 33 && p.preparedPositions == 2083, "rounds do not partition the reservation");
		require(p.maxBatchesInFlight <= 3 && p.configuredQueues == 4, "sieve queue counted as arithmetic depth");
		require(p.sieveRingSegments >= 2 && p.sieveRingSegments < 66, "ring was not reused");
		lifecycle(engine, o);
	}
	std::cout << "PASS Bucket lifecycle: ring reuse after release, cancellation, consumer failure and replacement\n";
}
int main(int argc, char **argv) {
	try {
		SieveArguments a(argc, argv);
		Device engine(a.platform, a.device, a.allowCpu);
		bucket(engine, a);
		return 0;
	} catch (const std::exception &e) {
		std::cerr << "FAIL lifecycle: " << e.what() << '\n';
		return 1;
	}
}
