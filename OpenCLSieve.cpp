// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

#include "OpenCLSieve.hpp"

namespace OpenCL {
void Device::runSieve(const mpz_class &base, const mpz_class &primorial, uint64_t factorCount,
    const std::vector<uint64_t> &offsets, const std::function<bool()> &cancelRequested,
    const std::function<void(const SieveReceipt &)> &consume, Profile *output) {
	auto &d = *impl_;
	std::lock_guard<std::mutex> lock(d.mutex);
	bool stopped = false;
	auto cancelled = [&] {
		return stopped = stopped || cancelRequested();
	};
	if (output) *output = {};
	d.nextSieve.reset();
	if (!d.configured) throw std::logic_error("The sieve is not configured");
	if (d.table.active && primorial != d.table.primorial) throw std::invalid_argument("The job and the prime table on the GPU have different primorials (setPrimorial)");
	if (base <= 1 || mpz_even_p(base.get_mpz_t()) || primorial <= 0 || mpz_odd_p(primorial.get_mpz_t()) ||
	    !factorCount || offsets.empty() || offsets.size() > 64 || offsets.front()) throw std::invalid_argument("The job for the sieve is invalid");
	for (size_t i = 0 ; i < offsets.size() ; ++i)
		if ((offsets[i] & 1) || (i && offsets[i] < offsets[i - 1])) throw std::invalid_argument("The offsets for the sieve are invalid");
	const auto end = checkedAdd(d.pipeline.factorOrigin, factorCount, "factor end");
	auto wide = [](uint64_t value) {
		mpz_class n;
		mpz_import(n.get_mpz_t(), 1, -1, 8, 0, 0, &value);
		return n;
	};
	const mpz_class maximum = base + primorial * wide(end - 1) + wide(offsets.back());
	const auto bits = mpz_sizeinbase(maximum.get_mpz_t(), 2);
	if (bits > maxBits) throw std::invalid_argument("The candidates of the sieve have more than 4096 bits");
	const unsigned limbs = (bits + 31) / 32;
	Profile profile;
	Impl::Commands commands(d);
	const auto started = Clock::now();
	struct Summary {
		Impl &d;
		Profile &p;
		Profile *out;
		Clock::time_point start;
		~Summary() {
			try {
				d.drain();
			} catch (...) { d.discardPending(); }
			p.hostSeconds = elapsed(start);
			p.bufferBytes = d.memoryUsed;
			p.peakBufferBytes = d.memoryPeak;
			if (out) {
				try {
					*out = p;
				} catch (...) {}
			}
		}
	} summary{d, profile, output, started};
	profile.minJobBits = profile.maxJobBits = bits;
	profile.minLimbs = profile.maxLimbs = limbs;
	Impl::BucketSieve producer(d, limbs, offsets, factorCount, base, primorial, &profile, cancelled, [] {});
	Impl::SieveSegment segment;
	while (producer.next(segment)) {
		SieveReceipt receipt{segment.origin, segment.span, segment.count, {}};
		if (d.pipeline.captureSieve && segment.count) {
			receipt.factors.resize(segment.count);
			d.read(segment.factors, checkedBytes(segment.count, 4, "diagnostic factors"), receipt.factors.data(), profile);
		}
		if (cancelled()) return;
		profile.sievePositions += segment.span;
		consume(receipt);
	}
	producer.drain();
}
// Tests bucket_reduce through bucket_advance, which moves roots by a span. Divisors of the numbers from span - 3 to
// span + 3 as moduli place the float quotient next to an integer. The other moduli test the limits of each path
// (q > span, q >= 2^12 and the hardware remainder).
void Device::checkBucketReduce() {
	auto &d = *impl_;
	std::lock_guard<std::mutex> lock(d.mutex);
	Profile p;
	Impl::Commands commands(d);
	for (const uint32_t span : {1u, 4095u, 4096u, 4097u, 1999999874u, 2047006141u, 2147483647u, 2147483648u}) {
		std::vector<cl_uint> moduli{1, 2, 3, 4095, 4096, 4097, 65537, 2147483647u, 2147483648u, 2147483649u, 4294967291u, UINT32_MAX};
		for (int64_t n = int64_t(span) - 3 ; n <= int64_t(span) + 3 ; ++n) {
			if (n < 2) continue;
			for (int64_t f = 2 ; f * f <= n ; ++f)
				if (n % f == 0) {
					moduli.push_back(cl_uint(f));
					moduli.push_back(cl_uint(n / f));
				}
			moduli.push_back(cl_uint(n));
		}
		std::vector<cl_uint> roots(moduli.size()), expected(moduli.size());
		for (size_t i = 0 ; i < moduli.size() ; ++i) {
			const uint64_t q = moduli[i];
			roots[i] = cl_uint(i % 2 ? q - 1 : 0);
			expected[i] = cl_uint((roots[i] + q - span % q) % q);
		}
		const size_t bytes = moduli.size() * 4;
		auto modulus = d.buffer("reduceModuli", bytes), root = d.buffer("reduceRoots", bytes);
		d.write(modulus, bytes, moduli.data(), p);
		d.write(root, bytes, roots.data(), p);
		d.launch(1, "bucket_advance", moduli.size(), p, p.rootSeconds, modulus, root, cl_uint(moduli.size()), span);
		d.read(root, bytes, roots.data(), p);
		for (size_t i = 0 ; i < moduli.size() ; ++i)
			if (roots[i] != expected[i]) throw std::runtime_error("bucket_advance returned an incorrect root for the span " + std::to_string(span) + " and the modulus " + std::to_string(moduli[i]));
	}
}
}
