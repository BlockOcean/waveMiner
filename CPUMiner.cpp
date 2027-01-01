// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

#include "CPUMiner.hpp"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>

using namespace std::chrono_literals;

namespace CPUMiner {
namespace {
// Returns a^-1 mod m, for 0 < a < m and gcd(a, m) = 1.
uint32_t inverseMod(const uint64_t a, const uint64_t m) {
	int64_t r0(static_cast<int64_t>(m)), r1(static_cast<int64_t>(a)), t0(0), t1(1);
	while (r1 != 0) {
		const int64_t q(r0/r1), r2(r0 - q*r1), t2(t0 - q*t1);
		r0 = r1; r1 = r2;
		t0 = t1; t1 = t2;
	}
	if (t0 < 0) t0 += static_cast<int64_t>(m);
	return static_cast<uint32_t>(t0);
}

// Converts a 64-bit value to a GMP number. The unsigned long of the GMP functions has only 32 bits on Windows.
mpz_class fromU64(const uint64_t value) {
	mpz_class n;
	mpz_import(n.get_mpz_t(), 1, -1, sizeof(value), 0, 0, &value);
	return n;
}

double secondsSince(const std::chrono::steady_clock::time_point &start) {
	return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}
}

Miner::~Miner() {
	stop();
}

bool Miner::init(const Setup &setup, std::string &error) {
	stop();
	_setup = setup;
	CPUSieve::Setup &s(_setup.sieve);
	const uint32_t members(static_cast<uint32_t>(s.members.size()));
	if (members == 0 || _setup.required.size() != members) {
		error = "The pattern and its required members do not agree";
		return false;
	}
	if (s.primes == nullptr || s.first >= s.count) {
		error = "There are no primes for the CPU sieve. Set a higher PrimeTableLimit.";
		return false;
	}
	if (_setup.threads == 0) _setup.threads = 1;
	try {
		// Calculates P^-1 mod p for each sieving prime, with the same indices as the primes. GMP calculates P mod p,
		// and the extended Euclidean algorithm calculates the inverse.
		const auto start(std::chrono::steady_clock::now());
		_inverses.assign(s.count, 0);
		const uint64_t n(s.count - s.first), perThread((n + _setup.threads - 1)/_setup.threads);
		std::vector<std::thread> threads;
		for (uint32_t t(0) ; t < _setup.threads ; t++) {
			const uint64_t begin(s.first + t*perThread), end(std::min(s.count, begin + perThread));
			if (begin >= end) break;
			threads.emplace_back([this, begin, end, &s] {
				for (uint64_t i(begin) ; i < end ; i++) {
					const uint64_t p(s.primes[i]);
					_inverses[i] = inverseMod(mpz_tdiv_ui(s.primorial.get_mpz_t(), p), p);
				}
			});
		}
		for (auto &thread : threads) thread.join();
		_inverseSeconds = secondsSince(start);
		s.inverses = _inverses.data();
		if (!_sieve.init(s, error)) return false;
		_segmentSize = uint64_t(1) << s.sieveBits;
		_bitmaps.assign(s.offsets.size(), std::vector<uint64_t>(_segmentSize/64));
	}
	catch (const std::bad_alloc&) {
		error = "There is not enough memory for the CPU sieve. Set a lower PrimeTableLimit or SieveWorkers.";
		return false;
	}
	return true;
}

void Miner::start(const Hooks &hooks) {
	stop();
	_hooks = hooks;
	for (auto &round : _rounds) {
		round.live = false;
		round.stepsLeft = round.chainsLeft = 0;
		round.checksLeft = 0;
	}
	_backlogLimit = 8ULL*_setup.threads;
	_slowJobs = 0;
	_failed = false;
	{
		std::lock_guard<std::mutex> lock(_timesMutex);
		_seconds = {};
		_start = std::chrono::steady_clock::now();
	}
	_running = true;
	_coordinator = std::thread(&Miner::_coordinate, this);
	for (uint32_t i(0) ; i < _setup.threads ; i++)
		_workers.emplace_back(&Miner::_work, this, static_cast<uint16_t>(i));
}

void Miner::stop() {
	_running = false;
	for (auto &round : _rounds) round.live = false;
	{
		std::lock_guard<std::mutex> lock(_mutex);
	}
	_taskReady.notify_all();
	_taskDone.notify_all();
	if (_coordinator.joinable()) _coordinator.join();
	for (auto &worker : _workers) worker.join();
	_workers.clear();
	std::lock_guard<std::mutex> lock(_mutex);
	_steps.clear();
	_sieves.clear();
	_checks.clear();
	_inSteps = false;
}

void Miner::invalidate() {
	for (auto &round : _rounds) round.live = false;
	{
		std::lock_guard<std::mutex> lock(_mutex);
		_dropDead();
	}
	_taskDone.notify_all();
}

void Miner::_dropDead() {
	for (auto *queue : {&_steps, &_sieves, &_checks}) {
		queue->erase(std::remove_if(queue->begin(), queue->end(), [this](const Task &task) {
			Round &round(_rounds[task.round]);
			if (round.live) return false;
			if (task.kind == Kind::Check) round.checksLeft--;
			else if (task.kind == Kind::Sieve) round.chainsLeft--;
			else round.stepsLeft--;
			return true;
		}), queue->end());
	}
}

bool Miner::_waitUntil(const std::function<bool()> &condition) {
	std::unique_lock<std::mutex> lock(_mutex);
	_taskDone.wait(lock, [&] {return !_running || condition();});
	return _running;
}

void Miner::_finished() {
	{ // Threads in _waitUntil check their condition under this lock, so they cannot miss the change
		std::lock_guard<std::mutex> lock(_mutex);
	}
	_taskDone.notify_all();
}

void Miner::_fail(const std::string &message, Round &round) {
	round.live = false;
	_failed = true;
	if (_hooks.failed) _hooks.failed(message);
}

void Miner::_coordinate() {
	const mpz_class &P(_setup.sieve.primorial);
	const uint32_t offsets(static_cast<uint32_t>(_setup.sieve.offsets.size())), threads(_setup.threads);
	const uint64_t backlogFloor(2ULL*threads), backlogCap(512ULL*threads);
	uint8_t slot(1);
	Job job;
	while (_running && !_failed) {
		if (!_hooks.nextJob(job)) {
			std::this_thread::sleep_for(1ms);
			continue;
		}
		slot ^= 1;
		Round &round(_rounds[slot]), &previous(_rounds[slot ^ 1]);
		// The checks of the earlier job in this slot read its M, so they must end first.
		if (!_waitUntil([&] {return round.checksLeft == 0;})) return;
		round.jobId = job.id;
		round.M = job.target + P - (job.target % P); // The proof of work of Riecoin decodes the offset from this M
		round.live = true;
		// If a new block arrived after the miner took the job, invalidate() possibly ran before `live` was set.
		if (job.generation != _hooks.generation()) {
			round.live = false;
			continue;
		}
		if (!_sieve.beginJob(round.M)) _slowJobs++;
		// All workers execute the tasks of a step, and the checks of the previous job fill the gaps. The second step
		// starts when the first step is complete. The next value of _backlogLimit depends on whether these checks were
		// sufficient.
		const bool binding(previous.checksLeft >= _backlogLimit);
		for (const Kind kind : {Kind::Remainders, Kind::Presieve}) {
			const uint32_t tasks(kind == Kind::Remainders ? _sieve.remainderTasks() : _sieve.presieveTasks());
			{
				std::lock_guard<std::mutex> lock(_mutex);
				round.stepsLeft = tasks;
				for (uint32_t t(0) ; t < tasks ; t++)
					_steps.push_back(Task{kind, slot, t, 0, 0, {}});
				if (kind == Kind::Remainders) {
					_inSteps = true;
					_dryInSteps = false;
					_minChecksInSteps = _checks.size();
				}
			}
			_taskReady.notify_all();
			if (!_waitUntil([&] {return round.stepsLeft == 0;})) return;
		}
		{
			std::lock_guard<std::mutex> lock(_mutex);
			_inSteps = false;
			if (_dryInSteps && binding) _backlogLimit = std::min(backlogCap, _backlogLimit*3/2 + threads);
			else if (!_dryInSteps && _minChecksInSteps > backlogFloor) _backlogLimit = std::max(backlogFloor, _backlogLimit - (_minChecksInSteps - backlogFloor)/2);
		}
		if (!round.live) continue;
		// One chain of segments for each offset.
		{
			std::lock_guard<std::mutex> lock(_mutex);
			round.chainsLeft = offsets;
			for (uint32_t j(0) ; j < offsets ; j++)
				_sieves.push_back(Task{Kind::Sieve, slot, j, 0, 0, {}});
		}
		_taskReady.notify_all();
		if (!_waitUntil([&] {return round.chainsLeft == 0;})) return;
		// The next job starts when the number of remaining checks of this job is small enough.
		if (!_waitUntil([&] {return !round.live || round.checksLeft <= _backlogLimit;})) return;
	}
}

void Miner::_work(const uint16_t id) {
	const size_t checksAhead(4ULL*_setup.threads + 16); // If more checks wait, they run before the sieve segments
	std::unique_lock<std::mutex> lock(_mutex);
	while (_running) {
		std::deque<Task> *queue(nullptr);
		if (!_steps.empty()) queue = &_steps;
		else if (!_sieves.empty() && _checks.size() <= checksAhead) queue = &_sieves;
		else if (!_checks.empty()) queue = &_checks;
		else if (!_sieves.empty()) queue = &_sieves;
		if (queue == nullptr) {
			if (_inSteps) _dryInSteps = true;
			_taskReady.wait(lock);
			continue;
		}
		const Task task(std::move(queue->front()));
		queue->pop_front();
		if (queue == &_checks && _inSteps) _minChecksInSteps = std::min<uint64_t>(_minChecksInSteps, _checks.size());
		lock.unlock();
		const auto start(std::chrono::steady_clock::now());
		size_t timeIndex(0);
		if (task.kind == Kind::Check) {
			_runCheck(task, id);
			timeIndex = 2;
		}
		else if (task.kind == Kind::Sieve) {
			_runSieve(task);
			timeIndex = 1;
		}
		else
			_runStep(task);
		{
			std::lock_guard<std::mutex> timesLock(_timesMutex);
			_seconds[timeIndex] += secondsSince(start);
		}
		lock.lock();
	}
}

void Miner::_runStep(const Task &task) {
	Round &round(_rounds[task.round]);
	try {
		if (task.kind == Kind::Remainders) _sieve.remainders(task.index, round.live);
		else _sieve.presieve(task.index, round.live);
	}
	catch (const std::bad_alloc&) {
		_fail("There is not enough memory for the CPU sieve (presieve). Set a lower SieveWorkers or PrimeTableLimit.", round);
	}
	round.stepsLeft--;
	_finished();
}

void Miner::_runSieve(const Task &task) {
	Round &round(_rounds[task.round]);
	const uint32_t j(task.index), s(task.segment);
	uint64_t *bitmap(_bitmaps[j].data());
	if (round.live) {
		try {
			_sieve.sieve(j, s, bitmap);
		}
		catch (const std::bad_alloc&) {
			_fail("There is not enough memory for the CPU sieve. Set a lower SieveWorkers or PrimeTableLimit.", round);
		}
	}
	if (round.live) {
		// Divides the survivors (the clear bits) into batches.
		std::vector<Task> batches;
		Task batch{Kind::Check, task.round, j, s, 0, {}};
		const uint64_t words(_segmentSize/64);
		for (uint64_t w(0) ; w < words ; w++) {
			uint64_t survivors(~bitmap[w]);
			while (survivors != 0) {
				batch.positions[batch.count++] = static_cast<uint32_t>(w*64 + __builtin_ctzll(survivors));
				if (batch.count == batchSize) {
					batches.push_back(batch);
					batch.count = 0;
				}
				survivors &= survivors - 1;
			}
		}
		if (batch.count > 0) batches.push_back(batch);
		// The decision to continue the chain occurs under the lock, because invalidate() drops queued tasks under the
		// same lock. Thus each chain ends exactly once.
		bool goesOn(false);
		{
			std::lock_guard<std::mutex> lock(_mutex);
			if (round.live) {
				round.checksLeft += batches.size();
				for (auto &b : batches) _checks.push_back(std::move(b));
				goesOn = s + 1 < _setup.sieve.segments;
				if (goesOn) _sieves.push_front(Task{Kind::Sieve, task.round, j, s + 1, 0, {}});
			}
		}
		_taskReady.notify_all();
		if (goesOn) return;
	}
	round.chainsLeft--;
	_finished();
}

void Miner::_runCheck(const Task &task, const uint16_t id) {
	Round &round(_rounds[task.round]);
	const auto &members(_setup.sieve.members);
	const uint32_t memberCount(static_cast<uint32_t>(members.size()));
	if (round.live) {
		thread_local std::array<mpz_class, batchSize> bases, numbers;
		std::array<uint32_t, batchSize> inPlay, lengths, done;
		bool primes[batchSize];
		std::vector<uint64_t> counts(memberCount + 1, 0);
		const mpz_class &P(_setup.sieve.primorial);
		const uint64_t offset(_setup.sieve.offsets[task.index]), first(static_cast<uint64_t>(task.segment)*_segmentSize);
		const mpz_class start(round.M + fromU64(offset));
		for (uint32_t c(0) ; c < task.count ; c++) { // n = M + o + P*f
			bases[c] = P*fromU64(first + task.positions[c]);
			mpz_add(bases[c].get_mpz_t(), bases[c].get_mpz_t(), start.get_mpz_t());
			inPlay[c] = c;
			lengths[c] = 0;
		}
		// Tests one member after the other, each for all candidates that remain, because the Fermat engine tests
		// several candidates in one vector. A candidate ends if a required member is not prime, or if too few members
		// remain for the minimum.
		uint32_t nInPlay(task.count), nDone(0);
		counts[0] = task.count;
		for (uint32_t k(0) ; k < memberCount && nInPlay > 0 && round.live ; k++) {
			for (uint32_t i(0) ; i < nInPlay ; i++)
				mpz_add_ui(numbers[i].get_mpz_t(), bases[inPlay[i]].get_mpz_t(), members[k]);
			CPUFermat::test(_setup.fermat, numbers.data(), nInPlay, primes);
			uint32_t kept(0);
			for (uint32_t i(0) ; i < nInPlay ; i++) {
				const uint32_t c(inPlay[i]);
				const bool required(k == 0 || _setup.required[k]);
				if (primes[i]) {
					counts[++lengths[c]]++;
					inPlay[kept++] = c;
				}
				else if (!required && static_cast<int64_t>(lengths[c]) + _setup.lengthTarget - 1 - static_cast<int64_t>(k) >= static_cast<int64_t>(_setup.lengthMin))
					inPlay[kept++] = c;
				else
					done[nDone++] = c;
			}
			nInPlay = kept;
		}
		for (uint32_t i(0) ; i < nInPlay ; i++) done[nDone++] = inPlay[i];
		if (round.live) {
			for (uint32_t i(0) ; i < nDone ; i++) {
				const uint32_t c(done[i]);
				if (lengths[c] >= _setup.lengthMin && lengths[c] > 0)
					_hooks.found(Found{round.jobId, id, bases[c], lengths[c], first + task.positions[c], offset});
			}
			_hooks.counts(counts);
		}
	}
	round.checksLeft--;
	_finished();
}

std::string Miner::timesStr() const {
	std::array<double, 3> seconds;
	double total;
	{
		std::lock_guard<std::mutex> lock(_timesMutex);
		seconds = _seconds;
		total = static_cast<double>(_setup.threads)*secondsSince(_start);
	}
	if (total <= 0.) return "";
	std::ostringstream oss;
	oss << std::fixed << std::setprecision(1) << "CPU time: presieve " << 100.*seconds[0]/total << "%, sieve " << 100.*seconds[1]/total
	    << "%, Fermat tests " << 100.*seconds[2]/total << "%, waiting " << std::max(0., 100.*(1. - (seconds[0] + seconds[1] + seconds[2])/total))
	    << "% (" << _setup.threads << " threads, Fermat test: " << CPUFermat::name(_setup.fermat) << ", sieve: " << CPUSieve::name(_sieve.isa());
	if (_slowJobs) oss << ", " << _slowJobs.load() << " jobs with GMP remainders";
	oss << ")";
	return oss.str();
}
}
