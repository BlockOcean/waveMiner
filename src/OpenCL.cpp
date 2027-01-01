// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

#include "OpenCLDevice.hpp"
#include "kernel_source.hpp"
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <fstream>
#include <random>
#include <set>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#else
#include <dlfcn.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace OpenCL {
Api::Api() {
#ifdef _WIN32
	library = reinterpret_cast<void *>(LoadLibraryExW(L"OpenCL.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32));
#else
	library = dlopen("libOpenCL.so.1", RTLD_NOW | RTLD_LOCAL);
#endif
	if (!library) throw std::runtime_error("waveMiner did not find the OpenCL loader. Install the driver or the OpenCL runtime of your GPU.");
	try {
#define LOAD(name) name = reinterpret_cast<decltype(name)>(symbol(#name));
		OPENCL_FUNCTIONS(LOAD)
#undef LOAD
	} catch (...) {
		close();
		throw;
	}
}
void *Api::symbol(const char *name) {
#ifdef _WIN32
	auto value = reinterpret_cast<void *>(GetProcAddress(static_cast<HMODULE>(library), name));
#else
	auto value = dlsym(library, name);
#endif
	if (!value) throw std::runtime_error(std::string("The OpenCL loader does not have the function ") + name);
	return value;
}
void Api::close() {
#ifdef _WIN32
	if (library) FreeLibrary(static_cast<HMODULE>(library));
#else
	if (library) dlclose(library);
#endif
	library = nullptr;
}

namespace {

template <class Handle, class Function>
std::string info(Function function, Handle handle, cl_uint key) {
	size_t size = 0;
	check(function(handle, key, 0, nullptr, &size), "OpenCL info size");
	std::string value(size, '\0');
	check(function(handle, key, size, value.data(), nullptr), "OpenCL info");
	// Some OpenCL loaders report a buffer that is longer than the string. The zeros at its end must not appear in
	// messages or in the comparison of extension names.
	const auto end = value.find('\0');
	if (end != std::string::npos) value.resize(end);
	return value;
}

// The cache for program binaries (Device::setProgramCache). There is one file for each combination of device and build
// options. It contains one line with the format, one with the key, and one with the size and the FNV-1a hash of the
// binary. The binary follows these lines. The key consists of the device, the driver, the hash of the kernel source and
// the build options. A new driver or a new kernel source changes the key, but not the name of the file. Therefore, the
// new build replaces the file.
uint64_t fnv1a(const void *data, size_t size, uint64_t hash = 0xcbf29ce484222325ull) {
	const auto bytes = static_cast<const unsigned char *>(data);
	for (size_t i = 0 ; i < size ; ++i) {
		hash ^= bytes[i];
		hash *= 0x100000001b3ull;
	}
	return hash;
}
std::string hex64(uint64_t value) {
	char text[17];
	std::snprintf(text, sizeof(text), "%016llx", static_cast<unsigned long long>(value));
	return text;
}
constexpr const char *cacheFormat = "waveMiner OpenCL program cache 1";
// Reads the program for `key` into `binary`. Returns an empty string, or the reason why the file is not usable.
std::string readCache(const std::filesystem::path &file, const std::string &key, std::vector<unsigned char> &binary) {
	std::ifstream in(file, std::ios::binary);
	std::string format, stored, sizes;
	if (!in || !std::getline(in, format) || format != cacheFormat || !std::getline(in, stored) || !std::getline(in, sizes))
		return "the header is not readable";
	if (stored != key) return "the file is for a different driver or program";
	unsigned long long size = 0, hash = 0;
	if (std::sscanf(sizes.c_str(), "%llu %llx", &size, &hash) != 2 || !size || size > (1ull << 30)) return "the size is invalid";
	binary.resize(size);
	if (!in.read(reinterpret_cast<char *>(binary.data()), std::streamsize(size)) || in.peek() != std::char_traits<char>::eof())
		return "the file does not have the correct length";
	if (fnv1a(binary.data(), binary.size()) != hash) return "the checksum is incorrect";
	return {};
}
// Writes a temporary file and then renames it, so that no reader can see an incomplete file. Returns an empty string if
// the file is saved, or the reason for the failure.
std::string writeCache(const std::filesystem::path &file, const std::string &key, const std::vector<unsigned char> &binary) {
	std::error_code error;
	std::filesystem::create_directories(file.parent_path(), error);
	if (error) return "waveMiner could not create the folder (" + error.message() + ")";
	auto temporary = file;
	temporary += "." + hex64(uint64_t(std::random_device{}()) << 32 ^ uint64_t(Clock::now().time_since_epoch().count())) + ".tmp";
	{
		std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
		out << cacheFormat << '\n'
		    << key << '\n'
		    << binary.size() << ' ' << hex64(fnv1a(binary.data(), binary.size())) << '\n';
		out.write(reinterpret_cast<const char *>(binary.data()), std::streamsize(binary.size()));
		out.close();
		if (!out) {
			std::filesystem::remove(temporary, error);
			return "waveMiner could not write the file";
		}
	}
	std::filesystem::rename(temporary, file, error);
	if (error) {
		std::error_code ignored;
		std::filesystem::remove(temporary, ignored);
		return "waveMiner could not rename the file (" + error.message() + ")";
	}
	return {};
}

// The program builds that run in this process, by cache key. When several GPUs need the same program at the same time,
// only the first GPU builds or loads it. The other GPUs wait and then create their program from its binary. An entry
// exists only while its build runs. A GPU that needs the program later uses the cache file.
class ProgramBuilds {
public:
	struct Build {
		bool done = false;
		unsigned waiting = 0;
		// After the build, this is empty if the build failed or if there is no binary.
		std::vector<unsigned char> binary;
	};
	// Returns nullptr if the caller must build the program and then call finish(). If a different thread already builds
	// it, this function waits and returns the finished build.
	std::shared_ptr<const Build> join(const std::string &key) {
		std::unique_lock<std::mutex> lock(mutex_);
		const auto found = running_.find(key);
		if (found == running_.end()) {
			running_.emplace(key, std::make_shared<Build>());
			return nullptr;
		}
		const auto build = found->second;
		++build->waiting;
		finished_.wait(lock, [&] { return build->done; });
		return build;
	}
	// Starts a build of `key` if none runs, and does not wait. Returns true if the caller must build the program and
	// then call finish().
	bool claim(const std::string &key) {
		std::lock_guard<std::mutex> lock(mutex_);
		return running_.emplace(key, std::make_shared<Build>()).second;
	}
	// Returns true if a thread waits for the running build of `key` and needs its binary.
	bool awaited(const std::string &key) {
		std::lock_guard<std::mutex> lock(mutex_);
		const auto found = running_.find(key);
		return found != running_.end() && found->second->waiting;
	}
	void finish(const std::string &key, std::vector<unsigned char> binary) {
		std::lock_guard<std::mutex> lock(mutex_);
		const auto found = running_.find(key);
		if (found == running_.end()) return;
		found->second->binary = std::move(binary);
		found->second->done = true;
		running_.erase(found);
		finished_.notify_all();
	}

private:
	std::mutex mutex_;
	std::condition_variable finished_;
	std::map<std::string, std::shared_ptr<Build>> running_;
};
ProgramBuilds &programBuilds() {
	static ProgramBuilds builds;
	return builds;
}

// Returns the binary of a program. If the driver returns none, the result is empty, and `issue` contains the reason.
std::vector<unsigned char> programBinary(Api &api, cl_program program, std::string &issue) {
	size_t size = 0;
	if (api.clGetProgramInfo(program, CL_PROGRAM_BINARY_SIZES, sizeof(size), &size, nullptr) != CL_SUCCESS || !size) {
		issue = "the driver returned no program binary";
		return {};
	}
	std::vector<unsigned char> binary(size);
	unsigned char *data = binary.data();
	if (api.clGetProgramInfo(program, CL_PROGRAM_BINARIES, sizeof(data), &data, nullptr) != CL_SUCCESS) {
		issue = "waveMiner could not read the program binary";
		return {};
	}
	return binary;
}

// Executes the builds of Device::setProgramBuildAhead. One background thread with low priority builds the programs in
// the queue, one at a time, and saves them in the cache. It builds each key only once in a process. A GPU that needs a
// program during its build waits for it (ProgramBuilds). At the end of the process, this class discards the programs in
// the queue and waits for the running build.
class ProgramsAhead {
public:
	// This creates the ProgramBuilds object first, so that it exists longer than this object.
	ProgramsAhead() { programBuilds(); }
	~ProgramsAhead() {
		std::unique_lock<std::mutex> lock(mutex_);
		stopping_ = true;
		for (const auto &task : tasks_) api_.clReleaseContext(task.context);
		tasks_.clear();
		lock.unlock();
		wake_.notify_all();
		if (thread_.joinable()) thread_.join();
	}
	void add(Api &api, cl_context context, cl_device_id device, ProgramIdentity id, std::shared_ptr<AheadLog> log) {
		std::lock_guard<std::mutex> lock(mutex_);
		if (stopping_ || id.file.empty() || requested_.count(id.key)) return;
		requested_.insert(id.key);
		if (api.clRetainContext(context) != CL_SUCCESS) return;
		try {
			tasks_.push_back({context, device, std::move(id), std::move(log)});
		} catch (...) {
			api.clReleaseContext(context);
			throw;
		}
		try {
			if (!thread_.joinable()) thread_ = std::thread([this] { run(); });
		} catch (...) {
			api.clReleaseContext(context);
			tasks_.pop_back();
			throw;
		}
		wake_.notify_all();
	}
	// Waits until no program is in the queue and no build runs.
	void wait() {
		std::unique_lock<std::mutex> lock(mutex_);
		idle_.wait(lock, [&] { return (tasks_.empty() && !building_) || stopping_; });
	}

private:
	struct Task {
		cl_context context; // Retained until the build is complete
		cl_device_id device;
		ProgramIdentity id;
		std::shared_ptr<AheadLog> log;
	};
	void run() {
#ifdef _WIN32
		SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_LOWEST);
#else
		setpriority(PRIO_PROCESS, static_cast<id_t>(syscall(SYS_gettid)), 19);
#endif
		std::unique_lock<std::mutex> lock(mutex_);
		for (;;) {
			wake_.wait(lock, [&] { return stopping_ || !tasks_.empty(); });
			if (stopping_) return;
			const Task task = std::move(tasks_.front());
			tasks_.pop_front();
			building_ = true;
			lock.unlock();
			build(task);
			api_.clReleaseContext(task.context);
			lock.lock();
			building_ = false;
			idle_.notify_all();
		}
	}
	void build(const Task &task) {
		const auto &id = task.id;
		std::vector<unsigned char> binary;
		std::string issue;
		try {
			// The program is already in the cache, or a GPU builds and saves it at this time.
			if (readCache(id.file, id.key, binary).empty() || !programBuilds().claim(id.key)) return;
		} catch (...) { return; }
		binary.clear();
		const auto start = Clock::now();
		try {
			const char *source = kernelSource;
			cl_int status = CL_SUCCESS;
			cl_program program = api_.clCreateProgramWithSource(task.context, 1, &source, nullptr, &status);
			if (status != CL_SUCCESS)
				issue = "clCreateProgramWithSource failed (OpenCL " + std::to_string(status) + ")";
			else {
				if ((status = api_.clBuildProgram(program, 1, &task.device, id.options.c_str(), nullptr, nullptr)) != CL_SUCCESS)
					issue = "clBuildProgram failed (OpenCL " + std::to_string(status) + ")";
				else
					binary = programBinary(api_, program, issue);
				api_.clReleaseProgram(program);
				if (issue.empty()) issue = writeCache(id.file, id.key, binary);
			}
		} catch (const std::exception &e) {
			binary.clear();
			issue = e.what();
		}
		programBuilds().finish(id.key, std::move(binary));
		std::lock_guard<std::mutex> lock(task.log->mutex);
		if (issue.empty()) {
			++task.log->built;
			task.log->seconds += elapsed(start);
		} else
			task.log->issues.push_back(id.name + ": Not built in the background, because " + issue);
	}
	Api api_;
	std::mutex mutex_;
	std::condition_variable wake_, idle_;
	std::deque<Task> tasks_;
	std::set<std::string> requested_;
	bool building_ = false, stopping_ = false;
	std::thread thread_;
};
ProgramsAhead &programsAhead() {
	static ProgramsAhead ahead;
	return ahead;
}

// The result of the query CL_DEVICE_TOPOLOGY_AMD (cl_amd_device_attribute_query). The Khronos headers from 2023 and
// later do not define its type (cl_device_topology_amd).
union AmdTopology {
	struct {
		cl_uint type;
		cl_uint data[5];
	} raw;
	struct {
		cl_uint type;
		cl_char unused[17], bus, device, function;
	} pcie;
};
constexpr cl_uint amdTopologyPcie = 1; // CL_DEVICE_TOPOLOGY_TYPE_PCIE_AMD
static_assert(sizeof(AmdTopology) == 24, "CL_DEVICE_TOPOLOGY_AMD answers 24 bytes");

struct Entry {
	DeviceInfo description;
	cl_device_id id;
};
template <class T>
T deviceValue(Api &api, cl_device_id id, cl_device_info key) {
	T value{};
	check(api.clGetDeviceInfo(id, key, sizeof(value), &value, nullptr), "device capability");
	return value;
}
// Only one thread at a time creates the list. The GPUs start in parallel threads, and an OpenCL loader or runtime can
// still initialize its platforms during its first call.
std::vector<Entry> enumerate(Api &api) {
	static std::mutex listing;
	std::lock_guard<std::mutex> lock(listing);
	cl_uint count = 0;
	cl_int status = api.clGetPlatformIDs(0, nullptr, &count);
	if (status == -1001) return {}; // CL_PLATFORM_NOT_FOUND_KHR
	check(status, "clGetPlatformIDs");
	std::vector<cl_platform_id> platforms(count);
	if (count) check(api.clGetPlatformIDs(count, platforms.data(), nullptr), "clGetPlatformIDs");
	std::vector<Entry> result;
	for (unsigned p = 0 ; p < count ; ++p) {
		cl_uint n = 0;
		status = api.clGetDeviceIDs(platforms[p], CL_DEVICE_TYPE_ALL, 0, nullptr, &n);
		if (status == CL_DEVICE_NOT_FOUND) continue;
		check(status, "clGetDeviceIDs");
		std::vector<cl_device_id> ids(n);
		if (n) check(api.clGetDeviceIDs(platforms[p], CL_DEVICE_TYPE_ALL, n, ids.data(), nullptr), "clGetDeviceIDs");
		for (unsigned d = 0 ; d < n ; ++d) {
			cl_device_type type = 0;
			check(api.clGetDeviceInfo(ids[d], CL_DEVICE_TYPE, sizeof(type), &type, nullptr), "device type");
			result.push_back({{p, d, info(api.clGetPlatformInfo, platforms[p], CL_PLATFORM_NAME),
			                      info(api.clGetDeviceInfo, ids[d], CL_DEVICE_NAME),
			                      info(api.clGetDeviceInfo, ids[d], CL_DEVICE_VENDOR),
			                      info(api.clGetDeviceInfo, ids[d], CL_DRIVER_VERSION),
			                      info(api.clGetDeviceInfo, ids[d], CL_DEVICE_VERSION), bool(type & CL_DEVICE_TYPE_GPU), {}},
			    ids[d]});
			auto &caps = result.back().description;
			caps.extensions = info(api.clGetDeviceInfo, ids[d], CL_DEVICE_EXTENSIONS);
			caps.globalMemory = deviceValue<cl_ulong>(api, ids[d], CL_DEVICE_GLOBAL_MEM_SIZE);
			caps.maxAllocation = deviceValue<cl_ulong>(api, ids[d], CL_DEVICE_MAX_MEM_ALLOC_SIZE);
			caps.localMemory = deviceValue<cl_ulong>(api, ids[d], CL_DEVICE_LOCAL_MEM_SIZE);
			caps.maxWorkGroup = deviceValue<size_t>(api, ids[d], CL_DEVICE_MAX_WORK_GROUP_SIZE);
			caps.addressBits = deviceValue<cl_uint>(api, ids[d], CL_DEVICE_ADDRESS_BITS);
			caps.computeUnits = deviceValue<cl_uint>(api, ids[d], CL_DEVICE_MAX_COMPUTE_UNITS);
			caps.boardName = caps.name;
			// The product name and the PCI address, if the driver reports them.
			const auto extension = [&caps](const std::string &name) {
				return (" " + caps.extensions + " ").find(" " + name + " ") != std::string::npos;
			};
			if (extension("cl_amd_device_attribute_query")) {
				try {
					const auto board = info(api.clGetDeviceInfo, ids[d], CL_DEVICE_BOARD_NAME_AMD);
					if (!board.empty()) caps.boardName = board;
				} catch (...) {}
				AmdTopology topology{};
				if (api.clGetDeviceInfo(ids[d], CL_DEVICE_TOPOLOGY_AMD, sizeof(topology), &topology, nullptr) == CL_SUCCESS && topology.raw.type == amdTopologyPcie)
					caps.pci = PciLocation{0, uint8_t(topology.pcie.bus), uint8_t(topology.pcie.device), uint8_t(topology.pcie.function)};
			}
			if (!caps.pci && extension("cl_khr_pci_bus_info")) {
				cl_device_pci_bus_info_khr bus{};
				if (api.clGetDeviceInfo(ids[d], CL_DEVICE_PCI_BUS_INFO_KHR, sizeof(bus), &bus, nullptr) == CL_SUCCESS)
					caps.pci = PciLocation{bus.pci_domain, bus.pci_bus, bus.pci_device, bus.pci_function};
			}
		}
	}
	std::vector<DeviceInfo> listed;
	for (const auto &entry : result) listed.push_back(entry.description);
	numberGPUs(listed);
	for (size_t i = 0 ; i < result.size() ; ++i) result[i].description = listed[i];
	return result;
}

} // anonymous namespace
std::optional<uint64_t> runtimeFreeMemory(const DeviceInfo &device) {
	if ((" " + device.extensions + " ").find(" cl_amd_device_attribute_query ") == std::string::npos) return std::nullopt;
	Api api;
	for (const auto &entry : enumerate(api)) {
		if (entry.description.platform != device.platform || entry.description.device != device.device) continue;
		size_t free[2] = {}; // In KiB: the total free memory, then the largest free block
		if (api.clGetDeviceInfo(entry.id, CL_DEVICE_GLOBAL_FREE_MEMORY_AMD, sizeof(free), free, nullptr) != CL_SUCCESS || !free[0]) return std::nullopt;
		return uint64_t(free[0]) << 10;
	}
	return std::nullopt;
}
void numberGPUs(std::vector<DeviceInfo> &devices) {
	const auto amd = [](const DeviceInfo &d) { return d.platformName.find("AMD") != std::string::npos; };
	std::vector<size_t> cards;
	for (size_t i = 0 ; i < devices.size() ; ++i) {
		auto &d = devices[i];
		d.gpuNumber.reset();
		d.sameAs.reset();
		if (!d.gpu) continue;
		const auto same = std::find_if(cards.begin(), cards.end(), [&](size_t c) { return d.pci && devices[c].pci == d.pci; });
		if (same == cards.end()) {
			cards.push_back(i);
			continue;
		}
		size_t other = i;
		if (amd(d) && !amd(devices[*same])) std::swap(*same, other);
		devices[other].sameAs = unsigned(same - cards.begin());
	}
	for (size_t n = 0 ; n < cards.size() ; ++n) {
		devices[cards[n]].gpuNumber = unsigned(n);
		devices[cards[n]].sameAs.reset();
	}
}

// The number of primes up to x. It is exact for the powers of 2 from 2^20 to 2^34, and for these numbers less 1. For
// other numbers, it is approximately x/ln(x) (1 + 1/ln(x) + 2/ln(x)^2).
static double primeCount(uint64_t x) {
	static constexpr double counts[]{82025, 155611, 295947, 564163, 1077871, 2063689, 3957809, 7603553,
		14630843, 28192750, 54400028, 105097565, 203280221, 393615806, 762939111};
	for (unsigned k = 20 ; k <= 34 ; ++k)
		if (x == uint64_t(1) << k || x == (uint64_t(1) << k) - 1) return counts[k - 20];
	if (x < 3) return x == 2;
	const double l = std::log(double(x));
	return double(x) / l * (1 + 1 / l + 2 / (l * l));
}
// The sum of 1/p over the primes in (from, to], by Mertens' theorem.
static double inversePrimeSum(uint64_t from, uint64_t to) {
	return from < to ? std::log(std::log(double(to)) / std::log(double(from))) : 0;
}
MemoryEstimate estimatedMemory(const DeviceInfo &device, const PipelineOptions &o, uint64_t limit, unsigned members) {
	const uint64_t start = o.sieveDeepPrimeLimit, epoch = uint64_t(1) << 31;
	const bool deep = start && start < limit;
	const double tiles = 12 * primeCount(deep ? start : std::min<uint64_t>(limit, UINT32_MAX));
	// The buckets for the hits. BucketSieve::setup also calculates their sizes from the expected hits of the primes in
	// a slice.
	uint32_t sliceBits = std::min<uint32_t>(o.sieveSliceBits ? o.sieveSliceBits : 18, o.segmentBits);
	while (sliceBits > 5 && (uint64_t(1) << sliceBits) / 8 + 4096 > device.localMemory) --sliceBits;
	const uint64_t slice = uint64_t(1) << sliceBits, window = std::min(o.sieveWindowSegments << o.segmentBits, epoch), farCut = std::max(window, slice);
	const double budget = double(std::min(device.maxAllocation, device.globalMemory / 4)), windowSlices = double(window / slice);
	auto bucketBytes = [&](double inverses) {
		const double hits = double(slice) * inverses;
		return 4 * (members * hits + 12.0 * members * std::sqrt(hits) + 256);
	};
	const double farBucket = bucketBytes(inversePrimeSum(farCut, limit));
	uint64_t rounds = farCut < limit ? std::min<uint64_t>(o.sieveFarRounds ? o.sieveFarRounds : 4, epoch / window) : 1;
	while (rounds > 1 && double(rounds) * windowSlices * farBucket > budget) rounds /= 2;
	const double farBytes = rounds > 1 ? double(rounds) * windowSlices * farBucket : 0;
	const double nearBytes = std::min(budget, windowSlices * bucketBytes(inversePrimeSum(slice, rounds > 1 ? std::min(farCut, limit) : limit)));
	const double coarse = std::max(o.sieveNearSplit > 1 ? nearBytes : 0, o.sieveFarSplit > 1 ? farBytes : 0);
	// The entries of the big primes, and the additional chunks that are necessary to move them
	// (Impl::DeepTable::slackFor).
	double entries = 0;
	if (deep) {
		uint32_t bits = 27;
		while (bits > 5 && (uint64_t(o.sieveFarRounds ? o.sieveFarRounds : 4) * window) % (uint64_t(1) << bits)) --bits;
		double most = 0, chunks = 64;
		for (uint64_t from = start, to ; from < limit ; from = to) {
			uint32_t octave = 0;
			while (from >> (octave + 1)) ++octave;
			to = std::min(limit, uint64_t(1) << (octave + 1));
			const double due = std::min(primeCount(to) - primeCount(from), 8 * std::ldexp(inversePrimeSum(from, to), int(bits)));
			most = std::max(most, 1.15 * due + 12 * std::sqrt(due));
			chunks += 2 * std::ldexp(1.0, int(octave) + 1 - int(std::min(bits, octave + 1))) + 8;
		}
		entries = 4 * (primeCount(limit) - primeCount(start) + most + 4096 * chunks);
	}
	// The candidates that survive the sieve: the ring of segments, the survivor pools and the numbers of the Fermat
	// tests. The calculation of the ring uses 1.4 candidates for each 10,000 positions, which is the lowest measured
	// density.
	const double batches = double(o.batchSize) * o.pipelineDepth, segment = std::ldexp(1.0, int(o.segmentBits));
	const double ring = std::min(268435456.0, 4 * std::max(65536.0, segment / 64) * (2 + 3 * double(window) / segment + 1.5 * batches / (1.4e-4 * segment)));
	const double survivors = ring + 48.0 * (members - 1) * double(resolvedPoolCapacity(o)) + 512 * batches;
	return {uint64_t(tiles + nearBytes + farBytes + coarse + 3 * entries + survivors), uint64_t(entries)};
}
uint64_t availableMemory(const DeviceInfo &device) {
	if (!device.freeMemory) return device.globalMemory / 10 * 9;
	const uint64_t free = std::min(*device.freeMemory, device.globalMemory);
	return free > driverReserve ? free - driverReserve : 0;
}
AutoSettings autoSettings(const DeviceInfo &device, PipelineOptions options, std::optional<uint64_t> deepPrimeLimit, std::optional<uint32_t> farSplit, unsigned members) {
	AutoSettings a;
	const std::string gfx = device.name.substr(0, device.name.find(':'));
	const bool rdna4 = gfx.rfind("gfx12", 0) == 0, gcn = gfx.rfind("gfx9", 0) == 0;
	if (rdna4) {
		a.sieveFarRounds = 8;
		a.sieveFarSplit = 32;
	}
	if (gcn) {
		a.prpWaves = 1;
		a.prpLocalSize = 64;
	}
	a.deepStart = deepPrimeLimit ? *deepPrimeLimit : rdna4 ? uint64_t(1) << 29 : uint64_t(1) << 31;
	if (!options.sieveFarRounds) options.sieveFarRounds = a.sieveFarRounds;
	options.sieveFarSplit = farSplit ? *farSplit : a.sieveFarSplit;
	const uint64_t available = availableMemory(device), step = uint64_t(1) << 28;
	for (uint64_t end = uint64_t(1) << 33 ; end >= step ; end = end > uint64_t(1) << 32 ? end - step : end / 2) {
		const uint64_t limit = end - 1;
		const bool deep = a.deepStart && a.deepStart < limit;
		if (limit > UINT32_MAX && !deep) continue; // Primes above 2^32 need the big-prime sieve
		options.sieveDeepPrimeLimit = deep ? a.deepStart : 0;
		const auto memory = estimatedMemory(device, options, limit, members);
		a.primeTableLimit = limit;
		a.sieveDeepPrimeLimit = options.sieveDeepPrimeLimit;
		a.memory = memory.total;
		if (memory.total <= available && memory.largest <= device.maxAllocation) break;
	}
	return a;
}
std::string AutoSettings::text() const {
	std::ostringstream s;
	s << "PrimeTableLimit " << primeTableLimit << ", OpenCLBigPrimeStart " << sieveDeepPrimeLimit << ", OpenCLSieveFarRounds " << sieveFarRounds
	  << ", OpenCLSieveFarSplit " << sieveFarSplit << ", OpenCLPRPWaves " << prpWaves << ", OpenCLPRPLocalSize " << prpLocalSize << " (device memory about " << std::fixed << std::setprecision(1)
	  << double(memory) / 1073741824 << " GiB)";
	return s.str();
}
std::string PciLocation::text() const {
	char text[32];
	if (domain)
		std::snprintf(text, sizeof(text), "%04x:%02x:%02x.%x", domain, bus, device, function);
	else
		std::snprintf(text, sizeof(text), "%02x:%02x.%x", bus, device, function);
	return text;
}
std::string DeviceInfo::capabilities() const {
	std::ostringstream s;
	s << "global/max allocation/local memory " << globalMemory << "/" << maxAllocation << "/" << localMemory
	  << " bytes (" << double(globalMemory) / 1073741824 << "/" << double(maxAllocation) / 1073741824
	  << " GiB, " << double(localMemory) / 1024 << " KiB); address bits " << addressBits
	  << "; max work-group " << maxWorkGroup << "; extensions: " << extensions;
	return s.str();
}
unsigned arithmeticLimbs(size_t bits) {
	return static_cast<unsigned>((bits + 4 + 31) / 32);
}
unsigned arithmeticDigits(size_t bits, unsigned limbs) {
	const unsigned digits = static_cast<unsigned>((std::min<size_t>(bits, 32 * limbs - 4) + 4 + 28) / 29);
	return digits <= 62 ? digits : 0;
}
unsigned montgomeryBits(unsigned limbs, unsigned digits) {
	return digits ? 29 * digits : 32 * limbs;
}
unsigned laneDigits(size_t bits, unsigned lanes) {
	const size_t digits = (bits + 4 + 28) / 29 + lanes - 1;
	return digits / lanes <= 62 ? static_cast<unsigned>(digits - digits % lanes) : 0;
}
unsigned laneSwitchBits(const DeviceInfo &device, unsigned prpWaves) {
	// This is the limit of Fips29 on one lane (62 digits, 1794 bits). Above it, one lane needs the 32-bit code, which
	// uses scratch memory on each GPU family. The square on 2 lanes uses no scratch memory up to its limit of 3592
	// bits.
	// Below the limit, one lane is faster in the measurements. On an RX 5700 XT, one lane is 41 to 46% faster than 2
	// lanes up to 1532 bits. On an RX 9070 XT, it is 36% faster at 1600 bits and 29% faster at 1790 bits.
	// From 1533 to 1794 bits, the square on one lane uses no scratch memory on gfx900 (1 wave), gfx1010 (4 waves) and
	// gfx1201 (5 waves).
	(void)device;
	(void)prpWaves;
	return 1795;
}
// The number of digits from which a program with one lane uses 4 waves. 0 means that the kernel always uses its own
// value (5 waves).
// On an RX 5700 XT (gfx1010), 4 waves are 0.1 to 0.7% faster than 5 waves from 51 digits (1447 bits) to 53 digits. With
// 4 waves, the square uses no scratch memory up to 62 digits. With 5 waves, it needs 38 to 140 scratch operations from
// 1533 to 1794 bits.
// On an RX 9070 XT (gfx1201), 4 and 5 waves have the same speed up to 52 digits. With 53 digits (from 1505 bits), 4
// waves are 30% faster. gfx11 uses the same value as gfx12.
static unsigned autoWavesFrom(const DeviceInfo &device) {
	const std::string gfx = device.name.substr(0, device.name.find(':'));
	if (gfx.rfind("gfx10", 0) == 0) return 51;
	if (gfx.rfind("gfx11", 0) == 0 || gfx.rfind("gfx12", 0) == 0) return 53;
	return 0;
}
unsigned autoPrpWaves(const DeviceInfo &device, unsigned digits, unsigned lanes) {
	const unsigned from = autoWavesFrom(device);
	return lanes == 1 && from && digits >= from ? 4 : 0;
}
unsigned laneAutoMax(const DeviceInfo &device) {
	// The speed of 4 lanes is not measured on gfx9 GPUs. Therefore, Auto uses at most 2 lanes on them, and one lane
	// above 3592 bits.
	const std::string gfx = device.name.substr(0, device.name.find(':'));
	return gfx.rfind("gfx9", 0) == 0 ? 2 : 8;
}

std::vector<DeviceInfo> devices() {
	Api api;
	std::vector<DeviceInfo> result;
	for (const auto &entry : enumerate(api)) result.push_back(entry.description);
	return result;
}

void Profile::addDiscards(const Profile &p) {
	discardEvents += p.discardEvents;
	discardMismatches += p.discardMismatches;
	discardErrors += p.discardErrors;
	for (size_t i = 0 ; i < discardedWaitingByMember.size() ; ++i) {
		discardedWaitingByMember[i] += p.discardedWaitingByMember[i];
		discardedTestingByMember[i] += p.discardedTestingByMember[i];
	}
	for (size_t i = 0 ; i < discardedResultsByLength.size() ; ++i) discardedResultsByLength[i] += p.discardedResultsByLength[i];
	for (size_t i = 0 ; i < testedByMember.size() ; ++i) {
		testedByMember[i] += p.testedByMember[i];
		passedByMember[i] += p.passedByMember[i];
	}
}
void Profile::add(const Profile &p) {
	batches += p.batches;
	candidates += p.candidates;
	maxBatch = std::max(maxBatch, p.maxBatch);
	sievePositions += p.sievePositions;
	memberTests += p.memberTests;
	for (size_t i = 0 ; i < activeByMember.size() ; ++i) activeByMember[i] += p.activeByMember[i];
	memberCount = std::max(memberCount, p.memberCount);
	if (p.minJobBits) minJobBits = minJobBits ? std::min(minJobBits, p.minJobBits) : p.minJobBits;
	if (p.minLimbs) minLimbs = minLimbs ? std::min(minLimbs, p.minLimbs) : p.minLimbs;
	maxJobBits = std::max(maxJobBits, p.maxJobBits);
	maxLimbs = std::max(maxLimbs, p.maxLimbs);
	dispatches += p.dispatches;
	overflowRetries += p.overflowRetries;
	kernelSeconds += p.kernelSeconds;
	maxKernelSeconds = std::max(maxKernelSeconds, p.maxKernelSeconds);
	rootSeconds += p.rootSeconds;
	sieveSeconds += p.sieveSeconds;
	nearFillSeconds += p.nearFillSeconds;
	farFillSeconds += p.farFillSeconds;
	nearSplitSeconds += p.nearSplitSeconds;
	farSplitSeconds += p.farSplitSeconds;
	deepStepSeconds += p.deepStepSeconds;
	deepSeedSeconds += p.deepSeedSeconds;
	deepRecomputeSeconds += p.deepRecomputeSeconds;
	bucketClearSeconds += p.bucketClearSeconds;
	deadMapSeconds += p.deadMapSeconds;
	reservoirSeconds += p.reservoirSeconds;
	constructSeconds += p.constructSeconds;
	primeSeconds += p.primeSeconds;
	compactSeconds += p.compactSeconds;
	poolSeconds += p.poolSeconds;
	hostSeconds += p.hostSeconds;
	packSeconds += p.packSeconds;
	uploadSeconds += p.uploadSeconds;
	downloadSeconds += p.downloadSeconds;
	hostWaitSeconds += p.hostWaitSeconds;
	enqueueSeconds += p.enqueueSeconds;
	hostWaits += p.hostWaits;
	maxInFlight = std::max(maxInFlight, p.maxInFlight);
	mappedReadbacks += p.mappedReadbacks;
	bufferBytes = std::max(bufferBytes, p.bufferBytes);
	peakBufferBytes = std::max(peakBufferBytes, p.peakBufferBytes);
	bufferAllocations += p.bufferAllocations;
	allocationFailures += p.allocationFailures;
	configuredQueues = std::max(configuredQueues, p.configuredQueues);
	requestedBatchesInFlight = std::max(requestedBatchesInFlight, p.requestedBatchesInFlight);
	maxBatchesInFlight = std::max(maxBatchesInFlight, p.maxBatchesInFlight);
	slotWaits += p.slotWaits;
	slotWaitSeconds += p.slotWaitSeconds;
	for (auto id : p.usedArithmeticQueues) {
		const auto where = std::lower_bound(usedArithmeticQueues.begin(), usedArithmeticQueues.end(), id);
		if (where == usedArithmeticQueues.end() || *where != id) usedArithmeticQueues.insert(where, id);
	}
	schedulerWakes += p.schedulerWakes;
	schedulerTimeouts += p.schedulerTimeouts;
	invalidTimestamps += p.invalidTimestamps;
	completionNotifications += p.completionNotifications;
	completionCallbackRegistrations += p.completionCallbackRegistrations;
	completionWaiterRegistrations += p.completionWaiterRegistrations;
	unsupportedCallbacks += p.unsupportedCallbacks;
	completionWaiterThreads = std::max(completionWaiterThreads, p.completionWaiterThreads);
	poolInputCandidates += p.poolInputCandidates;
	poolOutputCandidates += p.poolOutputCandidates;
	poolDispatches += p.poolDispatches;
	poolMergedDispatches += p.poolMergedDispatches;
	poolCopies += p.poolCopies;
	poolCopyBytes += p.poolCopyBytes;
	poolFullFlushes += p.poolFullFlushes;
	poolAgeFlushes += p.poolAgeFlushes;
	poolEndFlushes += p.poolEndFlushes;
	poolPressureFlushes += p.poolPressureFlushes;
	poolMaxCount = std::max(poolMaxCount, p.poolMaxCount);
	poolMaxReserved = std::max(poolMaxReserved, p.poolMaxReserved);
	poolMaxCommitted = std::max(poolMaxCommitted, p.poolMaxCommitted);
	poolBufferBytes = std::max(poolBufferBytes, p.poolBufferBytes);
	poolCoordinatorSeconds += p.poolCoordinatorSeconds;
	poolBackpressureSeconds += p.poolBackpressureSeconds;
	poolMaxAgeSeconds = std::max(poolMaxAgeSeconds, p.poolMaxAgeSeconds);
	for (size_t i = 0 ; i < poolDispatchesByMember.size() ; ++i) {
		poolDispatchesByMember[i] += p.poolDispatchesByMember[i];
		poolCandidatesByMember[i] += p.poolCandidatesByMember[i];
	}
	reservoirAppends += p.reservoirAppends;
	reservoirCandidates += p.reservoirCandidates;
	reservoirFullBatches += p.reservoirFullBatches;
	reservoirPartialBatches += p.reservoirPartialBatches;
	reservoirAgeDrains += p.reservoirAgeDrains;
	maxReservoirCount = std::max(maxReservoirCount, p.maxReservoirCount);
	maxReservoirAgeSeconds = std::max(maxReservoirAgeSeconds, p.maxReservoirAgeSeconds);
	addDiscards(p);
	sieveWindowSpan = std::max(sieveWindowSpan, p.sieveWindowSpan);
	sieveEffectiveSpan = std::max(sieveEffectiveSpan, p.sieveEffectiveSpan);
	sieveBankBytes = std::max(sieveBankBytes, p.sieveBankBytes);
	sieveRingSegments = std::max(sieveRingSegments, p.sieveRingSegments);
	sieveFarRounds = std::max(sieveFarRounds, p.sieveFarRounds);
	sieveFarStage = std::max(sieveFarStage, p.sieveFarStage);
	sieveNearSplit = std::max(sieveNearSplit, p.sieveNearSplit);
	sieveFarSplit = std::max(sieveFarSplit, p.sieveFarSplit);
	sieveWindows += p.sieveWindows;
	preparedPositions += p.preparedPositions;
	sievedAhead += p.sievedAhead;
	deepPrimes = std::max(deepPrimes, p.deepPrimes);
	deepBucketBits = std::max(deepBucketBits, p.deepBucketBits);
	deepStage = std::max(deepStage, p.deepStage);
	deepSteps += p.deepSteps;
	deepRecomputes += p.deepRecomputes;
	prpDispatches += p.prpDispatches;
	prpPaddedWorkItems += p.prpPaddedWorkItems;
	if (p.minPrpCount) minPrpCount = minPrpCount ? std::min(minPrpCount, p.minPrpCount) : p.minPrpCount;
	if (p.minPrpGlobal) minPrpGlobal = minPrpGlobal ? std::min(minPrpGlobal, p.minPrpGlobal) : p.minPrpGlobal;
	maxPrpCount = std::max(maxPrpCount, p.maxPrpCount);
	maxPrpGlobal = std::max(maxPrpGlobal, p.maxPrpGlobal);
	if (p.prpDispatches) {
		prpLocalSize = p.prpLocalSize;
		prpRequestedLocalSize = p.prpRequestedLocalSize;
		prpKernelLimbs = p.prpKernelLimbs;
		prpRadixBits = p.prpRadixBits;
		prpLanes = p.prpLanes;
		prpKernelName = p.prpKernelName;
		prpKernelMaxGroup = p.prpKernelMaxGroup;
		prpPreferredMultiple = p.prpPreferredMultiple;
		prpLocalBytes = p.prpLocalBytes;
		prpPrivateBytes = p.prpPrivateBytes;
	}
}

std::string Profile::prpGeometry() const {
	std::ostringstream out;
	out << "PRP geometry: requested local=" << prpRequestedLocalSize << ", resolved local=" << (prpLocalSize ? std::to_string(prpLocalSize) : "driver choice unknown")
	    << ", true count=" << minPrpCount << ".." << maxPrpCount << ", global work-items=" << minPrpGlobal << ".." << maxPrpGlobal
	    << ", slice launches=" << prpDispatches << ", padded work-items summed over slices=" << prpPaddedWorkItems;
	if (prpDispatches) out << "; last kernel=" << prpKernelName << ", lanes=" << prpLanes << ", limbs=" << prpKernelLimbs
		                   << ", arithmetic radix bits=" << prpRadixBits << ", true job bits=" << minJobBits << ".." << maxJobBits
		                   << ", max group=" << prpKernelMaxGroup << ", preferred multiple=" << prpPreferredMultiple
		                   << ", local/private bytes=" << prpLocalBytes << "/" << prpPrivateBytes << " (not register/spill counts)";
	return out.str();
}

Device::Impl::Impl(Impl &parent, uint32_t id, bool prep) :
    description(parent.description), device(parent.device),
    context(parent.context), shared(&parent), wake(parent.wake), queueId(id), asynchronous(true),
    maxLocalDimension(parent.maxLocalDimension) {
	cl_int status = 0;
	queue = api.clCreateCommandQueue(context, device, CL_QUEUE_PROFILING_ENABLE, &status);
	check(status, prep ? "create preparation queue" : "create independent arithmetic queue");
}

Device::Impl::Impl(unsigned platform, unsigned index, bool allowCpu) {
	for (const auto &entry : enumerate(api)) {
		if (entry.description.platform == platform && entry.description.device == index) {
			description = entry.description;
			device = entry.id;
			break;
		}
	}
	if (!device) throw std::runtime_error("This OpenCL device does not exist. To list the devices, run waveMiner --list-opencl-devices.");
	if (!description.gpu && !allowCpu)
		throw std::runtime_error("The selected OpenCL device is not a GPU. Only the test programs can use other devices.");
	cl_bool available = CL_FALSE, compiler = CL_FALSE, littleEndian = CL_FALSE;
	check(api.clGetDeviceInfo(device, CL_DEVICE_AVAILABLE, sizeof(available), &available, nullptr), "device availability");
	check(api.clGetDeviceInfo(device, CL_DEVICE_COMPILER_AVAILABLE, sizeof(compiler), &compiler, nullptr), "device compiler");
	check(api.clGetDeviceInfo(device, CL_DEVICE_ENDIAN_LITTLE, sizeof(littleEndian), &littleEndian, nullptr), "device endianness");
	if (!available || !compiler || !littleEndian)
		throw std::runtime_error("waveMiner cannot use this OpenCL device. The device must be available and little-endian, and its driver must have a compiler.");
	const auto dimensions = deviceValue<cl_uint>(api, device, CL_DEVICE_MAX_WORK_ITEM_DIMENSIONS);
	if (!dimensions) throw std::runtime_error("The OpenCL driver does not show the size of the work-groups");
	std::vector<size_t> sizes(dimensions);
	check(api.clGetDeviceInfo(device, CL_DEVICE_MAX_WORK_ITEM_SIZES, sizes.size() * sizeof(size_t), sizes.data(), nullptr), "device work-item limits");
	maxLocalDimension = sizes[0];
	cl_int status = 0;
	context = api.clCreateContext(nullptr, 1, &device, nullptr, nullptr, &status);
	check(status, "clCreateContext");
	queue = api.clCreateCommandQueue(context, device, CL_QUEUE_PROFILING_ENABLE, &status);
	if (status != CL_SUCCESS) {
		api.clReleaseContext(context);
		context = nullptr;
		check(status, "clCreateCommandQueue");
	}
}

Device::Impl::~Impl() {
	nextSieve.reset(); // Waits for the sieve queue
	streams.clear();
	sieveQueue.reset();
	if (queue) api.clFinish(queue);
	discardPending();
	hostMirror.reset(); // Unmaps its memory while the queue exists
	completionWaiter.reset(); // Stops its thread while the queues, the context and the API exist
	if (!shared) wake->waitIdle();
	buffers.clear();
	tiles.clear();
	numbersBuffer.reset();
	constantsBuffer.reset();
	outputBuffer.reset();
	for (const auto &entry : kernels) api.clReleaseKernel(entry.second.handle);
	for (const auto &entry : programs) api.clReleaseProgram(entry.second);
	if (queue) api.clReleaseCommandQueue(queue);
	if (context && !shared) api.clReleaseContext(context);
}

ProgramIdentity Device::Impl::programIdentity(const ProgramChoice &choice) const {
	const auto &owner = shared ? *shared : *this;
	const unsigned limbs = choice.limbs, digits = choice.digits, lanes = choice.lanes;
	const unsigned waves = owner.prpWaves ? owner.prpWaves : autoPrpWaves(description, digits, lanes);
	// For a CPU device in the tests, the options contain the number of the device, which the kernels do not use. This
	// prevents an error in PoCL 5 (Ubuntu 24.04). PoCL 5 shares the loaded kernels of identical devices. It searches
	// for the kernel to release only by kernel and size of the work-group, so it can release the kernel of a different
	// device. The process then aborts when two such devices mine at the same time. PoCL 6 releases the correct kernel.
	ProgramIdentity id;
	id.options = "-cl-std=CL1.2 -DLIMBS=" + std::to_string(limbs) + (digits ? " -DDIGITS=" + std::to_string(digits) : std::string()) + (waves ? " -DFIPS_WAVES=" + std::to_string(waves) : std::string())
		+ (lanes > 1 ? " -DLANES=" + std::to_string(lanes) + (hardwareLanes() ? std::string() : " -DLANES_EMULATED")
		      + (owner.prpLanesReuse > 1 ? " -DLANES_REUSE=" + std::to_string(owner.prpLanesReuse) : std::string()) : std::string())
		+ (description.gpu ? std::string() : " -DWAVEMINER_CPU_DEVICE=" + std::to_string(description.platform) + "_" + std::to_string(description.device));
	static const uint64_t sourceHash = fnv1a(kernelSource, std::strlen(kernelSource));
	auto field = [](std::string text) {
		std::replace(text.begin(), text.end(), '\n', ' ');
		std::replace(text.begin(), text.end(), '\r', ' ');
		return text;
	};
	const std::string target = field(description.platformName) + " | " + field(description.name) + " | " + id.options;
	id.key = target + " | " + field(description.vendor) + " | driver " + field(description.driver) + " | " + field(description.version) + " | source " + hex64(sourceHash);
	std::lock_guard<std::mutex> lock(programMutex);
	if (!programLog.cache.empty()) {
		id.file = programLog.cache / (hex64(fnv1a(target.data(), target.size())) + ".bin");
		id.name = id.file.filename().u8string();
	} else
		id.name = "LIMBS=" + std::to_string(limbs) + (digits ? " DIGITS=" + std::to_string(digits) : std::string())
		    + (lanes > 1 ? " LANES=" + std::to_string(lanes) : std::string()) + (waves ? " WAVES=" + std::to_string(waves) : std::string());
	return id;
}

cl_program Device::Impl::buildProgram(unsigned limbs) {
	const auto id = programIdentity({limbs, digits(limbs), lanes(limbs)});
	const auto start = Clock::now();
	if (const auto other = programBuilds().join(id.key)) {
		// A different GPU built the program while this GPU waited. If that build failed, or if the driver refuses its
		// binary for this GPU, this GPU builds the program itself.
		if (!other->binary.empty()) {
			std::string issue;
			cl_program program = programFromBinary(other->binary, id.options, issue);
			std::lock_guard<std::mutex> lock(programMutex);
			if (program) {
				++programLog.shared;
				programLog.sharedSeconds += elapsed(start);
				return program;
			}
			programLog.issues.push_back(id.name + ": The program of a different GPU does not work, because " + issue);
		}
		std::vector<unsigned char> binary;
		return ownProgram(id, binary);
	}
	std::vector<unsigned char> binary;
	cl_program program = nullptr;
	try {
		program = ownProgram(id, binary);
	} catch (...) {
		programBuilds().finish(id.key, {});
		throw;
	}
	programBuilds().finish(id.key, std::move(binary));
	return program;
}

cl_program Device::Impl::ownProgram(const ProgramIdentity &id, std::vector<unsigned char> &binary) {
	if (!id.file.empty())
		if (cl_program cached = loadProgram(id, binary)) return cached;
	return compileProgram(id, binary);
}

cl_program Device::Impl::loadProgram(const ProgramIdentity &id, std::vector<unsigned char> &binary) {
	std::error_code error;
	if (!std::filesystem::is_regular_file(id.file, error)) return nullptr;
	const auto start = Clock::now();
	cl_program program = nullptr;
	std::string issue;
	try {
		issue = readCache(id.file, id.key, binary);
		if (issue.empty()) program = programFromBinary(binary, id.options, issue);
	} catch (const std::exception &e) { issue = e.what(); }
	std::lock_guard<std::mutex> lock(programMutex);
	if (!program) {
		binary.clear();
		++programLog.rejected;
		programLog.issues.push_back(id.name + ": Built again, because " + issue);
		return nullptr;
	}
	++programLog.loaded;
	programLog.loadSeconds += elapsed(start);
	return program;
}

cl_program Device::Impl::compileProgram(const ProgramIdentity &id, std::vector<unsigned char> &binary) {
	const auto start = Clock::now();
	const char *source = kernelSource;
	cl_int status = 0;
	cl_program program = api.clCreateProgramWithSource(context, 1, &source, nullptr, &status);
	check(status, "clCreateProgramWithSource");
	status = api.clBuildProgram(program, 1, &device, id.options.c_str(), nullptr, nullptr);
	if (status != CL_SUCCESS) {
		size_t size = 0;
		api.clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, 0, nullptr, &size);
		std::string log(size, '\0');
		if (size) api.clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, size, log.data(), nullptr);
		api.clReleaseProgram(program);
		throw std::runtime_error("The driver could not build the OpenCL program: " + log);
	}
	const double seconds = elapsed(start);
	const auto storing = Clock::now();
	std::string issue;
	try {
		// Without a cache, the binary is only necessary if other GPUs wait for this build. PoCL must compile all
		// kernels to return a binary.
		if (!id.file.empty() || programBuilds().awaited(id.key)) binary = programBinary(api, program, issue);
		if (!id.file.empty() && issue.empty()) issue = writeCache(id.file, id.key, binary);
	} catch (const std::exception &e) {
		binary.clear();
		issue = e.what();
	}
	std::lock_guard<std::mutex> lock(programMutex);
	++programLog.built;
	programLog.buildSeconds += seconds;
	if (!id.file.empty()) {
		programLog.storeSeconds += elapsed(storing);
		if (issue.empty())
			++programLog.stored;
		else
			programLog.issues.push_back(id.name + ": Not saved, because " + issue);
	}
	return program;
}

cl_program Device::Impl::programFromBinary(const std::vector<unsigned char> &binary, const std::string &options, std::string &issue) {
	const unsigned char *data = binary.data();
	const size_t size = binary.size();
	cl_int binaryStatus = CL_SUCCESS, status = CL_SUCCESS;
	cl_program program = api.clCreateProgramWithBinary(context, 1, &device, &size, &data, &binaryStatus, &status);
	if (status != CL_SUCCESS || binaryStatus != CL_SUCCESS)
		issue = "clCreateProgramWithBinary failed (OpenCL " + std::to_string(status != CL_SUCCESS ? status : binaryStatus) + ")";
	else if ((status = api.clBuildProgram(program, 1, &device, options.c_str(), nullptr, nullptr)) != CL_SUCCESS)
		issue = "clBuildProgram of the binary failed (OpenCL " + std::to_string(status) + ")";
	else
		return program;
	if (program) api.clReleaseProgram(program);
	return nullptr;
}

void Device::Impl::buildAhead(size_t bits) {
	if (!aheadEnabled) return;
	const unsigned width = choose(arithmeticLimbs(bits), bits).key();
	// The program for the current size must be built first, because a build in the background must not delay it.
	if (width == aheadWidth || !programs.count(width)) return;
	aheadWidth = width;
	try {
		// Find the nearest smaller and larger sizes that need a different program: different limbs, digits or lanes.
		// The number of waves follows from the digits and the lanes.
		for (const long step : {1L, -1L})
			for (long b = long(bits) + step ; b >= 3 && b <= long(maxBits) ; b += step) {
				const auto next = choose(arithmeticLimbs(size_t(b)), size_t(b));
				if (next.key() == width) continue;
				programsAhead().add(api, context, device, programIdentity(next), aheadLog);
				break;
			}
	} catch (const std::exception &e) {
		std::lock_guard<std::mutex> lock(aheadLog->mutex);
		aheadLog->issues.push_back(std::string("waveMiner cannot build programs in the background, because ") + e.what());
	}
}

cl_kernel Device::Impl::kernel(unsigned limbs, const std::string &selected) {
	const auto key = std::make_pair(programKey(limbs), selected);
	if (auto found = kernels.find(key); found != kernels.end()) return found->second.handle;
	cl_int status = 0;
	cl_program program = nullptr;
	if (shared) {
		// The streams share one program for each size, but each stream has its own kernel objects, because their
		// arguments change.
		shared->kernel(limbs, selected);
		program = shared->programs.at(key.first);
	} else if (auto found = programs.find(key.first); found != programs.end())
		program = found->second;
	else {
		program = buildProgram(limbs);
		try {
			programs.emplace(key.first, program);
		} catch (...) {
			api.clReleaseProgram(program);
			throw;
		}
	}
	auto result = api.clCreateKernel(program, selected.c_str(), &status);
	check(status, "clCreateKernel");
	try {
		size_t maxGroup = 0, preferred = 0;
		cl_ulong local = 0, priv = 0;
		check(api.clGetKernelWorkGroupInfo(result, device, CL_KERNEL_WORK_GROUP_SIZE, sizeof(maxGroup), &maxGroup, nullptr), "kernel group limit");
		check(api.clGetKernelWorkGroupInfo(result, device, CL_KERNEL_PREFERRED_WORK_GROUP_SIZE_MULTIPLE, sizeof(preferred), &preferred, nullptr), "kernel preferred group multiple");
		check(api.clGetKernelWorkGroupInfo(result, device, CL_KERNEL_LOCAL_MEM_SIZE, sizeof(local), &local, nullptr), "kernel local memory");
		check(api.clGetKernelWorkGroupInfo(result, device, CL_KERNEL_PRIVATE_MEM_SIZE, sizeof(priv), &priv, nullptr), "kernel private memory");
		if (limbs == 37 && selected == "prime_slice") {
			kernelReport = " | 37-limb " + selected + " local/private bytes " + std::to_string(local) + "/" + std::to_string(priv) + " (private bytes are not a register/spill count)";
			bool queried = false;
			if (description.extensions.find("cl_khr_subgroups") != std::string::npos) {
				auto platform = deviceValue<cl_platform_id>(api, device, CL_DEVICE_PLATFORM);
				auto query = reinterpret_cast<clGetKernelSubGroupInfoKHR_fn>(api.clGetExtensionFunctionAddressForPlatform(platform, "clGetKernelSubGroupInfoKHR"));
				size_t group = std::min<size_t>(64, maxGroup), subgroup = 0;
				if (query && query(result, device, CL_KERNEL_MAX_SUB_GROUP_SIZE_FOR_NDRANGE_KHR, sizeof(group), &group, sizeof(subgroup), &subgroup, nullptr) == CL_SUCCESS) {
					kernelReport += "; queried maximum subgroup for local size " + std::to_string(group) + " = " + std::to_string(subgroup);
					queried = true;
				}
			}
			if (!queried) kernelReport += "; subgroup size unavailable";
		}
		kernels.emplace(key, Kernel{result, maxGroup, preferred, local, priv});
	} catch (...) {
		api.clReleaseKernel(result);
		throw;
	}
	return result;
}

Device::Device(unsigned platform, unsigned device, bool allowCpu) :
    impl_(std::make_unique<Impl>(platform, device, allowCpu)) {}
Device::~Device() = default;
void Device::notifyCancellation() { impl_->wake->notify(); }
std::vector<uint32_t> Device::survivorPoolCounts(unsigned members) const {
	std::vector<uint32_t> counts;
	for (unsigned m = 1 ; m < members && m < impl_->poolWaiting.size() ; ++m)
		counts.push_back(impl_->poolWaiting[m].load(std::memory_order_relaxed));
	return counts;
}
std::string Device::description() const {
	const auto &device = impl_->description;
	std::ostringstream out;
	out << device.name << ", " << device.version << ", driver " << device.driver << ", " << std::fixed << std::setprecision(1)
	    << double(device.globalMemory) / 1073741824. << " GiB, " << device.localMemory / 1024 << " KiB local memory";
	if (impl_->prpWaves) out << ", PRP waves " << impl_->prpWaves;
	if (impl_->prpLanes != 1) out << ", PRP lanes " << prpLanesRule();
	return out.str();
}
const DeviceInfo &Device::info() const {
	return impl_->description;
}
std::string Device::details() const {
	return impl_->description.capabilities() + impl_->kernelReport;
}
void Device::setPRPWaves(unsigned waves) {
	if (waves > 16) throw std::invalid_argument("OpenCLPRPWaves must be a number from 0 to 16.");
	if (waves != impl_->prpWaves && !impl_->programs.empty()) throw std::logic_error("Set the number of waves before the first build of a program");
	impl_->prpWaves = waves;
}
unsigned Device::prpLanesFor(size_t bits) const {
	return impl_->lanesFor(bits);
}
std::string Device::prpLanesRule() const {
	const auto &d = *impl_;
	std::ostringstream out;
	const unsigned from = d.prpLanes ? d.prpLanesFrom : d.prpLanesFrom ? d.prpLanesFrom : laneSwitchBits(d.description, d.prpWaves);
	if (!d.prpLanes) out << "Auto, ";
	if (d.prpLanes == 1)
		out << "1 lane";
	else {
		const unsigned first = d.prpLanes ? d.prpLanes : 2, most = d.prpLanes ? 8 : laneAutoMax(d.description);
		if (from > 1) out << "1 lane, ";
		out << first << " from " << std::max(from, 1u) << " bits";
		for (unsigned lanes = first ; lanes < 8 ; lanes *= 2) {
			out << ", " << (2 * lanes <= most ? 2 * lanes : 1u) << (2 * lanes <= most ? "" : " lane") << " from " << 29 * 62 * lanes - 3 << " bits";
			if (2 * lanes > most) break;
		}
	}
	if (d.prpLanesReuse > 1) out << ", reuse " << d.prpLanesReuse;
	if (!d.prpWaves)
		if (const unsigned digits = autoWavesFrom(d.description)) out << ", one lane with 4 waves from " << 29 * (digits - 1) - 3 << " bits";
	return out.str();
}
void Device::setPRPLanes(unsigned lanes, unsigned fromBits, unsigned reuse) {
	if (lanes != 0 && lanes != 1 && lanes != 2 && lanes != 4 && lanes != 8) throw std::invalid_argument("OpenCLPRPLanes must be Auto, 1, 2, 4 or 8.");
	if (!reuse || reuse > 8) throw std::invalid_argument("OpenCLPRPLanesReuse must be a number from 1 to 8.");
	auto &d = *impl_;
	if ((lanes != d.prpLanes || fromBits != d.prpLanesFrom || reuse != d.prpLanesReuse) && !d.programs.empty())
		throw std::logic_error("Set the number of lanes before the first build of a program");
	d.prpLanes = lanes;
	d.prpLanesFrom = fromBits;
	d.prpLanesReuse = reuse;
}
void Device::setProgramCache(const std::filesystem::path &folder) {
	std::lock_guard<std::mutex> lock(impl_->programMutex);
	impl_->programLog.cache = folder;
}
void Device::setProgramBuildAhead(bool enabled) {
	impl_->aheadEnabled = enabled;
}
void Device::buildAhead(size_t bits) {
	std::lock_guard<std::mutex> lock(impl_->mutex);
	impl_->buildAhead(bits);
}
void waitForProgramsAhead() {
	programsAhead().wait();
}
ProgramReport Device::programReport() const {
	std::lock_guard<std::mutex> lock(impl_->programMutex);
	auto report = impl_->programLog;
	std::lock_guard<std::mutex> ahead(impl_->aheadLog->mutex);
	report.ahead = impl_->aheadLog->built;
	report.aheadSeconds = impl_->aheadLog->seconds;
	report.issues.insert(report.issues.end(), impl_->aheadLog->issues.begin(), impl_->aheadLog->issues.end());
	return report;
}
std::string ProgramReport::text() const {
	std::ostringstream out;
	out << std::fixed << std::setprecision(1) << built << " built in " << buildSeconds << " s";
	if (shared) out << ", " << shared << " from the build of a different GPU in " << sharedSeconds << " s";
	if (ahead) out << ", " << ahead << " built in the background in " << aheadSeconds << " s";
	if (cache.empty())
		out << ", no cache";
	else
		out << ", " << loaded << " loaded in " << loadSeconds << " s, " << stored << " saved in " << storeSeconds << " s, " << rejected
		    << " not usable, cache folder " << cache.u8string();
	if (!issues.empty()) out << ". " << issues.back() << (issues.size() > 1 ? " (and " + std::to_string(issues.size() - 1) + " more)" : "");
	return out.str();
}
std::vector<mpz_class> Device::residues(const std::vector<mpz_class> &numbers, Profile *profile, const ResidueOptions &options) {
	const auto start = Clock::now();
	if (profile) *profile = {};
	checkedUint(options.batchSize, "Residue batch size");
	if (!options.batchSize || options.exponentBits > maxBits ||
	    !options.commandWindow || options.limbs > 128 || (options.lanes > 2 && options.lanes != 4 && options.lanes != 8) ||
	    (!options.active.empty() && options.active.size() != numbers.size())) throw std::invalid_argument("The options of the residue test are invalid");
	std::map<unsigned, std::vector<size_t>> groups;
	std::map<unsigned, size_t> groupBits; // The largest candidate for each number of limbs, in bits
	for (size_t i = 0 ; i < numbers.size() ; ++i) {
		if (numbers[i] <= 1 || mpz_even_p(numbers[i].get_mpz_t()))
			throw std::invalid_argument("The Fermat test needs odd candidates that are larger than 1");
		size_t bits = mpz_sizeinbase(numbers[i].get_mpz_t(), 2);
		if (bits > maxBits) throw std::invalid_argument("The Fermat test on the GPU supports candidates of up to 4096 bits");
		if (profile) {
			profile->minJobBits = profile->minJobBits ? std::min(profile->minJobBits, unsigned(bits)) : unsigned(bits);
			profile->maxJobBits = std::max(profile->maxJobBits, unsigned(bits));
		}
		unsigned limbs = arithmeticLimbs(bits);
		if (options.limbs && options.limbs < limbs) throw std::invalid_argument("The number of limbs is too small for the candidate");
		if (options.limbs) limbs = options.limbs;
		groups[limbs].push_back(i);
		groupBits[limbs] = std::max(groupBits[limbs], bits);
	}
	std::vector<mpz_class> result(numbers.size());
	std::lock_guard<std::mutex> lock(impl_->mutex);
	for (const auto &group : groups) {
		impl_->useBits(group.first, groupBits[group.first], options.lanes);
		impl_->run(numbers, group.second, group.first, result, profile, options);
	}
	if (profile) profile->hostSeconds = elapsed(start);
	return result;
}
void Device::selfTest(unsigned width) {
	if (width && (width < 3 || width > maxBits)) throw std::invalid_argument("The self-test needs a size from 3 to 4096 bits");
	std::vector<mpz_class> numbers;
	if (!width) numbers = {3, 5, 9, 341, 561, 1105, 1729};
	for (unsigned bits : width ? std::vector<unsigned>{width} : std::vector<unsigned>{32, 33, 1024, 1152, 1184, 1280}) {
		mpz_class n = (mpz_class(1) << bits) - 1;
		numbers.push_back(n);
		n -= 2;
		numbers.push_back(n);
		n = (mpz_class(1) << (bits - 1)) + 1;
		mpz_nextprime(n.get_mpz_t(), n.get_mpz_t());
		numbers.push_back(n);
	}
	auto observed = residues(numbers);
	mpz_class expected, exponent, base = 2;
	for (size_t i = 0 ; i < numbers.size() ; ++i) {
		exponent = numbers[i] - 1;
		mpz_powm(expected.get_mpz_t(), base.get_mpz_t(), exponent.get_mpz_t(), numbers[i].get_mpz_t());
		if (observed[i] != expected) throw std::runtime_error("The self-test of the GPU failed, because the GPU and GMP have different results");
	}
}

unsigned Device::checkArithmeticCarries(unsigned lanes) {
	auto &d = *impl_;
	std::lock_guard<std::mutex> lock(d.mutex);
	Profile p;
	Impl::Commands commands(d);
	unsigned fixtures = 0;
	// At 28, 60 and 1180 bits, the candidates leave only the space below R that the lazy reduction needs. At 25, 54,
	// 1156, 1185 and 1214 bits, this applies to R' = 2^(29 digits) of Fips29. At 1186 bits, R' is larger than R (42
	// digits in 38 limbs).
	// With one lane, the list also contains the limits of 48 limbs (1532 bits) and of 62 digits (1794 bits). Larger
	// candidates use the 32-bit code.
	// With more lanes, the list starts at one big digit. It contains sizes near the two limits of one lane, and the
	// largest size for each number of lanes. This is 62 digits for each lane, or 3592 bits with 2 lanes.
	const auto widths = lanes == 1 ? std::vector<unsigned>{25, 28, 32, 33, 54, 60, 1152, 1153, 1156, 1180, 1185, 1186, 1214, 1532, 1533,
	                                                       1600, 1764, 1790, 1794, 1795, 4096}
	                               : std::vector<unsigned>{25, 28, 54, 112, 1153, 1186, 1214, 1532, 1533, 1790, 1792, 2048, 2049, 2560, 3072, 3563, 3592, 3593, 4096};
	for (unsigned bits : widths) {
		if (lanes > 1 && !laneDigits(bits, lanes)) continue;
		const unsigned limbs = arithmeticLimbs(bits);
		d.useBits(limbs, bits, lanes);
		const mpz_class radix = mpz_class(1) << d.radixBits(limbs);
		for (const mpz_class &n : std::vector<mpz_class>{(mpz_class(1) << bits) - 1,
		         (mpz_class(1) << bits) - 59, (mpz_class(1) << (bits - 1)) + 1}) {
			mpz_class inverse;
			if (!mpz_invert(inverse.get_mpz_t(), radix.get_mpz_t(), n.get_mpz_t())) throw std::runtime_error("The test number for the carry test is invalid");
			// With the lazy reduction, operands of up to 4n - 1 are also valid.
			const std::vector<mpz_class> operands{0, 1, n - 1, n - 2, 2 * n - 1, 4 * n - 2, 4 * n - 1};
			for (const mpz_class &a : operands) {
				std::vector<cl_uint> words(limbs, 0);
				const auto mod = d.buffer("carryModulus", limbs * 4), operand = d.buffer("carryOperand", limbs * 4);
				mpz_export(words.data(), nullptr, -1, 4, 0, 0, n.get_mpz_t());
				d.write(mod, limbs * 4, words.data(), p);
				std::fill(words.begin(), words.end(), 0);
				mpz_export(words.data(), nullptr, -1, 4, 0, 0, a.get_mpz_t());
				d.write(operand, limbs * 4, words.data(), p);
				const cl_uint count = 1;
				d.launch(limbs, "square_carry_probe", count, p, p.primeSeconds, mod, operand, count);
				d.read(operand, limbs * 4, words.data(), p);
				mpz_class actual;
				mpz_import(actual.get_mpz_t(), limbs, -1, 4, 0, 0, words.data());
				const mpz_class expected = (a * a * inverse) % n;
				if (actual != expected) throw std::runtime_error("The square of the largest number is incorrect (Montgomery)");
				++fixtures;
			}
		}
	}
	return fixtures;
}

uint64_t resolvedPoolCapacity(const PipelineOptions &options) {
	return options.poolCapacity ? options.poolCapacity : checkedMultiply(options.batchSize, options.pipelineDepth <= 2 ? 2 : uint64_t(options.pipelineDepth) + 1, "automatic pool capacity");
}

Device::Impl::BucketPlan Device::Impl::bucketGeometry(const PipelineOptions &options) const {
	// The bitmap of a slice and the data of the work-group scan must fit in the local memory.
	BucketPlan plan;
	if (options.sieveSliceBits && (options.sieveSliceBits < 5 || options.sieveSliceBits > 31))
		throw std::invalid_argument("The slice bits must be a number from 5 to 31");
	plan.sliceBits = std::min<uint32_t>(options.sieveSliceBits ? options.sieveSliceBits : 18, options.segmentBits);
	while (plan.sliceBits > 5 && (uint64_t(1) << plan.sliceBits) / 8 + 4096 > description.localMemory) --plan.sliceBits;
	if ((uint64_t(1) << plan.sliceBits) / 8 + 4096 > description.localMemory)
		throw std::invalid_argument("The sieve needs 4100 bytes of local memory or more");
	const uint64_t span = uint64_t(1) << plan.sliceBits;
	plan.smallCut = options.sieveSlicePrimeLimit ? options.sieveSlicePrimeLimit : uint32_t(span);
	const uint64_t round = std::min<uint64_t>(options.sieveWindowSegments, uint64_t(1) << (31 - std::min<uint32_t>(options.segmentBits, 31))) << options.segmentBits;
	plan.farCut = std::max(plan.smallCut, options.sieveFarPrimeLimit ? options.sieveFarPrimeLimit : uint32_t(std::min<uint64_t>(round, UINT32_MAX)));
	return plan;
}

void Device::Impl::configure(const PrimeSpan &primes, const std::vector<uint32_t> *inverses,
    const PipelineOptions &options, const DeepSieve *sieve) {
	auto &d = *this;
	checkedUint(options.batchSize, "OpenCLBatchSize");
	validateSieveOptions(options);
	if (!options.batchSize) throw std::invalid_argument("OpenCLBatchSize must be 1 or more.");
	if (options.segmentBits < 5 || options.segmentBits > 31)
		throw std::invalid_argument("OpenCLSegmentBits = " + std::to_string(options.segmentBits) + " is invalid. Specify a number from 5 to 31.");
	if (!options.exponentBits || options.exponentBits > maxBits)
		throw std::invalid_argument("OpenCLExponentBits = " + std::to_string(options.exponentBits) + " is invalid. Specify a number from 1 to 4096.");
	if (!options.commandWindow) throw std::invalid_argument("OpenCLCommandWindow must be 1 or more.");
	if (!options.pipelineDepth)
		throw std::invalid_argument("OpenCLPipelineDepth must be 1 or more.");
	{
		const uint64_t capacity = resolvedPoolCapacity(options);
		const uint64_t targetFill = options.poolTargetFill ? options.poolTargetFill : options.batchSize;
		checkedUint(capacity, "OpenCLPoolCapacity");
		checkedUint(targetFill, "OpenCLPoolTargetFill");
		if (capacity < options.batchSize || targetFill > capacity)
			throw std::invalid_argument("OpenCLPoolCapacity (" + std::to_string(capacity) + ") is too small. It must not be lower than OpenCLBatchSize (" + std::to_string(options.batchSize) + ") or OpenCLPoolTargetFill (" + std::to_string(targetFill) + ").");
	}
	// With the big-prime sieve, the primes of the table in (limit, table limit] are not in the tiles. If the GPU has
	// the complete table, the host calculates the primes above the range of the table.
	const bool deep = options.sieveDeepPrimeLimit;
	const uint32_t *tilePrimes = primes.data();
	const uint32_t *tileInverses = inverses ? inverses->data() : nullptr;
	size_t tileCount = primes.size(), deepFirst = primes.size(), deepLast = primes.size();
	uint64_t generateFrom = 0, generateTo = 0;
	std::vector<uint32_t> keptPrimes, keptInverses;
	if (deep) {
		const uint64_t limit = options.sieveDeepPrimeLimit, top = (uint64_t(1) << 34) - 1;
		if (limit < 4096 || (!inverses && limit < (uint64_t(1) << 20)))
			throw std::invalid_argument("OpenCLBigPrimeStart is too small. Specify 0 to disable it, or 1048576 (2^20) or more.");
		if (options.sieveDeepTableLimit > top || options.sieveDeepBucketBits > DeepTable::maxBits)
			throw std::invalid_argument("The big-prime sieve needs primes less than 2^34 and buckets of up to 2^27 positions");
		const uint64_t to = options.sieveDeepTableLimit ? options.sieveDeepTableLimit : primes.empty() ? 0
		                                                                                               : primes.back();
		auto index = [&](uint64_t cut) {
			return size_t(std::upper_bound(primes.begin(), primes.end(), std::min<uint64_t>(cut, UINT32_MAX)) - primes.begin());
		};
		deepFirst = index(limit);
		deepLast = std::max(deepFirst, index(to));
		if (deepLast < primes.size()) {
			keptPrimes.assign(primes.begin(), primes.begin() + deepFirst);
			keptPrimes.insert(keptPrimes.end(), primes.begin() + deepLast, primes.end());
			if (inverses) {
				keptInverses.assign(inverses->begin(), inverses->begin() + deepFirst);
				keptInverses.insert(keptInverses.end(), inverses->begin() + deepLast, inverses->end());
				tileInverses = keptInverses.data();
			}
			tilePrimes = keptPrimes.data();
			tileCount = keptPrimes.size();
		} else
			tileCount = deepFirst;
		generateFrom = std::max(limit, options.sieveDeepGenerateFrom ? options.sieveDeepGenerateFrom : uint64_t(UINT32_MAX));
		generateTo = std::max(generateFrom, to);
		if (generateTo > generateFrom && inverses) throw std::invalid_argument("The primes above the prime table need the complete table on the GPU (configureTable)");
		if (generateTo > generateFrom && !primes.empty() && generateFrom < primes.back())
			throw std::invalid_argument("The calculated primes of the big-prime sieve must be larger than those in the table");
	}
	d.configured = false;
	d.nextSieve.reset();
	// The pending reads into host memory must be complete before the buffers change.
	d.discardPending();
	d.streams.clear();
	d.sieveQueue.reset();
	d.tiles.clear();
	d.buffers.clear();
	d.bucketPlan = {};
	d.deep = {};
	d.table.active = false;
	d.table.totals = {};
	d.table.head.clear();
	d.table.primorial = 0;
	d.numbersBuffer.reset();
	d.constantsBuffer.reset();
	d.outputBuffer.reset();
	d.bufferCapacity = 0;
	d.memoryPeak = d.memoryUsed;
	d.allocations = d.reportedAllocations = 0;
	d.allocationFailures = 0;
	d.pipeline = options;
	d.commandWindow = options.commandWindow;
	d.nextBatchId = 0;
	Profile setup;
	Impl::Commands commands(d);
	// Each buffer is small enough for devices with a low limit for one allocation. The tiles must still be large,
	// because the sieve launches the kernels for the large primes once for each tile.
	const size_t tileSize = 4194304;
	double uploadSeconds = 0, planSeconds = 0;
	try {
		const auto uploadStart = Clock::now();
		for (size_t start = 0 ; start < tileCount ; start += tileSize) {
			const cl_uint count = static_cast<cl_uint>(std::min(tileSize, tileCount - start));
			const size_t bytes = checkedBytes(count, 4, "device buffer");
			Impl::Tile tile{std::make_unique<Impl::Buffer>(d, bytes, CL_MEM_READ_ONLY),
			    std::make_unique<Impl::Buffer>(d, bytes, inverses ? CL_MEM_READ_ONLY : CL_MEM_READ_WRITE),
			    std::make_unique<Impl::Buffer>(d, bytes, CL_MEM_READ_WRITE), count};
			tile.first = tilePrimes[start];
			tile.last = tilePrimes[start + count - 1];
			d.write(tile.primes->mem, bytes, tilePrimes + start, setup);
			if (inverses) d.write(tile.inverses->mem, bytes, tileInverses + start, setup);
			d.tiles.push_back(std::move(tile));
		}
		uploadSeconds = elapsed(uploadStart);
		d.makeQueues(options, options.pipelineDepth);
		{
			const auto planStart = Clock::now();
			auto plan = d.bucketGeometry(options);
			const uint64_t span = uint64_t(1) << plan.sliceBits;
			auto index = [&](uint32_t cut) {
				return uint32_t(std::upper_bound(tilePrimes, tilePrimes + tileCount, cut) - tilePrimes);
			};
			const uint32_t small = index(plan.smallCut), density = index(Impl::BucketPlan::densityCut);
			plan.farIndex = index(plan.farCut);
			if (small) plan.smallLast = tilePrimes[small - 1];
			if (small < tileCount) plan.bucketFirst = tilePrimes[small];
			Impl::addHits(plan, tilePrimes, small, tileCount, plan.farIndex, span);
			Impl::addInversePowers(plan, tilePrimes, density, tileCount);
			TableReport deepReport;
			if (deep) d.configureDeep(primes.data() + deepFirst, inverses ? inverses->data() + deepFirst : nullptr, deepLast - deepFirst, generateFrom, generateTo, sieve,
				options, plan, deepReport, setup);
			if (inverses) {
				plan.smallCount = plan.bucketIndex = small;
				if (tileCount) plan.firstPrime = tilePrimes[0];
				plan.densityPrimes.assign(tilePrimes, tilePrimes + density);
				d.bucketPlan = std::move(plan);
			} else {
				// These are the sums of the complete table. setPrimorial calculates the plan from them.
				d.table.totals = std::move(plan);
				d.table.smallIndex = small;
				d.table.densityIndex = density;
				d.table.head.assign(tilePrimes, tilePrimes + std::min(tileCount, Impl::DeviceTable::headSize));
			}
			auto &report = d.table.report;
			report.deepPrimes = deepReport.deepPrimes;
			report.deepGenerated = deepReport.deepGenerated;
			report.deepLargest = deepReport.deepLargest;
			report.deepBytes = deepReport.deepBytes;
			report.deepSeconds = deepReport.deepSeconds;
			planSeconds = elapsed(planStart);
		}
	} catch (...) {
		d.discardPending();
		d.streams.clear();
		d.sieveQueue.reset();
		d.tiles.clear();
		d.table.head.clear();
		d.deep = {};
		throw;
	}
	if (inverses)
		d.configured = true;
	else {
		auto &report = d.table.report;
		++report.uploads;
		report.primes = primes.size();
		report.tileBytes = checkedBytes(tileCount, 12, "device table");
		report.primorialCount = 0;
		report.uploadSeconds = uploadSeconds;
		report.planSeconds = planSeconds;
		report.inverseSeconds = 0;
		d.table.active = true;
	}
}

void Device::Impl::makeQueues(const PipelineOptions &options, size_t depth) {
	// The new queues stay in local variables until all of them exist. If an allocation or a queue fails, the earlier
	// streams are released immediately, and the Device can be configured again.
	std::vector<std::unique_ptr<Impl>> made;
	made.reserve(depth);
	for (size_t i = 0 ; i < depth ; ++i) {
		auto stream = std::make_unique<Impl>(*this, checkedUint(i + 1, "stream ID"));
		stream->pipeline = options;
		stream->commandWindow = options.commandWindow;
		stream->prpLocalSize = options.prpLocalSize;
		made.push_back(std::move(stream));
	}
	auto queue = std::make_unique<Impl>(*this, checkedUint(depth + 1, "sieve queue ID"), true);
	queue->pipeline = options;
	queue->commandWindow = options.commandWindow;
	queue->windowed = false;
	streams = std::move(made);
	sieveQueue = std::move(queue);
}

void Device::replaceQueues() {
	auto &d = *impl_;
	std::lock_guard<std::mutex> lock(d.mutex);
	const bool configured = d.configured;
	d.configured = false;
	d.nextSieve.reset(); // Waits for the sieve queue
	d.discardPending();
	const size_t depth = d.streams.size();
	const bool pipeline = bool(d.sieveQueue);
	// Each stream waits for its queue and then releases its kernels, its buffers and the queue.
	d.streams.clear();
	d.sieveQueue.reset();
	d.hostMirror.reset(); // Unmaps its memory while the old queue exists
	d.api.clFinish(d.queue);
	d.api.clReleaseCommandQueue(d.queue);
	d.queue = nullptr;
	cl_int status = 0;
	d.queue = d.api.clCreateCommandQueue(d.context, d.device, CL_QUEUE_PROFILING_ENABLE, &status);
	check(status, "clCreateCommandQueue (replacing the queues)");
	if (pipeline) d.makeQueues(d.pipeline, depth);
	d.configured = configured && !d.table.active; // The complete table needs setPrimorial first
}

void Device::configurePipeline(const std::vector<uint32_t> &primes, const std::vector<uint32_t> &inverses,
    const PipelineOptions &options) {
	auto &d = *impl_;
	std::lock_guard<std::mutex> lock(d.mutex);
	if (primes.size() != inverses.size()) throw std::invalid_argument("The prime table and the table of inverses have different lengths");
	for (size_t i = 0 ; i < primes.size() ; ++i)
		if (primes[i] < 3 || !(primes[i] & 1) || !inverses[i] || inverses[i] >= primes[i] || (i && primes[i] <= primes[i - 1]))
			throw std::invalid_argument("The prime table or the table of inverses is invalid");
	d.configure({primes.data(), primes.size()}, &inverses, options);
}

void Device::configureTable(const std::vector<uint32_t> &table, const PipelineOptions &options, size_t count, const DeepSieve *sieve) {
	auto &d = *impl_;
	std::lock_guard<std::mutex> lock(d.mutex);
	const PrimeSpan primes{table.data(), std::min(count, table.size())};
	if (primes.empty() || primes[0] != 2) throw std::invalid_argument("The prime table on the GPU must start with 2");
	for (size_t i = 1 ; i < primes.size() ; ++i)
		if (!(primes[i] & 1) || primes[i] <= primes[i - 1]) throw std::invalid_argument("The prime table is invalid");
	d.configure(primes, nullptr, options, sieve);
}

void Device::setPrimorial(uint32_t count) {
	auto &d = *impl_;
	std::lock_guard<std::mutex> lock(d.mutex);
	auto &t = d.table;
	if (!t.active) throw std::logic_error("There is no prime table on the GPU");
	if (!count || count >= t.head.size())
		throw std::invalid_argument("The number of primes in the primorial is " + std::to_string(count) + ", but it must be from 1 to " + std::to_string(t.head.size() - 1));
	d.configured = false;
	t.primorial = 0;
	d.nextSieve.reset();
	d.discardPending();
	const auto start = Clock::now();
	mpz_class primorial = 1;
	for (uint32_t i = 0 ; i < count ; ++i) primorial *= t.head[i];
	std::vector<cl_uint> words((mpz_sizeinbase(primorial.get_mpz_t(), 2) + 31) / 32);
	mpz_export(words.data(), nullptr, -1, 4, 0, 0, primorial.get_mpz_t());
	{
		Profile setup;
		Impl::Commands commands(d);
		const auto wordsBuffer = d.buffer("tablePrimorial", checkedBytes(words.size(), 4, "primorial words"));
		d.write(wordsBuffer, words.size() * 4, words.data(), setup);
		for (const auto &tile : d.tiles)
			d.launch(d.anyWidth(), "bucket_inverses", tile.count, setup, setup.rootSeconds,
			    tile.primes->mem, tile.inverses->mem, wordsBuffer, cl_uint(words.size()), tile.count);
		d.drain();
		// Verify samples of the inverses: the first 1024 and the last 1024 primes of the sieve in the tiles.
		auto sample = [&](const Impl::Tile &tile, cl_uint from, cl_uint to) {
			if (from >= to) return;
			std::vector<cl_uint> primes(to - from), inverses(to - from);
			d.read(tile.primes->mem, primes.size() * 4, primes.data(), setup, size_t(from) * 4);
			d.read(tile.inverses->mem, inverses.size() * 4, inverses.data(), setup, size_t(from) * 4);
			for (size_t i = 0 ; i < primes.size() ; ++i)
				if (uint64_t(mpz_fdiv_ui(primorial.get_mpz_t(), primes[i])) * inverses[i] % primes[i] != 1)
					throw std::runtime_error("The GPU calculated an incorrect inverse of the primorial for the prime " + std::to_string(primes[i]));
		};
		sample(d.tiles.front(), count, std::min<cl_uint>(d.tiles.front().count, count + 1024));
		const auto &last = d.tiles.back();
		sample(last, std::max<cl_uint>(d.tiles.size() == 1 ? count : 0, last.count > 1024 ? last.count - 1024 : 0), last.count);
		d.retuneDeep(wordsBuffer, cl_uint(words.size()), primorial, setup);
	}
	t.report.inverseSeconds = elapsed(start);
	// The sums of the table without the primes of the primorial.
	const auto planStart = Clock::now();
	auto plan = t.totals;
	const uint64_t span = uint64_t(1) << plan.sliceBits;
	plan.tableFirst = count;
	plan.bucketIndex = std::max(t.smallIndex, count);
	plan.smallCount = plan.bucketIndex - count;
	if (!plan.smallCount) plan.smallLast = 0;
	if (plan.bucketIndex != t.smallIndex) plan.bucketFirst = t.head[count];
	plan.farIndex = std::max(plan.farIndex, count);
	plan.firstPrime = t.head[count];
	Impl::BucketPlan skipped;
	Impl::addHits(skipped, t.head.data(), t.smallIndex, std::max(t.smallIndex, count), t.totals.farIndex, span);
	Impl::addInversePowers(skipped, t.head.data(), t.densityIndex, std::max(t.densityIndex, count));
	plan.floorHits -= skipped.floorHits;
	plan.fractionHits -= skipped.fractionHits;
	plan.farFloorHits -= skipped.farFloorHits;
	plan.farFractionHits -= skipped.farFractionHits;
	for (size_t k = 0 ; k < plan.inversePowers.size() ; ++k) plan.inversePowers[k] -= skipped.inversePowers[k];
	plan.densityPrimes.assign(t.head.begin() + count, t.head.begin() + std::max(t.densityIndex, count));
	d.bucketPlan = std::move(plan);
	t.report.planSeconds = elapsed(planStart);
	t.report.primorialCount = count;
	t.primorial = primorial;
	d.configured = true;
}

TableReport Device::tableReport() const {
	std::lock_guard<std::mutex> lock(impl_->mutex);
	return impl_->table.report;
}

std::vector<uint32_t> Device::bufferWords(const std::string &name) {
	auto &d = *impl_;
	std::lock_guard<std::mutex> lock(d.mutex);
	const auto found = d.buffers.find(name);
	if (found == d.buffers.end() || !found->second) throw std::logic_error("There is no GPU buffer with the name " + name);
	Profile p;
	Impl::Commands commands(d);
	std::vector<uint32_t> words(found->second->bytes / 4);
	d.read(found->second->mem, words.size() * 4, words.data(), p);
	return words;
}

std::vector<uint32_t> Device::tableInverses() {
	auto &d = *impl_;
	std::lock_guard<std::mutex> lock(d.mutex);
	if (!d.table.active) throw std::logic_error("There is no prime table on the GPU");
	Profile p;
	Impl::Commands commands(d);
	std::vector<uint32_t> inverses;
	for (const auto &tile : d.tiles) {
		const size_t at = inverses.size();
		inverses.resize(at + tile.count);
		d.read(tile.inverses->mem, size_t(tile.count) * 4, inverses.data() + at, p);
	}
	return inverses;
}

}
