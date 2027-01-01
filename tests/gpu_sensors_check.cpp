// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

// Tests the GPU sensors with a simulated sysfs tree. The tree has two identical GPUs, one with all hwmon files and
// one without some of them. It also has a newer GPU without temperature labels and a GPU without hwmon. One more
// device has no PCI address. The order of the GPUs differs from the order in the tree.
// Each GPU must have the readings of its own PCI address, and "-" for a missing reading. The thread must report
// changes in the files.
#include "GPUSensors.hpp"
#include <chrono>
#include <cstdio>
#include <fstream>
#include <functional>
#include <stdexcept>
#include <thread>

using namespace std::string_literals;

static void require(bool value, const std::string &message) {
	if (!value) throw std::runtime_error(message);
}
static void requireText(const std::string &text, const std::string &expected, const std::string &what) {
	require(text == expected, what + ": got '"s + text + "', expected '"s + expected + "'"s);
}

static void write(const std::filesystem::path &file, const std::string &content) {
	std::filesystem::create_directories(file.parent_path());
	std::ofstream stream(file);
	stream << content << '\n';
	require(static_cast<bool>(stream), "cannot write "s + file.string());
}

static OpenCL::DeviceInfo gpu(unsigned number, const std::string &name, std::optional<OpenCL::PciLocation> pci) {
	OpenCL::DeviceInfo d{};
	d.gpu = true;
	d.gpuNumber = number;
	d.name = name;
	d.pci = pci;
	return d;
}

int main() {
	try {
		const std::filesystem::path root("gpu-sensors-sysfs"), devices(root/"bus"/"pci"/"devices");
		std::filesystem::remove_all(root);
		// An RX 5700 XT with all files
		const std::filesystem::path a(devices/"0000:03:00.0"), ah(a/"hwmon"/"hwmon3");
		write(ah/"name", "amdgpu");
		write(ah/"temp1_label", "edge");
		write(ah/"temp1_input", "65000");
		write(ah/"temp2_label", "junction");
		write(ah/"temp2_input", "80000");
		write(ah/"temp3_label", "mem");
		write(ah/"temp3_input", "70000");
		write(ah/"fan1_input", "1500");
		write(ah/"pwm1_enable", "2");
		write(ah/"pwm1", "115");
		write(ah/"pwm1_max", "255");
		write(ah/"power1_average", "180000000");
		write(ah/"power1_input", "999000000"); // The average power has priority over this value
		write(ah/"freq1_input", "1900000000");
		write(ah/"freq2_input", "875000000");
		write(a/"mem_info_vram_used", "5368709120");
		// An identical GPU in another PCI domain. The files for the edge temperature, the fan speed in RPM, the
		// clocks and the used GPU memory are missing. The fan has no control (pwm1_enable is 0), so it runs at full
		// speed. Only the instantaneous power is available.
		const std::filesystem::path b(devices/"0001:0a:00.0"), bh(b/"hwmon"/"hwmon7");
		write(bh/"temp1_label", "edge");
		write(bh/"temp2_label", "junction");
		write(bh/"temp2_input", "75000");
		write(bh/"pwm1_enable", "0");
		write(bh/"pwm1", "40");
		write(bh/"power1_input", "250000000");
		// A newer GPU. It has no temperature labels, so temp1 is the edge temperature. The maximum of its PWM value
		// is missing. The type of its power reading is unknown.
		const std::filesystem::path c(devices/"0000:0b:00.0"), ch(c/"hwmon"/"hwmon9");
		write(ch/"temp1_input", "50400");
		write(ch/"pwm1", "255");
		write(ch/"power1_average", "30400000");
		// A GPU without hwmon, and a GPU that is not in the list of the miner
		write(devices/"0000:05:00.0"/"vendor", "0x1002");
		write(devices/"0000:04:00.0"/"hwmon"/"hwmon1"/"temp1_input", "99000");

		const std::vector<OpenCL::DeviceInfo> gpus{
			gpu(1, "gfx1010:xnack-", OpenCL::PciLocation{1, 0x0a, 0, 0}),
			gpu(4, "Portable Computing Language", std::nullopt),
			gpu(0, "gfx1010:xnack-", OpenCL::PciLocation{0, 3, 0, 0}),
			gpu(3, "gfx1201", OpenCL::PciLocation{0, 5, 0, 0}),
			gpu(2, "gfx1201", OpenCL::PciLocation{0, 0x0b, 0, 0})};
		GPUSensors sensors(gpus, root);
		require(sensors.size() == 5 && sensors.any(), "five GPUs, some with readings");
		require(!GPUSensors({gpus[1]}, root).any(), "no readings without PCI slot");
		require(sensors.source(0) == "hwmon" && sensors.source(2) == "hwmon" && sensors.source(4) == "hwmon", "the cards with hwmon read it");
		require(sensors.source(1).empty() && sensors.source(3).empty(), "no readings without PCI slot or hwmon");
		requireText(sensors.description(2), "hwmon ("s + ah.string() + ")"s, "description of a card");
		requireText(sensors.description(1), "none (the PCI address is unknown)", "description without PCI slot");
		requireText(sensors.description(3), "none (no hwmon folder in "s + (devices/"0000:05:00.0").string() + ")"s, "description without hwmon");

		// The free memory of a GPU is its total memory less the memory that all programs use. It is unknown if the
		// reading is missing and the OpenCL runtime does not report it (only the AMD runtime does).
		auto devices8(gpus);
		for (auto &device : devices8) device.globalMemory = 8573157376ULL;
		GPUSensors::readFreeMemory(devices8, root);
		require(devices8[2].freeMemory == 8573157376ULL - 5368709120ULL, "the free memory of a card");
		require(!devices8[0].freeMemory && !devices8[1].freeMemory && !devices8[3].freeMemory, "free memory without a reading");
		devices8[2].globalMemory = 4294967296ULL;
		GPUSensors::readFreeMemory(devices8, root);
		require(!devices8[2].freeMemory, "more in use than the card has: not its reading");
		const auto readings(sensors.read());
		require(readings.size() == 5, "a reading per GPU");
		requireText(readings[2].text(), "edge 65 C, hotspot 80 C, memory 70 C, fan 45% 1500 RPM, chip 180 W, core 1900 MHz, memory 875 MHz, VRAM 5.00 GiB used", "every file");
		requireText(readings[0].text(), "edge - C, hotspot 75 C, memory - C, fan 100% - RPM, chip 250 W, core - MHz, memory - MHz, VRAM - GiB used", "missing files");
		requireText(readings[4].text(), "edge 50 C, hotspot - C, memory - C, fan 100% - RPM, power 30 W, core - MHz, memory - MHz, VRAM - GiB used", "no labels");
		requireText(readings[1].text(), "edge - C, hotspot - C, memory - C, fan -% - RPM, power - W, core - MHz, memory - MHz, VRAM - GiB used", "no readings");
		requireText(readings[2].temperature(), "hotspot 80 C", "temperature with a hotspot");
		requireText(readings[4].temperature(), "edge 50 C", "temperature without a hotspot");
		require(readings[3].temperature().empty(), "no temperature without readings");
		requireText(sensors.text(readings), "GPU 1 "s + readings[0].text() + " | GPU 4 none | GPU 0 "s + readings[2].text() + " | GPU 3 none | GPU 2 "s + readings[4].text(), "the debug line");

		// The thread has no readings until it reads the files for the first time. Then it must report changes in the
		// files.
		require(!sensors.latest()[2].edge, "no readings before the thread's first");
		sensors.start(0.05);
		const auto waitFor([&sensors](const std::function<bool(const std::vector<GPUSensors::Reading>&)> &done) {
			const auto start(std::chrono::steady_clock::now());
			while (!done(sensors.latest())) {
				require(std::chrono::steady_clock::now() - start < std::chrono::seconds(10), "the thread must read");
				std::this_thread::sleep_for(std::chrono::milliseconds(10));
			}
		});
		waitFor([](const std::vector<GPUSensors::Reading> &r) {return r.size() == 5 && r[2].edge == 65.;});
		write(ah/"temp1_input", "66000");
		waitFor([](const std::vector<GPUSensors::Reading> &r) {return r.size() == 5 && r[2].edge == 66.;});
		require(sensors.latest()[0].hotspot == 75., "the other card's readings stay its own");
		std::filesystem::remove_all(root);
		std::printf("GPU sensors: fake sysfs readings and reading thread OK\n");
	}
	catch (const std::exception &e) {
		std::fprintf(stderr, "GPU sensors check failed: %s\n", e.what());
		return 1;
	}
	return 0;
}
