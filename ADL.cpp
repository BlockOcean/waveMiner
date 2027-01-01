// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

#ifdef _WIN32
#include "ADL.hpp"
#include <cstdlib>
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

using namespace std::string_literals;

namespace Adl {
void* __stdcall allocate(int size) {return std::malloc(size);}

Library::Library() {
	module = LoadLibraryExW(L"atiadlxx.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
	if (!module) {
		error = "atiadlxx.dll not found"s;
		return;
	}
	int (*create)(MallocCallback, int, Context*){nullptr};
	int (*count)(Context, int*){nullptr};
	int (*information)(Context, AdapterInfo*, int){nullptr};
	load(create, "ADL2_Main_Control_Create");
	load(destroy, "ADL2_Main_Control_Destroy");
	load(count, "ADL2_Adapter_NumberOfAdapters_Get");
	load(information, "ADL2_Adapter_AdapterInfo_Get");
	if (!create || !destroy || !count || !information) {
		error = "atiadlxx.dll does not have the ADL2 adapter functions"s;
		return;
	}
	if (create(allocate, 1, &context) != ok) { // 1: only the adapters that are present and enabled
		context = nullptr;
		error = "ADL did not start"s;
		return;
	}
	int adapterCount(0);
	if (count(context, &adapterCount) != ok || adapterCount <= 0) {
		error = "ADL lists no adapters"s;
		return;
	}
	adapters.resize(adapterCount);
	if (information(context, adapters.data(), static_cast<int>(adapters.size()*sizeof(AdapterInfo))) != ok) {
		adapters.clear();
		error = "ADL does not show the data of the adapters"s;
	}
}

Library::~Library() {
	if (context) destroy(context);
	if (module) FreeLibrary(static_cast<HMODULE>(module));
}

void* Library::symbol(const char *name) const {
	return module ? reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(module), name)) : nullptr;
}

std::vector<int> Library::adaptersAt(const OpenCL::PciLocation &pci) const {
	std::vector<int> found;
	for (const auto &adapter : adapters) {
		if (adapter.iBusNumber == static_cast<int>(pci.bus) && adapter.iDeviceNumber == static_cast<int>(pci.device) && adapter.iFunctionNumber == static_cast<int>(pci.function))
			found.push_back(adapter.iAdapterIndex);
	}
	return found;
}
}
#endif
