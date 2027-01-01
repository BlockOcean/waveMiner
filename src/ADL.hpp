// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

// AMD's ADL (AMD Display Library) on Windows. Its file atiadlxx.dll comes with the driver. The miner loads it at run
// time, because the miner must also run without it.
// The declarations have the same layout as in the ADL SDK, which has the MIT license
// (github.com/GPUOpen-LibrariesAndSDKs/display-library, files include/adl_sdk.h, adl_structures.h and adl_defines.h).
// The functions are as the documentation of the SDK describes them. GPUSensors and GPUTuning each open a Library. Thus,
// each of them has its own ADL2 context.
#ifndef HEADER_ADL_hpp
#define HEADER_ADL_hpp

#ifdef _WIN32
#include <string>
#include <vector>
#include "OpenCL.hpp"

namespace Adl {
typedef void *Context; // ADL_CONTEXT_HANDLE
typedef void* (__stdcall *MallocCallback)(int); // ADL_MAIN_MALLOC_CALLBACK
constexpr int ok = 0; // ADL_OK
constexpr int maxPath = 256; // ADL_MAX_PATH
struct AdapterInfo { // AdapterInfo, with its Windows members
	int iSize, iAdapterIndex;
	char strUDID[maxPath];
	int iBusNumber, iDeviceNumber, iFunctionNumber, iVendorID;
	char strAdapterName[maxPath], strDisplayName[maxPath];
	int iPresent, iExist;
	char strDriverPath[maxPath], strDriverPathExt[maxPath], strPNPString[maxPath];
	int iOSDisplayIndex;
};
static_assert(sizeof(AdapterInfo) == 1572, "ADL's AdapterInfo takes 1572 bytes on Windows");
// ADL calls this function (std::malloc) to allocate the lists that it returns. The caller must release them with
// std::free.
void* __stdcall allocate(int size);

// atiadlxx.dll from System32, where the AMD driver installs it, with an ADL2 context and the list of adapters.
struct Library {
	void *module{nullptr}; // HMODULE
	Context context{nullptr};
	int (*destroy)(Context){nullptr};
	std::vector<AdapterInfo> adapters; // Several for each GPU, one for each display output
	std::string error; // Why ADL is not available
	Library();
	~Library();
	Library(const Library&) = delete;
	Library& operator=(const Library&) = delete;
	void* symbol(const char *name) const;
	template <class Function> void load(Function &function, const char *name) const {
		function = reinterpret_cast<Function>(symbol(name));
	}
	// Returns the adapters of the GPU at this PCI address. ADL does not report the PCI domain. The domain is 0 on
	// Windows PCs and in the OpenCL topology of AMD.
	std::vector<int> adaptersAt(const OpenCL::PciLocation &pci) const;
};
}
#endif

#endif
