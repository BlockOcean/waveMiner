// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

// The steps before mining: the commands that do not start mining, and the messages about waveMiner, the PC and the
// settings.
#ifndef HEADER_Startup_hpp
#define HEADER_Startup_hpp

#include "Settings.hpp"

// The commands. Each function returns the exit code.
int listOpenCLDevices(); // --list-opencl-devices shows the GPUs, their Auto values, sensors and tuning
int resetGPUTuning(); // --reset-gpu-tuning sets the tuning of all AMD GPUs to the defaults of the driver
int showHelp(); // help
int writePrimeTable(uint64_t limit); // GeneratePrimeTableFileUpTo

void logProgram(); // The version, the credits and the PC
void startLog(const Options&, const std::string &messages); // Applies the output settings, and logs `messages`
// Logs the mode and its settings. If solo mining has no valid payout address, it logs the reason and returns false.
bool logMode(const Options&);

#endif
