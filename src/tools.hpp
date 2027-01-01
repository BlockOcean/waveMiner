// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT
// Contains parts of rieMiner, (c) 2017-2025 Pttn and contributors (https://riecoin.xyz/rieMiner), MIT license

// The log, and other small functions of the program.
#ifndef HEADER_tools_hpp
#define HEADER_tools_hpp

#include <mutex>
#include <string>
#include "Display.hpp" // Also MessageType
#include "Core.hpp"

void waitForUser(); // "Press Enter to continue...", so that the window of waveMiner does not close after an error

std::string hostUsageStr(); // "Host: CPU 12.3 s (user 11.9 s, system 0.4 s), peak memory 2.41 GiB"

// Writes lines to the console through the display, and to the debug file, waveMiner_debug_<date>.log. The lines for the
// debug file wait until the settings specify whether to write it.
class Logger {
	std::recursive_mutex _mutex; // Protects the debug file. Recursive, because startDebugFile calls logDebug
	enum class DebugFile {Undecided, Written, Off} _debugFile{DebugFile::Undecided};
	std::string _path, _waiting;
	bool _failed{false}; // True if the last write failed
	Display _display;
public:
	Display& display() {return _display;}
	std::string startDebugFile(); // Writes the waiting lines, then each new line. Returns the file name
	void noDebugFile();
	void log(const std::string&, const MessageType& = MessageType::NORMAL);
	// For lines that the dashboard shows in another form or omits. These are the rates at each refresh, the averages,
	// and the shares with at least two primes less than the target. The debug file contains these lines. The screen
	// shows them only without the dashboard.
	void logPlain(const std::string&, const MessageType& = MessageType::NORMAL);
	void logDebug(const std::string&); // Only in the debug file
	void hr() {log(std::string(59, '-') + "\n"s);}
};

#endif
