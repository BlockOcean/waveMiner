// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

// The parts that the whole program uses: the version, the settings and the log.
#ifndef HEADER_main_hpp
#define HEADER_main_hpp

#include "Settings.hpp"
#include "tools.hpp"

#ifndef versionShort // CMakeLists.txt defines the version for waveMiner, but not for the tests
#define versionShort "test"
#define versionString "waveMiner test"
#endif

inline Logger logger;

#endif
