// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

// The built-in primorial offsets for the known patterns. With a suitable offset, no member of the pattern is a multiple
// of a prime in the primorial. The miner searches these candidates:
// target + offset + primorial*factor
#pragma once
#include <cstdint>
#include <vector>

namespace Core {
// Returns the offsets for a pattern and for candidates of `bits` bits, in the order in which the miner uses them. The
// pattern contains the gaps between its members, starting with 0. The list is empty if the pattern is not built in.
std::vector<uint64_t> builtInOffsets(const std::vector<uint64_t> &pattern, uint64_t bits);
}
