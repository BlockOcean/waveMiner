// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

#pragma once
#include "OpenCL.hpp"
#include "Checked.hpp"
#include <algorithm>

namespace OpenCL {
inline void validateSieveOptions(const PipelineOptions &o) {
	if (!o.sieveWindowSegments) throw std::invalid_argument("OpenCLSieveWindowSegments must be 1 or more.");
	if (o.segmentBits < 5 || o.segmentBits > 31) throw std::invalid_argument("OpenCLSegmentBits must be a number from 5 to 31.");
	for (const uint32_t split : {o.sieveNearSplit, o.sieveFarSplit})
		if (split > 64 || (split & (split - 1)))
			throw std::invalid_argument("OpenCLSieveNearSplit and OpenCLSieveFarSplit must be 0 or a power of 2 up to 64.");
}
}
