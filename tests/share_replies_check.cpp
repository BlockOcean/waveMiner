// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

// Tests how the miner reads the reply of a Stratum pool to a share. The pool accepts the share, or it returns a
// reason in an error that is an array, an object or a string. The miner must also determine if the share is stale.
#include "Client.hpp"
#include <cstdio>
#include <stdexcept>

static void require(bool value, const std::string &message) {
	if (!value) throw std::runtime_error(message);
}

static ShareReply reply(const std::string &text) {
	return shareReply(nlohmann::json::parse(text));
}

int main() {
	try {
		require(reply(R"({"id": 4, "result": true, "error": null})").accepted, "result true is accepted");
		require(reply(R"({"id": 0, "result": true})").accepted, "result true without error is accepted");
		auto r(reply(R"({"id": 5, "result": null, "error": [23, "Low difficulty share", null]})"));
		require(!r.accepted && !r.stale && r.reason == "Low difficulty share" && r.refusal() == "invalid (rejected by the pool: Low difficulty share)", "array error: " + r.reason);
		r = reply(R"({"id": 6, "result": false, "error": [21, "Job not found", null]})");
		require(!r.accepted && r.stale && r.reason == "Job not found" && r.refusal() == "stale (Job not found)", "code 21 is stale: " + r.reason);
		r = reply(R"({"id": 7, "result": null, "error": {"code": 22, "message": "Duplicate share"}})");
		require(!r.accepted && !r.stale && r.reason == "Duplicate share", "object error: " + r.reason);
		r = reply(R"({"id": 8, "result": false, "error": "Stale share"})");
		require(!r.accepted && r.stale && r.reason == "Stale share", "string error: " + r.reason);
		r = reply(R"({"id": 9, "result": false, "error": null})");
		require(!r.accepted && !r.stale && r.reason == "no reason given", "no error: " + r.reason);
		r = reply(R"({"id": 10, "result": null, "error": [20, {"detail": "old job"}]})");
		require(!r.accepted && r.stale && r.reason.find("old job") != std::string::npos, "error without message text: " + r.reason);
		ResultCounts first, second; // The first has 4 refused shares, 3 of them stale. The second has 1 stale share
		first.rejected = 4;
		first.rejectedStale = first.stale = 3;
		second.rejected = second.rejectedStale = second.stale = 1;
		require(first.refused() == 1 && second.refused() == 0, "a share refused for being late is not in a GPU's rejected");
		first.add(second);
		require(first.refused() == 1 && first.stale == 4, "nor in the total's, which has it as stale");
		std::printf("PASS share replies: accepted, reasons from array, object and string errors, stale detection\n");
		return 0;
	} catch (const std::exception &e) {
		std::fprintf(stderr, "FAIL share replies: %s\n", e.what());
		return 1;
	}
}
