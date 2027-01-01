// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

// Tests SHA-256 with the examples of NIST: FIPS 180-4 with its "Examples with Intermediate Values", and the short and
// long messages of the Cryptographic Algorithm Validation Program. It also tests all lengths up to 200 bytes, which
// include the lengths around the ends of the blocks.
#include "SHA256.hpp"
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

static std::string hexHash(const std::string &message) {
	std::string hex;
	for (const uint8_t byte : SHA256::hash(reinterpret_cast<const uint8_t*>(message.data()), message.size())) {
		char digits[3];
		std::snprintf(digits, sizeof(digits), "%02x", byte);
		hex += digits;
	}
	return hex;
}

int main() {
	const std::vector<std::pair<std::string, std::string>> examples{
		{"", "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"},
		{"abc", "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"},
		{"\xd3", "28969cdfa74a12c82f3bad960b0b000aca2ac329deea5c2328ebc6f2ba9802c1"},
		{"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq", "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"},
		{"abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmnoijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu",
			"cf5b16a778af8380036ce59e7b0492370b249b11e8f07a51afac45037afee9d1"},
		{std::string(1000000, 'a'), "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"}};
	for (const auto &example : examples) {
		if (hexHash(example.first) != example.second) {
			std::fprintf(stderr, "FAIL SHA-256 of %zu bytes: %s, expected %s\n", example.first.size(), hexHash(example.first).c_str(), example.second.c_str());
			return 1;
		}
	}
	// The hash of all hashes for messages of 0 to 200 bytes "a". The expected value comes from hashlib of Python.
	std::string hashes;
	for (size_t size(0) ; size <= 200 ; size++) hashes += hexHash(std::string(size, 'a'));
	if (hexHash(hashes) != "eb555248bd20c7831e511d4461b42c9b084e3a64b44d57b00051172f8afe03ff") {
		std::fprintf(stderr, "FAIL SHA-256 at the lengths 0 to 200: %s\n", hexHash(hashes).c_str());
		return 1;
	}
	std::printf("PASS SHA-256: NIST's examples, every length to 200 bytes\n");
	return 0;
}
