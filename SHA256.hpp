// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

// SHA-256 (FIPS 180-4), for the hashes of the blocks, the transactions and the merkle trees of Riecoin.
#ifndef HEADER_SHA256_hpp
#define HEADER_SHA256_hpp

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>

namespace SHA256 {
using State = std::array<uint32_t, 8>;
// initialState contains the first 32 bits of the fractional parts of the square roots of the first 8 primes.
// roundConstants contains the same bits of the cube roots of the first 64 primes.
constexpr State initialState{0x6a09e667U, 0xbb67ae85U, 0x3c6ef372U, 0xa54ff53aU, 0x510e527fU, 0x9b05688cU, 0x1f83d9abU, 0x5be0cd19U};
constexpr std::array<uint32_t, 64> roundConstants{
	0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U, 0x3956c25bU, 0x59f111f1U, 0x923f82a4U, 0xab1c5ed5U,
	0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U, 0x72be5d74U, 0x80deb1feU, 0x9bdc06a7U, 0xc19bf174U,
	0xe49b69c1U, 0xefbe4786U, 0x0fc19dc6U, 0x240ca1ccU, 0x2de92c6fU, 0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU,
	0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U, 0xc6e00bf3U, 0xd5a79147U, 0x06ca6351U, 0x14292967U,
	0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU, 0x53380d13U, 0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U,
	0xa2bfe8a1U, 0xa81a664bU, 0xc24b8b70U, 0xc76c51a3U, 0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U,
	0x19a4c116U, 0x1e376c08U, 0x2748774cU, 0x34b0bcb5U, 0x391c0cb3U, 0x4ed8aa4aU, 0x5b9cca4fU, 0x682e6ff3U,
	0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U, 0x90befffaU, 0xa4506cebU, 0xbef9a3f7U, 0xc67178f2U};

inline uint32_t rotateRight(const uint32_t x, const int n) {return (x >> n) | (x << (32 - n));}

inline void addBlock(State &state, const uint8_t *block) { // A block has 64 bytes
	std::array<uint32_t, 64> w;
	for (size_t t(0) ; t < 16 ; t++)
		w[t] = uint32_t(block[4*t]) << 24 | uint32_t(block[4*t + 1]) << 16 | uint32_t(block[4*t + 2]) << 8 | block[4*t + 3];
	for (size_t t(16) ; t < 64 ; t++) {
		const uint32_t x(w[t - 15]), y(w[t - 2]);
		w[t] = w[t - 16] + (rotateRight(x, 7) ^ rotateRight(x, 18) ^ (x >> 3)) + w[t - 7] + (rotateRight(y, 17) ^ rotateRight(y, 19) ^ (y >> 10));
	}
	auto [a, b, c, d, e, f, g, h] = state;
	for (size_t t(0) ; t < 64 ; t++) {
		const uint32_t t1(h + (rotateRight(e, 6) ^ rotateRight(e, 11) ^ rotateRight(e, 25)) + ((e & f) ^ (~e & g)) + roundConstants[t] + w[t]);
		const uint32_t t2((rotateRight(a, 2) ^ rotateRight(a, 13) ^ rotateRight(a, 22)) + ((a & b) ^ (a & c) ^ (b & c)));
		h = g;
		g = f;
		f = e;
		e = d + t1;
		d = c;
		c = b;
		b = a;
		a = t1 + t2;
	}
	const State change{a, b, c, d, e, f, g, h};
	for (size_t i(0) ; i < state.size() ; i++) state[i] += change[i];
}

inline std::array<uint8_t, 32> hash(const uint8_t *data, const size_t size) {
	State state(initialState);
	const size_t rest(size % 64);
	for (size_t i(0) ; i < size - rest ; i += 64) addBlock(state, data + i);
	// The end contains the rest of the data, a bit 1, zeros, and the length of the data in bits in the last 8 bytes. It
	// needs one or two blocks.
	std::array<uint8_t, 128> end{};
	std::copy(data + size - rest, data + size, end.begin());
	end[rest] = 0x80;
	const size_t endSize(rest < 56 ? 64 : 128);
	for (size_t i(0) ; i < 8 ; i++) end[endSize - 1 - i] = static_cast<uint8_t>((uint64_t(size)*8) >> 8*i);
	for (size_t i(0) ; i < endSize ; i += 64) addBlock(state, end.data() + i);
	std::array<uint8_t, 32> hash;
	for (size_t i(0) ; i < hash.size() ; i++) hash[i] = static_cast<uint8_t>(state[i/4] >> (24 - 8*(i % 4)));
	return hash;
}
}

#endif
