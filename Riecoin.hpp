// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

// The parts of a Riecoin block that the miner creates: the block header, its proof of work target and nOffset, and the
// coinbase transaction. This file also contains merkle roots and payout addresses. The code was written from the
// protocol (the rules of Riecoin Core).
#ifndef HEADER_Riecoin_hpp
#define HEADER_Riecoin_hpp

#include <array>
#include <cstdint>
#include <gmpxx.h>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace Riecoin {
using Bytes = std::vector<uint8_t>;
using Hash = std::array<uint8_t, 32>;

Hash sha256d(const uint8_t *data, size_t size);
inline Hash sha256d(const Bytes &data) {return sha256d(data.data(), data.size());}
std::string hex(const uint8_t *data, size_t size); // Lowercase, in the order of the bytes
inline std::string hex(const Bytes &data) {return hex(data.data(), data.size());}
template <size_t N> std::string hex(const std::array<uint8_t, N> &data) {return hex(data.data(), N);}
std::optional<Bytes> fromHex(const std::string&); // Accepts only pairs of hex digits
std::optional<Hash> hashFromHex(const std::string&); // Accepts only 64 hex digits, in the order of the bytes
template <class C> C reversed(C c) {return C(c.rbegin(), c.rend());}
template <size_t N> std::array<uint8_t, N> reversed(std::array<uint8_t, N> a) {
	for (size_t i(0) ; i < N/2 ; i++) std::swap(a[i], a[N - 1 - i]);
	return a;
}

// The block header has 112 bytes: version, hash of the previous block, merkle root, time (64 bits), nBits, nOffset.
struct Header {
	uint32_t version{0};
	Hash previous{}, merkleRoot{};
	uint64_t time{0};
	uint32_t bits{0};
	std::array<uint8_t, 32> offset{};
	Bytes bytes() const;
	Hash powHash() const; // Of the first 80 bytes (all except nOffset), for the target
	Hash hash() const; // Of all 112 bytes. This is the block id, which nodes show in the reversed byte order
};

// PoW version 1. The difficulty is nBits/256. The target is (256 + L) . powHash . zeros:
// - L (8 bits) is the fractional part of the difficulty.
// - powHash is the hash as a little endian number (256 bits).
// - The number of zeros is difficulty - 264 (integer part).
// Each step of the difficulty offset increases the difficulty by 32. The miner selects this offset and writes it in
// nOffset. The target is 0 if the difficulty is below 264.
double difficulty(uint32_t bits);
mpz_class target(const Header&, uint16_t difficultyOffset);
// The nOffset for a solution n = target + offset, with the positions of the bytes:
// [31-30 primorial number | 29-14 primorial factor | 13-2 primorial offset |
// 1-0 version 2, with the difficulty offset in bits 5 to 15].
std::array<uint8_t, 32> offset(uint16_t primorialNumber, uint64_t primorialFactor, uint64_t primorialOffset, uint16_t difficultyOffset);

// Merkle roots. The first function uses the transaction ids. If a level has an odd number of ids, the last id is paired
// with itself. The second function hashes the id of the coinbase with each branch from Stratum, in their order.
Hash merkleRoot(std::vector<Hash> ids);
Hash merkleRoot(const Hash &coinbaseId, const std::vector<Hash> &branches);

Bytes compactSize(uint64_t); // The integer with a variable length, as in Bitcoin
// Returns the script of the output with the witness commitment, for the witness ids of the block. The first id is that
// of the coinbase, and it counts as 0.
Bytes witnessCommitment(std::vector<Hash> witnessIds);
// The coinbase of a solo block. Its input script contains the height (BIP 34) and `tag`. `outputs` contains the
// payments (value in 10^-8 RIC, script). With a witness commitment, the coinbase also has an output for it, and a
// witness (32 zero bytes).
struct Coinbase {
	Bytes transaction; // As in the block
	Hash id; // Without the witness
};
Coinbase coinbase(uint32_t height, const Bytes &tag, const std::vector<std::pair<uint64_t, Bytes>> &outputs, const Bytes &witnessCommitment);

// A payout address in bech32m, which Riecoin uses for every witness version: ric1q (version 0, 20 or 32 bytes) or ric1p
// (version 1, 32 bytes). The address starts with the prefix of the network (ric, tric for testnet, rric for regtest).
// The miner refuses other witness versions, because anyone could spend their outputs until a soft fork defines these
// versions.
struct Address {
	std::string network; // The prefix: ric, tric or rric
	Bytes script;
};
std::optional<Address> decodeAddress(const std::string&);
}

#endif
