// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

#include "Riecoin.hpp"
#include "SHA256.hpp"
#include <algorithm>
#include <cctype>
#include <cstring>

namespace Riecoin {
Hash sha256d(const uint8_t *data, const size_t size) {
	const Hash once(SHA256::hash(data, size));
	return SHA256::hash(once.data(), once.size());
}

std::string hex(const uint8_t *data, const size_t size) {
	constexpr const char *digits("0123456789abcdef");
	std::string text;
	text.reserve(2*size);
	for (size_t i(0) ; i < size ; i++) {
		text += digits[data[i] >> 4];
		text += digits[data[i] & 15];
	}
	return text;
}

static int hexDigit(const char c) {
	if (c >= '0' && c <= '9') return c - '0';
	if (c >= 'a' && c <= 'f') return c - 'a' + 10;
	if (c >= 'A' && c <= 'F') return c - 'A' + 10;
	return -1;
}

std::optional<Bytes> fromHex(const std::string &text) {
	if (text.size() % 2 != 0) return std::nullopt;
	Bytes bytes;
	bytes.reserve(text.size()/2);
	for (size_t i(0) ; i < text.size() ; i += 2) {
		const int high(hexDigit(text[i])), low(hexDigit(text[i + 1]));
		if (high < 0 || low < 0) return std::nullopt;
		bytes.push_back(static_cast<uint8_t>(16*high + low));
	}
	return bytes;
}

std::optional<Hash> hashFromHex(const std::string &text) {
	const std::optional<Bytes> bytes(fromHex(text));
	if (!bytes || bytes->size() != 32) return std::nullopt;
	Hash hash;
	std::copy(bytes->begin(), bytes->end(), hash.begin());
	return hash;
}

static void appendLE(Bytes &bytes, uint64_t value, const size_t size) {
	for (size_t i(0) ; i < size ; i++, value >>= 8) bytes.push_back(static_cast<uint8_t>(value & 255));
}

Bytes Header::bytes() const {
	Bytes bytes;
	bytes.reserve(112);
	appendLE(bytes, version, 4);
	bytes.insert(bytes.end(), previous.begin(), previous.end());
	bytes.insert(bytes.end(), merkleRoot.begin(), merkleRoot.end());
	appendLE(bytes, time, 8);
	appendLE(bytes, bits, 4);
	bytes.insert(bytes.end(), offset.begin(), offset.end());
	return bytes;
}

Hash Header::powHash() const {return sha256d(bytes().data(), 80);}
Hash Header::hash() const {return sha256d(bytes());}

double difficulty(const uint32_t bits) {return static_cast<double>(bits)/256.;}

mpz_class target(const Header &header, const uint16_t difficultyOffset) {
	const uint64_t bits(std::min<uint64_t>(uint64_t{header.bits} + (uint64_t{difficultyOffset} << 13), 0xFFFFFFFFULL));
	if ((bits >> 8) < 264U) return 0;
	const uint32_t df(header.bits & 255U); // L = round(2^(8 + df/256) - 2^8), with integers only
	mpz_class target(256U + ((10U*df*df*df + 7383U*df*df + 5840720U*df + 3997440U) >> 23U)), hash;
	const Hash powHash(header.powHash());
	mpz_import(hash.get_mpz_t(), powHash.size(), -1, 1, 0, 0, powHash.data());
	target <<= 256;
	target += hash;
	target <<= (bits >> 8) - 264U;
	return target;
}

std::array<uint8_t, 32> offset(const uint16_t primorialNumber, const uint64_t primorialFactor, const uint64_t primorialOffset, const uint16_t difficultyOffset) {
	Bytes bytes;
	appendLE(bytes, 2U + (uint32_t{difficultyOffset} << 5), 2);
	appendLE(bytes, primorialOffset, 12); // 64 of the 96 bits
	appendLE(bytes, primorialFactor, 16); // 64 of the 128 bits
	appendLE(bytes, primorialNumber, 2);
	std::array<uint8_t, 32> field;
	std::copy(bytes.begin(), bytes.end(), field.begin());
	return field;
}

static Hash hashPair(const Hash &left, const Hash &right) {
	std::array<uint8_t, 64> pair;
	std::copy(left.begin(), left.end(), pair.begin());
	std::copy(right.begin(), right.end(), pair.begin() + 32);
	return sha256d(pair.data(), pair.size());
}

Hash merkleRoot(std::vector<Hash> ids) {
	if (ids.empty()) return Hash{};
	while (ids.size() > 1) {
		if (ids.size() % 2 != 0) ids.push_back(ids.back());
		for (size_t i(0) ; i < ids.size()/2 ; i++) ids[i] = hashPair(ids[2*i], ids[2*i + 1]);
		ids.resize(ids.size()/2);
	}
	return ids[0];
}

Hash merkleRoot(const Hash &coinbaseId, const std::vector<Hash> &branches) {
	Hash root(coinbaseId);
	for (const auto &branch : branches) root = hashPair(root, branch);
	return root;
}

Bytes compactSize(const uint64_t n) {
	Bytes bytes;
	if (n < 0xFD) appendLE(bytes, n, 1);
	else if (n <= 0xFFFF) {bytes.push_back(0xFD); appendLE(bytes, n, 2);}
	else if (n <= 0xFFFFFFFF) {bytes.push_back(0xFE); appendLE(bytes, n, 4);}
	else {bytes.push_back(0xFF); appendLE(bytes, n, 8);}
	return bytes;
}

Bytes witnessCommitment(std::vector<Hash> witnessIds) {
	if (witnessIds.empty()) witnessIds.push_back(Hash{});
	witnessIds[0] = Hash{}; // The id of the coinbase
	const Hash commitment(hashPair(merkleRoot(witnessIds), Hash{})); // With the witness of the coinbase, 32 zero bytes
	Bytes script{0x6A, 0x24, 0xAA, 0x21, 0xA9, 0xED}; // OP_RETURN, 36 bytes: the header and the hash of the commitment
	script.insert(script.end(), commitment.begin(), commitment.end());
	return script;
}

// Returns the height as a minimal push of a script number (BIP 34). Heights 1 to 16 are OP_1 to OP_16. Other heights
// are little endian bytes with a sign bit.
static Bytes heightPush(const uint32_t height) {
	if (height >= 1 && height <= 16) return {static_cast<uint8_t>(0x50 + height)};
	Bytes number;
	for (uint64_t n(height) ; n > 0 ; n >>= 8) number.push_back(static_cast<uint8_t>(n & 255));
	if (!number.empty() && (number.back() & 0x80)) number.push_back(0x00);
	number.insert(number.begin(), static_cast<uint8_t>(number.size()));
	return number;
}

Coinbase coinbase(const uint32_t height, const Bytes &tag, const std::vector<std::pair<uint64_t, Bytes>> &outputs, const Bytes &witnessCommitment) {
	Bytes input(32, 0x00); // No previous output
	appendLE(input, 0xFFFFFFFFU, 4);
	Bytes script(heightPush(height));
	script.insert(script.end(), tag.begin(), tag.end());
	const Bytes scriptSize(compactSize(script.size()));
	input.insert(input.end(), scriptSize.begin(), scriptSize.end());
	input.insert(input.end(), script.begin(), script.end());
	appendLE(input, 0xFFFFFFFFU, 4); // Sequence
	Bytes paid(compactSize(outputs.size() + (witnessCommitment.empty() ? 0U : 1U)));
	const auto addOutput([&paid](const uint64_t value, const Bytes &outputScript) {
		appendLE(paid, value, 8);
		const Bytes size(compactSize(outputScript.size()));
		paid.insert(paid.end(), size.begin(), size.end());
		paid.insert(paid.end(), outputScript.begin(), outputScript.end());
	});
	for (const auto &output : outputs) addOutput(output.first, output.second);
	if (!witnessCommitment.empty()) addOutput(0U, witnessCommitment);
	const auto serialized([&](const bool withWitness) {
		Bytes transaction;
		appendLE(transaction, 1U, 4); // Version
		if (withWitness) transaction.insert(transaction.end(), {0x00, 0x01}); // Marker and flag
		transaction.push_back(1); // One input
		transaction.insert(transaction.end(), input.begin(), input.end());
		transaction.insert(transaction.end(), paid.begin(), paid.end());
		if (withWitness) {
			transaction.insert(transaction.end(), {0x01, 0x20}); // One stack item of 32 bytes
			transaction.insert(transaction.end(), 32, 0x00);
		}
		appendLE(transaction, 0U, 4); // Lock time
		return transaction;
	});
	return {serialized(!witnessCommitment.empty()), sha256d(serialized(false))};
}

// The checksum of bech32m (BIP 350).
static uint32_t polymod(const Bytes &values) {
	constexpr std::array<uint32_t, 5> generator{0x3B6A57B2, 0x26508E6D, 0x1EA119FA, 0x3D4233DD, 0x2A1462B3};
	uint32_t check(1);
	for (const auto value : values) {
		const uint32_t top(check >> 25);
		check = ((check & 0x1FFFFFF) << 5) ^ value;
		for (size_t i(0) ; i < generator.size() ; i++) {
			if ((top >> i) & 1) check ^= generator[i];
		}
	}
	return check;
}

std::optional<Address> decodeAddress(const std::string &text) {
	constexpr const char *charset("qpzry9x8gf2tvdw0s3jn54khce6mua7l");
	if (text.size() < 8 || text.size() > 90) return std::nullopt;
	const bool lower(std::any_of(text.begin(), text.end(), [](char c) {return c >= 'a' && c <= 'z';})),
	           upper(std::any_of(text.begin(), text.end(), [](char c) {return c >= 'A' && c <= 'Z';}));
	if (lower && upper) return std::nullopt;
	std::string address(text);
	std::transform(address.begin(), address.end(), address.begin(), [](unsigned char c) {return std::tolower(c);});
	const size_t separator(address.rfind('1'));
	if (separator == std::string::npos || separator == 0 || separator + 7 > address.size()) return std::nullopt;
	const std::string network(address.substr(0, separator));
	if (network != "ric" && network != "tric" && network != "rric") return std::nullopt;
	Bytes values;
	for (const char c : network) values.push_back(static_cast<uint8_t>(c) >> 5);
	values.push_back(0);
	for (const char c : network) values.push_back(static_cast<uint8_t>(c) & 31);
	Bytes data;
	for (size_t i(separator + 1) ; i < address.size() ; i++) {
		const char *position(address[i] == '\0' ? nullptr : std::strchr(charset, address[i]));
		if (position == nullptr) return std::nullopt;
		data.push_back(static_cast<uint8_t>(position - charset));
	}
	values.insert(values.end(), data.begin(), data.end());
	if (polymod(values) != 0x2BC830A3) return std::nullopt; // The constant of bech32m
	const uint8_t version(data[0]);
	Bytes program;
	uint32_t accumulator(0), bits(0);
	for (size_t i(1) ; i + 6 < data.size() ; i++) { // Converts groups of 5 bits to bytes, without the checksum
		accumulator = (accumulator << 5) | data[i];
		bits += 5;
		if (bits >= 8) {
			bits -= 8;
			program.push_back(static_cast<uint8_t>((accumulator >> bits) & 255));
		}
		accumulator &= (1U << bits) - 1U;
	}
	if (bits >= 5 || accumulator != 0) return std::nullopt; // The padding must be zero and shorter than 5 bits
	if (!(version == 0 && (program.size() == 20 || program.size() == 32)) && !(version == 1 && program.size() == 32)) return std::nullopt;
	Bytes script{static_cast<uint8_t>(version == 0 ? 0x00 : 0x50 + version), static_cast<uint8_t>(program.size())};
	script.insert(script.end(), program.begin(), program.end());
	return Address{network, script};
}
}
