// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

// Compares the consensus data of a block with recorded values for fixed inputs, byte for byte:
// - the block header, its PoW target and the nOffset
// - the solo coinbase and its txid
// - the merkle roots, in solo mode from the transactions, and in pool mode from the branches of Stratum
// - the payout scripts of addresses
// The recorded values come from the client code of rieMiner, and our own code must create the same bytes. --print shows
// the calculated values.
#include "DevFee.hpp"
#include "Riecoin.hpp"
#include <cstdio>
#include <map>

using namespace Riecoin;
using namespace std::string_literals;

static Hash bytes32(const uint8_t start, const uint8_t step) {
	Hash bytes;
	for (size_t i(0) ; i < bytes.size() ; i++) bytes[i] = static_cast<uint8_t>(start + step*i);
	return bytes;
}

static Bytes bytesOf(const std::string &text) {return *fromHex(text);}

int main(int argc, char **argv) {
	const bool print(argc > 1 && std::string(argv[1]) == "--print");
	std::vector<std::pair<std::string, std::string>> values;
	// Header and target
	Header header;
	header.version = 0x20000000U;
	header.previous = bytes32(1, 7);
	header.merkleRoot = bytes32(3, 11);
	header.time = 0x0000000123456789ULL;
	header.bits = 0x0004805aU; // Difficulty 1152.35
	values.push_back({"offset", hex(offset(120U, 0x0123456789abcdefULL, 0xfedcba9876543210ULL, 0U))});
	values.push_back({"offset-difficulty-offset-5", hex(offset(120U, 0x0123456789abcdefULL, 0xfedcba9876543210ULL, 5U))});
	header.offset = offset(120U, 0x0123456789abcdefULL, 0xfedcba9876543210ULL, 0U);
	values.push_back({"header", hex(header.bytes())});
	values.push_back({"target-1152.35", target(header, 0U).get_str(16)});
	values.push_back({"target-1152.35-offset-3", target(header, 3U).get_str(16)});
	header.bits = 0x00048000U; // Difficulty 1152
	values.push_back({"target-1152", target(header, 0U).get_str(16)});
	header.bits = 0x00012000U; // Difficulty 288, as in regtest mode
	header.time = 0x6764e2c0ULL;
	values.push_back({"target-288", target(header, 0U).get_str(16)});
	char text[32];
	std::snprintf(text, sizeof(text), "%.10g", difficulty(0x0004805aU));
	values.push_back({"difficulty-1152.35", text});
	// The solo coinbase at several heights, with the outputs for the payout address and the dev fee. The test creates
	// it with and without a witness commitment.
	const Bytes minerScript(bytesOf("5120dfe2ce2968c33405de290ab4c05686adf72373951bd7cdab8ec164ffc1049df3"));
	const Bytes devScript(bytesOf("512017fff0901bc66e6fc0ac28cf6ff3c675d94d6705446a9bad0879b1d7a18fdf67"));
	const Bytes dwc(bytesOf("6a24aa21a9ede2f61c3f71d1defd3fa999dfa36953755c690689799962b48bebd836974e8cf9"));
	const auto outputs(DevFee::coinbaseOutputs(DevFee::split(625004650U, 5.), minerScript, devScript));
	const std::string tagText("/rMCL2xxx/"); // The tag in the recorded values
	Bytes tag(tagText.begin(), tagText.end());
	tag.insert(tag.end(), {0xde, 0xad, 0xbe, 0xef}); // Fixed values instead of the 4 random bytes
	for (const uint32_t height : {1U, 16U, 17U, 127U, 128U, 255U, 256U, 32767U, 32768U, 2700000U}) {
		const Coinbase made(coinbase(height, tag, outputs, dwc));
		values.push_back({"coinbase-" + std::to_string(height), hex(made.transaction)});
		values.push_back({"coinbase-txid-" + std::to_string(height), hex(made.id)});
	}
	values.push_back({"coinbase-no-witness", hex(coinbase(2700000U, tag, DevFee::coinbaseOutputs(DevFee::split(625004650U, 0.), minerScript, devScript), {}).transaction)});
	values.push_back({"witness-commitment-0", hex(witnessCommitment({}))});
	values.push_back({"witness-commitment-3", hex(witnessCommitment({Hash{}, bytes32(5, 3), bytes32(9, 1)}))});
	// The merkle roots. In solo mode, they come from the txids, and the last txid counts twice if the number is odd. In
	// pool mode, they come from the branches of Stratum.
	std::vector<Hash> txIds;
	for (uint8_t count(1) ; count <= 7 ; count++) {
		txIds.push_back(bytes32(13*count, count));
		values.push_back({"merkle-" + std::to_string(count), hex(merkleRoot(txIds))});
	}
	Bytes stratumCoinbase(bytesOf("01000000010000000000000000000000000000000000000000000000000000000000000000ffffffff2003e0322908"));
	for (const auto &part : {"0a0b0c0d", "01020304", "ffffffff0100f2052a010000001600144a2f5e0c5f0e1a8b9c2d3e4f5a6b7c8d9e0f1a2b00000000"}) {
		const Bytes bytes(bytesOf(part)); // Extra nonce 1, extra nonce 2, coinbase 2
		stratumCoinbase.insert(stratumCoinbase.end(), bytes.begin(), bytes.end());
	}
	std::vector<Hash> branches;
	values.push_back({"stratum-merkle-0", hex(merkleRoot(sha256d(stratumCoinbase), branches))});
	for (uint8_t count(1) ; count <= 3 ; count++) {
		branches.push_back(bytes32(17*count, count + 2));
		values.push_back({"stratum-merkle-" + std::to_string(count), hex(merkleRoot(sha256d(stratumCoinbase), branches))});
	}
	// The payout scripts of addresses. The valid addresses are test vectors of Riecoin Core (key_io_valid.json) and the
	// address of the dev fee. The miner must refuse an address in these cases:
	// - It has the prefix of Bitcoin.
	// - It has both uppercase and lowercase letters.
	// - Its checksum is incorrect, or is a checksum of bech32 instead of bech32m.
	// - The miner does not support its witness version or its length.
	for (const auto address : {"ric1p3cu2757hcnrquwkjpr89qejyzqmwnuv3uzm4qd480aj7964yw5jq2ey4mw", "ric1q6jsfackutjfnrdq3pw5n4322ls2d5w7aeul4dy",
	                           "rric1p8yg9vpvk35afvwqpz266zre6z8ns3hz5z2pnc3at0smg5gdealssjp6p9k", DevFee::address,
	                           "RIC1P3CU2757HCNRQUWKJPR89QEJYZQMWNUV3UZM4QD480AJ7964YW5JQ2EY4MW", "ric1q3cu2757hcnrquwkjpr89qejyzqmwnuv3uzm4qd480aj7964yw5jq4j5sxs",
	                           "bc1p3cu2757hcnrquwkjpr89qejyzqmwnuv3uzm4qd480aj7964yw5jq9zhnx5", "Ric1p3cu2757hcnrquwkjpr89qejyzqmwnuv3uzm4qd480aj7964yw5jq2ey4mw",
	                           "ric1q6jsfackutjfnrdq3pw5n4322ls2d5w7avq0egx", "ric1p6jsfackutjfnrdq3pw5n4322ls2d5w7ajzg7q0", "ric1zgv3s8qzpjs",
	                           "ric1p3cu2757hcnrquwkjpr89qejyzqmwnuv3uzm4qd480aj7964yw5jq2ey4mx"}) {
		const std::optional<Address> decoded(decodeAddress(address));
		values.push_back({std::string("address-") + address, decoded ? decoded->network + " "s + hex(decoded->script) : "refused"s});
	}

	const std::map<std::string, std::string> expected{
		{"offset", "02001032547698badcfe00000000efcdab896745230100000000000000007800"},
		{"offset-difficulty-offset-5", "a2001032547698badcfe00000000efcdab896745230100000000000000007800"},
		{"header", "0000002001080f161d242b323940474e555c636a71787f868d949ba2a9b0b7bec5ccd3da030e19242f3a45505b66717c87929da8b3bec9d4dfeaf5000b16212c37424d5889674523010000005a80040002001032547698badcfe00000000efcdab896745230100000000000000007800"},
		{"target-1152.35", "1471195a0c6d73fb9435733a45a26cad7c1cb3393ac1fec7597626737320148b129000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"},
		{"target-1152.35-offset-3", "1471195a0c6d73fb9435733a45a26cad7c1cb3393ac1fec7597626737320148b129000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"},
		{"target-1152", "10013f31216b21ac29bee9dd148bb68494c19eeb7ba48ca14d798ad9c31367155fc000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"},
		{"target-288", "100d1701889eaf3bbc24139ca2d3f2f083960d11855cbbb56fc0e21514503b14355000000"},
		{"difficulty-1152.35", "1152.351562"},
		{"coinbase-1", "010000000001010000000000000000000000000000000000000000000000000000000000000000ffffffff0f512f724d434c327878782fdeadbeefffffffff0332f9632300000000225120dfe2ce2968c33405de290ab4c05686adf72373951bd7cdab8ec164ffc1049df338d7dc010000000022512017fff0901bc66e6fc0ac28cf6ff3c675d94d6705446a9bad0879b1d7a18fdf670000000000000000266a24aa21a9ede2f61c3f71d1defd3fa999dfa36953755c690689799962b48bebd836974e8cf90120000000000000000000000000000000000000000000000000000000000000000000000000"},
		{"coinbase-txid-1", "4cbf3da0ab6220bd273a1b350ed20ad17fe9c9f6c1e70eccf1a3df853d3a0244"},
		{"coinbase-16", "010000000001010000000000000000000000000000000000000000000000000000000000000000ffffffff0f602f724d434c327878782fdeadbeefffffffff0332f9632300000000225120dfe2ce2968c33405de290ab4c05686adf72373951bd7cdab8ec164ffc1049df338d7dc010000000022512017fff0901bc66e6fc0ac28cf6ff3c675d94d6705446a9bad0879b1d7a18fdf670000000000000000266a24aa21a9ede2f61c3f71d1defd3fa999dfa36953755c690689799962b48bebd836974e8cf90120000000000000000000000000000000000000000000000000000000000000000000000000"},
		{"coinbase-txid-16", "f17955b8fc87ff64f2b3304ba9d7215f622ff32d2c2f1e5e2cfc9d10570f4e16"},
		{"coinbase-17", "010000000001010000000000000000000000000000000000000000000000000000000000000000ffffffff1001112f724d434c327878782fdeadbeefffffffff0332f9632300000000225120dfe2ce2968c33405de290ab4c05686adf72373951bd7cdab8ec164ffc1049df338d7dc010000000022512017fff0901bc66e6fc0ac28cf6ff3c675d94d6705446a9bad0879b1d7a18fdf670000000000000000266a24aa21a9ede2f61c3f71d1defd3fa999dfa36953755c690689799962b48bebd836974e8cf90120000000000000000000000000000000000000000000000000000000000000000000000000"},
		{"coinbase-txid-17", "f1324af01e15e16da74b39be5f65926f25f60e392c26cfc76ed4232f26114416"},
		{"coinbase-127", "010000000001010000000000000000000000000000000000000000000000000000000000000000ffffffff10017f2f724d434c327878782fdeadbeefffffffff0332f9632300000000225120dfe2ce2968c33405de290ab4c05686adf72373951bd7cdab8ec164ffc1049df338d7dc010000000022512017fff0901bc66e6fc0ac28cf6ff3c675d94d6705446a9bad0879b1d7a18fdf670000000000000000266a24aa21a9ede2f61c3f71d1defd3fa999dfa36953755c690689799962b48bebd836974e8cf90120000000000000000000000000000000000000000000000000000000000000000000000000"},
		{"coinbase-txid-127", "d05affb7b4ccabf29dd8e5d6672a8e9a5a92d062e7accc8831df5cd9ac85f24a"},
		{"coinbase-128", "010000000001010000000000000000000000000000000000000000000000000000000000000000ffffffff110280002f724d434c327878782fdeadbeefffffffff0332f9632300000000225120dfe2ce2968c33405de290ab4c05686adf72373951bd7cdab8ec164ffc1049df338d7dc010000000022512017fff0901bc66e6fc0ac28cf6ff3c675d94d6705446a9bad0879b1d7a18fdf670000000000000000266a24aa21a9ede2f61c3f71d1defd3fa999dfa36953755c690689799962b48bebd836974e8cf90120000000000000000000000000000000000000000000000000000000000000000000000000"},
		{"coinbase-txid-128", "d2b6d67545b35877601f23f4dedd1abfe7ab93a33f962ddbe4af354cef100ff6"},
		{"coinbase-255", "010000000001010000000000000000000000000000000000000000000000000000000000000000ffffffff1102ff002f724d434c327878782fdeadbeefffffffff0332f9632300000000225120dfe2ce2968c33405de290ab4c05686adf72373951bd7cdab8ec164ffc1049df338d7dc010000000022512017fff0901bc66e6fc0ac28cf6ff3c675d94d6705446a9bad0879b1d7a18fdf670000000000000000266a24aa21a9ede2f61c3f71d1defd3fa999dfa36953755c690689799962b48bebd836974e8cf90120000000000000000000000000000000000000000000000000000000000000000000000000"},
		{"coinbase-txid-255", "fc95077739c800b42afd8b3db0aefc8355446a7d3a52dee50674280e64617c88"},
		{"coinbase-256", "010000000001010000000000000000000000000000000000000000000000000000000000000000ffffffff110200012f724d434c327878782fdeadbeefffffffff0332f9632300000000225120dfe2ce2968c33405de290ab4c05686adf72373951bd7cdab8ec164ffc1049df338d7dc010000000022512017fff0901bc66e6fc0ac28cf6ff3c675d94d6705446a9bad0879b1d7a18fdf670000000000000000266a24aa21a9ede2f61c3f71d1defd3fa999dfa36953755c690689799962b48bebd836974e8cf90120000000000000000000000000000000000000000000000000000000000000000000000000"},
		{"coinbase-txid-256", "d6d6707da12e81c8bc1e825539f2366081ec29ddb0353c3ce72e09fd40fd5884"},
		{"coinbase-32767", "010000000001010000000000000000000000000000000000000000000000000000000000000000ffffffff1102ff7f2f724d434c327878782fdeadbeefffffffff0332f9632300000000225120dfe2ce2968c33405de290ab4c05686adf72373951bd7cdab8ec164ffc1049df338d7dc010000000022512017fff0901bc66e6fc0ac28cf6ff3c675d94d6705446a9bad0879b1d7a18fdf670000000000000000266a24aa21a9ede2f61c3f71d1defd3fa999dfa36953755c690689799962b48bebd836974e8cf90120000000000000000000000000000000000000000000000000000000000000000000000000"},
		{"coinbase-txid-32767", "0a77121cc78b10b1f8ee1c00f1e46201c765e56ba4249277f394440eb043c753"},
		{"coinbase-32768", "010000000001010000000000000000000000000000000000000000000000000000000000000000ffffffff12030080002f724d434c327878782fdeadbeefffffffff0332f9632300000000225120dfe2ce2968c33405de290ab4c05686adf72373951bd7cdab8ec164ffc1049df338d7dc010000000022512017fff0901bc66e6fc0ac28cf6ff3c675d94d6705446a9bad0879b1d7a18fdf670000000000000000266a24aa21a9ede2f61c3f71d1defd3fa999dfa36953755c690689799962b48bebd836974e8cf90120000000000000000000000000000000000000000000000000000000000000000000000000"},
		{"coinbase-txid-32768", "4d06df40b1b90f2fd4a3a6b836c21e094f52ddd75b60f64ebae9627d12209f78"},
		{"coinbase-2700000", "010000000001010000000000000000000000000000000000000000000000000000000000000000ffffffff1203e032292f724d434c327878782fdeadbeefffffffff0332f9632300000000225120dfe2ce2968c33405de290ab4c05686adf72373951bd7cdab8ec164ffc1049df338d7dc010000000022512017fff0901bc66e6fc0ac28cf6ff3c675d94d6705446a9bad0879b1d7a18fdf670000000000000000266a24aa21a9ede2f61c3f71d1defd3fa999dfa36953755c690689799962b48bebd836974e8cf90120000000000000000000000000000000000000000000000000000000000000000000000000"},
		{"coinbase-txid-2700000", "9da5e8ad8a2828d18691b81ab6d486f5ee837affb30383e2bc59f4045ddb1326"},
		{"coinbase-no-witness", "01000000010000000000000000000000000000000000000000000000000000000000000000ffffffff1203e032292f724d434c327878782fdeadbeefffffffff016ad0402500000000225120dfe2ce2968c33405de290ab4c05686adf72373951bd7cdab8ec164ffc1049df300000000"},
		{"merkle-1", "0d0e0f101112131415161718191a1b1c1d1e1f202122232425262728292a2b2c"},
		{"merkle-2", "052365c0833639f72f1c594bc66b3811b15a1c08664b2e5a4dfa6c3f53b79134"},
		{"merkle-3", "dfc9a43790764c37345ee465eb4f8badaf5b1c175759e068157e9322d3c29209"},
		{"merkle-4", "2ff5e662454dae49f269207a703ddb0ea64978a306c3107824863ffa861f8b51"},
		{"merkle-5", "7c13aab83ed646257477e67af22366762d692e0c7800569585270f520f5b54f6"},
		{"merkle-6", "45ad44dd83b60d41b97e88839eb4b067b4ed70b18a4fd51b7b41d9ce9b6ffe6d"},
		{"merkle-7", "241df5048fa44c92ad0997f55a41d6e0c3ffaebda8ebe224c43c81b369200719"},
		{"stratum-merkle-0", "eb5a0bb40e624f9c3a46dcf4c84ff8f90dbae7f1883a6a4eec2150ac0f2d5dbc"},
		{"stratum-merkle-1", "2b9dfc46c3e2610ec83cd52c5cd1998cc1b4e70cf8d1e9a1862fd90f333e474b"},
		{"stratum-merkle-2", "46092e7173fe97736de15123c871467bcffc4c9e09e3897d45bd1e389550f69b"},
		{"stratum-merkle-3", "a44e6d54cba05706d7b2591af359615cc24906c4f51001913ad9337a000a44e8"},
		{"address-ric1p3cu2757hcnrquwkjpr89qejyzqmwnuv3uzm4qd480aj7964yw5jq2ey4mw", "ric 51208e38af53d7c4c60e3ad208ce5066441036e9f191e0b75036a77f65e2eaa47524"},
		{"address-ric1q6jsfackutjfnrdq3pw5n4322ls2d5w7aeul4dy", "ric 0014d4a09ee2dc5c9331b4110ba93ac54afc14da3bdd"},
		{"address-rric1p8yg9vpvk35afvwqpz266zre6z8ns3hz5z2pnc3at0smg5gdealssjp6p9k", "rric 512039105605968d3a96380112b5a10f3a11e708dc5412833c47ab7c368a21b9efe1"},
		{"address-ric1qzlllpywuh3vwvpgykqg2jl6vxkaf3dp0qg44r6", "ric 001417fff091dcbc58e60504b010a97f4c35ba98b42f"},
		{"address-RIC1P3CU2757HCNRQUWKJPR89QEJYZQMWNUV3UZM4QD480AJ7964YW5JQ2EY4MW", "ric 51208e38af53d7c4c60e3ad208ce5066441036e9f191e0b75036a77f65e2eaa47524"},
		{"address-ric1q3cu2757hcnrquwkjpr89qejyzqmwnuv3uzm4qd480aj7964yw5jq4j5sxs", "ric 00208e38af53d7c4c60e3ad208ce5066441036e9f191e0b75036a77f65e2eaa47524"},
		{"address-bc1p3cu2757hcnrquwkjpr89qejyzqmwnuv3uzm4qd480aj7964yw5jq9zhnx5", "refused"},
		{"address-Ric1p3cu2757hcnrquwkjpr89qejyzqmwnuv3uzm4qd480aj7964yw5jq2ey4mw", "refused"},
		{"address-ric1q6jsfackutjfnrdq3pw5n4322ls2d5w7avq0egx", "refused"},
		{"address-ric1p6jsfackutjfnrdq3pw5n4322ls2d5w7ajzg7q0", "refused"},
		{"address-ric1zgv3s8qzpjs", "refused"},
		{"address-ric1p3cu2757hcnrquwkjpr89qejyzqmwnuv3uzm4qd480aj7964yw5jq2ey4mx", "refused"},
		{"witness-commitment-0", "6a24aa21a9ede2f61c3f71d1defd3fa999dfa36953755c690689799962b48bebd836974e8cf9"},
		{"witness-commitment-3", "6a24aa21a9edffd0918b516e5d355616a75a818d63cabe43c5d38dc5b3a79317e4e3428f10fa"},
	};
	if (print) {
		for (const auto &value : values) std::printf("\t\t{\"%s\", \"%s\"},\n", value.first.c_str(), value.second.c_str());
		return 0;
	}
	size_t failed(0);
	for (const auto &value : values) {
		const auto known(expected.find(value.first));
		if (known != expected.end() && known->second == value.second) continue;
		std::fprintf(stderr, "FAIL block golden: %s is %s, expected %s\n", value.first.c_str(), value.second.c_str(), known == expected.end() ? "(none)" : known->second.c_str());
		failed++;
	}
	if (failed > 0) return 1;
	std::printf("PASS block golden: %zu values byte for byte (header, targets, nOffset, coinbases, txids, witness commitments, merkle roots, addresses)\n", values.size());
	return 0;
}
