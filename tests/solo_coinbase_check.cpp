// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

// Tests the coinbase transaction of a solo block with the dev fee. The test reads the transaction byte by byte. It
// verifies the output for the payout address, the output for the dev address and the witness commitment. The script
// of the dev address must be the script that Riecoin Core decodes from the address.
#include "DevFee.hpp"
#include "Riecoin.hpp"
#include <cstdio>
#include <stdexcept>

static void require(bool value, const std::string &message) {
	if (!value) throw std::runtime_error(message);
}

struct Reader {
	const std::vector<uint8_t> &bytes;
	size_t position{0};
	uint8_t byte() {
		require(position < bytes.size(), "coinbase too short");
		return bytes[position++];
	}
	std::vector<uint8_t> take(size_t n) {
		require(position + n <= bytes.size(), "coinbase too short");
		std::vector<uint8_t> part(bytes.begin() + position, bytes.begin() + position + n);
		position += n;
		return part;
	}
	uint64_t le(size_t n) {
		uint64_t value(0);
		for (size_t i(0) ; i < n ; i++) value |= static_cast<uint64_t>(byte()) << (8*i);
		return value;
	}
};

// Returns the outputs (value and script) of a SegWit coinbase from Riecoin::coinbase, and verifies its other fields.
static std::vector<std::pair<uint64_t, std::vector<uint8_t>>> outputs(const std::vector<uint8_t> &coinbase, const uint32_t height, const std::vector<uint8_t> &dwc) {
	Reader r{coinbase};
	require(r.le(4) == 1U && r.byte() == 0x00 && r.byte() == 0x01 && r.byte() == 1U, "version, SegWit marker and flag, 1 input");
	require(r.take(32) == std::vector<uint8_t>(32, 0x00) && r.le(4) == 0xFFFFFFFFU, "the coinbase input");
	const std::vector<uint8_t> scriptSig(r.take(r.byte()));
	require(scriptSig.size() >= 4U + 10U + 4U && scriptSig[0] == 3U && (scriptSig[1] | scriptSig[2] << 8 | scriptSig[3] << 16) == height, "the height in the scriptSig");
	require(std::string(scriptSig.begin() + 4, scriptSig.end() - 4) == "/waveMiner2xxx/", "the coinbase message, then 4 random bytes");
	require(r.le(4) == 0xFFFFFFFFU, "the input's sequence");
	const size_t count(r.byte());
	std::vector<std::pair<uint64_t, std::vector<uint8_t>>> paid;
	for (size_t i(0) ; i < count ; i++) {
		const uint64_t value(r.le(8));
		paid.push_back({value, r.take(r.byte())});
	}
	require(!paid.empty() && paid.back() == std::make_pair(uint64_t{0U}, dwc), "the witness commitment last, paying nothing");
	paid.pop_back();
	require(r.byte() == 1U && r.byte() == 32U && r.take(32) == std::vector<uint8_t>(32, 0x00), "the coinbase's witness");
	require(r.le(4) == 0U && r.position == coinbase.size(), "the lock time ends it");
	return paid;
}

int main() {
	try {
		// The script of the dev address, as Riecoin Core decodes it (riecoin-tx -json -create outaddr=0.1:<address>)
		const std::vector<uint8_t> devScript(Riecoin::decodeAddress(DevFee::address)->script);
		require(Riecoin::hex(devScript) == "001417fff091dcbc58e60504b010a97f4c35ba98b42f", "the dev address's script: " + Riecoin::hex(devScript));
		const std::vector<uint8_t> minerScript(*Riecoin::fromHex("5120dfe2ce2968c33405de290ab4c05686adf72373951bd7cdab8ec164ffc1049df3"));
		const std::vector<uint8_t> dwc(*Riecoin::fromHex("6a24aa21a9ede2f61c3f71d1defd3fa999dfa36953755c690689799962b48bebd836974e8cf9"));
		const std::string tagText("/waveMiner2xxx/");
		std::vector<uint8_t> tag(tagText.begin(), tagText.end());
		tag.insert(tag.end(), {0x01, 0x02, 0x03, 0x04});
		const auto coinbaseGen([&tag](const std::vector<std::pair<uint64_t, std::vector<uint8_t>>> &paying, const uint32_t height, const std::vector<uint8_t> &commitment) {
			return Riecoin::coinbase(height, tag, paying, commitment).transaction;
		});
		const uint32_t height(2700000U);
		const uint64_t reward(625004650U); // 6.25 RIC, and 4650 satoshis (the miner's half of the fees)
		auto paid(outputs(coinbaseGen(DevFee::coinbaseOutputs(DevFee::split(reward, 5.), minerScript, devScript), height, dwc), height, dwc));
		require(paid.size() == 2 && paid[0] == std::make_pair(uint64_t{593754418U}, minerScript) && paid[1] == std::make_pair(uint64_t{31250232U}, devScript), "5%: 95% to the payout address, 5% to the dev address");
		paid = outputs(coinbaseGen(DevFee::coinbaseOutputs(DevFee::split(reward, 0.), minerScript, devScript), height, dwc), height, dwc);
		require(paid.size() == 1 && paid[0] == std::make_pair(reward, minerScript), "DevFee = 0: all to the payout address");
		paid = outputs(coinbaseGen(DevFee::coinbaseOutputs(DevFee::split(reward, 2.5), minerScript, devScript), height, dwc), height, dwc);
		require(paid.size() == 2 && paid[0].first + paid[1].first == reward && paid[1].first == 15625116U, "2.5%");
		std::printf("PASS solo coinbase: payout and dev fee outputs, witness commitment, dev address script\n");
		return 0;
	} catch (const std::exception &e) {
		std::fprintf(stderr, "FAIL solo coinbase: %s\n", e.what());
		return 1;
	}
}
