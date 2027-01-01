// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

// The settings of the miner: "Key = Value" lines in the settings file, then the same format on the command line. The
// command line has priority, because the miner reads it last. Settings.cpp contains the table of the keys.
// examples/reference.conf describes them for the user.
#ifndef HEADER_Settings_hpp
#define HEADER_Settings_hpp

#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>
#include "Core.hpp"
#include "DevFee.hpp"

// A pool or a node. Host and the keys after it describe one server, until the next Host. The keys before the first Host
// also belong to the first server. A server without Username, Password and Cookie uses those of the previous server.
struct Server {
	std::string host{"127.0.0.1"};
	uint16_t port{28332};
	bool tls{false}, tlsVerify{true}; // Pool mode: stratum+ssl:// or stratum+tls:// in Host, and TLSVerify
	std::string tlsPin; // TLSPin: sha256//<base64>. The miner trusts only this public key
	std::string username, password, cookie;
	bool loginGiven{false}; // True if one of these three settings is present
	bool node{false}; // Pool mode: http:// in Host. A node for solo mining when no pool answers
	std::string str() const {return (tls ? "stratum+ssl://"s : node ? "http://"s : ""s) + host + ":"s + std::to_string(port);}
};

struct Options {
	std::string mode{"Benchmark"}; // Solo, Pool, Benchmark or Search
	Core::Configuration miningConfig; // The settings that the miner core uses without a change
	// Pool and Solo
	std::vector<Server> servers{Server()}; // In order of priority
	std::string proxy, payoutAddress;
	std::vector<std::string> rules;
	uint16_t difficultyOffset{0}; // In steps of 32 bits
	double restartDifficultyFactor{1.03}, devFee{DevFee::defaultPercent};
	// GPUs: the text of OpenCLDevices, whether OpenCLPlatform or OpenCLDevice is present, and the texts of the per-GPU
	// settings (GPUSettings, GPUTuning). The miner reads these texts when it knows the list of devices.
	std::optional<std::string> openCLDevices;
	bool openCLDeviceSet{false};
	std::map<std::string, std::string> gpuSettings;
	// Statistics and output
	double refreshInterval{30.}, statsAverageInterval{120.}; // In seconds
	uint16_t apiPort{0}; // 0 disables the API
	std::string apiPassword, apiNetworks;
	bool rawOutput{false}, asciiBorders{false}, logDebug{true};
	// Benchmark and Search
	double difficulty{1024.}, benchmarkBlockInterval{150.}, benchmarkTimeLimit{960.}; // Interval and limit in seconds
	uint64_t benchmarkPrimeCountLimit{10000000};
	bool benchmarkNetworkOffsets{false}; // Offsets of Difficulty - 264 bits, the limit of pools and nodes
	uint16_t tupleLengthMin{0};
	std::string tuplesFile{"Tuples.txt"};
	bool keepRunning{false};
	uint64_t filePrimeTableLimit{0}; // GeneratePrimeTableFileUpTo
};

// Reads the settings. The first argument is the settings file, and the default is waveMiner.conf. `messages` receives one
// line for each invalid or unknown setting. Returns false if the miner cannot read the file and the command line has no
// settings.
bool readSettings(int argc, char **argv, Options &options, std::string &messages);

// Returns the key and the value of a "Key = Value" line, without the spaces around the '='. Returns nothing if the line
// has no '='.
std::optional<std::pair<std::string, std::string>> keyAndValue(const std::string &line);

#endif
