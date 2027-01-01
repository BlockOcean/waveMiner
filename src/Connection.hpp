// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

// A connection to a server over TCP or TLS that sends and receives lines. It uses curl for proxies, DNS, IPv6 and TLS
// (Schannel on Windows, mbedTLS or OpenSSL on Linux).
// TLS verifies the certificate and the host name with the trusted certificates of the system. With a pin, it verifies
// only that the server has the pinned public key, for example for a self-signed certificate. If `verify` is false and
// there is no pin, it verifies nothing.
// The received data is split into lines. An incomplete line remains in the buffer until the next read. If it is longer
// than 1 MiB, the connection fails.
#ifndef HEADER_Connection_hpp
#define HEADER_Connection_hpp

#include <cstdint>
#include <curl/curl.h>
#include <string>
#include <vector>

class Connection {
public:
	struct Options {
		std::string host; // A name or an address, [IPv6] in brackets
		uint16_t port{0};
		bool tls{false}, verify{true};
		std::string pin; // sha256//<base64>. TLS trusts only this public key
		std::string proxy;
		long connectTimeoutMs{10000};
	};
	enum class Status {Open, Closed, Failed};
private:
	Options _options;
	CURL *_curl{nullptr};
	std::string _received, _error;
	bool _open{false};
	void _setOptions(CURL*, bool probe) const;
public:
	explicit Connection(const Options &options) : _options(options) {}
	~Connection() {close();}
	Connection(const Connection&) = delete;
	Connection& operator=(const Connection&) = delete;
	bool open(); // Connects, with the handshake for TLS. Blocks for connectTimeoutMs at most
	void close();
	bool send(const std::string &line); // Adds the line end. False if the connection failed
	Status receive(std::vector<std::string> &lines); // Appends the complete lines that arrived
	const std::string& error() const {return _error;}
	std::string address() const; // The IP address of the server
	// Returns the public key of the server as a pin (sha256//<base64>), after a failed check of the certificate. It
	// uses a second handshake that sends no data. Returns an empty text if it finds no key.
	std::string probePin() const;
	static bool certificateError(CURLcode);
};

#endif
