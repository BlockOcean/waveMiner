// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

// The web server of the API. It uses HTTP/1.1 over IPv4, runs on its own thread, and accepts one request per
// connection. It answers only this PC and the specified networks, and closes the connections from all other addresses.
// Every request needs the password (HTTP Basic authentication, with any username). The size of a request, the number of
// connections and the time of each step have limits. A slow or blocked client therefore affects only itself.
#ifndef HEADER_HTTPServer_hpp
#define HEADER_HTTPServer_hpp

#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <future>
#include <string>
#include <thread>
#include <vector>

class HTTPServer {
public:
	struct Request {
		std::string client, method, path, query, body; // "192.168.1.7", "POST", "/pause", "gpu=1"
	};
	struct Response {
		int status{200};
		std::string body, type{"text/plain; charset=utf-8"};
	};
	using Handler = std::function<std::future<Response>(const Request&)>; // Called on the thread of the server
	struct Network {
		uint32_t address, mask;
	};
	static constexpr size_t maxConnections{16}, maxRequest{8192}; // maxRequest is in bytes, with the headers
	static constexpr std::chrono::seconds transferTime{5}, answerTime{10}; // For each transfer, and for the handler
	static constexpr std::chrono::seconds refusalTime{1}; // Between the answers to incorrect passwords of all clients

	// Listens immediately. If the port is 0, it uses any free port. Throws std::runtime_error with the reason if it
	// cannot start.
	HTTPServer(uint16_t port, const std::string &password, const std::string &networks, const Handler&);
	~HTTPServer();
	HTTPServer(const HTTPServer&) = delete;
	HTTPServer& operator=(const HTTPServer&) = delete;
	uint16_t port() const {return _port;}
	// Reads a list such as "192.168.1.0/24, 10.0.0.5". The first network in the result is always 127.0.0.0/8, which is
	// this PC. Throws std::runtime_error if an item is invalid.
	static std::vector<Network> networks(const std::string&);
	static bool allowed(const std::vector<Network>&, uint32_t address);
private:
	struct Connection;
	const std::string _password;
	const std::vector<Network> _networks;
	const Handler _handler;
	uint16_t _port;
	std::atomic<bool> _stop{false};
	std::chrono::steady_clock::time_point _refusal; // The time of the answer to the last incorrect password
	std::thread _thread;
	void _serve(uintptr_t listener);
	bool _advance(Connection&, short events); // False if the connection must close
	bool _receive(Connection&);
	std::future<Response> _answer(Connection&, const std::string &head, const std::string &body);
};

#endif
