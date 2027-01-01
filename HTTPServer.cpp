// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

#include "HTTPServer.hpp"
#include <algorithm>
#include <cctype>
#include <list>
#include <sstream>
#include <stdexcept>
#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <cerrno>
#include <fcntl.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

using namespace std::chrono_literals;
using namespace std::string_literals;
using Clock = std::chrono::steady_clock;

#ifdef _WIN32
using Socket = SOCKET;
constexpr int sendFlags(0), hangUp(SD_SEND), portOption(SO_EXCLUSIVEADDRUSE); // No other program can share the port
static void closeSocket(const Socket socket) {closesocket(socket);}
static bool wouldBlock() {return WSAGetLastError() == WSAEWOULDBLOCK;}
static int poll(std::vector<pollfd> &sockets, const int ms) {return WSAPoll(sockets.data(), static_cast<ULONG>(sockets.size()), ms);}
static bool setNonBlocking(const Socket socket) {
	u_long on(1);
	return ioctlsocket(socket, FIONBIO, &on) == 0;
}
#else
using Socket = int;
constexpr Socket INVALID_SOCKET(-1);
constexpr int sendFlags(MSG_NOSIGNAL), hangUp(SHUT_WR), portOption(SO_REUSEADDR); // Permits an immediate restart
static void closeSocket(const Socket socket) {close(socket);}
static bool wouldBlock() {return errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR;}
static int poll(std::vector<pollfd> &sockets, const int ms) {return poll(sockets.data(), sockets.size(), ms);}
static bool setNonBlocking(const Socket socket) {return fcntl(socket, F_SETFL, fcntl(socket, F_GETFL, 0) | O_NONBLOCK) == 0;}
#endif

static std::future<HTTPServer::Response> answer(const int status, const std::string &body) {
	std::promise<HTTPServer::Response> response;
	response.set_value({status, body});
	return response.get_future();
}

static std::string fromBase64(const std::string &text) {
	static const std::string digits("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/");
	std::string bytes;
	uint32_t bits(0);
	int count(0);
	for (const char c : text) {
		const size_t digit(digits.find(c));
		if (digit == std::string::npos) break; // The padding, or an invalid character
		bits = bits << 6 | static_cast<uint32_t>(digit);
		count += 6;
		if (count >= 8) {
			count -= 8;
			bytes += static_cast<char>(bits >> count);
		}
	}
	return bytes;
}

// Compares two passwords. The duration does not depend on the number of correct characters, so that an attacker cannot
// determine the password one character at a time.
static bool same(const std::string &a, const std::string &b) {
	if (a.size() != b.size()) return false;
	int difference(0);
	for (size_t i(0) ; i < a.size() ; i++) difference |= a[i] ^ b[i];
	return difference == 0;
}

// Returns the value of a header, or an empty text if the header does not exist. `name` must be in lowercase.
static std::string header(const std::string &head, const std::string &name) {
	std::string lower(head);
	std::transform(lower.begin(), lower.end(), lower.begin(), [](const unsigned char c) {return std::tolower(c);});
	const size_t found(lower.find("\r\n"s + name + ":"s));
	if (found == std::string::npos) return ""s;
	const size_t start(head.find_first_not_of(" \t", found + name.size() + 3)), end(head.find("\r\n", found + 2));
	return start < end ? head.substr(start, end - start) : ""s;
}

struct HTTPServer::Connection {
	enum class State {Receiving, Answering, Sending, Closing} state{State::Receiving}; // Closing waits for the client
	const Socket socket;
	const std::string client; // Its address
	std::string data; // The data received, then the data to send
	std::future<Response> response;
	Clock::time_point answerFrom, deadline{Clock::now() + transferTime}; // deadline is for the current state
	Connection(const Socket s, const std::string &address) : socket(s), client(address) {}
	~Connection() {closeSocket(socket);}
	Connection(const Connection&) = delete;
	Connection& operator=(const Connection&) = delete;
	void to(const State next, const Clock::duration time) {
		state = next;
		deadline = Clock::now() + time;
	}
};

std::vector<HTTPServer::Network> HTTPServer::networks(const std::string &text) {
	std::vector<Network> networks{{0x7F000000U, 0xFF000000U}};
	std::string list(text), item;
	std::replace(list.begin(), list.end(), ',', ' ');
	std::istringstream items(list);
	while (items >> item) {
		const size_t slash(item.find('/'));
		const std::string bits(slash == std::string::npos ? "32"s : item.substr(slash + 1));
		in_addr address;
		if (inet_pton(AF_INET, item.substr(0, slash).c_str(), &address) != 1 || bits.empty() || bits.size() > 2
		    || !std::all_of(bits.begin(), bits.end(), [](const unsigned char c) {return std::isdigit(c);}) || std::stoi(bits) > 32)
			throw std::runtime_error("'"s + item + "' in APINetworks is invalid. Specify a network as 192.168.1.0/24, or an address as 192.168.1.5."s);
		const uint32_t mask(bits == "0" || bits == "00" ? 0U : ~0U << (32 - std::stoi(bits)));
		networks.push_back({ntohl(address.s_addr) & mask, mask});
	}
	return networks;
}

bool HTTPServer::allowed(const std::vector<Network> &networks, const uint32_t address) {
	return std::any_of(networks.begin(), networks.end(), [address](const Network &network) {return (address & network.mask) == network.address;});
}

HTTPServer::HTTPServer(const uint16_t port, const std::string &password, const std::string &networks, const Handler &handler) :
	_password(password), _networks(HTTPServer::networks(networks)), _handler(handler) {
	if (_password.empty()) throw std::runtime_error("no password is set. To enable the API, set APIPassword."s);
#ifdef _WIN32
	WSADATA data;
	if (WSAStartup(MAKEWORD(2, 2), &data) != 0) throw std::runtime_error("Windows did not start its network functions (WSAStartup)."s);
#endif
	const Socket listener(socket(AF_INET, SOCK_STREAM, 0));
	sockaddr_in address{};
	address.sin_family = AF_INET;
	address.sin_port = htons(port);
	// If the settings specify no networks, only this PC can connect to the port.
	address.sin_addr.s_addr = htonl(_networks.size() > 1 ? INADDR_ANY : INADDR_LOOPBACK);
	socklen_t size(sizeof(address));
	const int on(1);
	setsockopt(listener, SOL_SOCKET, portOption, reinterpret_cast<const char*>(&on), sizeof(on));
	if (listener == INVALID_SOCKET || !setNonBlocking(listener) || bind(listener, reinterpret_cast<sockaddr*>(&address), sizeof(address)) != 0
	    || listen(listener, SOMAXCONN) != 0 || getsockname(listener, reinterpret_cast<sockaddr*>(&address), &size) != 0) {
		if (listener != INVALID_SOCKET) closeSocket(listener);
		throw std::runtime_error("port "s + std::to_string(port) + " is not available. Another program possibly uses it. Specify a different port in APIPort."s);
	}
	_port = ntohs(address.sin_port);
	_thread = std::thread(&HTTPServer::_serve, this, static_cast<uintptr_t>(listener));
}

HTTPServer::~HTTPServer() {
	_stop = true;
	_thread.join();
}

void HTTPServer::_serve(const uintptr_t listening) {
	const Socket listener(static_cast<Socket>(listening));
	std::list<Connection> connections;
	while (!_stop) {
		std::vector<pollfd> sockets{{listener, POLLIN, 0}};
		for (const auto &c : connections)
			sockets.push_back({c.socket, static_cast<short>(c.state == Connection::State::Answering ? 0 : c.state == Connection::State::Sending ? POLLOUT : POLLIN), 0});
		if (poll(sockets, 100) < 0) std::this_thread::sleep_for(100ms);
		auto socket(sockets.begin());
		const bool incoming(socket->revents != 0);
		for (auto c(connections.begin()) ; c != connections.end() ;)
			c = _advance(*c, (++socket)->revents) ? std::next(c) : connections.erase(c);
		if (!incoming) continue;
		sockaddr_in address{};
		socklen_t size(sizeof(address));
		const Socket client(accept(listener, reinterpret_cast<sockaddr*>(&address), &size));
		if (client == INVALID_SOCKET) {
			std::this_thread::sleep_for(100ms);
			continue;
		}
		char text[INET_ADDRSTRLEN]{};
		inet_ntop(AF_INET, &address.sin_addr, text, sizeof(text));
		connections.emplace_back(client, text);
		if (connections.size() > maxConnections || !allowed(_networks, ntohl(address.sin_addr.s_addr)) || !setNonBlocking(client))
			connections.pop_back();
	}
	connections.clear();
	closeSocket(listener);
}

bool HTTPServer::_advance(Connection &c, const short events) {
	using State = Connection::State;
	if (c.state == State::Answering) {
		if (events != 0) return false; // The client closed the connection
		if (Clock::now() < c.answerFrom) return true;
		const bool answered(c.response.wait_for(0s) == std::future_status::ready);
		if (!answered && Clock::now() < c.deadline) return true;
		const Response response(answered ? c.response.get() : Response{202, "The miner is busy. It will execute this command as soon as possible.\n"s});
		c.data = "HTTP/1.1 "s + std::to_string(response.status) + (response.status < 300 ? " OK"s : " Error"s) + "\r\nContent-Type: "s + response.type
			+ "\r\nContent-Length: "s + std::to_string(response.body.size()) + "\r\nCache-Control: no-store\r\nConnection: close\r\n"s
			+ (response.status == 401 ? "WWW-Authenticate: Basic realm=\"waveMiner\"\r\n"s : ""s) + "\r\n"s + response.body;
		c.to(State::Sending, transferTime);
		return true;
	}
	if (Clock::now() >= c.deadline) return false;
	if (events == 0) return true;
	// Most answers are available immediately, so the next step follows without a wait.
	if (c.state != State::Sending) return _receive(c) && (c.state != State::Answering || _advance(c, 0));
	const auto sent(send(c.socket, c.data.data(), static_cast<int>(c.data.size()), sendFlags));
	if (sent < 0) return wouldBlock();
	c.data.erase(0, sent);
	if (c.data.empty()) { // The client must close first, because a close with unread data would truncate the answer
		shutdown(c.socket, hangUp);
		c.to(State::Closing, 1s);
	}
	return true;
}

bool HTTPServer::_receive(Connection &c) {
	char data[4096];
	const auto received(recv(c.socket, data, sizeof(data), 0));
	if (received <= 0) return received < 0 && wouldBlock();
	if (c.state == Connection::State::Closing) return true; // The server ignores this data
	c.data.append(data, received);
	const size_t end(c.data.find("\r\n\r\n"));
	const std::string head(end == std::string::npos ? ""s : c.data.substr(0, end + 2)), length("0"s + header(head, "content-length"));
	if (length.size() > 9 || !std::all_of(length.begin(), length.end(), [](const unsigned char digit) {return std::isdigit(digit);}))
		c.response = answer(400, "The request is invalid\n"s);
	else {
		const size_t size(end == std::string::npos ? c.data.size() + 1 : end + 4 + std::stoul(length));
		if (size > maxRequest)
			c.response = answer(413, "The request is too large\n"s);
		else if (c.data.size() < size)
			return true; // The request is incomplete
		else
			c.response = _answer(c, head, c.data.substr(end + 4, size - end - 4));
	}
	c.to(Connection::State::Answering, answerTime);
	return true;
}

std::future<HTTPServer::Response> HTTPServer::_answer(Connection &c, const std::string &head, const std::string &body) {
	Request request;
	request.client = c.client;
	std::string target, version;
	std::istringstream(head) >> request.method >> target >> version;
	if (target.empty() || target[0] != '/' || version.rfind("HTTP/1.", 0) != 0) return answer(400, "The request is invalid\n"s);
	const std::string login(header(head, "authorization")), scheme("Basic "), decoded(login.rfind(scheme, 0) == 0 ? fromBase64(login.substr(scheme.size())) : ""s);
	const size_t colon(decoded.find(':'));
	if (colon == std::string::npos || !same(decoded.substr(colon + 1), _password)) {
		const auto now(Clock::now());
		if (!login.empty()) c.answerFrom = _refusal = std::min<Clock::time_point>(std::max(_refusal, now) + refusalTime, now + maxConnections*refusalTime);
		return answer(401, "The password is missing or incorrect. Use the APIPassword of the miner with any user name.\n"s);
	}
	// A browser that knows the password also sends it with a request from a page of another website. The server
	// therefore refuses all requests from web pages.
	if (!header(head, "origin").empty()) return answer(403, "Web pages cannot use this API\n"s);
	const size_t question(target.find('?'));
	request.path = target.substr(0, question);
	if (question != std::string::npos) request.query = target.substr(question + 1);
	request.body = body;
	return _handler(request);
}
