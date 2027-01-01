// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

#include "Connection.hpp"
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <thread>

using namespace std::string_literals;

constexpr size_t maxLine(1U << 20U);

// On Linux, a curl that does not use the TLS library of the system does not always know the location of the trusted
// certificates.
static std::string caBundle(CURL *curl) {
#ifdef _WIN32
	(void) curl;
	return "";
#else
	if (const char *test = std::getenv("WAVEMINER_TEST_CA_FILE")) return test; // For the certificates of the tests
	char *known(nullptr);
	if (curl_easy_getinfo(curl, CURLINFO_CAINFO, &known) == CURLE_OK && known != nullptr && std::filesystem::exists(known)) return "";
	for (const char *path : {"/etc/ssl/certs/ca-certificates.crt", "/etc/pki/tls/certs/ca-bundle.crt", "/etc/ssl/ca-bundle.pem", "/etc/ssl/cert.pem"}) {
		if (std::filesystem::exists(path)) return path;
	}
	return "";
#endif
}

void Connection::_setOptions(CURL *curl, const bool probe) const {
	const std::string url((_options.tls ? "https://"s : "http://"s) + _options.host + ":"s + std::to_string(_options.port) + "/"s);
	curl_easy_setopt(curl, CURLOPT_URL, url.c_str());
	curl_easy_setopt(curl, CURLOPT_CONNECT_ONLY, 1L);
	curl_easy_setopt(curl, CURLOPT_CONNECTTIMEOUT_MS, _options.connectTimeoutMs);
	curl_easy_setopt(curl, CURLOPT_NOSIGNAL, 1L);
	curl_easy_setopt(curl, CURLOPT_TCP_KEEPALIVE, 1L);
	curl_easy_setopt(curl, CURLOPT_TCP_KEEPIDLE, 60L);
	curl_easy_setopt(curl, CURLOPT_TCP_KEEPINTVL, 30L);
	if (!_options.proxy.empty()) curl_easy_setopt(curl, CURLOPT_PROXY, _options.proxy.c_str());
	if (!_options.tls) return;
	// curl must not store the TLS session. With CONNECT_ONLY, curl has no place for a session while it receives. On
	// Windows, the connection would end as soon as a TLS 1.3 server sends its session ticket.
	curl_easy_setopt(curl, CURLOPT_SSL_SESSIONID_CACHE, 0L);
	const bool chain(_options.verify && _options.pin.empty() && !probe); // A pinned key replaces the certificate authorities
	curl_easy_setopt(curl, CURLOPT_SSL_VERIFYPEER, chain ? 1L : 0L);
	curl_easy_setopt(curl, CURLOPT_SSL_VERIFYHOST, chain ? 2L : 0L);
	if (probe) // With a pin that matches no key, curl reports the key of the server and stops before it sends data
		curl_easy_setopt(curl, CURLOPT_PINNEDPUBLICKEY, "sha256//AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=");
	else if (!_options.pin.empty())
		curl_easy_setopt(curl, CURLOPT_PINNEDPUBLICKEY, _options.pin.c_str());
	if (chain) {
		const std::string bundle(caBundle(curl));
		if (!bundle.empty()) curl_easy_setopt(curl, CURLOPT_CAINFO, bundle.c_str());
	}
#ifdef _WIN32
	// Schannel must not fail when the revocation lists are not available.
	curl_easy_setopt(curl, CURLOPT_SSL_OPTIONS, static_cast<long>(CURLSSLOPT_REVOKE_BEST_EFFORT));
#endif
}

bool Connection::open() {
	close();
	_error.clear();
	_curl = curl_easy_init();
	if (_curl == nullptr) {
		_error = "curl did not start"s;
		return false;
	}
	_setOptions(_curl, false);
	char errorBuffer[CURL_ERROR_SIZE] = {0};
	curl_easy_setopt(_curl, CURLOPT_ERRORBUFFER, errorBuffer);
	const CURLcode code(curl_easy_perform(_curl));
	curl_easy_setopt(_curl, CURLOPT_ERRORBUFFER, nullptr);
	if (code != CURLE_OK) {
		_error.clear();
		// The error must be one line, but the text of mbedTLS contains line ends.
		for (const char *c(errorBuffer[0] != '\0' ? errorBuffer : curl_easy_strerror(code)) ; *c != '\0' ; c++) {
			const char letter(*c == '\r' || *c == '\n' || *c == '\t' ? ' ' : *c);
			if (letter != ' ' || (!_error.empty() && _error.back() != ' ')) _error += letter;
		}
		while (!_error.empty() && _error.back() == ' ') _error.pop_back();
		if (certificateError(code)) _error = "certificate refused: "s + _error;
		curl_easy_cleanup(_curl);
		_curl = nullptr;
		return false;
	}
	_open = true;
	return true;
}

void Connection::close() {
	if (_curl != nullptr) curl_easy_cleanup(_curl);
	_curl = nullptr;
	_open = false;
	_received.clear();
}

bool Connection::send(const std::string &line) {
	if (!_open) return false;
	const std::string data(line + "\n"s);
	size_t sent(0);
	const auto start(std::chrono::steady_clock::now());
	while (sent < data.size()) {
		size_t now(0);
		const CURLcode code(curl_easy_send(_curl, data.data() + sent, data.size() - sent, &now));
		sent += now;
		if (code == CURLE_AGAIN) {
			if (std::chrono::steady_clock::now() - start > std::chrono::seconds(10)) {
				_error = "The miner could not send data for 10 s"s;
				return false;
			}
			std::this_thread::sleep_for(std::chrono::milliseconds(5));
		}
		else if (code != CURLE_OK) {
			_error = "The miner could not send data: "s + curl_easy_strerror(code);
			return false;
		}
	}
	return true;
}

Connection::Status Connection::receive(std::vector<std::string> &lines) {
	if (!_open) return Status::Closed;
	char buffer[65536];
	while (true) {
		size_t received(0);
		const CURLcode code(curl_easy_recv(_curl, buffer, sizeof(buffer), &received));
		if (code == CURLE_AGAIN) break;
		if (code != CURLE_OK) {
			_error = "The miner could not receive data: "s + curl_easy_strerror(code);
			return Status::Failed;
		}
		if (received == 0) {
			_error = "The server closed the connection"s;
			return Status::Closed;
		}
		_received.append(buffer, received);
	}
	size_t start(0);
	for (size_t end ; (end = _received.find('\n', start)) != std::string::npos ; start = end + 1) {
		std::string line(_received, start, end - start);
		if (!line.empty() && line.back() == '\r') line.pop_back();
		if (!line.empty()) lines.push_back(line);
	}
	_received.erase(0, start);
	if (_received.size() > maxLine) {
		_error = "The server sent a line that is longer than 1 MiB"s;
		return Status::Failed;
	}
	return Status::Open;
}

std::string Connection::address() const {
	char *ip(nullptr);
	if (_curl == nullptr || curl_easy_getinfo(_curl, CURLINFO_PRIMARY_IP, &ip) != CURLE_OK || ip == nullptr) return ""s;
	return ip;
}

static int debugText(CURL*, curl_infotype type, char *data, size_t size, void *text) {
	if (type == CURLINFO_TEXT) static_cast<std::string*>(text)->append(data, size);
	return 0;
}

std::string Connection::probePin() const {
	CURL *curl(curl_easy_init());
	if (curl == nullptr) return ""s;
	std::string text;
	_setOptions(curl, true);
	curl_easy_setopt(curl, CURLOPT_VERBOSE, 1L);
	curl_easy_setopt(curl, CURLOPT_DEBUGFUNCTION, debugText);
	curl_easy_setopt(curl, CURLOPT_DEBUGDATA, &text);
	curl_easy_perform(curl);
	curl_easy_cleanup(curl);
	const std::string marker("public key hash: "s);
	const size_t found(text.find(marker));
	if (found == std::string::npos) return ""s;
	const size_t start(found + marker.size()), end(text.find_first_of("\r\n ", start));
	return text.substr(start, end == std::string::npos ? std::string::npos : end - start);
}

bool Connection::certificateError(const CURLcode code) {
	return code == CURLE_PEER_FAILED_VERIFICATION || code == CURLE_SSL_CACERT_BADFILE || code == CURLE_SSL_PINNEDPUBKEYNOTMATCH || code == CURLE_SSL_ISSUER_ERROR;
}
