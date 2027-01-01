// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

// Tests the API (API.hpp, HTTPServer.hpp) over real connections. The test uses each page and each command, and verifies
// which clients have access. It also sends requests that are invalid, too large or slow, and does not read some
// answers. It opens more connections than the API accepts, and verifies that no answer contains a secret.
#include "API.hpp"
#include "Pools.hpp"
#include <arpa/inet.h>
#include <cstdio>
#include <ifaddrs.h>
#include <set>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

using namespace std::chrono_literals;
using Clock = std::chrono::steady_clock;
using Json = nlohmann::ordered_json;

static void require(bool value, const std::string &message) {
	if (!value) throw std::runtime_error(message);
}
static double since(const Clock::time_point start) {return std::chrono::duration<double>(Clock::now() - start).count();}

struct Connection_ { // The client side of a connection to the API
	int socket;
	explicit Connection_(const uint16_t port, const uint32_t address = INADDR_LOOPBACK) : socket(::socket(AF_INET, SOCK_STREAM, 0)) {
		sockaddr_in to{};
		to.sin_family = AF_INET;
		to.sin_port = htons(port);
		to.sin_addr.s_addr = htonl(address);
		const timeval limit{20, 0};
		setsockopt(socket, SOL_SOCKET, SO_RCVTIMEO, &limit, sizeof(limit));
		require(connect(socket, reinterpret_cast<sockaddr*>(&to), sizeof(to)) == 0, "connected to the API");
	}
	~Connection_() {close(socket);}
	Connection_(const Connection_&) = delete;
	Connection_& operator=(const Connection_&) = delete;
	void send(const std::string &text) {::send(socket, text.data(), text.size(), MSG_NOSIGNAL);}
	std::string read() { // Reads until the API closes the connection
		std::string text;
		char data[4096];
		for (ssize_t n ; (n = recv(socket, data, sizeof(data), 0)) > 0 ;) text.append(data, n);
		return text;
	}
};

static const std::string login("Authorization: Basic YW55Om9wZW4gc2VzYW1l\r\n"); // The login any:open sesame
static std::string request(const std::string &what, const std::string &headers = login, const std::string &body = "") {
	return what + " HTTP/1.1\r\nHost: miner\r\n" + headers + (body.empty() ? "" : "Content-Length: " + std::to_string(body.size()) + "\r\n") + "\r\n" + body;
}
static std::string everyAnswer; // All answers, which the test searches for secrets at the end
// Sends a request, and returns the status and the body of the answer. The status is 0 if the API closes the connection
// without an answer.
static std::pair<int, std::string> ask(const uint16_t port, const std::string &text) {
	Connection_ client(port);
	client.send(text);
	const std::string answer(client.read());
	everyAnswer += answer;
	if (answer.empty()) return {0, ""};
	const size_t end(answer.find("\r\n\r\n"));
	require(answer.rfind("HTTP/1.1 ", 0) == 0 && end != std::string::npos, "an HTTP answer: " + answer.substr(0, 80));
	require(answer.find("Content-Length: " + std::to_string(answer.size() - end - 4) + "\r\n") != std::string::npos, "the answer's length");
	return {std::stoi(answer.substr(9, 3)), answer.substr(end + 4)};
}
static void expect(const uint16_t port, const std::string &text, const int status, const std::string &part = "") {
	const auto [got, body](ask(port, text));
	require(got == status && body.find(part) != std::string::npos, "'" + text.substr(0, 60) + "': " + std::to_string(got) + " " + body + ", expected " + std::to_string(status) + " " + part);
}

static void networks() {
	const auto address([](const std::string &text) {in_addr a; inet_pton(AF_INET, text.c_str(), &a); return ntohl(a.s_addr);});
	const auto in([&](const std::string &list, const std::string &who) {return HTTPServer::allowed(HTTPServer::networks(list), address(who));});
	require(in("", "127.0.0.1") && in("", "127.1.2.3") && !in("", "192.168.1.5"), "without networks, this PC only");
	const std::string two("192.168.1.0/24, 10.20.0.0/16 172.16.5.9");
	for (const std::string who : {"127.0.0.1", "192.168.1.0", "192.168.1.255", "10.20.255.1", "172.16.5.9"}) require(in(two, who), who + " is allowed");
	for (const std::string who : {"192.168.0.255", "192.168.2.0", "10.21.0.0", "172.16.5.8", "172.16.5.10", "8.8.8.8", "0.0.0.0"}) require(!in(two, who), who + " is not allowed");
	require(in("192.168.1.77/24", "192.168.1.3") && in("0.0.0.0/0", "8.8.8.8") && in("10.0.0.0/8,", "10.1.2.3") && in("8.8.8.8/31", "8.8.8.9"), "a network by one of its addresses, everyone, and /31");
	for (const std::string bad : {"192.168.1.0/33", "192.168.1.0/", "192.168.1.0/-1", "192.168.1.0/2x", "192.168.1/24", "/24", "home", "::1", "fe80::/10", "192.168.1.0/24;10.0.0.0/8", "192.168.1.0/024"}) {
		bool refused(false);
		try {HTTPServer::networks(bad);}
		catch (const std::exception &e) {refused = true;}
		require(refused, "APINetworks = " + bad + " is refused");
	}
}

struct Miner { // The API of a miner in Pool mode with two GPUs. The thread of the test is its main loop
	Options options;
	std::shared_ptr<Pools> pools;
	GPUs gpus; // Empty, thus without sensors
	std::unique_ptr<API> api;
	Display::State state;
	Miner() {
		options.mode = "Pool";
		options.apiPassword = "open sesame";
		options.payoutAddress = "secretpayout";
		options.servers = {Server(), Server()};
		for (auto &server : options.servers) {
			server.port = 1; // Nothing listens on this port
			server.username = "secretuser";
			server.password = "secretpassword";
			server.cookie = "secretcookie";
		}
		pools = std::make_shared<Pools>(options);
		api = std::make_unique<API>(options, pools, gpus);
		state.version = "waveMiner 1234";
		state.mode = "Pool";
		state.status = "MINING";
		state.uptime = 100.;
		state.height = 2700000;
		state.difficulty = 1181.6;
		state.candidatesPerSecond = 250000.;
		state.blocksPerDay = std::nan("");
		state.members = {"n", "n+2"};
		state.memberR = {19.5, std::nullopt};
		state.gpus.resize(2);
		state.gpus[0].name = "RX \"5700\" \\ XT";
		state.gpus[0].candidatesPerSecond = 125000.;
		state.gpus[0].r = 19.6;
		state.gpus[1].number = 3;
		state.gpus[1].name = "bad \xff text";
		state.gpus[1].candidatesPerSecond = 125000.;
		state.gpus[1].stopped = "data errors";
		api->show(state, {{"GPUPowerLimit", "-10, 0"}});
	}
	uint16_t port() const {return api->port();}
};

static void pages() {
	Miner miner;
	Core::Result late{}; // No pool sent its job, thus it is a stale share
	late.threadId = 3;
	miner.pools->handleResult(late);
	miner.pools->step(false);
	const auto [status, text](ask(miner.port(), request("GET /stats")));
	double fastest(1.); // The shortest of 10 times, because the PC can be busy
	for (int i(0) ; i < 10 ; i++) {
		const auto start(Clock::now());
		expect(miner.port(), request("GET /stats"), 200);
		fastest = std::min(fastest, since(start));
	}
	require(fastest < .05, "an answer at once");
	const Json stats(Json::parse(text));
	require(status == 200 && stats["miner"] == "waveMiner 1234" && stats["status"] == "mining" && stats["mining"] == true && stats["height"] == 2700000 && stats["uptime_seconds"] >= 100., "the miner's stats");
	require(stats["connected_seconds"].is_null() && stats["blocks_per_day"].is_null() && stats["shares"]["stale"] == 1 && stats["dev_fee"]["percent"] == 5., "unknown values, shares and the dev fee");
	require(stats["servers"].size() == 2 && stats["servers"][0]["status"] == "connecting" && stats["servers"][1]["status"] == "standby" && stats["servers"][1]["server"] == "127.0.0.1:1", "the pools: " + stats["servers"].dump());
	require(stats["gpus"].size() == 2 && stats["gpus"][0]["mining"] == true && stats["gpus"][0]["candidates_per_second"] == 125000. && stats["gpus"][0]["power_watts"].is_null(), "GPU 0");
	require(stats["gpus"][1]["gpu"] == 3 && stats["gpus"][1]["stopped"] == "data errors" && stats["gpus"][1]["candidates_per_second"] == 0 && stats["gpus"][1]["shares"]["stale"] == 1, "GPU 3, stopped");

	const auto [metricsStatus, metrics](ask(miner.port(), request("GET /metrics")));
	std::set<std::string> series, finished;
	std::string line, current;
	// Each series must occur only once, and the lines of a metric must follow each other.
	for (std::istringstream lines(metrics) ; std::getline(lines, line) ;) {
		const std::string name(line.substr(0, line.find_first_of("{ "))), value(line.substr(line.rfind(' ') + 1));
		size_t read(0);
		std::stod(value, &read);
		require(read == value.size() && name.rfind("waveminer_", 0) == 0 && name.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789_") == std::string::npos, "a metric: " + line);
		require(series.insert(line.substr(0, line.rfind(' '))).second, "once: " + line);
		if (name != current) require(finished.insert(name).second, "together: " + line);
		current = name;
	}
	for (const std::string wanted : {"waveminer_info{miner=\"waveMiner 1234\",mode=\"Pool\"} 1", "waveminer_mining 1", "waveminer_shares_stale 1", "waveminer_member_r{member=\"n\"} 19.5",
	                                 "waveminer_gpu_candidates_per_second{gpu=\"0\",name=\"RX \\\"5700\\\" \\\\ XT\"} 125000.0",
	                                 "waveminer_gpu_r{gpu=\"0\",name=\"RX \\\"5700\\\" \\\\ XT\"} 19.6", "waveminer_server_up{priority=\"2\",server=\"127.0.0.1:1\"} 0"})
		require(metricsStatus == 200 && metrics.find(wanted + "\n") != std::string::npos, "metric " + wanted + " in\n" + metrics);
	require(metrics.find("waveminer_blocks_per_day") == std::string::npos && metrics.find("null") == std::string::npos, "unknown values left out");

	require(stats["gpus"][0]["r"] == 19.6 && stats["gpus"][1]["r"].is_null() && metrics.find("waveminer_gpu_r{gpu=\"3\"") == std::string::npos, "each GPU's r, once known");

	miner.state.status = "CONNECTING";
	miner.api->show(miner.state, {});
	const Json idle(Json::parse(ask(miner.port(), request("GET /stats")).second));
	require(idle["mining"] == false && idle["candidates_per_second"] == 0 && idle["gpus"][0]["mining"] == false && idle["gpus"][0]["candidates_per_second"] == 0, "no speed while not mining");
}

static void commands() {
	using Action = API::Command::Action;
	Miner miner;
	std::vector<API::Command> done;
	std::atomic<bool> stop(false), busy(false);
	std::atomic<size_t> count(0); // The size of `done`. The test uses it to wait for the late command
	std::thread loop([&]() {
		while (!stop) {
			if (!busy) miner.api->run([&](const API::Command &command) {
				if (command.gpu && *command.gpu > 3) throw std::runtime_error("No GPU " + std::to_string(*command.gpu));
				done.push_back(command);
				count = done.size();
				return "Done"s;
			});
			std::this_thread::sleep_for(5ms);
		}
	});
	const uint16_t port(miner.port());
	try {
		expect(port, request("POST /pause"), 200, "Done");
		require(done.size() == 1 && done[0].action == Action::Pause && !done[0].gpu, "pause everything");
		expect(port, request("POST /pause?gpu=3"), 200, "Done");
		require(done.size() == 2 && done[1].gpu == uint16_t(3) && done[1].text == "/pause?gpu=3 from 127.0.0.1", "pause GPU 3, and from where: " + done[1].text);
		expect(port, request("POST /resume?gpu=0"), 200, "Done");
		require(done.size() == 3 && done[2].action == Action::Resume && done[2].gpu == uint16_t(0), "resume GPU 0");
		expect(port, request("POST /restart"), 200, "Done");
		require(done.size() == 4 && done[3].action == Action::Restart, "restart");
		expect(port, request("POST /settings", login, "GPUPowerLimit = -10, 0\r\n# a comment\n\nPrimeTableLimit=4294967296\nOpenCLSieveDeepPrimeLimit = Auto"), 200, "Done");
		require(done.size() == 5 && done[4].action == Action::Change && done[4].settings == std::map<std::string, std::string>{{"GPUPowerLimit", "-10, 0"}, {"PrimeTableLimit", "4294967296"}, {"OpenCLBigPrimeStart", "Auto"}}, "change settings");
		expect(port, request("POST /pause?gpu=7"), 400, "No GPU 7");
		for (const std::string bad : {"gpu", "gpu=", "gpu=x", "gpu=-1", "gpu=99999", "card=1", "gpu=1&gpu=2"}) expect(port, request("POST /pause?" + bad), 400, "does not understand");
		for (const std::string key : {"Host", "Username", "Password", "PayoutAddress", "DevFee", "TuplesFile", "APIPassword", "APINetworks", "Nonsense"})
			expect(port, request("POST /settings", login, key + " = 1"), 400, "You cannot change");
		expect(port, request("POST /settings", login, "GPUFan = 50\nHost = evil.example"), 400, "You cannot change 'Host'");
		expect(port, request("POST /settings"), 400, "The request contains no setting");
		expect(port, request("POST /settings", login, "GPUFan"), 400, "is not a setting");
		expect(port, request("POST /settings", login, "GPUFan ="), 400, "is not a setting");
		expect(port, request("POST /settings", login, "GPUFan = 5\x1b[2J0"), 400, "is not a setting");
		require(done.size() == 5, "nothing done for refused commands");
		const std::string settings(ask(port, request("GET /settings")).second);
		require(settings.find("GPUPowerLimit = -10, 0\n") != std::string::npos && settings.find("PrimeTableLimit = Auto\n") != std::string::npos, "the settings: " + settings);
		// During a long start, the main loop executes no commands. The API must answer in time, and the miner must
		// execute the command later.
		busy = true;
		const auto start(Clock::now());
		expect(port, request("POST /pause"), 202, "as soon as possible");
		require(since(start) > 9. && since(start) < 13., "after answerTime");
		busy = false;
		for (int i(0) ; i < 200 && count < 6 ; i++) std::this_thread::sleep_for(10ms);
		require(count == 6, "a late command is still done");
	}
	catch (...) {
		stop = true;
		loop.join();
		throw;
	}
	stop = true;
	loop.join();
}

static void access() {
	Miner miner;
	const uint16_t port(miner.port());
	for (const std::string page : {"GET /stats", "GET /metrics", "GET /settings", "POST /pause", "POST /restart", "GET /"}) expect(port, request(page, ""), 401, "password");
	Connection_ browser(port);
	browser.send(request("GET /stats", ""));
	require(browser.read().find("\r\nWWW-Authenticate: Basic ") != std::string::npos, "a browser asks for the password");
	for (const std::string wrong : {"Authorization: Basic YW55Ondyb25n\r\n", "Authorization: Basic YW55\r\n", "Authorization: Basic YW55Og==\r\n", "Authorization: Basic %%%\r\n", "Authorization: Bearer open sesame\r\n"}) {
		const auto start(Clock::now());
		expect(port, request("GET /stats", wrong), 401);
		require(since(start) >= 1., "a wrong password's answer takes a while");
	}
	const auto start(Clock::now()); // Several incorrect passwords at the same time
	std::vector<std::unique_ptr<Connection_>> guesses;
	for (int i(0) ; i < 4 ; i++) guesses.push_back(std::make_unique<Connection_>(port));
	for (const auto &guess : guesses) guess->send(request("GET /stats", "Authorization: Basic YW55Ondyb25n\r\n"));
	expect(port, request("GET /stats"), 200);
	require(since(start) < 1., "the right password does not wait for wrong ones");
	for (const auto &guess : guesses) require(guess->read().find(" 401 ") != std::string::npos, "each wrong password is refused");
	require(since(start) >= 4., "one guess per second, all together");
	expect(port, request("GET /stats", "authorization:   Basic YW55Om9wZW4gc2VzYW1l\r\n"), 200, "\"miner\"");
	expect(port, request("POST /pause", login + "Origin: http://evil.example\r\n"), 403, "Web pages");
	const auto refused([](const std::string &password, const std::string &list, const uint16_t taken) {
		try {HTTPServer server(taken, password, list, {});}
		catch (const std::runtime_error &e) {return true;}
		return false;
	});
	require(refused("", "", 0) && refused("x", "home", 0) && refused("x", "", port), "no API without a password, with a wrong network, or on a taken port");
	// Connects from the network address of this PC, first while it is not in APINetworks, and then while it is.
	ifaddrs *interfaces(nullptr);
	getifaddrs(&interfaces);
	for (const ifaddrs *i(interfaces) ; i != nullptr ; i = i->ifa_next) {
		if (i->ifa_addr == nullptr || i->ifa_addr->sa_family != AF_INET) continue;
		const uint32_t address(ntohl(reinterpret_cast<const sockaddr_in*>(i->ifa_addr)->sin_addr.s_addr));
		if (address >> 24 == 127) continue;
		Options options(miner.options);
		for (const bool in : {false, true}) {
			options.apiNetworks = in ? "0.0.0.0/0" : "192.0.2.0/24";
			const API api(options, miner.pools, miner.gpus);
			Connection_ client(api.port(), address);
			client.send(request("GET /stats"));
			require(client.read().empty() == !in, "an address outside the networks is hung up on, one inside is answered");
		}
		break;
	}
	freeifaddrs(interfaces);
}

static void badRequests() {
	Miner miner;
	const uint16_t port(miner.port());
	expect(port, request("GET /"), 404, "GET /stats");
	expect(port, request("GET /stats/"), 404);
	expect(port, request("GET /../etc/passwd"), 404);
	expect(port, request("POST /stats"), 405, "Use GET");
	expect(port, request("GET /pause"), 405, "Use POST");
	expect(port, request("DELETE /settings"), 405);
	for (const std::string bad : {"\r\n\r\n", "getstats\r\n\r\n", "GET\r\n\r\n", "GET /stats\r\n\r\n", "GET stats HTTP/1.1\r\n\r\n", "GET /stats HTTP/2\r\n\r\n", "\x16\x03\x01\xff TLS / hello\r\n\r\n"}) expect(port, bad, 400);
	expect(port, std::string(3, '\0') + "\r\n\r\n", 400);
	for (const std::string length : {"-1", "x", "1x", "99999999999999999999", "0x10"}) expect(port, request("POST /pause", login + "Content-Length: " + length + "\r\n"), 400);
	expect(port, request("POST /settings", login + "Content-Length: 8192\r\n"), 413);
	expect(port, request("GET /stats", login + "X: " + std::string(9000, 'x') + "\r\n"), 413);
	expect(port, std::string(100000, 'x'), 413);
	expect(port, request("GET /" + std::string(5000, 'a')), 404);
	Connection_ slow(port); // Receives a request one character at a time
	for (const char c : request("GET /stats")) {
		slow.send(std::string(1, c));
		std::this_thread::sleep_for(1ms);
	}
	require(slow.read().find("\"miner\"") != std::string::npos, "a request in pieces");
}

static void stuckClients() {
	Miner miner;
	miner.state.gpus.resize(20000, miner.state.gpus[0]); // The answer is then larger than the buffers of the connection
	for (size_t i(0) ; i < miner.state.gpus.size() ; i++) miner.state.gpus[i].number = i;
	miner.api->show(miner.state, {});
	const uint16_t port(miner.port());
	Connection_ stuck(port); // Sends a request, but does not read the answer
	stuck.send(request("GET /stats"));
	std::this_thread::sleep_for(1s);
	miner.state.gpus.resize(1);
	auto start(Clock::now());
	miner.api->show(miner.state, {});
	miner.api->run([](const API::Command&) {return ""s;});
	require(since(start) < .1, "the main loop does not wait for a stuck client");
	expect(port, request("GET /stats"), 200);
	require(since(start) < 3., "nor do others");
	std::this_thread::sleep_for(6s);
	const std::string part(stuck.read());
	require(part.size() > 1000 && part.find("\"gpu\": 19999") == std::string::npos, "a stuck client is hung up on");

	std::vector<std::unique_ptr<Connection_>> silent; // More connections than the API accepts, without any request
	start = Clock::now();
	for (int i(0) ; i < 100 ; i++) silent.push_back(std::make_unique<Connection_>(port));
	require(silent.back()->read().empty() && since(start) < 3., "too many connections: the last ones are hung up on at once");
	start = Clock::now();
	require(silent.front()->read().empty() && since(start) < 6., "a silent one after a while");
	expect(port, request("GET /stats"), 200);
	start = Clock::now();
	Connection_ last(port);
	miner.api.reset();
	require(since(start) < 1., "the end does not wait for clients");
}

int main(int argc, char **argv) {
	const std::map<std::string, void (*)()> parts{{"networks", networks}, {"pages", pages}, {"commands", commands}, {"access", access}, {"requests", badRequests}, {"stuck", stuckClients}};
	try {
		require(argc == 2 && parts.count(argv[1]), "usage: api-check networks|pages|commands|access|requests|stuck");
		parts.at(argv[1])();
		for (const std::string secret : {"open sesame", "secret"}) require(everyAnswer.find(secret) == std::string::npos, "no answer has '" + secret + "'");
	}
	catch (const std::exception &e) {
		std::fprintf(stderr, "Failed: %s\n", e.what());
		return 1;
	}
	std::printf("API %s: passed\n", argv[1]);
	return 0;
}
