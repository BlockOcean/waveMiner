// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

// Tests the complete function of the dev fee in pool mode. waveMiner mines with the CPU backend on a local test pool,
// which is the pool of the user. A second local test pool replaces the dev pool (WAVEMINER_TEST_DEV_FEE), and the cycle is
// shorter than normal. The scenarios are:
//   stretch      The miner changes to the dev pool, logs in, and returns to the pool of the user. The test verifies the
//                shares of each pool, and the end of the connection to the dev pool.
//   unreachable  Nothing listens at the address of the dev pool. The miner must skip the dev fee period, and must
//                continue to mine for the user.
//   silent       The dev pool accepts the connection but never answers. The miner must also skip the dev fee period,
//                without a pause.
//   lost         The dev pool closes the connection during the dev fee period. The miner must return to the pool of the
//                user immediately.
//   off          With DevFee = 0, the miner must not connect to the dev pool.
//   userlost     The pool of the user closes the connection during the dev fee period. The miner must connect to it
//                again in the background. It must not mine on the dev pool longer than the dev fee period. Then it
//                must mine for the user.
// Usage: dev-fee-pool-check <waveMiner> <scenario> [more waveMiner options, for example LogDebug=Yes]
#include <arpa/inet.h>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <map>
#include <netinet/in.h>
#include <nlohmann/json.hpp>
#include <optional>
#include <poll.h>
#include <regex>
#include <stdexcept>
#include <string>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

static const std::string devAddress("ric1qzlllpywuh3vwvpgykqg2jl6vxkaf3dp0qg44r6");
static const auto startTp(std::chrono::steady_clock::now());
static double now() {return std::chrono::duration<double>(std::chrono::steady_clock::now() - startTp).count();}

static void require(bool value, const std::string &message) {
	if (!value) throw std::runtime_error(message);
}

static int listenSocket(uint16_t &port) {
	const int fd(socket(AF_INET, SOCK_STREAM | SOCK_NONBLOCK, 0));
	require(fd >= 0, "socket");
	int one(1);
	setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
	sockaddr_in address{};
	address.sin_family = AF_INET;
	address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
	address.sin_port = 0; // Any free port
	require(bind(fd, reinterpret_cast<sockaddr*>(&address), sizeof(address)) == 0, "bind");
	require(listen(fd, 4) == 0, "listen");
	socklen_t length(sizeof(address));
	getsockname(fd, reinterpret_cast<sockaddr*>(&address), &length);
	port = ntohs(address.sin_port);
	return fd;
}

// A test Stratum pool. It answers subscribe and authorize, sends one job at a fixed block height, and accepts every
// share.
struct Pool {
	std::string name;
	int listenFd{-1};
	uint16_t port{0};
	bool silent{false}; // Accepts connections, but never answers
	double closeAfter{-1.}; // Closes a connection this number of seconds after its login
	double closeAt{-1.}; // At this time, closes the connections that opened earlier
	struct Connection {
		int fd;
		std::string buffer, username, password;
		double opened, authorized{-1.}, closed{-1.};
	};
	std::vector<Connection> connections;
	std::vector<std::pair<double, std::string>> submits; // Time and username
	int jobs{0};
	void send(Connection &c, const std::string &message) {
		if (c.closed < 0.) ::send(c.fd, message.data(), message.size(), MSG_NOSIGNAL);
	}
	std::string notify() {
		char height[16];
		std::snprintf(height, sizeof(height), "03%02x%02x%02x", 2700000 % 256, (2700000/256) % 256, (2700000/65536) % 256);
		nlohmann::json params = {std::to_string(jobs++), std::string(64, '0'), std::string(84, '0') + height, "", nlohmann::json::array(), "20000000", "00019000",
			"6764e2c0", true, 1, {{0, 2, 4, 2, 4, 6, 2}, {0, 2, 6, 4, 2, 4, 2}}};
		return nlohmann::json({{"id", nullptr}, {"method", "mining.notify"}, {"params", params}}).dump() + "\n";
	}
	void line(Connection &c, const std::string &text) {
		if (silent) return;
		const nlohmann::json message(nlohmann::json::parse(text));
		const std::string method(message.value("method", ""));
		const nlohmann::json id(message.contains("id") ? message["id"] : nlohmann::json());
		if (method == "mining.subscribe")
			send(c, nlohmann::json({{"id", id}, {"result", {nlohmann::json::array({nlohmann::json::array({"mining.notify", "00"})}), "0a0b0c0d", 4}}, {"error", nullptr}}).dump() + "\n");
		else if (method == "mining.authorize") {
			c.username = message["params"][0];
			c.password = message["params"][1];
			c.authorized = now();
			send(c, nlohmann::json({{"id", id}, {"result", true}, {"error", nullptr}}).dump() + "\n");
			send(c, notify());
		}
		else if (method == "mining.submit") {
			submits.push_back({now(), message["params"][0]});
			send(c, nlohmann::json({{"id", id}, {"result", true}, {"error", nullptr}}).dump() + "\n");
		}
	}
	void close(Connection &c) {
		if (c.closed >= 0.) return;
		::close(c.fd);
		c.closed = now();
	}
	void pollFds(std::vector<pollfd> &fds) const {
		if (listenFd >= 0) fds.push_back({listenFd, POLLIN, 0});
		for (const auto &c : connections) if (c.closed < 0.) fds.push_back({c.fd, POLLIN, 0});
	}
	void serve() {
		if (listenFd >= 0) {
			const int fd(accept4(listenFd, nullptr, nullptr, SOCK_NONBLOCK));
			if (fd >= 0) connections.push_back({fd, "", "", "", now()});
		}
		for (auto &c : connections) {
			if (c.closed >= 0.) continue;
			if ((closeAfter >= 0. && c.authorized >= 0. && now() > c.authorized + closeAfter) || (closeAt >= 0. && now() > closeAt && c.opened < closeAt)) {
				close(c);
				continue;
			}
			char buffer[4096];
			const ssize_t n(recv(c.fd, buffer, sizeof(buffer), 0));
			if (n == 0) close(c);
			if (n <= 0) continue;
			c.buffer.append(buffer, n);
			for (size_t end ; (end = c.buffer.find('\n')) != std::string::npos ; ) {
				const std::string text(c.buffer.substr(0, end));
				c.buffer.erase(0, end + 1);
				if (!text.empty()) line(c, text);
			}
		}
	}
	size_t submitsBetween(const double from, const double to) const {
		size_t n(0);
		for (const auto &s : submits) n += s.first >= from && s.first <= to;
		return n;
	}
};

struct Miner {
	pid_t pid{-1};
	int out{-1};
	std::string buffer;
	std::vector<std::pair<double, std::string>> lines; // Arrival time and text
	void start(const std::string &path, std::vector<std::string> args, const std::string &devFeeEnv, const std::vector<std::string> &more) {
		args.insert(args.end(), more.begin(), more.end());
		int pipeFds[2];
		require(pipe(pipeFds) == 0, "pipe");
		pid = fork();
		require(pid >= 0, "fork");
		if (pid == 0) {
			dup2(pipeFds[1], 1);
			dup2(pipeFds[1], 2);
			::close(pipeFds[0]);
			setenv("WAVEMINER_TEST_DEV_FEE", devFeeEnv.c_str(), 1);
			std::vector<char*> argv{const_cast<char*>(path.c_str())};
			for (const auto &arg : args) argv.push_back(const_cast<char*>(arg.c_str()));
			argv.push_back(nullptr);
			execv(path.c_str(), argv.data());
			_exit(127);
		}
		::close(pipeFds[1]);
		out = pipeFds[0];
		fcntl(out, F_SETFL, O_NONBLOCK);
	}
	void read() {
		char chunk[4096];
		for (ssize_t n ; (n = ::read(out, chunk, sizeof(chunk))) > 0 ; ) {
			buffer.append(chunk, n);
			for (size_t end ; (end = buffer.find('\n')) != std::string::npos ; ) {
				lines.push_back({now(), buffer.substr(0, end)});
				buffer.erase(0, end + 1);
			}
		}
	}
	std::optional<std::pair<double, std::string>> find(const std::string &text) const {
		for (const auto &line : lines) if (line.second.find(text) != std::string::npos) return line;
		return std::nullopt;
	}
	size_t count(const std::string &text) const {
		size_t n(0);
		for (const auto &line : lines) n += line.second.find(text) != std::string::npos;
		return n;
	}
	void stop() {
		if (pid <= 0) return;
		kill(pid, SIGINT);
		for (int i(0) ; i < 100 ; i++) {
			if (waitpid(pid, nullptr, WNOHANG) == pid) {pid = -1; return;}
			usleep(100000);
		}
		kill(pid, SIGKILL);
		waitpid(pid, nullptr, 0);
		pid = -1;
	}
	~Miner() {stop();}
};

// Serves both pools and reads the output of the miner, until `done` returns true or the time limit is reached.
template <class Done> static void run(Pool &user, Pool &dev, Miner &miner, const double limit, Done done) {
	while (now() < limit && !done()) {
		std::vector<pollfd> fds;
		user.pollFds(fds);
		dev.pollFds(fds);
		fds.push_back({miner.out, POLLIN, 0});
		poll(fds.data(), fds.size(), 50);
		user.serve();
		dev.serve();
		miner.read();
		int status;
		require(waitpid(miner.pid, &status, WNOHANG) != miner.pid, "waveMiner ended early");
	}
}

// Returns the longest time between two rate lines of the miner after `from` (RefreshInterval = 1). If it is short, the
// main loop never stalled.
static double largestGap(const Miner &miner, const double from) {
	double last(-1.), gap(0.);
	for (const auto &line : miner.lines) {
		if (line.first < from || line.second.find(" c/s") == std::string::npos || line.second.find("shares accepted") == std::string::npos) continue;
		if (last >= 0.) gap = std::max(gap, line.first - last);
		last = line.first;
	}
	return gap;
}

static std::string dump(const Miner &miner) {
	std::string text;
	for (const auto &line : miner.lines) {
		char time[32];
		std::snprintf(time, sizeof(time), "%7.2f ", line.first);
		text += time + line.second + "\n";
	}
	return text;
}

int main(int argc, char **argv) {
	if (argc < 3) {
		std::fprintf(stderr, "Usage: %s <waveMiner> <stretch|unreachable|silent|lost|off|userlost>\n", argv[0]);
		return 2;
	}
	const std::string scenario(argv[2]);
	Pool user{"user"}, dev{"dev"};
	user.listenFd = listenSocket(user.port);
	dev.listenFd = listenSocket(dev.port);
	if (scenario == "unreachable") { // Nothing listens on its port
		::close(dev.listenFd);
		dev.listenFd = -1;
	}
	dev.silent = scenario == "silent";
	if (scenario == "lost") dev.closeAfter = 3.;
	// DevFee = 25 gives 10 s on the dev pool in a cycle of 40 s. The first dev fee period starts after 5 s of mining
	// for the user.
	const std::string devFee(scenario == "off" ? "0" : "25"), devFeeEnv("127.0.0.1 " + std::to_string(dev.port) + " 40 5");
	Miner miner;
	miner.start(argv[1], {"dummy", "Mode=Pool", "Host=127.0.0.1", "Port=" + std::to_string(user.port), "Username=user.worker", "Password=secret",
		"ComputeBackend=CPU", "Threads=4", "SieveBits=20", "SieveIterations=8", "PrimeTableLimit=1000000", "RefreshInterval=1", "StatsAverageInterval=5",
		"RawOutput=Yes", "LogDebug=No", "DevFee=" + devFee}, devFeeEnv, std::vector<std::string>(argv + 3, argv + argc));
	Miner *running(&miner);
	try {
		if (scenario == "stretch" || scenario == "lost") {
			run(user, dev, miner, 120., [&]() {
				const auto back(miner.find("The miner returns to your pool after"));
				return back && now() > back->first + 14.;
			});
			const auto there(miner.find("Dev fee: The miner mines for the developer on 127.0.0.1:" + std::to_string(dev.port))), back(miner.find("The miner returns to your pool after"));
			require(there && back, "the stretch's lines");
			require(dev.connections.size() == 1, "one connection to the dev pool: " + std::to_string(dev.connections.size()));
			const auto &c(dev.connections[0]);
			require(c.username == devAddress + ".waveMiner" && c.password == "x", "the dev pool's login: " + c.username + " / " + c.password);
			for (const auto &s : dev.submits) require(s.second == devAddress + ".waveMiner", "a dev pool share sent as " + s.second);
			for (const auto &s : user.submits) require(s.second == "user.worker", "a user's pool share sent as " + s.second);
			require(user.submitsBetween(0., there->first) > 0, "shares for the user before the stretch");
			require(user.submitsBetween(there->first + 1., back->first - 0.2) == 0, std::to_string(user.submitsBetween(there->first + 1., back->first - 0.2)) + " shares to the user's pool during the stretch");
			require(!dev.submits.empty() && dev.submits.front().first >= c.authorized, "shares to the dev pool during the stretch");
			require(dev.submitsBetween(back->first + 1., 1e9) == 0, "no dev pool shares after the stretch");
			require(user.submitsBetween(back->first, 1e9) > 0, "shares for the user after the stretch");
			const std::smatch match([&]() {std::smatch m; std::regex_search(back->second, m, std::regex("after 0:00:(\\d\\d) on the dev pool")); return m;}());
			require(!match.empty(), "the stretch's time: " + back->second);
			const int seconds(std::stoi(match[1]));
			if (scenario == "stretch") {
				require(seconds >= 10 && seconds <= 11, "a stretch of 10 s: " + back->second);
				require(c.closed >= back->first + 8. && c.closed <= back->first + 14., "the dev pool closed 10 s after the stretch: " + std::to_string(c.closed - back->first) + " s");
				require(back->second.find("The connection to the dev pool ended") == std::string::npos, "the stretch ended on time");
			}
			else {
				require(seconds >= 2 && seconds <= 4 && back->second.find("The connection to the dev pool ended") != std::string::npos, "back after the dev pool closed: " + back->second);
				require(back->first < c.closed + 2., "back at once");
			}
			// The share counts that the miner shows must not include the shares of the dev pool.
			size_t shown(0);
			for (const auto &line : miner.lines) {
				std::smatch m;
				if (std::regex_search(line.second, m, std::regex("\\| \\d+/(\\d+) shares accepted"))) shown = std::stoul(m[1]);
			}
			require(shown <= user.submits.size() && shown + 3 >= user.submits.size(), "the miner shows " + std::to_string(shown) + " shares, the user's pool got " + std::to_string(user.submits.size()));
			require(largestGap(miner, 0.) < 3., "the main loop never stalled: largest gap between rate lines " + std::to_string(largestGap(miner, 0.)) + " s");
			std::printf("PASS dev fee pool %s: %zu shares to the user's pool, %zu to the dev pool (as %s.waveMiner), stretch %d s, switches at %.1f and %.1f s\n",
				scenario.c_str(), user.submits.size(), dev.submits.size(), devAddress.substr(0, 12).c_str(), seconds, there->first, back->first);
		}
		else if (scenario == "unreachable" || scenario == "silent") {
			run(user, dev, miner, 60., [&]() {
				const auto skipped(miner.find("Dev fee: The dev pool"));
				return skipped && now() > skipped->first + 5.;
			});
			const auto skipped(miner.find("Dev fee: The dev pool 127.0.0.1:" + std::to_string(dev.port) + " is not available. The miner continues to mine for you. The next dev fee period starts in 0:00:30"));
			require(skipped.has_value(), "the skipped stretch's line");
			require(!miner.find("mines for the developer on") && !miner.find("returns to your pool") && miner.count(" | dev fee period") == 0, "no stretch");
			require(dev.submits.empty(), "no share to the dev pool");
			require(user.submitsBetween(skipped->first - 2., skipped->first + 5.) > 0, "shares for the user around the skipped stretch");
			require(largestGap(miner, 0.) < 3., "the main loop never stalled: largest gap between rate lines " + std::to_string(largestGap(miner, 0.)) + " s");
			std::printf("PASS dev fee pool %s: stretch skipped at %.1f s, %zu shares to the user's pool, largest gap between rate lines %.2f s\n",
				scenario.c_str(), skipped->first, user.submits.size(), largestGap(miner, 0.));
		}
		else if (scenario == "userlost") {
			run(user, dev, miner, 120., [&]() {
				if (user.closeAt < 0. && !dev.connections.empty() && dev.connections[0].authorized >= 0.)
					user.closeAt = dev.connections[0].authorized + 2.; // During the dev fee period
				return user.connections.size() >= 2 && user.submitsBetween(user.connections[1].opened, 1e9) >= 2;
			});
			const auto back(miner.find("The miner returns to your pool after"));
			require(back && back->second.find("after 0:00:10 on the dev pool") != std::string::npos, "a whole stretch on the dev pool");
			require(user.connections.size() == 2 && user.connections[0].closed < back->first, "the user's pool closed during the stretch, then reconnected");
			require(user.connections[1].opened < back->first, "reconnected to the user's pool in the background during the stretch");
			require(dev.connections.size() == 1 && dev.submitsBetween(back->first + 1., 1e9) == 0, "nothing more on the dev pool");
			require(user.submitsBetween(back->first, 1e9) >= 2, "shares for the user after the stretch");
			std::printf("PASS dev fee pool userlost: back at %.1f s, the user's pool reconnected at %.1f s, %zu shares to the user's pool, %zu to the dev pool\n",
				back->first, user.connections[1].opened, user.submits.size(), dev.submits.size());
		}
		else if (scenario == "off") {
			run(user, dev, miner, 15., [&]() {return false;});
			require(dev.connections.empty() && !miner.find("Dev fee: The miner mines"), "DevFee = 0: no connection to the dev pool");
			require(miner.find("Dev fee: off (DevFee = 0)").has_value(), "the start says the dev fee is off");
			require(!user.submits.empty(), "shares for the user");
			std::printf("PASS dev fee pool off: no dev pool connection, %zu shares to the user's pool\n", user.submits.size());
		}
		else
			throw std::runtime_error("unknown scenario " + scenario);
		running->stop();
		for (const auto &line : miner.lines) // Prints the lines about the dev fee
			if (line.second.find("Dev fee") != std::string::npos && line.second.find(" c/s") == std::string::npos) std::printf("\t%s\n", line.second.c_str());
		return 0;
	} catch (const std::exception &e) {
		running->stop();
		miner.read();
		std::fprintf(stderr, "FAIL dev fee pool %s: %s\n%s", scenario.c_str(), e.what(), dump(miner).c_str());
		return 1;
	}
}
