// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT
// Contains parts of rieMiner, (c) 2017-2025 Pttn and contributors (https://riecoin.xyz/rieMiner), MIT license

// The output to the console. If the output is a terminal that supports VT sequences, the miner shows a dashboard at the
// top of the window. The consoles of Windows 10 and later also support these sequences.
// The dashboard has a header, tiles with values, and a short entry for each GPU. Below them, it has the shares or
// blocks over time windows, the r of each member, and the tuples. The miner draws it again at each refresh and once
// each second. The event lines, without timestamps, scroll below it in a scroll region.
// The miner shows plain lines instead if the output is redirected, if RawOutput = Yes, or if the window is too small.
// When the user changes the size of the window, the miner can change from one form to the other. All console output
// must use print or printPlain, so that no line overwrites the dashboard.
// The borders use the DEC Special Graphics set, which does not need UTF-8. With AsciiBorders = Yes, they use + - |. The
// colors are the 16 standard colors, which follow the theme of the terminal.
// A window can block the output for any length of time. Windows blocks it while text is selected in the window, or
// while the user holds the scroll bar. In Quick Edit mode, which the miner disables, one click is sufficient to select
// text. Other terminals block the output after Ctrl+S. Therefore, a separate thread writes the text (ConsoleWriter),
// and mining never waits for the window.
#ifndef HEADER_Display_hpp
#define HEADER_Display_hpp

#include <array>
#include <chrono>
#include <cstdint>
#include <deque>
#include <functional>
#include <iostream>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>
#ifdef _WIN32
#include <windows.h> // Before MessageType, so that its macro ERROR is not defined there
#ifdef ERROR
#undef ERROR
#endif
#endif

// DIM is gray, for frequent lines such as the shorter shares. HIGHLIGHT is the color of the values in the dashboard.
enum MessageType {NORMAL, BOLD, SUCCESS, WARNING, ERROR, DIM, HIGHLIGHT};

// Writes the text of the console in the correct order on a separate thread. The function put never waits for the
// window.
class ConsoleWriter {
public:
	struct Text {
		std::string text;
		int color{-1}; // The color attribute for the Windows console, or -1 for no change
		bool error{false}; // True for the standard error output
	};
	static constexpr size_t maxWaiting{1 << 20}; // In bytes. The writer leaves out further text and reports this
	static constexpr std::chrono::milliseconds stuckAfter{500}, flushTimeout{1000};
	explicit ConsoleWriter(const std::function<void(const Text&)> &write);
	~ConsoleWriter();
	ConsoleWriter(const ConsoleWriter&) = delete;
	ConsoleWriter& operator=(const ConsoleWriter&) = delete;
	void put(const Text&);
	bool stuck() const; // True if the window has blocked a write for longer than stuckAfter
	// Waits until all text is written, and then returns true. Returns false if no text was written during flushTimeout.
	bool flush();
	static ConsoleWriter& console(); // The writer for the real console, for the whole process
private:
	struct State;
	std::shared_ptr<State> _state; // The thread also uses it, and can outlive the writer if the window blocks it
};
void flushConsole(); // Call it before a write to the console that does not use Display

class Display {
public:
	// The entry of a GPU in the dashboard, and its part of the GPU line in plain mode.
	struct GPU {
		uint16_t number{0}; // The number in --list-opencl-devices
		std::string name; // Without the brand, for example "RX 5700 XT"
		std::string stopped; // Why the GPU stopped. Empty while it mines
		bool paused{false}; // Paused with the API
		// Empty before the first refresh. blocksPerDay is also empty while the GPU has too few primes.
		std::optional<double> candidatesPerSecond, blocksPerDay;
		uint64_t found{0}; // Pool: its accepted shares. Other modes: its blocks or its tuples
		// Pool: its shares that the pool refused, without the stale shares. Solo: its blocks that the node refused.
		uint64_t rejected{0};
		std::optional<double> r; // Its effective r since the start. Empty while it has too few primes
		// How far its r is above the expected r: 1 from 5%, 2 from 10% (Telemetry::ratioLevel). Its name is then amber
		// or red.
		uint8_t rLevel{0};
		std::optional<double> edge, hotspot, power; // Sensors, in °C and W. Empty without a reading
		bool chipPower{false}; // The power is for the chip, and not for the whole board
	};
	// The time windows in the boxes SHARES (pool) and BLOCKS (solo), in seconds. 0 is the whole run.
	static constexpr std::array<double, 4> shareWindows{0., 300., 3600., 86400.}, blockWindows{0., 3600., 86400., 604800.};
	// The content of the dashboard.
	struct State {
		std::string version, mode, server; // "waveMiner 1.0.0", "Pool", "pool.example.org:5000" (server only for pool and solo)
		// MINING, DEV FEE, RUNNING (benchmark and search), STARTING, CONNECTING, RECONNECTING, RETUNING or PAUSED.
		std::string status{"STARTING"};
		std::string connection; // Pool and solo: AUTHORIZED (pool), CONNECTED (solo), CONNECTING or DISCONNECTED
		std::optional<double> connected; // Pool: seconds of the present connection, or of the dev fee period
		std::optional<uint32_t> height; // The block that the miner searches (simulated in the benchmark)
		double difficulty{0.}, uptime{0.}, timeLimit{0.}; // Times in seconds. timeLimit is for the benchmark, 0 for none
		std::string primorial; // "617#". Empty before the miner starts
		double blockInterval{0.}; // Benchmark: seconds between its blocks, 0 for none
		std::optional<double> positionsPerSecond; // Benchmark and search
		// The values of the tiles, which are empty before the first refresh:
		// - candidatesPerSecond and testsPerSecond (Fermat tests) are the rates of the last refresh.
		// - averageCandidatesPerSecond, blocksPerDay, sharesPerDay (benchmark and search) and coinsPerDay (RIC, for
		//   pool and solo) are averages over the last averageSeconds.
		// - r is the effective r since the start.
		std::optional<double> candidatesPerSecond, averageCandidatesPerSecond, testsPerSecond, blocksPerDay, sharesPerDay, coinsPerDay, r;
		double averageSeconds{0.};
		std::vector<GPU> gpus;
		std::string found{"Blocks"}; // The heading for the results of each GPU: "Shares", "Blocks" or "Tuples"
		uint64_t blocksFound{0}; // Pool and benchmark: the blocks found. Search: the tuples with the full length
		std::optional<double> blocksExpected; // Since the start, calculated from the averages
		// Pool: the shares in each of the shareWindows. `rejected` does not include stale shares. `partial` is true if
		// the miner has mined for a shorter time than the window.
		// - sharesByLength has the accepted shares by number of primes, from the minimum of the pool to its target.
		// - rCheck is the r from the shares as the pools calculate it, (s + 2)/2, with its relative deviation. s is the
		//   number of shares with 5 primes divided by the number with 6 primes. rCheck is empty below 100 shares with 6
		//   primes.
		// - rCheckSixes is the present number of shares with 6 primes. It is empty if the pool does not use the usual
		//   share rule.
		// - expectedR is the expected r for the prime table (expectedRatio), and tableLimit is the limit of this table
		//   ("2^33").
		struct Shares {
			uint64_t accepted{0}, rejected{0}, stale{0};
			bool partial{false};
		};
		std::array<Shares, 4> shares;
		uint32_t shareMinimum{0};
		std::vector<uint64_t> sharesByLength; // [k]: shares with shareMinimum + k primes
		std::optional<std::pair<double, double>> rCheck;
		std::optional<uint64_t> rCheckSixes;
		std::optional<double> expectedR;
		std::string tableLimit;
		// Solo: the blocks in each of the blockWindows. `partial` is true if the miner has mined for a shorter time
		// than the window.
		// - found: the node accepted the block, and the block is still in the chain.
		// - orphaned: the node accepted the block, but the block is no longer in the chain.
		// - stale: the miner found the block after a new block of the network, and did not send it.
		// - rejected: the node refused the block.
		struct Blocks {
			uint64_t found{0}, orphaned{0}, stale{0}, rejected{0};
			std::optional<double> expected;
			bool partial{false};
		};
		std::array<Blocks, 4> blocks;
		// The labels of the members ("n", "n+2", ...), and their r since the start with its relative deviation. The r
		// is empty if the member has fewer than 10 passes. `tuples` has the number of tuples by length, and [k] is for
		// k + 1 primes.
		std::vector<std::string> members;
		std::vector<std::optional<double>> memberR, memberDeviation;
		std::vector<uint64_t> tuples;
	};
	static constexpr size_t minWidth{80}, minScrollRows{6}; // Smaller windows show plain lines
	// Returns the rows of the dashboard for a window with `width` columns and `height` rows. Each row is shorter than
	// the width, because a full row wraps on some consoles. The last row is the title of the events. If the window is
	// not high enough, the box with the r of each member is left out. If this is not sufficient, the box SHARES or
	// BLOCKS is also left out. The result is empty if the window is narrower than minWidth, or if fewer than
	// minScrollRows rows remain for the events. With asciiBorders, the borders are + - | instead of line drawing
	// characters.
	static std::vector<std::string> top(const State&, size_t width, size_t height, bool asciiBorders = false);
	// The line with all GPUs in plain mode. `found` is the name of the results ("shares" or "blocks"). For example:
	// "GPU 0 RX 5700 XT 200.1k c/s, 15.6 blocks/d, 68 C (85), 1204 shares (2 rejected) | GPU 1 ..."
	static std::string gpuLine(const std::vector<GPU>&, const std::string &found);
	static std::string duration(double seconds); // "3:12:40", "2d 3:12:40"
	static std::string difficultyStr(double); // "1181.6", "1152"
	// Returns a line without the timestamp at its start and without the space after it. The colors stay. Examples:
	// "[Oct 26 15:52:05.3] ", "[0:00:02:00.2] ", "[15:52:05] "
	static std::string withoutTimestamp(const std::string&);

	// The first constructor uses the real console. The tests supply a stream or a writer, and the size of the window in
	// columns and rows. The size is empty if there is no terminal.
	Display();
	Display(std::ostream &out, const std::function<std::optional<std::pair<size_t, size_t>>()> &terminal) : _out(out), _terminal(terminal) {}
	Display(ConsoleWriter&, const std::function<std::optional<std::pair<size_t, size_t>>()> &terminal);
	~Display();
	void setRaw(const bool raw); // RawOutput: plain lines without colors
	void setAsciiBorders(const bool ascii); // AsciiBorders: + - | instead of line drawing characters
	bool plain() const; // True if the dashboard is not visible
	void print(const std::string&, const MessageType& = MessageType::NORMAL);
	// Prints only on plain lines. The dashboard does not show the message in its events later.
	void printPlain(const std::string&, const MessageType& = MessageType::NORMAL);
	void show(const State&); // Shows the dashboard with this state, or plain lines if the window is not suitable
	// Call it often. Once each second, it draws the dashboard again, because the times in it advance. It also adapts
	// the dashboard to a new size of the window.
	void check();
	void end(); // Changes to plain lines permanently (exit, Ctrl+C) and resets the scroll region
private:
	ConsoleWriter *_writer{nullptr}; // Null if the output is the stream of a test
	std::unique_ptr<std::streambuf> _buffer; // Sends the text that is written to _out to the writer
	std::unique_ptr<std::ostream> _stream;
	std::ostream &_out;
	std::function<std::optional<std::pair<size_t, size_t>>()> _terminal;
	mutable std::recursive_mutex _mutex; // Recursive, because the Ctrl+C handler can interrupt a print
	bool _raw{false}, _ascii{false}, _ended{false}, _top{false};
	// True if events arrived while the window blocked the output. When the window accepts text again, the miner draws
	// everything again.
	bool _missed{false};
	size_t _width{0}, _height{0}; // The size of the window in columns and rows
	std::optional<State> _state;
	std::chrono::steady_clock::time_point _shown, _checked; // The time of the last state, and the time of the last check
	std::vector<std::string> _drawn; // The rows of the dashboard on the screen
	// The last complete lines, with colors and without timestamps. They fill the events when the dashboard appears.
	std::deque<std::string> _lines;
	std::string _line; // The present line until it is complete, with colors
	bool _stuck() const {return _writer != nullptr && _writer->stuck();}
	void _plain(const std::string&, const MessageType&); // Prints a message in plain mode
	// Shows or removes the dashboard, as the size of the window permits. Call it with _mutex locked.
	void _render(const std::optional<std::pair<size_t, size_t>> &size);
	void _enter(const std::vector<std::string>&);
	void _drawTop(const std::vector<std::string>&);
	void _leave();
};

#endif
