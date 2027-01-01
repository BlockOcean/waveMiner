// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

// Tests the console display without a terminal. The test verifies these rules:
// - The dashboard for pool, solo and benchmark has exactly the expected rows.
// - Each row is shorter than the window, and its colors and its line drawing mode are closed. This applies to 0 to
//   16 GPUs, to widths up to 250 columns and to heights up to 60 rows.
// - If the window is lower, the boxes are left out in the correct order. If it is too small, there is no dashboard.
// - The events have no timestamps, and do not contain the lines that are only for plain mode.
// - The borders with AsciiBorders and the GPU line in plain mode are correct.
// - The VT sequences are correct when a fake window appears, becomes smaller or larger, and ends.
// - If a window blocks its output, for example because text is selected in it, no call waits for the window. When the
//   window accepts text again, it shows the last events, or the number of missing messages.
// With --print, the program prints the screens.
#include "Display.hpp"
#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <sstream>
#include <stdexcept>
#include <thread>

using namespace std::string_literals;

static void require(bool value, const std::string &message) {
	if (!value) throw std::runtime_error(message);
}
static bool contains(const std::string &text, const std::string &part) {return text.find(part) != std::string::npos;}

// Returns a row as the window shows it, without its VT sequences. The line drawing characters become box characters in
// UTF-8.
static std::string shown(const std::string &row) {
	std::string text;
	bool lines(false);
	for (size_t i(0) ; i < row.size() ; i++) {
		if (row[i] == '\x1b') {
			require(i + 2 < row.size(), "a sequence cut at the row's end");
			if (row[i + 1] == '(') {
				require(row[i + 2] == '0' || row[i + 2] == 'B', "an unknown character set");
				lines = row[i + 2] == '0';
				i += 2;
			}
			else {
				require(row[i + 1] == '[', "an unknown sequence");
				i += 2;
				while (i < row.size() && (std::isdigit(static_cast<unsigned char>(row[i])) || row[i] == ';')) i++;
				require(i < row.size() && row[i] == 'm', "a sequence other than colors in a row");
			}
			continue;
		}
		if (lines) {
			const char *boxes("jklmnqtuvwx"), *drawn[]{"┘", "┐", "┌", "└", "┼", "─", "├", "┤", "┴", "┬", "│"};
			const char *found(row[i] != '\0' ? std::strchr(boxes, row[i]) : nullptr);
			require(found != nullptr, "a character other than a box one in line drawing mode: "s + row[i]);
			text += drawn[found - boxes];
		}
		else
			text += row[i];
	}
	return text;
}
static size_t columns(const std::string &text) { // The number of UTF-8 characters
	size_t n(0);
	for (const char c : text) n += (static_cast<unsigned char>(c) & 0xC0) != 0x80;
	return n;
}
// Verifies the sequences of a row, and returns the row as the window shows it. The row must start and end with the
// default style. ESC ( B must close every ESC ( 0. The row must be shorter than the window.
static std::string checkRow(const std::string &row, const size_t width, const std::string &what) {
	const std::string text(shown(row));
	require(columns(text) < width, what + ": a row too long: "s + text);
	require(row.rfind("\x1b[0m"s, 0) == 0 && row.size() >= 4 && row.substr(row.size() - 4) == "\x1b[0m"s, what + ": a row that does not start and end with the default style: "s + text);
	size_t open(0), close(0);
	for (size_t i(0) ; i + 2 < row.size() ; i++) {
		if (row.compare(i, 3, "\x1b(0"s) == 0) {
			require(open == close, what + ": line drawing mode set twice");
			open++;
		}
		if (row.compare(i, 3, "\x1b(B"s) == 0) {
			require(open == close + 1, what + ": ASCII mode set twice");
			close++;
		}
	}
	require(open == close, what + ": line drawing mode left open: "s + text);
	return text;
}
static std::string screen(const std::vector<std::string> &rows) {
	std::string text;
	for (const auto &row : rows) text += shown(row) + "\n"s;
	return text;
}
static void requireScreen(const std::vector<std::string> &rows, const std::vector<std::string> &expected, const std::string &what) {
	std::string wanted;
	for (const auto &row : expected) wanted += row + "\n"s;
	require(screen(rows) == wanted, what + ": got\n"s + screen(rows) + "expected\n"s + wanted);
}

static Display::GPU gpu(uint16_t number, const std::string &name, double cps, double edge, double hotspot, double power, uint64_t found) {
	Display::GPU g;
	g.number = number;
	g.name = name;
	g.candidatesPerSecond = cps;
	g.blocksPerDay = cps/17400.;
	g.edge = edge;
	g.hotspot = hotspot;
	g.power = power;
	g.found = found;
	return g;
}
static void members(Display::State &s, const std::vector<double> &tuples) {
	s.members = {"n"s, "n+2"s, "n+6"s, "n+8"s, "n+12"s, "n+18"s, "n+20"s};
	s.memberR = {19.59, 19.58, 20.08, 19.60, 22.57, std::nullopt, std::nullopt};
	s.memberDeviation = {0.004, 0.017, 0.019, 0.08, 0.35, std::nullopt, std::nullopt};
	s.tuples.clear();
	for (const auto t : tuples) s.tuples.push_back(static_cast<uint64_t>(t));
}
// The states for the expected screens
static Display::State poolState() {
	Display::State s;
	s.version = "waveMiner 1.0.0"s;
	s.mode = "Pool"s;
	s.server = "pool.example.org:2005"s;
	s.status = "MINING"s;
	s.connection = "AUTHORIZED"s;
	s.connected = 11558.;
	s.uptime = 11560.4;
	s.height = 2647404;
	s.difficulty = 1181.623;
	s.primorial = "617#"s;
	s.candidatesPerSecond = 236400.;
	s.averageCandidatesPerSecond = 233100.;
	s.averageSeconds = 600.4;
	s.testsPerSecond = 251100.;
	s.blocksPerDay = 13.6;
	s.sharesPerDay = 48100.;
	s.coinsPerDay = 13.6*6.25;
	s.r = 19.74;
	s.found = "Shares"s;
	s.gpus = {gpu(0, "RX 5700 XT"s, 236400., 68., 85., 176., 6448)};
	s.blocksFound = 2;
	s.blocksExpected = 1.82;
	s.shares = {Display::State::Shares{6448, 2, 6, false}, {167, 0, 0, false}, {2011, 1, 2, false}, {6448, 2, 6, true}};
	s.shareMinimum = 5;
	s.sharesByLength = {6279, 167, 2};
	s.rCheck = std::make_pair(19.8, 1./std::sqrt(167.));
	s.rCheckSixes = 167;
	s.expectedR = 20.10;
	s.tableLimit = "2^33"s;
	members(s, {117e6, 5.96e6, 298e3, 15.2e3, 772, 39, 2});
	return s;
}
static Display::State twelveState() {
	Display::State s(poolState());
	s.uptime = 1510.;
	s.connected = 1508.;
	s.candidatesPerSecond = 3672000.;
	s.averageCandidatesPerSecond = 3621000.;
	s.averageSeconds = 599.6;
	s.testsPerSecond = 3900000.;
	s.blocksPerDay = 221.1;
	s.sharesPerDay = 782700.;
	s.coinsPerDay = 221.1*6.25;
	s.gpus.clear();
	const uint64_t found[]{830, 837, 844, 832, 839, 832, 512, 841};
	for (uint16_t i(0) ; i < 8 ; i++)
		s.gpus.push_back(gpu(i, "RX 5700 XT"s, 236400. + (i % 3)*700., 66. + i % 4, 83. + i % 5, 174. + i, found[i]));
	s.gpus[5].candidatesPerSecond = 236000.;
	s.gpus[5].edge = 79.;
	s.gpus[5].hotspot = 97.;
	s.gpus[7].rejected = 1;
	s.gpus[1].rLevel = 1;
	s.gpus[5].power = 181.;
	s.gpus[7].power = 176.;
	s.gpus[6].stopped = "5 GPU data errors in 10 min, but the limit is 4. The last error was: ..."s;
	for (uint16_t i(0) ; i < 4 ; i++)
		s.gpus.push_back(gpu(8 + i, "AMD Radeon RX 9070 XT"s, 505600. - i*1300., 60. + i, 77. + i, 286. + i, 1790 + i*11));
	s.gpus[9].rLevel = 2;
	s.blocksFound = 1;
	s.blocksExpected = 2.76;
	s.shares = {Display::State::Shares{6706, 1, 3, false}, {1332, 0, 1, false}, {6706, 1, 3, true}, {6706, 1, 3, true}};
	s.sharesByLength = {6530, 175, 1};
	s.rCheck = std::make_pair(19.7, 1./std::sqrt(175.));
	s.rCheckSixes = 175;
	s.expectedR = 20.10;
	s.tableLimit = "2^33"s;
	members(s, {122e6, 6.22e6, 311e3, 15.9e3, 806, 41, 1});
	return s;
}
static Display::State soloState() {
	Display::State s(poolState());
	s.mode = "Solo"s;
	s.server = "127.0.0.1:28332"s;
	s.connection = "CONNECTED"s;
	s.connected.reset();
	s.uptime = 86400. + 4.*3600. + 10.*60. + 5.;
	s.candidatesPerSecond = 742000.;
	s.averageCandidatesPerSecond = 738500.;
	s.averageSeconds = 605.;
	s.testsPerSecond = 788000.;
	s.blocksPerDay = 45.1;
	s.coinsPerDay = 45.1*6.25;
	s.sharesPerDay.reset();
	s.r = 19.62;
	s.found = "Blocks"s;
	s.gpus = {gpu(0, "RX 9070 XT"s, 505600., 61., 78., 288., 37), gpu(1, "RX 5700 XT"s, 236400., 68., 96., 176., 15)};
	s.blocks = {Display::State::Blocks{52, 1, 2, 0, 52.9, false}, {2, 0, 0, 0, 1.9, false}, {47, 1, 2, 0, 45.1, false}, {52, 1, 2, 0, 52.9, true}};
	members(s, {6.84e9, 347e6, 17.4e6, 885e3, 45.1e3, 2.29e3, 124});
	return s;
}
static Display::State benchmarkState() {
	Display::State s;
	s.version = "waveMiner 1.0.0"s;
	s.mode = "Benchmark"s;
	s.status = "RUNNING"s;
	s.uptime = 240.;
	s.timeLimit = 600.;
	s.height = 2;
	s.difficulty = 1152.;
	s.primorial = "743#"s;
	s.blockInterval = 150.;
	s.positionsPerSecond = 1.14e9;
	s.candidatesPerSecond = 198600.;
	s.averageCandidatesPerSecond = 199400.;
	s.averageSeconds = 225.;
	s.testsPerSecond = 210900.;
	s.blocksPerDay = 15.4;
	s.sharesPerDay = 54900.;
	s.r = 19.63;
	s.gpus = {gpu(0, "RX 5700 XT"s, 198600., 66., 83., 183., 0)};
	s.blocksExpected = 0.04;
	members(s, {2.43e6, 124e3, 6.2e3, 315, 10, 0, 0});
	return s;
}
static std::vector<std::pair<Display::State, std::pair<size_t, size_t>>> printed() {
	return {{poolState(), {120, 30}}, {poolState(), {80, 25}}, {twelveState(), {120, 30}}, {soloState(), {120, 30}}, {benchmarkState(), {120, 30}}, {twelveState(), {80, 40}}, {soloState(), {80, 40}}};
}

static void screens() {
	// The expected screens. In the pool with 12 GPUs, one GPU has stopped, and the header counts it.
	requireScreen(Display::top(poolState(), 120, 30), {
		"┌─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┐",
		"│ waveMiner 1.0.0  /  RIECOIN  /  POOL                                                               MINING   3:12:40 │",
		"│ Pool pool.example.org:2005   Connection AUTHORIZED 3:12:38   Block 2,647,404   Difficulty 1181.6   Primorial 617#   │",
		"└─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┘",
		"┌───── Speed ──────┐┌ Average, 10 min ─┐┌───── PRP/s ──────┐┌─── Blocks/day ───┐┌──── RIC/day ─────┐┌─────── r ───────┐",
		"│    236.4k c/s    ││    233.1k c/s    ││   251.1k PRP/s   ││       13.6       ││        85        ││      19.74      │",
		"└──────────────────┘└──────────────────┘└──────────────────┘└──────────────────┘└──────────────────┘└─────────────────┘",
		"┌ GPU ──────── c/s  Temp ─── Shares ──────────────────────────────────────────────────────────────────────────────────┐",
		"│  0 5700 XT  236k 68/85 176W 6,448                                                                                   │",
		"└─ Blocks found 2, expected 1.82 ─────────────────────────────────────────────────────────────────────────────────────┘",
		"┌─ SHARES ────────────────────────── This run ─────────── Last 5 min ───────────── Last 1 h ──────────── Last 24 h ───┐",
		"│ Accepted                             6,448                    167                  2,011                  6,448*    │",
		"│ Rejected                                 2                      0                      1                      2*    │",
		"│ Stale                                    6                      0                      2                      6*    │",
		"│ By length  5 of 7 6,279  6 of 7 167  7 of 7 2     r from shares (s+2)/2  19.8 +/-8%     Expected r for 2^33  20.10  │",
		"└─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┘",
		"┌─ r PER MEMBER, TUPLES BY LENGTH ────────────────────────────────────────────────────────────────────────────────────┐",
		"│ r per member      n 19.59      n+2 19.58    n+6 20.08    n+8 19.60    n+12 22.57   n+18 -       n+20 -              │",
		"│ Tuples by length  1: 117M      2: 5.96M     3: 298k      4: 15.2k     5: 772       6: 39        7: 2                │",
		"└─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┘",
		"── EVENTS ────────────────────────────────────────────────────────────────────────────────────── Ctrl+C: stop safely ──"}, "pool at 120 x 30");
	// At 80 x 25, the header and the titles and values of the tiles are shorter. There is no space for the box with the
	// r of each member.
	requireScreen(Display::top(poolState(), 80, 25), {
		"┌─────────────────────────────────────────────────────────────────────────────┐",
		"│ waveMiner 1.0.0  /  RIECOIN  /  POOL                       MINING   3:12:40 │",
		"│ pool.example.org:2005 AUTHORIZED     Block 2,647,404     Difficulty 1181.6  │",
		"└─────────────────────────────────────────────────────────────────────────────┘",
		"┌── Speed ───┐┌─ Avg 10m ─┐┌── PRP/s ──┐┌ Blocks/d ─┐┌─ RIC/day ─┐┌──── r ────┐",
		"│ 236.4k c/s ││233.1k c/s ││  251.1k   ││   13.6    ││    85     ││   19.74   │",
		"└────────────┘└───────────┘└───────────┘└───────────┘└───────────┘└───────────┘",
		"┌ GPU ──────── c/s  Temp ─── Shares ──────────────────────────────────────────┐",
		"│  0 5700 XT  236k 68/85 176W 6,448                                           │",
		"└─ Blocks found 2, expected 1.82 ─────────────────────────────────────────────┘",
		"┌─ SHARES ─────────────── This run ── Last 5 min ──── Last 1 h ─── Last 24 h ─┐",
		"│ Accepted                  6,448           167         2,011         6,448*  │",
		"│ Rejected                      2             0             1             2*  │",
		"│ Stale                         6             0             2             6*  │",
		"│ By length 5/7 6,279  6/7 167  7/7 2    r from shares 19.8    Expected 20.10 │",
		"└─────────────────────────────────────────────────────────────────────────────┘",
		"── EVENTS ────────────────────────────────────────────── Ctrl+C: stop safely ──"}, "pool at 80 x 25");
	requireScreen(Display::top(twelveState(), 120, 30), {
		"┌─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┐",
		"│ waveMiner 1.0.0  /  RIECOIN  /  POOL                                                MINING  1 GPU STOPPED   0:25:10 │",
		"│ Pool pool.example.org:2005   Connection AUTHORIZED 0:25:08   Block 2,647,404   Difficulty 1181.6   Primorial 617#   │",
		"└─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┘",
		"┌───── Speed ──────┐┌ Average, 10 min ─┐┌───── PRP/s ──────┐┌─── Blocks/day ───┐┌──── RIC/day ─────┐┌─────── r ───────┐",
		"│    3.672M c/s    ││    3.621M c/s    ││   3.900M PRP/s   ││      221.1       ││       1382       ││      19.74      │",
		"└──────────────────┘└──────────────────┘└──────────────────┘└──────────────────┘└──────────────────┘└─────────────────┘",
		"┌ GPU ──────── c/s  Temp ─── Shares ───┬ GPU ──────── c/s  Temp ─── Shares ───┬ GPU ──────── c/s  Temp ─── Shares ────┐",
		"│  0 5700 XT  236k 66/83 174W   830    │  4 5700 XT  237k 66/87 178W   839    │  8 9070 XT  506k 60/77 286W 1,790     │",
		"│  1 5700 XT  237k 67/84 175W   837    │  5 5700 XT  236k 79/97 181W   832    │  9 9070 XT  504k 61/78 287W 1,801     │",
		"│  2 5700 XT  238k 68/85 176W   844    │  6 5700 XT  stopped: data errors     │ 10 9070 XT  503k 62/79 288W 1,812     │",
		"│  3 5700 XT  236k 69/86 177W   832    │  7 5700 XT  237k 69/85 176W   841  1 │ 11 9070 XT  502k 63/80 289W 1,823     │",
		"└─ Blocks found 1, expected 2.76 ──────┴──────────────────────────────────────┴───────────────────────────────────────┘",
		"┌─ SHARES ────────────────────────── This run ─────────── Last 5 min ───────────── Last 1 h ──────────── Last 24 h ───┐",
		"│ Accepted                             6,706                  1,332                  6,706*                 6,706*    │",
		"│ Rejected                                 1                      0                      1*                     1*    │",
		"│ Stale                                    3                      1                      3*                     3*    │",
		"│ By length  5 of 7 6,530  6 of 7 175  7 of 7 1     r from shares (s+2)/2  19.7 +/-8%     Expected r for 2^33  20.10  │",
		"└─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┘",
		"┌─ r PER MEMBER, TUPLES BY LENGTH ────────────────────────────────────────────────────────────────────────────────────┐",
		"│ r per member      n 19.59      n+2 19.58    n+6 20.08    n+8 19.60    n+12 22.57   n+18 -       n+20 -              │",
		"│ Tuples by length  1: 122M      2: 6.22M     3: 311k      4: 15.9k     5: 806       6: 41        7: 1                │",
		"└─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┘",
		"── EVENTS ────────────────────────────────────────────────────────────────────────────────────── Ctrl+C: stop safely ──"}, "12 GPUs at 120 x 30");
	requireScreen(Display::top(soloState(), 120, 30), {
		"┌─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┐",
		"│ waveMiner 1.0.0  /  RIECOIN  /  SOLO                                                            MINING   1d 4:10:05 │",
		"│ Node 127.0.0.1:28332       Connection CONNECTED       Block 2,647,404       Difficulty 1181.6       Primorial 617#  │",
		"└─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┘",
		"┌───── Speed ──────┐┌ Average, 10 min ─┐┌───── PRP/s ──────┐┌─── Blocks/day ───┐┌──── RIC/day ─────┐┌─────── r ───────┐",
		"│    742.0k c/s    ││    738.5k c/s    ││   788.0k PRP/s   ││       45.1       ││       282        ││      19.62      │",
		"└──────────────────┘└──────────────────┘└──────────────────┘└──────────────────┘└──────────────────┘└─────────────────┘",
		"┌ GPU ──────── c/s  Temp ─── Blocks ───┬ GPU ──────── c/s  Temp ─── Blocks ───────────────────────────────────────────┐",
		"│  0 9070 XT  506k 61/78 288W    37    │  1 5700 XT  236k 68/96 176W    15                                            │",
		"└──────────────────────────────────────┴──────────────────────────────────────────────────────────────────────────────┘",
		"┌─ BLOCKS ────────────────────────── This run ───────────── Last 1 h ──────────── Last 24 h ───────────── Last 7 d ───┐",
		"│ Found                                   52                      2                     47                     52*    │",
		"│ Expected                              52.9                    1.9                   45.1                   52.9*    │",
		"│ Orphaned                                 1                      0                      1                      1*    │",
		"│ Stale                                    2                      0                      2                      2*    │",
		"│ Rejected                                 0                      0                      0                      0*    │",
		"└─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┘",
		"┌─ r PER MEMBER, TUPLES BY LENGTH ────────────────────────────────────────────────────────────────────────────────────┐",
		"│ r per member      n 19.59      n+2 19.58    n+6 20.08    n+8 19.60    n+12 22.57   n+18 -       n+20 -              │",
		"│ Tuples by length  1: 6.84G     2: 347M      3: 17.4M     4: 885k      5: 45.1k     6: 2.29k     7: 124              │",
		"└─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┘",
		"── EVENTS ────────────────────────────────────────────────────────────────────────────────────── Ctrl+C: stop safely ──"}, "solo at 120 x 30");
	requireScreen(Display::top(benchmarkState(), 120, 30), {
		"┌─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┐",
		"│ waveMiner 1.0.0  /  RIECOIN  /  BENCHMARK                                                   RUNNING   4:00 of 10:00 │",
		"│ Difficulty 1152          Primorial 743#          Block interval 150 s          Block 2          Positions 1.14G/s   │",
		"└─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┘",
		"┌───── Speed ──────┐┌─ Average, 4 min ─┐┌───── PRP/s ──────┐┌─── Blocks/day ───┐┌─── Shares/day ───┐┌─────── r ───────┐",
		"│    198.6k c/s    ││    199.4k c/s    ││   210.9k PRP/s   ││       15.4       ││      54.9k       ││      19.63      │",
		"└──────────────────┘└──────────────────┘└──────────────────┘└──────────────────┘└──────────────────┘└─────────────────┘",
		"┌ GPU ──────── c/s  Temp ─── Blocks ──────────────────────────────────────────────────────────────────────────────────┐",
		"│  0 5700 XT  199k 66/83 183W     0                                                                                   │",
		"└─ Blocks found 0, expected 0.04 ─────────────────────────────────────────────────────────────────────────────────────┘",
		"┌─ r PER MEMBER, TUPLES BY LENGTH ────────────────────────────────────────────────────────────────────────────────────┐",
		"│ r per member      n 19.59      n+2 19.58    n+6 20.08    n+8 19.60    n+12 22.57   n+18 -       n+20 -              │",
		"│ Tuples by length  1: 2.43M     2: 124k      3: 6.20k     4: 315       5: 10        6: 0         7: 0                │",
		"└─────────────────────────────────────────────────────────────────────────────────────────────────────────────────────┘",
		"── EVENTS ─────────────────────────────────────────────────────────────────────────────────────── Ctrl+C: stop early ──"}, "benchmark at 120 x 30");
	// At 80 x 40, a row has 2 GPUs. The box with the r of each member has short labels, 1 decimal, and columns that are
	// only as wide as their texts.
	requireScreen(Display::top(twelveState(), 80, 40), {
		"┌─────────────────────────────────────────────────────────────────────────────┐",
		"│ waveMiner 1.0.0  /  RIECOIN  /  POOL        MINING  1 GPU STOPPED   0:25:10 │",
		"│ pool.example.org:2005 AUTHORIZED     Block 2,647,404     Difficulty 1181.6  │",
		"└─────────────────────────────────────────────────────────────────────────────┘",
		"┌── Speed ───┐┌─ Avg 10m ─┐┌── PRP/s ──┐┌ Blocks/d ─┐┌─ RIC/day ─┐┌──── r ────┐",
		"│ 3.672M c/s ││3.621M c/s ││  3.900M   ││   221.1   ││   1382    ││   19.74   │",
		"└────────────┘└───────────┘└───────────┘└───────────┘└───────────┘└───────────┘",
		"┌ GPU ──────── c/s  Temp ─── Shares ───┬ GPU ──────── c/s  Temp ─── Shares ───┐",
		"│  0 5700 XT  236k 66/83 174W   830    │  6 5700 XT  stopped: data errors     │",
		"│  1 5700 XT  237k 67/84 175W   837    │  7 5700 XT  237k 69/85 176W   841  1 │",
		"│  2 5700 XT  238k 68/85 176W   844    │  8 9070 XT  506k 60/77 286W 1,790    │",
		"│  3 5700 XT  236k 69/86 177W   832    │  9 9070 XT  504k 61/78 287W 1,801    │",
		"│  4 5700 XT  237k 66/87 178W   839    │ 10 9070 XT  503k 62/79 288W 1,812    │",
		"│  5 5700 XT  236k 79/97 181W   832    │ 11 9070 XT  502k 63/80 289W 1,823    │",
		"└─ Blocks found 1, expected 2.76 ──────┴──────────────────────────────────────┘",
		"┌─ SHARES ─────────────── This run ── Last 5 min ──── Last 1 h ─── Last 24 h ─┐",
		"│ Accepted                  6,706         1,332         6,706*        6,706*  │",
		"│ Rejected                      1             0             1*            1*  │",
		"│ Stale                         3             1             3*            3*  │",
		"│ By length 5/7 6,530  6/7 175  7/7 1    r from shares 19.7    Expected 20.10 │",
		"└─────────────────────────────────────────────────────────────────────────────┘",
		"┌─ r PER MEMBER, TUPLES BY LENGTH ────────────────────────────────────────────┐",
		"│ r       n 19.6   n+2 19.6  n+6 20.1  n+8 19.6  n+12 22.6  n+18 -  n+20 -    │",
		"│ Tuples  1: 122M  2: 6.22M  3: 311k   4: 15.9k  5: 806     6: 41   7: 1      │",
		"└─────────────────────────────────────────────────────────────────────────────┘",
		"── EVENTS ────────────────────────────────────────────── Ctrl+C: stop safely ──"}, "12 GPUs at 80 x 40");
	// The colors:
	// - A temperature is cyan below 65 °C, amber up to 95 °C, and red above 95 °C.
	// - A stopped GPU is red.
	// - The counts have the color of their row.
	// - The r of a member is cyan if its deviation is less than 2%, and gray if it is not.
	// - The header and the borders have their own colors.
	const auto twelve(Display::top(twelveState(), 120, 30));
	require(contains(twelve[1], "\x1b[0;92mMINING"s) && contains(twelve[1], "\x1b[0;33m1 GPU STOPPED"s) && contains(twelve[1], "\x1b[0;1;96mwaveMiner \x1b[0;90m1.0.0"s) && contains(twelve[1], "\x1b[0;1;97mPOOL"s), "header colors: "s + twelve[1]);
	require(contains(twelve[9], "\x1b[0;33m79\x1b[0m/\x1b[0;91m97"s) && contains(twelve[8], "\x1b[0;96m506k 60\x1b[0m/\x1b[0;33m77"s) && contains(twelve[8], "\x1b[0;33m66\x1b[0m/\x1b[0;33m83"s), "temperatures blue, amber, red: "s + twelve[8] + twelve[9]);
	require(contains(twelve[9], "\x1b[0;33m1 5700 XT"s) && contains(twelve[9], "\x1b[0;91m9 9070 XT"s) && contains(twelve[8], "\x1b[0m0 5700 XT"s), "a card's r 5% above the expected: amber, 10%: red: "s + twelve[9]);
	Display::State early(twelveState());
	early.rCheck.reset();
	early.rCheckSixes = 17;
	require(contains(screen(Display::top(early, 120, 30)), "r from shares (s+2)/2  17/100 6-shares"s) && contains(screen(Display::top(early, 80, 40)), "r from shares 17/100"s) && contains(screen(Display::top(early, 80, 40)), "Expected 20.10"s), "fewer than 100 6-shares: their count");
	require(contains(twelve[10], "\x1b[0;91mstopped: data errors"s) && contains(twelve[8], "\x1b[0;96m236k"s), "a stopped GPU red");
	require(contains(twelve[11], "841  \x1b[0;91m1"s) && !contains(twelve[8], "\x1b[0;91m"s), "a GPU's rejected shares red after its shares, none if none: "s + twelve[11]);
	require(contains(twelve[14], "\x1b[0;92mAccepted"s) && contains(twelve[15], "\x1b[0;91mRejected"s) && contains(twelve[16], "\x1b[0;33mStale"s) && contains(twelve[14], "\x1b[0;90m*"s), "count colors");
	require(contains(twelve[20], "\x1b[0;90mn \x1b[0;96m19.59"s) && contains(twelve[20], "\x1b[0;90mn+8 19.60"s), "r colors: "s + twelve[20]);
	require(twelve[0].rfind("\x1b[0m\x1b(0\x1b[0;36ml"s, 0) == 0 && twelve[7].rfind("\x1b[0m\x1b(0\x1b[0;90ml"s, 0) == 0, "border colors");
	Display::State hot(poolState());
	hot.gpus[0].hotspot = 105.;
	require(contains(screen(Display::top(hot, 120, 30)), "  0 5700 XT  236k   105 176W"s) && contains(Display::top(hot, 120, 30)[8], "\x1b[0;91m105"s), "a GPU at 105 C red, its hotspot alone");
	hot.gpus[0].hotspot.reset();
	hot.gpus[0].power.reset();
	hot.gpus[0].found = 123456;
	require(contains(screen(Display::top(hot, 120, 30)), "  0 5700 XT  236k  68/-    -  123k"s), "a missing hotspot and power, a large count");
	Display::State young(poolState());
	young.averageSeconds = 35.2;
	require(contains(screen(Display::top(young, 120, 30)), "─ Average, 35 s ─"s) && contains(screen(Display::top(young, 80, 25)), "─ Avg 35s ─"s), "the average over its window so far");
	young.averageCandidatesPerSecond.reset();
	require(contains(screen(Display::top(young, 120, 30)), "┌──── Average ─────┐"s) && contains(screen(Display::top(young, 120, 30)), "│        -         │"s), "no average before the first refresh");
}

// Tests all sizes. The rows must be shorter than the window, and their sequences must be closed. If the window is not
// high enough, the box with the r of each member is left out first. The box SHARES or BLOCKS is left out next. If the
// window is still too low, or if it has fewer than 80 columns, there is no dashboard.
static void sizes() {
	std::vector<Display::State> states{poolState(), soloState(), benchmarkState()};
	Display::State search(benchmarkState());
	search.mode = "Search"s;
	search.found = "Tuples"s;
	search.blocksFound = 3;
	states.push_back(search);
	const Display::State twelve(twelveState());
	for (const size_t gpus : {0, 1, 2, 12, 16}) {
		for (auto state : states) {
			state.gpus.clear();
			for (size_t i(0) ; i < gpus ; i++) {
				state.gpus.push_back(twelve.gpus[i % 12]);
				state.gpus.back().number = i;
			}
			std::vector<std::pair<size_t, size_t>> windows; // All widths at 4 heights, and all heights at 8 widths
			for (size_t width(0) ; width <= 250 ; width++) {
				for (const size_t height : {16, 25, 40, 60}) windows.push_back({width, height});
			}
			for (size_t height(0) ; height <= 60 ; height++) {
				for (const size_t width : {79, 80, 99, 100, 119, 120, 160, 250}) windows.push_back({width, height});
			}
			for (const auto &[width, height] : windows) {
				{
					const auto rows(Display::top(state, width, height));
					const std::string what(state.mode + " with "s + std::to_string(gpus) + " GPUs at "s + std::to_string(width) + " x "s + std::to_string(height));
					const size_t perRow(width < 80 ? 1 : std::max<size_t>(1, std::min<size_t>(gpus, (width - 1 - 4 + 3)/39))), gpuRows(gpus ? (gpus + perRow - 1)/perRow : 0);
					const size_t base(10 + gpuRows), box(state.mode == "Pool" ? 6 : state.mode == "Solo" ? 7 : 0);
					if (width < 80 || base + 6 > height) {
						require(rows.empty(), what + ": a dashboard in a window too small");
						continue;
					}
					const size_t expected(base + box + 4 + 6 <= height ? base + box + 4 : base + box + 6 <= height ? base + box : base);
					require(rows.size() == expected, what + ": "s + std::to_string(rows.size()) + " rows instead of "s + std::to_string(expected));
					std::string text;
					for (const auto &row : rows) text += checkRow(row, width, what) + "\n"s;
					require(contains(text, "r PER MEMBER"s) == (expected == base + box + 4), what + ": the r per member box");
					require(box == 0 || contains(text, state.mode == "Pool" ? "SHARES"s : "BLOCKS"s) == (expected >= base + box), what + ": the SHARES or BLOCKS box");
					require(shown(rows.back()).rfind("── EVENTS ─"s, 0) == 0, what + ": the events' title last");
				}
			}
		}
	}
	// Tests common sizes with 80, 100, 120 and 160 columns and 25, 30 and 40 rows, for 1, 2, 12 and 16 GPUs. A row has
	// 2 GPUs up to 114 columns, 3 GPUs up to 151 columns, and 4 GPUs in wider windows.
	for (const size_t gpus : {1, 2, 12, 16}) {
		Display::State state(twelveState());
		state.gpus.clear();
		for (size_t i(0) ; i < gpus ; i++) {
			state.gpus.push_back(twelve.gpus[i % 12]);
			state.gpus.back().number = i;
		}
		for (const size_t width : {80, 100, 120, 160}) {
			const size_t perRow(std::min<size_t>(gpus, width < 115 ? 2 : width < 152 ? 3 : 4)), gpuRows((gpus + perRow - 1)/perRow);
			for (const size_t height : {25, 30, 40}) {
				const auto rows(Display::top(state, width, height));
				const std::string what(std::to_string(gpus) + " GPUs at "s + std::to_string(width) + " x "s + std::to_string(height));
				require(rows.empty() == (10 + gpuRows + 6 > height), what + ": shown when the window allows it"s);
				if (rows.empty()) continue;
				const std::string text(screen(rows));
				require(contains(text, "SHARES"s) == (16 + gpuRows + 6 <= height) && contains(text, "r PER MEMBER"s) == (20 + gpuRows + 6 <= height), what + ": boxes");
				require(static_cast<size_t>(std::count(text.begin(), text.end(), '\n')) == rows.size() && contains(text, (gpus > perRow ? "│ "s : "│  "s) + std::to_string(gpus - 1) + " "s), what + ": the last GPU");
			}
		}
	}
	Display::State sixteen(twelveState());
	for (uint16_t i(12) ; i < 16 ; i++) {
		sixteen.gpus.push_back(sixteen.gpus[i - 8]);
		sixteen.gpus.back().number = i;
	}
	const auto at160(screen(Display::top(sixteen, 160, 40)));
	require(contains(at160, "│  0 5700 XT  236k 66/83 174W   830    │  4 5700 XT"s) && contains(at160, "│ 12 5700 XT"s), "4 entries a row at 160 columns, numbered down each column:\n"s + at160);
	// Without data, the dashboard shows "-".
	Display::State empty;
	empty.version = "waveMiner 1.0.0"s;
	empty.mode = "Pool"s;
	empty.server = "pool.example.org:2005"s;
	empty.status = "CONNECTING"s;
	empty.connection = "CONNECTING"s;
	empty.gpus.push_back(Display::GPU{});
	empty.gpus.back().name = "RX 5700 XT"s;
	const auto start(screen(Display::top(empty, 120, 40)));
	require(contains(start, "│        -         │"s) && contains(start, "│  0 5700 XT     -     -    -     0"s) && contains(start, "Block -"s) && contains(start, "Difficulty -"s) && contains(start, "By length  -"s) && contains(start, "r from shares (s+2)/2  -"s) && contains(start, "Expected -"s), "unknown values:\n"s + start);
	require(contains(Display::top(empty, 100, 40)[1], "\x1b[0;33mCONNECTING"s), "connecting in yellow");
	empty.status = empty.connection = "DISCONNECTED"s;
	require(contains(Display::top(empty, 100, 40)[1], "\x1b[0;91mDISCONNECTED"s) && contains(Display::top(empty, 100, 40)[2], "\x1b[0;91mDISCONNECTED"s), "disconnected in red");
}

// Tests the console with a fake window. This includes plain lines, the dashboard with its scroll region and clocks, and
// a change to a window that is too narrow and back. It also includes a redirected output, RawOutput and the end.
static void console() {
	std::ostringstream out;
	std::optional<std::pair<size_t, size_t>> window(std::make_pair(120, 40));
	Display display(out, [&window]() {return window;});
	const auto take([&out]() {
		const std::string text(out.str());
		out.str(""s);
		return text;
	});
	display.print("Startup line\n"s);
	display.print("Partial "s);
	require(take() == "Startup line\nPartial "s, "plain lines before the dashboard");
	display.print("line\n"s, MessageType::BOLD);
	require(take() == "\x1b[1mline\n\x1b[0m"s, "plain bold line");
	display.print("[Oct 26 15:52:05.3]"s);
	display.print(" Block 2647404\n"s);
	display.printPlain("[Oct 26 15:52:05.3] 236k c/s\n"s);
	display.printPlain("\tPool: 6 accepted\n"s, MessageType::BOLD);
	require(take() == "[Oct 26 15:52:05.3] Block 2647404\n[Oct 26 15:52:05.3] 236k c/s\n\x1b[1m\tPool: 6 accepted\n\x1b[0m"s, "plain lines as before, with their timestamps");
	Display::State state(poolState());
	const auto rows(Display::top(state, 120, 40));
	display.show(state);
	std::string text(take());
	require(!display.plain(), "the dashboard shows in a large window");
	require(text.rfind("\x1b[r\x1b[2J\x1b" "7\x1b[1;1H"s + rows[0] + "\x1b[K"s, 0) == 0, "the dashboard drawn from the first row: "s + text);
	require(contains(text, "\x1b" "8\x1b[" + std::to_string(rows.size() + 1) + ";40r\x1b[40;1H\nStartup line\nPartial \x1b[1mline\x1b[0m\nBlock 2647404"s) && !contains(text, "c/s\n"s) && !contains(text, "Pool:"s),
	    "scroll region below the dashboard, last lines refilled without their timestamps nor the plain ones: "s + text);
	display.print("[Oct 26 15:52:06.0] Share accepted: GPU 1, 6 of 7\n"s, MessageType::SUCCESS);
	require(take() == "\n\x1b[1m\x1b[32mShare accepted: GPU 1, 6 of 7\x1b[0m"s, "a line at the bottom of the events, without its timestamp");
	display.print("[0:00:02:00.2]"s);
	require(take().empty(), "a partial line waits for its end");
	display.print(" Block 2412345\n"s);
	require(take() == "\nBlock 2412345"s, "the whole line once ended, without its timestamp");
	display.printPlain("[Oct 26 15:52:06.0] Share accepted: GPU 0, 5 of 7\n"s, MessageType::DIM);
	display.print("[Oct 26 15:52:06.1] Share accepted: GPU 0, 6 of 7\n"s, MessageType::HIGHLIGHT);
	require(take() == "\n\x1b[96mShare accepted: GPU 0, 6 of 7\x1b[0m"s, "the shorter shares left out, one prime short of a block in the values' color");
	display.printPlain("[Oct 26 15:52:06.0] Average over 2.0 min: 236k c/s\n"s, MessageType::BOLD);
	require(take().empty(), "plain lines left out with the dashboard");
	state.height = 2647405;
	display.show(state);
	text = take();
	require(text == "\x1b" "7\x1b[3;1H"s + Display::top(state, 120, 40)[2] + "\x1b[K\x1b" "8"s, "a refresh redraws the rows that changed: "s + text);
	display.show(state);
	require(take().empty(), "nothing changed, nothing drawn");
	std::this_thread::sleep_for(std::chrono::milliseconds(1100));
	display.check();
	text = take();
	require(text.rfind("\x1b" "7\x1b[2;1H"s, 0) == 0 && contains(text, "3:12:41"s) && contains(text, "AUTHORIZED \x1b[0;90m3:12:39"s) && !contains(text, "\x1b[5;1H"s), "the clocks run every second: "s + text);
	window = std::make_pair(79, 40);
	display.show(state);
	require(take() == "\x1b[r\x1b(B\x1b[0m\x1b[40;1H\n"s && display.plain(), "too few columns: back to plain lines, ASCII mode and the default style");
	display.print("[Oct 26 15:52:07.0] Plain again\n"s);
	display.printPlain("\tr per member: n 19.62\n"s);
	require(take() == "[Oct 26 15:52:07.0] Plain again\n\tr per member: n 19.62\n"s, "plain lines after leaving, with their timestamps");
	window = std::make_pair(100, 16);
	display.show(state);
	require(take().empty() && display.plain(), "too few rows: plain lines");
	window = std::make_pair(100, 17);
	display.show(state);
	require(!display.plain() && contains(take(), "\x1b[12;17r"s), "the header, tiles, GPU section and title with 6 rows of events");
	window = std::make_pair(160, 40);
	std::this_thread::sleep_for(std::chrono::milliseconds(1100));
	display.check();
	text = take();
	require(!display.plain() && contains(text, "\x1b[2J"s) && contains(text, "\x1b[" + std::to_string(Display::top(state, 160, 40).size() + 1) + ";40r"s) && contains(text, "\nBlock 2412345\n\x1b[96mShare accepted: GPU 0, 6 of 7\x1b[0m\nPlain again"s) && !contains(text, "r per member: n"s),
	    "a larger window found by check, the events refilled: "s + text);
	display.check();
	require(take().empty(), "check waits a second between reads");
	display.end();
	require(take() == "\x1b[r\x1b(B\x1b[0m\x1b[40;1H\n"s && display.plain(), "the end resets the scroll region, ASCII mode and the style");
	display.show(state);
	display.print("After the end\n"s);
	require(take() == "After the end\n"s && display.plain(), "plain lines for good after the end");

	std::ostringstream redirected;
	Display file(redirected, []() {return std::optional<std::pair<size_t, size_t>>();});
	file.show(state);
	file.print("Line\n"s);
	require(redirected.str() == "Line\n"s && file.plain(), "redirected output: plain lines");
	std::ostringstream raw;
	Display rawDisplay(raw, []() {return std::optional<std::pair<size_t, size_t>>(std::make_pair(200, 60));});
	rawDisplay.setRaw(true);
	rawDisplay.show(state);
	rawDisplay.print("Line\n"s, MessageType::WARNING);
	require(raw.str() == "Line\n"s && rawDisplay.plain(), "RawOutput: plain lines without colors");
}

// The events must not contain timestamps. The test uses the timestamps of the clock and of the benchmark, a short
// timestamp, and timestamps before and after colors. The colors and other texts in brackets must stay.
static void timestamps() {
	const std::vector<std::pair<std::string, std::string>> lines{
		{"[Oct 26 15:52:05.3] Block 2647404, average 148.6 s"s, "Block 2647404, average 148.6 s"s},
		{"[0:00:02:00.2] Block 2, difficulty 1152.000000"s, "Block 2, difficulty 1152.000000"s},
		{"[15:52:05] Share accepted: GPU 0, 6 of 7"s, "Share accepted: GPU 0, 6 of 7"s},
		{"\x1b[1m\x1b[33m[Oct 26 15:52:05.3] GPU 0 stopped: data errors\x1b[0m"s, "\x1b[1m\x1b[33mGPU 0 stopped: data errors\x1b[0m"s},
		{"[Oct 26 15:52:05.3]\x1b[1m Started mining\x1b[0m"s, "\x1b[1mStarted mining\x1b[0m"s},
		{"[Oct 26 15:52:05.3]"s, ""s},
		{"[GPU 0] no time"s, "[GPU 0] no time"s},
		{"[1:2] almost"s, ""s + "almost"s},
		{"[a:b] letters"s, "[a:b] letters"s},
		{"\tPrimorial 743# (1029 bits)"s, "\tPrimorial 743# (1029 bits)"s},
		{"Base prime: 123"s, "Base prime: 123"s},
		{"[Oct 26 15:52:05.3]Text"s, "Text"s}};
	for (const auto &[line, expected] : lines)
		require(Display::withoutTimestamp(line) == expected, "without the timestamp: "s + line + " -> "s + Display::withoutTimestamp(line));
}

// With AsciiBorders, the screen is the same, but with + - | and without line drawing mode.
static void asciiBorders() {
	const auto rows(Display::top(soloState(), 80, 40, true));
	for (const auto &row : rows) {
		checkRow(row, 80, "AsciiBorders"s);
		require(!contains(row, "\x1b(0"s) && !contains(row, "\x1b(B"s), "AsciiBorders without line drawing mode: "s + row);
	}
	requireScreen(rows, {
		"+-----------------------------------------------------------------------------+",
		"| waveMiner 1.0.0  /  RIECOIN  /  SOLO                    MINING   1d 4:10:05 |",
		"| 127.0.0.1:28332 CONNECTED         Block 2,647,404         Difficulty 1181.6 |",
		"+-----------------------------------------------------------------------------+",
		"+-- Speed ---++- Avg 10m -++-- PRP/s --++ Blocks/d -++- RIC/day -++---- r ----+",
		"| 742.0k c/s ||738.5k c/s ||  788.0k   ||   45.1    ||    282    ||   19.62   |",
		"+------------++-----------++-----------++-----------++-----------++-----------+",
		"+ GPU -------- c/s  Temp --- Blocks ---+ GPU -------- c/s  Temp --- Blocks ---+",
		"|  0 9070 XT  506k 61/78 288W    37    |  1 5700 XT  236k 68/96 176W    15    |",
		"+--------------------------------------+--------------------------------------+",
		"+- BLOCKS --------------- This run ---- Last 1 h --- Last 24 h ---- Last 7 d -+",
		"| Found                        52             2            47            52*  |",
		"| Expected                   52.9           1.9          45.1          52.9*  |",
		"| Orphaned                      1             0             1             1*  |",
		"| Stale                         2             0             2             2*  |",
		"| Rejected                      0             0             0             0*  |",
		"+-----------------------------------------------------------------------------+",
		"+- r PER MEMBER, TUPLES BY LENGTH --------------------------------------------+",
		"| r       n 19.6    n+2 19.6  n+6 20.1  n+8 19.6  n+12 22.6  n+18 -    n+20 - |",
		"| Tuples  1: 6.84G  2: 347M   3: 17.4M  4: 885k   5: 45.1k   6: 2.29k  7: 124 |",
		"+-----------------------------------------------------------------------------+",
		"-- EVENTS ---------------------------------------------- Ctrl+C: stop safely --"}, "AsciiBorders at 80 x 40");
}

static void plainLines() {
	// The GPU line in plain mode
	const Display::State state(twelveState());
	std::vector<Display::GPU> gpus(state.gpus.begin() + 5, state.gpus.begin() + 9);
	gpus[0].blocksPerDay.reset();
	gpus[0].edge.reset();
	gpus[3].power.reset();
	gpus[3].blocksPerDay = 29.;
	gpus[3].rejected = 2;
	const std::string line(Display::gpuLine(gpus, "shares"s));
	require(line == "GPU 5 RX 5700 XT 236.0k c/s, collecting..., - C (97), 832 shares | GPU 6 RX 5700 XT stopped | GPU 7 RX 5700 XT 237.1k c/s, 13.6 blocks/d, 69 C (85), 841 shares (1 rejected) | GPU 8 AMD Radeon RX 9070 XT 505.6k c/s, 29 blocks/d, 60 C (77), 1790 shares (2 rejected)"s, "GPU line: "s + line);
	require(Display::duration(0.) == "0:00:00"s && Display::duration(11560.4) == "3:12:40"s && Display::duration(86400.*3. + 59.) == "3d 0:00:59"s, "durations");
}

// A window that accepts the text, or blocks each write until the test releases it.
struct FakeWindow {
	std::mutex mutex;
	std::condition_variable changed;
	bool held{false};
	std::string taken;
	void write(const ConsoleWriter::Text &text) {
		std::unique_lock<std::mutex> lock(mutex);
		changed.wait(lock, [this]() {return !held;});
		taken += text.text;
	}
	void hold(const bool hold) {
		std::lock_guard<std::mutex> lock(mutex);
		held = hold;
		changed.notify_all();
	}
	std::string text() {
		std::lock_guard<std::mutex> lock(mutex);
		return taken;
	}
};
static double seconds(const std::function<void()> &call) {
	const auto start(std::chrono::steady_clock::now());
	call();
	return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}
static void stuckWindow() {
	using namespace std::chrono_literals;
	{ // The dashboard
		FakeWindow window;
		ConsoleWriter writer([&window](const ConsoleWriter::Text &text) {window.write(text);});
		Display display(writer, []() {return std::make_optional(std::make_pair(size_t(120), size_t(40)));});
		display.show(twelveState());
		display.print("before\n"s);
		require(writer.flush() && !writer.stuck(), "a free window should take everything");
		require(contains(window.text(), "before"s), "the event before");
		window.hold(true);
		display.print("while 0\n"s); // The window blocks this write
		std::this_thread::sleep_for(ConsoleWriter::stuckAfter + 200ms);
		require(writer.stuck(), "a held window should count as stuck");
		const double waited(seconds([&display]() {
			for (int i(1) ; i <= 3000 ; i++) {
				display.print("while "s + std::to_string(i) + "\n"s);
				display.show(twelveState());
				display.check();
			}
		}));
		require(waited < 5., "mining would have waited "s + std::to_string(waited) + " s for the window"s);
		require(!contains(window.text(), "while 1\n"s), "nothing should show while the window is held");
		const size_t before(window.text().size());
		window.hold(false);
		require(writer.flush(), "the window takes the rest");
		std::this_thread::sleep_for(1100ms);
		display.print("after\n"s); // Must come after the missed events
		display.check();
		require(writer.flush() && !writer.stuck(), "the window should be free again");
		const std::string text(window.text().substr(before));
		require(contains(text, "\x1b[2J"s), "everything should be drawn again");
		const size_t last(text.find("while 3000"s)), after(text.find("after"s));
		require(contains(text, "while 2999"s) && last != std::string::npos && after != std::string::npos && last < after, "the last events should show in order");
		require(text.find("after"s, after + 1) == std::string::npos, "an event shown twice");
		display.print("then\n"s);
		require(writer.flush() && contains(window.text(), "\nthen"s), "events should show as before");
		display.end();
	}
	// With plain lines, all messages must arrive in the correct order, or a line must report the number of missing
	// messages. The exit must not wait for the window.
	{
		FakeWindow window;
		ConsoleWriter writer([&window](const ConsoleWriter::Text &text) {window.write(text);});
		Display display(writer, []() {return std::nullopt;});
		window.hold(true);
		const std::string filling(1000, '.');
		const double waited(seconds([&display, &filling]() {
			for (int i(0) ; i < 2000 ; i++) display.print(std::to_string(i) + filling + "\n"s);
		}));
		require(waited < 5., "plain lines waited "s + std::to_string(waited) + " s for the window"s);
		require(!writer.flush(), "a held window should not count as flushed");
		require(seconds([&display]() {display.end();}) < 3., "the end should not wait for a held window");
		window.hold(false);
		require(writer.flush(), "the window takes the rest");
		const std::string text(window.text());
		int shown(0);
		size_t position(0);
		while (text.compare(position, std::to_string(shown).size() + 1001, std::to_string(shown) + filling + "\n"s) == 0) {
			position += std::to_string(shown).size() + 1001;
			shown++;
		}
		require(shown > 1000 && shown < 2000, std::to_string(shown) + " plain lines shown"s);
		require(text.substr(position) == "("s + std::to_string(2000 - shown) + " messages are missing, because the window did not accept text)\n"s, "the line about the left out messages: "s + text.substr(position, 200));
	}
}

int main(int argc, char** argv) {
	if (argc == 2 && std::string(argv[1]) == "--print") {
		for (const auto &[state, size] : printed())
			std::printf("%zu x %zu (%s, %zu GPUs)\n%s\n", size.first, size.second, state.mode.c_str(), state.gpus.size(), screen(Display::top(state, size.first, size.second)).c_str());
		return 0;
	}
	try {
		screens();
		sizes();
		console();
		timestamps();
		asciiBorders();
		plainLines();
		stuckWindow();
		std::printf("PASS display: the mockups' screens, widths up to 250 and heights up to 60 with 0 to 16 GPUs, boxes left out in order, colors, VT sequences, events without timestamps nor plain-only lines, AsciiBorders, plain lines, a window that holds its output\n");
		return 0;
	} catch (const std::exception &e) {
		std::fprintf(stderr, "FAIL display: %s\n", e.what());
		return 1;
	}
}
