// (c) 2026-present ziiip and contributors, GNU GPL v3 or later. See COPYRIGHT

#include "Display.hpp"
#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <sstream>
#include <streambuf>
#include <thread>
#include "Telemetry.hpp"
#ifdef _WIN32
#include <io.h>
#else
#include <csignal>
#include <poll.h>
#include <sys/ioctl.h>
#include <unistd.h>
#endif

using namespace std::string_literals;

constexpr size_t keptLines(500); // Sufficient for the highest windows
constexpr const char *saveCursor("\x1b" "7"), *restoreCursor("\x1b" "8"), *eraseLineEnd("\x1b[K"), *resetRegion("\x1b[r");
constexpr const char *lineMode("\x1b(0"), *asciiMode("\x1b(B"); // DEC Special Graphics (line drawing) and ASCII

// "655.4k": 4 significant digits with the suffix k, M, G or T. Telemetry::scaled uses 3 digits.
static std::string rate(double x) {
	constexpr const char *suffixes[] = {"", "k", "M", "G", "T"};
	size_t i(0);
	while (std::abs(x) >= 999.95 && i < 4) {
		x /= 1000.;
		i++;
	}
	std::ostringstream oss;
	if (i == 0 && x == std::floor(x))
		oss << static_cast<uint64_t>(x);
	else
		oss << std::fixed << std::setprecision(std::abs(x) < 9.9995 ? 3 : std::abs(x) < 99.995 ? 2 : 1) << x;
	return oss.str() + suffixes[i];
}
std::string Display::difficultyStr(const double difficulty) {
	std::ostringstream oss;
	oss << std::fixed << std::setprecision(difficulty == std::floor(difficulty) ? 0 : 1) << difficulty;
	return oss.str();
}
// A reading as a whole number, for example "68", or "-" if the reading is empty.
static std::string whole(const std::optional<double> &value) {
	return value ? std::to_string(std::llround(*value)) : "-"s;
}
static std::string cut(const std::string &text, const size_t columns) {
	return text.size() > columns ? text.substr(0, columns) : text;
}

std::string Display::duration(const double seconds) {
	const uint64_t s(seconds > 0. ? static_cast<uint64_t>(seconds) : 0ULL);
	std::ostringstream oss;
	if (s >= 86400ULL) oss << s/86400ULL << "d ";
	oss << (s/3600ULL) % 24ULL << ":" << std::setw(2) << std::setfill('0') << (s/60ULL) % 60ULL << ":" << std::setw(2) << s % 60ULL;
	return oss.str();
}

// "2,647,404"
static std::string thousands(const uint64_t n) {
	const std::string digits(std::to_string(n));
	std::string text;
	for (size_t i(0) ; i < digits.size() ; i++) {
		if (i > 0 && (digits.size() - i) % 3 == 0) text += ',';
		text += digits[i];
	}
	return text;
}
// A short time, "40 s" or "40s", "10 min" or "10m". The number is rounded, because a window of 10 minutes can have only
// 599.6 s.
static std::string span(const double seconds, const bool narrow) {
	return seconds < 59.5 ? std::to_string(std::lround(seconds)) + (narrow ? "s"s : " s"s) : std::to_string(std::lround(seconds/60.)) + (narrow ? "m"s : " min"s);
}
static std::string fixed(const double x, const int decimals) {
	std::ostringstream oss;
	oss << std::fixed << std::setprecision(decimals) << x;
	return oss.str();
}
// "13.6", "221.1" or "0.0123": blocks with one decimal from 1, else with 3 significant digits.
static std::string blocksStr(const double x) {
	return x >= 1. ? fixed(x, 1) : Telemetry::significant(x);
}
// "54.9", "48.1k" or "1.23M": shares with one decimal and the suffix k from 1000, and with the suffix M from a million.
static std::string sharesStr(const double x) {
	if (x < 999.95) return Telemetry::significant(x);
	if (x < 999950.) return fixed(x/1000., 1) + "k"s;
	return fixed(x/1000000., 2) + "M"s;
}
// "236k" or "1.05M": the candidates per second of a GPU, in at most 5 columns.
static std::string shortRate(const double x) {
	if (x < 999.5) return std::to_string(std::llround(x));
	if (x < 999500.) return std::to_string(std::llround(x/1000.)) + "k"s;
	return fixed(x/1000000., x < 9950000. ? 1 : 0) + "M"s;
}
// "6,448" or "12.3k": a count in at most 5 columns.
static std::string shortCount(const uint64_t n) {
	const std::string text(thousands(n));
	return text.size() <= 5 ? text : Telemetry::scaled(static_cast<double>(n));
}
// "4:00": minutes and seconds.
static std::string minutes(const double seconds) {
	const uint64_t s(seconds > 0. ? static_cast<uint64_t>(seconds) : 0ULL);
	std::ostringstream oss;
	oss << s/60ULL << ":" << std::setw(2) << std::setfill('0') << s % 60ULL;
	return oss.str();
}
static std::string padLeft(const std::string &text, const size_t columns) {
	return text.size() < columns ? std::string(columns - text.size(), ' ') + text : text;
}
static std::string padRight(const std::string &text, const size_t columns) {
	return text.size() < columns ? text + std::string(columns - text.size(), ' ') : text;
}

// The styles of the dashboard, which only use the 16 standard colors. Grey is for borders, titles and labels. Value is
// cyan. Good is green, Bad is red and Warning is amber. Frame is for the border of the header. Bold is bold white, and
// BoldValue is bold cyan.
enum Style : uint8_t {Plain, Grey, Value, Good, Bad, Warning, Frame, Bold, BoldValue};
static const char* sgr(const Style style) {
	switch (style) {
		case Grey: return "\x1b[0;90m";
		case Value: return "\x1b[0;96m";
		case Good: return "\x1b[0;92m";
		case Bad: return "\x1b[0;91m";
		case Warning: return "\x1b[0;33m";
		case Frame: return "\x1b[0;36m";
		case Bold: return "\x1b[0;1;97m";
		case BoldValue: return "\x1b[0;1;96m";
		default: return "\x1b[0m";
	}
}
using Segments = std::vector<std::pair<Style, std::string>>;
static size_t length(const Segments &segments) {
	size_t columns(0);
	for (const auto &segment : segments) columns += segment.second.size();
	return columns;
}

// The characters of the dashboard with their styles, by row. The box characters are stored as their letters in DEC
// Special Graphics (j k l m: corners, n: crossing, q: horizontal line, t u v w: tees, x: vertical line).
class Canvas {
	struct Cell {
		char c{' '};
		Style style{Plain};
		bool line{false}; // A box character
	};
	size_t _columns;
	std::vector<std::vector<Cell>> _cells;
public:
	Canvas(const size_t columns, const size_t rows) : _columns(columns), _cells(rows, std::vector<Cell>(columns)) {}
	size_t columns() const {return _columns;}
	size_t rows() const {return _cells.size();}
	// Writes a text from a column and cuts it before `end`. Returns the column after the text.
	size_t put(const size_t row, const size_t column, const std::string &text, const Style style, const size_t end = SIZE_MAX) {
		for (size_t i(0) ; i < text.size() ; i++) {
			if (row < _cells.size() && column + i < std::min(end, _columns))
				_cells[row][column + i] = {text[i], style, false};
		}
		return column + text.size();
	}
	size_t put(const size_t row, size_t column, const Segments &segments, const size_t end = SIZE_MAX) {
		for (const auto &segment : segments) column = put(row, column, segment.second, segment.first, end);
		return column;
	}
	void line(const size_t row, const size_t column, const char c, const Style style) {
		if (row < _cells.size() && column < _columns) _cells[row][column] = {c, style, true};
	}
	void box(const size_t row, const size_t column, const size_t height, const size_t width, const Style style, const std::string &title = ""s) {
		for (size_t i(1) ; i + 1 < width ; i++) {
			line(row, column + i, 'q', style);
			line(row + height - 1, column + i, 'q', style);
		}
		for (size_t i(1) ; i + 1 < height ; i++) {
			line(row + i, column, 'x', style);
			line(row + i, column + width - 1, 'x', style);
		}
		line(row, column, 'l', style);
		line(row, column + width - 1, 'k', style);
		line(row + height - 1, column, 'm', style);
		line(row + height - 1, column + width - 1, 'j', style);
		if (!title.empty()) put(row, column + 2, " "s + title + " "s, Grey, column + width - 1);
	}
	// Returns a row as VT sequences, without the spaces at its end. The box characters are in line drawing mode, or
	// they are + - | with `ascii`. The other text is in ASCII mode. The row ends in ASCII mode with the default style.
	std::string text(const size_t row, const bool ascii) const {
		const auto &cells(_cells[row]);
		size_t end(cells.size());
		while (end > 0 && cells[end - 1].c == ' ' && !cells[end - 1].line) end--;
		std::string out(sgr(Plain));
		Style style(Plain);
		bool lines(false);
		for (size_t i(0) ; i < end ; i++) {
			const Cell &cell(cells[i]);
			if (cell.line && ascii) {
				if (cell.style != style) {
					out += sgr(cell.style);
					style = cell.style;
				}
				out += cell.c == 'q' ? '-' : cell.c == 'x' ? '|' : '+';
				continue;
			}
			if (cell.line != lines) {
				out += cell.line ? lineMode : asciiMode;
				lines = cell.line;
			}
			if (cell.c != ' ' && cell.style != style) { // Spaces look the same in all styles
				out += sgr(cell.style);
				style = cell.style;
			}
			out += cell.c;
		}
		if (lines) out += asciiMode;
		return out + sgr(Plain);
	}
};

// Writes groups of segments with equal distances over `width` columns. The distance is at least 2 columns. Text beyond
// the width is cut.
static void spread(Canvas &canvas, const size_t row, size_t column, const size_t width, const std::vector<Segments> &groups) {
	size_t total(0);
	for (const auto &group : groups) total += length(group);
	const size_t gap(groups.size() > 1 && total + 2*(groups.size() - 1) < width ? (width - total)/(groups.size() - 1) : 2), end(column + width);
	for (const auto &group : groups)
		column = canvas.put(row, column, group, end) + gap;
}
static bool fits(const std::vector<Segments> &groups, const size_t width) {
	size_t total(0);
	for (const auto &group : groups) total += length(group);
	return groups.empty() || total + 2*(groups.size() - 1) <= width;
}
// The first form that fits in `width` columns, else the last form.
static const std::vector<Segments>& firstFitting(const std::vector<std::vector<Segments>> &forms, const size_t width) {
	for (const auto &form : forms) {
		if (fits(form, width)) return form;
	}
	return forms.back();
}

static Style statusStyle(const std::string &status) {
	if (status == "MINING" || status == "RUNNING" || status == "AUTHORIZED" || status == "CONNECTED") return Good;
	return status == "DISCONNECTED" ? Bad : Warning;
}
static std::string upper(std::string text) {
	std::transform(text.begin(), text.end(), text.begin(), [](unsigned char c) {return std::toupper(c);});
	return text;
}

// The header. Its first row has the name, the version, the mode, the status and the uptime. Its second row has the
// server or the values of the benchmark, the block, the difficulty and the primorial. Both rows have shorter forms for
// narrow windows.
static size_t header(Canvas &canvas, const size_t row, const Display::State &state) {
	const size_t columns(canvas.columns());
	canvas.box(row, 0, 4, columns, Frame);
	const size_t split(state.version.rfind(' '));
	const std::string name(state.version.substr(0, split)), version(split == std::string::npos ? ""s : state.version.substr(split)), mode(upper(state.mode));
	Segments right{{statusStyle(state.status), state.status}};
	const size_t stopped(std::count_if(state.gpus.begin(), state.gpus.end(), [](const Display::GPU &gpu) {return !gpu.stopped.empty();}));
	if (stopped > 0) {
		right.push_back({Plain, "  "s});
		right.push_back({Warning, std::to_string(stopped) + (stopped == 1 ? " GPU STOPPED"s : " GPUs STOPPED"s)});
	}
	right.push_back({Plain, "   "s + (state.timeLimit > 0. ? (state.timeLimit < 3600. ? minutes(state.uptime) + " of "s + minutes(state.timeLimit) : Display::duration(state.uptime) + " of "s + Display::duration(state.timeLimit)) : Display::duration(state.uptime))});
	const std::pair<Style, std::string> coin{Bold, "RIECOIN"s}, slash{Grey, "  /  "s};
	const std::vector<Segments> lefts{{{BoldValue, name}, {Grey, version}, slash, coin, slash, {Bold, mode}}, {{BoldValue, name}, slash, coin, slash, {Bold, mode}}, {coin, slash, {Bold, mode}}};
	auto left(lefts.begin());
	while (left + 1 != lefts.end() && length(*left) + 2 + length(right) > columns - 4) left++;
	canvas.put(row + 1, 2, *left, columns - 2);
	canvas.put(row + 1, std::max<size_t>(2, columns - 2 - std::min(length(right), columns - 2)), right, columns - 2);
	const auto field([](const std::string &label, const std::string &value) {return Segments{{Grey, label + " "s}, {Value, value}};});
	const Segments block(field("Block"s, state.height ? thousands(*state.height) : "-"s)), difficulty(field("Difficulty"s, state.difficulty > 0. ? Display::difficultyStr(state.difficulty) : "-"s)),
	               primorial(field("Primorial"s, state.primorial.empty() ? "-"s : state.primorial));
	std::vector<std::vector<Segments>> forms;
	if (!state.server.empty()) { // Pool and solo
		const std::string connection(state.connection.empty() ? "-"s : state.connection);
		Segments link{{Grey, "Connection "s}, {statusStyle(connection), connection}};
		if (state.connected) link.push_back({Grey, " "s + Display::duration(*state.connected)});
		forms.push_back({field(state.mode == "Pool" ? "Pool"s : "Node"s, state.server), link, block, difficulty, primorial});
		forms.push_back({{{Value, state.server + " "s}, {statusStyle(connection), connection}}, block, difficulty});
	}
	else {
		const Segments positions(field("Positions"s, state.positionsPerSecond ? Telemetry::scaled(*state.positionsPerSecond) + "/s"s : "-"s));
		if (state.mode == "Benchmark") {
			if (state.blockInterval > 0.)
				forms.push_back({difficulty, primorial, field("Block interval"s, Display::difficultyStr(state.blockInterval) + " s"s), block, positions});
			forms.push_back({difficulty, primorial, block, positions});
			forms.push_back({difficulty, block, positions});
		}
		else
			forms.push_back({difficulty, primorial, positions});
	}
	spread(canvas, row + 2, 2, columns - 4, firstFitting(forms, columns - 4));
	return row + 4;
}

// Draws tiles side by side over the whole width, with their titles in the top borders. Each item has a title, a shorter
// title and a value. If a value is too long, the tile shows only its first word, without the unit.
static size_t tiles(Canvas &canvas, const size_t row, const std::vector<std::array<std::string, 3>> &items) {
	const size_t columns(canvas.columns()), n(items.size());
	size_t x(0);
	for (size_t i(0) ; i < n ; i++) {
		const size_t width(columns/n + (i < columns % n ? 1 : 0));
		canvas.box(row, x, 3, width, Grey);
		const std::string title(items[i][0].size() + 4 > width ? items[i][1] : items[i][0]);
		const std::string value(items[i][2].size() + 2 > width ? items[i][2].substr(0, items[i][2].find(' ')) : items[i][2]);
		canvas.put(row, x + (title.size() + 2 < width ? std::max<size_t>(1, (width - title.size() - 2)/2) : 1), " "s + title + " "s, Grey, x + width - 1); // The corners stay
		canvas.put(row + 1, x + (value.size() + 2 < width ? (width - value.size())/2 : 1), value, Value, x + width - 1);
		x += width;
	}
	return row + 3;
}

// The GPU section. The entry of each GPU has 36 columns, for example " 0 5700 XT  236k 68/85 176W 6,448  2". The last
// number is the rejected results in red, if there are any. The section has as many entries side by side as the width
// permits, with 3 columns between them. The order of the GPUs is from top to bottom, and then from left to right.
constexpr size_t entryWidth(36), entryGap(3);
static size_t entriesPerRow(const size_t columns, const size_t gpus) {
	return std::max<size_t>(1, std::min(gpus, (columns - 4 + entryGap)/(entryWidth + entryGap)));
}
static size_t entryRows(const size_t columns, const size_t gpus) {
	return gpus == 0 ? 0 : (gpus + entriesPerRow(columns, gpus) - 1)/entriesPerRow(columns, gpus);
}
// The model of the GPU without "AMD", "Radeon" and "RX", cut after 8 characters.
static std::string model(const std::string &name) {
	std::istringstream words(name);
	std::string word, text;
	while (words >> word) {
		if (word != "AMD" && word != "Radeon" && word != "RX")
			text += (text.empty() ? ""s : " "s) + word;
	}
	return cut(text, 8);
}
// A short text for the reason why a GPU stopped.
static std::string shortReason(const std::string &reason) {
	if (reason.find("data error") != std::string::npos) return "data errors"s;
	if (reason.find("initialization failed") != std::string::npos) return "init failed"s;
	return reason.substr(0, reason.find_first_of(":;(,"));
}
// The color for a temperature, from the whole number of °C that the miner shows. It is cyan below 65, amber from 65 to
// 95, and red above 95.
static Style temperatureStyle(const std::optional<double> &celsius) {
	if (!celsius) return Plain;
	const long long shown(std::llround(*celsius));
	return shown > 95 ? Bad : shown < 65 ? Value : Warning;
}
static Segments gpuEntry(const Display::GPU &gpu) {
	Segments entry{{gpu.rLevel >= 2 ? Bad : gpu.rLevel == 1 ? Warning : Plain, padLeft(std::to_string(gpu.number), 2) + " "s + padRight(model(gpu.name), 8) + " "s}};
	if (!gpu.stopped.empty()) {
		entry.push_back({Bad, cut("stopped: "s + shortReason(gpu.stopped), entryWidth - 12)});
		return entry;
	}
	if (gpu.paused) {
		entry.push_back({Warning, "paused"s});
		return entry;
	}
	Segments temperature{{Plain, "-"s}}; // "68/85", or only the hotspot if this text is too long
	if (gpu.edge || gpu.hotspot) {
		temperature = {{temperatureStyle(gpu.edge), whole(gpu.edge)}, {Plain, "/"s}, {temperatureStyle(gpu.hotspot), whole(gpu.hotspot)}};
		if (whole(gpu.edge).size() + whole(gpu.hotspot).size() + 1 > 5) {
			const std::optional<double> hot(gpu.hotspot ? gpu.hotspot : gpu.edge);
			temperature = {{temperatureStyle(hot), whole(hot)}};
		}
	}
	size_t temperatureSize(0);
	for (const auto &part : temperature) temperatureSize += part.second.size();
	std::string power(gpu.power ? whole(gpu.power) + "W"s : "-"s);
	if (power.size() > 4) power.pop_back();
	entry.push_back({Value, padLeft(gpu.candidatesPerSecond ? shortRate(*gpu.candidatesPerSecond) : "-"s, 4)});
	entry.push_back({Plain, " "s});
	entry.push_back({Plain, std::string(temperatureSize < 5 ? 5 - temperatureSize : 0, ' ')});
	entry.insert(entry.end(), temperature.begin(), temperature.end());
	entry.push_back({Plain, " "s + padLeft(power, 4) + " "s});
	entry.push_back({Value, padLeft(shortCount(gpu.found), 5)});
	if (gpu.rejected > 0) entry.push_back({Bad, padLeft(gpu.rejected < 100 ? std::to_string(gpu.rejected) : "99+"s, 3)});
	return entry;
}
static size_t gpuSection(Canvas &canvas, const size_t row, const Display::State &state) {
	const size_t columns(canvas.columns()), gpus(state.gpus.size()), rows(entryRows(columns, gpus)), height(2 + rows);
	canvas.box(row, 0, height, columns, Grey);
	const size_t used(rows ? (gpus + rows - 1)/rows : 0); // The number of columns with entries
	for (size_t k(0) ; k < used ; k++) {
		const size_t x(2 + k*(entryWidth + entryGap));
		for (const auto &[word, end] : std::vector<std::pair<std::string, size_t>>{{"GPU"s, 3}, {"c/s"s, 16}, {"Temp"s, 22}, {state.found, 33}})
			canvas.put(row, x + end - word.size() - 1, " "s + word + " "s, Grey, columns - 1);
		if (k > 0) {
			const size_t separator(x - (entryGap + 1)/2);
			canvas.line(row, separator, 'w', Grey);
			for (size_t i(0) ; i < rows ; i++) canvas.line(row + 1 + i, separator, 'x', Grey);
			canvas.line(row + height - 1, separator, 'v', Grey);
		}
	}
	for (size_t n(0) ; n < gpus ; n++)
		canvas.put(row + 1 + n % rows, 2 + (n/rows)*(entryWidth + entryGap), gpuEntry(state.gpus[n]), columns - 2);
	Segments bottom;
	if (state.mode == "Search")
		bottom = {{state.blocksFound > 0 ? Good : Plain, "Tuples found "s + std::to_string(state.blocksFound)}};
	else if (state.mode != "Solo") {
		bottom = {{state.blocksFound > 0 ? Good : Plain, "Blocks found "s + std::to_string(state.blocksFound)}};
		if (state.blocksExpected) bottom.push_back({Grey, ", expected "s + Telemetry::significant(*state.blocksExpected)});
	}
	if (!bottom.empty()) {
		bottom.insert(bottom.begin(), {Grey, " "s});
		bottom.push_back({Grey, " "s});
		canvas.put(row + height - 1, 2, bottom, columns - 2);
	}
	return row + height;
}

// A box with one column for each time window and the headings in its top border. Each row has a label, a style and one
// value for each window. A "*" marks a value if the miner has mined for a shorter time than the window. An optional
// last row has the first summary that fits.
struct WindowRow {
	std::string label;
	Style style;
	std::vector<std::pair<std::string, bool>> values;
};
static size_t windowsBox(Canvas &canvas, const size_t row, const std::string &title, const std::vector<std::string> &heads, const std::vector<WindowRow> &rows, const std::vector<std::vector<Segments>> &summaries) {
	const size_t columns(canvas.columns()), height(2 + rows.size() + (summaries.empty() ? 0 : 1));
	canvas.box(row, 0, height, columns, Grey, title);
	const size_t labelWidth(columns >= 100 ? 20 : 18), columnWidth((columns - 4 - labelWidth)/heads.size());
	const auto end([&](const size_t j) {return 2 + labelWidth + (j + 1)*columnWidth;});
	for (size_t j(0) ; j < heads.size() ; j++)
		canvas.put(row, end(j) - heads[j].size() - 1, " "s + heads[j] + " "s, Grey);
	for (size_t i(0) ; i < rows.size() ; i++) {
		canvas.put(row + 1 + i, 2, rows[i].label, rows[i].style);
		for (size_t j(0) ; j < rows[i].values.size() && j < heads.size() ; j++) {
			const auto &[value, partial](rows[i].values[j]);
			canvas.put(row + 1 + i, end(j) - value.size() - 1, value, rows[i].style == Plain ? Value : rows[i].style);
			if (partial) canvas.put(row + 1 + i, end(j) - 1, "*"s, Grey);
		}
	}
	if (!summaries.empty())
		spread(canvas, row + 1 + rows.size(), 2, columns - 4, firstFitting(summaries, columns - 4));
	return row + height;
}
static size_t sharesBox(Canvas &canvas, const size_t row, const Display::State &state) {
	std::vector<WindowRow> rows{{"Accepted"s, Good, {}}, {"Rejected"s, Bad, {}}, {"Stale"s, Warning, {}}};
	for (const auto &window : state.shares) {
		rows[0].values.push_back({thousands(window.accepted), window.partial});
		rows[1].values.push_back({thousands(window.rejected), window.partial});
		rows[2].values.push_back({thousands(window.stale), window.partial});
	}
	// The summary has three parts, for example:
	// "By length  5 of 7 6,279  6 of 7 167  7 of 7 2", "r from shares (s+2)/2  19.8 +/-8%",
	// "Expected r for 2^33  19.18"
	// Below 100 shares with 6 primes, the second part shows their number, "17/100 6-shares". The shorter forms write
	// "5/7 6,279" and leave out the deviation, then the expected r, and then the r from the shares.
	std::vector<std::vector<Segments>> summaries;
	for (size_t form(0) ; form < 6 ; form++) {
		if (form == 0 && canvas.columns() < 100) continue;
		Segments lengths{{Grey, form == 0 ? "By length  "s : "By length "s}};
		const size_t target(state.shareMinimum + state.sharesByLength.size() - 1);
		for (size_t k(0) ; k < state.sharesByLength.size() ; k++) {
			lengths.push_back({Plain, (k > 0 ? "  "s : ""s) + std::to_string(state.shareMinimum + k) + (form >= 2 ? "/"s : " of "s) + std::to_string(target) + " "s});
			lengths.push_back({Value, thousands(state.sharesByLength[k])});
		}
		if (state.sharesByLength.empty()) lengths.push_back({Grey, "-"s});
		Segments check{{Grey, form == 0 ? "r from shares (s+2)/2  "s : "r from shares "s}};
		if (state.rCheck) {
			check.push_back({Value, fixed(state.rCheck->first, 1)});
			if (form < 3) check.push_back({Grey, " +/-"s + fixed(100.*state.rCheck->second, state.rCheck->second < 0.01 ? 1 : 0) + "%"s});
		}
		else if (state.rCheckSixes)
			check.push_back({Grey, std::to_string(*state.rCheckSixes) + "/100"s + (form == 0 ? " 6-shares"s : ""s)});
		else
			check.push_back({Grey, "-"s});
		const Segments expected{{Grey, form == 0 && !state.tableLimit.empty() ? "Expected r for "s + state.tableLimit + "  "s : "Expected "s}, {Value, state.expectedR ? fixed(*state.expectedR, 2) : "-"s}};
		if (form < 4)
			summaries.push_back({lengths, check, expected});
		else
			summaries.push_back(form == 4 ? std::vector<Segments>{lengths, check} : std::vector<Segments>{lengths});
	}
	return windowsBox(canvas, row, "SHARES"s, {"This run"s, "Last 5 min"s, "Last 1 h"s, "Last 24 h"s}, rows, summaries);
}
static size_t blocksBox(Canvas &canvas, const size_t row, const Display::State &state) {
	std::vector<WindowRow> rows{{"Found"s, Good, {}}, {"Expected"s, Plain, {}}, {"Orphaned"s, Warning, {}}, {"Stale"s, Warning, {}}, {"Rejected"s, Bad, {}}};
	for (const auto &window : state.blocks) {
		rows[0].values.push_back({thousands(window.found), window.partial});
		rows[1].values.push_back({window.expected ? blocksStr(*window.expected) : "-"s, window.partial});
		rows[2].values.push_back({thousands(window.orphaned), window.partial});
		rows[3].values.push_back({thousands(window.stale), window.partial});
		rows[4].values.push_back({thousands(window.rejected), window.partial});
	}
	return windowsBox(canvas, row, "BLOCKS"s, {"This run"s, "Last 1 h"s, "Last 24 h"s, "Last 7 d"s}, rows, {});
}

// Shows the r of each member ("n 19.59", in cyan if its deviation is below 2%). The tuples by length ("1: 117M") are
// below it in the same columns. At least 2 spaces are between the columns. The r has 2 decimals or 1 decimal. If this
// does not fit, the labels are shorter. If this also does not fit, each column is only as wide as its text.
static size_t membersBox(Canvas &canvas, const size_t row, const Display::State &state) {
	const size_t columns(canvas.columns()), inner(columns - 4), count(std::max(state.members.size(), state.tuples.size()));
	canvas.box(row, 0, 4, columns, Grey, "r PER MEMBER, TUPLES BY LENGTH"s);
	const auto rEntry([&state](const size_t m, const int decimals) {
		const std::string label(m < state.members.size() ? state.members[m] : "#"s + std::to_string(m));
		const bool known(m < state.memberR.size() && state.memberR[m]);
		const bool precise(known && m < state.memberDeviation.size() && state.memberDeviation[m] && *state.memberDeviation[m] < 0.02);
		return Segments{{Grey, label + " "s}, {known && precise ? Value : Grey, known ? fixed(*state.memberR[m], decimals) : "-"s}};
	});
	const auto tEntry([&state](const size_t m) {
		return Segments{{Grey, std::to_string(m + 1) + ": "s}, {Value, m < state.tuples.size() ? Telemetry::scaled(static_cast<double>(state.tuples[m])) : "-"s}};
	});
	std::vector<size_t> starts; // The start of each column
	std::string rLabel, tLabel;
	int decimals(2);
	for (const auto &[labels, places] : std::vector<std::pair<bool, int>>{{true, 2}, {true, 1}, {false, 2}, {false, 1}}) {
		const size_t labelWidth(labels ? 18 : 8), width(count ? (inner - labelWidth)/count : 0);
		bool fit(true);
		for (size_t m(0) ; m < count && fit ; m++) {
			const size_t room(m + 1 < count ? width - 2 : inner - labelWidth - m*width); // 2 spaces between the columns
			fit = length(rEntry(m, places)) <= room && length(tEntry(m)) <= room;
		}
		rLabel = labels ? "r per member"s : "r"s;
		tLabel = labels ? "Tuples by length"s : "Tuples"s;
		decimals = places;
		starts.clear();
		for (size_t m(0) ; m < count ; m++) starts.push_back(2 + labelWidth + m*width);
		if (fit) break;
		if (!labels && places == 1) { // Each column is only as wide as its text
			size_t x(2 + labelWidth);
			for (size_t m(0) ; m < count ; m++) {
				starts[m] = x;
				x += std::max(length(rEntry(m, places)), length(tEntry(m))) + 2;
			}
		}
	}
	canvas.put(row + 1, 2, rLabel, Plain, columns - 2);
	canvas.put(row + 2, 2, tLabel, Plain, columns - 2);
	for (size_t m(0) ; m < count ; m++) {
		canvas.put(row + 1, starts[m], rEntry(m, decimals), columns - 2);
		canvas.put(row + 2, starts[m], tEntry(m), columns - 2);
	}
	return row + 4;
}

// "── EVENTS ───...─── Ctrl+C: stop safely ──". The events scroll below this title.
static void eventsTitle(Canvas &canvas, const size_t row, const std::string &footer) {
	const size_t columns(canvas.columns());
	for (size_t i(0) ; i < columns ; i++) canvas.line(row, i, 'q', Grey);
	canvas.put(row, 2, " EVENTS "s, Grey);
	canvas.put(row, columns - 2 - footer.size() - 2, " "s + footer + " "s, Grey);
}

std::vector<std::string> Display::top(const State &state, const size_t width, const size_t height, const bool asciiBorders) {
	if (width < minWidth) return {};
	const size_t columns(width - 1);
	const bool pool(state.mode == "Pool"), solo(state.mode == "Solo");
	const size_t base(4 + 3 + 2 + entryRows(columns, state.gpus.size()) + 1), box(pool ? 6 : solo ? 7 : 0), members(4);
	if (base + minScrollRows > height) return {};
	const bool showBox(box > 0 && base + box + minScrollRows <= height), showMembers(base + box + members + minScrollRows <= height);
	Canvas canvas(columns, base + (showBox ? box : 0) + (showMembers ? members : 0));
	size_t row(header(canvas, 0, state));
	const auto value([](const std::optional<double> &x, const std::function<std::string(double)> &format) {return x ? format(*x) : "-"s;});
	row = tiles(canvas, row, {
		std::array<std::string, 3>{"Speed"s, "Speed"s, value(state.candidatesPerSecond, [](double x) {return rate(x) + " c/s"s;})},
		state.averageCandidatesPerSecond ? std::array<std::string, 3>{"Average, "s + span(state.averageSeconds, false), "Avg "s + span(state.averageSeconds, true), rate(*state.averageCandidatesPerSecond) + " c/s"s}
		                                 : std::array<std::string, 3>{"Average"s, "Average"s, "-"s},
		{"PRP/s"s, "PRP/s"s, value(state.testsPerSecond, [](double x) {return rate(x) + " PRP/s"s;})},
		{"Blocks/day"s, "Blocks/d"s, value(state.blocksPerDay, blocksStr)},
		pool || solo ? std::array<std::string, 3>{"RIC/day"s, "RIC/d"s, value(state.coinsPerDay, Telemetry::significant)} : std::array<std::string, 3>{"Shares/day"s, "Shares/d"s, value(state.sharesPerDay, sharesStr)},
		{"r"s, "r"s, value(state.r, [](double x) {return fixed(x, 2);})}});
	row = gpuSection(canvas, row, state);
	if (showBox) row = pool ? sharesBox(canvas, row, state) : blocksBox(canvas, row, state);
	if (showMembers) row = membersBox(canvas, row, state);
	eventsTitle(canvas, row, state.mode == "Benchmark" ? "Ctrl+C: stop early"s : "Ctrl+C: stop safely"s);
	std::vector<std::string> rows;
	for (size_t i(0) ; i < canvas.rows() ; i++) rows.push_back(canvas.text(i, asciiBorders));
	return rows;
}

std::string Display::gpuLine(const std::vector<GPU> &gpus, const std::string &found) {
	std::string line;
	for (const auto &gpu : gpus) {
		line += (line.empty() ? ""s : " | "s) + "GPU "s + std::to_string(gpu.number) + " "s + gpu.name + " "s;
		if (!gpu.stopped.empty() || gpu.paused) {
			line += gpu.stopped.empty() ? "paused"s : "stopped"s;
			continue;
		}
		line += (gpu.candidatesPerSecond ? rate(*gpu.candidatesPerSecond) : "-"s) + " c/s, "s + (gpu.blocksPerDay ? Telemetry::significant(*gpu.blocksPerDay) + " blocks/d"s : "collecting..."s);
		if (gpu.edge || gpu.hotspot)
			line += ", "s + whole(gpu.edge) + " C"s + (gpu.hotspot ? " ("s + whole(gpu.hotspot) + ")"s : ""s);
		line += ", "s + std::to_string(gpu.found) + " "s + found + (gpu.rejected > 0 ? " ("s + std::to_string(gpu.rejected) + " rejected)"s : ""s);
	}
	return line;
}

#ifdef _WIN32
#ifndef ENABLE_VIRTUAL_TERMINAL_PROCESSING
#define ENABLE_VIRTUAL_TERMINAL_PROCESSING 0x0004
#endif
static std::optional<DWORD> consoleMode; // The mode before the miner enabled VT sequences, to restore it at the end
static std::optional<DWORD> consoleInputMode; // The mode before the miner disabled Quick Edit, to restore it at the end
// In Quick Edit mode, one click in the window selects text, and Windows then blocks all output until the user presses
// Esc or Enter. Without this mode, the user can still select text with Edit, Mark in the menu of the title bar.
static void quickEditOff() {
	const HANDLE input(GetStdHandle(STD_INPUT_HANDLE));
	DWORD mode;
	if (input == INVALID_HANDLE_VALUE || !GetConsoleMode(input, &mode) || !(mode & ENABLE_QUICK_EDIT_MODE)) return;
	if (SetConsoleMode(input, (mode & ~static_cast<DWORD>(ENABLE_QUICK_EDIT_MODE)) | ENABLE_EXTENDED_FLAGS))
		consoleInputMode = mode;
}
#endif
// The columns and rows of the console window. The result is empty if the output is redirected, or if the console does
// not support VT sequences (Windows versions before 10).
static std::optional<std::pair<size_t, size_t>> consoleSize() {
#ifdef _WIN32
	const HANDLE output(GetStdHandle(STD_OUTPUT_HANDLE));
	DWORD mode;
	if (output == INVALID_HANDLE_VALUE || !GetConsoleMode(output, &mode))
		return std::nullopt;
	if (!(mode & ENABLE_VIRTUAL_TERMINAL_PROCESSING)) {
		if (!SetConsoleMode(output, mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING))
			return std::nullopt;
		if (!consoleMode) consoleMode = mode;
	}
	CONSOLE_SCREEN_BUFFER_INFO info;
	if (!GetConsoleScreenBufferInfo(output, &info))
		return std::nullopt;
	return std::make_pair(static_cast<size_t>(info.srWindow.Right - info.srWindow.Left + 1), static_cast<size_t>(info.srWindow.Bottom - info.srWindow.Top + 1));
#else
	if (!isatty(STDOUT_FILENO))
		return std::nullopt;
	const char *term(std::getenv("TERM"));
	if (term != nullptr && std::string(term) == "dumb")
		return std::nullopt;
	winsize size;
	if (ioctl(STDOUT_FILENO, TIOCGWINSZ, &size) != 0 || size.ws_col == 0 || size.ws_row == 0)
		return std::nullopt;
	return std::make_pair(static_cast<size_t>(size.ws_col), static_cast<size_t>(size.ws_row));
#endif
}

std::string Display::withoutTimestamp(const std::string &line) {
	const auto colors([&line](size_t i) { // Returns the position after the color sequences at i
		while (i + 1 < line.size() && line[i] == '\x1b' && line[i + 1] == '[') {
			const size_t end(line.find('m', i));
			if (end == std::string::npos) return line.size();
			i = end + 1;
		}
		return i;
	});
	const size_t open(colors(0)), close(line.find(']', open));
	if (open >= line.size() || line[open] != '[' || close == std::string::npos || close - open > 24) return line;
	bool time(false); // True if a colon has digits on both sides
	for (size_t i(open + 1) ; i < close ; i++) {
		const char c(line[i]);
		if (c == ':')
			time = time || (i > open + 1 && i + 1 < close && std::isdigit(static_cast<unsigned char>(line[i - 1])) && std::isdigit(static_cast<unsigned char>(line[i + 1])));
		else if (!std::isalnum(static_cast<unsigned char>(c)) && c != '.' && c != ' ')
			return line;
	}
	if (!time) return line;
	const size_t text(colors(close + 1)); // The colors between the timestamp and its space stay
	return line.substr(0, open) + line.substr(close + 1, text - close - 1) + line.substr(text < line.size() && line[text] == ' ' ? text + 1 : text);
}

// The text of a message with the colors of its type (VT sequences).
static std::string styled(const std::string &text, const MessageType &type) {
	if (text.empty() || type == MessageType::NORMAL) return text;
	const std::string style(type == MessageType::BOLD ? "\x1b[1m"s : type == MessageType::WARNING ? "\x1b[1m\x1b[33m"s : type == MessageType::SUCCESS ? "\x1b[1m\x1b[32m"s
	                      : type == MessageType::DIM ? "\x1b[90m"s : type == MessageType::HIGHLIGHT ? "\x1b[96m"s : "\x1b[1m\x1b[31m"s);
	return style + text + "\x1b[0m"s;
}

struct ConsoleWriter::State {
	std::function<void(const Text&)> write;
	std::recursive_mutex mutex; // Recursive, because the Ctrl+C handler can interrupt a put
	std::condition_variable_any changed;
	std::deque<Text> waiting;
	size_t bytes{0}, leftOut{0}; // The bytes in `waiting`, and the texts left out since the queue was full
	uint64_t written{0}; // The number of written texts
	std::optional<std::chrono::steady_clock::time_point> writing; // The start of the present write, or empty
	bool started{false}, ended{false};

	void run() {
		std::unique_lock<std::recursive_mutex> lock(mutex);
		while (true) {
			changed.wait(lock, [this]() {return !waiting.empty() || leftOut > 0 || ended;});
			Text text;
			if (!waiting.empty()) {
				text = std::move(waiting.front());
				waiting.pop_front();
				bytes -= text.text.size();
			}
			else if (leftOut > 0) {
				text.text = "("s + std::to_string(leftOut) + " messages are missing, because the window did not accept text)\n"s;
				leftOut = 0;
			}
			else
				return;
			writing = std::chrono::steady_clock::now();
			lock.unlock();
			write(text);
			lock.lock();
			writing.reset();
			written++;
			changed.notify_all();
		}
	}
};

ConsoleWriter::ConsoleWriter(const std::function<void(const Text&)> &write) : _state(std::make_shared<State>()) {_state->write = write;}

ConsoleWriter::~ConsoleWriter() {
	flush();
	std::lock_guard<std::recursive_mutex> lock(_state->mutex);
	_state->ended = true;
	_state->changed.notify_all();
}

void ConsoleWriter::put(const Text &text) {
	std::lock_guard<std::recursive_mutex> lock(_state->mutex);
	// After the first text that is left out, all texts are left out until the thread reports the gap. Thus, no text
	// appears before this report.
	if (_state->leftOut > 0 || _state->bytes + text.text.size() > maxWaiting) {
		_state->leftOut++;
		return;
	}
	_state->waiting.push_back(text);
	_state->bytes += text.text.size();
	if (!_state->started) {
		_state->started = true;
#ifndef _WIN32 // The new thread blocks all signals, because a signal handler can wait for this thread
		sigset_t all, before;
		sigfillset(&all);
		pthread_sigmask(SIG_SETMASK, &all, &before);
#endif
		std::thread([state = _state]() {state->run();}).detach();
#ifndef _WIN32
		pthread_sigmask(SIG_SETMASK, &before, nullptr);
#endif
	}
	_state->changed.notify_all();
}

bool ConsoleWriter::stuck() const {
	std::lock_guard<std::recursive_mutex> lock(_state->mutex);
	return _state->writing && std::chrono::steady_clock::now() - *_state->writing > stuckAfter;
}

bool ConsoleWriter::flush() {
	std::unique_lock<std::recursive_mutex> lock(_state->mutex);
	const auto done([this]() {return !_state->started || (_state->waiting.empty() && _state->leftOut == 0 && !_state->writing);});
	uint64_t written(_state->written);
	auto progress(std::chrono::steady_clock::now());
	while (!done()) {
		_state->changed.wait_for(lock, std::chrono::milliseconds(50));
		if (_state->written != written) {
			written = _state->written;
			progress = std::chrono::steady_clock::now();
		}
		else if (std::chrono::steady_clock::now() - progress > flushTimeout) return false;
	}
	return true;
}

// Writes directly to the file descriptor. The C and C++ streams would hold their locks while the window blocks the
// output, and the program needs these locks to exit.
static void writeConsole(const ConsoleWriter::Text &text) {
	const char *data(text.text.data());
	size_t left(text.text.size());
#ifdef _WIN32
	const HANDLE console(GetStdHandle(STD_OUTPUT_HANDLE));
	if (text.color >= 0) SetConsoleTextAttribute(console, static_cast<WORD>(text.color));
	const int descriptor(_fileno(text.error ? stderr : stdout));
	while (left > 0) {
		const int written(_write(descriptor, data, static_cast<unsigned int>(std::min<size_t>(left, 16384))));
		if (written <= 0) break;
		data += written;
		left -= static_cast<size_t>(written);
	}
	if (text.color >= 0) SetConsoleTextAttribute(console, 7);
#else
	const int descriptor(text.error ? STDERR_FILENO : STDOUT_FILENO);
	while (left > 0) {
		const ssize_t written(::write(descriptor, data, left));
		if (written < 0) {
			if (errno == EINTR) continue;
			if (errno != EAGAIN && errno != EWOULDBLOCK) break;
			pollfd ready{descriptor, POLLOUT, 0};
			poll(&ready, 1, 1000);
			continue;
		}
		data += written;
		left -= static_cast<size_t>(written);
	}
#endif
}

ConsoleWriter& ConsoleWriter::console() {
	// The writer is never deleted, because other objects write until the program ends.
	static ConsoleWriter *const writer(new ConsoleWriter(writeConsole));
	return *writer;
}

void flushConsole() {ConsoleWriter::console().flush();}

// Stores the text until the flush, and then sends it to the writer as one text.
class WriterBuffer : public std::streambuf {
	ConsoleWriter &_writer;
	std::string _text;
protected:
	int_type overflow(int_type c) override {
		if (!traits_type::eq_int_type(c, traits_type::eof())) _text += traits_type::to_char_type(c);
		return traits_type::not_eof(c);
	}
	std::streamsize xsputn(const char *text, std::streamsize size) override {
		_text.append(text, static_cast<size_t>(size));
		return size;
	}
	int sync() override {
		if (!_text.empty()) _writer.put({_text});
		_text.clear();
		return 0;
	}
public:
	explicit WriterBuffer(ConsoleWriter &writer) : _writer(writer) {}
};

Display::Display(ConsoleWriter &writer, const std::function<std::optional<std::pair<size_t, size_t>>()> &terminal)
	: _writer(&writer), _buffer(std::make_unique<WriterBuffer>(writer)), _stream(std::make_unique<std::ostream>(_buffer.get())), _out(*_stream), _terminal(terminal) {}

Display::Display() : Display(ConsoleWriter::console(), consoleSize) {
#ifdef _WIN32
	quickEditOff();
#endif
}

Display::~Display() {
	end();
	if (_writer) _writer->flush(); // Writes the lines that came after end()
}

void Display::setRaw(const bool raw) {
	std::lock_guard<std::recursive_mutex> lock(_mutex);
	_raw = raw;
	if (_raw && _top) _leave();
}

void Display::setAsciiBorders(const bool ascii) {
	std::lock_guard<std::recursive_mutex> lock(_mutex);
	_ascii = ascii;
}

bool Display::plain() const {
	std::lock_guard<std::recursive_mutex> lock(_mutex);
	return !_top;
}

void Display::print(const std::string &message, const MessageType &type) {
	std::lock_guard<std::recursive_mutex> lock(_mutex);
	if (!_top) {
		_plain(message, type);
		if (_raw) return; // The dashboard never appears
	}
	// The complete lines are stored without timestamps, to fill the events when the dashboard appears. If the dashboard
	// is visible, a line appears at the bottom of the events when it is complete.
	size_t start(0);
	while (true) {
		const size_t end(message.find('\n', start));
		_line += styled(message.substr(start, end == std::string::npos ? std::string::npos : end - start), type);
		if (end == std::string::npos) break;
		const std::string line(withoutTimestamp(_line));
		if (_top) {
			if (_missed || _stuck()) _missed = true; // The next drawing shows the line
			else _out << '\n' << line;
		}
		_lines.push_back(line);
		if (_lines.size() > keptLines) _lines.pop_front();
		_line.clear();
		start = end + 1;
	}
	if (_top) _out << std::flush;
}

void Display::printPlain(const std::string &message, const MessageType &type) {
	std::lock_guard<std::recursive_mutex> lock(_mutex);
	if (!_top) _plain(message, type);
}

void Display::_plain(const std::string &message, const MessageType &type) {
	if (_raw || _writer == nullptr)
		_out << (_raw ? message : styled(message, type)) << std::flush;
	else {
#ifdef _WIN32
		const int color(type == MessageType::BOLD ? 15 : type == MessageType::WARNING ? 14 : type == MessageType::SUCCESS ? 10
		              : type == MessageType::ERROR ? 12 : type == MessageType::DIM ? 8 : type == MessageType::HIGHLIGHT ? 11 : 7);
		_writer->put({message, color});
#else
		_writer->put({styled(message, type), -1, type == MessageType::ERROR});
#endif
	}
}

void Display::show(const State &state) {
	std::lock_guard<std::recursive_mutex> lock(_mutex);
	_state = state;
	_shown = std::chrono::steady_clock::now();
	if (_stuck()) return; // check() draws the dashboard when the window accepts text again
	_render(_raw || _ended ? std::nullopt : _terminal());
}

void Display::check() {
	std::lock_guard<std::recursive_mutex> lock(_mutex);
	if (!_state || _raw || _ended || std::chrono::steady_clock::now() - _checked < std::chrono::seconds(1)) return;
	_checked = std::chrono::steady_clock::now();
	if (_stuck()) return;
	const auto size(_terminal());
	if (_top || (size && (size->first != _width || size->second != _height)))
		_render(size);
}

void Display::end() {
	std::lock_guard<std::recursive_mutex> lock(_mutex);
	if (_ended) return;
	if (_top && _missed && !_stuck()) _render(_terminal());
	_ended = true;
	if (_top) _leave();
	if (_writer) _writer->flush(); // The console must process the VT sequences before its mode changes
#ifdef _WIN32
	if (consoleMode) SetConsoleMode(GetStdHandle(STD_OUTPUT_HANDLE), *consoleMode);
	consoleMode.reset();
	if (consoleInputMode) SetConsoleMode(GetStdHandle(STD_INPUT_HANDLE), *consoleInputMode | ENABLE_EXTENDED_FLAGS);
	consoleInputMode.reset();
#endif
}

void Display::_render(const std::optional<std::pair<size_t, size_t>> &size) {
	if (!_state) return;
	_checked = std::chrono::steady_clock::now();
	const bool resized(size && (size->first != _width || size->second != _height));
	if (size) {
		_width = size->first;
		_height = size->second;
	}
	std::vector<std::string> rows;
	if (size) {
		State state(*_state); // The times in it advance until the next state
		const double elapsed(std::chrono::duration<double>(_checked - _shown).count());
		state.uptime += elapsed;
		if (state.connected) *state.connected += elapsed;
		rows = top(state, _width, _height, _ascii);
	}
	if (rows.empty()) {
		if (_top) _leave();
		return;
	}
	if (!_top || _missed || resized || rows.size() != _drawn.size())
		_enter(rows);
	else
		_drawTop(rows);
	_out << std::flush;
}

// Clears the screen, draws the dashboard and fills the rows below it with the last event lines.
void Display::_enter(const std::vector<std::string> &rows) {
	_top = true;
	_missed = false;
	_out << resetRegion << "\x1b[2J";
	_drawn.clear();
	_drawTop(rows);
	_out << "\x1b[" << rows.size() + 1 << ";" << _height << "r" << "\x1b[" << _height << ";1H";
	const size_t shown(std::min(_lines.size(), _height - rows.size()));
	for (auto line(_lines.end() - shown) ; line != _lines.end() ; line++)
		_out << '\n' << *line;
}

// Draws the rows that changed. The cursor stays at the end of the last line, because new lines follow there.
void Display::_drawTop(const std::vector<std::string> &rows) {
	std::string text;
	for (size_t i(0) ; i < rows.size() ; i++) {
		if (i >= _drawn.size() || rows[i] != _drawn[i])
			text += "\x1b["s + std::to_string(i + 1) + ";1H"s + rows[i] + eraseLineEnd;
	}
	if (!text.empty()) _out << saveCursor << text << restoreCursor;
	_drawn = rows;
}

// The whole window scrolls again. Plain lines continue below the last line, and the dashboard scrolls out of the
// window.
void Display::_leave() {
	_top = false;
	_missed = false;
	_drawn.clear();
	_out << resetRegion << asciiMode << "\x1b[0m" << "\x1b[" << _height << ";1H\n" << _line << std::flush;
}
