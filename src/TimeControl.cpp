/*
    This file is part of Leela Zero.
    Copyright (C) 2017-2019 Gian-Carlo Pascutto and contributors

    Leela Zero is free software: you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation, either version 3 of the License, or
    (at your option) any later version.

    Leela Zero is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with Leela Zero.  If not, see <http://www.gnu.org/licenses/>.

    Additional permission under GNU GPL version 3 section 7

    If you modify this Program, or any covered work, by linking or
    combining it with NVIDIA Corporation's libraries from the
    NVIDIA CUDA Toolkit and/or the NVIDIA CUDA Deep Neural
    Network library and/or the NVIDIA TensorRT inference library
    (or a modified version of those libraries), containing parts covered
    by the terms of the respective license agreement, the licensors of
    this Program grant you additional permission to convey the resulting
    work.
*/

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <memory>
#include <regex>
#include <sstream>
#include <string>

#include "TimeControl.h"

#include "GTP.h"
#include "Timing.h"
#include "Utils.h"

using namespace Utils;

namespace {
// Parse an SGF integer field — no unit conversion: the *100 to centiseconds
// and its overflow guard live in seconds_to_centis_sgf below. Rejects
// anything that std::stoi would accept but that corrupts the clocks:
//  - empty / non-numeric text (std::stoi throws std::invalid_argument)
//  - values outside int range (a silent wrap here would poison every
//    downstream check)
// A leading '-' is intentionally accepted: TM/BL/WL negatives are rejected
// by seconds_to_centis_sgf's seconds < 0 check, and OB/OW stone counts by
// make_from_text_sgf's stones < 0 check — not here.
bool sg_int_from_text(const std::string& s, int* out) {
    if (s.empty()) {
        return false;
    }
    const auto first = s.find_first_not_of(" \t\n\r\f\v");
    const auto last = s.find_last_not_of(" \t\n\r\f\v");
    if (first == std::string::npos) {
        return false;  // whitespace only
    }
    const auto body_start =
        s[first] == '+' || s[first] == '-' ? first + 1 : first;
    if (body_start > last) {
        return false;  // sign with no digits
    }
    // Only a non-digit INSIDE [body_start, last] is junk. find_first_not_of
    // returns npos when every character from body_start to the end of the
    // string is a digit — which is the normal case here, because `last`
    // already folded the trailing whitespace away, so there is no character
    // at last+1 for it to land on. Comparing the result against last+1
    // therefore rejected every clean integer ("TM[600]" -> "Bad TM in SGF"),
    // and only admitted values that carried trailing whitespace. Guard on the
    // index instead: npos (all digits to the end) or an index past `last`
    // (trailing whitespace) both pass; anything <= last is embedded junk.
    const auto first_nondigit = s.find_first_not_of("0123456789", body_start);
    if (first_nondigit != std::string::npos && first_nondigit <= last) {
        return false;
    }
    try {
        const auto value = std::stoll(s);
        if (value < std::numeric_limits<int>::min()
            || value > std::numeric_limits<int>::max()) {
            return false;
        }
        *out = static_cast<int>(value);
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

// Parse an SGF time field (seconds) into centiseconds. FF[4] types TM/BL/WL
// as Real, so decimal forms ("TM[60.0]", "TM[30.5]") are legal inputs that
// the old integer-only helper rejected with "Bad TM in SGF", failing the
// whole loadsgf (upstream LZ's std::stoi silently truncated them instead).
// Grammar (FF[4] Real): ['+'|'-'] Digit {Digit} ['.' {Digit}] [exponent],
// enforced as charset gate -> digit after optional sign -> std::stod with
// full consumption -> finite -> range; sub-centisecond fractions round to
// nearest. Junk keeps the sg_int_from_text contract (reject, no throw), and
// the seconds < 0 rejection stays: to_text_sgf writes BL/WL as non-negative
// integer seconds (see the "hardened reader" comment there), so the writer
// stays in this reader's domain.
bool seconds_to_centis_sgf(const std::string& s, int* centis) {
    const auto first = s.find_first_not_of(" \t\n\r\f\v");
    if (first == std::string::npos) {
        return false;  // empty / whitespace only
    }
    const auto last = s.find_last_not_of(" \t\n\r\f\v");
    // FF[4] Real charset only: digits, decimal point, exponent, signs. This
    // rejects hex ("0x10") and "inf"/"nan" (both of which std::stod would
    // otherwise accept) before it runs.
    for (auto i = first; i <= last; ++i) {
        const auto c = static_cast<unsigned char>(s[i]);
        if (!std::isdigit(c) && c != '.' && c != 'e' && c != 'E'
            && c != '+' && c != '-') {
            return false;
        }
    }
    // FF[4] Real starts with a digit after the optional sign: ".5" and "e5"
    // are not legal Reals even though std::stod accepts them.
    auto body_start = first;
    if (s[body_start] == '+' || s[body_start] == '-') {
        ++body_start;
    }
    if (body_start > last
        || !std::isdigit(static_cast<unsigned char>(s[body_start]))) {
        return false;
    }
    try {
        size_t pos = 0;
        const auto text = s.substr(first, last - first + 1);
        const auto seconds = std::stod(text, &pos);
        if (pos != text.size() || !std::isfinite(seconds)
            || seconds < 0.0
            || seconds > std::numeric_limits<int>::max() / 100.0) {
            return false;
        }
        *centis = static_cast<int>(std::lround(seconds * 100.0));
        return true;
    } catch (const std::exception&) {
        return false;
    }
}
}  // namespace

TimeControl::TimeControl(const int maintime, const int byotime,
                         const int byostones, const int byoperiods)
    : m_maintime(maintime),
      m_byotime(byotime),
      m_byostones(byostones),
      m_byoperiods(byoperiods) {

    reset_clocks();
}

std::string TimeControl::stones_left_to_text_sgf(const int color) const {
    auto s = std::string{};
    // We must be in byo-yomi before interpreting stones.
    if (m_inbyo[color]) {
        const auto c = color == FastBoard::BLACK ? "OB[" : "OW[";
        if (m_byostones) {
            s += c + std::to_string(m_stones_left[color]) + "]";
        } else if (m_byoperiods) {
            // KGS extension.
            s += c + std::to_string(m_periods_left[color]) + "]";
        }
    }
    return s;
}

std::string TimeControl::to_text_sgf() const {
    // Infinite-clock sentinel, same premise as get_pg_timeout_centis
    // (UCTSearch:477-479, R36): infinite is ONLY byo-time>0 with no stones
    // and no periods AND no main time either (benchmark's
    // set_timecontrol(0,1,0,0)). Without the main-time premise a real
    // Japanese unlimited-byo clock (`time_settings 300 30 0` — GTP encodes
    // unlimited periods as stones=0, periods=0, see GTP.cpp:1280) was
    // erased here: printsgf emitted NO TM/OT at all and loadsgf silently
    // turned the clock into "no clock".
    if (m_maintime <= 0 && m_byotime != 0
        && m_byostones == 0 && m_byoperiods == 0) {
        return ""; // Infinite time.
    }
    auto s = "TM[" + std::to_string(m_maintime / 100) + "]";
    if (m_byotime) {
        if (m_byostones) {
            s += "OT[" + std::to_string(m_byostones) + "/";
            s += std::to_string(m_byotime / 100) + " Canadian]";
        } else {
            // m_byoperiods == 0 legitimately reaches here now (unlimited
            // byo-yomi with main time left): emit OT[0x30 byo-yomi], which
            // make_from_text_sgf's "(\\d+)x(\\d+) byo-yomi" regex reads back
            // as the exact same config — the SGF round-trip preserves the
            // clock instead of erasing it. A negative period count is
            // unreachable (GTP handlers reject it, the SGF reader regex
            // cannot produce one), so the assert keeps teeth only for that.
            assert(m_byoperiods >= 0);
            s += "OT[" + std::to_string(m_byoperiods) + "x";
            s += std::to_string(m_byotime / 100) + " byo-yomi]";
        }
        s += stones_left_to_text_sgf(FastBoard::BLACK);
        s += stones_left_to_text_sgf(FastBoard::WHITE);
    }
    // Generously round up to avoid a remaining time of 0 triggering byo-yomi
    // to be started when the sgf is loaded. This happens because byo-yomi
    // stones have to be only written to the sgf when actually in byo-yomi
    // and this is interpreted in adjust_time() as a special case
    // that starts byo-yomi.
    // Clamp at 0: stop() subtracts the elapsed time with no floor, so a clock
    // that ran out (absolute time past the limit) or a "no clock" game
    // (time_settings 0 0 0 — in byo from the start, where none of stop()'s
    // reset branches apply) leaves m_remaining_time negative, and the
    // rounding-up above then emits BL[-29]. This fork's own reader rejects
    // negative seconds (seconds_to_centis_sgf -> "Bad BL in SGF"), so
    // printsgf -> loadsgf of our own output failed with "? cannot load
    // file". Upstream LZ parsed BL with std::stoi (accepts -29); the
    // hardened reader is deliberate, so the writer must stay in its domain.
    // The + 99 also overflows int for a maxed-out clock (GTP time_left
    // accepts up to INT_MAX/100 seconds -> 2147483600 centis), so the sum
    // runs in 64-bit — same pattern as max_time_for_move below.
    const auto to_seconds_ceil = [](const int centis) {
        return std::max(0, static_cast<int>(
                   (static_cast<long long>(centis) + 99) / 100));
    };
    const auto black_time_left = to_seconds_ceil(m_remaining_time[FastBoard::BLACK]);
    const auto white_time_left = to_seconds_ceil(m_remaining_time[FastBoard::WHITE]);
    s += "BL[" + std::to_string(black_time_left) + "]";
    s += "WL[" + std::to_string(white_time_left) + "]";
    return s;
}

std::shared_ptr<TimeControl> TimeControl::make_from_text_sgf(
    const std::string& maintime, const std::string& byoyomi,
    const std::string& black_time_left, const std::string& white_time_left,
    const std::string& black_moves_left, const std::string& white_moves_left) {
    // Everything below routes through the guarded helper: a hand-edited or
    // generator-emitted SGF with TM[]/TM[abc] must fail the *load* cleanly
    // (both call sites catch) rather than throw out of std::stoi, and a huge
    // TM must not silently wrap the clock via signed overflow.
    int maintime_centis = 0;
    if (!maintime.empty() && !seconds_to_centis_sgf(maintime, &maintime_centis)) {
        throw std::runtime_error("Bad TM in SGF: " + maintime);
    }
    auto byotime = 0;
    auto byostones = 0;
    auto byoperiods = 0;
    if (!byoyomi.empty()) {
        std::smatch m;
        const auto re_canadian = std::regex{"(\\d+)/(\\d+) Canadian"};
        const auto re_byoyomi = std::regex{"(\\d+)x(\\d+) byo-yomi"};
        // Route the captured numbers through the same guarded helpers as TM.
        // std::stoi(...) * 100 overflows (UB, no exception) for any period
        // time above 21474836, which is easy to reach by hand-editing an SGF,
        // and the range check below would then see a wrapped value.
        if (std::regex_match(byoyomi, m, re_canadian)) {
            if (!sg_int_from_text(m[1].str(), &byostones)
                || !seconds_to_centis_sgf(m[2].str(), &byotime)) {
                throw std::runtime_error("Bad OT in SGF: " + byoyomi);
            }
        } else if (std::regex_match(byoyomi, m, re_byoyomi)) {
            if (!sg_int_from_text(m[1].str(), &byoperiods)
                || !seconds_to_centis_sgf(m[2].str(), &byotime)) {
                throw std::runtime_error("Bad OT in SGF: " + byoyomi);
            }
        } else {
            // Unrecognised byo-yomi syntax: ignore it, as upstream does, so
            // SGFs with an OT variant we don't model still load.
        }
    }
    const auto timecontrol_ptr = std::make_shared<TimeControl>(
        maintime_centis, byotime, byostones, byoperiods);
    // Parse each side independently: sharing one variable silently applies
    // the later value to both.
    int black_time_centis = 0;
    int white_time_centis = 0;
    int black_stones = 0;
    int white_stones = 0;
    if (!black_time_left.empty()
        && !seconds_to_centis_sgf(black_time_left, &black_time_centis)) {
        throw std::runtime_error("Bad BL in SGF: " + black_time_left);
    }
    if (!white_time_left.empty()
        && !seconds_to_centis_sgf(white_time_left, &white_time_centis)) {
        throw std::runtime_error("Bad WL in SGF: " + white_time_left);
    }
    // OB/OW are move/period counts: reject negatives exactly like BL/WL are
    // rejected above (seconds_to_centis_sgf) and like GTP time_left does for
    // stones (GTP.cpp:1248). sg_int_from_text deliberately accepts a sign for
    // TM, so the domain check happens here per-field.
    if (!black_moves_left.empty()
        && (!sg_int_from_text(black_moves_left, &black_stones)
            || black_stones < 0)) {
        throw std::runtime_error("Bad OB in SGF: " + black_moves_left);
    }
    if (!white_moves_left.empty()
        && (!sg_int_from_text(white_moves_left, &white_stones)
            || white_stones < 0)) {
        throw std::runtime_error("Bad OW in SGF: " + white_moves_left);
    }
    if (!black_time_left.empty()) {
        timecontrol_ptr->adjust_time(FastBoard::BLACK, black_time_centis,
                                     black_stones);
    }
    if (!white_time_left.empty()) {
        timecontrol_ptr->adjust_time(FastBoard::WHITE, white_time_centis,
                                     white_stones);
    }
    // OB/OW == "0" in the byo-yomi period mode means "in byo-yomi, all
    // periods burned": stop() (:357-359) lets m_periods_left reach 0 while
    // m_inbyo stays true, and stones_left_to_text_sgf (:162-175) then writes
    // OB[0]/OW[0]. adjust_time() cannot express that state -- stones == 0
    // doubles as "not in byo" there (pachi comment above), and its "0 0"
    // reset branch re-arms full periods -- so the reload silently restored
    // "main-time phase, full periods" and the first stop() re-armed every
    // burned period: printsgf -> loadsgf lost the clock state. Restore it
    // explicitly AFTER adjust_time (the "0 0" branch above would overwrite
    // an earlier restore), behind an exact-"0" match so the empty-string
    // default (OB absent in third-party files) and any other spelling keep
    // the old behaviour. Our own writer always emits BL/WL next to OB/OW
    // (to_text_sgf :233-234), but a third-party file with OB[0] and no BL
    // reaches this restore with adjust_time skipped: m_remaining_time then
    // stays at the main-time credit from reset_clocks() and the first
    // stop()'s renewal branch (:397-399) takes over -- an underspecified
    // input with no unique correct rendering (P46-A F2). Canadian mode
    // never prints stones_left == 0 (stop() :371-374 resets it
    // immediately), so m_byostones > 0 is untouched.
    if (byoperiods > 0 && black_moves_left == "0") {
        timecontrol_ptr->m_periods_left[FastBoard::BLACK] = 0;
        timecontrol_ptr->m_inbyo[FastBoard::BLACK] = true;
    }
    if (byoperiods > 0 && white_moves_left == "0") {
        timecontrol_ptr->m_periods_left[FastBoard::WHITE] = 0;
        timecontrol_ptr->m_inbyo[FastBoard::WHITE] = true;
    }
    return timecontrol_ptr;
}

void TimeControl::reset_clocks() {
    m_remaining_time = {m_maintime, m_maintime};
    m_stones_left = {m_byostones, m_byostones};
    m_periods_left = {m_byoperiods, m_byoperiods};
    m_inbyo = {m_maintime <= 0, m_maintime <= 0};
    // A fresh clock is not running for either side.
    m_clock_running = {false, false};
    // Now that byo-yomi status is set, add time
    // back to our clocks
    if (m_inbyo[0]) {
        m_remaining_time[0] = m_byotime;
    }
    if (m_inbyo[1]) {
        m_remaining_time[1] = m_byotime;
    }
}

void TimeControl::start(const int color) {
    m_times[color] = Time();
    m_clock_running[color] = true;
}

void TimeControl::stop(const int color) {
    Time stop;
    int elapsed_centis = Time::timediff_centis(m_times[color], stop);

    assert(elapsed_centis >= 0);

    m_clock_running[color] = false;

    m_remaining_time[color] -= elapsed_centis;

    if (m_inbyo[color]) {
        if (m_byostones) {
            m_stones_left[color]--;
        } else if (m_byoperiods) {
            // Never below zero: max_time_for_move() computes
            // byo_extra = m_byotime * (m_periods_left - 1), so a negative
            // count would subtract time from the budget and make the engine
            // rush (and display_time() would print "-1 periods left").
            if (elapsed_centis > m_byotime && m_periods_left[color] > 0) {
                m_periods_left[color]--;
            }
        }
    }

    /*
        time up, entering byo yomi
    */
    if (!m_inbyo[color] && m_remaining_time[color] <= 0) {
        m_remaining_time[color] = m_byotime;
        m_stones_left[color] = m_byostones;
        m_periods_left[color] = m_byoperiods;
        m_inbyo[color] = true;
    } else if (m_inbyo[color] && m_byostones && m_stones_left[color] <= 0) {
        // reset byoyomi time and stones
        m_remaining_time[color] = m_byotime;
        m_stones_left[color] = m_byostones;
    } else if (m_inbyo[color] && m_byoperiods) {
        m_remaining_time[color] = m_byotime;
    }
}

void TimeControl::display_color_time(const int color) {
    auto rem = m_remaining_time[color] / 100; /* centiseconds to seconds */
    auto minuteDiv = std::div(rem, 60);
    auto hourDiv = std::div(minuteDiv.quot, 60);
    auto seconds = minuteDiv.rem;
    auto minutes = hourDiv.rem;
    auto hours = hourDiv.quot;
    auto name = color == 0 ? "Black" : "White";
    myprintf("%s time: %02d:%02d:%02d", name, hours, minutes, seconds);
    if (m_inbyo[color]) {
        if (m_byostones) {
            myprintf(", %d stones left", m_stones_left[color]);
        } else if (m_byoperiods) {
            myprintf(", %d period(s) of %d seconds left",
                     m_periods_left[color], m_byotime / 100);
        }
    }
    myprintf("\n");
}

void TimeControl::display_times() {
    display_color_time(FastBoard::BLACK);
    display_color_time(FastBoard::WHITE);
    myprintf("\n");
}

int TimeControl::max_time_for_move(const int boardsize, const int color,
                                   const size_t movenum) const {
    // default: no byo yomi (absolute)
    auto time_remaining = m_remaining_time[color];
    auto moves_remaining = get_moves_expected(boardsize, movenum);
    auto extra_time_per_move = 0;

    if (m_byotime != 0) {
        /*
          no periods or stones set means
          infinite time = 1 month
        */
        if (m_byostones == 0 && m_byoperiods == 0) {
            return 31 * 24 * 60 * 60 * 100;
        }

        // byo yomi and in byo yomi
        if (m_inbyo[color]) {
            if (m_byostones) {
                moves_remaining = m_stones_left[color];
            } else {
                assert(m_byoperiods);
                // Just use the byo yomi period
                time_remaining = 0;
                extra_time_per_move = m_byotime;
            }
        } else {
            /*
              byo yomi time but not in byo yomi yet
            */
            if (m_byostones) {
                int byo_extra = m_byotime / m_byostones;
                // Sum in 64-bit and clamp, same as the periods branch below:
                // both addends are unbounded ints from kgs-time_settings
                // (main time up to INT_MAX centis, byo up to INT_MAX), and an
                // overflowing sum is UB that then collapses the budget to 0
                // through the max(..., 0) below instead of staying huge.
                time_remaining = static_cast<int>(std::min<long long>(
                    static_cast<long long>(m_remaining_time[color]) + byo_extra,
                    std::numeric_limits<int>::max()));
                // Add back the guaranteed extra seconds
                extra_time_per_move = byo_extra;
            } else {
                assert(m_byoperiods);
                // Compute in 64-bit: m_byoperiods is unbounded from
                // kgs-time_settings, so m_byotime * (periods-1) can overflow
                // int (e.g. byoyomi 600 30 1000000). Clamp to INT_MAX.
                long long byo_extra = static_cast<long long>(m_byotime)
                                          * (m_periods_left[color] - 1);
                byo_extra = std::min<long long>(
                    byo_extra, std::numeric_limits<int>::max());
                // Clamp the SUM too: m_remaining_time can independently sit
                // near INT_MAX, and the raw add would overflow before the
                // cast below.
                time_remaining = static_cast<int>(std::min<long long>(
                    static_cast<long long>(m_remaining_time[color]) + byo_extra,
                    std::numeric_limits<int>::max()));
                // Add back the guaranteed extra seconds
                extra_time_per_move = m_byotime;
            }
        }
    }

    // always keep a cfg_lagbuffer_cs centisecond margin
    // for network hiccups or GUI lag
    auto base_time = std::max(time_remaining - cfg_lagbuffer_cs, 0)
                     / std::max(moves_remaining, 1);
    auto inc_time = std::max(extra_time_per_move - cfg_lagbuffer_cs, 0);

    // Sum in 64-bit and clamp: base_time and inc_time are independently
    // near INT_MAX for extreme-but-accepted clocks (e.g. kgs-time_settings
    // 21474836 21474836 1 — each field is within the GTP/SGF domain), and
    // base_time and inc_time are both int, so the raw add can overflow int
    // and produce a negative budget, which
    // get_pg_timeout_centis then reads as "no budget" and replaces with the
    // 31-day sentinel. Same pattern as the two byo_extra sums above.
    const auto budget = static_cast<long long>(base_time) + inc_time;
    return static_cast<int>(std::min<long long>(
        budget, std::numeric_limits<int>::max()));
}

void TimeControl::adjust_time(const int color, const int time,
                              const int stones) {
    m_remaining_time[color] = time;
    // From pachi: some GTP things send 0 0 at the end of main time
    if (!time && !stones) {
        m_inbyo[color] = true;
        m_remaining_time[color] = m_byotime;
        m_stones_left[color] = m_byostones;
        m_periods_left[color] = m_byoperiods;
    }
    if (stones) {
        // stones are only given in byo-yomi
        m_inbyo[color] = true;
    }
    // we must be in byo-yomi before interpreting stones
    // the previous condition guarantees we do this if != 0
    if (m_inbyo[color]) {
        if (m_byostones) {
            m_stones_left[color] = stones;
        } else if (m_byoperiods) {
            // KGS extension
            m_periods_left[color] = stones;
        }
    }
}

size_t TimeControl::opening_moves(const int boardsize) const {
    auto num_intersections = boardsize * boardsize;
    auto fast_moves = num_intersections / 6;
    return fast_moves;
}

int TimeControl::get_moves_expected(const int boardsize,
                                    const size_t movenum) const {
    auto board_div = 5;
    if (cfg_timemanage != TimeManagement::OFF) {
        // We will take early exits with time management on, so
        // it's OK to make our base time bigger.
        board_div = 9;
    }

    // Note this is constant as we play, so it's fair
    // to underestimate quite a bit.
    auto base_remaining = (boardsize * boardsize) / board_div;

    // Don't think too long in the opening.
    auto fast_moves = opening_moves(boardsize);
    if (movenum < fast_moves) {
        return (base_remaining + fast_moves) - movenum;
    } else {
        return base_remaining;
    }
}

// Returns true if we are in a time control where we
// can save up time. If not, we should not move quickly
// even if certain of our move, but plough ahead.
// NOTE (registered R35): vestigial upstream API -- this fork has no caller
// for it anywhere; the time-allocation code reads m_inbyo[]/m_byoperiods[]
// directly. Kept for upstream parity, do not wire it up without a decision.
bool TimeControl::can_accumulate_time(const int color) const {
    if (m_inbyo[color]) {
        // Cannot accumulate in Japanese byo yomi
        if (m_byoperiods) {
            return false;
        }

        // Cannot accumulate in Canadese style with
        // one move remaining in the period
        if (m_byostones && m_stones_left[color] == 1) {
            return false;
        }
    } else {
        // If there is a base time, we should expect
        // to be able to accumulate. This may be somewhat
        // of an illusion if the base time is tiny and byo
        // yomi time is big.
    }

    return true;
}
