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

#include "config.h"

#include <boost/algorithm/string.hpp>
#include <boost/format.hpp>
#include <algorithm>
#include <cassert>
#include <cmath>
#include <ctime>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <type_traits>
#include <utility>

#include "SGFTree.h"

#include "FullBoard.h"
#include "GTP.h"
#include "KoState.h"
#include "SGFParser.h"
#include "Utils.h"

using namespace Utils;

namespace {
// Escape a value for SGF "Text" / "SimpleText" properties, matching the
// inverse operation in SGFParser::parse_property_value (SGFParser.cpp:178-185):
// an unescaped ']' would close the property early and an unescaped '\' would
// swallow the following character. Legal input goes through unchanged.
std::string sgf_escape_text(const std::string& in) {
    std::string out;
    out.reserve(in.size() + 8);
    for (const auto ch : in) {
        if (ch == ']' || ch == '\\') {
            out.push_back('\\');
        }
        out.push_back(ch);
    }
    return out;
}
}  // namespace

const int SGFTree::EOT;

void SGFTree::init_state() {
    m_initialized = true;
    // Initialize with defaults.
    // The SGF might be missing boardsize or komi
    // which means we'll never initialize properly.
    m_state.init_game(std::min(BOARD_SIZE, 19), KOMI);
}

const KoState* SGFTree::get_state() const {
    assert(m_initialized);
    return &m_state;
}

const SGFTree* SGFTree::get_child(const size_t count) const {
    if (count < m_children.size()) {
        assert(m_initialized);
        return &(m_children[count]);
    } else {
        return nullptr;
    }
}

// This follows the entire line, and doesn't really need the intermediate
// states, just the moves. As a consequence, states that contain more than
// just moves won't have any effect.
GameState SGFTree::follow_mainline_state(const int movenum) const {
    const auto* link = this;
    // This initializes a starting state from a KoState and
    // sets up the game history.
    GameState result(get_state());

    if (m_timecontrol_ptr) {
        result.set_timecontrol(*m_timecontrol_ptr);
    }

    for (int i = 0; i <= movenum && link != nullptr; i++) {
        // root position has no associated move
        if (i != 0) {
            auto colored_move = link->get_colored_move();
            if (colored_move.first != FastBoard::INVAL) {
                // get_colored_move() only ever returns PASS or a vertex from
                // string_to_vertex(), which is range-checked against the board
                // size, so it can never be EMPTY; check the board instead.
                if (colored_move.second != FastBoard::PASS
                    && result.board.get_state(colored_move.second)
                           != FastBoard::EMPTY) {
                    // Fail loading
                    return result;
                }
                result.play_move(colored_move.first, colored_move.second);
            }
        }
        link = link->get_child(0);
    }

    return result;
}

void SGFTree::load_from_string(const std::string& gamebuff) {
    std::istringstream pstream(gamebuff);

    // loads properties with moves
    SGFParser::parse(pstream, this);

    // Reject input that produced no SGF node at all (empty file, plain text,
    // a truncated header). Without this, populate_states() silently leaves
    // m_state at the init_state() defaults and the caller answers "=" while
    // the live game has actually been replaced by an empty board with the
    // default komi. Note we may *not* require "SZ": the SGF FF[4] spec makes
    // a 19x19 board the default for Go, so legal files routinely omit both
    // GM and SZ.
    if (m_children.empty() && m_properties.empty()) {
        throw std::runtime_error("Not an SGF file");
    }

    // Set up the root state to defaults
    init_state();

    // populates the states from the moves
    // split this up in root node, achor (handicap), other nodes
    populate_states();
}

// load a single game from a file
void SGFTree::load_from_file(const std::string& filename, const int index) {
    auto gamebuff = SGFParser::chop_from_file(filename, index);

    // myprintf("Parsing: %s\n", gamebuff.c_str());

    load_from_string(gamebuff);
}

void SGFTree::populate_states() {
    // NOTE (registered R36): this method is called recursively on every child
    // (:352-364), but the GM/SZ/KM blocks below re-parse root-level properties
    // and call m_state.init_game(), i.e. a child carrying KM[] resets that
    // whole subtree (movenum -> 0, stones wiped, ko history collapsed).
    // Currently inert: SGFTree::get_state() has exactly one caller
    // (follow_mainline_state) and it always runs on the root, and
    // follow_mainline_state itself only reads the root state plus each node's
    // B/W properties. Do NOT rely on subtree states being populated; if a
    // future caller needs them, guard these blocks with an is_root flag
    // first. A child with GM[2] or SZ[13] also throws here, which fails the
    // whole loadsgf -- deliberate fail-loud, left as is.
    PropertyMap::iterator it;
    auto valid_size = false;
    auto has_handicap = false;

    // first check for go game setup in properties
    it = m_properties.find("GM");
    if (it != end(m_properties)) {
        if (it->second != "1") {
            throw std::runtime_error("SGF Game is not a Go game");
        } else {
            if (!m_properties.count("SZ")) {
                // No size, but SGF spec defines default size for Go
                m_properties.insert(std::make_pair("SZ", "19"));
                valid_size = true;
            }
        }
    }

    // board size
    it = m_properties.find("SZ");
    if (it != end(m_properties)) {
        const auto size = it->second;
        std::istringstream strm(size);
        // Initialize: a malformed value ("SZ[]", "SZ[ab]") fails the
        // extraction and would otherwise be read uninitialized (UB).
        int bsize = 0;
        strm >> bsize;
        if (bsize == BOARD_SIZE) {
            // Assume default komi in config.h if not specified
            m_state.init_game(bsize, KOMI);
            valid_size = true;
        } else {
            throw std::runtime_error("Board size not supported.");
        }
    }

    // komi
    it = m_properties.find("KM");
    if (it != end(m_properties)) {
        const auto foo = it->second;
        std::istringstream strm(foo);
        // Initialize: malformed "KM[]" would otherwise be read uninitialized.
        // Note the initializer alone is NOT enough: since C++11 a failed
        // extraction writes 0 to the target, so "KM[]"/"KM[ab]" would yield
        // komi=0, not the default. Re-assert the default on failure.
        float komi = KOMI;
        // Mirror the GTP komi guard (GTP.cpp): extraction also succeeds for
        // "nan"/"inf" (LWG 2381 strtod semantics, libstdc++ >= 11) without
        // setting failbit, and a NaN komi would poison final_score, the KM[]
        // roundtrip and the tree-reuse komi comparison. Treat non-finite
        // like any other malformed value: fall back to KOMI.
        if (!(strm >> komi) || !std::isfinite(komi)) {
            komi = KOMI;
        }
        const auto handicap = m_state.get_handicap();
        // last ditch effort: if no GM or SZ, assume 19x19 Go here
        auto bsize = 19;
        if (valid_size) {
            bsize = m_state.board.get_boardsize();
        }
        if (bsize == BOARD_SIZE) {
            m_state.init_game(bsize, komi);
            m_state.set_handicap(handicap);
        } else {
            throw std::runtime_error("Board size not supported.");
        }
    }

    // time
    it = m_properties.find("TM");
    if (it != end(m_properties)) {
        const auto maintime = it->second;
        it = m_properties.find("OT");
        const auto byoyomi = (it != end(m_properties)) ? it->second : "";
        it = m_properties.find("BL");
        const auto black_time_left =
            (it != end(m_properties)) ? it->second : "";
        it = m_properties.find("WL");
        const auto white_time_left =
            (it != end(m_properties)) ? it->second : "";
        it = m_properties.find("OB");
        const auto black_moves_left =
            (it != end(m_properties)) ? it->second : "";
        it = m_properties.find("OW");
        const auto white_moves_left =
            (it != end(m_properties)) ? it->second : "";
        m_timecontrol_ptr = TimeControl::make_from_text_sgf(
            maintime, byoyomi, black_time_left, white_time_left,
            black_moves_left, white_moves_left);
    }

    // handicap
    it = m_properties.find("HA");
    if (it != end(m_properties)) {
        const auto size = it->second;
        std::istringstream strm(size);
        // Initialize: a malformed value ("HA[]", "HA[?]") fails the
        // extraction and would otherwise be read uninitialized (UB).
        float handicap = 0.0f;
        strm >> handicap;
        // Same non-finite hole as KM ("nan"/"inf" extract successfully), and
        // the float->int narrowing below is UB for out-of-domain values
        // (HA[1e10]). Treat both like any other malformed value: no
        // handicap. 2147483520.0f is the largest float whose int cast is
        // defined (same constant as the think_time clamp in UCTSearch.cpp),
        // well above the engine's own maximum (place_free_handicap caps at
        // limit/2 = 180), so engine-produced HA values survive a roundtrip.
        if (strm.fail() || !std::isfinite(handicap)
            || handicap < 0.0f || handicap > 2147483520.0f) {
            handicap = 0.0f;
        }
        has_handicap = (handicap > 0.0f);
        m_state.set_handicap(int(handicap));
    }

    // result
    it = m_properties.find("RE");
    if (it != end(m_properties)) {
        const auto result = it->second;
        if (boost::algorithm::find_first(result, "Time")) {
            // std::cerr << "Skipping: " << result << std::endl;
            m_winner = FastBoard::EMPTY;
        } else {
            if (boost::algorithm::starts_with(result, "W+")) {
                m_winner = FastBoard::WHITE;
            } else if (boost::algorithm::starts_with(result, "B+")) {
                m_winner = FastBoard::BLACK;
            } else {
                m_winner = FastBoard::INVAL;
                // std::cerr << "Could not parse game result: " << result <<
                // std::endl;
            }
        }
    } else {
        m_winner = FastBoard::EMPTY;
    }

    // handicap stones
    auto prop_pair_ab = m_properties.equal_range("AB");
    // Do we have a handicap specified but no handicap stones placed in
    // the same node? Then the SGF file is corrupt. Let's see if we can find
    // them in the next node, which is a common bug in some Go apps.
    if (has_handicap && prop_pair_ab.first == prop_pair_ab.second) {
        if (!m_children.empty()) {
            auto& successor = m_children[0];
            prop_pair_ab = successor.m_properties.equal_range("AB");
        }
    }
    // Loop through the stone list and apply
    for (auto pit = prop_pair_ab.first; pit != prop_pair_ab.second; ++pit) {
        const auto move = pit->second;
        // Compressed ranges ("AB[dd:ff]") expand to every stone they name.
        for (const auto vtx : string_to_vertices(move)) {
            // A setup stone is never a move: "AB[]"/"AB[tt]" map to PASS and
            // would otherwise bump m_passes (two of them end the game).
            if (vtx == FastBoard::PASS) {
                continue;
            }
            apply_move(FastBoard::BLACK, vtx);
        }
    }

    // XXX: count handicap stones
    const auto& prop_pair_aw = m_properties.equal_range("AW");
    for (auto pit = prop_pair_aw.first; pit != prop_pair_aw.second; ++pit) {
        const auto move = pit->second;
        for (const auto vtx : string_to_vertices(move)) {
            if (vtx == FastBoard::PASS) {
                continue;
            }
            apply_move(FastBoard::WHITE, vtx);
        }
    }

    it = m_properties.find("PL");
    if (it != end(m_properties)) {
        const auto who = it->second;
        if (who == "W") {
            m_state.set_to_move(FastBoard::WHITE);
        } else if (who == "B") {
            m_state.set_to_move(FastBoard::BLACK);
        }
    }

    // now for all children play out the moves
    for (auto& child_state : m_children) {
        // propagate state
        child_state.copy_state(*this);

        // XXX: maybe move this to the recursive call
        // get move for side to move
        const auto colored_move = child_state.get_colored_move();
        if (colored_move.first != FastBoard::INVAL) {
            child_state.apply_move(colored_move.first, colored_move.second);
        }

        child_state.populate_states();
    }
}

void SGFTree::copy_state(const SGFTree& tree) {
    m_initialized = tree.m_initialized;
    m_state = tree.m_state;
    m_timecontrol_ptr = tree.m_timecontrol_ptr;
}

void SGFTree::apply_move(const int color, const int move) {
    if (move != FastBoard::PASS && move != FastBoard::RESIGN) {
        auto vtx_state = m_state.board.get_state(move);
        if (vtx_state == !color || vtx_state == FastBoard::INVAL) {
            throw std::runtime_error("Illegal move");
        }
        // Playing on an occupied intersection is legal in SGF setup,
        // but we can't really handle it. So just ignore and hope that works.
        if (vtx_state == color) {
            return;
        }
        assert(vtx_state == FastBoard::EMPTY);
    }
    m_state.play_move(color, move);
}

void SGFTree::apply_move(const int move) {
    auto color = m_state.get_to_move();
    apply_move(color, move);
}

void SGFTree::add_property(std::string property, std::string value) {
    m_properties.emplace(property, value);
}

SGFTree* SGFTree::add_child() {
    // first allocation is better small
    if (m_children.size() == 0) {
        m_children.reserve(1);
    }
    m_children.emplace_back();
    return &(m_children.back());
}

int SGFTree::string_to_vertex(const std::string& movestring) const {
    if (movestring.size() == 0) {
        return FastBoard::PASS;
    }

    if (m_state.board.get_boardsize() <= 19) {
        if (movestring == "tt") {
            return FastBoard::PASS;
        }
    }

    int bsize = m_state.board.get_boardsize();
    if (bsize == 0) {
        throw std::runtime_error("Node has 0 sized board");
    }

    // Malformed coordinates: exactly two characters required after a
    // trailing-whitespace trim (same tolerance as string_to_vertices).
    // Anything else -- a single char (would read past the string and
    // silently map to a wrong vertex), or three+ chars ("abc", "ab:cd" on a
    // move property, "ab cd") -- was silently truncated to the first two
    // characters and yielded a plausible-looking but wrong position (the
    // R35 colon-segment guard stopped the AB/AW list paths but not this
    // one). Both GTP handlers (loadsgf, dump_supervised) turn the throw
    // into a clean "?".
    auto trimmed = movestring;
    trimmed.erase(trimmed.find_last_not_of(" \t\r\n") + 1);
    if (trimmed.size() != 2) {
        throw std::runtime_error("Illegal SGF move");
    }

    char c1 = trimmed[0];
    char c2 = trimmed[1];

    int cc1;
    int cc2;

    if (c1 >= 'A' && c1 <= 'Z') {
        cc1 = 26 + c1 - 'A';
    } else {
        // SGF FF[4] coordinates use every letter a..z INCLUDING 'i' (the
        // 'i' skip is a GTP text protocol rule, not SGF). No adjustment.
        cc1 = c1 - 'a';
    }
    if (c2 >= 'A' && c2 <= 'Z') {
        cc2 = bsize - 26 - (c2 - 'A') - 1;
    } else {
        cc2 = bsize - (c2 - 'a') - 1;
    }

    // catch illegal SGF
    if (cc1 < 0 || cc1 >= bsize || cc2 < 0 || cc2 >= bsize) {
        throw std::runtime_error("Illegal SGF move");
    }

    int vtx = m_state.board.get_vertex(cc1, cc2);

    return vtx;
}

// FF[4] compressed point lists ("AB[dd:ff]") denote a whole rectangle of setup
// stones. Expand them: string_to_vertex() alone reads only the first two
// characters, so every stone of the rectangle but one was silently dropped
// (corrupted positions / supervised training data). A plain single point is
// returned unchanged, so non-compressed lists behave exactly as before.
std::vector<int> SGFTree::string_to_vertices(const std::string& movestring) const {
    const auto colon = movestring.find(':');
    if (colon == std::string::npos) {
        return {string_to_vertex(movestring)};
    }
    // A compressed FF[4] value names exactly two rectangle corners
    // ("aa:bb", 5 chars). string_to_vertex() reads only the first two
    // characters of a segment, so any extra content -- a third segment
    // ("aa:bb:cc"), a longer first one ("aab:cc") or a longer second one
    // ("aa:bbcc") -- is silently dropped and the rectangle is built from
    // the wrong corners, yielding a plausible-looking but wrong position.
    // Reject it: both GTP handlers (loadsgf, dump_supervised) already turn
    // this exception into a clean "?" answer. Trailing whitespace is still
    // tolerated, exactly as it always was.
    auto trimmed = movestring;
    trimmed.erase(trimmed.find_last_not_of(" \t\r\n") + 1);
    if (trimmed.find(':') != 2 || trimmed.size() != 5) {
        throw std::runtime_error("Illegal SGF move");
    }
    const auto vtx1 = string_to_vertex(movestring.substr(0, colon));
    const auto vtx2 = string_to_vertex(movestring.substr(colon + 1));
    if (vtx1 < 0 || vtx2 < 0) {
        // PASS ("tt" / empty) is not a point and cannot bound a rectangle.
        throw std::runtime_error("Illegal SGF move");
    }
    const auto xy1 = m_state.board.get_xy(vtx1);
    const auto xy2 = m_state.board.get_xy(vtx2);
    auto vertices = std::vector<int>{};
    for (auto y = std::min(xy1.second, xy2.second);
         y <= std::max(xy1.second, xy2.second); y++) {
        for (auto x = std::min(xy1.first, xy2.first);
             x <= std::max(xy1.first, xy2.first); x++) {
            vertices.push_back(m_state.board.get_vertex(x, y));
        }
    }
    return vertices;
}

int SGFTree::get_move(const int tomove) const {
    std::string colorstring;

    if (tomove == FastBoard::BLACK) {
        colorstring = "B";
    } else {
        colorstring = "W";
    }

    auto it = m_properties.find(colorstring);
    if (it != end(m_properties)) {
        std::string movestring = it->second;
        return string_to_vertex(movestring);
    }

    return SGFTree::EOT;
}

std::pair<int, int> SGFTree::get_colored_move() const {
    for (const auto& prop : m_properties) {
        if (prop.first == "B") {
            return std::make_pair(FastBoard::BLACK,
                                  string_to_vertex(prop.second));
        } else if (prop.first == "W") {
            return std::make_pair(FastBoard::WHITE,
                                  string_to_vertex(prop.second));
        }
    }
    return std::make_pair(FastBoard::INVAL, SGFTree::EOT);
}

FastBoard::vertex_t SGFTree::get_winner() const {
    return m_winner;
}

std::vector<std::pair<int, int>> SGFTree::get_mainline() const {
    std::vector<std::pair<int, int>> moves;

    // Walk the first-child chain. Each move node carries its own B/W
    // property, so read the color from the node (like follow_mainline_state)
    // instead of assuming strict alternation from the root: SGFParser::parse
    // may put a properties-only node (or an extra empty node) in front of the
    // first move, and toggling `tomove` through such nodes misaligns the
    // colors and silently drops every move (empty supervised dataset).
    // get_colored_move() only returns (BLACK|WHITE, vertex) once it has found
    // a B/W property, and (INVAL, EOT) otherwise -- so the EOT test below
    // filters property-only nodes and never lets INVAL into the vector.
    const auto* link = this;
    link = link->get_child(0);

    while (link != nullptr && link->is_initialized()) {
        auto colored_move = link->get_colored_move();
        if (colored_move.second != SGFTree::EOT) {
            moves.emplace_back(colored_move.first, colored_move.second);
        }
        link = link->get_child(0);
    }

    return moves;
}

std::string SGFTree::state_to_string(GameState& pstate, const int compcolor) {
    auto state = std::make_unique<GameState>();

    // make a working copy
    *state = pstate;

    std::string header;
    std::string moves;

    auto komi = state->get_komi();
    auto size = state->board.get_boardsize();
    time_t now;
    time(&now);
    char timestr[sizeof "2017-10-16"];
    // "%F" is glibc-only; MSVC/MinGW CRTs don't know it (warning + empty
    // output), so spell out the ISO date explicitly.
    strftime(timestr, sizeof timestr, "%Y-%m-%d", localtime(&now));

    header.append("(;GM[1]FF[4]RU[Chinese]");
    header.append("DT[" + std::string(timestr) + "]");
    header.append("SZ[" + std::to_string(size) + "]");
    header.append("KM[" + str(boost::format("%.1f") % komi) + "]");
    header.append(state->get_timecontrol().to_text_sgf());

    auto leela_name = std::string{PROGRAM_NAME};
    leela_name.append(" " + std::string(PROGRAM_VERSION));
    if (!cfg_weightsfile.empty()) {
        auto pos = cfg_weightsfile.find_last_of("\\/");
        if (std::string::npos == pos) {
            pos = 0;
        } else {
            ++pos;
        }
        leela_name.append(" " + cfg_weightsfile.substr(pos, 8));
    }

    // PB/PW carry a slice of the weights file name, which is arbitrary.
    const auto escaped_name = sgf_escape_text(leela_name);
    if (compcolor == FastBoard::WHITE) {
        header.append("PW[" + escaped_name + "]");
        header.append("PB[Human]");
    } else {
        header.append("PB[" + escaped_name + "]");
        header.append("PW[Human]");
    }

    // GameState::rewind() drops the resign flag for every resign recorded
    // after movenum 0 (the tail of the game record it stands on is
    // discarded), so read it BEFORE rewinding. Reading it after made
    // has_resigned() unconditionally false for those games, so every one of
    // them was scored with the area count of a half-finished board and
    // written as e.g. RE[W+150.5] instead of RE[B+Resign]. (A resign
    // recorded exactly at movenum 0 does survive rewind() by design —
    // GameState.cpp:rewind derives the flag from m_resign_movenum — but
    // that case is indistinguishable here, and reading first is correct for
    // both.)
    const int resigned_color = state->who_resigned();

    // Bound the replay by the LIVE move count. undo_move() deliberately does
    // not truncate m_game_history (it keeps the moves so forward_move() can
    // redo them), so after a GTP `undo` the vector is longer than the game
    // actually played -- walking to the end would emit moves that were taken
    // back. Capture the count BEFORE rewind(), which resets m_movenum to 0.
    // With no undo the count equals history.size()-1, so this is identical to
    // walking to the end (registered R36).
    const auto live_moves = state->get_movenum();

    state->rewind();

    // check handicap here (anchor point)
    auto handicap = 0;
    std::string handicapstr;
    // White setup stones are not a handicap (HA counts black stones only),
    // but they must be written out: populate_states() applies AW, so
    // dropping them here loses every white stone of a hand-made position on
    // the printsgf -> loadsgf roundtrip. The engine itself never produces
    // AW (fixed_handicap / place_free_handicap / set_free_handicap all
    // place black only), so this only affects loaded third-party SGFs.
    // KataGo writes AB and AW for the initial stones as well
    // (cpp/dataio/sgf.cpp).
    std::string awstr;

    for (int i = 0; i < size; i++) {
        for (int j = 0; j < size; j++) {
            int vertex = state->board.get_vertex(i, j);
            int vtx_state = state->board.get_state(vertex);

            if (vtx_state == FastBoard::BLACK) {
                handicap++;
                handicapstr.append("[" + state->board.move_to_text_sgf(vertex)
                                   + "]");
            } else if (vtx_state == FastBoard::WHITE) {
                awstr.append("[" + state->board.move_to_text_sgf(vertex)
                             + "]");
            }
        }
    }

    if (handicap > 0) {
        moves.append("AB" + handicapstr);
    }
    // HA carries the game's handicap COUNT, not the number of black setup
    // stones: a third-party "AB[..]" setup without HA loads with
    // m_handicap = 0 (populate_states sets the count from HA only), and
    // deriving HA from the stone count silently turned that position into a
    // handicap game on the printsgf -> loadsgf roundtrip (area_score adds
    // m_handicap and white's resign threshold divides by 1 + it). FF[4]
    // restricts HA to >= 2, so a 1-stone setup must not emit HA[1] either;
    // it stays a plain AB setup.
    if (state->get_handicap() >= 2) {
        header.append("HA["
                      + std::to_string(state->get_handicap()) + "]");
    }

    if (!awstr.empty()) {
        moves.append("AW" + awstr);
    }

    // FF[4] PL: write the anchor's side to move whenever the setup stones alone
    // would not reproduce it. populate_states() applies AB then AW and each
    // play_move ASSIGNS m_tomove = !color, so a reload implies WHITE for a
    // black-only (handicap) setup and BLACK otherwise. Without PL a loaded
    // "AB[..]AW[..]PL[W]" position came back with the opposite side to move
    // (printsgf -> loadsgf roundtrip). Engine games always match the implied
    // value, so their output is byte-identical.
    const auto anchor_tomove = state->board.get_to_move();
    const auto implied_tomove = (handicap > 0 && awstr.empty())
                                    ? FastBoard::WHITE
                                    : FastBoard::BLACK;
    if (anchor_tomove != implied_tomove) {
        moves.append(std::string{"PL["}
                     + (anchor_tomove == FastBoard::WHITE ? "W" : "B") + "]");
    }

    moves.append("\n");

    int counter = 0;

    while (counter < live_moves && state->forward_move()) {
        int move = state->get_last_move();
        assert(move != FastBoard::RESIGN);
        std::string movestr = state->board.move_to_text_sgf(move);
        if (state->board.black_to_move()) {
            moves.append(";W[" + movestr + "]");
        } else {
            moves.append(";B[" + movestr + "]");
        }
        if (++counter % 10 == 0) {
            moves.append("\n");
        }
    }

    if (resigned_color == FastBoard::EMPTY) {
        // SGF RE must not re-subtract the handicap stones (they already
        // count as black area); see FastState::get_game_score().
        float score = state->get_game_score();

        if (score > 0.0f) {
            header.append("RE[B+" + str(boost::format("%.1f") % score) + "]");
        } else if (score < 0.0f) {
            header.append("RE[W+" + str(boost::format("%.1f") % -score) + "]");
        } else {
            header.append("RE[0]");
        }
    } else if (resigned_color == FastBoard::WHITE) {
        header.append("RE[B+Resign]");
    } else {
        header.append("RE[W+Resign]");
    }

    // Escape the property value with sgf_escape_text (see above): the C[]
    // text is assembled from arbitrary user `-o` option strings, and an
    // unescaped ']' would close the property early and truncate the SGF.
    header.append("\nC[" + sgf_escape_text(std::string{PROGRAM_NAME}
                                           + " options:" + cfg_options_str)
                  + "]");

    std::string result(header);
    result.append("\n");
    result.append(moves);
    result.append(")\n");

    return result;
}
