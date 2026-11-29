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

#include <algorithm>
#include <iterator>
#include <sstream>
#include <string>
#include <vector>

#include "FastState.h"

#include "FastBoard.h"
#include "GTP.h"
#include "Utils.h"
#include "Zobrist.h"

using namespace Utils;

void FastState::init_game(const int size, const float komi) {
    board.reset_board(size);

    m_movenum = 0;

    m_komove = FastBoard::NO_VERTEX;
    m_lastmove = FastBoard::NO_VERTEX;
    m_komi = komi;
    m_handicap = 0;
    m_passes = 0;

    return;
}

void FastState::set_komi(const float komi) {
    m_komi = komi;
}

void FastState::reset_game() {
    reset_board();

    m_movenum = 0;
    m_passes = 0;
    m_handicap = 0;
    m_komove = FastBoard::NO_VERTEX;
    m_lastmove = FastBoard::NO_VERTEX;
}

void FastState::reset_board() {
    board.reset_board(board.get_boardsize());
}

bool FastState::is_move_legal(const int color, const int vertex) const {
    return !cfg_analyze_tags.is_to_avoid(color, vertex, m_movenum)
           && (vertex == FastBoard::PASS || vertex == FastBoard::RESIGN
               || (vertex != m_komove
                   && board.get_state(vertex) == FastBoard::EMPTY
                   && !board.is_suicide(vertex, color)));
}

void FastState::play_move(const int vertex) {
    play_move(board.m_tomove, vertex);
}

void FastState::play_move(const int color, const int vertex) {
    // RESIGN is intercepted by callers (GameState::play_move, KoState::play_move);
    // reaching here with it would drive update_board() out of bounds.
    assert(vertex >= 0 || vertex == FastBoard::PASS);
    board.m_hash ^= Zobrist::zobrist_ko[m_komove];
    if (vertex == FastBoard::PASS) {
        // No Ko move
        m_komove = FastBoard::NO_VERTEX;
    } else {
        m_komove = board.update_board(color, vertex);
    }
    board.m_hash ^= Zobrist::zobrist_ko[m_komove];

    m_lastmove = vertex;
    m_movenum++;

    // m_tomove = !color ASSIGNS the opponent of the mover — it is NOT a flip
    // of the current side to move. A run of same-color moves (handicap
    // placement in GameState, SGF AB[]/AW[] setup lists, out-of-turn SGF
    // moves) therefore leaves m_tomove constant after the first stone and
    // toggles the blacktomove component exactly once (the first stone, when
    // the mover was the side to move), so the §1.1 identity holds for ANY
    // stone count. Do not "fix" a suspected parity inversion here by forcing
    // set_to_move before each stone: the toggles would cancel in pairs and
    // change nothing (verified by outputs/engine_board_verify.py B9).
    if (board.m_tomove == color) {
        board.m_hash ^= Zobrist::zobrist_blacktomove;
    }
    board.m_tomove = !color;

    // The zobrist pass component is maintained inside set_passes() /
    // increment_passes() (single source of truth for the invariant
    // m_hash == calc_hash(komove) ^ zobrist_pass[0] ^ zobrist_pass[m_passes],
    // see AGENT_NOTES §1.1). It used to be toggled here around the calls, which
    // left any direct caller of set_passes() — e.g. GTP kgs-genmove_cleanup
    // resetting the pass counter for the cleanup phase — with a hash that
    // still encoded the old pass count.
    if (vertex == FastBoard::PASS) {
        increment_passes();
    } else {
        set_passes(0);
    }
}
size_t FastState::get_movenum() const {
    return m_movenum;
}

int FastState::get_last_move() const {
    return m_lastmove;
}

int FastState::get_passes() const {
    return m_passes;
}

void FastState::set_passes(const int val) {
    // Maintain the zobrist pass component here (not in the callers) so that
    // the invariant m_hash == calc_hash(komove) ^ zobrist_pass[0] ^
    // zobrist_pass[m_passes] holds on every path — including the ones that
    // bypass play_move, e.g. GTP kgs-genmove_cleanup's set_passes(0), which
    // used to leave the hash encoding a stale pass count and made
    // UCTSearch::advance_to_new_rootstate's hash comparison unable to tell the
    // pre/post-cleanup states apart.
    // Clamp to the table: zobrist_pass has 5 entries (0..4), same cap as
    // increment_passes().
    board.m_hash ^= Zobrist::zobrist_pass[get_passes()];
    m_passes = std::min(std::max(val, 0), 4);
    board.m_hash ^= Zobrist::zobrist_pass[get_passes()];
}

void FastState::increment_passes() {
    // Same hash maintenance as set_passes(m_passes + 1); the cap at 4 makes
    // the second toggle cancel the first when already saturated.
    board.m_hash ^= Zobrist::zobrist_pass[get_passes()];
    m_passes++;
    if (m_passes > 4) m_passes = 4;
    board.m_hash ^= Zobrist::zobrist_pass[get_passes()];
}

int FastState::get_to_move() const {
    return board.m_tomove;
}

void FastState::set_to_move(const int tom) {
    board.set_to_move(tom);
}

std::string FastState::state_to_string() const {
    std::ostringstream strm;

    strm << "\nPasses: " << m_passes << "            Black (X) Prisoners: "
         << board.get_prisoners(FastBoard::BLACK) << "\n";
    if (board.black_to_move()) {
        strm << "Black (X) to move";
    } else {
        strm << "White (O) to move";
    }
    strm << "    White (O) Prisoners: "
         << board.get_prisoners(FastBoard::WHITE) << "\n";
    strm << board.board_to_string(get_last_move());

    return strm.str();
}

void FastState::display_state() {
    myprintf("%s", state_to_string().c_str());
}

std::string FastState::move_to_text(const int move) const {
    return board.move_to_text(move);
}

float FastState::final_score() const {
    return board.area_score(get_komi() + get_handicap());
}

float FastState::get_game_score() const {
    return board.area_score(get_komi());
}

float FastState::get_komi() const {
    return m_komi;
}

void FastState::set_handicap(const int hcap) {
    m_handicap = hcap;
}

int FastState::get_handicap() const {
    return m_handicap;
}

std::uint64_t FastState::get_symmetry_hash(const int symmetry) const {
    return board.calc_symmetry_hash(m_komove, symmetry);
}
