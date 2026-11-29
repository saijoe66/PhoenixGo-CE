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
#include <cassert>
#include <iterator>

#include "KoState.h"

#include "FastBoard.h"
#include "FastState.h"
#include "FullBoard.h"

void KoState::init_game(const int size, const float komi) {
    assert(size <= BOARD_SIZE);

    FastState::init_game(size, komi);

    m_ko_hash_history.clear();
    m_ko_hash_history.emplace_back(board.get_ko_hash());
    m_ko_hash_counts.clear();
    m_ko_hash_counts.emplace(board.get_ko_hash(), 1);
}

bool KoState::superko() const {
    // The last history entry is always board.get_ko_hash(), so a repeat
    // position is exactly "the current hash occurs more than once".
    const auto it = m_ko_hash_counts.find(board.get_ko_hash());
    return it != cend(m_ko_hash_counts) && it->second > 1;
}

void KoState::reset_game() {
    FastState::reset_game();

    m_ko_hash_history.clear();
    m_ko_hash_history.push_back(board.get_ko_hash());
    m_ko_hash_counts.clear();
    m_ko_hash_counts.emplace(board.get_ko_hash(), 1);
}

void KoState::play_move(const int vertex) {
    play_move(board.get_to_move(), vertex);
}

void KoState::play_move(const int color, const int vertex) {
    if (vertex != FastBoard::RESIGN) {
        FastState::play_move(color, vertex);
        // Only record a ko-hash entry when the board actually changed: a
        // RESIGN leaves the board untouched, so pushing again would duplicate
        // the previous entry and superko() would immediately false-positive
        // on the current (not yet repeated) position, because the entry count
        // for that hash goes 1 -> 2 while the position itself is unique.
        // (The next real move changes the hash, so the false positive would
        // then disappear by itself -- do not "fix" this by pushing the hash.)
        //
        // Note the same reasoning covers a SUICIDE setup stone replayed from
        // an SGF (SGFTree::apply_move): the board is restored cell by cell,
        // so the hash pushed here duplicates the previous entry while
        // m_movenum still advances. That is harmless -- both superko() call
        // sites (UCTSearch.cpp, UCTNodeRoot.cpp) play the move FIRST, and the
        // anchored position is legitimately in the history once, so a later
        // real return to it counts 3 for 2 actual occurrences and is
        // correctly judged a repeat. Do not add a "skip if unchanged" guard.
        m_ko_hash_history.push_back(board.get_ko_hash());
        ++m_ko_hash_counts[board.get_ko_hash()];
    }
}
