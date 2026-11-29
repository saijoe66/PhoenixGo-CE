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

#ifndef KOSTATE_H_INCLUDED
#define KOSTATE_H_INCLUDED

#include "config.h"

#include <cstdint>
#include <unordered_map>
#include <vector>

#include "FastState.h"
#include "FullBoard.h"

class KoState : public FastState {
public:
    void init_game(int size, float komi);
    bool superko() const;
    void reset_game();

    void play_move(int color, int vertex);
    void play_move(int vertex);

private:
    std::vector<std::uint64_t> m_ko_hash_history;

    // Shadow of m_ko_hash_history as a multiset (ko hash -> occurrence count).
    //
    // superko() used to std::find the current ko hash across the whole history,
    // which is O(move number) per call. UCTSearch::play_simulation calls it once
    // per descent edge it plays (and recursion makes several per simulation), so
    // a late-game search scanned the history thousands of times per move.
    // PhoenixGo keeps the same information as an unordered_set and checks it in
    // O(1) (common/go_state.cc:354); this is the equivalent, kept as counts so
    // that duplicate positions retain the multiset semantics of the vector it
    // shadows.
    //
    // Invariant: the LAST entry of m_ko_hash_history always equals
    // board.get_ko_hash() (every play_move pushes it, and nothing else mutates
    // the board), so superko() is "does the current hash occur more than once".
    //
    // Both members are plain data, so GameState's copy-assignment in
    // undo_move()/forward_move()/rewind() — `*(static_cast<KoState*>(this)) =
    // *m_game_history[i]` — brings the pair back into sync atomically. There is
    // no pop_back anywhere, which is what makes the shadow cheap to maintain.
    std::unordered_map<std::uint64_t, int> m_ko_hash_counts;
};

#endif
