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

#ifndef GAMESTATE_H_INCLUDED
#define GAMESTATE_H_INCLUDED

#include <memory>
#include <string>
#include <vector>

#include "FastState.h"
#include "FullBoard.h"
#include "KoState.h"
#include "TimeControl.h"

class Network;

class GameState : public KoState {
public:
    explicit GameState() = default;
    explicit GameState(const KoState* rhs) {
        // Copy in fields from base class.
        *(static_cast<KoState*>(this)) = *rhs;
        anchor_game_history();
    }
    void init_game(int size, float komi);
    void reset_game();
    // Places the standard fixed-handicap stones. Returns the number of stones
    // ACTUALLY placed (occupied points are skipped), or -1 if the count is not
    // valid for this board size. place_free_handicap needs the real count to
    // set the handicap: requesting N stones on a non-empty board can place
    // fewer, and counting the request would bias final_score().
    // If placed_vertices is not null it receives the vertices this call put
    // down, in placement order, so a caller can answer with exactly its own
    // stones instead of every black stone on the board.
    int set_fixed_handicap(int stones, std::vector<int>* placed_vertices = nullptr);
    // Grid placement helper for place_free_handicap. Returns the number of
    // stones actually placed; placed_vertices (optional) receives them.
    int set_fixed_handicap_2(int stones, std::vector<int>* placed_vertices = nullptr);
    // Free (search-assisted) handicap placement. The resulting handicap is
    // ACCUMULATED onto any existing one (matching set_free_handicap's
    // `set_handicap(get_handicap() + 1)` convention), so calling it twice --
    // or after fixed_handicap / set_free_handicap -- keeps the count equal to
    // the handicap stones on the board instead of overwriting it with only
    // the stones of the last call.
    // If placed_vertices is not null it receives the vertices this call put
    // down, in placement order, so the GTP answer names exactly its own
    // stones instead of every black stone on the board.
    void place_free_handicap(int stones, Network& network,
                             std::vector<int>* placed_vertices = nullptr);
    void anchor_game_history();

    void rewind(); /* undo infinite */
    bool undo_move();
    bool forward_move();
    const FullBoard& get_past_board(int moves_ago) const;
    const std::vector<std::shared_ptr<const KoState>>& get_game_history() const;

    void play_move(int color, int vertex);
    void play_move(int vertex);
    bool play_textmove(std::string color, const std::string& vertex);

    void start_clock(int color);
    void stop_clock(int color);
    const TimeControl& get_timecontrol() const;
    void set_timecontrol(const TimeControl& timecontrol);
    void set_timecontrol(int maintime, int byotime, int byostones,
                         int byoperiods);
    void adjust_time(int color, int time, int stones);

    void display_state();
    // Same text as FastState::display_state() -- the clock lines that
    // GameState::display_state() additionally prints to stderr
    // (display_times) are intentionally NOT part of this string, because
    // its consumer is the GTP showboard response, which must stay
    // board-only. The "Same text" wording copied from FastState.h holds
    // only at the FastState level (P46-A F3).
    std::string state_to_string() const;
    bool has_resigned() const;
    int who_resigned() const;

private:
    bool valid_handicap(int stones);

    std::vector<std::shared_ptr<const KoState>> m_game_history;
    TimeControl m_timecontrol;
    int m_resigned{FastBoard::EMPTY};
    // Movenum at which m_resigned was set, or -1. Lets undo/rewind clear a
    // stale resign flag (it is not part of the snapshotted KoState).
    int m_resign_movenum{-1};
    // Colour that resigned at m_resign_movenum, kept across undo/rewind so
    // forward_move() can restore the flag. Cleared only by reset_game(),
    // init_game(), anchor_game_history() (the history it pointed into is
    // rebuilt there) and play_move()'s staleness check (a real move that
    // lands on m_resign_movenum invalidates the record, because the history
    // slot it pointed at no longer holds the resigned position).
    int m_resigned_color{FastBoard::EMPTY};
};

#endif
