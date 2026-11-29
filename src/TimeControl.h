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

#ifndef TIMECONTROL_H_INCLUDED
#define TIMECONTROL_H_INCLUDED

#include "config.h"

#include <array>
#include <memory>

#include "Timing.h"

class TimeControl {
public:
    /*
        Initialize time control. Timing info is per GTP and in centiseconds.

        Default is NO clock (upstream defaulted to a 1h absolute clock): a
        GameState member constructed with no time_settings ever sent would
        otherwise silently invent that 1h clock, burn it at the per-move cap
        (~30s/move), and collapse to ~10ms/move near-random play around move
        ~120 of a long game. With maintime=0 the engine lands in the
        no_time_control path (UCTSearch::get_pg_timeout_centis): bounded by
        the per-move cap (or by -v/-p when the cap is 0), forever. An
        explicit time_settings/kgs-time_settings/time_left overwrites this
        exactly as before.
    */
    TimeControl(int maintime = 0, int byotime = 0,
                int byostones = 0, int byoperiods = 0);

    void start(int color);
    void stop(int color);
    int max_time_for_move(int boardsize, int color, size_t movenum) const;
    // PhoenixGo time control: raw clock values (centiseconds) used by
    // UCTSearch::get_pg_timeout_centis (mcts_engine.cc GetSearchTimeoutUs).
    int maintime() const {
        return m_maintime;
    }
    int remaining_time(int color) const {
        return m_remaining_time[color];
    }
    // PhoenixGo's ByoYomiTimer::GetRemainTime (byo_yomi_timer.cc:66-73): the
    // remaining clock with the time already spent on this move subtracted, for
    // the side whose clock is the one running. Kept separate from
    // remaining_time() because get_pg_timeout_centis reads that one to build
    // the search budget and must not race the ticking clock.
    int live_remaining_time(int color) const {
        int rem = m_remaining_time[color];
        if (m_clock_running[color]) {
            const Time now;
            const int elapsed = Time::timediff_centis(m_times[color], now);
            rem -= elapsed > 0 ? elapsed : 0;
        }
        return rem < 0 ? 0 : rem;
    }
    int byo_time() const {
        return m_byotime;
    }
    int byo_stones() const {
        return m_byostones;
    }
    int byo_periods() const {
        return m_byoperiods;
    }
    // Vestigial upstream API: zero callers in this fork (internal logic
    // reads m_inbyo[] directly). Registered R35; kept for upstream parity.
    bool in_byo(int color) const {
        return m_inbyo[color];
    }
    void adjust_time(int color, int time, int stones);
    void display_times();
    void reset_clocks();
    // Vestigial upstream API: zero callers (see in_byo above). Its docstring's
    // "plough ahead" time strategy is not implemented in this fork.
    bool can_accumulate_time(int color) const;
    size_t opening_moves(int boardsize) const;
    std::string to_text_sgf() const;
    static std::shared_ptr<TimeControl> make_from_text_sgf(
        const std::string& maintime, const std::string& byoyomi,
        const std::string& black_time_left, const std::string& white_time_left,
        const std::string& black_moves_left,
        const std::string& white_moves_left);

private:
    std::string stones_left_to_text_sgf(int color) const;
    void display_color_time(int color);
    int get_moves_expected(int boardsize, size_t movenum) const;

    int m_maintime;
    int m_byotime;
    int m_byostones;
    int m_byoperiods;

    std::array<int,  2> m_remaining_time; /* main time per player */
    std::array<int,  2> m_stones_left;    /* stones to play in byo period */
    std::array<int,  2> m_periods_left;   /* byo periods */
    std::array<bool, 2> m_inbyo;          /* player is in byo yomi */

    std::array<Time, 2> m_times;          /* storage for player times */
    // Whether the clock for that colour is currently running (armed by
    // start(), disarmed by stop()). Without it, live_remaining_time would
    // subtract the timestamp of the last think() call of an idle engine and
    // report 0 for every colour the controller merely asks about.
    std::array<bool, 2> m_clock_running;
};

#endif
