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
#include <boost/format.hpp>
#include <boost/scope_exit.hpp>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <memory>
#include <type_traits>

#include "UCTSearch.h"

#include "FastBoard.h"
#include "FastState.h"
#include "FullBoard.h"
#include "GTP.h"
#include "GameState.h"
#include "TimeControl.h"
#include "Timing.h"
#include "Training.h"
#include "Utils.h"
#ifdef USE_OPENCL
#include "OpenCLScheduler.h"
#endif

using namespace Utils;

constexpr int UCTSearch::UNLIMITED_PLAYOUTS;

class OutputAnalysisData {
public:
    OutputAnalysisData(std::string move, const int visits, const float winrate,
                       const float policy_prior, std::string pv,
                       const float lcb, const bool lcb_ratio_exceeded)
        : m_move(std::move(move)),
          m_visits(visits),
          m_winrate(winrate),
          m_policy_prior(policy_prior),
          m_pv(std::move(pv)),
          m_lcb(lcb),
          m_lcb_ratio_exceeded(lcb_ratio_exceeded) {}

    std::string get_info_string(const int order) const {
        auto tmp = "info move " + m_move
                 + " visits " + std::to_string(m_visits)
                 + " winrate "
                 + std::to_string(static_cast<int>(m_winrate * 10000))
                 + " prior "
                 + std::to_string(static_cast<int>(m_policy_prior * 10000.0f))
                 + " lcb "
                 + std::to_string(static_cast<int>(std::max(0.0f, m_lcb)
                                                   * 10000));
        if (order >= 0) {
            tmp += " order " + std::to_string(order);
        }
        tmp += " pv " + m_pv;
        return tmp;
    }

    friend bool operator<(const OutputAnalysisData& a,
                          const OutputAnalysisData& b) {
        if (a.m_lcb_ratio_exceeded && b.m_lcb_ratio_exceeded) {
            if (a.m_lcb != b.m_lcb) {
                return a.m_lcb < b.m_lcb;
            }
        }
        if (a.m_visits == b.m_visits) {
            return a.m_winrate < b.m_winrate;
        }
        return a.m_visits < b.m_visits;
    }

private:
    std::string m_move;
    int m_visits;
    float m_winrate;
    float m_policy_prior;
    std::string m_pv;
    float m_lcb;
    bool m_lcb_ratio_exceeded;
};

UCTSearch::UCTSearch(GameState& g, Network& network)
    : m_rootstate(g), m_network(network) {
    set_playout_limit(cfg_max_playouts);
    set_visit_limit(cfg_max_visits);

    m_root = std::make_unique<UCTNode>(FastBoard::PASS, 0.0f);
}

UCTSearch::~UCTSearch() {
    join_deletes();
}

void UCTSearch::join_deletes() {
    while (!m_delete_futures.empty()) {
        m_delete_futures.front().wait_all();
        m_delete_futures.pop_front();
    }
}

bool UCTSearch::advance_to_new_rootstate() {
    if (!m_root || !m_last_rootstate) {
        // No current state
        return false;
    }

    if (m_rootstate.get_komi() != m_last_rootstate->get_komi()) {
        return false;
    }

    // Compute the move delta without unsigned underflow: both movenums are
    // size_t, and a raw subtraction followed by int conversion is UB when
    // m_last_rootstate is ahead (e.g. after a GTP undo).
    const auto cur_moves = m_rootstate.get_movenum();
    const auto last_moves = m_last_rootstate->get_movenum();
    auto depth = cur_moves >= last_moves
                     ? static_cast<int>(cur_moves - last_moves)
                     : -1;

    if (depth < 0) {
        return false;
    }

    auto test = std::make_unique<GameState>(m_rootstate);
    for (auto i = 0; i < depth; i++) {
        test->undo_move();
    }

    if (m_last_rootstate->board.get_hash() != test->board.get_hash()) {
        // m_rootstate and m_last_rootstate don't match
        return false;
    }

    // Make sure that the nodes we destroyed the previous move are
    // in fact destroyed.
    join_deletes();

    // Try to replay moves advancing m_root
    for (auto i = 0; i < depth; i++) {
        ThreadGroup tg(thread_pool);

        test->forward_move();
        const auto move = test->get_last_move();

        auto oldroot = std::move(m_root);
        m_root = oldroot->find_child(move);

        // Lazy tree destruction.  Instead of calling the destructor of the
        // old root node on the main thread, send the old root to a separate
        // thread and destroy it from the child thread.  This will save a
        // bit of time when dealing with large trees.
        auto p = oldroot.release();
        tg.add_task([p]() { delete p; });
        m_delete_futures.push_back(std::move(tg));

        if (!m_root) {
            // Tree hasn't been expanded this far
            return false;
        }
        m_last_rootstate->play_move(move);
    }

    assert(m_rootstate.get_movenum() == m_last_rootstate->get_movenum());

    // Also compare side to move: the board hash tracks the blacktomove
    // TOGGLE COUNT, not the absolute side to move. set_to_move() DOES toggle
    // the hash when it actually changes the side (FullBoard::set_to_move,
    // which FastState::board's static type routes to), but that toggle only
    // lands in the LIVE m_rootstate — neither operand of the hash check
    // below (the replayed m_last_rootstate and the history-rebuilt test)
    // ever carries it, so the hash comparison cannot see a side-to-move
    // flip. E.g. two consecutive "genmove b" commands (--noponder, external
    // controller) would reuse the tree across the side-to-move flip.
    // Compare against the LIVE m_rootstate, not `test`: test is rebuilt from
    // m_game_history snapshots, so for depth >= 1 its to_move is the
    // historical one and matches the replayed m_last_rootstate by
    // construction — only the live m_rootstate still carries a set_to_move()
    // flip done between the last save and this think(). (The R26 guard
    // effectively only fired on the depth==0/ponder path.)
    if (m_last_rootstate->board.get_hash() != test->board.get_hash()
        || m_last_rootstate->get_to_move() != m_rootstate.get_to_move()) {
        // Can happen if user plays multiple moves in a row by same player
        return false;
    }

    return true;
}

void UCTSearch::update_root() {
    // Definition of m_playouts is playouts per search call.
    // So reset this count now.
    m_playouts = 0;

#ifndef NDEBUG
    auto start_nodes = m_root->count_nodes_and_clear_expand_state();
#endif

    if (!advance_to_new_rootstate() || !m_root) {
        m_root = std::make_unique<UCTNode>(FastBoard::PASS, 0.0f);
    }
    // Clear last_rootstate to prevent accidental use.
    m_last_rootstate.reset(nullptr);

    // Check how big our search tree (reused or new) is.
    m_nodes = m_root->count_nodes_and_clear_expand_state();

#ifndef NDEBUG
    if (start_nodes > 0 && m_nodes > 0) {
        myprintf("update_root, %zu -> %d nodes (%.1f%% reused)\n",
                 start_nodes, m_nodes.load(),
                 100.0 * m_nodes.load() / start_nodes);
    }
#endif
}

float UCTSearch::get_min_psa_ratio() const {
    const auto mem_full =
        UCTNodePointer::get_tree_size() / static_cast<float>(cfg_max_tree_size);
    // If we are halfway through our memory budget, start trimming
    // moves with very low policy priors.
    if (mem_full > 0.5f) {
        // Memory is almost exhausted, trim more aggressively.
        if (mem_full > 0.95f) {
            // if completely full just stop expansion by returning an impossible number
            if (mem_full >= 1.0f) {
                return 2.0f;
            }
            return 0.01f;
        }
        return 0.001f;
    }
    return 0.0f;
}

SearchResult UCTSearch::play_simulation(GameState& currstate,
                                        UCTNode* const node) {
    const auto color = currstate.get_to_move();
    auto result = SearchResult{};
    auto new_node = false;

    node->virtual_loss();

    // This will undo virtual loss even if something throws an exception.
    BOOST_SCOPE_EXIT(node) {
        node->virtual_loss_undo();
    } BOOST_SCOPE_EXIT_END

    if (node->expandable()) {
        if (currstate.get_passes() >= 2) {
            auto score = currstate.final_score();
            result = SearchResult::from_score(score);
        } else {
            float eval;
            const auto had_children = node->has_children();

            // Careful: create_children() can throw a NetworkHaltException when
            // another thread requests draining the search.
            const auto success = node->create_children(
                m_network, m_nodes, currstate, eval, get_min_psa_ratio());
            if (!had_children && success) {
                result = SearchResult::from_eval(eval);
                new_node = true;
            }
        }
    }

    if (node->has_children() && !result.valid()) {
        auto next = node->uct_select_child(color, node == m_root.get());
        if (next != nullptr) {
            auto move = next->get_move();

            currstate.play_move(move);
            if (move != FastBoard::PASS && currstate.superko()) {
                next->invalidate();
            } else {
                result = play_simulation(currstate, next);
            }
        } else {
            // Every child of this node has been invalidated by the superko
            // branch above and nothing is selectable any more. Treat the node
            // as terminal and back up the static score, so the backtrace still
            // carries a usable value instead of leaving `result` invalid.
            result = SearchResult::from_score(currstate.final_score());
        }
    }

    // New node was updated in create_children.
    if (result.valid() && !new_node) {
        node->update(result.eval());
    }

    return result;
}

void UCTSearch::dump_stats(const FastState& state, UCTNode& parent) {
    if (cfg_quiet || !parent.has_children()) {
        return;
    }

    const int color = state.get_to_move();

    auto max_visits = 0;
    for (const auto& node : parent.get_children()) {
        max_visits = std::max(max_visits, node->get_visits());
    }

    // sort children, put best move on top
    parent.sort_children(color, cfg_lcb_min_visit_ratio * max_visits);

    if (parent.get_first_child()->first_visit()) {
        return;
    }

    int movecount = 0;
    for (const auto& node : parent.get_children()) {
        // Always display at least two moves. In the case there is
        // only one move searched the user could get an idea why.
        if (++movecount > 2 && !node->get_visits()) break;

        auto move = state.move_to_text(node->get_move());
        auto tmpstate = FastState{state};
        tmpstate.play_move(node->get_move());
        auto pv = move + " " + get_pv(tmpstate, *node);

        myprintf("%4s -> %7d (V: %5.2f%%) (LCB: %5.2f%%) (N: %5.2f%%) PV: %s\n",
                 move.c_str(), node->get_visits(),
                 node->get_visits() ? node->get_raw_eval(color) * 100.0f : 0.0f,
                 std::max(0.0f, node->get_eval_lcb(color) * 100.0f),
                 node->get_policy() * 100.0f, pv.c_str());
    }
    tree_stats(parent);
}

void UCTSearch::output_analysis(const FastState& state, const UCTNode& parent) {
    // We need to make a copy of the data before sorting
    auto sortable_data = std::vector<OutputAnalysisData>();

    if (!parent.has_children()) {
        return;
    }

    const auto color = state.get_to_move();

    auto max_visits = 0;
    for (const auto& node : parent.get_children()) {
        max_visits = std::max(max_visits, node->get_visits());
    }

    for (const auto& node : parent.get_children()) {
        // Send only variations with visits, unless more moves were
        // requested explicitly.
        if (!node->get_visits()
            && sortable_data.size() >= cfg_analyze_tags.post_move_count()) {
            continue;
        }
        auto move = state.move_to_text(node->get_move());
        auto tmpstate = FastState{state};
        tmpstate.play_move(node->get_move());
        auto rest_of_pv = get_pv(tmpstate, *node);
        auto pv = move + (rest_of_pv.empty() ? "" : " " + rest_of_pv);
        auto move_eval = node->get_visits() ? node->get_raw_eval(color) : 0.0f;
        auto policy = node->get_policy();
        auto lcb = node->get_eval_lcb(color);
        auto visits = node->get_visits();
        // Need at least 2 visits for valid LCB.
        auto lcb_ratio_exceeded =
            visits > 2 && visits > max_visits * cfg_lcb_min_visit_ratio;
        // Store data in array
        sortable_data.emplace_back(move, visits, move_eval, policy, pv, lcb,
                                   lcb_ratio_exceeded);
    }
    // Sort array to decide order
    std::stable_sort(rbegin(sortable_data), rend(sortable_data));

    auto i = 0;
    // Output analysis data in gtp stream
    for (const auto& node : sortable_data) {
        if (i > 0) {
            gtp_printf_raw(" ");
        }
        gtp_printf_raw(node.get_info_string(i).c_str());
        i++;
    }
    gtp_printf_raw("\n");
}

void UCTSearch::tree_stats(const UCTNode& node) {
    size_t nodes = 0;
    size_t non_leaf_nodes = 0;
    size_t depth_sum = 0;
    size_t max_depth = 0;
    size_t children_count = 0;

    std::function<void(const UCTNode& node, size_t)> traverse =
        [&](const UCTNode& node, size_t depth) {
            nodes += 1;
            non_leaf_nodes += node.get_visits() > 1;
            depth_sum += depth;
            if (depth > max_depth) max_depth = depth;

            for (const auto& child : node.get_children()) {
                if (child.get_visits() > 0) {
                    children_count += 1;
                    traverse(*(child.get()), depth + 1);
                } else {
                    nodes += 1;
                    depth_sum += depth + 1;
                    if (depth >= max_depth) max_depth = depth + 1;
                }
            }
        };

    traverse(node, 0);

    if (nodes > 0) {
        myprintf("%.1f average depth, %zu max depth\n",
                 (1.0f * depth_sum) / nodes, max_depth);
        // non_leaf_nodes can be 0 while nodes > 0 (e.g. a timeout that left
        // every root child at <= 1 visit): guard the division.
        if (non_leaf_nodes > 0) {
            myprintf("%zu non leaf nodes, %.2f average children\n",
                     non_leaf_nodes, (1.0f * children_count) / non_leaf_nodes);
        } else {
            myprintf("%zu non leaf nodes\n", non_leaf_nodes);
        }
    }
}

// PhoenixGo GetSearchTimeoutUs (mcts_engine.cc:670-705), in centiseconds.
// The LZ TimeControl clock (driven by GTP time_settings/time_left) plays the
// role of PG's ByoYomiTimer; the cfg_time_control_* globals are
// MCTSConfig::time_control. Note the base time is already shrunk by
// overtime_factor so that Search() can add unstable/behind overtime on top
// without exceeding the clock.
int UCTSearch::get_pg_timeout_centis(const int color) const {
    auto timeout = -1;
    const auto& tc = m_rootstate.get_timecontrol();
    // LZ convention: byo-time > 0 with no stones/periods means "infinite
    // time" (see TimeControl::max_time_for_move) — but ONLY when there is no
    // main time either (benchmark()'s set_timecontrol(0,1,0,0)). A real
    // Japanese byo-yomi clock is encoded exactly the same way WITH main time
    // left (`time_settings 300 30 0`); treating it as infinite made the
    // engine ignore its clock entirely and think up to the per-move cap.
    const auto infinite_time =
        tc.maintime() <= 0
        && tc.byo_time() > 0 && tc.byo_stones() == 0 && tc.byo_periods() == 0;
    // PG's GetSearchTimeoutUs only runs when GenMove actually set a byo-yomi
    // timer; with no clock at all (`time_settings 0 0 0` -> maintime/byo both
    // zero) the PG math would yield think_time == 0, i.e. time_for_move == 0,
    // and the search would stop after the first 10 ms poll, ignoring -v/-p.
    // Skip the PG math here so the per-move cap / LZ budget bounds the search
    // (PG's own SearchWait treats timeout_us == -1 as "search to the
    // max_visits/max_playouts limit"). A real clock whose main time ran out is
    // NOT this case: remaining_time 0 must then mean "move immediately", which
    // the PG math below still produces.
    const auto no_time_control =
        tc.maintime() <= 0 && tc.byo_time() <= 0;
    if (cfg_time_control_enable && !infinite_time && !no_time_control) {
        auto overtime_factor = 1.0f;
        if (cfg_unstable_overtime_enable) {
            overtime_factor = std::max(
                overtime_factor, 1.0f + cfg_unstable_overtime_time_factor);
        }
        if (cfg_behind_overtime_enable) {
            overtime_factor = std::max(
                overtime_factor, 1.0f + cfg_behind_overtime_time_factor);
        }
        // PG's ByoYomiTimer path has exactly one safety margin, reserved_time,
        // and this fork ships it at PG's 1.0s. The LZ clock the GTP `Lagbuffer`
        // option tunes lives in TimeControl::max_time_for_move, which the PG
        // path below bypasses entirely - so without this the option (default
        // 100 centiseconds, advertised as up to 3000) silently does nothing,
        // and a GUI that raises it to survive a slow still-life still flags.
        // Widen the single PG margin rather than subtract twice, so the
        // defaults stay bit-identical to PhoenixGo.
        const auto reserved = std::max(cfg_time_control_reserved_time,
                                       cfg_lagbuffer_cs / 100.0f);
        const auto movenum = static_cast<int>(m_rootstate.get_movenum());
        const auto remain_time = tc.remaining_time(color) / 100.0f;
        const auto byo_time = tc.byo_time() / 100.0f;
        // GTP time_settings byo-time is the byo-yomi PERIOD time: for Canadian
        // byo-yomi (byo_stones > 0) the period is shared by all stones, so the
        // per-move budget is byo_time / stones — exactly what
        // TimeControl::max_time_for_move computes. Using the raw period as a
        // per-move floor (as PG's GetSearchTimeoutUs does with its own
        // per-move byo_yomi_time) would make the engine spend e.g. 22 s per
        // move on `time_settings 600 30 10` and drain the main clock ~3x too
        // fast.
        const auto byo_per_move =
            tc.byo_stones() > 0 ? byo_time / tc.byo_stones() : byo_time;
        float think_time;
        if (remain_time > 0) {
            think_time = remain_time
                / (cfg_time_control_c_denom
                   + std::max(cfg_time_control_c_maxply - movenum, 0));
            // min-time floor BEFORE the envelope shrink, not after: the
            // shrink exists so base*overtime_factor stays inside
            // remain-reserved (see the header comment above); a floor
            // applied after it re-raises the base past the cap and
            // base*overtime_factor breaks the envelope (R=10s, res=1s,
            // of=1.3, min=8s -> base=8.0, overtime=2.4, spend 10.4s > 9s,
            // eating the reserved endgame budget). The envelope is the
            // clock; a floor that does not fit it is capped like the
            // unshrunk base. The byo floor below deliberately re-raises
            // past the main envelope (the byo pool is a separate budget),
            // so it stays after the shrink.
            think_time = std::max(think_time, cfg_time_control_min_time);
            think_time = std::min(
                think_time,
                (remain_time - reserved) / overtime_factor);
            if (movenum >= cfg_time_control_byo_after) {
                think_time = std::max(
                    think_time,
                    (byo_per_move - reserved) / overtime_factor);
            }
        } else {
            think_time =
                (byo_per_move - reserved) / overtime_factor;
            // Byo-only branch: the byo pool is the budget, so min_time
            // keeps its original post-computation place (relative order
            // unchanged).
            think_time = std::max(think_time, cfg_time_control_min_time);
        }
        // Clamp at zero: think_time can go slightly negative when the clock is
        // nearly exhausted (remain - reserved < 0), and this is centiseconds —
        // truncation of a value in (-0.02, -0.01] lands exactly on -1, which is
        // the "no time control configured" sentinel checked below (and at the
        // cap). A negative budget is never meaningful: PG computes the same
        // formula in microseconds, where the sentinel is unreachable.
        //
        // Clamp the product too: a guard-maximal clock (time_settings
        // 21474836 0 0, the seconds_to_centis ceiling) yields
        // think_time = 21474836.0f, and 21474836.0f * 100.0f rounds UP to
        // 2^31 in float (spacing 128 in [2^30, 2^31)), making the int cast
        // UB (x86 cvttss2si: INT_MIN -> timeout 0 -> instant move). The
        // largest float product below 2^31 is 16777215*128 = 2147483520 —
        // exactly representable, so the min is exact and the cast defined.
        timeout = std::max(0, static_cast<int>(std::min(
            think_time * 100.0f, 2147483520.0f)));
    }
    if (cfg_timeout_ms_per_step > 0) {
        // Clamp the floor: values below 10 ms would truncate to cap == 0
        // and stop the search after the first 10 ms poll.
        const auto cap = std::max(1, cfg_timeout_ms_per_step / 10);  // ms -> centis
        if (timeout == -1 || cap < timeout) {
            timeout = cap;
        }
    }
    if (timeout == -1) {
        // No time control configured at all: keep the LZ budget so the search
        // always has a finite time_for_move.
        timeout = m_rootstate.get_timecontrol().max_time_for_move(
            m_rootstate.board.get_boardsize(), color, m_rootstate.get_movenum());
        if (timeout <= 0) {
            // Still no clock (max_time_for_move returns 0 for a zero clock):
            // no time limit, stop only at the -v/-p visit/playout limits
            // (LZ "infinite" sentinel, matching PG's timeout_us == -1).
            timeout = 31 * 24 * 60 * 60 * 100;
        }
    }
    return timeout;
}

bool UCTSearch::should_resign(const passflag_t passflag, const float besteval) {
    if (passflag & UCTSearch::NORESIGN) {
        // resign not allowed
        return false;
    }

    if (cfg_resignpct == 0) {
        // resign not allowed
        return false;
    }

    const size_t num_intersections =
        m_rootstate.board.get_boardsize() * m_rootstate.board.get_boardsize();
    const auto movenum = m_rootstate.get_movenum();
    // 开局不认输缓冲：PG 允许任何手数认输，但低访问数 + 根噪声（--noise
    // 训练模式）下开局 eval 波动大，前 ~20 手先禁止认输，避免偶发"一手没下
    // 完就认输"。LZ 原版是前 num_intersections/4 (~90) 手，PG 是 0，这里取折中。
    if (movenum < num_intersections / 18) {
        return false;
    }

    const auto color = m_rootstate.board.get_to_move();

    const auto is_default_cfg_resign = cfg_resignpct < 0;
    const auto resign_threshold =
        0.01f * (is_default_cfg_resign ? 10 : cfg_resignpct);
    // PhoenixGo: resign_mode=0 (see PhoenixGo mcts_engine.cc:1000)
    // v_resign = max(root_action, mean_action[choice])
    // Both root and best move must be below threshold to resign.
    const auto root_eval = m_root->get_visits() > 0
        ? m_root->get_raw_eval(color) : besteval;
    if (std::max(root_eval, besteval) > resign_threshold) {
        // eval > cfg_resign
        return false;
    }

    if ((m_rootstate.get_handicap() > 0) && (color == FastBoard::WHITE)
        && is_default_cfg_resign) {
        const auto handicap_resign_threshold =
            resign_threshold / (1 + m_rootstate.get_handicap());

        // Blend the thresholds for the first ~215 moves.
        auto blend_ratio = std::min(1.0f, movenum / (0.6f * num_intersections));
        auto blended_resign_threshold =
            blend_ratio * resign_threshold
            + (1 - blend_ratio) * handicap_resign_threshold;
        if (besteval > blended_resign_threshold) {
            // Allow lower eval for white in handicap games
            // where opp may fumble.
            return false;
        }
    }

    if (!m_rootstate.is_move_legal(color, FastBoard::RESIGN)) {
        return false;
    }

    return true;
}

int UCTSearch::get_best_move(const passflag_t passflag) {
    int color = m_rootstate.board.get_to_move();

    auto max_visits = 0;
    for (const auto& node : m_root->get_children()) {
        max_visits = std::max(max_visits, node->get_visits());
    }

    // Make sure best is first
    m_root->sort_children(color, cfg_lcb_min_visit_ratio * max_visits);

    // 温度采样对齐 AlphaGo Zero 论文：
    //   对弈模式 (cfg_random_cnt=0): 不采样，直接选最大访问量手（argmax）
    //   训练模式 (cfg_noise=true, cfg_random_temp=1.0, cfg_random_cnt=30):
    //     前30手T=1.0探索，第31手起转贪婪
    // 论文: "MCTS plays at temperature T=1 for first 30 moves, then T≈0 (argmax)"
    auto movenum = int(m_rootstate.get_movenum());
    // v0.2.0 KataGo: chosenMoveTemperature with halflife decay
    // T = max(chosen_move_temp, early * 0.5^(movenum/halflife))
    // KataGo's default halflife=19 means the temperature has already halved
    // by move 19 and is essentially greedy by midgame, which is smoother than
    // LZ's hard 30-move cutoff.
    auto sample_temp = 0.0f;
    if (cfg_chosen_move_temp_enable) {
        sample_temp = cfg_chosen_move_temp_early
                      * std::pow(0.5f,
                                 movenum
                                     / std::max(1.0f,
                                                cfg_chosen_move_temp_halflife));
        sample_temp = std::max(sample_temp, cfg_chosen_move_temp);
    } else if (movenum < cfg_random_cnt) {
        sample_temp = cfg_random_temp;
    }

    if (sample_temp > 0.0f) {
        m_root->randomize_first_proportionally(sample_temp);
    }

    UCTNode* best;
    if (sample_temp > 0.0f) {
        // Temperature sampling already moved the pick to the front.
        best = m_root->get_first_child();
    } else {
        // PhoenixGo get_best_move_mode=0 (mcts_engine.cc GetBestMove):
        // pick the child with the most visits. Do NOT use the LCB sort for
        // the actual selection, or close races would pick the LCB-best move
        // instead of the visit leader like PG does.
        best = nullptr;
        auto best_visits = -1;
        for (const auto& node : m_root->get_children()) {
            const auto visits = node.get_visits();
            if (visits > best_visits) {
                best_visits = visits;
                best = node.get();
            }
        }
        assert(best != nullptr);
    }

    auto bestmove = best->get_move();
    auto besteval =
        best->first_visit() ? 0.5f : best->get_raw_eval(color);

    // do we want to fiddle with the best move because of the rule set?
    if (passflag & UCTSearch::NOPASS) {
        // were we going to pass?
        if (bestmove == FastBoard::PASS) {
            UCTNode* nopass = m_root->get_nopass_child(m_rootstate);

            if (nopass != nullptr) {
                myprintf("Preferring not to pass.\n");
                bestmove = nopass->get_move();
                if (nopass->first_visit()) {
                    besteval = 1.0f;
                } else {
                    besteval = nopass->get_raw_eval(color);
                }
            } else {
                myprintf("Pass is the only acceptable move.\n");
            }
        }
    } else if (!cfg_dumbpass) {
        const auto relative_score =
            (color == FastBoard::BLACK ? 1 : -1) * m_rootstate.final_score();
        if (bestmove == FastBoard::PASS) {
            // Either by forcing or coincidence passing is
            // on top...check whether passing loses instantly
            // do full count including dead stones.
            // In a reinforcement learning setup, it is possible for the
            // network to learn that, after passing in the tree, the two last
            // positions are identical, and this means the position is only won
            // if there are no dead stones in our own territory (because we use
            // Trump-Taylor scoring there). So strictly speaking, the next
            // heuristic isn't required for a pure RL network, and we have
            // a commandline option to disable the behavior during learning.
            // On the other hand, with a supervised learning setup, we fully
            // expect that the engine will pass out anything that looks like
            // a finished game even with dead stones on the board (because the
            // training games were using scoring with dead stone removal).
            // So in order to play games with a SL network, we need this
            // heuristic so the engine can "clean up" the board. It will still
            // only clean up the bare necessity to win. For full dead stone
            // removal, kgs-genmove_cleanup and the NOPASS mode must be used.

            // Do we lose by passing?
            if (relative_score < 0.0f) {
                myprintf("Passing loses :-(\n");
                // Find a valid non-pass move.
                UCTNode* nopass = m_root->get_nopass_child(m_rootstate);
                if (nopass != nullptr) {
                    myprintf("Avoiding pass because it loses.\n");
                    bestmove = nopass->get_move();
                    if (nopass->first_visit()) {
                        besteval = 1.0f;
                    } else {
                        besteval = nopass->get_raw_eval(color);
                    }
                } else {
                    myprintf("No alternative to passing.\n");
                }
            } else if (relative_score > 0.0f) {
                myprintf("Passing wins :-)\n");
            } else {
                myprintf("Passing draws :-|\n");
                // Find a valid non-pass move.
                const auto nopass = m_root->get_nopass_child(m_rootstate);
                if (nopass != nullptr && !nopass->first_visit()) {
                    const auto nopass_eval = nopass->get_raw_eval(color);
                    if (nopass_eval > 0.5f) {
                        myprintf("Avoiding pass because there could be a winning alternative.\n");
                        bestmove = nopass->get_move();
                        besteval = nopass_eval;
                    }
                }
                if (bestmove == FastBoard::PASS) {
                    myprintf("No seemingly better alternative to passing.\n");
                }
            }
        } else if (m_rootstate.get_last_move() == FastBoard::PASS) {
            // Opponents last move was passing.
            // We didn't consider passing. Should we have and
            // end the game immediately?

            if (!m_rootstate.is_move_legal(color, FastBoard::PASS)) {
                myprintf("Passing is forbidden, I'll play on.\n");
            } else if (relative_score < 0.0f) {
                myprintf("Passing loses, I'll play on.\n");
            } else if (relative_score > 0.0f) {
                myprintf("Passing wins, I'll pass out.\n");
                bestmove = FastBoard::PASS;
            } else {
                myprintf("Passing draws, make it depend on evaluation.\n");
                if (besteval < 0.5f) {
                    bestmove = FastBoard::PASS;
                }
            }
        }
    }

    // if we aren't passing, should we consider resigning?
    if (bestmove != FastBoard::PASS) {
        if (should_resign(passflag, besteval)) {
            myprintf("Eval (%.2f%%) looks bad. Resigning.\n",
                     100.0f * besteval);
            bestmove = FastBoard::RESIGN;
        }
    }

    return bestmove;
}

std::string UCTSearch::get_pv(FastState& state, const UCTNode& parent) {
    if (!parent.has_children()) {
        return std::string();
    }

    if (parent.expandable()) {
        // Not fully expanded. This means someone could expand
        // the node while we want to traverse the children.
        // Avoid the race conditions and don't go through the rabbit hole
        // of trying to print things from this node.
        return std::string();
    }

    auto& best_child = parent.get_best_root_child(state.get_to_move());
    if (best_child.first_visit()) {
        return std::string();
    }
    auto best_move = best_child.get_move();
    // A tree edge was legal (an empty vertex) when its child was created, and
    // in a consistent walk `state` is exactly that position. If the vertex is
    // occupied here the caller is walking the tree against a position it does
    // not match (e.g. a stale root); playing would trip update_board's
    // assert / corrupt the board in NDEBUG builds. Omit this move and the
    // rest of the line instead of replaying it.
    if (best_move != FastBoard::PASS
        && state.board.get_state(best_move) != FastBoard::EMPTY) {
        return std::string();
    }
    auto res = state.move_to_text(best_move);

    state.play_move(best_move);

    auto next = get_pv(state, best_child);
    if (!next.empty()) {
        res.append(" ").append(next);
    }
    return res;
}

std::string UCTSearch::get_analysis(const int playouts) {
    FastState tempstate = m_rootstate;
    int color = tempstate.board.get_to_move();

    auto pvstring = get_pv(tempstate, *m_root);
    // Root can have 0 visits when create_children() could not run (terminal
    // position with two passes): get_raw_eval divides by the visit count, so
    // report a neutral 50% instead of NaN (or tripping its debug assert).
    float winrate = m_root->get_visits() > 0
        ? 100.0f * m_root->get_raw_eval(color) : 50.0f;
    return str(boost::format("Playouts: %d, Win: %5.2f%%, PV: %s")
               % playouts % winrate % pvstring.c_str());
}

// PhoenixGo MCTSDebugger::GetDebugStr (mcts_debugger.cc:55-77), one line of
// root statistics in PG's own shape, so a controller written against PG's
// GTP log can parse this fork's output the same way.
//
// Mapping notes, recorded so nobody "fixes" them later:
//   * PG prints GoFunction::IdToStr(root->move), i.e. the root node's own move.
//     The fork's root node is the position being searched and carries no move
//     of its own, so the position's last move is the faithful analogue
//     ("none" before any stone is played). The cached "last move" string is
//     the exception: PG caches it after playing the move and re-rooting, so
//     its lastmove names the move just played; the fork caches before GTP
//     plays the decided move and therefore receives it via played_move.
//   * PG caches the string with the NEW root's statistics (post-move
//     re-root); the fork reports the decision-point root's statistics, which
//     is the richer information and the same class of documented
//     approximation as the p=/height= omissions below.
//   * `p=` (the root's prior probability) is omitted: PG's root prior is always
//     1.0 and reporting it would be noise. The interesting prior is the best
//     child's, which dump_stats already prints.
//   * `height=` / `avg_height=` (PG's MCTSSearchMonitor) and `global_step=` (a
//     TensorFlow training step this fork does not track) are omitted rather
//     than reported as a fake 0.
//   * `winrate=` is get_raw_eval() * 100, NOT (q + 1) * 50: get_raw_eval
//     returns a [0,1] win rate for the side to move (UCTNode.cpp:365-377),
//     while PG's root_action is an action value in [-1,1]. The (q+1)*50 form
//     only applies to PG's dimension and reported 75% for a level 50% root.
std::string UCTSearch::get_debug_info(int played_move) {
    const int color = m_rootstate.get_to_move();
    const auto nth = std::to_string(m_rootstate.get_movenum() + 1);
    const std::string side = color == FastBoard::BLACK ? "b" : "w";

    // NO_VERTEX (0) is the "no move yet" sentinel on a fresh board and the
    // "no override" sentinel for played_move (a real vertex is never 0, a
    // pass is PASS (-1), a resignation RESIGN (-2)). `last >= 0` here once
    // let NO_VERTEX through into move_to_text(), whose debug assert
    // (FastBoard.cpp:448) then fired on every first genmove of a fresh game.
    // Test NO_VERTEX explicitly; an actual pass prints as "pass", matching
    // PG's IdToStr(COORD_PASS), and a decided resignation prints "resign".
    const auto last = played_move != FastBoard::NO_VERTEX
                          ? played_move : m_rootstate.get_last_move();
    const std::string lastmove =
        last == FastBoard::NO_VERTEX ? std::string("none")
                                     : m_rootstate.move_to_text(last);

    const int visits = m_root->get_visits();
    // get_raw_eval divides by the visit count; a root with no children (two
    // passes) has none, and the network value alone is all we can report.
    const float q = visits > 0 ? m_root->get_raw_eval(color) : 0.0f;
    const float v = m_root->get_net_eval(color);

    std::string info = nth + "th move(" + side + "): " + lastmove
                       + ", winrate=" + std::to_string(q * 100.0f)
                       + "%, N=" + std::to_string(visits)
                       + ", Q=" + std::to_string(q)
                       + ", v=" + std::to_string(v);
    if (m_playouts > 0) {
        // PG's m_simulation_counter. The fork counts per think() in m_playouts
        // and across the ponder+think window in m_window_sims; report the
        // window count, which is what PG's counter means.
        info += ", sims=" + std::to_string(m_window_sims.load());
    }
    if (m_root->has_children()) {
        // PG reports this separately as GetMainMovePath(0).
        //
        // Walk the tree against the snapshot it was grown on, not the live
        // game: GTP's play/genmove advance m_rootstate (== game) as soon as a
        // move is played, while m_root is only re-rooted at the *next*
        // think()/ponder() (update_root). Between commands the tree lags one
        // move behind, and get_pv replaying the best child onto the live
        // state then plays a stone onto an occupied vertex (FullBoard
        // assert / silent hash corruption in NDEBUG). m_last_rootstate is
        // written when a search segment ends and always matches m_root's
        // position. Before the first think() the fresh tree has no walkable
        // children, so the live-state fallback is only reachable when it is
        // consistent (no search ran since the last update_root).
        FastState tmp = m_last_rootstate ? FastState(*m_last_rootstate)
                                         : m_rootstate;
        const auto pv = get_pv(tmp, *m_root);
        if (!pv.empty()) {
            info += ", PV: " + pv;
        }
    }
    return info;
}

void UCTSearch::update_last_move_debug_info(int played_move) {
    // PG's MCTSDebugger::UpdateLastMoveDebugStr: a plain cache write, called
    // from MCTSEngine::Move so the string describes the move just played.
    // The fork calls it at the end of think(), before GTP has played the
    // decided move, so the caller supplies it (see get_debug_info).
    m_last_move_debug_str = get_debug_info(played_move);
}

bool UCTSearch::is_running() const {
    return m_run && UCTNodePointer::get_tree_size() < cfg_max_tree_size;
}

// DEAD CODE, deliberately kept: its only historical caller was
// have_alternate_moves() (see below), which now always returns true for PG
// alignment, so nothing calls this any more. Upstream Leela Zero still carries
// it for the same reason. Kept as the reference implementation of the
// playouts-left time model in case a future time-management option needs it;
// its division is guarded by the elapsed/playout thresholds below.
int UCTSearch::est_playouts_left(const int elapsed_centis,
                                 const int time_for_move) const {
    auto playouts = m_playouts.load();
    const auto playouts_left =
        std::max(0, std::min(m_maxplayouts - playouts,
                             m_maxvisits - m_root->get_visits()));

    // Wait for at least 1 second and 100 playouts
    // so we get a reliable playout_rate.
    if (elapsed_centis < 100 || playouts < 100) {
        return playouts_left;
    }
    const auto playout_rate = 1.0f * playouts / elapsed_centis;
    const auto time_left = std::max(0, time_for_move - elapsed_centis);
    return std::min(playouts_left,
                    static_cast<int>(std::ceil(playout_rate * time_left)));
}

bool UCTSearch::have_alternate_moves(const int elapsed_centis,
                                     const int time_for_move) {
    // PhoenixGo: PG has no prune_noncontenders / have_alternate_moves concept.
    // (see PhoenixGo mcts_engine.cc Search() - no candidate pruning)
    // Always return true to let search continue until time/visit limit
    // or PhoenixGo early_stop triggers.
    //
    // LZ's prune_noncontenders() - which used to be called from here to drop
    // root children that could no longer win the race - has been removed
    // entirely, declaration and definition both. It was pure dead code here,
    // and its trailing assert was wrong anyway (an all-children-pruned pass
    // makes pruned_nodes == children.size(), which the assert rejected).
    // Do not re-add it without also restoring its declaration in UCTSearch.h,
    // and note that AGENT_NOTES §1.4 lists "have_alternate_moves always true"
    // as deliberate PG alignment, not an oversight.
    (void)elapsed_centis;
    (void)time_for_move;
    return true;
}

bool UCTSearch::stop_thinking(const int elapsed_centis,
                              const int time_for_move) const {
    return m_playouts >= m_maxplayouts || m_root->get_visits() >= m_maxvisits
           || elapsed_centis >= time_for_move;
}

// PhoenixGo: CheckEarlyStop (see PhoenixGo mcts_engine.cc:583-616)
// Stop early if best move's visit lead > estimated remaining sims.
bool UCTSearch::check_early_stop(const int time_for_move_centis,
                                 const int elapsed_centis) {
    // Threshold on the PG-style window counter (m_window_sims): with PG's
    // default background search the pondering simulations already satisfy it,
    // so early stop is active from the start of the real search. Without
    // pondering the window restarts at each think() and the threshold applies
    // per move, exactly as before.
    const auto window_sims = m_window_sims.load();
    if (!cfg_early_stop_enable
        || window_sims < static_cast<uint64_t>(cfg_early_stop_sims_threshold)) {
        return false;
    }
    // Find top 2 visit counts among root children.
    int max_visit[2] = {0, 0};
    for (const auto& node : m_root->get_children()) {
        if (!node->valid()) continue;
        const auto vc = node->get_visits();
        if (vc > max_visit[1]) {
            if (vc > max_visit[0]) {
                max_visit[1] = max_visit[0];
                max_visit[0] = vc;
            } else {
                max_visit[1] = vc;
            }
        }
    }
    if (elapsed_centis <= 0) return false;
    // PG: remain_sims = simulations * (timeout - elapsed) / elapsed
    // Clamp the remaining budget at 0: once elapsed exceeds the (possibly
    // overtime-extended) budget the subtraction goes negative and the
    // "lead > remain_sims" test below would trivially fire on the next poll
    // even when the top two moves are tied.
    // The projection deliberately uses this move's own rate
    // (m_playouts / elapsed_of_this_move), which is the correct rate for the
    // remaining budget of THIS move. Only the threshold above uses the PG
    // window counter; PG itself divides its window counter by its window
    // timer (both span ponder+search), which the fork approximates from the
    // think() start.
    auto remain_sims = std::max(
        0.0f, static_cast<float>(m_playouts.load())
                  * (time_for_move_centis - elapsed_centis) / elapsed_centis);
    if (cfg_early_stop_sims_factor > 0.0f) {
        remain_sims *= cfg_early_stop_sims_factor;
    }
    if (max_visit[0] - max_visit[1] > remain_sims) {
        myprintf("PG early stop: top1=%d top2=%d diff=%d remain_sims=%.0f\n",
                 max_visit[0], max_visit[1],
                 max_visit[0] - max_visit[1], remain_sims);
        return true;
    }
    return false;
}

// PhoenixGo: CheckUnstable (see PhoenixGo mcts_engine.cc:618-644)
// True if most-visited child != highest-Q child.
bool UCTSearch::check_unstable() {
    if (!cfg_unstable_overtime_enable) return false;
    const auto color = m_rootstate.board.get_to_move();
    auto n_best = -1;
    auto n_best_visits = -1;
    auto q_best = -1;
    auto q_best_eval = std::numeric_limits<float>::lowest();
    auto idx = 0;
    for (const auto& node : m_root->get_children()) {
        if (node->valid()) {
            const auto visits = node->get_visits();
            // PG's mean_action is plain total_action/visit_count with NO
            // virtual loss adjustment (mcts_engine.cc:628-634), and PG assigns
            // 0.0 - "even" - to a child with zero visits, so an unexplored move
            // outranks every explored one that still looks losing. get_eval()
            // would fold virtual losses into the mean (and with 8 search
            // threads on the root those losses dominate this very moment), and
            // skipping zero-visit children inverts the comparison in exactly
            // the positions this check exists for. get_raw_eval(color) defaults
            // virtual_loss to 0; 0.5f is PG's 0.0 on the [0,1] winrate scale.
            const auto eval = (visits > 0) ? node->get_raw_eval(color) : 0.5f;
            if (visits > n_best_visits) {
                n_best_visits = visits;
                n_best = idx;
            }
            if (eval > q_best_eval) {
                q_best_eval = eval;
                q_best = idx;
            }
        }
        idx++;
    }
    // PG: n_best != q_best means unstable.
    // Note: PG mean_action is child-perspective value in [-1,1];
    // LZ get_raw_eval(color) is `color`-perspective winrate in [0,1].
    // Both measure "good for current side", argmax is equivalent.
    return (n_best != q_best && n_best >= 0 && q_best >= 0);
}

// PhoenixGo: CheckBehind (see PhoenixGo mcts_engine.cc:646-668)
// True if the position is "behind": either the best move is resign-worthy, or
// best move's winrate < act_threshold (mapped to LZ [0,1] scale).
bool UCTSearch::check_behind() {
    if (!cfg_behind_overtime_enable) return false;
    const auto color = m_rootstate.board.get_to_move();
    auto best_visits = 0;
    auto best_eval = 0.0f;
    auto has_best = false;
    // PG get_best_move_mode=0: pick by visit count.
    for (const auto& node : m_root->get_children()) {
        if (!node->valid()) continue;
        const auto visits = node->get_visits();
        if (!has_best || visits > best_visits) {
            best_visits = visits;
            // PG's mean_action here is the plain mean too (mcts_engine.cc:660-
            // 661), with 0.0 = "even" for a zero-visit child; see check_unstable
            // above for why get_eval()/0.0f was the wrong mapping.
            best_eval = (visits > 0) ? node->get_raw_eval(color) : 0.5f;
            has_best = true;
        }
    }
    if (!has_best || best_visits == 0) return false;
    // PG CheckBehind first calls GetBestMove(v_resign); if it returns RESIGN,
    // the position is resign-worthy and therefore "behind" — return true
    // immediately (mcts_engine.cc:651-655). Without this short-circuit a
    // position bad enough to resign can still have a near-zero-visit child
    // whose best_eval sits just above winrate_threshold, denying behind-overtime
    // in exactly the worst positions.
    if (should_resign(UCTSearch::NORMAL, best_eval)) {
        myprintf("PG behind overtime: best move resign-worthy\n");
        return true;
    }
    // PG: mean_action < act_threshold (0.0) means behind.
    // LZ mapping: winrate = (mean_action + 1) / 2, so threshold maps the same way.
    const auto winrate_threshold =
        (cfg_behind_overtime_act_threshold + 1.0f) / 2.0f;
    if (best_eval < winrate_threshold) {
        myprintf("PG behind overtime: best_eval=%.3f < threshold=%.3f\n",
                 best_eval, winrate_threshold);
        return true;
    }
    return false;
}

// PhoenixGo: GetSearchOvertimeUs (see PhoenixGo mcts_engine.cc:709-720)
// Returns extra time (centiseconds) when unstable or behind.
int UCTSearch::get_overtime_centis(const int base_time_centis) {
    // Overtime is only sound on top of a base that get_pg_timeout_centis()
    // already shrank by overtime_factor (see the invariant comment there).
    // When the PG path did not run -- PG Time Control disabled, which routes
    // the budget through TimeControl::max_time_for_move() instead -- the base
    // is NOT shrunk, so adding up to cfg_behind_overtime_time_factor on top
    // would systematically overspend the clock by that much on every move the
    // engine is behind or the position is unstable. Gate it to keep the two
    // budget sources symmetric with their own margin policy.
    if (!cfg_time_control_enable) {
        return 0;
    }
    if (base_time_centis > 0) {
        // Clamp so base+overtime stays inside int: base can be INT_MAX
        // (max_time_for_move clamps there) and think() adds the two in int.
        // Widen the float product to double for an exact bound — float(INT_MAX
        // - base) can round up past INT_MAX. Normal budgets sit far below the
        // bound, so the returned value is bit-identical to the unclamped cast.
        const auto headroom =
            static_cast<double>(std::numeric_limits<int>::max()) - base_time_centis;
        if (check_unstable()) {
            return static_cast<int>(std::min(
                static_cast<double>(base_time_centis * cfg_unstable_overtime_time_factor),
                headroom));
        }
        if (check_behind()) {
            return static_cast<int>(std::min(
                static_cast<double>(base_time_centis * cfg_behind_overtime_time_factor),
                headroom));
        }
    }
    return 0;
}

void UCTWorker::operator()() {
    try {
        do {
            auto currstate = std::make_unique<GameState>(m_rootstate);
            auto result = m_search->play_simulation(*currstate, m_root);
            if (result.valid()) {
                m_search->increment_playouts();
            }
        } while (m_search->is_running());
    } catch (NetworkHaltException&) {
        // intentionally empty
    }
}

void UCTSearch::increment_playouts() {
    m_playouts++;
    // PG's m_simulation_counter counts every simulation of the current search
    // window (ponder + think), not just this think() call — see m_window_sims.
    m_window_sims++;
}

int UCTSearch::think(const int color, const passflag_t passflag) {
    // Start counting time for us
    m_rootstate.start_clock(color);

    // set up timing info
    Time start;

    // PG's early_stop window (m_window_sims): if pondering ran since the last
    // think(), the window stays open and its simulations count toward the
    // sims threshold (PG's enable_background_search=1 behaviour). Without
    // pondering (--noponder self-play, --benchmark, or a controller that
    // disabled it) each think() starts a fresh window, which is PG's
    // enable_background_search=0 behaviour and the pre-existing per-move
    // semantics.
    if (!m_pondered) {
        m_window_sims = 0;
    }
    m_pondered = false;

    // Mirror ponder()'s disable_reuse entry guard: a restricted think() must
    // not reuse a tree whose children were expanded WITHOUT the
    // restrictions. Expansion-time filtering (UCTNode.cpp:144) only acts on
    // fresh expansion and kill_superkos only tests superko/PASS, so on a
    // reused tree the avoid/allow tags would be silently ignored entirely
    // (ponder guards the same hazard at its own entry; this is the
    // think-side entry half — the exit half is the restricted save below).
    if (cfg_analyze_tags.has_move_restrictions()) {
        m_last_rootstate.reset(nullptr);
    }

    update_root();
    // set side to move
    m_rootstate.board.set_to_move(color);

    auto time_for_move = get_pg_timeout_centis(color);

    myprintf("Thinking at most %.1f seconds...\n", time_for_move / 100.0f);

    // create a sorted list of legal moves (make sure we
    // play something legal and decent even in time trouble)
    m_root->prepare_root_node(m_network, color, m_nodes, m_rootstate);

    m_run = true;
    int cpus = cfg_num_threads;
    ThreadGroup tg(thread_pool);
    for (int i = 0; i < cpus; i++) {
        tg.add_task(UCTWorker(m_rootstate, this, m_root.get()));
    }

    // PhoenixGo time management state (see PhoenixGo mcts_engine.cc:722-733 Search)
    // total_time may be extended by overtime when base time expires.
    auto total_time = time_for_move;
    auto overtime_checked = false;
    // long long: elapsed_centis*10 (ms) overflows int past ~24.8 days of
    // thinking, reachable with an INT_MAX-centis budget (UB).
    auto last_early_stop_check = 0LL;

    auto keeprunning = true;
    auto last_update = 0;
    auto last_output = 0;
    do {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));

        Time elapsed;
        int elapsed_centis = Time::timediff_centis(start, elapsed);

        if (cfg_analyze_tags.interval_centis()
            && elapsed_centis - last_output
                   > cfg_analyze_tags.interval_centis()) {
            last_output = elapsed_centis;
            output_analysis(m_rootstate, *m_root);
        }

        // output some stats every few seconds
        // check if we should still search
        if (!cfg_quiet && elapsed_centis - last_update > 250) {
            last_update = elapsed_centis;
            myprintf("%s\n", get_analysis(m_playouts.load()).c_str());
        }

        // PhoenixGo: when base time expires, check for overtime
        // (see PhoenixGo mcts_engine.cc:729-730 GetSearchOvertimeUs)
        if (!overtime_checked && elapsed_centis >= time_for_move) {
            const auto overtime = get_overtime_centis(time_for_move);
            total_time = time_for_move + overtime;
            overtime_checked = true;
            if (overtime > 0) {
                myprintf("PhoenixGo overtime: +%d centis\n", overtime);
            }
        }

        // PhoenixGo: early stop check every check_every_ms
        // (see PhoenixGo mcts_engine.cc:751-763 SearchWait)
        // NOTE: elapsed_centis is in centiseconds, cfg_early_stop_check_every_ms
        // is in milliseconds — convert elapsed to ms before comparing, otherwise
        // the check would fire 10x too slowly (every 1s instead of every 100ms).
        if (cfg_early_stop_enable
            && elapsed_centis * 10LL - last_early_stop_check
                   >= cfg_early_stop_check_every_ms) {
            last_early_stop_check = elapsed_centis * 10LL;
            if (check_early_stop(total_time, elapsed_centis)) {
                // PG SearchWait(!is_overtime): if early-stop fires in the base
                // phase, re-test against the overtime-extended budget before
                // actually stopping. A position that is unstable/behind would
                // be granted overtime (get_overtime_centis > 0); if the extra
                // budget makes the visit lead NOT decisive anymore, PG breaks
                // out of the base loop and continues into the overtime phase
                // instead of stopping. Stopping outright here would defeat
                // overtime exactly in the unsettled positions it protects.
                const auto overtime = get_overtime_centis(time_for_move);
                if (overtime_checked || overtime <= 0) {
                    keeprunning = false;
                    break;
                }
                if (check_early_stop(time_for_move + overtime,
                                     elapsed_centis)) {
                    // PG accepts the early stop here (mcts_engine.cc:762
                    // `return`), but that return only leaves the BASE
                    // SearchWait: Search() then enters the overtime phase
                    // UNCONDITIONALLY (mcts_engine.cc:729-730
                    // `GetSearchOvertimeUs` + `SearchWait(overtime_us,
                    // true)`). So enter a final overtime window measured from
                    // NOW -- PG's overtime deadline is t_return + overtime_us,
                    // NOT base_deadline + overtime_us (its SearchWait re-anchors
                    // the window on entry, mcts_engine.cc:749). The loop's next
                    // early-stop check then cuts the window short, exactly like
                    // PG's overtime phase returning at its first
                    // CheckEarlyStop: the projection there uses only the
                    // overtime window as remaining budget, which is smaller
                    // than the base+overtime projection that just fired, so
                    // the lead stays decisive and PG stops after ~one check
                    // interval. If the lead stops being decisive, the whole
                    // window is searched, which is PG's behaviour too.
                    // Widen the sum: elapsed can exceed the base budget, so
                    // elapsed+overtime could overflow int (UB). Clamp at
                    // INT_MAX; reachable values are unchanged.
                    total_time = static_cast<int>(std::min(
                        static_cast<long long>(elapsed_centis) + overtime,
                        static_cast<long long>(std::numeric_limits<int>::max())));
                    overtime_checked = true;
                } else {
                    // Overtime would keep the search alive: extend total_time
                    // and let the loop run into the overtime phase (matches
                    // PG's outer Search() calling SearchWait(overtime_us,
                    // true) after the base loop's `break; // don't early
                    // stop`).
                    //
                    // PG does the same, not less: its SearchWait "break; // don't
                    // early stop" only leaves the polling loop and falls through
                    // to the trailing `Join(timeout_us - now)` (mcts_engine.cc
                    // SearchWait), which still waits out the remaining base time;
                    // Search() then adds the overtime window on top. So PG's total
                    // search is base + overtime, exactly like the total_time here.
                    // get_pg_timeout_centis already shrinks the base time by
                    // overtime_factor ((remain - reserved) / overtime_factor), so
                    // base + overtime is exactly the clock budget the shrink was
                    // computed for and the fork never risks a flag. (An earlier
                    // comment claimed PG replaces the unspent base time with the
                    // overtime phase — that was a misreading of the break.)
                    total_time = time_for_move + overtime;
                    overtime_checked = true;
                }
                if (overtime > 0) {
                    myprintf("PhoenixGo overtime: +%d centis\n", overtime);
                }
            }
        }

        keeprunning = is_running();
        keeprunning &= !stop_thinking(elapsed_centis, total_time);
        keeprunning &= have_alternate_moves(elapsed_centis, total_time);
    } while (keeprunning);

    // Make sure to post at least once.
    if (cfg_analyze_tags.interval_centis() && last_output == 0) {
        output_analysis(m_rootstate, *m_root);
    }

    // Stop the search.
    m_run = false;
    m_network.drain_evals();
    // Resume evals even if wait_all() rethrows: a worker exception that is
    // NOT NetworkHaltException (the only one UCTWorker catches — e.g.
    // bad_alloc from the per-simulation GameState copy under memory
    // pressure) is stored in the packaged task and rethrown by wait_all().
    // Without this pairing m_eval_drain would stay true forever, so every
    // later get_output_internal() would throw NetworkHaltException and the
    // engine could never search again. The rethrow keeps the existing
    // (terminate) outcome; this only removes the permanent-halt landmine
    // for any caller that ever catches upstream.
    try {
        tg.wait_all();
    } catch (...) {
        m_network.resume_evals();
        throw;
    }
    m_network.resume_evals();

    // Reactivate all pruned root children.
    // VESTIGIAL (registered R35): set_active(false) has had no caller since
    // prune_noncontenders was deleted for PG alignment (see
    // have_alternate_moves, AGENT_NOTES §1.4), so no root child can be PRUNED
    // here -- each one is either already ACTIVE (no-op) or INVALID, which
    // set_active() deliberately refuses to revive. The loop is unobservable;
    // kept for upstream LZ parity, do not rely on it doing anything.
    for (const auto& node : m_root->get_children()) {
        node->set_active(true);
    }

    m_rootstate.stop_clock(color);
    if (!m_root->has_children()) {
        // Two passes: create_children() refused to expand, so there is no
        // legal move left. This still has to write the same per-think state
        // as the normal path below -- GTP::print_last_move_debug_info (after
        // every play and genmove), get_last_move_debug_info and
        // gomill-explain_last_move all read these caches, and skipping them
        // would report the PREVIOUS move's number, winrate and PV after the
        // game has ended. m_last_rootstate must also advance, otherwise
        // advance_to_new_rootstate() replays from the wrong position and
        // throws away the tree on the next think().
        m_think_output = str(boost::format("move %d, %c => pass\n%s")
                                 % m_rootstate.get_movenum()
                                 % (color == FastBoard::BLACK ? 'B' : 'W')
                                 % "no legal moves (game over)");
        // Copy the root state. Use to check for tree re-use in future calls.
        m_last_rootstate = std::make_unique<GameState>(m_rootstate);
        // Fresh PG-format debug string for the move we are about to play
        // (PG's MCTSEngine::Move -> MCTSDebugger::UpdateLastMoveDebugStr);
        // here that move is the forced PASS.
        update_last_move_debug_info(FastBoard::PASS);
        return FastBoard::PASS;
    }

    // Display search info.
    myprintf("\n");
    dump_stats(m_rootstate, *m_root);
    // Only collect self-play training data in training mode. record() appends
    // a TimeStep to the global Training::m_data, which is only consumed by the
    // dump_training/save_training GTP commands (i.e. by self-play), and is
    // cleared by clear_board. Doing it on every move of a normal match would
    // grow m_data without bound for data nobody ever reads.
    //
    // Note it does NOT cost an extra network evaluation: Training::record
    // calls get_output() with the default read_cache=true, and the search
    // stored this position's result under the symmetry-agnostic board hash,
    // so the lookup normally hits the NNCache.
    if (cfg_noise) {
        Training::record(m_network, m_rootstate, *m_root);
    }

    Time elapsed;
    int elapsed_centis = Time::timediff_centis(start, elapsed);
    myprintf("%d visits, %d nodes, %d playouts, %.0f n/s\n\n",
             m_root->get_visits(), m_nodes.load(), m_playouts.load(),
             (m_playouts * 100.0) / (elapsed_centis + 1));

    int bestmove = get_best_move(passflag);

    // Save the explanation.
    m_think_output =
        str(boost::format("move %d, %c => %s\n%s")
            % m_rootstate.get_movenum()
            % (color == FastBoard::BLACK ? 'B' : 'W')
            % m_rootstate.move_to_text(bestmove).c_str()
            % get_analysis(m_root->get_visits()).c_str());

    // Copy the root state. Use to check for tree re-use in future calls.
    // A think() under avoid/allow restrictions (lz-genmove_analyze) bakes the
    // restrictions into the tree: is_move_legal consults cfg_analyze_tags
    // (FastState.cpp), so restricted children are excluded at expansion time
    // (UCTNode.cpp:144) and pruned at the root; reusing that tree after the
    // tags expire would keep them banned forever. Mirror ponder()'s
    // disable_reuse guard above: drop the reuse state so the next think()
    // starts from a fresh root.
    if (cfg_analyze_tags.has_move_restrictions()) {
        m_last_rootstate.reset(nullptr);
    } else {
        m_last_rootstate = std::make_unique<GameState>(m_rootstate);
    }
    // Fresh PG-format debug string for the move we are about to play (PG's
    // MCTSEngine::Move -> MCTSDebugger::UpdateLastMoveDebugStr): pass the
    // decided move so the cached lastmove field names it, exactly like PG's
    // post-Move cache does, instead of the opponent's previous move.
    update_last_move_debug_info(bestmove);
    return bestmove;
}

// Brief output from last think() call.
std::string UCTSearch::explain_last_think() const {
    return m_think_output;
}

void UCTSearch::ponder() {
    // Pondering opens a new PG-style early_stop window (see m_window_sims):
    // the simulations run here count toward the
    // cfg_early_stop_sims_threshold gate of the genmove that follows.
    //
    // Known approximation (documented, deliberate): PG resets its counter
    // only in SearchResume() when no search is running, i.e. once per
    // opponent move — with its continuous background search the window spans
    // the whole opponent turn. The fork runs one search segment per
    // housekeeping command (the loop stops on input_pending), and every
    // ponder() resets the window, so multi-command opponent turns lose the
    // earlier segments' counts. This only delays the threshold gate (more
    // search, never a faster flag), so the conservative direction is kept
    // rather than re-plumbing the reset into the GTP play/genmove paths.
    m_window_sims = 0;
    m_pondered = true;

    auto disable_reuse = cfg_analyze_tags.has_move_restrictions();
    if (disable_reuse) {
        m_last_rootstate.reset(nullptr);
    }

    update_root();

    m_root->prepare_root_node(m_network, m_rootstate.board.get_to_move(),
                              m_nodes, m_rootstate);

    m_run = true;
    ThreadGroup tg(thread_pool);
    for (auto i = size_t{0}; i < cfg_num_threads; i++) {
        tg.add_task(UCTWorker(m_rootstate, this, m_root.get()));
    }
    Time start;
    auto keeprunning = true;
    auto last_output = 0;
    do {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        if (cfg_analyze_tags.interval_centis()) {
            Time elapsed;
            int elapsed_centis = Time::timediff_centis(start, elapsed);
            if (elapsed_centis - last_output
                > cfg_analyze_tags.interval_centis()) {
                last_output = elapsed_centis;
                output_analysis(m_rootstate, *m_root);
            }
        }
        keeprunning = is_running();
        keeprunning &= !stop_thinking(0, 1);
    } while (!Utils::input_pending() && keeprunning);

    // Make sure to post at least once.
    if (cfg_analyze_tags.interval_centis() && last_output == 0) {
        output_analysis(m_rootstate, *m_root);
    }

    // Stop the search.
    m_run = false;
    m_network.drain_evals();
    // Same exception pairing as think() above: wait_all() rethrows any
    // non-NetworkHaltException worker failure, and m_eval_drain must not
    // survive it or the engine can never evaluate again.
    try {
        tg.wait_all();
    } catch (...) {
        m_network.resume_evals();
        throw;
    }
    m_network.resume_evals();

    // Display search info.
    myprintf("\n");
    dump_stats(m_rootstate, *m_root);

    myprintf("\n%d visits, %d nodes\n\n", m_root->get_visits(), m_nodes.load());

    // Copy the root state. Use to check for tree re-use in future calls.
    if (!disable_reuse) {
        m_last_rootstate = std::make_unique<GameState>(m_rootstate);
    }
}

void UCTSearch::set_playout_limit(const int playouts) {
    static_assert(
        std::is_convertible<decltype(playouts), decltype(m_maxplayouts)>::value,
        "Inconsistent types for playout amount.");
    m_maxplayouts = std::min(playouts, UNLIMITED_PLAYOUTS);
}

void UCTSearch::set_visit_limit(const int visits) {
    static_assert(
        std::is_convertible<decltype(visits), decltype(m_maxvisits)>::value,
        "Inconsistent types for visits amount.");
    // Limit to type max / 2 to prevent overflow when multithreading.
    m_maxvisits = std::min(visits, UNLIMITED_PLAYOUTS);
}
