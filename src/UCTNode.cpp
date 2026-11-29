/*
    This file is part of Leela Zero.
    Copyright (C) 2017-2019 Gian-Carlo Pascutto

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
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <iterator>
#include <limits>
#include <numeric>
#include <thread>
#include <utility>
#include <vector>

#include "UCTNode.h"

#include "FastBoard.h"
#include "FastState.h"
#include "GTP.h"
#include "GameState.h"
#include "Network.h"
#include "Utils.h"

using namespace Utils;

UCTNode::UCTNode(const int vertex, const float policy)
    : m_move(vertex), m_policy(policy) {}

bool UCTNode::first_visit() const {
    return m_visits == 0;
}

bool UCTNode::create_children(Network& network, std::atomic<int>& nodecount,
                              const GameState& state, float& eval,
                              const float min_psa_ratio) {
    // acquire the lock
    if (!acquire_expanding()) {
        return false;
    }

    // no successors in final state. count_nodes_and_clear_expand_state()
    // resets previously (partially) expanded nodes to INITIAL, and this
    // function is what reopens them; a bare "return false" here would leave
    // a node that already has children stuck at INITIAL — a state the
    // "has children => EXPANDED" readers (uct_select_child -> wait_expanded)
    // assert against. Settle exactly like the ExpandStateGuard below.
    if (state.get_passes() >= 2) {
        if (has_children() || !m_children.empty()) {
            expand_done();
        } else {
            expand_cancel();
        }
        return false;
    }

    // can we actually expand?
    if (!expandable(min_psa_ratio)) {
        // A childless node blocked only by the memory-full ratio (2.0) must go
        // back to INITIAL, not EXPANDED: lazy root deletions can drop tree_size
        // under the budget mid-search, and an EXPANDED childless node can never
        // re-acquire expansion (dead leaf for the rest of the search). Nodes
        // that already have children must settle EXPANDED for the readers.
        if (has_children() || !m_children.empty()) {
            expand_done();
        } else {
            expand_cancel();
        }
        return false;
    }

    // Exception safety for the expand state machine. Anything thrown between
    // acquire_expanding() and expand_done() below (NetworkHaltException from
    // a drain — i.e. every think()/ponder() shutdown — or bad_alloc from the
    // nodelist / link_nodelist allocations) must not leave this node stuck
    // in EXPANDING: wait_expanded() spins forever on EXPANDING and the search
    // deadlocks on tg.wait_all(). Nor may a *partially expanded* node
    // (progressive-widening re-expansion) go back to INITIAL: "has children
    // => EXPANDED" is the invariant uct_select_child's readers rely on, and
    // an INITIAL-with-children window lets a concurrent re-expansion realloc
    // m_children under a reader. On unwind, keep partially-expanded nodes by
    // promoting them to EXPANDED (this round merely stops further widening;
    // update_root re-opens them next search) and cancel fresh ones.
    struct ExpandStateGuard {
        UCTNode* node;
        bool settled = false;
        ~ExpandStateGuard() {
            if (settled) {
                return;
            }
            // m_children non-empty covers a throw inside link_nodelist that
            // struck after some emplacements but before the min-psa flag
            // update; has_children() is the pre-existing partial-expansion
            // flag. Either means "readers may see children" => EXPANDED.
            if (node->has_children() || !node->m_children.empty()) {
                node->expand_done();
            } else {
                node->expand_cancel();
            }
        }
    } expand_guard{this};

    NNCache::Netresult raw_netlist =
        network.get_output(&state, Network::Ensemble::RANDOM_SYMMETRY);

    // DCNN returns winrate as side to move
    const auto stm_eval = raw_netlist.winrate;
    const auto to_move = state.board.get_to_move();
    // our search functions evaluate from black's point of view
    if (to_move == FastBoard::WHITE) {
        m_net_eval = 1.0f - stm_eval;
    } else {
        m_net_eval = stm_eval;
    }
    eval = m_net_eval;

    std::vector<Network::PolicyVertexPair> nodelist;

    auto legal_sum = 0.0f;
    for (auto i = 0; i < NUM_INTERSECTIONS; i++) {
        const auto x = i % BOARD_SIZE;
        const auto y = i / BOARD_SIZE;
        const auto vertex = state.board.get_vertex(x, y);
        if (state.is_move_legal(to_move, vertex)) {
            nodelist.emplace_back(raw_netlist.policy[i], vertex);
            legal_sum += raw_netlist.policy[i];
        }
    }

    // PhoenixGo: Always add PASS as a child (see PhoenixGo mcts_engine.cc:529)
    // PG: moves[ch_len++] = GoComm::COORD_PASS
    // LZ original: conditionally add PASS based on cfg_dumbpass/stm_eval.
    // To match PG playing style, always add PASS and apply dumb_pass
    // suppression below.
    auto pass_policy = raw_netlist.policy_pass;

    // PhoenixGo: dumb_pass policy suppression (see PhoenixGo mcts_engine.cc:312-320)
    // PG: dumb_pass = (board.GetWinner() != board.CurrentPlayer())
    // PG: if (dumb_pass && value < 0.5 && !disable_double_pass_scoring)
    // PG:     policy.back() = std::min(policy.back(), 1e-5f)
    // The `value` PG tests is the model's Forward() output, which is the
    // NEGATED raw value tensor (zero_model.cc: value = -value_tensor). With
    // stm_eval = (1 + value_tensor)/2 in [0,1], PG's condition
    //   dumb_pass && -value_tensor < 0.5
    // becomes dumb_pass && stm_eval > 0.25: suppress PASS when the net still
    // thinks the current player is not clearly lost but the board score says
    // they are behind (passing would throw away the game).
    // (LZ's stm_eval is the current player's winrate in [0,1]; final_score()
    // returns the black-white area score, so relative_score < 0 means the
    // current player is behind on the board — equivalent to PG's dumb_pass.)
    //
    // final_score() is only consulted when stm_eval > 0.25, so evaluate it
    // inside the && rather than eagerly: it runs area_score() ->
    // 2x calc_reach_color(), i.e. two full-board flood fills with per-call
    // heap allocations, and this is on the per-expansion hot path.
    if (stm_eval > 0.25f
        && (to_move == FastBoard::BLACK ? 1 : -1) * state.final_score() < 0.0f) {
        pass_policy = std::min(pass_policy, 1e-5f);
    }
    legal_sum += pass_policy;

    // PhoenixGo-style cap on the number of children expanded per node, to keep
    // the tree from exploding when there are many legal moves.
    // PG (mcts_engine.cc Expand): max_ch_len = max_children_per_node() (64 in
    // every shipped etc/mcts_*.conf); if ch_len > max_ch_len, nth_element keeps
    // the top-K by raw policy prior. Priors are then normalized by policy_sum,
    // which PG accumulates over ALL legal moves + PASS *before* truncation
    // (lines 521-530 run before the nth_element at 533-537), so the retained
    // top-64 children keep their original (pre-truncation) normalized priors,
    // which sum to < 1. Do the same: keep legal_sum as the full sum (do NOT
    // renormalize over the retained children), or the PUCT exploration term
    // would be stronger than PG's. partial_sort vs nth_element only differs in
    // the ordering of the kept K (same set), so MCTS behavior matches PG.
    //
    // PASS is pushed *before* the truncation because PG appends it at
    // mcts_engine.cc:529, i.e. before the nth_element at 533: PG's per-node
    // child budget is 64 *including* PASS, so in a busy position (more than 64
    // legal moves) a low-prior PASS is evicted along with the other rejects.
    // That is harmless and is what PG does: with >64 legal moves the position
    // is nowhere near the end of the game, and once the board fills up the
    // legal-move count drops below 64, at which point PASS always survives.
    nodelist.emplace_back(pass_policy, FastBoard::PASS);

    constexpr auto PG_MAX_CHILDREN_PER_NODE = 64;
    if (nodelist.size() > PG_MAX_CHILDREN_PER_NODE) {
        std::partial_sort(begin(nodelist),
                          begin(nodelist) + PG_MAX_CHILDREN_PER_NODE,
                          end(nodelist),
                          [](const auto& a, const auto& b) {
                              return a.first > b.first;
                          });
        nodelist.resize(PG_MAX_CHILDREN_PER_NODE);
    }

    if (legal_sum > std::numeric_limits<float>::min()) {
        // re-normalize after removing illegal moves.
        for (auto& node : nodelist) {
            node.first /= legal_sum;
        }
    } else {
        // This can happen with new randomized nets.
        auto uniform_prob = 1.0f / nodelist.size();
        for (auto& node : nodelist) {
            node.first = uniform_prob;
        }
    }

    link_nodelist(nodecount, nodelist, min_psa_ratio);
    if (first_visit()) {
        // Increment visit and assign eval.
        update(eval);
    }
    expand_guard.settled = true;
    expand_done();
    return true;
}

void UCTNode::link_nodelist(std::atomic<int>& nodecount,
                            std::vector<Network::PolicyVertexPair>& nodelist,
                            const float min_psa_ratio) {
    assert(min_psa_ratio < m_min_psa_ratio_children);

    if (nodelist.empty()) {
        return;
    }

    // Use best to worst order, so highest go first
    std::stable_sort(rbegin(nodelist), rend(nodelist));

    const auto max_psa = nodelist[0].first;
    const auto old_min_psa = max_psa * m_min_psa_ratio_children;
    const auto new_min_psa = max_psa * min_psa_ratio;
    // Reserve EXACTLY the number of children that the loop below will push.
    //
    // The tree memory accounting in UCTNodePointer charges
    // sizeof(UCTNodePointer) bytes (8 on 64-bit: the class holds a single
    // atomic<uint64_t>) per emplace_back'ed pointer, i.e. it accounts the
    // vector's *contents* but not its capacity slack. Reserving on a looser
    // predicate (>= new_min_psa only) left a large unused block on every
    // partial re-expansion — e.g. with progressive widening a node could
    // reserve 64 slots and push 2, hiding ~1 KiB of heap per node precisely
    // in the memory-pressure regime where cfg_max_tree_size is meant to be a
    // hard bound. Counting the intersection first makes capacity == size, so
    // the existing accounting is exact.
    const auto new_child_count = std::count_if(
        cbegin(nodelist), cend(nodelist), [=](const auto& node) {
            return node.first >= new_min_psa && node.first < old_min_psa;
        });
    m_children.reserve(m_children.size()
                       + static_cast<size_t>(new_child_count));

    auto skipped_children = false;
    for (const auto& node : nodelist) {
        if (node.first < new_min_psa) {
            skipped_children = true;
        } else if (node.first < old_min_psa) {
            m_children.emplace_back(node.second, node.first);
            ++nodecount;
        }
    }

    m_min_psa_ratio_children = skipped_children ? min_psa_ratio : 0.0f;
}

const std::vector<UCTNodePointer>& UCTNode::get_children() const {
    return m_children;
}

int UCTNode::get_move() const {
    return m_move;
}

void UCTNode::virtual_loss() {
    m_virtual_loss += VIRTUAL_LOSS_COUNT;
}

void UCTNode::virtual_loss_undo() {
    m_virtual_loss -= VIRTUAL_LOSS_COUNT;
}

void UCTNode::update(const float eval) {
    // Cache values to avoid race conditions.
    auto old_eval = static_cast<float>(m_blackevals);
    auto old_visits = static_cast<int>(m_visits);
    auto old_delta = old_visits > 0 ? eval - old_eval / old_visits : 0.0f;
    m_visits++;
    accumulate_eval(eval);
    auto new_delta = eval - (old_eval + eval) / (old_visits + 1);
    // Welford's online algorithm for calculating variance.
    auto delta = old_delta * new_delta;
    atomic_add(m_squared_eval_diff, delta);
}

bool UCTNode::has_children() const {
    return m_min_psa_ratio_children <= 1.0f;
}

bool UCTNode::expandable(const float min_psa_ratio) const {
#ifndef NDEBUG
    if (m_min_psa_ratio_children == 0.0f) {
        // If we figured out that we are fully expandable
        // it is impossible that we stay in INITIAL state.
        assert(m_expand_state.load() != ExpandState::INITIAL);
    }
#endif
    return min_psa_ratio < m_min_psa_ratio_children;
}

float UCTNode::get_policy() const {
    return m_policy;
}

void UCTNode::set_policy(const float policy) {
    m_policy = policy;
}

float UCTNode::get_eval_variance(const float default_var) const {
    return m_visits > 1 ? m_squared_eval_diff / (m_visits - 1) : default_var;
}

int UCTNode::get_visits() const {
    return m_visits;
}

float UCTNode::get_eval_lcb(const int color) const {
    // Lower confidence bound of winrate.
    auto visits = get_visits();
    if (visits < 2) {
        // Return large negative value if not enough visits.
        return -1e6f + visits;
    }
    auto mean = get_raw_eval(color);

    // The Welford variance is accumulated in floating point and can drift
    // slightly negative when the true value is ~0. sqrt(negative) then
    // yields NaN (or garbage under -ffast-math), and comparing NaNs inside
    // NodeComp violates strict weak ordering, which can make the sort pick
    // an arbitrary "best" move. Clamp like KataGo does.
    auto stddev =
        std::sqrt(std::max(0.0f, get_eval_variance(1.0f)) / visits);
    auto z = cached_t_quantile(visits - 1);

    return mean - z * stddev;
}

float UCTNode::get_raw_eval(const int tomove, const int virtual_loss) const {
    auto visits = get_visits() + virtual_loss;
    assert(visits > 0);
    auto blackeval = get_blackevals();
    if (tomove == FastBoard::WHITE) {
        blackeval += static_cast<double>(virtual_loss);
    }
    auto eval = static_cast<float>(blackeval / double(visits));
    if (tomove == FastBoard::WHITE) {
        eval = 1.0f - eval;
    }
    return eval;
}

float UCTNode::get_eval(const int tomove) const {
    // Due to the use of atomic updates and virtual losses, it is
    // possible for the visit count to change underneath us. Make sure
    // to return a consistent result to the caller by caching the values.
    return get_raw_eval(tomove, m_virtual_loss);
}

float UCTNode::get_net_eval(const int tomove) const {
    if (tomove == FastBoard::WHITE) {
        return 1.0f - m_net_eval;
    }
    return m_net_eval;
}

double UCTNode::get_blackevals() const {
    return m_blackevals;
}

void UCTNode::accumulate_eval(const float eval) {
    atomic_add(m_blackevals, double(eval));
}

UCTNode* UCTNode::uct_select_child(const int color, const bool is_root) {
    wait_expanded();

    // Count parentvisits manually to avoid issues with transpositions.
    auto total_visited_policy = 0.0f;
    auto parentvisits = size_t{0};
    // PhoenixGo: virtual_loss_mode=0 (default) -> sigma_visit_count includes
    // virtual_loss. See PhoenixGo mcts_engine.cc:469-474 SelectChild.
    auto total_virtual_loss = size_t{0};
    for (const auto& child : m_children) {
        if (child.valid()) {
            parentvisits += child.get_visits();
            total_virtual_loss += static_cast<size_t>(child.get_virtual_loss());
            if (child.get_visits() > 0) {
                total_visited_policy += child.get_policy();
            }
        }
    }
    // PhoenixGo: sigma includes virtual_loss (virtual_loss_mode & 1 == 0)
    parentvisits += total_virtual_loss;

    // PhoenixGo: PUCT formula uses sqrt(max(sigma, 1.0))
    // See PhoenixGo mcts_engine.cc:473-474 SelectChild
    const auto numerator = std::sqrt(std::max(double(parentvisits), 1.0));
    // PhoenixGo: FPU uses default_act=0 (no reduction)
    // cfg_fpu_reduction defaults to 0.0 to match PhoenixGo's default_act
    const auto fpu_reduction =
        (is_root ? cfg_fpu_root_reduction : cfg_fpu_reduction)
        * std::sqrt(total_visited_policy);
    // v0.2.0 KataGo: fpuParentWeightByVisitedPolicy
    // Blend the parent Q toward the NN eval, weighted by the visited policy
    // mass: the more policy mass has been explored, the more we trust the
    // parent Q over the raw NN eval. cfg_fpu_parent_weight in [0,1] scales
    // the effect; 0 = pure parent Q (v0.1.8 behavior).
    auto fpu_base_eval = get_raw_eval(color);
    if (cfg_fpu_parent_weight > 0.0f) {
        const auto avg_weight =
            std::min(1.0f, total_visited_policy) * cfg_fpu_parent_weight;
        fpu_base_eval =
            avg_weight * fpu_base_eval + (1.0f - avg_weight) * get_net_eval(color);
    }
    // Estimated eval for unknown nodes = parent (not NN) eval - reduction
    const auto fpu_eval = fpu_base_eval - fpu_reduction;

    auto best = static_cast<UCTNodePointer*>(nullptr);
    auto fallback = static_cast<UCTNodePointer*>(nullptr);
    auto best_value = std::numeric_limits<double>::lowest();

    // v0.2.0 KataGo v1-style child playout cap ("cp"): once a child has
    // received more than cap * parent visits, stop selecting it so the
    // remaining playouts go to other branches. 0 = off (v0.1.8 behavior).
    // The floor avoids starving the leading child in the very early search.
    const auto playout_cap_visits = cfg_playout_cap > 0.0f
        ? std::max(cfg_playout_cap * parentvisits, 16.0f) : 0.0f;

    for (auto& child : m_children) {
        if (!child.active()) {
            continue;
        }
        if (fallback == nullptr) {
            fallback = &child;
        }
        if (playout_cap_visits > 0.0f
            && child.get_visits() > playout_cap_visits) {
            continue;
        }

        auto winrate = fpu_eval;
        if (child.is_inflated()
            && child->m_expand_state.load() == ExpandState::EXPANDING) {
            // Someone else is expanding this node, never select it
            // if we can avoid so, because we'd block on it.
            winrate = -1.0f - fpu_reduction;
        } else if (child.get_visits() > 0) {
            winrate = child.get_eval(color);
        }
        const auto psa = child.get_policy();
        // PhoenixGo: virtual_loss_mode=0 -> denom includes virtual_loss
        // See PhoenixGo mcts_engine.cc:496-497 SelectChild
        const auto denom = 1.0 + child.get_visits() + child.get_virtual_loss();
        const auto puct = cfg_puct * psa * (numerator / denom);
        const auto value = winrate + puct;
        assert(value > std::numeric_limits<double>::lowest());

        if (value > best_value) {
            best_value = value;
            best = &child;
        }
    }

    if (best == nullptr) {
        // Every child was playout-capped; fall back to the first active one
        // so the search never stalls.
        best = fallback;
    }
    if (best == nullptr) {
        // No ACTIVE child at all. This is reachable: play_simulation() calls
        // next->invalidate() when a child leads to a superko, and
        // invalidate() sets INVALID while set_active() deliberately refuses
        // to revive an INVALID node (see the guard in set_active()), so once
        // every child of a node has been invalidated the state is permanent.
        // node->has_children() still reports true (it only looks at
        // m_min_psa_ratio_children), so the caller lands here.
        //
        // The old code dereferenced `best` after an assert() that is compiled
        // out in release builds -> null-pointer crash. Degrade instead:
        // fall back to any still-selectable child (possibly merely PRUNED).
        for (auto& child : m_children) {
            if (child.active() || child.valid()) {
                child.inflate();
                return child.get();
            }
        }
        // Every child really is INVALID: nothing is selectable. Hand the
        // decision back to the caller (play_simulation treats nullptr as a
        // dead node) instead of crashing here.
        assert(best != nullptr && "uct_select_child: no valid child left");
        return nullptr;
    }
    best->inflate();
    return best->get();
}

// No std::binary_function base: it was deprecated in C++11 and REMOVED from
// the standard library in C++17 (only kept as a non-standard extension by
// some stdlibs). This project builds with -std=c++17, so inheriting from it
// is ill-formed there; a plain functor is equivalent and portable.
class NodeComp {
public:
    NodeComp(const int color, const float lcb_min_visits)
        : m_color(color),
          // Need at least 2 visits for LCB. Clamp ONCE here: doing it inside
          // operator() mutates the comparator mid-sort (std::stable_sort takes
          // the predicate by value and requires it to stay the same strict
          // weak ordering for the entire run).
          m_lcb_min_visits(std::max(lcb_min_visits, 2.0f)) {}

    // WARNING : on very unusual cases this can be called on multithread
    // contexts (e.g., UCTSearch::get_pv()) so beware of race conditions
    bool operator()(const UCTNodePointer& a, const UCTNodePointer& b) {
        auto a_visit = a.get_visits();
        auto b_visit = b.get_visits();

        // Calculate the lower confidence bound for each node.
        if ((a_visit > m_lcb_min_visits) && (b_visit > m_lcb_min_visits)) {
            auto a_lcb = a.get_eval_lcb(m_color);
            auto b_lcb = b.get_eval_lcb(m_color);

            // Sort on lower confidence bounds
            if (a_lcb != b_lcb) {
                return a_lcb < b_lcb;
            }
        }

        // if visits are not same, sort on visits
        if (a_visit != b_visit) {
            return a_visit < b_visit;
        }

        // neither has visits, sort on policy prior
        if (a_visit == 0) {
            return a.get_policy() < b.get_policy();
        }

        // both have same non-zero number of visits
        return a.get_eval(m_color) < b.get_eval(m_color);
    }

private:
    int m_color;
    float m_lcb_min_visits;
};

void UCTNode::sort_children(const int color, const float lcb_min_visits) {
    std::stable_sort(rbegin(m_children), rend(m_children),
                     NodeComp(color, lcb_min_visits));
}

UCTNode& UCTNode::get_best_root_child(const int color) const {
    wait_expanded();

    assert(!m_children.empty());

    auto max_visits = 0;
    for (const auto& node : m_children) {
        max_visits = std::max(max_visits, node.get_visits());
    }

    auto ret =
        std::max_element(begin(m_children), end(m_children),
                         NodeComp(color, cfg_lcb_min_visit_ratio * max_visits));
    ret->inflate();

    return *(ret->get());
}

size_t UCTNode::count_nodes_and_clear_expand_state() {
    auto nodecount = size_t{0};
    nodecount += m_children.size();
    if (expandable()) {
        m_expand_state = ExpandState::INITIAL;
    }
    for (auto& child : m_children) {
        if (child.is_inflated()) {
            nodecount += child->count_nodes_and_clear_expand_state();
        }
    }
    return nodecount;
}

void UCTNode::invalidate() {
    m_status = INVALID;
}

void UCTNode::set_active(const bool active) {
    if (valid()) {
        m_status = active ? ACTIVE : PRUNED;
    }
}

bool UCTNode::valid() const {
    return m_status != INVALID;
}

bool UCTNode::active() const {
    return m_status == ACTIVE;
}

bool UCTNode::acquire_expanding() {
    auto expected = ExpandState::INITIAL;
    auto newval = ExpandState::EXPANDING;
    return m_expand_state.compare_exchange_strong(expected, newval);
}

void UCTNode::expand_done() {
    auto v = m_expand_state.exchange(ExpandState::EXPANDED);
#ifdef NDEBUG
    (void)v;
#endif
    assert(v == ExpandState::EXPANDING);
}
void UCTNode::expand_cancel() {
    auto v = m_expand_state.exchange(ExpandState::INITIAL);
#ifdef NDEBUG
    (void)v;
#endif
    assert(v == ExpandState::EXPANDING);
}
void UCTNode::wait_expanded() const {
    // Spin-wait with yield to avoid burning a core while another thread
    // expands this node.
    while (m_expand_state.load() == ExpandState::EXPANDING) {
        std::this_thread::yield();
    }
    auto v = m_expand_state.load();
#ifdef NDEBUG
    (void)v;
#endif
    assert(v == ExpandState::EXPANDED);
}
