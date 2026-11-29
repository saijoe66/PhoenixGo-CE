/*
    This file is part of Leela Zero.
    Copyright (C) 2018-2019 Gian-Carlo Pascutto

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
#include <iterator>
#include <limits>
#include <numeric>
#include <random>
#include <utility>
#include <vector>

#include "FastBoard.h"
#include "FastState.h"
#include "GTP.h"
#include "KoState.h"
#include "Random.h"
#include "UCTNode.h"
#include "Utils.h"

/*
 * These functions belong to UCTNode but should only be called on the root node
 * of UCTSearch and have been seperated to increase code clarity.
 */

UCTNode* UCTNode::get_first_child() const {
    if (m_children.empty()) {
        return nullptr;
    }

    return m_children.front().get();
}

void UCTNode::kill_superkos(const GameState& state) {
    UCTNodePointer* pass_child = nullptr;
    size_t valid_count = 0;

    for (auto& child : m_children) {
        auto move = child->get_move();
        if (move != FastBoard::PASS) {
            KoState mystate = state;
            mystate.play_move(move);

            if (mystate.superko()) {
                // Don't delete nodes for now, just mark them invalid.
                child->invalidate();
            }
        } else {
            pass_child = &child;
        }
        if (child->valid()) {
            valid_count++;
        }
    }

    if (valid_count > 1 && pass_child
        && !state.is_move_legal(state.get_to_move(), FastBoard::PASS)) {
        // Remove the PASS node according to "avoid" -- but only if there are
        // other valid nodes left.
        (*pass_child)->invalidate();
    }

    // Now do the actual deletion.
    m_children.erase(
        std::remove_if(begin(m_children), end(m_children),
                       [](const auto& child) { return !child->valid(); }),
        end(m_children));

    // has_children() only inspects m_min_psa_ratio_children (UCTNode.cpp:313),
    // so erasing the last remaining child leaves a root that *claims* to have
    // children while get_children() is empty. dump_stats() then dereferences
    // get_first_child() (UCTSearch.cpp:327), get_best_move() dereferences the
    // argmax winner (UCTSearch.cpp:670, guarded only by an assert() that is
    // compiled out in release), and get_pv() reaches get_best_root_child(),
    // whose std::max_element on an empty range returns end() (UCTNode.cpp:590).
    // All three are null-pointer dereferences.
    //
    // Reachable: create_children() appends PASS *before* the top-64 truncation
    // (UCTNode.cpp:202), so in a position with more than 64 legal moves a
    // suppressed PASS prior (dumb_pass, 1e-5f) is evicted with the rejects. If
    // every one of the surviving children then repeats an earlier position,
    // superko() invalidates all of them and this erase empties the vector.
    // Under Tromp-Taylor rules such a position has no legal move but PASS, so
    // restore exactly that child.
    if (m_children.empty()) {
        m_children.emplace_back(FastBoard::PASS, 1.0f);
        // inflate_all_children() ran before this function, and every consumer
        // above reaches children through UCTNodePointer::operator->(), which
        // is only meaningful on an inflated pointer.
        m_children.back().inflate();
    }
}

void UCTNode::dirichlet_noise(const float epsilon, const float alpha) {
    auto child_cnt = m_children.size();

    auto dirichlet_vector = std::vector<float>{};
    std::gamma_distribution<float> gamma(alpha, 1.0f);
    for (size_t i = 0; i < child_cnt; i++) {
        dirichlet_vector.emplace_back(gamma(Random::get_Rng()));
    }

    auto sample_sum =
        std::accumulate(begin(dirichlet_vector), end(dirichlet_vector), 0.0f);

    // If the noise vector sums to 0 or a denormal, then don't try to
    // normalize.
    if (sample_sum < std::numeric_limits<float>::min()) {
        return;
    }

    for (auto& v : dirichlet_vector) {
        v /= sample_sum;
    }

    child_cnt = 0;
    for (auto& child : m_children) {
        auto policy = child->get_policy();
        auto eta_a = dirichlet_vector[child_cnt++];
        policy = policy * (1 - epsilon) + epsilon * eta_a;
        child->set_policy(policy);
    }
}

void UCTNode::randomize_first_proportionally(const float temp) {
    if (temp <= 0.0f) {
        return;
    }

    // Children of the root are kept in descending visit order by the
    // preceding sort_children(), so the loop below can stop as soon as the
    // first non-candidate shows up: every later child has fewer visits too.
    auto accum = 0.0;
    auto norm_factor = 0.0;
    auto accum_vector = std::vector<double>{};
    auto candidate_idx = std::vector<size_t>{};

    auto first = true;
    for (auto idx = size_t{0}; idx < m_children.size(); ++idx) {
        const auto visits = m_children[idx].get_visits();
        if (first) {
            first = false;
            norm_factor = visits;
            // Nonsensical options? End of game?
            // Also bail out when norm_factor <= 0: with a negative
            // --randomvisits the `visits <= cfg_random_min_visits` guard below
            // passes for visits == 0, making `visits / norm_factor` 0/0 = NaN.
            // The NaN then propagates into accum, and constructing a
            // uniform_real_distribution with a NaN upper bound is UB (in
            // practice it picks an arbitrary move).
            if (visits <= cfg_random_min_visits || norm_factor <= 0.0) {
                return;
            }
        }
        if (visits > cfg_random_min_visits) {
            accum += std::pow(visits / norm_factor, 1.0 / temp);
            accum_vector.emplace_back(accum);
            candidate_idx.emplace_back(idx);
        } else if (candidate_idx.empty()) {
            // Still before any candidate: this one simply is below the minimum.
            continue;
        } else {
            break;
        }
    }

    if (candidate_idx.empty()) {
        return;
    }

    auto distribution = std::uniform_real_distribution<double>{0.0, accum};
    auto pick = distribution(Random::get_Rng());
    auto index = size_t{0};
    for (size_t i = 0; i < accum_vector.size(); i++) {
        if (pick < accum_vector[i]) {
            index = i;
            break;
        }
    }

    // Take the early out
    if (index == 0) {
        return;
    }

    // accum_vector and candidate_idx have the same length, so `index`
    // addresses the correct child here. (Using the accum_vector index
    // directly against m_children would be wrong whenever a low-visit
    // child sits between the candidates, swapping in the wrong move.)
    assert(candidate_idx[index] < m_children.size());

    // Now swap the sampled child with the first child
    std::iter_swap(begin(m_children), begin(m_children) + candidate_idx[index]);
}

UCTNode* UCTNode::get_nopass_child(FastState& state) const {
    for (const auto& child : m_children) {
        /* If we prevent the engine from passing, we must bail out when
           we only have unreasonable moves to pick, like filling eyes.
           Note that this knowledge isn't required by the engine,
           we require it because we're overruling its moves. */
        if (child->m_move != FastBoard::PASS
            && !state.board.is_eye(state.get_to_move(), child->m_move)) {
            return child.get();
        }
    }
    return nullptr;
}

// Used to find new root in UCTSearch.
std::unique_ptr<UCTNode> UCTNode::find_child(const int move) {
    for (auto& child : m_children) {
        if (child.get_move() == move) {
            // no guarantee that this is a non-inflated node
            child.inflate();
            return std::unique_ptr<UCTNode>(child.release());
        }
    }

    // Can happen if we resigned or children are not expanded
    return nullptr;
}

void UCTNode::inflate_all_children() {
    for (const auto& node : get_children()) {
        node.inflate();
    }
}

void UCTNode::prepare_root_node(Network& network, const int color,
                                std::atomic<int>& nodes,
                                GameState& root_state) {
    // 0.5 = neutral when create_children() can't run (terminal position with
    // two passes, or a concurrent expansion already took the lock): the value
    // is only used for the "NN eval=" log line below.
    float root_eval = 0.5f;
    const auto had_children = has_children();
    if (expandable()) {
        create_children(network, nodes, root_state, root_eval);
    }
    if (had_children) {
        root_eval = get_net_eval(color);
    } else {
        root_eval = (color == FastBoard::BLACK ? root_eval : 1.0f - root_eval);
    }
    Utils::myprintf("NN eval=%f\n", root_eval);

    // There are a lot of special cases where code assumes
    // all children of the root are inflated, so do that.
    inflate_all_children();

    // Remove illegal moves, so the root move list is correct.
    // This also removes a lot of special cases.
    kill_superkos(root_state);

    // Root-only transforms (policy temperature, Dirichlet noise) must run at
    // most once per node. advance_to_new_rootstate() can hand back the SAME
    // root (depth-0 reuse: ponder followed by genmove at the same position,
    // or two consecutive lz-analyze calls), and prepare_root_node then runs a
    // second time on it — re-applying would compound the temperature
    // (p -> p^(1/T^k)) and stack another noise sample on the priors, which
    // also leaks into the recorded policy training target.
    const auto apply_root_transforms = !m_prepared_as_root;
    m_prepared_as_root = true;

    {
        // v0.2.0 KataGo: rootPolicyTemperature
        // Softmax-temperature the root policy priors BEFORE adding noise:
        // p_i' = exp(log(p_i) / T) renormalized. T=1 is the identity;
        // T>1 flattens (more exploration), T<1 sharpens (more greed).
        if (apply_root_transforms
            && cfg_root_policy_temp != 1.0f && cfg_root_policy_temp > 0.0f) {
            const auto temp = cfg_root_policy_temp;
            auto max_log = std::numeric_limits<float>::lowest();
            for (const auto& child : m_children) {
                max_log = std::max(
                    max_log, std::log(std::max(child->get_policy(), 1e-30f)));
            }
            auto sum = 0.0f;
            std::vector<float> temped;
            temped.reserve(m_children.size());
            for (const auto& child : m_children) {
                const auto logp =
                    std::log(std::max(child->get_policy(), 1e-30f));
                const auto p = std::exp((logp - max_log) / temp);
                temped.emplace_back(p);
                sum += p;
            }
            if (sum > std::numeric_limits<float>::min()) {
                auto idx = size_t{0};
                for (auto& child : m_children) {
                    child->set_policy(temped[idx++] / sum);
                }
            }
        }
    }

    {
        // 仅在训练模式（--noise，自对弈）注入根 Dirichlet 噪声：
        //   epsilon=0.25, alpha=0.03（标准 AlphaZero 探索参数）。
        // 对弈模式（cfg_noise=false）不注入 —— 噪声会扰动根先验，
        // 浅搜索时可能把噪声抬高的低先验手抬成最佳手，表现为怪招。
        // （PhoenixGo 对弈模式 enable_noise=0，与上游 LZ 行为一致。）
        if (apply_root_transforms && cfg_noise) {
            const float epsilon = 0.25f;
            const float alpha = 0.03f * 361.0f / NUM_INTERSECTIONS;
            dirichlet_noise(epsilon, alpha);
            // PhoenixGo InitRoot (mcts_engine.cc:919-926) re-clamps the PASS
            // child's prior AFTER mixing the Dirichlet noise, not before:
            // the noise draw lifts a pass prior that create_children clamped
            // to 1e-5 back up to ~0.25/child_cnt (~4e-3 with 64 children),
            // i.e. ~200x PhoenixGo's value, which perturbs the root priors —
            // and the recorded policy training target — in exactly the
            // dumb-pass positions the clamp exists for. Condition identical
            // to create_children' suppression: stm_eval > 0.25 (PG's
            // value < 0.5) while the mover is behind on the board.
            const auto stm_eval = get_net_eval(color);
            const auto relative_score =
                (color == FastBoard::BLACK ? 1 : -1) * root_state.final_score();
            if (stm_eval > 0.25f && relative_score < 0.0f) {
                for (auto& child : m_children) {
                    if (child->get_move() == FastBoard::PASS) {
                        child->set_policy(1e-5f);
                    }
                }
            }
        }
    }
}
