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

#ifndef GTP_H_INCLUDED
#define GTP_H_INCLUDED

#include "config.h"

#include <cstdio>
#include <sstream>
#include <string>
#include <vector>

#include "GameState.h"
#include "Network.h"
#include "UCTSearch.h"

struct MoveToAvoid {
    int color;
    size_t until_move;
    int vertex;

    MoveToAvoid(const int color, const size_t until_move, const int vertex)
        : color(color), until_move(until_move), vertex(vertex) {}

    bool operator==(const MoveToAvoid& other) const {
        return color == other.color && until_move == other.until_move
               && vertex == other.vertex;
    }
};

class AnalyzeTags {
    friend class LeelaTest;

public:
    AnalyzeTags() = default;
    AnalyzeTags(std::istringstream& cmdstream, const GameState& game);

    void add_move_to_avoid(int color, int vertex, size_t until_move);
    void add_move_to_allow(int color, int vertex, size_t until_move);
    int interval_centis() const;
    int invalid() const;
    int who() const;
    size_t post_move_count() const;
    bool is_to_avoid(int color, int vertex, size_t movenum) const;
    bool has_move_restrictions() const;

private:
    bool m_invalid{true};
    std::vector<MoveToAvoid> m_moves_to_avoid, m_moves_to_allow;
    int m_interval_centis{0};
    int m_who{FastBoard::INVAL};
    size_t m_min_moves{0};
};

extern bool cfg_gtp_mode;
extern bool cfg_allow_pondering;
extern unsigned int cfg_num_threads;
extern unsigned int cfg_batch_size;
extern int cfg_max_playouts;
extern int cfg_max_visits;
extern size_t cfg_max_memory;
extern size_t cfg_max_tree_size;
extern int cfg_max_cache_ratio_percent;
extern TimeManagement::enabled_t cfg_timemanage;
extern int cfg_lagbuffer_cs;
extern int cfg_resignpct;
extern int cfg_noise;
extern int cfg_random_cnt;
extern int cfg_random_min_visits;
extern float cfg_random_temp;
extern std::uint64_t cfg_rng_seed;
extern bool cfg_dumbpass;
#ifdef USE_OPENCL
extern std::vector<int> cfg_gpus;
extern bool cfg_sgemm_exhaustive;
extern bool cfg_tune_only;
#ifdef USE_HALF
enum class precision_t {
    AUTO, SINGLE, HALF
};
extern precision_t cfg_precision;
#endif
#endif
extern float cfg_puct;
extern float cfg_logpuct;
extern float cfg_logconst;
extern float cfg_softmax_temp;
extern float cfg_fpu_reduction;
extern float cfg_fpu_root_reduction;
extern float cfg_ci_alpha;
extern float cfg_lcb_min_visit_ratio;
// v0.2.0 KataGo-inspired search options
// Blend parent Q with NN eval for FPU, weighted by visited policy mass
// (KataGo fpuParentWeightByVisitedPolicy). 0 = off (v0.1.8 behavior).
extern float cfg_fpu_parent_weight;
// Softmax temperature applied to root policy priors before noise
// (KataGo rootPolicyTemperature). 1.0 = identity (default).
extern float cfg_root_policy_temp;
// Skip selecting a child whose visits exceed cap * parent visits
// (KataGo v1 child playout ratio "cp"). 0 = off.
extern float cfg_playout_cap;
// Chosen-move temperature with halflife decay (KataGo chosenMoveTemperature).
// T = early * 0.5^(movenum/halflife), clamped to at least `late`.
extern bool cfg_chosen_move_temp_enable;
extern float cfg_chosen_move_temp_early;
extern float cfg_chosen_move_temp;
extern float cfg_chosen_move_temp_halflife;
// Policy target pruning: keep top-K moves' visit probabilities in training
// data (KataGo PST). 0 = off.
extern int cfg_pst_k;
// PhoenixGo time management (see PhoenixGo etc/mcts_cpu.conf)
extern bool cfg_early_stop_enable;
extern int cfg_early_stop_check_every_ms;
extern float cfg_early_stop_sims_factor;
extern int cfg_early_stop_sims_threshold;
extern bool cfg_unstable_overtime_enable;
extern float cfg_unstable_overtime_time_factor;
extern bool cfg_behind_overtime_enable;
extern float cfg_behind_overtime_act_threshold;
extern float cfg_behind_overtime_time_factor;
extern bool cfg_time_control_enable;
extern int cfg_time_control_c_denom;
extern int cfg_time_control_c_maxply;
extern float cfg_time_control_reserved_time;
// PhoenixGo time control (mcts_config.proto time_control): per-move floor and
// the move number after which the byo-yomi floor applies.
extern float cfg_time_control_min_time;
extern int cfg_time_control_byo_after;
// Hard per-move cap in milliseconds (mcts_config.proto timeout_ms_per_step).
// Default 30000 matches the shipped mcts_cpu.conf; 0 disables the cap.
extern int cfg_timeout_ms_per_step;
extern std::string cfg_logfile;
extern std::string cfg_weightsfile;
extern FILE* cfg_logfile_handle;
extern bool cfg_quiet;
extern std::string cfg_options_str;
extern bool cfg_benchmark;
extern bool cfg_cpu_only;
extern AnalyzeTags cfg_analyze_tags;

static constexpr size_t MiB = 1024LL * 1024LL;

/*
    A list of all valid GTP2 commands is defined here:
    https://www.lysator.liu.se/~gunnar/gtp/gtp2-spec-draft2/gtp2-spec.html
    GTP is meant to be used between programs. It's not a human interface.
*/
class GTP {
public:
    static std::unique_ptr<Network> s_network;
    static void initialize(std::unique_ptr<Network>&& network);
    static void execute(GameState& game, const std::string& xinput);
    static void setup_default_parameters();

private:
    static constexpr int GTP_VERSION = 2;

    static std::string get_life_list(const GameState& game, bool live);
    static const std::string s_commands[];
    static const std::string s_options[];
    static std::pair<std::string, std::string> parse_option(
        std::istringstream& is);
    static std::pair<bool, std::string> set_max_memory(
        size_t max_memory, int cache_size_ratio_percent);
    static void execute_setoption(UCTSearch& search, int id,
                                  const std::string& command);

    // PhoenixGo echoes MCTSDebugger::GetLastMoveDebugStr() to stderr after
    // every `play` and `genmove` (mcts_main.cc:227, :240). Kept out of the
    // GTP protocol path: stderr only, so it can never disturb the framing of
    // the reply the controller reads on stdout.
    static void print_last_move_debug_info(const UCTSearch& search);

    // Memory estimation helpers
    static size_t get_base_memory();
    static size_t add_overhead(const size_t s) {
        return s * 11LL / 10LL;
    }
    static size_t remove_overhead(const size_t s) {
        return s * 10LL / 11LL;
    }
};

#endif
