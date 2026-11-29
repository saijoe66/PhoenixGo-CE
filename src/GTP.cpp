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
#include <boost/algorithm/string.hpp>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <limits>
#include <cstdio>
#include <memory>
#include <random>
#include <string>
#include <tuple>
#include <vector>

#include "GTP.h"

#include "FastBoard.h"
#include "FullBoard.h"
#include "GameState.h"
#include "Network.h"
#include "SGFTree.h"
#include "SMP.h"
#include "Training.h"
#include "UCTSearch.h"
#include "Utils.h"

using namespace Utils;

// Configuration flags
bool cfg_gtp_mode;
bool cfg_allow_pondering;
unsigned int cfg_num_threads;
unsigned int cfg_batch_size;
int cfg_max_playouts;
int cfg_max_visits;
size_t cfg_max_memory;
size_t cfg_max_tree_size;
int cfg_max_cache_ratio_percent;
TimeManagement::enabled_t cfg_timemanage;
int cfg_lagbuffer_cs;
int cfg_resignpct;
int cfg_noise;
int cfg_random_cnt;
int cfg_random_min_visits;
float cfg_random_temp;
std::uint64_t cfg_rng_seed;
bool cfg_dumbpass;
#ifdef USE_OPENCL
std::vector<int> cfg_gpus;
bool cfg_sgemm_exhaustive;
bool cfg_tune_only;
#ifdef USE_HALF
precision_t cfg_precision;
#endif
#endif
float cfg_puct;
float cfg_logpuct;
float cfg_logconst;
float cfg_softmax_temp;
float cfg_fpu_reduction;
float cfg_fpu_root_reduction;
float cfg_ci_alpha;
float cfg_lcb_min_visit_ratio;
// v0.2.0 KataGo-inspired options
float cfg_fpu_parent_weight;
float cfg_root_policy_temp;
float cfg_playout_cap;
bool cfg_chosen_move_temp_enable;
float cfg_chosen_move_temp_early;
float cfg_chosen_move_temp;
float cfg_chosen_move_temp_halflife;
int cfg_pst_k;
// PhoenixGo time management (see PhoenixGo etc/mcts_cpu.conf)
bool cfg_early_stop_enable;
int cfg_early_stop_check_every_ms;
float cfg_early_stop_sims_factor;
int cfg_early_stop_sims_threshold;
bool cfg_unstable_overtime_enable;
float cfg_unstable_overtime_time_factor;
bool cfg_behind_overtime_enable;
float cfg_behind_overtime_act_threshold;
float cfg_behind_overtime_time_factor;
bool cfg_time_control_enable;
int cfg_time_control_c_denom;
int cfg_time_control_c_maxply;
float cfg_time_control_reserved_time;
float cfg_time_control_min_time;
int cfg_time_control_byo_after;
int cfg_timeout_ms_per_step;
std::string cfg_weightsfile;
std::string cfg_logfile;
FILE* cfg_logfile_handle;
bool cfg_quiet;
std::string cfg_options_str;
bool cfg_benchmark;
bool cfg_cpu_only;
AnalyzeTags cfg_analyze_tags;

/* Parses tags for the lz-analyze GTP command and friends */
AnalyzeTags::AnalyzeTags(std::istringstream& cmdstream, const GameState& game) {
    std::string tag;

    /* Default color is the current one */
    m_who = game.board.get_to_move();

    auto avoid_not_pass_resign_b = false, avoid_not_pass_resign_w = false;
    auto allow_b = false, allow_w = false;

    while (true) {
        cmdstream >> std::ws;
        if (std::isdigit(static_cast<unsigned char>(cmdstream.peek()))) {
            tag = "interval";
        } else {
            cmdstream >> tag;
            if (cmdstream.fail() && cmdstream.eof()) {
                /* Parsing complete */
                m_invalid = false;
                return;
            }
        }

        if (tag == "avoid" || tag == "allow") {
            std::string textcolor, textmoves;
            // Parse as a signed value first: streaming "-1" straight into a
            // size_t is platform-dependent (libstdc++'s strtoull accepts the
            // minus and wraps to SIZE_MAX, so the restriction would never
            // expire; MSVC sets failbit). Reject anything below 1 here so the
            // behavior is identical everywhere.
            long long until_movenum_ll = 0;
            cmdstream >> textcolor;
            cmdstream >> textmoves;
            cmdstream >> until_movenum_ll;
            if (cmdstream.fail() || until_movenum_ll < 1) {
                return;
            }
            auto until_movenum = static_cast<size_t>(until_movenum_ll);

            std::vector<int> moves;
            std::istringstream movestream(textmoves);
            while (!movestream.eof()) {
                std::string textmove;
                getline(movestream, textmove, ',');
                auto sepidx = textmove.find_first_of(':');
                if (sepidx != std::string::npos) {
                    if (!(sepidx == 2 || sepidx == 3)) {
                        moves.clear();
                        break;
                    }
                    auto move1_compressed =
                        game.board.text_to_move(textmove.substr(0, sepidx));
                    auto move2_compressed =
                        game.board.text_to_move(textmove.substr(sepidx + 1));
                    if (move1_compressed == FastBoard::NO_VERTEX ||
                        move1_compressed == FastBoard::PASS ||
                        move1_compressed == FastBoard::RESIGN ||
                        move2_compressed == FastBoard::NO_VERTEX ||
                        move2_compressed == FastBoard::PASS ||
                        move2_compressed == FastBoard::RESIGN) {
                        moves.clear();
                        break;
                    }
                    auto move1_xy = game.board.get_xy(move1_compressed);
                    auto move2_xy = game.board.get_xy(move2_compressed);
                    auto xmin = std::min(move1_xy.first, move2_xy.first);
                    auto xmax = std::max(move1_xy.first, move2_xy.first);
                    auto ymin = std::min(move1_xy.second, move2_xy.second);
                    auto ymax = std::max(move1_xy.second, move2_xy.second);
                    for (auto move_x = xmin; move_x <= xmax; move_x++) {
                        for (auto move_y = ymin; move_y <= ymax; move_y++) {
                            moves.push_back(
                                game.board.get_vertex(move_x, move_y));
                        }
                    }
                } else {
                    auto move = game.board.text_to_move(textmove);
                    if (move == FastBoard::NO_VERTEX) {
                        moves.clear();
                        break;
                    }
                    moves.push_back(move);
                }
            }
            if (moves.empty()) {
                return;
            }

            int color;
            if (textcolor == "w" || textcolor == "white") {
                color = FastBoard::WHITE;
            } else if (textcolor == "b" || textcolor == "black") {
                color = FastBoard::BLACK;
            } else {
                return;
            }

            // (until_movenum >= 1 was already enforced at parse time.)
            // Guard the subtraction: get_movenum() is a size_t, so on a
            // fresh board (movenum == 0) the raw `movenum - 1` wraps to
            // SIZE_MAX and the restriction never expires.
            if (game.get_movenum() > 0) {
                until_movenum += game.get_movenum() - 1;
            }

            for (const auto& move : moves) {
                if (tag == "avoid") {
                    add_move_to_avoid(color, move, until_movenum);
                    if (move != FastBoard::PASS && move != FastBoard::RESIGN) {
                        if (color == FastBoard::BLACK) {
                            avoid_not_pass_resign_b = true;
                        } else {
                            avoid_not_pass_resign_w = true;
                        }
                    }
                } else {
                    add_move_to_allow(color, move, until_movenum);
                    if (color == FastBoard::BLACK) {
                        allow_b = true;
                    } else {
                        allow_w = true;
                    }
                }
            }
            if ((allow_b && avoid_not_pass_resign_b) ||
                (allow_w && avoid_not_pass_resign_w)) {
                /* If "allow" is in use, it is illegal to use "avoid" with any
                 * move that is not "pass" or "resign". */
                return;
            }
        } else if (tag == "w" || tag == "white") {
            m_who = FastBoard::WHITE;
        } else if (tag == "b" || tag == "black") {
            m_who = FastBoard::BLACK;
        } else if (tag == "interval") {
            cmdstream >> m_interval_centis;
            // A negative interval is not merely useless: think()/ponder()
            // compare `elapsed - last_output > interval_centis()`, which is
            // then true on EVERY 10 ms poll, so output_analysis() floods the
            // response body for the whole search window. The isdigit gate in
            // the AnalyzeTags constructor only rejects the bare-number
            // shorthand ("lz-analyze -5"); this explicit spelling reaches
            // here, so it needs its own guard (same discipline as minmoves).
            if (cmdstream.fail() || m_interval_centis < 0) {
                return;
            }
        } else if (tag == "minmoves") {
            // Same platform-dependent-extraction trap as until_movenum
            // above: streaming "-1" straight into the size_t member makes
            // libstdc++'s strtoull wrap it to SIZE_MAX (post_move_count()
            // then never truncates the analysis output), while MSVC sets
            // failbit. Read signed first; 0 stays legal ("only moves with
            // visits"), a negative count is rejected.
            long long min_moves_ll = 0;
            cmdstream >> min_moves_ll;
            if (cmdstream.fail() || min_moves_ll < 0) {
                return;
            }
            m_min_moves = static_cast<size_t>(min_moves_ll);
        } else {
            return;
        }
    }
}

void AnalyzeTags::add_move_to_avoid(const int color, const int vertex,
                                    const size_t until_move) {
    m_moves_to_avoid.emplace_back(color, until_move, vertex);
}

void AnalyzeTags::add_move_to_allow(const int color, const int vertex,
                                    const size_t until_move) {
    m_moves_to_allow.emplace_back(color, until_move, vertex);
}

int AnalyzeTags::interval_centis() const {
    return m_interval_centis;
}

int AnalyzeTags::invalid() const {
    return m_invalid;
}

int AnalyzeTags::who() const {
    return m_who;
}

size_t AnalyzeTags::post_move_count() const {
    return m_min_moves;
}

bool AnalyzeTags::is_to_avoid(const int color, const int vertex,
                              const size_t movenum) const {
    for (auto& move : m_moves_to_avoid) {
        if (color == move.color && vertex == move.vertex
            && movenum <= move.until_move) {
            return true;
        }
    }
    if (vertex != FastBoard::PASS && vertex != FastBoard::RESIGN) {
        auto active_allow = false;
        for (auto& move : m_moves_to_allow) {
            if (color == move.color && movenum <= move.until_move) {
                active_allow = true;
                if (vertex == move.vertex) {
                    return false;
                }
            }
        }
        if (active_allow) {
            return true;
        }
    }
    return false;
}

bool AnalyzeTags::has_move_restrictions() const {
    return !m_moves_to_avoid.empty() || !m_moves_to_allow.empty();
}

std::unique_ptr<Network> GTP::s_network;

void GTP::initialize(std::unique_ptr<Network>&& net) {
    s_network = std::move(net);

    bool result;
    std::string message;
    std::tie(result, message) =
        set_max_memory(cfg_max_memory, cfg_max_cache_ratio_percent);
    if (!result) {
        // This should only ever happen with 60 block networks on 32bit machine.
        myprintf("LOW MEMORY SETTINGS! Couldn't set default memory limits.\n");
        myprintf("The network you are using might be too big\n");
        myprintf("for the default settings on your system.\n");
        throw std::runtime_error("Error setting memory requirements.");
    }
    myprintf("%s\n", message.c_str());
}

void GTP::setup_default_parameters() {
    cfg_gtp_mode = false;
    cfg_allow_pondering = true;

    // we will re-calculate this on Leela.cpp
    cfg_num_threads = 1;
    // we will re-calculate this on Leela.cpp
    cfg_batch_size = 1;

    cfg_max_memory = UCTSearch::DEFAULT_MAX_MEMORY;
    cfg_max_playouts = UCTSearch::UNLIMITED_PLAYOUTS;
    cfg_max_visits = UCTSearch::UNLIMITED_PLAYOUTS;
    // This will be overwriiten in initialize() after network size is known.
    cfg_max_tree_size = UCTSearch::DEFAULT_MAX_MEMORY;
    cfg_max_cache_ratio_percent = 10;
    // PhoenixGo: keep AUTO for TimeControl's base time allocation (board_div=9),
    // but have_alternate_moves() is modified to always return true (no pruning).
    // PG has no prune_noncontenders / have_alternate_moves concept.
    cfg_timemanage = TimeManagement::AUTO;
    cfg_lagbuffer_cs = 100;
    cfg_weightsfile = leelaz_file("best-network");
#ifdef USE_OPENCL
    cfg_gpus = {};
    cfg_sgemm_exhaustive = false;
    cfg_tune_only = false;

#ifdef USE_HALF
    cfg_precision = precision_t::AUTO;
#endif
#endif
    // PhoenixGo: c_puct=2.5, PUCT uses sqrt(N) not sqrt(N*log(...))
    cfg_puct = 2.5f;
    cfg_logpuct = 0.015f;
    cfg_logconst = 1.7f;
    cfg_softmax_temp = 1.0f;
    // PhoenixGo: FPU uses default_act=0 (no reduction), set to 0 to match
    cfg_fpu_reduction = 0.0f;
    // v0.2.0 KataGo-inspired options: all default to v0.1.8 behavior.
    // FPU parent-weight blending (KataGo fpuParentWeightByVisitedPolicy):
    // 0 = pure parent Q (PhoenixGo behavior), >0 blends toward the NN eval
    // weighted by visited policy mass.
    cfg_fpu_parent_weight = 0.0f;
    // Root policy softmax temperature (KataGo rootPolicyTemperature):
    // 1.0 = identity, keeps v0.1.8 behavior.
    cfg_root_policy_temp = 1.0f;
    // Child playout cap (KataGo v1 "cp"): 0 = off (v0.1.8 behavior).
    cfg_playout_cap = 0.0f;
    // Chosen-move temperature halflife (KataGo chosenMoveTemperature):
    // off by default; --noise training mode enables it (early=1.0, late=0.0,
    // halflife=19) in Leela.cpp.
    cfg_chosen_move_temp_enable = false;
    cfg_chosen_move_temp_early = 1.0f;
    cfg_chosen_move_temp = 0.0f;
    cfg_chosen_move_temp_halflife = 19.0f;
    // Policy target pruning (KataGo PST): 0 = off; --noise sets K=16.
    cfg_pst_k = 0;
    // PhoenixGo: v_resign=-0.9 (Q value) => winrate < 5%
    // -1 = use default 10%; we set 5 to match PhoenixGo
    cfg_resignpct = 5;
    cfg_noise = false;
    cfg_fpu_root_reduction = cfg_fpu_reduction;  // PhoenixGo: same as non-root (0.0)
    cfg_ci_alpha = 1e-5f;
    // PhoenixGo: PG has no LCB concept (see PhoenixGo mcts_engine.cc GetBestMove)
    // PG sorts by visit_count only. Set ratio > 1.0 so NodeComp's LCB condition
    // (visits > lcb_min_visits = ratio * max_visits) never triggers, making
    // sort_children fall back to pure visit-count ordering (PG behavior).
    cfg_lcb_min_visit_ratio = 2.0f;
    // PhoenixGo time management defaults (see PhoenixGo etc/mcts_cpu.conf)
    // early_stop: enable=1, check_every_ms=100, sims_factor=1.0, sims_threshold=2000
    cfg_early_stop_enable = true;
    cfg_early_stop_check_every_ms = 100;
    cfg_early_stop_sims_factor = 1.0f;
    cfg_early_stop_sims_threshold = 2000;
    // unstable_overtime: enable=1, time_factor=0.3
    cfg_unstable_overtime_enable = true;
    cfg_unstable_overtime_time_factor = 0.3f;
    // behind_overtime: enable=1, act_threshold=0.0, time_factor=0.3
    cfg_behind_overtime_enable = true;
    cfg_behind_overtime_act_threshold = 0.0f;
    cfg_behind_overtime_time_factor = 0.3f;
    // time_control: enable=1, c_denom=20, c_maxply=40, reserved_time=1.0
    // (matches PhoenixGo etc/mcts_*.conf). min_time/byo_yomi_after keep the
    // proto defaults (0).
    //
    // timeout_ms_per_step = 30000, matching PhoenixGo's shipped configs.
    // An earlier revision used 5000 on the claim that the win-x64 release
    // (etc/mcts_1gpu_notensorrt.conf) shipped it; that premise is false --
    // every non-*_grp config in PhoenixGo's etc/ sets 30000 (mcts_1gpu.conf:5,
    // mcts_1gpu_notensorrt.conf:5, mcts_cpu.conf:5, mcts_2..8gpu.conf:5,
    // mcts_dist.conf:5, mcts_async_dist.conf:7); only the Go-Review-Partner
    // *_grp configs use 0. Since this value is the size of the per-move budget
    // when the controller never sends time_settings, 5000 halved every
    // clock-less move relative to real PhoenixGo for no gain. Set the GTP
    // option "PG Timeout Ms Per Step" to override.
    cfg_time_control_enable = true;
    cfg_time_control_c_denom = 20;
    cfg_time_control_c_maxply = 40;
    cfg_time_control_reserved_time = 1.0f;
    cfg_time_control_min_time = 0.0f;
    cfg_time_control_byo_after = 0;
    cfg_timeout_ms_per_step = 30000;
    // 对弈模式默认不做温度采样：get_best_move 直接选最大访问量手（argmax）。
    // 温度 0.1 看似"近贪婪"，但当第一/第二手访问量接近时（如 1000 vs 900，
    // 指数 1/0.1=10 → 权重 0.9^10≈0.35）第二手仍会被以 ~26% 概率选中，
    // 表现为随机出现的怪招。温度采样只在训练模式（--noise）启用，
    // 由 Leela.cpp 覆盖为 cnt=30 / temp=1.0。
    cfg_random_cnt = 0;
    cfg_random_min_visits = 1;
    cfg_random_temp = 0.1f;  // 训练模式 --noise 时在 Leela.cpp 覆盖为1.0
    // PhoenixGo: cfg_dumbpass=true to skip LZ's relative_score post-processing
    // in get_best_move (see PhoenixGo mcts_engine.cc GetBestMove).
    // PG picks best move by visit_count only (get_best_move_mode=0), no
    // score-based Pass override. dumb_pass suppression is handled in
    // create_children (policy capped to 1e-5 when passing loses).
    cfg_dumbpass = true;
    cfg_logfile_handle = nullptr;
    cfg_quiet = false;
    cfg_benchmark = false;
#ifdef USE_CPU_ONLY
    cfg_cpu_only = true;
#else
    cfg_cpu_only = false;
#endif

    cfg_analyze_tags = AnalyzeTags{};

    // C++11 doesn't guarantee *anything* about how random this is,
    // and in MinGW it isn't random at all. But we can mix it in, which
    // helps when it *is* high quality (Linux, MSVC).
    std::random_device rd;
    std::ranlux48 gen(rd());
    // Two gen() calls in one expression are unsequenced modifications of the
    // same generator object (UB since C++11). Sequence them explicitly.
    const auto draw1 = gen();
    const auto draw2 = gen();
    std::uint64_t seed1 = (draw1 << 16) ^ draw2;
    // If the above fails, this is one of our best, portable, bets.
    std::uint64_t seed2 =
        std::chrono::high_resolution_clock::now().time_since_epoch().count();
    cfg_rng_seed = seed1 ^ seed2;
}

const std::string GTP::s_commands[] = {
    "protocol_version",
    "name",
    "version",
    "quit",
    "known_command",
    "list_commands",
    "boardsize",
    "clear_board",
    "komi",
    "play",
    "genmove",
    "showboard",
    "undo",
    "final_score",
    "final_status_list",
    "time_settings",
    "time_left",
    // PhoenixGo's remaining-clock query (mcts_main.cc:185-189 answers
    // GetByoYomiTimer().GetRemainTime(color) in seconds). Distinct from
    // time_left, which SETS the clock for a colour.
    "get_remain_time",
    "fixed_handicap",
    "last_move",
    "move_history",
    "clear_cache",
    "place_free_handicap",
    "set_free_handicap",
    "loadsgf",
    "printsgf",
    // Training-data surface. All five are implemented in execute() and are
    // what a self-play controller uses to collect chunks; listing them keeps
    // known_command()/list_commands() honest about the implemented surface
    // (registered R36: 9 commands were dispatched but unadvertised, so a
    // controller that probes with known_command before collecting would have
    // been told "unsupported" and silently produced zero chunks).
    "load_training",
    "save_training",
    "dump_training",
    "dump_debug",
    "dump_supervised",
    "kgs-genmove_cleanup",
    "kgs-time_settings",
    "kgs-game_over",
    // Standard KGS extension: answered with a polite refusal, but answering
    // is part of the KGS contract, so it belongs in the advertised set.
    "kgs-chat",
    // PhoenixGo's debug surface (mcts_main.cc:247-252). Paired with the
    // GetLastMoveDebugStr() line PG prints to stderr on every `play`, so keep
    // the two commands in lockstep with each other.
    "get_debug_info",
    "get_last_move_debug_info",
    "heatmap",
    "lz-analyze",
    "lz-genmove_analyze",
    "lz-memory_report",
    "lz-setoption",
    "stop",
    // netbench (NN throughput report) and the two classic GTP synonyms
    // "auto"/"go" (both handled by the same `go` branch, guarded by a length
    // check so "gomill-explain_last_move" is not swallowed).
    "netbench",
    "auto",
    "go",
    "gomill-explain_last_move",
    ""
};

// Default/min/max could be moved into separate fields,
// but for now we assume that the GUI will not send us invalid info.
const std::string GTP::s_options[] = {
    // 0 = "auto": set_max_memory() turns 0 into UCTSearch::DEFAULT_MAX_MEMORY
    // (5.2 GiB on 64-bit), which is what the engine uses when no GUI ever
    // touches this option. The old "default 2048" advertised 2 GiB, so a GUI
    // that simply wrote back the listed default silently cut the tree budget
    // from ~5.2 GiB to 2 GiB. The handler rejects 1..127 although the spin
    // advertises min 0: the spin syntax cannot express the hole
    // {0} ∪ [128, 131072], and 0 must stay legal (=auto), so the advertised
    // range is an intentional superset of the enforced one (P46-A F1).
    "option name Maximum Memory Use (MiB) type spin default 0 min 0 max 131072",
    "option name Percentage of memory for cache type spin default 10 min 1 max 99",
    "option name Visits type spin default 0 min 0 max 1000000000",
    "option name Playouts type spin default 0 min 0 max 1000000000",
    "option name Lagbuffer type spin default 100 min 0 max 3000",
    "option name Resign Percentage type spin default 5 min -1 max 30",
    "option name Pondering type check default true",
    // PhoenixGo time control (mcts_config.proto / etc/mcts_cpu.conf)
    "option name PG Time Control type check default true",
    "option name PG Time Control C Denom type spin default 20 min 1 max 1000",
    "option name PG Time Control C Maxply type spin default 40 min 0 max 1000",
    "option name PG Time Control Reserved Time type spin default 100 min 0 max 60000",
    "option name PG Time Control Min Time type spin default 0 min 0 max 60000",
    "option name PG Time Control Byo Yomi After type spin default 0 min 0 max 1000",
    // default 30000 must match cfg_timeout_ms_per_step in
    // setup_default_parameters() (GTP.cpp); GUIs build their settings dialog
    // from this listing, and a stale 5000 here makes the dialog disagree with
    // the engine's actual per-step fallback (30000).
    "option name PG Timeout Ms Per Step type spin default 30000 min 0 max 3600000",
    // v0.2.0 KataGo-inspired options
    "option name FPU Parent Weight type spin default 0 min 0 max 100",
    "option name Root Policy Temp type spin default 100 min 1 max 400",
    "option name Playout Cap type spin default 0 min 0 max 100",
    "option name Chosen Move Temp type spin default 0 min 0 max 400",
    "option name Chosen Move Temp Late type spin default 0 min 0 max 400",
    "option name Chosen Move Temp Halflife type spin default 19 min 1 max 1000",
    "option name PST K type spin default 0 min 0 max 362",
    ""
};

std::string GTP::get_life_list(const GameState& game, const bool live) {
    std::vector<std::string> stringlist;
    std::string result;
    const auto& board = game.board;

    if (live) {
        for (int i = 0; i < board.get_boardsize(); i++) {
            for (int j = 0; j < board.get_boardsize(); j++) {
                int vertex = board.get_vertex(i, j);

                if (board.get_state(vertex) != FastBoard::EMPTY) {
                    stringlist.push_back(board.get_string(vertex));
                }
            }
        }
    }

    // remove multiple mentions of the same string
    // unique reorders and returns new iterator, erase actually deletes
    std::sort(begin(stringlist), end(stringlist));
    stringlist.erase(std::unique(begin(stringlist), end(stringlist)),
                     end(stringlist));

    for (size_t i = 0; i < stringlist.size(); i++) {
        result += (i == 0 ? "" : "\n") + stringlist[i];
    }

    return result;
}

// GTP reports clock values in seconds; the engine stores centiseconds in a
// plain int. `secs * 100` overflows (UB, and in practice a negative clock,
// which TimeControl then reads as "already in byo-yomi with 0 left") for any
// main time above ~21.5 million seconds. Reject instead.
static bool seconds_to_centis(const int secs, int& out) {
    constexpr int limit = std::numeric_limits<int>::max() / 100;
    if (secs < 0 || secs > limit) {
        return false;
    }
    out = secs * 100;
    return true;
}

// Lower-case only the leading command word and leave everything after it
// untouched.
//
// The GTP spec makes command NAMES case-insensitive. The lines that carry a
// filesystem path argument (loadsgf/printsgf/dump_training/...) must NOT be
// lower-cased as a whole, so that `dump_training b GPU0_sp_000001` keeps the
// chunk name the self-play driver looks for. Doing only that half of the job
// left `DUMP_TRAINING b GPU0_sp_000001` answering "? unknown command", because
// the dispatch at the bottom of execute() compares against the literal
// lower-case names. Fix the case-sensitive comparison at its root instead of
// re-lowercasing the arguments.
static std::string lowercase_command_token(std::string s) {
    const auto first = s.find_first_not_of(" \t");
    if (first == std::string::npos) {
        return s;
    }
    auto last = s.find_first_of(" \t", first);
    if (last == std::string::npos) {
        last = s.size();
    }
    for (auto i = first; i < last; i++) {
        s[i] = static_cast<char>(std::tolower(static_cast<unsigned char>(s[i])));
    }
    return s;
}

// The command as the dispatcher below wants it: no leading whitespace, and
// only the command word folded to lower case.
//
// The preprocessing loop in execute() collapses runs of whitespace but keeps
// ONE leading space, and the `strm >> std::noskipws >> spacer` branch of the
// id-parsing path leaves one behind as well. Since every dispatch site is
// `command.find("name") == 0`, that space turned the command into
// "? unknown command" -- e.g. "  DUMP_DEBUG x" was silently dropped. All the
// path-carrying commands parse their arguments with `>>`, which skips
// whitespace, so trimming the front cannot shift an argument.
//
// The back is trimmed for the mirror-image reason: the same loop keeps ONE
// TRAILING space, and the five exact-match dispatches at the top of
// execute() (protocol_version / name / version / quit / stop) compare with
// `command == "..."`, so "stop " or "name " fell through to the generic
// "? unknown command" tail. Those five are precisely the commands a
// controller sends at session boundaries, so a stray CR-less trailing space
// looked like a failed session. Trailing whitespace is never part of a GTP
// argument either (">>" skips it), so trimming it is safe everywhere.
static std::string normalize_command(std::string s) {
    const auto first = s.find_first_not_of(" \t");
    if (first == std::string::npos) {
        return {};
    }
    s.erase(0, first);
    const auto last = s.find_last_not_of(" \t");
    s.erase(last + 1);
    return lowercase_command_token(s);
}

// Does the leading command WORD of `xinput` name one of the commands whose
// argument is a filesystem path? Compared case-insensitively and over the
// whole word.
//
// Two ways the older checks got this wrong:
//   * a plain substring search anywhere in the line, so an ARGUMENT that
//     merely contained a command name (`load_training printsgf_notes`)
//     suppressed lower-casing for the whole line;
//   * a case-sensitive prefix compare against the raw input, so the
//     upper-case spelling `DUMP_TRAINING b GPU0_sp_000001` was not
//     recognised as a path command, the whole line got lower-cased, and the
//     chunk name the self-play driver looks for was destroyed again.
// Whole-word + case-insensitive satisfies both directions: the command word
// is folded so dispatch works, and only the arguments keep their case.
static bool has_path_command(const std::string& xinput) {
    // GTP ids: a command may be preceded by an integer id ("17 loadsgf
    // game.sgf"), and PG's own GTPServing parses ids. Skip one all-digit
    // leading token so the check below sees the command word; otherwise an
    // id-bearing path command was not recognized, the whole line got
    // lower-cased, and the path argument was destroyed — the exact failure
    // the case_preserving_commands mechanism exists to prevent.
    auto first = xinput.find_first_not_of(" \t");
    if (first == std::string::npos) {
        return false;
    }
    auto last = xinput.find_first_of(" \t", first);
    if (last == std::string::npos) {
        last = xinput.size();
    }
    auto word = xinput.substr(first, last - first);
    const auto digits = [](unsigned char c) { return std::isdigit(c) != 0; };
    if (!word.empty()
        && std::all_of(word.begin(), word.end(), digits)) {
        first = xinput.find_first_not_of(" \t", last);
        if (first == std::string::npos) {
            return false;
        }
        last = xinput.find_first_of(" \t", first);
        if (last == std::string::npos) {
            last = xinput.size();
        }
        word = xinput.substr(first, last - first);
    }
    for (auto& c : word) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    static const char* const case_preserving_commands[] = {
        "loadsgf",      "printsgf",      "dump_training", "save_training",
        "load_training", "dump_debug",   "dump_supervised",
    };
    for (const char* pathcmd : case_preserving_commands) {
        if (word == pathcmd) {
            return true;
        }
    }
    return false;
}

void GTP::execute(GameState& game, const std::string& xinput) {
    std::string input;
    static auto search = std::make_unique<UCTSearch>(game, *s_network);

    // Required on Unixy systems, and for every command whose arguments
    // include a filesystem path. GTP command names are case insensitive but
    // paths are not: lower-casing the whole line made `dump_training b
    // GPU0_sp_000001` write gpu0_sp_000001.0.gz while the self-play driver
    // went looking for GPU0_sp_000001.0.gz. On Windows that is invisible; on
    // the Linux training containers every single chunk was silently dropped.
    //
    // Anchor the match at the start of the line AND make it
    // case-insensitive over the whole leading word. Matching anywhere meant
    // that an *argument* containing a command name (e.g. `load_training
    // printsgf_notes`) suppressed lower-casing for a whole line full of
    // upper-case commands, breaking dispatch for every command after it.
    // Matching the raw prefix case-sensitively meant the upper-case spelling
    // `DUMP_TRAINING b GPU0_sp_000001` was not seen as a path command at all,
    // so the whole line was lower-cased and the chunk name was destroyed.
    const bool transform_lowercase = !has_path_command(xinput);

    /* eat empty lines, simple preprocessing, lower case */
    for (unsigned int tmp = 0; tmp < xinput.size(); tmp++) {
        if (xinput[tmp] == 9) {
            input += " ";
        } else if ((xinput[tmp] > 0 && xinput[tmp] <= 9)
                   || (xinput[tmp] >= 11 && xinput[tmp] <= 31)
                   || xinput[tmp] == 127) {
            continue;
        } else {
            if (transform_lowercase) {
                // std::tolower takes an int that must be representable as
                // unsigned char (or EOF); a negative char (non-ASCII byte)
                // is UB. Cast before calling.
                input += std::tolower(static_cast<unsigned char>(xinput[tmp]));
            } else {
                input += xinput[tmp];
            }
        }

        // eat multi whitespace
        if (input.size() > 1) {
            if (std::isspace(static_cast<unsigned char>(input[input.size() - 2]))
                && std::isspace(
                       static_cast<unsigned char>(input[input.size() - 1]))) {
                input.resize(input.size() - 1);
            }
        }
    }

    std::string command;
    int id = -1;
    // An id that does not fit in int (>= 2^31) fails extraction, and every
    // later extraction on the failed stream is a no-op, so `command` stays
    // empty -- the ignore-empty-line rule below would then swallow the
    // response ENTIRELY and a strict controller waits forever. Upstream LZ
    // (which has no such rule) answers "? unknown command" for these lines.
    // The sent id cannot be echoed faithfully (it does not fit), so the
    // response carries no id, like any other unparseable line.
    bool id_extraction_failed = false;
    // An id followed IMMEDIATELY by a non-whitespace character ("5x"): the
    // noskipws read below consumes that character as the command word and
    // getline then sees EOF, so `command` stays empty -- the same
    // zero-response hole as the id-overflow case, one character wide. A
    // bare id ("5", "5 ") keeps the ignore semantics (the spacer is
    // whitespace, or absent at EOF), but "5x" is an unknown command word
    // and upstream LZ answers "? unknown command" for it.
    bool command_word_after_id = false;

    // The id/command branch looks at the first NON-whitespace character:
    // "17 cmd" and " 17 cmd" (leading spaces before an id) are both id
    // lines. Testing input[0] alone missed the leading-space-with-id combo
    // -- the id then became the command word and the line answered
    // "? unknown command" (round-11 normalize_command covered the other
    // two combos; this was the residual third).
    const auto first_char_pos = input.find_first_not_of(" \t\r\n\v\f");
    const auto first_char = first_char_pos == std::string::npos
                                ? '\0'
                                : input[first_char_pos];

    if (input == "") {
        return;
    } else if (input == "exit") {
        exit(EXIT_SUCCESS);
    } else if (input.find("#") == 0) {
        return;
    } else if (std::isdigit(static_cast<unsigned char>(first_char))) {
        std::istringstream strm(input);
        char spacer;
        strm >> id;
        id_extraction_failed = strm.fail();
        if (!id_extraction_failed) {
            strm >> std::noskipws >> spacer;
            if (!strm.fail()
                && !std::isspace(static_cast<unsigned char>(spacer))) {
                command_word_after_id = true;
            }
        }
        std::getline(strm, command);
        command = normalize_command(command);
    } else {
        command = normalize_command(input);
    }

    // A line that was only whitespace (or an id with no command word)
    // normalizes to the empty string. The GTP convention is to ignore it;
    // answering "? unknown command" would desynchronise controllers that
    // count exactly one response per request.
    //
    // command_word_after_id means "a non-whitespace character immediately
    // follows the id" (e.g. "5x komi 7.5"). That is malformed input no
    // matter what follows, so the flag must be consulted UNCONDITIONALLY:
    // it used to be read only inside the empty-command branch, so
    // "5x komi 7.5" answered "=5" AND applied the command (upstream LZ:
    // "? unknown command"), and "17! printsgf x.sgf" even destroyed the
    // path's letter case (has_path_command's first word is "17!", which
    // misses the path table, so the whole line got lowercased). The flag
    // is false for every legal line ("17 komi" has whitespace after the
    // id), so this cannot affect valid input (R40-A F1).
    if (command_word_after_id) {
        gtp_fail_printf(-1, "unknown command");
        return;
    }
    if (command.empty()) {
        if (id_extraction_failed) {
            gtp_fail_printf(-1, "unknown command");
            return;
        }
        return;
    }

    /* process commands */
    if (command == "protocol_version") {
        gtp_printf(id, "%d", GTP_VERSION);
        return;
    } else if (command == "name") {
        gtp_printf(id, PROGRAM_NAME);
        return;
    } else if (command == "version") {
        gtp_printf(id, PROGRAM_VERSION);
        return;
    } else if (command == "quit") {
        gtp_printf(id, "");
        exit(EXIT_SUCCESS);
    } else if (command == "stop") {
        // Sent by controllers to end pondering/analysis. ponder() already
        // exits on input_pending(), so by the time this is dispatched there
        // is nothing to do — but answering "? unknown command" makes strict
        // controllers treat the session as failed.
        gtp_printf(id, "");
        return;
    } else if (command.find("known_command") == 0) {
        std::istringstream cmdstream(command);
        std::string tmp;

        cmdstream >> tmp; /* remove known_command */
        if (!(cmdstream >> tmp)) {
            // Bare "known_command" has no argument to look up. Test the
            // extraction, not the value: this toolchain's string extraction
            // keeps the previous content on failure, so without the check
            // tmp would still read "known_command" and we would answer
            // "true" for our own name.
            gtp_printf(id, "false");
            return;
        }

        for (int i = 0; s_commands[i].size() > 0; i++) {
            if (tmp == s_commands[i]) {
                gtp_printf(id, "true");
                return;
            }
        }

        gtp_printf(id, "false");
        return;
    } else if (command.find("list_commands") == 0) {
        std::string outtmp(s_commands[0]);
        for (int i = 1; s_commands[i].size() > 0; i++) {
             outtmp = outtmp + "\n" + s_commands[i];
        }
        gtp_printf(id, "%s", outtmp.c_str());
        return;
    } else if (command.find("boardsize") == 0) {
        std::istringstream cmdstream(command);
        std::string stmp;
        int tmp;

        cmdstream >> stmp; // eat boardsize
        cmdstream >> tmp;

        if (!cmdstream.fail()) {
            if (tmp != BOARD_SIZE) {
                gtp_fail_printf(id, "unacceptable size");
            } else {
                float old_komi = game.get_komi();
                Training::clear_training();
                game.init_game(tmp, old_komi);
                gtp_printf(id, "");
            }
        } else {
            gtp_fail_printf(id, "syntax not understood");
        }

        return;
    } else if (command.find("clear_board") == 0) {
        Training::clear_training();
        game.reset_game();
        search = std::make_unique<UCTSearch>(game, *s_network);
        assert(UCTNodePointer::get_tree_size() == 0);
        gtp_printf(id, "");
        return;
    } else if (command.find("komi") == 0) {
        std::istringstream cmdstream(command);
        std::string tmp;
        float komi = KOMI;
        float old_komi = game.get_komi();

        cmdstream >> tmp; // eat komi
        cmdstream >> komi;

        // Reject non-finite komi: stream extraction accepts "nan"/"inf"
        // (strtod semantics), and a NaN komi silently poisons final_score
        // (both NaN comparisons fall through to "0") and the SGF KM[] value.
        if (!cmdstream.fail() && std::isfinite(komi)) {
            if (komi != old_komi) {
                game.set_komi(komi);
            }
            gtp_printf(id, "");
        } else {
            gtp_fail_printf(id, "syntax not understood");
        }

        return;
    } else if (command.find("play") == 0) {
        std::istringstream cmdstream(command);
        std::string tmp;
        std::string color, vertex;

        cmdstream >> tmp; // eat play
        cmdstream >> color;
        cmdstream >> vertex;

        if (!cmdstream.fail()) {
            if (!game.play_textmove(color, vertex)) {
                gtp_fail_printf(id, "illegal move");
            } else {
                gtp_printf(id, "");
                // PhoenixGo echoes the debugger line to stderr after `play`
                // (mcts_main.cc:227). stderr only, so the GTP response on
                // stdout stays intact.
                print_last_move_debug_info(*search);

                // PhoenixGo resumes the background search after EVERY move,
                // not just after genmove (mcts_engine.cc:181-185,
                // SearchResume): the engine is meant to spend the opponent's
                // turn thinking. Without this a controller that only sends
                // play/genmove (Sabaki manual play, the self-play driver,
                // Tencent-style scripts) leaves the fork completely idle for
                // the whole opponent move -- tens of seconds of playouts lost
                // per move. KGS-style controllers are unaffected because
                // time_left already triggers ponder(); this only covers the
                // paths that never send time_left.
                // A double pass also ends the game: PG's Move() returns
                // *before* its SearchResume when IsDoublePass() (mcts_engine.cc),
                // so it stops pondering on game over too. Pondering a terminal
                // root just burns a core on a position create_children() will
                // never expand, until the next command arrives.
                if (cfg_allow_pondering && !game.has_resigned()
                    && game.get_passes() < 2) {
                    search->ponder();
                }
            }
        } else {
            gtp_fail_printf(id, "syntax not understood");
        }
        return;
    } else if (command.find("genmove") == 0
               || command.find("lz-genmove_analyze") == 0) {
        auto analysis_output = command.find("lz-genmove_analyze") == 0;

        std::istringstream cmdstream(command);
        std::string tmp;
        cmdstream >> tmp; // eat genmove

        int who;
        AnalyzeTags tags;

        if (analysis_output) {
            tags = AnalyzeTags{cmdstream, game};
            if (tags.invalid()) {
                gtp_fail_printf(id, "cannot parse analyze tags");
                return;
            }
            who = tags.who();
        } else {
            /* genmove command */
            // Test extraction success, NOT the extracted value: a bare
            // "genmove" exhausts the stream, and whether `tmp` ends up empty
            // or retains the previous word differs between libstdc++ versions
            // (GCC 16.1.0 keeps the old contents, contrary to C++11
            // [string.io]). `if (stream >> color)` is correct under both.
            std::string color;
            if (cmdstream >> color) {
                if (color == "w" || color == "white") {
                    who = FastBoard::WHITE;
                } else if (color == "b" || color == "black") {
                    who = FastBoard::BLACK;
                } else {
                    gtp_fail_printf(id, "syntax error");
                    return;
                }
            } else {
                // Bare "genmove" (GTP spec: play the side whose turn it is).
                // PhoenixGo's GTPExecute (mcts_main.cc:230-241) treats a
                // wrong/absent colour as "keep the current player", so the
                // upstream-LZ required-argument behaviour rejected the very
                // invocation every standard controller sends first.
                who = game.get_to_move();
            }
        }

        if (analysis_output) {
            // Start of multi-line response
            cfg_analyze_tags = tags;
            if (id != -1) {
                gtp_printf_raw("=%d\n", id);
            } else {
                gtp_printf_raw("=\n");
            }
        }
        // start thinking
        {
            game.set_to_move(who);
            // Outputs winrate and pvs for lz-genmove_analyze
            int move = search->think(who);
            game.play_move(move);

            std::string vertex = game.move_to_text(move);
            // PhoenixGo prints the debugger line to stderr after genmove too
            // (mcts_main.cc:240). Skipped for lz-genmove_analyze, which is a
            // fork extension and owns the whole response.
            if (!analysis_output) {
                print_last_move_debug_info(*search);
            }
            if (!analysis_output) {
                gtp_printf(id, "%s", vertex.c_str());
            } else {
                gtp_printf_raw("play %s\n", vertex.c_str());
            }
        }

        // lz-genmove_analyze owns the whole response: its terminating blank
        // line is emitted below, so a ponder() here would sit *inside* the
        // multi-line body and the analyzer would never see the terminator.
        // (PG's genmove, mcts_main.cc:230-242, also returns synchronously.)
        if (cfg_allow_pondering && !analysis_output) {
            // now start pondering
            // Game over (double pass) stops pondering here too, exactly like
            // the play path above -- PG's Move() returns before SearchResume
            // on IsDoublePass().
            if (!game.has_resigned() && game.get_passes() < 2) {
                // Outputs winrate and pvs through gtp for lz-genmove_analyze
                search->ponder();
            }
        }
        if (analysis_output) {
            // Terminate multi-line response
            gtp_printf_raw("\n");
        }
        cfg_analyze_tags = {};
        return;
    } else if (command.find("lz-analyze") == 0) {
        std::istringstream cmdstream(command);
        std::string tmp;

        cmdstream >> tmp; // eat lz-analyze
        AnalyzeTags tags{cmdstream, game};
        if (tags.invalid()) {
            gtp_fail_printf(id, "cannot parse analyze tags");
            return;
        }
        // Start multi-line response.
        if (id != -1) {
            gtp_printf_raw("=%d\n", id);
        } else {
            gtp_printf_raw("=\n");
        }
        // Now start pondering.
        // get_passes() < 2: 与 play/genmove/time_left 同款守卫(§6.18.1-6)——
        // 终局后 ponder 只会在终局分支上空转烧核。
        if (!game.has_resigned() && game.get_passes() < 2) {
            cfg_analyze_tags = tags;
            // Outputs winrate and pvs through gtp
            game.set_to_move(tags.who());
            search->ponder();
        }
        cfg_analyze_tags = {};
        // Terminate multi-line response
        gtp_printf_raw("\n");
        return;
    } else if (command.find("kgs-genmove_cleanup") == 0) {
        std::istringstream cmdstream(command);
        std::string tmp;

        cmdstream >> tmp; // eat kgs-genmove_cleanup
        cmdstream >> tmp;

        if (!cmdstream.fail()) {
            int who;
            if (tmp == "w" || tmp == "white") {
                who = FastBoard::WHITE;
            } else if (tmp == "b" || tmp == "black") {
                who = FastBoard::BLACK;
            } else {
                gtp_fail_printf(id, "syntax error");
                return;
            }
            game.set_passes(0);
            {
                game.set_to_move(who);
                int move = search->think(who, UCTSearch::NOPASS);
                game.play_move(move);

                std::string vertex = game.move_to_text(move);
                gtp_printf(id, "%s", vertex.c_str());
            }
            if (cfg_allow_pondering) {
                // now start pondering
                if (!game.has_resigned()) {
                    search->ponder();
                }
            }
        } else {
            gtp_fail_printf(id, "syntax not understood");
        }
        return;
    } else if (command.find("undo") == 0) {
        if (game.undo_move()) {
            // 与 boardsize/clear_board/loadsgf 同款: 对局上下文已改变, 被放弃
            // 分支的 TimeStep 若留在 m_data, 会带着后续终局的单一 winner 标签
            // 混进下一个 chunk (loadsgf 侧同类残余已修)。重放会在 think() 里
            // 重新 record, 主线样本无损失。
            Training::clear_training();
            gtp_printf(id, "");
        } else {
            gtp_fail_printf(id, "cannot undo");
        }
        return;
    } else if (command.find("showboard") == 0) {
        // GTP: the board belongs in the response body. display_state() writes
        // to stderr, so use the string form here.
        // board_to_string() ends with a newline and gtp_fprintf terminates
        // the frame with "\n\n": without trimming, the frame carries a third
        // newline (an extra blank line) that a strict controller counting
        // exactly one response per command reads as a malformation. Same
        // reasoning as get_debug_info below; KataGo trims double newlines
        // for exactly this (cpp/command/gtp.cpp).
        auto boardstr = game.state_to_string();
        while (!boardstr.empty() && boardstr.back() == '\n') {
            boardstr.pop_back();
        }
        gtp_printf(id, "%s", boardstr.c_str());
        return;
    } else if (command.find("final_score") == 0) {
        // GTP result must not re-subtract the handicap stones (they already
        // count as black area); see FastState::get_game_score().
        float ftmp = game.get_game_score();
        /* white wins */
        if (ftmp < -0.1) {
            gtp_printf(id, "W+%3.1f", float(fabs(ftmp)));
        } else if (ftmp > 0.1) {
            gtp_printf(id, "B+%3.1f", ftmp);
        } else {
            gtp_printf(id, "0");
        }
        return;
    } else if (command.find("final_status_list") == 0) {
        // TT scoring has no dead-stone concept: FastBoard::area_score counts
        // every stone on the board as alive (matching PhoenixGo CalcScore),
        // so get_life_list(game, false) is always empty and "alive" lists
        // all strings. Inherited from LZ upstream; GUI dead-stone marking is
        // intentionally unavailable.
        if (command.find("alive") != std::string::npos) {
            std::string livelist = get_life_list(game, true);
            gtp_printf(id, "%s", livelist.c_str());
        } else if (command.find("dead") != std::string::npos) {
            std::string deadlist = get_life_list(game, false);
            gtp_printf(id, "%s", deadlist.c_str());
        } else {
            gtp_printf(id, "");
        }
        return;
    } else if (command.find("time_settings") == 0) {
        std::istringstream cmdstream(command);
        std::string tmp;
        int maintime, byotime, byostones;

        cmdstream >> tmp >> maintime >> byotime >> byostones;

        int main_centis, byo_centis;
        if (!cmdstream.fail() && byostones >= 0
            && seconds_to_centis(maintime, main_centis)
            && seconds_to_centis(byotime, byo_centis)) {
            // convert to centiseconds and set
            game.set_timecontrol(main_centis, byo_centis, byostones, 0);

            gtp_printf(id, "");
        } else {
            gtp_fail_printf(id, "syntax not understood");
        }
        return;
    } else if (command.find("time_left") == 0) {
        std::istringstream cmdstream(command);
        std::string tmp, color;
        int time, stones;

        cmdstream >> tmp >> color >> time >> stones;

        if (!cmdstream.fail()) {
            int icolor;

            if (color == "w" || color == "white") {
                icolor = FastBoard::WHITE;
            } else if (color == "b" || color == "black") {
                icolor = FastBoard::BLACK;
            } else {
                // gtp_fail_printf appends "\n\n" itself; a trailing \n in
                // the format string emits an extra blank response line that
                // GTP clients count as a protocol malformation.
                gtp_fail_printf(id, "Color in time adjust not understood.");
                return;
            }

            // Same seconds->centiseconds guard as time_settings: a GUI that
            // reports a huge or negative remaining time must not be able to
            // turn the clock inside out. Negative stone counts are likewise
            // rejected (sibling commands do the same); adjust_time() would
            // otherwise store them verbatim into m_stones_left/m_periods_left.
            int left_centis;
            if (time < 0 || stones < 0 || !seconds_to_centis(time, left_centis)) {
                gtp_fail_printf(id, "syntax not understood");
                return;
            }

            game.adjust_time(icolor, left_centis, stones);

            gtp_printf(id, "");

            if (cfg_allow_pondering) {
                // KGS sends this after our move
                // now start pondering
                // A double pass ends the game, and PG's Move() returns
                // *before* its SearchResume when IsDoublePass()
                // (mcts_engine.cc) -- the play (:956) and genmove (:1044)
                // paths stop pondering on game over for the same reason.
                // Pondering a terminal root just burns a core on a position
                // create_children() will never expand, until the next command.
                if (!game.has_resigned() && game.get_passes() < 2) {
                    search->ponder();
                }
            }
        } else {
            gtp_fail_printf(id, "syntax not understood");
        }
        return;
    } else if (command.find("get_remain_time") == 0) {
        // PhoenixGo mcts_main.cc:185-189: report the remaining clock for a
        // colour, in seconds. Unlike time_left this READS the clock, and the
        // value is live for the side whose clock is currently running.
        std::istringstream cmdstream(command);
        std::string tmp, color;

        cmdstream >> tmp >> color;

        if (cmdstream.fail()) {
            gtp_fail_printf(id, "syntax not understood");
            return;
        }

        int icolor;
        if (color == "w" || color == "white") {
            icolor = FastBoard::WHITE;
        } else if (color == "b" || color == "black") {
            icolor = FastBoard::BLACK;
        } else {
            gtp_fail_printf(id, "Color not understood.");
            return;
        }

        gtp_printf(id, "%f",
                   game.get_timecontrol().live_remaining_time(icolor) / 100.0f);
        return;
    } else if (command.find("auto") == 0) {
        do {
            int move = search->think(game.get_to_move(), UCTSearch::NORMAL);
            game.play_move(move);
            game.display_state();

        } while (game.get_passes() < 2 && !game.has_resigned());

        // Every GTP command must produce exactly one response, or the
        // controller blocks forever waiting for the "=" of a command it sent.
        if (cfg_gtp_mode) {
            gtp_printf(id, "");
        }
        return;
    } else if (command.find("go") == 0 && command.size() < 6) {
        int move = search->think(game.get_to_move());
        game.play_move(move);

        std::string vertex = game.move_to_text(move);
        if (cfg_gtp_mode) {
            // myprintf() here would emit an unprefixed line into the middle of
            // the GTP stream, and the command would never be answered.
            gtp_printf(id, "%s", vertex.c_str());
        } else {
            myprintf("%s\n", vertex.c_str());
        }
        return;
    } else if (command.find("heatmap") == 0) {
        std::istringstream cmdstream(command);
        std::string tmp;
        std::string symmetry;

        cmdstream >> tmp; // eat heatmap
        cmdstream >> symmetry;

        Network::Netresult vec;
        if (cmdstream.fail()) {
            // Default = DIRECT with no symmetric change
            vec = s_network->get_output(&game, Network::Ensemble::DIRECT,
                                        Network::IDENTITY_SYMMETRY, false);
        } else if (symmetry == "all") {
            for (auto s = 0; s < Network::NUM_SYMMETRIES; ++s) {
                vec = s_network->get_output(&game, Network::Ensemble::DIRECT, s,
                                            false);
                Network::show_heatmap(&game, vec, false);
            }
        } else if (symmetry == "average" || symmetry == "avg") {
            vec = s_network->get_output(&game, Network::Ensemble::AVERAGE, -1,
                                        false);
        } else {
            // Any unrecognized token crashes std::stoi (no try/catch in
            // GTP::execute), and a numeric value >= NUM_SYMMETRIES indexes
            // symmetry_nn_idx_table out of bounds in release builds (the
            // assert in get_output is compiled out), so parse manually and
            // range-check instead of calling std::stoi.
            auto sym = 0;
            auto valid = true;
            for (const auto c : symmetry) {
                if (!std::isdigit(static_cast<unsigned char>(c))) {
                    valid = false;
                    break;
                }
                sym = sym * 10 + (c - '0');
                if (sym >= Network::NUM_SYMMETRIES) {
                    valid = false;
                    break;
                }
            }
            if (!valid || symmetry.empty()) {
                gtp_fail_printf(id, "invalid symmetry");
                return;
            }
            vec = s_network->get_output(&game, Network::Ensemble::DIRECT,
                                        sym, false);
        }

        if (symmetry != "all") {
            Network::show_heatmap(&game, vec, false);
        }

        gtp_printf(id, "");
        return;
    } else if (command.find("fixed_handicap") == 0) {
        std::istringstream cmdstream(command);
        std::string tmp;
        int stones;

        cmdstream >> tmp; // eat fixed_handicap
        cmdstream >> stones;

        // set_fixed_handicap returns the number of stones placed, or -1 for
        // an invalid count (see GameState.h). Report only the stones this
        // call put down: get_stone_list() would also echo stones that were
        // already on the board as if they were handicap (GTP leaves
        // fixed_handicap on a non-empty board undefined).
        std::vector<int> placed_vertices;
        if (!cmdstream.fail()
            && game.set_fixed_handicap(stones, &placed_vertices) >= 0) {
            // set_fixed_handicap 经 anchor_game_history 整局重建(换局边界):
            // 与 boardsize/clear_board/loadsgf/undo 同款清训练数据, 否则旧局
            // TimeStep 被下一个 chunk 的新局 winner 误标。
            Training::clear_training();
            std::string stonestring;
            for (const auto vertex : placed_vertices) {
                stonestring += game.board.move_to_text(vertex) + " ";
            }
            // eat final space, if any.
            if (!stonestring.empty()) {
                stonestring.resize(stonestring.size() - 1);
            }
            gtp_printf(id, "%s", stonestring.c_str());
        } else {
            gtp_fail_printf(id, "Not a valid number of handicap stones");
        }
        return;
    } else if (command.find("last_move") == 0) {
        auto last_move = game.get_last_move();
        if (last_move == FastBoard::NO_VERTEX) {
            gtp_fail_printf(id, "no previous move known");
            return;
        }
        auto coordinate = game.move_to_text(last_move);
        auto color = game.get_to_move() == FastBoard::WHITE ? "black" : "white";
        gtp_printf(id, "%s %s", color, coordinate.c_str());
        return;
    } else if (command.find("move_history") == 0) {
        // A GTP no-id command must answer "=" alone — "= " leaves a trailing
        // space before the CRLF, and "=\n" would read as an empty response.
        if (id == -1) {
            gtp_printf_raw("=\n");
        } else {
            gtp_printf_raw("=%d\n", id);
        }
        // Read-only view: get_game_history() returns a reference to the live
        // vector. Reversing/resizing it in place (as this command used to do)
        // corrupts subsequent undo_move()/rewind(), which index
        // m_game_history[m_movenum]. Iterate the states we need instead.
        const auto& game_history = game.get_game_history();
        for (auto i = static_cast<int>(game.get_movenum());
             i >= 1 && size_t(i) < game_history.size(); i--) {
            const auto& state = *game_history[i];
            auto coordinate = game.move_to_text(state.get_last_move());
            auto color =
                state.get_to_move() == FastBoard::WHITE ? "black" : "white";
            gtp_printf_raw("%s %s\n", color, coordinate.c_str());
        }
        gtp_printf_raw("\n");
        return;
    } else if (command.find("clear_cache") == 0) {
        s_network->nncache_clear();
        gtp_printf(id, "");
        return;
    } else if (command.find("place_free_handicap") == 0) {
        std::istringstream cmdstream(command);
        std::string tmp;
        int stones;

        cmdstream >> tmp; // eat place_free_handicap
        cmdstream >> stones;

        // Zero/negative must be rejected, not accepted: place_free_handicap
        // only clamps the upper bound, so `place_free_handicap 0` used to fall
        // through to set_handicap(0) on an anchored empty board and
        // `place_free_handicap -5` stored a NEGATIVE handicap, which then
        // biases final_score() by that many points and skips the handicap
        // branch of the resign threshold - while the command answered "==".
        if (!cmdstream.fail() && stones >= 1) {
            // Report only the stones THIS call put down, exactly like
            // fixed_handicap above: get_stone_list() would also echo stones
            // that were already on the board (place_free_handicap is
            // undefined on a non-empty board, but a controller that issues it
            // anyway must not be told its existing stones are handicap).
            std::vector<int> placed_vertices;
            game.place_free_handicap(stones, *s_network, &placed_vertices);
            // 整局重建(换局边界)同款: 清训练数据, 见 fixed_handicap。
            Training::clear_training();
            std::string stonestring;
            for (const auto vertex : placed_vertices) {
                stonestring += game.board.move_to_text(vertex) + " ";
            }
            // eat final space, if any.
            if (!stonestring.empty()) {
                stonestring.resize(stonestring.size() - 1);
            }
            gtp_printf(id, "%s", stonestring.c_str());
        } else {
            gtp_fail_printf(id, "Not a valid number of handicap stones");
        }

        return;
    } else if (command.find("set_free_handicap") == 0) {
        std::istringstream cmdstream(command);
        std::string tmp;

        cmdstream >> tmp; // eat set_free_handicap

        auto placed_stones = 0;
        do {
            std::string vertex;

            cmdstream >> vertex;

            if (!cmdstream.fail()) {
                // pass/resign are accepted by play_textmove (they are legal
                // GTP moves) but can never be handicap stones: counting them
                // would inflate the handicap (final_score and the handicap
                // resign threshold both use it), and two "pass" arguments
                // would even end the game through the pass counter.
                if (vertex == "pass" || vertex == "resign") {
                    gtp_fail_printf(id, "illegal move");
                    return;
                }
                if (!game.play_textmove("black", vertex)) {
                    // Do not fall through to the success response below:
                    // a GTP command must produce exactly one response.
                    gtp_fail_printf(id, "illegal move");
                    return;
                } else {
                    game.set_handicap(game.get_handicap() + 1);
                    placed_stones++;
                }
            }
        } while (!cmdstream.fail());

        // play_textmove leaves the stones in the game history as ordinary
        // moves: rewind()-based state_to_string then finds an empty anchor
        // board and serializes them as mainline moves, so a printsgf ->
        // loadsgf roundtrip loses m_handicap (area_score's handicap bonus
        // and the resign threshold both read it) and keeps the old game's
        // TimeSteps in Training::m_data. anchor_game_history() collapses
        // them into setup (HA[n]+AB[...] with PL[W]); the 换局边界
        // clear_training mirrors fixed_handicap above. Guarded: a
        // zero-vertex call placed nothing and must not collapse an
        // in-progress game (fixed_handicap/place_free_handicap anchor on
        // their success paths only).
        if (placed_stones > 0) {
            game.anchor_game_history();
            Training::clear_training();
        }

        std::string stonestring = game.board.get_stone_list();
        gtp_printf(id, "%s", stonestring.c_str());

        return;
    } else if (command.find("loadsgf") == 0) {
        std::istringstream cmdstream(command);
        std::string tmp, filename;
        int movenum;

        cmdstream >> tmp; // eat loadsgf
        cmdstream >> filename;

        if (!cmdstream.fail()) {
            cmdstream >> movenum;

            if (cmdstream.fail()) {
                // Whole game: the old 999 default silently truncated games
                // longer than 999 moves (same defect as dump_supervised,
                // which now passes INT_MAX). follow_mainline_state exits on
                // the mainline end long before the count matters.
                movenum = std::numeric_limits<int>::max();
            }
            // follow_mainline_state(N) plays exactly N moves, so the GTP
            // argument is a plain move count. It used to be passed as
            // `movenum - 1`, which made "loadsgf f 5" replay four moves.
            // Clamp instead of relying on the subtraction: INT_MIN - 1 is
            // signed-overflow UB, and negative and 0 both mean "no moves".
            if (movenum < 0) {
                movenum = 0;
            }
        } else {
            gtp_fail_printf(id, "Missing filename.");
            return;
        }

        auto sgftree = std::make_unique<SGFTree>();

        try {
            sgftree->load_from_file(filename);
            game = sgftree->follow_mainline_state(movenum);
            // The old game's recorded positions do not belong to the new one,
            // and dump_training labels EVERY step in m_data with a single
            // winner color -- leaving them in would silently mislabel the
            // previous game's positions as part of this one. boardsize and
            // clear_board already clear here; loadsgf replaces the game just
            // as thoroughly (deliberate divergence from upstream LZ, which
            // keeps the stale steps).
            Training::clear_training();
            gtp_printf(id, "");
        } catch (const std::exception&) {
            gtp_fail_printf(id, "cannot load file");
        }
        return;
    } else if (command.find("kgs-chat") == 0) {
        // kgs-chat (game|private) Name Message
        std::istringstream cmdstream(command);
        std::string tmp;

        cmdstream >> tmp; // eat kgs-chat
        cmdstream >> tmp; // eat game|private
        cmdstream >> tmp; // eat player name
        do {
            cmdstream >> tmp; // eat message
        } while (!cmdstream.fail());

        gtp_fail_printf(id, "I'm a go bot, not a chat bot.");
        return;
    } else if (command.find("kgs-game_over") == 0) {
        // Do nothing. Particularly, don't ponder.
        gtp_printf(id, "");
        return;
    } else if (command.find("kgs-time_settings") == 0) {
        // none, absolute, byoyomi, or canadian
        std::istringstream cmdstream(command);
        std::string tmp;
        std::string tc_type;
        // Initialize before parsing: a partial parse (e.g. "canadian 600")
        // would otherwise feed uninitialized values into set_timecontrol
        // before the syntax check below rejects the command.
        int maintime = 0, byotime = 0, byostones = 0, byoperiods = 0;

        cmdstream >> tmp >> tc_type;

        if (tc_type.find("none") != std::string::npos) {
            // 30 mins
            game.set_timecontrol(30 * 60 * 100, 0, 0, 0);
        } else if (tc_type.find("absolute") != std::string::npos) {
            cmdstream >> maintime;
            int main_centis;
            if (cmdstream.fail() || maintime < 0
                || !seconds_to_centis(maintime, main_centis)) {
                gtp_fail_printf(id, "syntax not understood");
                return;
            }
            game.set_timecontrol(main_centis, 0, 0, 0);
        } else if (tc_type.find("canadian") != std::string::npos) {
            cmdstream >> maintime >> byotime >> byostones;
            int main_centis, byo_centis;
            if (cmdstream.fail() || maintime < 0 || byotime < 0
                || byostones < 0
                || !seconds_to_centis(maintime, main_centis)
                || !seconds_to_centis(byotime, byo_centis)) {
                gtp_fail_printf(id, "syntax not understood");
                return;
            }
            // convert to centiseconds and set
            game.set_timecontrol(main_centis, byo_centis, byostones, 0);
        } else if (tc_type.find("byoyomi") != std::string::npos) {
            // KGS style Fischer clock
            cmdstream >> maintime >> byotime >> byoperiods;
            int main_centis, byo_centis;
            if (cmdstream.fail() || maintime < 0 || byotime < 0
                || byoperiods < 0
                || !seconds_to_centis(maintime, main_centis)
                || !seconds_to_centis(byotime, byo_centis)) {
                gtp_fail_printf(id, "syntax not understood");
                return;
            }
            game.set_timecontrol(main_centis, byo_centis, 0, byoperiods);
        } else {
            gtp_fail_printf(id, "syntax not understood");
            return;
        }

        gtp_printf(id, "");
        return;
    } else if (command.find("netbench") == 0) {
        std::istringstream cmdstream(command);
        std::string tmp;
        int iterations;

        cmdstream >> tmp; // eat netbench
        cmdstream >> iterations;

        // Reject 0 and negatives: with 0 iterations every worker skips its
        // loop, `elapsed` can be 0.0, and Network::benchmark then computes
        // int(0 / 0.0) -> NaN -> an undefined int conversion for the n/s line.
        if (!cmdstream.fail() && iterations > 0) {
            s_network->benchmark(&game, iterations);
        } else {
            s_network->benchmark(&game);
        }
        gtp_printf(id, "");
        return;

    } else if (command.find("printsgf") == 0) {
        std::istringstream cmdstream(command);
        std::string tmp, filename;

        cmdstream >> tmp; // eat printsgf
        cmdstream >> filename;

        auto sgf_text = SGFTree::state_to_string(game, 0);
        if (cmdstream.fail()) {
            // GTP says consecutive newlines terminate the output,
            // so we must filter those. Only for the stdout path: a file
            // may legally contain blank lines (e.g. inside C[...] comments),
            // and mangling them corrupts the SGF.
            // A single replace_all pass is non-overlapping and left-to-right,
            // so a run of >=3 newlines keeps a blank line (n -> n - floor(n/2),
            // which is still >= 2 for n >= 3) and the frame still breaks.
            // C[] carries the verbatim argv echo (and PB/PW the weights file
            // name), so such runs are reachable via `-o`-style arguments.
            // Loop instead: every pass strictly shortens the text while a
            // "\n\n" pair exists, so this terminates; text whose runs are all
            // <= 2 (every legal input) needs exactly one pass and is unchanged.
            while (sgf_text.find("\n\n") != std::string::npos) {
                boost::replace_all(sgf_text, "\n\n", "\n");
            }
            // The SGF text can end with a newline (a multiple-of-10 move
            // count appends one after the last move). gtp_fprintf already
            // terminates the frame with "\n\n", so trim the tail or the
            // frame gains an extra blank line (same class as showboard /
            // get_debug_info).
            while (!sgf_text.empty() && sgf_text.back() == '\n') {
                sgf_text.pop_back();
            }
            gtp_printf(id, "%s", sgf_text.c_str());
        } else {
            std::ofstream out(filename);
            // operator<< on a failed stream does not throw by default, so
            // without this an unwritable path still answered "=" and the
            // caller found no file. dump_training/dump_debug/dump_supervised
            // and chop_all all check; this was the one that didn't.
            if (!out) {
                gtp_fail_printf(id, "cannot write to file");
                return;
            }
            out << sgf_text;
            out.close();
            if (!out) {
                gtp_fail_printf(id, "write failed");
                return;
            }
            gtp_printf(id, "");
        }

        return;
    } else if (command.find("load_training") == 0) {
        std::istringstream cmdstream(command);
        std::string tmp, filename;

        // tmp will eat "load_training"
        cmdstream >> tmp >> filename;

        // Validate the syntax BEFORE executing: with a missing filename the
        // old order opened "" (a silent no-op that still answered "="), so the
        // controller believed data had been loaded.
        if (cmdstream.fail()) {
            gtp_fail_printf(id, "syntax not understood");
            return;
        }

        // Same reasoning as save_training below: Training::load_training(
        // std::ifstream&) reports an unreadable/truncated file on stderr but
        // cannot tell the caller, so opening the stream here turns "file
        // does not exist / not readable" into a GTP failure instead of a
        // silent "=" with zero data loaded. A file that opens but is
        // truncated still answers "=" with the stderr diagnostic, as before.
        auto in = std::ifstream{filename, std::ifstream::in};
        if (!in.is_open()) {
            gtp_fail_printf(id, "cannot open file");
            return;
        }
        // NOTE (registered R37): load_training() APPENDS to m_data -- it never
        // clears it, unlike every other command that changes the recorded
        // game (boardsize/clear_board/undo/loadsgf/fixed_handicap/
        // place_free_handicap/set_free_handicap all call clear_training()).
        // That asymmetry is upstream LZ behaviour and is what makes
        // save_training -> load_training a round-trip, but it means a
        // controller that loads without clearing first gets the old steps
        // concatenated with the loaded ones. Deliberate; do not "fix" it.
        Training::load_training(in);

        gtp_printf(id, "");
        return;
    } else if (command.find("save_training") == 0) {
        std::istringstream cmdstream(command);
        std::string tmp, filename;

        // tmp will eat "save_training"
        cmdstream >> tmp >> filename;

        if (cmdstream.fail()) {
            gtp_fail_printf(id, "syntax not understood");
            return;
        }

        // Open the stream HERE instead of calling the string overload: a
        // path that cannot be opened (missing directory, read-only
        // filesystem) must be reported, not answered with "=". The string
        // overload opens the stream internally and Training::
        // save_training(std::ofstream&) writes to a failed stream without
        // any diagnostic, so the controller believed data had been saved
        // while no file ever appeared. The post-write check catches a full
        // disk / IO error mid-write, exactly like printsgf above.
        {
            auto out = std::ofstream{filename, std::ofstream::out};
            if (!out) {
                gtp_fail_printf(id, "cannot write to file");
                return;
            }
            Training::save_training(out);
            out.close();
            if (!out) {
                gtp_fail_printf(id, "write failed");
                return;
            }
        }

        gtp_printf(id, "");
        return;
    } else if (command.find("dump_training") == 0) {
        std::istringstream cmdstream(command);
        std::string tmp, winner_color, filename;
        int who_won;

        // tmp will eat "dump_training"
        cmdstream >> tmp >> winner_color >> filename;

        if (winner_color == "w" || winner_color == "white") {
            who_won = FullBoard::WHITE;
        } else if (winner_color == "b" || winner_color == "black") {
            who_won = FullBoard::BLACK;
        } else {
            gtp_fail_printf(id, "syntax not understood");
            return;
        }

        // A bad path (unwritable file, disk full) must answer "?" like any
        // other failed command, not escape and kill the engine. Check the
        // syntax (a missing filename above all) before touching the chunker.
        if (cmdstream.fail()) {
            gtp_fail_printf(id, "syntax not understood");
            return;
        }

        try {
            Training::dump_training(who_won, filename);
        } catch (const std::exception&) {
            gtp_fail_printf(id, "cannot write file");
            return;
        }

        gtp_printf(id, "");
        return;
    } else if (command.find("dump_debug") == 0) {
        std::istringstream cmdstream(command);
        std::string tmp, filename;

        // tmp will eat "dump_debug"
        cmdstream >> tmp >> filename;

        if (cmdstream.fail()) {
            gtp_fail_printf(id, "syntax not understood");
            return;
        }

        try {
            Training::dump_debug(filename);
        } catch (const std::exception&) {
            gtp_fail_printf(id, "cannot write file");
            return;
        }

        gtp_printf(id, "");
        return;
    } else if (command.find("dump_supervised") == 0) {
        std::istringstream cmdstream(command);
        std::string tmp, sgfname, outname;

        // tmp will eat dump_supervised
        cmdstream >> tmp >> sgfname >> outname;

        if (cmdstream.fail()) {
            gtp_fail_printf(id, "syntax not understood");
            return;
        }

        try {
            Training::dump_supervised(sgfname, outname);
        } catch (const std::exception&) {
            gtp_fail_printf(id, "cannot write file");
            return;
        }

        gtp_printf(id, "");
        return;
    } else if (command.find("lz-memory_report") == 0) {
        auto base_memory = get_base_memory();
        auto tree_size = add_overhead(UCTNodePointer::get_tree_size());
        auto cache_size = add_overhead(s_network->get_estimated_cache_size());

        auto total = base_memory + tree_size + cache_size;
        // No trailing "\n" on the last line: gtp_fprintf terminates the
        // frame with "\n\n" (see get_debug_info below).
        gtp_printf(id,
                   "Estimated total memory consumption: %zu MiB.\n"
                   "Network with overhead: %zu MiB / Search tree: %zu MiB / Network cache: %zu",
                   total / MiB, base_memory / MiB, tree_size / MiB,
                   cache_size / MiB);
        return;
    } else if (command.find("lz-setoption") == 0) {
        return execute_setoption(*search.get(), id, command);
    } else if (command.find("gomill-explain_last_move") == 0) {
        // No trailing "\n" in the format: gtp_fprintf already terminates the
        // frame with "\n\n", and an extra one is a protocol malformation for
        // strict controllers (same fix as get_debug_info below).
        gtp_printf(id, "%s", search->explain_last_think().c_str());
        return;
    } else if (command.find("get_debug_info") == 0) {
        // PhoenixGo mcts_main.cc:247-252 -> MCTSDebugger::GetDebugStr():
        // the root statistics of the search that just finished. No trailing
        // "\n" in the format: gtp_fprintf already terminates the frame with
        // "\n\n", and an extra one is a protocol malformation for strict
        // controllers (PG's own frame is exactly "=id info\n\n").
        gtp_printf(id, "%s", search->get_debug_info().c_str());
        return;
    } else if (command.find("get_last_move_debug_info") == 0) {
        // PhoenixGo mcts_main.cc:247-252 -> GetLastMoveDebugStr(): the same
        // string cached at the end of the last think(), so it still answers
        // correctly after the move has been played and the tree advanced.
        gtp_printf(id, "%s", search->get_last_move_debug_info().c_str());
        return;
    }
    gtp_fail_printf(id, "unknown command");
    return;
}

std::pair<std::string, std::string> GTP::parse_option(std::istringstream& is) {
    std::string token, name, value;

    // Read option name (can contain spaces)
    while (is >> token && token != "value")
        name += std::string(" ", name.empty() ? 0 : 1) + token;

    // Read option value (can contain spaces)
    while (is >> token)
        value += std::string(" ", value.empty() ? 0 : 1) + token;

    return std::make_pair(name, value);
}

void GTP::print_last_move_debug_info(const UCTSearch& search) {
    // Empty before the first completed think() (e.g. a `play` on a fresh
    // board): nothing has been searched yet, so stay silent rather than print
    // a line of zeroes.
    const auto info = search.get_last_move_debug_info();
    if (!info.empty()) {
        std::fprintf(stderr, "%s\n", info.c_str());
    }
}

size_t GTP::get_base_memory() {
    // At the moment of writing the memory consumption is
    // roughly network size + 85 for one GPU and + 160 for two GPUs.
#ifdef USE_OPENCL
    auto gpus = std::max(cfg_gpus.size(), size_t{1});
    return s_network->get_estimated_size() + 85 * MiB * gpus;
#else
    return s_network->get_estimated_size();
#endif
}

std::pair<bool, std::string> GTP::set_max_memory(
    size_t max_memory, const int cache_size_ratio_percent) {
    if (max_memory == 0) {
        max_memory = UCTSearch::DEFAULT_MAX_MEMORY;
    }

    // Calculate amount of memory available for the search tree +
    // NNCache by estimating a constant memory overhead first.
    auto base_memory = get_base_memory();

    if (max_memory < base_memory) {
        return std::make_pair(false, "Not enough memory for network. "
                                         + std::to_string(base_memory / MiB)
                                         + " MiB required.");
    }

    auto max_memory_for_search = max_memory - base_memory;

    assert(cache_size_ratio_percent >= 1);
    assert(cache_size_ratio_percent <= 99);
    auto max_cache_size =
        max_memory_for_search * cache_size_ratio_percent / 100;

    auto max_cache_count =
        (int)(remove_overhead(max_cache_size) / NNCache::ENTRY_SIZE);

    // Verify if the setting would not result in too little cache.
    if (max_cache_count < NNCache::MIN_CACHE_COUNT) {
        return std::make_pair(false, "Not enough memory for cache.");
    }
    auto max_tree_size = max_memory_for_search - max_cache_size;

    if (max_tree_size < UCTSearch::MIN_TREE_SPACE) {
        return std::make_pair(false, "Not enough memory for search tree.");
    }

    // Only if settings are ok we store the values in config.
    cfg_max_memory = max_memory;
    cfg_max_cache_ratio_percent = cache_size_ratio_percent;
    // Set max_tree_size.
    cfg_max_tree_size = remove_overhead(max_tree_size);
    // Resize cache.
    s_network->nncache_resize(max_cache_count);

    return std::make_pair(
        true, "Setting max tree size to " + std::to_string(max_tree_size / MiB)
                  + " MiB and cache size to "
                  + std::to_string(max_cache_size / MiB) + " MiB.");
}

void GTP::execute_setoption(UCTSearch& search, const int id,
                            const std::string& command) {
    std::istringstream cmdstream(command);
    std::string tmp, name_token;

    // Consume lz_setoption, name.
    cmdstream >> tmp >> name_token;

    // Print available options if called without an argument.
    if (cmdstream.fail()) {
        std::string options_out_tmp("");
        for (int i = 0; s_options[i].size() > 0; i++) {
            options_out_tmp = options_out_tmp + "\n" + s_options[i];
        }
        gtp_printf(id, "%s", options_out_tmp.c_str());
        return;
    }

    if (name_token.find("name") != 0) {
        gtp_fail_printf(id, "incorrect syntax for lz-setoption");
        return;
    }

    std::string name, value;
    std::tie(name, value) = parse_option(cmdstream);

    if (name == "maximum memory use (mib)") {
        std::istringstream valuestream(value);
        int max_memory_in_mib;
        valuestream >> max_memory_in_mib;
        if (!valuestream.fail()) {
            // 0 = "auto": set_max_memory() maps 0 to
            // UCTSearch::DEFAULT_MAX_MEMORY, the same budget the engine starts
            // with. Only a real value has to clear the 128 MiB floor, so the
            // option listing and this handler have to agree on 0 being legal.
            if (max_memory_in_mib != 0
                && (max_memory_in_mib < 128 || max_memory_in_mib > 131072)) {
                gtp_fail_printf(id, "incorrect value");
                return;
            }
            bool result;
            std::string reason;
            std::tie(result, reason) = set_max_memory(
                max_memory_in_mib * MiB, cfg_max_cache_ratio_percent);
            if (result) {
                gtp_printf(id, "%s", reason.c_str());
            } else {
                gtp_fail_printf(id, "%s", reason.c_str());
            }
            return;
        } else {
            gtp_fail_printf(id, "incorrect value");
            return;
        }
    } else if (name == "percentage of memory for cache") {
        std::istringstream valuestream(value);
        int cache_size_ratio_percent;
        valuestream >> cache_size_ratio_percent;
        // Same extraction-success discipline as every other numeric handler
        // here: a failed extraction (empty value, non-numeric garbage) leaves
        // this local uninitialized -- reading it is UB, and stack garbage
        // that happens to land in [1,99] would silently re-quote the cache.
        if (valuestream.fail()
            || cache_size_ratio_percent < 1
            || cache_size_ratio_percent > 99) {
            gtp_fail_printf(id, "incorrect value");
            return;
        }
        bool result;
        std::string reason;
        std::tie(result, reason) =
            set_max_memory(cfg_max_memory, cache_size_ratio_percent);
        if (result) {
            gtp_printf(id, "%s", reason.c_str());
        } else {
            gtp_fail_printf(id, "%s", reason.c_str());
        }
        return;
    } else if (name == "visits") {
        std::istringstream valuestream(value);
        int visits;
        valuestream >> visits;
        // Reject negatives: set_visit_limit() would store them verbatim and
        // stop_thinking()'s `root->get_visits() >= m_maxvisits` is then true on
        // the very first poll (0 >= -1), i.e. the engine answers with an
        // all-but-unsearched move. 0 keeps its documented "no limit" meaning.
        // The upper bound honours the range declared in s_options.
        if (valuestream.fail() || visits < 0 || visits > 1000000000) {
            gtp_fail_printf(id, "incorrect value");
            return;
        }
        cfg_max_visits = visits;

        // 0 may be specified to mean "no limit"
        if (cfg_max_visits == 0) {
            cfg_max_visits = UCTSearch::UNLIMITED_PLAYOUTS;
        }
        // Note that if the visits are changed but no
        // explicit command to set memory usage is given,
        // we will stick with the initial guess we made on startup.
        search.set_visit_limit(cfg_max_visits);

        gtp_printf(id, "");
    } else if (name == "playouts") {
        std::istringstream valuestream(value);
        int playouts;
        valuestream >> playouts;
        // Same reasoning as "visits" above: a negative limit stops the search
        // on the first poll and produces an essentially unsearched move.
        // The upper bound honours the range declared in s_options.
        if (valuestream.fail() || playouts < 0 || playouts > 1000000000) {
            gtp_fail_printf(id, "incorrect value");
            return;
        }
        // Resolve and validate into a local FIRST. Assigning cfg_max_playouts
        // before the pondering rejection below left the global mutated by a
        // command that answered "?", so the next clear_board (which rebuilds
        // UCTSearch and re-reads cfg_max_playouts) silently applied a limit
        // the GUI had been told was refused.
        const int newlimit
            = playouts == 0 ? UCTSearch::UNLIMITED_PLAYOUTS : playouts;
        if (newlimit != UCTSearch::UNLIMITED_PLAYOUTS && cfg_allow_pondering) {
            // Limiting playouts while pondering is still enabled
            // makes no sense.
            gtp_fail_printf(id, "incorrect value");
            return;
        }
        cfg_max_playouts = newlimit;

        // Note that if the playouts are changed but no
        // explicit command to set memory usage is given,
        // we will stick with the initial guess we made on startup.
        search.set_playout_limit(cfg_max_playouts);

        gtp_printf(id, "");
    } else if (name == "lagbuffer") {
        std::istringstream valuestream(value);
        int lagbuffer;
        valuestream >> lagbuffer;
        // Honour the range declared in s_options: this value is now subtracted
        // from the PhoenixGo per-move budget too, so an out-of-range value
        // changes how long every move thinks instead of being ignored.
        if (valuestream.fail() || lagbuffer < 0 || lagbuffer > 3000) {
            gtp_fail_printf(id, "incorrect value");
            return;
        }
        cfg_lagbuffer_cs = lagbuffer;
        gtp_printf(id, "");
    } else if (name == "pondering") {
        std::istringstream valuestream(value);
        std::string toggle;
        valuestream >> toggle;
        if (toggle == "true") {
            if (cfg_max_playouts != UCTSearch::UNLIMITED_PLAYOUTS) {
                gtp_fail_printf(id, "incorrect value");
                return;
            }
            cfg_allow_pondering = true;
        } else if (toggle == "false") {
            cfg_allow_pondering = false;
        } else {
            gtp_fail_printf(id, "incorrect value");
            return;
        }
        gtp_printf(id, "");
    } else if (name == "resign percentage") {
        std::istringstream valuestream(value);
        int resignpct;
        valuestream >> resignpct;
        // Validate like every other option: a failed parse would silently
        // assign 0 (= never resign) since C++11 zero-initializes on failure.
        if (!valuestream.fail() && resignpct >= -1 && resignpct <= 30) {
            cfg_resignpct = resignpct;
            gtp_printf(id, "");
        } else {
            gtp_fail_printf(id, "incorrect value");
        }
    } else if (name == "pg time control") {
        std::istringstream valuestream(value);
        std::string toggle;
        valuestream >> toggle;
        if (toggle == "true") {
            cfg_time_control_enable = true;
            gtp_printf(id, "");
        } else if (toggle == "false") {
            cfg_time_control_enable = false;
            gtp_printf(id, "");
        } else {
            gtp_fail_printf(id, "incorrect value");
        }
    } else if (name == "pg time control c denom") {
        std::istringstream valuestream(value);
        int v;
        valuestream >> v;
        // Upper bounds honour the ranges declared in s_options.
        if (!valuestream.fail() && v >= 1 && v <= 1000) {
            cfg_time_control_c_denom = v;
            gtp_printf(id, "");
        } else {
            gtp_fail_printf(id, "incorrect value");
        }
    } else if (name == "pg time control c maxply") {
        std::istringstream valuestream(value);
        int v;
        valuestream >> v;
        // Upper bound honours the range declared in s_options.
        if (!valuestream.fail() && v >= 0 && v <= 1000) {
            cfg_time_control_c_maxply = v;
            gtp_printf(id, "");
        } else {
            gtp_fail_printf(id, "incorrect value");
        }
    } else if (name == "pg time control reserved time") {
        std::istringstream valuestream(value);
        int v;
        valuestream >> v;
        // Upper bound honours the range declared in s_options (centiseconds).
        if (!valuestream.fail() && v >= 0 && v <= 60000) {
            cfg_time_control_reserved_time = v / 100.0f;
            gtp_printf(id, "");
        } else {
            gtp_fail_printf(id, "incorrect value");
        }
    } else if (name == "pg time control min time") {
        std::istringstream valuestream(value);
        float v;
        valuestream >> v;
        // Upper bound honours the range declared in s_options (centiseconds).
        if (!valuestream.fail() && v >= 0 && v <= 60000) {
            cfg_time_control_min_time = v / 100.0f;
            gtp_printf(id, "");
        } else {
            gtp_fail_printf(id, "incorrect value");
        }
    } else if (name == "pg time control byo yomi after") {
        std::istringstream valuestream(value);
        int v;
        valuestream >> v;
        // Upper bound honours the range declared in s_options.
        if (!valuestream.fail() && v >= 0 && v <= 1000) {
            cfg_time_control_byo_after = v;
            gtp_printf(id, "");
        } else {
            gtp_fail_printf(id, "incorrect value");
        }
    } else if (name == "pg timeout ms per step") {
        std::istringstream valuestream(value);
        int v;
        valuestream >> v;
        // Upper bound honours the range declared in s_options.
        if (!valuestream.fail() && v >= 0 && v <= 3600000) {
            cfg_timeout_ms_per_step = v;
            gtp_printf(id, "");
        } else {
            gtp_fail_printf(id, "incorrect value");
        }
    } else if (name == "fpu parent weight") {
        std::istringstream valuestream(value);
        int v;
        valuestream >> v;
        if (!valuestream.fail() && v >= 0 && v <= 100) {
            cfg_fpu_parent_weight = v / 100.0f;
            gtp_printf(id, "");
        } else {
            gtp_fail_printf(id, "incorrect value");
        }
    } else if (name == "root policy temp") {
        std::istringstream valuestream(value);
        int v;
        valuestream >> v;
        if (!valuestream.fail() && v >= 1 && v <= 400) {
            cfg_root_policy_temp = v / 100.0f;
            gtp_printf(id, "");
        } else {
            gtp_fail_printf(id, "incorrect value");
        }
    } else if (name == "playout cap") {
        std::istringstream valuestream(value);
        int v;
        valuestream >> v;
        if (!valuestream.fail() && v >= 0 && v <= 100) {
            cfg_playout_cap = v / 100.0f;
            gtp_printf(id, "");
        } else {
            gtp_fail_printf(id, "incorrect value");
        }
    } else if (name == "chosen move temp") {
        std::istringstream valuestream(value);
        int v;
        valuestream >> v;
        if (!valuestream.fail() && v >= 0 && v <= 400) {
            cfg_chosen_move_temp_enable = v > 0;
            cfg_chosen_move_temp_early = v / 100.0f;
            gtp_printf(id, "");
        } else {
            gtp_fail_printf(id, "incorrect value");
        }
    } else if (name == "chosen move temp late") {
        std::istringstream valuestream(value);
        int v;
        valuestream >> v;
        if (!valuestream.fail() && v >= 0 && v <= 400) {
            // Same trap as the CLI: the halflife schedule in get_best_move()
            // is gated on cfg_chosen_move_temp_enable, so setting the late
            // temperature alone would otherwise be a silent no-op -- arm it.
            // But v == 0 is the value s_options advertises as the DEFAULT
            // (:582), and a controller that writes back advertised defaults
            // must not silently switch play mode to temperature sampling:
            // early stays at its 1.0 default, so move 0 is sampled at T=1.0
            // -- exactly the random-looking moves GTP.cpp:465-478 warns
            // about. Only a nonzero floor is unambiguously deliberate. When
            // the schedule is ALREADY armed, late 0 just means "no floor" and
            // must not disarm it, hence the guard instead of an assignment.
            if (v > 0) {
                cfg_chosen_move_temp_enable = true;
            }
            cfg_chosen_move_temp = v / 100.0f;
            gtp_printf(id, "");
        } else {
            gtp_fail_printf(id, "incorrect value");
        }
    } else if (name == "chosen move temp halflife") {
        std::istringstream valuestream(value);
        int v;
        valuestream >> v;
        // Bounds honours the range declared in s_options (default 19).
        if (!valuestream.fail() && v >= 1 && v <= 1000) {
            cfg_chosen_move_temp_halflife = static_cast<float>(v);
            // 19 is the advertised default (:583): a default write-back must
            // not arm the schedule (same play-mode pollution as the late
            // option above). Any other value is deliberate and arms it, which
            // keeps an explicitly-set halflife from being the silent no-op
            // that round 13 fixed on this path.
            if (v != 19) {
                cfg_chosen_move_temp_enable = true;
            }
            gtp_printf(id, "");
        } else {
            gtp_fail_printf(id, "incorrect value");
        }
    } else if (name == "pst k") {
        std::istringstream valuestream(value);
        int v;
        valuestream >> v;
        if (!valuestream.fail() && v >= 0 && v <= 362) {
            cfg_pst_k = v;
            gtp_printf(id, "");
        } else {
            gtp_fail_printf(id, "incorrect value");
        }
    } else {
        gtp_fail_printf(id, "Unknown option");
    }
    return;
}
