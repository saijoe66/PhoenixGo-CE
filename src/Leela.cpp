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
#include <boost/filesystem.hpp>
#include <boost/format.hpp>
#include <boost/program_options.hpp>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "GTP.h"
#include "GameState.h"
#include "NNCache.h"
#include "Network.h"
#include "Random.h"
#include "ThreadPool.h"
#include "Utils.h"
#include "Zobrist.h"

using namespace Utils;

static void license_blurb() {
    printf(
        "Leela Zero %s  Copyright (C) 2017-2019  Gian-Carlo Pascutto and contributors\n"
        "This program comes with ABSOLUTELY NO WARRANTY.\n"
        "This is free software, and you are welcome to redistribute it\n"
        "under certain conditions; see the COPYING file for details.\n\n",
        PROGRAM_VERSION);
}

static void calculate_thread_count_cpu(
    boost::program_options::variables_map& vm) {
    // If we are CPU-based, there is no point using more than the number of CPUs.
    auto cfg_max_threads = std::min(SMP::get_num_cpus(), size_t{MAX_CPUS});

    if (vm["threads"].as<unsigned int>() > 0) {
        auto num_threads = vm["threads"].as<unsigned int>();
        if (num_threads > cfg_max_threads) {
            // cfg_max_threads is size_t: %d would be a format mismatch on
            // 64-bit platforms (same class as the other %d->%zu fixes).
            myprintf("Clamping threads to maximum = %zu\n", cfg_max_threads);
            num_threads = cfg_max_threads;
        }
        cfg_num_threads = num_threads;
    } else {
        cfg_num_threads = cfg_max_threads;
    }
}

#ifdef USE_OPENCL
static void calculate_thread_count_gpu(
    boost::program_options::variables_map& vm) {
    auto cfg_max_threads = size_t{MAX_CPUS};

    // Upstream LZ reference only -- this fork does NOT use the batch-derived
    // model described below; see the fork note inside the body ("this
    // backend does NOT implement batched evaluation"). Actual model: batch
    // is always 1 (or the explicit --batchsize value, which is ignored by
    // this backend) and the thread count is GPU_NO_BATCH_THREADS * gpu_count
    // unless --threads overrides it (P46-B F1: the three upstream rules
    // below contradict the implementation on every point).
    //
    // Default thread count : GPU case (UPSTREAM, not implemented here)
    // 1) if no args are given, use batch size of 5 and thread count of (batch size) * (number of gpus) * 2
    // 2) if number of threads are given, use batch size of (thread count) / (number of gpus) / 2
    // 3) if number of batches are given, use thread count of (batch size) * (number of gpus) * 2
    auto gpu_count = cfg_gpus.size();
    if (gpu_count == 0) {
        // size of zero if autodetect GPU : default to 1
        gpu_count = 1;
    }

    // This fork's OpenCL backend does NOT implement batched evaluation
    // (OpenCLScheduler::supports_batching() == false, max_batch_size() == 1):
    // every forward() is a single-position pass that is fully serialized on
    // the one command queue by OpenCL::m_mutex (blocking upload + blocking
    // readback included). Leela Zero's batch-derived thread counts are
    // therefore actively harmful here — they spawn ~2*batch threads that all
    // contend on that single mutex while adding zero throughput, and they
    // mislead the user into thinking --threads scales GPU performance.
    // Use the per-thread single-forward model instead: a couple of threads
    // suffice to overlap host-side work (gather_features, head BN/dense,
    // softmax, tree bookkeeping) with the GPU pass.
    constexpr unsigned int GPU_NO_BATCH_THREADS = 2;

    if (vm["threads"].as<unsigned int>() > 0) {
        auto num_threads = vm["threads"].as<unsigned int>();
        if (num_threads > cfg_max_threads) {
            // cfg_max_threads is size_t (see calculate_thread_count_cpu).
            myprintf("Clamping threads to maximum = %zu\n", cfg_max_threads);
            num_threads = cfg_max_threads;
        }
        cfg_num_threads = num_threads;

        if (vm["batchsize"].as<unsigned int>() > 0) {
            cfg_batch_size = vm["batchsize"].as<unsigned int>();
        } else {
            // The batch size only feeds the (unreachable) batched eval path;
            // report 1 rather than deriving a batch that is never used.
            cfg_batch_size = 1;
        }
    } else {
        if (vm["batchsize"].as<unsigned int>() > 0) {
            cfg_batch_size = vm["batchsize"].as<unsigned int>();
        } else {
            cfg_batch_size = 1;
        }

        cfg_num_threads =
            std::min(cfg_max_threads, GPU_NO_BATCH_THREADS * gpu_count);
    }

    if (cfg_num_threads < cfg_batch_size) {
        // Not fatal. This backend does not batch: OpenCLScheduler::
        // supports_batching() is false, so the only consumer of cfg_batch_size
        // — Network::m_eval_batch_size, set under
        // `if (m_forward->supports_batching())` — is never computed. Exiting
        // here used to make `leelaz -w net --batchsize 4` die before GTP even
        // started, because the no-batch thread default (GPU_NO_BATCH_THREADS
        // * gpus = 2) is smaller than any real batch size. Keep going and let
        // the batch size stay purely informational.
        myprintf("Note: batch size %u is unused by this backend, which "
                 "evaluates one position at a time.\n",
                 cfg_batch_size);
    }
}
#endif

static void parse_commandline(const int argc, const char* const argv[]) {
    namespace po = boost::program_options;
    // Declare the supported options.
    po::options_description gen_desc("Generic options");
    gen_desc.add_options()
        ("help,h", "Show commandline options.")
        ("gtp,g", "Enable GTP mode.")
        ("threads,t", po::value<unsigned int>()->default_value(0),
                      "Number of threads to use. Select 0 to let leela-zero pick a reasonable default.")
        ("playouts,p", po::value<int>(),
                       "Weaken engine by limiting the number of playouts. "
                       "Requires --noponder.")
        ("visits,v", po::value<int>(),
                     "Weaken engine by limiting the number of visits.")
        ("lagbuffer,b", po::value<int>()->default_value(cfg_lagbuffer_cs),
                        "Safety margin for time usage in centiseconds.")
        ("resignpct,r", po::value<int>()->default_value(cfg_resignpct),
                        "Resign when winrate is less than x%.\n"
                        "-1 uses 10% but scales for handicap.")
        ("weights,w", po::value<std::string>()->default_value(cfg_weightsfile),
                      "File with network weights.")
        ("logfile,l", po::value<std::string>(),
                      "File to log input/output to.")
        ("quiet,q", "Disable all diagnostic output.")
        ("timemanage", po::value<std::string>()->default_value("auto"),
                       "[auto|on|off|fast|no_pruning] Enable time management features.\n"
                       "auto = no_pruning when using -n, otherwise on.\n"
                       "on = Cut off search when the best move can't change"
                       ", but use full time if moving faster doesn't save time.\n"
                       "fast = Same as on but always plays faster.\n"
                       "no_pruning = For self play training use.\n")
        ("noponder", "Disable thinking on opponent's time.")
        ("benchmark", "Test network and exit. Default args:\n-v3200 --noponder "
                      "-m0 -t1 -s1.")
#ifndef USE_CPU_ONLY
        ("cpu-only", "Use CPU-only implementation and do not use OpenCL device(s).")
#endif
        ;
#ifdef USE_OPENCL
    po::options_description gpu_desc("OpenCL device options");
    gpu_desc.add_options()
        ("gpu", po::value<std::vector<int>>(),
                "ID of the OpenCL device(s) to use (disables autodetection).")
        ("full-tuner", "No OpenCL tuner in this build; accepted for "
                       "compatibility and exits with an error.")
        ("tune-only", "No OpenCL tuner in this build; accepted for "
                      "compatibility and exits with an error.")
        ("batchsize", po::value<unsigned int>()->default_value(0),
                      "Max batch size.  Select 0 to let leela-zero pick a reasonable default.")
#ifdef USE_HALF
        ("precision", po::value<std::string>(),
                      "Floating-point precision (single/half/auto).\n"
                      "This build computes in single precision regardless; "
                      "the switch is accepted for compatibility.")
#endif
        ;
#endif
    po::options_description selfplay_desc("Self-play options");
    selfplay_desc.add_options()
        ("noise,n", "Enable policy network randomization.")
        ("seed,s", po::value<std::uint64_t>(),
                   "Random number generation seed.")
        ("dumbpass,d", "Don't use heuristics for smarter passing.")
        ("randomcnt,m", po::value<int>()->default_value(cfg_random_cnt),
                        "Play more randomly the first x moves.")
        ("randomvisits", po::value<int>()->default_value(cfg_random_min_visits),
                         "Don't play random moves if they have <= x visits.")
        ("randomtemp", po::value<float>()->default_value(cfg_random_temp),
                       "Temperature to use for random move selection.")
        // v0.2.0 KataGo-inspired options
        ("fpu-parent-weight", po::value<float>()->default_value(cfg_fpu_parent_weight),
                              "Blend parent Q toward NN eval for FPU, weighted by "
                              "visited policy mass. 0 = pure parent Q (default).")
        ("root-policy-temp", po::value<float>()->default_value(cfg_root_policy_temp),
                             "Softmax temperature on root policy priors before noise. "
                             "1.0 = identity (default), >1 flattens.")
        ("playout-cap", po::value<float>()->default_value(cfg_playout_cap),
                        "Skip selecting a child once its visits exceed cap * parent "
                        "visits (KataGo v1 'cp'). 0 = off (default).")
        ("chosen-move-temp", po::value<float>()->default_value(cfg_chosen_move_temp_early),
                             "Early-game chosen-move temperature for halflife decay "
                             "(KataGo). Enables halflife sampling.")
        ("chosen-move-temp-late", po::value<float>()->default_value(cfg_chosen_move_temp),
                                  "Floor temperature for halflife decay (KataGo).")
        ("chosen-move-temp-halflife", po::value<float>()->default_value(cfg_chosen_move_temp_halflife),
                                      "Move number at which the chosen-move "
                                      "temperature halves (KataGo default 19).")
        ("pst-k", po::value<int>()->default_value(cfg_pst_k),
                  "Policy target pruning: keep top-K visit probabilities in "
                  "training data, renormalize (self-developed top-K, v0.2.0 "
                  "-- not the KataGo paper's forced-playout pruning). "
                  "0 = off (default).");
#ifdef USE_TUNER
    po::options_description tuner_desc("Tuning options");
    tuner_desc.add_options()
        ("puct", po::value<float>())
        ("logpuct", po::value<float>())
        ("logconst", po::value<float>())
        ("softmax_temp", po::value<float>())
        ("fpu_reduction", po::value<float>())
        ("ci_alpha", po::value<float>());
#endif
    // These won't be shown, we use them to catch incorrect usage of the
    // command line.
    po::options_description ignore("Ignored options");
#ifndef USE_OPENCL
    ignore.add_options()
        ("batchsize", po::value<unsigned int>()->default_value(1),
                      "Max batch size.");
#endif
    po::options_description h_desc("Hidden options");
    h_desc.add_options()
        ("arguments", po::value<std::vector<std::string>>());
    po::options_description visible;
    visible
        .add(gen_desc)
#ifdef USE_OPENCL
        .add(gpu_desc)
#endif
        .add(selfplay_desc)
#ifdef USE_TUNER
        .add(tuner_desc);
#else
        ;
#endif
    // Parse both the above, we will check if any of the latter are present.
    po::options_description all;
    all.add(visible).add(ignore).add(h_desc);
    po::positional_options_description p_desc;
    p_desc.add("arguments", -1);
    po::variables_map vm;
    try {
        po::store(po::command_line_parser(argc, argv)
                      .options(all)
                      .positional(p_desc)
                      .run(),
                  vm);
        po::notify(vm);
    } catch (const boost::program_options::error& e) {
        printf("ERROR: %s\n", e.what());
        license_blurb();
        std::cout << visible << std::endl;
        exit(EXIT_FAILURE);
    }

    // Handle commandline options
    if (vm.count("help") || vm.count("arguments")) {
        auto ev = EXIT_SUCCESS;
        // The user specified an argument. We don't accept any, so explain
        // our usage.
        if (vm.count("arguments")) {
            for (auto& arg : vm["arguments"].as<std::vector<std::string>>()) {
                std::cout << "Unrecognized argument: " << arg << std::endl;
            }
            ev = EXIT_FAILURE;
        }
        license_blurb();
        std::cout << visible << std::endl;
        exit(ev);
    }

    if (vm.count("quiet")) {
        cfg_quiet = true;
    }

    if (vm.count("benchmark")) {
        cfg_quiet = true; // Set this early to avoid unnecessary output.
    }

#ifdef USE_TUNER
    if (vm.count("puct")) {
        cfg_puct = vm["puct"].as<float>();
    }
    if (vm.count("logpuct")) {
        cfg_logpuct = vm["logpuct"].as<float>();
    }
    if (vm.count("logconst")) {
        cfg_logconst = vm["logconst"].as<float>();
    }
    if (vm.count("softmax_temp")) {
        cfg_softmax_temp = vm["softmax_temp"].as<float>();
    }
    if (vm.count("fpu_reduction")) {
        cfg_fpu_reduction = vm["fpu_reduction"].as<float>();
    }
    if (vm.count("ci_alpha")) {
        cfg_ci_alpha = vm["ci_alpha"].as<float>();
    }
#endif

    if (vm.count("logfile")) {
        cfg_logfile = vm["logfile"].as<std::string>();
        myprintf("Logging to %s.\n", cfg_logfile.c_str());
        cfg_logfile_handle = fopen(cfg_logfile.c_str(), "a");
        if (cfg_logfile_handle == nullptr) {
            // Every logging site null-guards the handle, so a failed open is
            // silent: the engine would claim "Logging to X." and then write
            // nothing at all. Fail loudly instead -- an unwritable log path
            // is a startup mistake, not a runtime condition.
            printf("Failed to open logfile %s for writing.\n",
                   cfg_logfile.c_str());
            exit(EXIT_FAILURE);
        }
    }

    cfg_weightsfile = vm["weights"].as<std::string>();
    if (vm["weights"].defaulted()
        && !boost::filesystem::exists(cfg_weightsfile)) {
        printf("A network weights file is required to use the program.\n");
        printf("By default, Leela Zero looks for it in %s.\n",
               cfg_weightsfile.c_str());
        exit(EXIT_FAILURE);
    }

    if (vm.count("gtp")) {
        cfg_gtp_mode = true;
    }

#ifdef USE_OPENCL
    if (vm.count("gpu")) {
        cfg_gpus = vm["gpu"].as<std::vector<int>>();
    }

    if (vm.count("full-tuner")) {
        cfg_sgemm_exhaustive = true;

        // --full-tuner auto-implies --tune-only.  The full tuner is so slow
        // that nobody will wait for it to finish befure running a game.
        // This simply prevents some edge cases from confusing other people.
        cfg_tune_only = true;
    }

    if (vm.count("tune-only")) {
        cfg_tune_only = true;
    }
    if (cfg_tune_only) {
        // 本 fork 的 OpenCL 后端没有 tuner（Tuner.cpp 是空壳），cfg_tune_only
        // 全库除声明/复位外无任何读取点 —— 原行为是静默忽略并照常进入 GTP
        // 循环，与选项承诺的 "tune only and then exit" 相反（--full-tuner 的
        // 唯一可观察效果反而是下方对默认 --precision auto 的拒绝）。如实
        // 退出，防止误配的脚本以为在调优、实际在对弈。
        printf("No OpenCL tuner in this build; --tune-only/--full-tuner cannot tune.\n");
        exit(EXIT_FAILURE);
    }
#ifdef USE_HALF
    if (vm.count("precision")) {
        auto precision = vm["precision"].as<std::string>();
        if ("single" == precision) {
            cfg_precision = precision_t::SINGLE;
        } else if ("half" == precision) {
            cfg_precision = precision_t::HALF;
        } else if ("auto" == precision) {
            cfg_precision = precision_t::AUTO;
        } else {
            printf("Unexpected option for --precision, expecting single/half/auto\n");
            exit(EXIT_FAILURE);
        }
    }
    if (cfg_precision == precision_t::AUTO) {
        // Auto precision is not supported for full tuner cases.
        if (cfg_sgemm_exhaustive) {
            printf("Automatic precision not supported when doing exhaustive tuning\n");
            printf("Please add '--precision single' or '--precision half'\n");
            exit(EXIT_FAILURE);
        }
    }
#endif
    if (vm.count("cpu-only")) {
        cfg_cpu_only = true;
    }
#else
    cfg_cpu_only = true;
#endif

    if (cfg_cpu_only) {
        calculate_thread_count_cpu(vm);
    } else {
#ifdef USE_OPENCL
        calculate_thread_count_gpu(vm);
        myprintf("Using OpenCL batch size of %u (this backend evaluates one "
                 "position at a time; the value is informational).\n",
                 cfg_batch_size);
#endif
    }
    myprintf("Using %u thread(s).\n", cfg_num_threads);

    if (vm.count("seed")) {
        cfg_rng_seed = vm["seed"].as<std::uint64_t>();
        if (cfg_num_threads > 1) {
            myprintf("Seed specified but multiple threads enabled.\n");
            myprintf("Games will likely not be reproducible.\n");
        }
    }

    if (vm.count("noponder")) {
        cfg_allow_pondering = false;
    }

    if (vm.count("noise")) {
        cfg_noise = true;
    }

    // vm.count() is 1 even for options that only got their default_value()
    // from notify(); test .defaulted() to see if the user passed the flag.
    //
    // Two training-mode temperature schemes exist and get_best_move() only
    // consults one per move:
    //   - AlphaGo Zero first-N-moves: sampled with cfg_random_temp while
    //     movenum < cfg_random_cnt, greedy argmax afterwards.
    //   - KataGo halflife: T = early * 0.5^(movenum/halflife) floored at
    //     cfg_chosen_move_temp, applied on EVERY move.
    // They conflict: get_best_move() checks the halflife branch first, so a
    // leaked cfg_random_cnt would silently disable sampling past it. They are
    // made mutually exclusive below.
    if (cfg_noise && vm["randomtemp"].defaulted()) {
        // 训练模式对齐 AlphaGo Zero 论文：
        //   前30手 T=1.0 按访问比例采样（探索）
        //   第31手起转贪婪（movenum>=cfg_random_cnt时不采样，直接argmax）
        // 论文: "MCTS plays at temperature T=1 for first 30 moves, then T≈0"
        cfg_random_temp = 1.0f;
    }
    if (cfg_noise && vm["randomcnt"].defaulted()) {
        // 无论 --randomtemp 是否显式指定，--noise 训练模式都必须启用
        // 温度采样（默认前 30 手）。GTP.cpp 的默认 cfg_random_cnt=0
        // （对弈模式 argmax）不能被 --noise 静默跳过。
        cfg_random_cnt = 30;
    }
    if (vm.count("dumbpass")) {
        cfg_dumbpass = true;
    }

    if (vm.count("playouts")) {
        cfg_max_playouts = vm["playouts"].as<int>();
        // --benchmark implies noponder (the benchmark block below sets
        // cfg_allow_pondering = false), so the guard must not fire for it:
        // `--benchmark -p 1600` is the canonical benchmark invocation and
        // used to exit(EXIT_FAILURE) here, while `--benchmark -v 1600`
        // (same block, no guard) ran fine (R39-D F2).
        if (!vm.count("noponder") && !vm.count("benchmark")) {
            printf("Nonsensical options: Playouts are restricted but "
                   "thinking on the opponent's time is still allowed. "
                   "Add --noponder if you want a weakened engine.\n");
            exit(EXIT_FAILURE);
        }

        // 0 may be specified to mean "no limit". The upper bound mirrors the
        // GTP "playouts" enforced domain [0, 1000000000] (GTP.cpp:2192,
        // advertised in s_options): --playouts 2000000000 was accepted here
        // while lz-setoption rejected the same value (P45-B F2).
        if (cfg_max_playouts == 0) {
            cfg_max_playouts = UCTSearch::UNLIMITED_PLAYOUTS;
        } else if (cfg_max_playouts < 0 || cfg_max_playouts > 1000000000) {
            // Reject negatives for the same reason the GTP "playouts" option
            // does: UCTSearch::set_playout_limit() stores them verbatim and
            // stop_thinking()'s `m_playouts >= m_maxplayouts` is then true on
            // the very first poll, so the engine answers with an essentially
            // unsearched move. boost's `--visits=-5` long-option form hands
            // the negative straight to as<int>().
            printf("Invalid value for --playouts: %d "
                   "(must be in [0, 1000000000], 0 means no limit).\n",
                   cfg_max_playouts);
            exit(EXIT_FAILURE);
        }
    }

    if (vm.count("visits")) {
        cfg_max_visits = vm["visits"].as<int>();

        // 0 may be specified to mean "no limit". Upper bound mirrors the GTP
        // "visits" enforced domain [0, 1000000000] (GTP.cpp:2169), same as
        // --playouts above (P45-B F2).
        if (cfg_max_visits == 0) {
            cfg_max_visits = UCTSearch::UNLIMITED_PLAYOUTS;
        } else if (cfg_max_visits < 0 || cfg_max_visits > 1000000000) {
            // Same as --playouts above: a negative visit limit is stored
            // verbatim by set_visit_limit() and `root->get_visits() >=
            // m_maxvisits` fires on the first poll, producing an unsearched
            // move instead of an error.
            printf("Invalid value for --visits: %d "
                   "(must be in [0, 1000000000], 0 means no limit).\n",
                   cfg_max_visits);
            exit(EXIT_FAILURE);
        }
    }

    if (vm.count("resignpct")) {
        cfg_resignpct = vm["resignpct"].as<int>();
        // Mirror the GTP "resign percentage" validation domain (GTP.cpp:1971):
        // an out-of-range value would distort UCTSearch::should_resign —
        // e.g. --resignpct 100 builds a threshold of 1.0 that no eval can
        // cross, making the engine resign every legal moment after the
        // opening buffer.
        if (cfg_resignpct < -1 || cfg_resignpct > 30) {
            printf("Invalid value for --resignpct: %d "
                   "(must be in [-1, 30]).\n",
                   cfg_resignpct);
            exit(EXIT_FAILURE);
        }
    }

    if (!vm["randomcnt"].defaulted()) {
        cfg_random_cnt = vm["randomcnt"].as<int>();
    }

    if (vm.count("randomvisits")) {
        cfg_random_min_visits = vm["randomvisits"].as<int>();
    }

    if (!vm["randomtemp"].defaulted()) {
        cfg_random_temp = vm["randomtemp"].as<float>();
    }

    // v0.2.0 KataGo-inspired options. Each validates the domain its
    // lz-setoption counterpart advertises in s_options (GTP.cpp:578-584) and
    // enforces in execute_setoption — the CLI used to accept any float, so
    // e.g. --fpu-parent-weight 5 silently armed an FPU blend the GTP surface
    // refuses: avg_weight up to 5.0 makes fpu_base_eval = 5*parentQ -
    // 4*netEval, an FPU value outside [0,1] feeding PUCT for every unvisited
    // child. The GTP options take integer percent, these take the stored
    // fraction, so the domains below are the GTP ranges divided by 100 where
    // applicable. Out-of-range values fail loudly, same as --resignpct /
    // --lagbuffer above. NaN fails every range comparison, so check
    // finiteness explicitly.
    if (vm.count("fpu-parent-weight")) {
        const auto v = vm["fpu-parent-weight"].as<float>();
        if (!std::isfinite(v) || v < 0.0f || v > 1.0f) {
            myprintf_error("Invalid value for --fpu-parent-weight: %g "
                           "(must be in [0, 1]).\n",
                           v);
            exit(EXIT_FAILURE);
        }
        cfg_fpu_parent_weight = v;
    }
    if (vm.count("root-policy-temp")) {
        const auto v = vm["root-policy-temp"].as<float>();
        // GTP "Root Policy Temp" advertises 1..400 (percent of identity).
        if (!std::isfinite(v) || v < 0.01f || v > 4.0f) {
            myprintf_error("Invalid value for --root-policy-temp: %g "
                           "(must be in [0.01, 4]).\n",
                           v);
            exit(EXIT_FAILURE);
        }
        cfg_root_policy_temp = v;
    }
    if (vm.count("playout-cap")) {
        const auto v = vm["playout-cap"].as<float>();
        if (!std::isfinite(v) || v < 0.0f || v > 1.0f) {
            myprintf_error("Invalid value for --playout-cap: %g "
                           "(must be in [0, 1]).\n",
                           v);
            exit(EXIT_FAILURE);
        }
        cfg_playout_cap = v;
    }
    if (!vm["chosen-move-temp"].defaulted()) {
        const auto v = vm["chosen-move-temp"].as<float>();
        // GTP "Chosen Move Temp" advertises 0..400 (percent).
        if (!std::isfinite(v) || v < 0.0f || v > 4.0f) {
            myprintf_error("Invalid value for --chosen-move-temp: %g "
                           "(must be in [0, 4]).\n",
                           v);
            exit(EXIT_FAILURE);
        }
        cfg_chosen_move_temp_enable = true;
        cfg_chosen_move_temp_early = v;
    }
    // These two only take effect through get_best_move()'s halflife branch,
    // which is gated on cfg_chosen_move_temp_enable. Passing either one
    // without --chosen-move-temp therefore used to be a silent no-op: the
    // schedule stayed disabled and the old "first cfg_random_cnt moves"
    // sampling (default 0, but a live --randomcnt/-N build) kept deciding
    // move selection. Enable the schedule so the explicit values apply.
    // vm.count() is 1 even for options that only got their default_value()
    // from notify() (both declare ->default_value above), so it would enable
    // the halflife schedule on EVERY startup and pollute play-mode move
    // selection (get_best_move would sample T=0.5^(movenum/19) instead of
    // argmax). Test .defaulted() so only an explicitly passed flag enables.
    if (!vm["chosen-move-temp-late"].defaulted()) {
        const auto v = vm["chosen-move-temp-late"].as<float>();
        // GTP "Chosen Move Temp Late" advertises 0..400 (percent).
        if (!std::isfinite(v) || v < 0.0f || v > 4.0f) {
            myprintf_error("Invalid value for --chosen-move-temp-late: %g "
                           "(must be in [0, 4]).\n",
                           v);
            exit(EXIT_FAILURE);
        }
        cfg_chosen_move_temp_enable = true;
        cfg_chosen_move_temp = v;
    }
    if (!vm["chosen-move-temp-halflife"].defaulted()) {
        const auto v = vm["chosen-move-temp-halflife"].as<float>();
        // GTP "Chosen Move Temp Halflife" advertises 1..1000 (moves).
        if (!std::isfinite(v) || v < 1.0f || v > 1000.0f) {
            myprintf_error("Invalid value for --chosen-move-temp-halflife: %g "
                           "(must be in [1, 1000]).\n",
                           v);
            exit(EXIT_FAILURE);
        }
        cfg_chosen_move_temp_enable = true;
        cfg_chosen_move_temp_halflife = v;
    }
    if (vm.count("pst-k")) {
        const auto v = vm["pst-k"].as<int>();
        // GTP "PST K" advertises 0..362.
        if (v < 0 || v > 362) {
            myprintf_error("Invalid value for --pst-k: %d "
                           "(must be in [0, 362]).\n",
                           v);
            exit(EXIT_FAILURE);
        }
        cfg_pst_k = v;
    }
    // 训练模式（--noise）默认启用 v0.2.0 的新行为：
    //   1) 选子温度半衰期 19（替代 LZ 前30手硬切，更平滑；KataGo
    //      chosenMoveTemperatureHalflife 同款）
    //   2) 策略目标剪枝 PST top-16（数据侧，训练更快；自研 top-K，
    //      非 KataGo 的 forced-playout 剪枝）
    // 显式传参（--randomcnt / --pst-k / --chosen-move-temp*）时尊重用户选择。
    // 两种温度方案互斥：halflife 打开时 random_cnt 清零（见上方注释）。
    if (cfg_noise) {
        const auto explicit_randomcnt = !vm["randomcnt"].defaulted();
        if (vm["chosen-move-temp"].defaulted()
            && vm["chosen-move-temp-late"].defaulted()
            && vm["chosen-move-temp-halflife"].defaulted()
            && !explicit_randomcnt && vm["randomtemp"].defaulted()) {
            // KataGo halflife scheme: T halves every 19 moves. It subsumes
            // the LZ hard cutoff, so clear random_cnt instead of leaving both
            // armed (a stale cfg_random_cnt would stop sampling past it).
            cfg_chosen_move_temp_enable = true;
            cfg_chosen_move_temp_early = 1.0f;
            cfg_chosen_move_temp = 0.0f;
            cfg_chosen_move_temp_halflife = 19.0f;
            cfg_random_cnt = 0;
        } else if (vm["chosen-move-temp"].defaulted()
                   && vm["chosen-move-temp-late"].defaulted()
                   && vm["chosen-move-temp-halflife"].defaulted()
                   && explicit_randomcnt) {
            // User asked for the AlphaGo Zero first-N-moves scheme explicitly:
            // keep it (halflife stays off). The late/halflife default guards
            // keep a mixed invocation like `--noise --randomcnt 30
            // --chosen-move-temp-late 0.2` from reaching this branch: the user
            // explicitly armed the temp schedule above (568-576), and turning
            // cfg_chosen_move_temp_enable back off here silently dropped that
            // explicit flag while honoring randomcnt.
            cfg_chosen_move_temp_enable = false;
        }
        if (vm["pst-k"].defaulted()) {
            cfg_pst_k = 16;
        }
    }

    if (vm.count("timemanage")) {
        auto tm = vm["timemanage"].as<std::string>();
        if (tm == "auto") {
            cfg_timemanage = TimeManagement::AUTO;
        } else if (tm == "on") {
            cfg_timemanage = TimeManagement::ON;
        } else if (tm == "off") {
            cfg_timemanage = TimeManagement::OFF;
        } else if (tm == "fast") {
            cfg_timemanage = TimeManagement::FAST;
        } else if (tm == "no_pruning") {
            cfg_timemanage = TimeManagement::NO_PRUNING;
        } else {
            printf("Invalid timemanage value.\n");
            exit(EXIT_FAILURE);
        }
    }
    if (cfg_timemanage == TimeManagement::AUTO) {
        cfg_timemanage =
            cfg_noise ? TimeManagement::NO_PRUNING : TimeManagement::ON;
    }

    if (vm.count("lagbuffer")) {
        int lagbuffer = vm["lagbuffer"].as<int>();
        // Mirror the GTP "lagbuffer" validation domain (GTP.cpp:1942): a
        // negative margin would be ADDED to the per-move budget instead of
        // subtracted, inflating the clock.
        if (lagbuffer < 0 || lagbuffer > 3000) {
            printf("Invalid value for --lagbuffer: %d "
                   "(must be in [0, 3000] centiseconds).\n",
                   lagbuffer);
            exit(EXIT_FAILURE);
        }
        if (lagbuffer != cfg_lagbuffer_cs) {
            myprintf("Using per-move time margin of %.2fs.\n",
                     lagbuffer / 100.0f);
            cfg_lagbuffer_cs = lagbuffer;
        }
    }
    if (vm.count("benchmark")) {
        // These must be set later to override default arguments.
        cfg_allow_pondering = false;
        cfg_benchmark = true;
        cfg_noise = false; // Not much of a benchmark if random was used.
        cfg_random_cnt = 0;
        cfg_rng_seed = 1;
        cfg_timemanage = TimeManagement::OFF; // Reliable number of playouts.
        // The --noise block above arms the KataGo chosen-move-temperature
        // halflife schedule, and get_best_move() gates on
        // cfg_chosen_move_temp_enable ALONE (UCTSearch.cpp:665) -- so
        // disarming cfg_noise/cfg_random_cnt left "leelaz --benchmark
        // --noise" SAMPLING moves (T ~ 0.9 on move 3) inside a benchmark,
        // contradicting the comment above. Disarm the schedule too, but only
        // when no chosen-move-temp option was passed explicitly: an explicit
        // flag under --benchmark is still reproducible (cfg_rng_seed = 1),
        // and silently dropping it is the same bug the --noise block's
        // second branch guards against (R40-D F1).
        if (vm["chosen-move-temp"].defaulted()
            && vm["chosen-move-temp-late"].defaulted()
            && vm["chosen-move-temp-halflife"].defaulted()) {
            cfg_chosen_move_temp_enable = false;
        }

        if (!vm.count("playouts") && !vm.count("visits")) {
            cfg_max_visits = 3200; // Default to self-play and match values.
        }
    }

    // Do not lower the expected eval for root moves that are likely not
    // the best if we have introduced noise there exactly to explore more.
    cfg_fpu_root_reduction = cfg_noise ? 0.0f : cfg_fpu_reduction;

    // RNG seed: report and record it HERE, after the benchmark block above
    // (which forces cfg_rng_seed = 1). Printing it earlier made --benchmark
    // claim the pre-override value on stderr while init_global_objects()
    // actually sowed with 1, and appending the user's --seed below (with the
    // benchmark override in force) made the SGF C[options] line record a seed
    // the engine never used.
    myprintf("RNG seed: %llu\n", cfg_rng_seed);

    auto out = std::stringstream{};
    for (auto i = 1; i < argc; i++) {
        out << " " << argv[i];
    }
    if (!vm.count("seed") || vm.count("benchmark")) {
        // Append the seed actually in force. The argv echo above already
        // carries a user-supplied --seed, so with --benchmark the string
        // would otherwise claim that value; appending the effective one last
        // wins when the string is re-parsed (boost::program_options takes the
        // final occurrence of a non-composing option).
        out << " --seed " << cfg_rng_seed;
    }
    cfg_options_str = out.str();
}

static void initialize_network() {
    auto network = std::make_unique<Network>();
    auto playouts = std::min(cfg_max_playouts, cfg_max_visits);
    network->initialize(playouts, cfg_weightsfile);

    GTP::initialize(std::move(network));
}

// Setup global objects after command line has been parsed
void init_global_objects() {
    thread_pool.initialize(cfg_num_threads);

    // Use deterministic random numbers for hashing
    auto rng = std::make_unique<Random>(5489);
    Zobrist::init_zobrist(*rng);

    // Initialize the main thread RNG.
    // Doing this here avoids mixing in the thread_id, which
    // improves reproducibility across platforms.
    Random::get_Rng().seedrandom(cfg_rng_seed);

    Utils::create_z_table();

    initialize_network();
}

void benchmark(GameState& game) {
    game.set_timecontrol(0, 1, 0, 0); // Set infinite time.
    // benchmark() must be limited by -v/-p only, exactly like upstream LZ.
    // With the PG time management active by default, get_pg_timeout_centis
    // would cap every move at cfg_timeout_ms_per_step (or misread the
    // infinite-time clock), so the "3200 visits" default would never be
    // reached. Disable both the PG clock and the per-move ms cap here.
    cfg_time_control_enable = false;
    cfg_timeout_ms_per_step = 0;
    game.play_textmove("b", "r16");
    game.play_textmove("w", "d4");
    game.play_textmove("b", "c3");

    auto search = std::make_unique<UCTSearch>(game, *GTP::s_network);
    game.set_to_move(FastBoard::WHITE);
    search->think(FastBoard::WHITE);
}

int main(int argc, char* argv[]) {
    // Set up engine parameters
    GTP::setup_default_parameters();
    parse_commandline(argc, argv);

    // Disable IO buffering as much as possible
    std::cout.setf(std::ios::unitbuf);
    std::cerr.setf(std::ios::unitbuf);
    std::cin.setf(std::ios::unitbuf);

    setbuf(stdout, nullptr);
    setbuf(stderr, nullptr);
#ifndef _WIN32
    setbuf(stdin, nullptr);
#endif

    if (!cfg_gtp_mode && !cfg_benchmark) {
        license_blurb();
    }

    init_global_objects();

    auto maingame = std::make_unique<GameState>();

    /* set board limits */
    maingame->init_game(BOARD_SIZE, KOMI);

    if (cfg_benchmark) {
        cfg_quiet = false;
        benchmark(*maingame);
        return 0;
    }

    for (;;) {
        if (!cfg_gtp_mode) {
            maingame->display_state();
            std::cout << "Leela: ";
        }

        auto input = std::string{};
        if (std::getline(std::cin, input)) {
            Utils::log_input(input);
            GTP::execute(*maingame, input);
        } else {
            // eof or other error
            std::cout << std::endl;
            break;
        }

        // Force a flush of the logfile. Must flush (not fclose/fopen) under
        // the IO mutex: pondering threads call vfprintf on this same handle
        // concurrently, and a close/free window between fclose and fopen is a
        // use-after-free hazard.
        Utils::flush_logfile();
    }

    return 0;
}
