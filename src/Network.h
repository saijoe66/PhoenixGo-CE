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

#ifndef NETWORK_H_INCLUDED
#define NETWORK_H_INCLUDED

#include "config.h"

#include <array>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <fstream>
#include <future>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "FastState.h"
#include "NNCache.h"
#ifdef USE_OPENCL
#include "OpenCLScheduler.h"
#endif
#include "ForwardPipe.h"
#include "GameState.h"
#ifdef USE_OPENCL_SELFCHECK
#include "SMP.h"
#endif

// Winograd filter transformation changes 3x3 filters to M + 3 - 1
constexpr auto WINOGRAD_M = 4;
constexpr auto WINOGRAD_ALPHA = WINOGRAD_M + 3 - 1;
constexpr auto WINOGRAD_WTILES =
    BOARD_SIZE / WINOGRAD_M + (BOARD_SIZE % WINOGRAD_M != 0);
constexpr auto WINOGRAD_TILE = WINOGRAD_ALPHA * WINOGRAD_ALPHA;
constexpr auto WINOGRAD_P = WINOGRAD_WTILES * WINOGRAD_WTILES;
constexpr auto SQ2 = 1.4142135623730951f; // Square root of 2

// See drain_evals() / resume_evals() for details.
class NetworkHaltException : public std::exception {};

class Network {
    using ForwardPipeWeights = ForwardPipe::ForwardPipeWeights;

public:
    static constexpr auto NUM_SYMMETRIES = 8;
    static constexpr auto IDENTITY_SYMMETRY = 0;
    enum Ensemble {
        DIRECT, RANDOM_SYMMETRY, AVERAGE
    };
    using PolicyVertexPair = std::pair<float, int>;
    using Netresult = NNCache::Netresult;

    virtual ~Network();

    Netresult get_output(const GameState* state, Ensemble ensemble,
                         int symmetry = -1, bool read_cache = true,
                         bool write_cache = true, bool force_selfcheck = false);

    static constexpr auto INPUT_MOVES = 8;
    // PhoenixGo: 17 channels (8 history pairs + 1 color), not 18
    static constexpr auto INPUT_CHANNELS = 2 * INPUT_MOVES + 1;
    static constexpr auto OUTPUTS_POLICY = 2;
    static constexpr auto OUTPUTS_VALUE = 1;
    static constexpr auto VALUE_LAYER = 256;

    void initialize(int playouts, const std::string& weightsfile);

    float benchmark_time(int centiseconds);
    void benchmark(const GameState* state, int iterations = 1600);
    static void show_heatmap(const FastState* state, const Netresult& netres,
                             bool topmoves);

    static std::vector<float> gather_features(const GameState* state,
                                              int symmetry);
    static std::pair<int, int> get_symmetry(const std::pair<int, int>& vertex,
                                            int symmetry,
                                            int board_size = BOARD_SIZE);

    size_t get_estimated_size();
    size_t get_estimated_cache_size();
    void nncache_resize(int max_count);
    void nncache_clear();

    // 'Drain' evaluations.  Threads with an evaluation will throw a
    // NetworkHaltException if possible, or will just proceed and drain ASAP.
    // New evaluation requests will also result in a NetworkHaltException.
    // This is checked in BOTH get_output_internal paths (the queued and
    // batched forward_queued(), and the direct per-thread forward()), so
    // the search threads bail out at the next evaluation regardless of
    // which backend is active.
    virtual void drain_evals();

    // Flag the network to be open for business.
    virtual void resume_evals();

private:
    std::pair<int, int> load_v1_network(std::istream& wtfile);
    std::pair<int, int> load_v3_network(std::istream& wtfile);
    std::pair<int, int> load_network_file(const std::string& filename);
    int m_format_version{1};  // 1=v1, 2=v2(ELF), 3=v3(PhoenixGo extension)

    static void winograd_transform_in(const std::vector<float>& in,
                                      std::vector<float>& V, int C);
    static void winograd_transform_out(const std::vector<float>& M,
                                       std::vector<float>& Y, int K);
    static void winograd_convolve3(int outputs,
                                   const std::vector<float>& input,
                                   const std::vector<float>& U,
                                   std::vector<float>& V,
                                   std::vector<float>& M,
                                   std::vector<float>& output);
    static void winograd_sgemm(const std::vector<float>& U,
                               const std::vector<float>& V,
                               std::vector<float>& M, int C, int K);
    Netresult get_output_internal(const GameState* state, int symmetry,
                                  bool selfcheck = false);
    static void fill_input_plane_pair(const FullBoard& board,
                                      std::vector<float>::iterator black,
                                      std::vector<float>::iterator white,
                                      int symmetry);
    bool probe_cache(const GameState* state, Network::Netresult& result);
    std::unique_ptr<ForwardPipe>&& init_net(
        int channels, std::unique_ptr<ForwardPipe>&& pipe);
#ifdef USE_HALF
    void select_precision(int channels);
#endif
    std::unique_ptr<ForwardPipe> m_forward;
#ifdef USE_OPENCL_SELFCHECK
    void compare_net_outputs(const Netresult& data, const Netresult& ref);
    std::unique_ptr<ForwardPipe> m_forward_cpu;
#endif

    // Batch evaluation queue (KataGo-style batching). When the active pipe
    // reports supports_batching(), eval requests from the search threads are
    // gathered by a dedicated eval thread and run as one forward pass per
    // batch; CPU-only builds keep the direct (parallel) forward path instead.
    struct EvalRequest {
        std::vector<float> input;
        std::promise<std::pair<std::vector<float>, std::vector<float>>> result;
    };
    std::mutex m_eval_mutex;
    std::condition_variable m_eval_cv;
    std::deque<EvalRequest> m_eval_queue;
    // Set from --batchsize (clamped to the backend's max) in initialize().
    // Only read by eval_thread_loop(), which only runs when the active pipe
    // reports supports_batching(); the default is therefore never used.
    std::size_t m_eval_batch_size{8};
    std::thread m_eval_thread;
    std::atomic<bool> m_eval_running{false};
    // While set (drain_evals), new eval submissions throw
    // NetworkHaltException; requests already in the queue are still served
    // so blocked search threads never hang. See drain_evals()/resume_evals().
    // NOTE: the queue itself is only live when the active pipe reports
    // supports_batching(), which neither current backend does — the flag is
    // still honoured by get_output_internal()'s direct forward() path.
    std::atomic<bool> m_eval_drain{false};
    void eval_thread_loop();
    // Takes the feature input by value and moves it into the eval queue: the
    // buffer is consumed by the forward pass and not read afterwards.
    void forward_queued(std::vector<float> input,
                        std::vector<float>& output_pol,
                        std::vector<float>& output_val);

    NNCache m_nncache;

    size_t estimated_size{0};
    // Which weight_footprint_multiplier() `estimated_size` was computed with,
    // and the raw conv-weight byte count that multiplier scales. Together they
    // let get_estimated_size() re-base the figure when the active backend
    // changes its multiplier (OpenCLScheduler falls back to CPUPipe mid-run)
    // WITHOUT re-reading m_fwd_weights, which initialize() releases.
    size_t estimated_size_multiplier{0};
    size_t estimated_conv_size{0};

    // Residual tower
    std::shared_ptr<ForwardPipeWeights> m_fwd_weights;

    // PhoenixGo extension: trunk BN (layer_final/batch_norm)
    // Stored as gamma/beta/mean/var, folded into mean/stddev during load.
    // Channels = network trunk channels (256 for 20b-v1).
    std::vector<float> m_bn_trunk_g1;   // gamma
    std::vector<float> m_bn_trunk_b1;   // beta
    std::vector<float> m_bn_trunk_w1;   // mean
    std::vector<float> m_bn_trunk_w2;   // var (processed to 1/sqrt(var+eps))

    // Policy head
    std::array<float, OUTPUTS_POLICY> m_bn_pol_w1;
    std::array<float, OUTPUTS_POLICY> m_bn_pol_w2;
    // PhoenixGo extension: BN affine params (gamma/beta) for policy head
    // v1/v2 networks default to gamma=1.0, beta=0.0
    std::array<float, OUTPUTS_POLICY> m_bn_pol_g1;
    std::array<float, OUTPUTS_POLICY> m_bn_pol_b1;

    std::array<float, OUTPUTS_POLICY * NUM_INTERSECTIONS * POTENTIAL_MOVES>
        m_ip_pol_w;
    std::array<float, POTENTIAL_MOVES> m_ip_pol_b;

    // Value head
    std::array<float, OUTPUTS_VALUE> m_bn_val_w1;
    std::array<float, OUTPUTS_VALUE> m_bn_val_w2;
    // PhoenixGo extension: BN affine params (gamma/beta) for value head
    std::array<float, OUTPUTS_VALUE> m_bn_val_g1;
    std::array<float, OUTPUTS_VALUE> m_bn_val_b1;

    std::array<float, OUTPUTS_VALUE * NUM_INTERSECTIONS * VALUE_LAYER>
        m_ip1_val_w;
    std::array<float, VALUE_LAYER> m_ip1_val_b;

    std::array<float, VALUE_LAYER> m_ip2_val_w;
    std::array<float, 1> m_ip2_val_b;
    // Set by load_network_file for every format it accepts; default false
    // (= v1 semantics) so a failed load can never read an indeterminate
    // value in get_output().
    bool m_value_head_not_stm{false};
};
#endif
