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

#ifndef OPENCLSCHEDULER_H_INCLUDED
#define OPENCLSCHEDULER_H_INCLUDED

#include "config.h"
#include "OpenCL.h"
#include "CPUPipe.h"
#include "Utils.h"

#include <atomic>
#include <memory>
#include <mutex>
#include <stdexcept>

// OpenCLScheduler: 真实 OpenCL 后端的调度封装。
//
// 模板参数 T 为 float 或 half_float::half 类型占位 (本树不再自带
// half/half.hpp, 实际计算始终是 float; 若未来引入真实 half 实现需重新
// 引入该头文件并让 OpenCL 后端支持半精度)。
//
// OpenCL 初始化失败 (无平台/设备/内核编译失败) 时自动回退到 CPUPipe,
// 保证引擎在无 OpenCL 驱动或驱动不可用的环境下仍可运行。
template<typename T>
class OpenCLScheduler : public OpenCL {
public:
    OpenCLScheduler() = default;

    void initialize(int channels) override {
        try {
            OpenCL::initialize(channels);
            m_use_opencl = true;
        } catch (const std::exception& e) {
            Utils::myprintf("OpenCL initialization failed (%s), falling back "
                            "to CPU-only evaluation.\n", e.what());
            m_cpu = std::make_unique<CPUPipe>();
            m_cpu->initialize(channels);
            m_use_opencl = false;
        }
    }

    bool needs_autodetect() override {
        return false;
    }

    void push_weights(unsigned int filter_size, unsigned int channels,
                      unsigned int outputs,
                      std::shared_ptr<const ForwardPipeWeights> weights)
        override {
        // Stash for fallback_to_cpu(): a mid-search GPU failure has no other
        // way to obtain the weights for a CPU pipe.
        m_filter_size = filter_size;
        m_in_channels = channels;
        m_channels = outputs;
        m_weights = weights;
        if (m_use_opencl) {
            try {
                OpenCL::push_weights(filter_size, channels, outputs, weights);
                return;
            } catch (const std::exception& e) {
                // initialize() 成功不代表权重上传会成功: 大块 GPU buffer 是
                // 在 push_weights 里才分配的, 显存不足时它抛异常。若不在此
                // 处理, 异常会逃出 Network::init_net 直接终止进程, 使
                // initialize() 承诺的 CPU 回退形同虚设。
                fallback_to_cpu(e.what());
                return;
            }
        }
        if (m_cpu) {
            m_cpu->push_weights(filter_size, channels, outputs, weights);
        }
    }

    void forward(const std::vector<float>& input,
                 std::vector<float>& output_pol,
                 std::vector<float>& output_val) override {
        if (m_use_opencl) {
            try {
                OpenCL::forward(input, output_pol, output_val);
                return;
            } catch (const std::exception& e) {
                // GPU 在搜索中途丢失/驱动报错时, 异常会穿过搜索线程直接
                // std::terminate。回退 CPU 把这局下完。
                fallback_to_cpu(e.what());
            }
        }
        m_cpu->forward(input, output_pol, output_val);
    }

    void forward_batch(
        const std::vector<const std::vector<float>*>& inputs,
        std::vector<std::vector<float>>& output_pol,
        std::vector<std::vector<float>>& output_val) override {
        if (m_use_opencl) {
            try {
                OpenCL::forward_batch(inputs, output_pol, output_val);
                return;
            } catch (const std::exception& e) {
                fallback_to_cpu(e.what());
            }
        }
        m_cpu->forward_batch(inputs, output_pol, output_val);
    }

    bool supports_batching() const override {
        return false;
    }
    size_t max_batch_size() const override {
        return 1;
    }

    // The GPU backend reads the raw conv weights directly (no Winograd copy).
    // Only after fallback_to_cpu() has built a CPUPipe does the extra 4x copy
    // exist, and then it really does occupy host memory — so report 5x in
    // that case. Network::get_estimated_size() re-checks this on every call,
    // so a mid-run fallback is picked up instead of leaving a stale estimate.
    size_t weight_footprint_multiplier() const override {
        // Read the atomic, not m_cpu: fallback_to_cpu() assigns the plain
        // unique_ptr m_cpu from a *search* thread, while this runs on the GTP
        // thread (lz-setoption -> set_max_memory -> get_base_memory ->
        // Network::get_estimated_size), i.e. a data race on the pointer.
        // initialize() establishes the exact inverse polarity
        // (m_use_opencl == true <=> m_cpu == nullptr) and publishes
        // m_use_opencl = false only after m_cpu is fully built, so the atomic
        // read is both race-free and equivalent.
        //
        // The one window that polarity does NOT cover is the fallback build
        // itself: fallback_to_cpu() holds m_fb_mutex for seconds (the
        // Winograd transform "takes seconds") while m_use_opencl is still
        // true, so a concurrent get_estimated_size() would report the GPU
        // multiplier (1) although the CPU pipe's 4x conv copy is being
        // allocated right now -- set_max_memory would then over-allocate the
        // tree budget. m_fb_in_progress closes that window (R40-C F7); 5 is
        // the CPU steady state, a lower bound of the true transient peak
        // (GPU buffers + the copy being built).
        if (m_fb_in_progress.load(std::memory_order_acquire)) {
            return 5;
        }
        return m_use_opencl.load(std::memory_order_acquire) ? 1 : 5;
    }

private:
    // Drop the OpenCL backend and build the CPU pipe from the stashed
    // weights. Called from search threads, so the build itself must be
    // serialized; CPUPipe::forward uses per-call buffers and stays safe for
    // the concurrent forwards that follow.
    void fallback_to_cpu(const char* reason) {
        std::lock_guard<std::mutex> lock(m_fb_mutex);
        if (!m_use_opencl) {
            return;  // another thread already fell back
        }
        Utils::myprintf("OpenCL evaluation failed (%s), falling back to "
                        "CPU-only evaluation.\n", reason);
        // Publish the in-progress state BEFORE the (seconds-long) build so
        // weight_footprint_multiplier() reports the CPU footprint during the
        // window. RAII clears it on every exit path -- push_weights below
        // can throw bad_alloc, and a stuck flag would over-report forever.
        m_fb_in_progress.store(true, std::memory_order_release);
        struct ClearOnExit {
            std::atomic<bool>& flag;
            ~ClearOnExit() {
                flag.store(false, std::memory_order_release);
            }
        } clearer{m_fb_in_progress};
        // Build unconditionally: a previous attempt that threw mid-build
        // (make_shared/winograd_transform allocations, CPUPipe.cpp:1020-1029)
        // leaves m_cpu non-null but half-built (m_weights_winograd is assigned
        // last, :1030), and trusting it would null-deref at CPUPipe.cpp:736 on
        // the next forward. The !m_use_opencl early-return above already
        // guards the fully-built published state.
        m_cpu = std::make_unique<CPUPipe>();
        m_cpu->initialize(m_channels);
        if (m_weights) {
            m_cpu->push_weights(m_filter_size, m_in_channels, m_channels,
                                m_weights);
        }
        // Publish the fallback only AFTER the CPU pipe is fully built.
        // forward()/forward_batch() read m_use_opencl without holding
        // m_fb_mutex; a thread that observes false must never see a null or
        // half-built m_cpu (the winograd transform in push_weights takes
        // seconds, so the old order left a wide null-deref window).
        m_use_opencl = false;
    }

    // Atomic: read by forward()/forward_batch() without m_fb_mutex; the
    // store in fallback_to_cpu() happens after m_cpu is fully constructed,
    // so observing false guarantees a usable m_cpu.
    std::atomic<bool> m_use_opencl{false};
    // Atomic: true while fallback_to_cpu() is building the CPU pipe; makes
    // weight_footprint_multiplier() report the CPU footprint during that
    // window (see the comment there, R40-C F7).
    std::atomic<bool> m_fb_in_progress{false};
    std::unique_ptr<CPUPipe> m_cpu;
    std::mutex m_fb_mutex;
    // Last weights pushed, kept so fallback_to_cpu() can build a CPU pipe.
    std::shared_ptr<const ForwardPipeWeights> m_weights;
    unsigned int m_filter_size{0};
    unsigned int m_in_channels{0};
    unsigned int m_channels{0};
};

#endif
