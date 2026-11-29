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

#ifndef OPENCL_H_INCLUDED
#define OPENCL_H_INCLUDED

#include "config.h"

#include <memory>
#include <mutex>
#include <string>
#include <vector>

#define CL_TARGET_OPENCL_VERSION 200
#include <CL/cl.h>

#include "ForwardPipe.h"

// 真实 OpenCL 后端: 残差塔 + 头部的 3x3/1x1 卷积在 GPU 上执行。
//
// 内核为直接卷积 (非 Winograd), 输出布局与 CPUPipe::forward 完全一致
// (m_conv_weights 按 [out][in][3][3] 展平, 输出按 [out][361] 展平),
// 因此 Network 的主机侧 BN + dense 头处理无需任何改动。
// conv 的 bias 已在 Network::initialize 折叠进 BN mean, 这里只传权重。
//
// 线程安全: 多个搜索线程并发调用 forward(), 用互斥锁把每次前向串行化
// (单命令队列, in-order)。批量推理 (forward_batch) 暂不启用。
class OpenCL : public ForwardPipe {
public:
    OpenCL();
    virtual ~OpenCL();

    virtual void initialize(int channels) override;
    virtual bool needs_autodetect() override {
        return false;
    }
    virtual void forward(const std::vector<float>& input,
                         std::vector<float>& output_pol,
                         std::vector<float>& output_val) override;
    virtual void forward_batch(
        const std::vector<const std::vector<float>*>& inputs,
        std::vector<std::vector<float>>& output_pol,
        std::vector<std::vector<float>>& output_val) override;
    virtual bool supports_batching() const override {
        return false;
    }
    virtual size_t max_batch_size() const override {
        return 1;
    }
    virtual void push_weights(
        unsigned int filter_size, unsigned int channels, unsigned int outputs,
        std::shared_ptr<const ForwardPipeWeights> weights) override;

private:
    cl_mem make_buffer(const size_t bytes, const void* data);
    void run_kernel(cl_kernel kernel, const size_t global);
    void conv3x3(cl_mem in, cl_mem w, cl_mem out, int in_channels,
                 int out_channels);
    void conv1x1(cl_mem in, cl_mem w, cl_mem out, int in_channels,
                 int out_channels);
    void bn_relu(cl_mem x, cl_mem mean, cl_mem stddev, int channels);
    void add_residual(cl_mem x, cl_mem res);

    bool m_initialized{false};
    int m_channels{0};

    // OpenCL objects
    cl_platform_id m_platform{nullptr};
    cl_device_id m_device{nullptr};
    cl_context m_context{nullptr};
    cl_command_queue m_queue{nullptr};
    cl_program m_program{nullptr};
    cl_kernel m_k_conv3x3{nullptr};
    cl_kernel m_k_conv1x1{nullptr};
    cl_kernel m_k_bn_relu{nullptr};
    cl_kernel m_k_add_res{nullptr};

    // Serializes concurrent forward() calls from the search threads.
    std::mutex m_mutex;

    // Weights (shared with the host-side reference, kept alive by this)
    std::shared_ptr<const ForwardPipeWeights> m_weights;

    // Per-layer GPU weight buffers: m_conv_w[i] mirrors m_conv_weights[i]
    std::vector<cl_mem> m_conv_w;
    // Per-layer BN buffers (mean/stddev), trunk BN, head 1x1 weights
    std::vector<cl_mem> m_bn_mean;
    std::vector<cl_mem> m_bn_stddev;
    cl_mem m_trunk_mean{nullptr};
    cl_mem m_trunk_stddev{nullptr};
    cl_mem m_pol_w{nullptr};
    cl_mem m_val_w{nullptr};

    // Activation buffers (ping-pong)
    cl_mem m_input{nullptr};
    cl_mem m_conv_out[2]{nullptr, nullptr};
    cl_mem m_res{nullptr};
    cl_mem m_out_pol{nullptr};
    cl_mem m_out_val{nullptr};

    bool m_input_has_bn{true};
    bool m_has_trunk{false};
};

#endif
