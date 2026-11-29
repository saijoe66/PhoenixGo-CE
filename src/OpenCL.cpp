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

#include <cassert>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "OpenCL.h"

#include "GTP.h"
#include "Network.h"
#include "Utils.h"

using namespace Utils;

// 内核源码: 直接 3x3 卷积 + 1x1 卷积 + BN(带 ReLU) + 残差加。
// 所有张量布局与 CPUPipe 一致:
//   in/out:   [channel][board*board] 展平
//   3x3 权重: [out][in][3][3] 展平 -> ((oc*in_channels + ic)*3 + ky)*3 + kx
//   1x1 权重: [out][in] 展平 -> oc*in_channels + ic
static const char* s_ocl_src = R"(
__kernel void conv3x3(__global const float* in,
                      __global const float* w,
                      __global float* out,
                      int in_channels, int out_channels, int board) {
    const int idx = get_global_id(0);
    // Some drivers round global size up to a work-group multiple; clamp the
    // tail threads or they write out[idx] past the allocated buffer.
    if (idx >= out_channels * board * board) return;
    const int pos = idx % (board * board);
    const int oc = idx / (board * board);
    const int x = pos % board;
    const int y = pos / board;
    float acc = 0.0f;
    for (int ic = 0; ic < in_channels; ic++) {
        const __global float* wbase = w + ((oc * in_channels + ic) * 9);
        const __global float* inbase = in + ic * (board * board);
        #pragma unroll
        for (int ky = 0; ky < 3; ky++) {
            const int yy = y + ky - 1;
            if (yy < 0 || yy >= board) continue;
            #pragma unroll
            for (int kx = 0; kx < 3; kx++) {
                const int xx = x + kx - 1;
                if (xx < 0 || xx >= board) continue;
                acc += inbase[yy * board + xx] * wbase[ky * 3 + kx];
            }
        }
    }
    out[idx] = acc;
}

__kernel void conv1x1(__global const float* in,
                      __global const float* w,
                      __global float* out,
                      int in_channels, int out_channels, int board) {
    const int idx = get_global_id(0);
    // Some drivers round global size up to a work-group multiple; clamp the
    // tail threads or they write out[idx] past the allocated buffer.
    if (idx >= out_channels * board * board) return;
    const int pos = idx % (board * board);
    const int oc = idx / (board * board);
    float acc = 0.0f;
    for (int ic = 0; ic < in_channels; ic++) {
        acc += in[ic * (board * board) + pos] * w[oc * in_channels + ic];
    }
    out[idx] = acc;
}

__kernel void bn_relu(__global float* x,
                      __global const float* mean,
                      __global const float* stddev,
                      int channels, int board) {
    const int idx = get_global_id(0);
    if (idx >= channels * board * board) return;
    const int c = idx / (board * board);
    x[idx] = max(0.0f, stddev[c] * (x[idx] - mean[c]));
}

__kernel void add_res(__global float* x, __global const float* res, int total) {
    const int idx = get_global_id(0);
    if (idx >= total) return;
    x[idx] += res[idx];
}
)";

OpenCL::OpenCL() = default;

OpenCL::~OpenCL() {
    if (m_k_conv3x3) clReleaseKernel(m_k_conv3x3);
    if (m_k_conv1x1) clReleaseKernel(m_k_conv1x1);
    if (m_k_bn_relu) clReleaseKernel(m_k_bn_relu);
    if (m_k_add_res) clReleaseKernel(m_k_add_res);
    if (m_program) clReleaseProgram(m_program);
    for (auto b : m_conv_w) {
        if (b) clReleaseMemObject(b);
    }
    for (auto b : m_bn_mean) {
        if (b) clReleaseMemObject(b);
    }
    for (auto b : m_bn_stddev) {
        if (b) clReleaseMemObject(b);
    }
    if (m_trunk_mean) clReleaseMemObject(m_trunk_mean);
    if (m_trunk_stddev) clReleaseMemObject(m_trunk_stddev);
    if (m_pol_w) clReleaseMemObject(m_pol_w);
    if (m_val_w) clReleaseMemObject(m_val_w);
    if (m_input) clReleaseMemObject(m_input);
    if (m_conv_out[0]) clReleaseMemObject(m_conv_out[0]);
    if (m_conv_out[1]) clReleaseMemObject(m_conv_out[1]);
    if (m_res) clReleaseMemObject(m_res);
    if (m_out_pol) clReleaseMemObject(m_out_pol);
    if (m_out_val) clReleaseMemObject(m_out_val);
    if (m_queue) clReleaseCommandQueue(m_queue);
    if (m_context) clReleaseContext(m_context);
}

void OpenCL::initialize(const int channels) {
    m_channels = channels;
    // 枚举所有平台的 GPU 设备 (扁平编号), 支持 --gpu 按编号选择。
    cl_uint num_platforms = 0;
    auto err = clGetPlatformIDs(0, nullptr, &num_platforms);
    if (err != CL_SUCCESS || num_platforms == 0) {
        throw std::runtime_error("OpenCL: no platforms found (err="
                                 + std::to_string(err) + ")");
    }
    std::vector<cl_platform_id> platforms(num_platforms);
    err = clGetPlatformIDs(num_platforms, platforms.data(), nullptr);
    if (err != CL_SUCCESS) {
        throw std::runtime_error("OpenCL: clGetPlatformIDs (query) failed (err="
                                 + std::to_string(err) + ")");
    }

    std::vector<cl_device_id> gpus;
    std::vector<cl_platform_id> gpu_platforms;
    for (const auto plat : platforms) {
        cl_uint num_devices = 0;
        if (clGetDeviceIDs(plat, CL_DEVICE_TYPE_GPU, 0, nullptr,
                           &num_devices) != CL_SUCCESS
            || num_devices == 0) {
            continue;
        }
        std::vector<cl_device_id> devices(num_devices);
        if (clGetDeviceIDs(plat, CL_DEVICE_TYPE_GPU, num_devices,
                           devices.data(), nullptr) != CL_SUCCESS) {
            continue;
        }
        for (const auto dev : devices) {
            gpu_platforms.push_back(plat);
            gpus.push_back(dev);
        }
    }
    if (gpus.empty()) {
        throw std::runtime_error("OpenCL: no GPU device available");
    }

    // 本后端为单设备实现; --gpu 取列表第一个 (多卡时提示)。
    size_t dev_index = 0;
    if (!cfg_gpus.empty()) {
        const auto requested = cfg_gpus[0];
        if (requested < 0 || static_cast<size_t>(requested) >= gpus.size()) {
            throw std::runtime_error(
                "OpenCL: --gpu " + std::to_string(requested)
                + " out of range (found " + std::to_string(gpus.size())
                + " GPU(s))");
        }
        dev_index = static_cast<size_t>(requested);
        if (cfg_gpus.size() > 1) {
            myprintf("OpenCL: single-device backend, using GPU %d only\n",
                     requested);
        }
    }
    m_platform = gpu_platforms[dev_index];
    m_device = gpus[dev_index];

    char dev_name[256] = {0};
    clGetDeviceInfo(m_device, CL_DEVICE_NAME, sizeof(dev_name), dev_name,
                    nullptr);
    myprintf("Initializing OpenCL device: %s\n", dev_name);

    m_context = clCreateContext(nullptr, 1, &m_device, nullptr, nullptr, &err);
    if (err != CL_SUCCESS) {
        throw std::runtime_error("OpenCL: failed to create context (err="
                                 + std::to_string(err) + ")");
    }
    // clCreateCommandQueueWithProperties is an OpenCL *2.0* entry point.
    // Platforms that only advertise CL 1.2 (older Intel iGPUs, some AMD and
    // vendor drivers) reject it with CL_INVALID_OPERATION / CL_INVALID_VALUE.
    // Without the fallback below, that error bubbles out of initialize() and
    // OpenCLScheduler silently downgrades the whole run to the CPU pipe —
    // i.e. the GPU backend would be permanently unusable on those devices.
    // Retry with the 1.0 entry point, which every platform implements.
    cl_queue_properties props[] = {CL_QUEUE_PROPERTIES, 0, 0};
    m_queue =
        clCreateCommandQueueWithProperties(m_context, m_device, props, &err);
    if (err != CL_SUCCESS || m_queue == nullptr) {
        if (m_queue != nullptr) {
            clReleaseCommandQueue(m_queue);
            m_queue = nullptr;
        }
        myprintf("OpenCL: clCreateCommandQueueWithProperties unavailable "
                 "(err=%d), retrying with the OpenCL 1.0 API\n", err);
        m_queue = clCreateCommandQueue(m_context, m_device, 0, &err);
    }
    if (err != CL_SUCCESS || m_queue == nullptr) {
        throw std::runtime_error("OpenCL: failed to create command queue (err="
                                 + std::to_string(err) + ")");
    }

    // 构建内核程序
    m_program =
        clCreateProgramWithSource(m_context, 1, &s_ocl_src, nullptr, &err);
    if (err != CL_SUCCESS) {
        throw std::runtime_error("OpenCL: failed to create program (err="
                                 + std::to_string(err) + ")");
    }
    err = clBuildProgram(m_program, 1, &m_device, "-cl-fast-relaxed-math",
                         nullptr, nullptr);
    if (err != CL_SUCCESS) {
        // 打印构建日志便于调试
        size_t log_size = 0;
        clGetProgramBuildInfo(m_program, m_device, CL_PROGRAM_BUILD_LOG, 0,
                              nullptr, &log_size);
        std::string log(log_size, '\0');
        clGetProgramBuildInfo(m_program, m_device, CL_PROGRAM_BUILD_LOG,
                              log_size, &log[0], nullptr);
        throw std::runtime_error("OpenCL: kernel build failed:\n" + log);
    }
    m_k_conv3x3 = clCreateKernel(m_program, "conv3x3", &err);
    if (err != CL_SUCCESS) {
        throw std::runtime_error("OpenCL: kernel conv3x3 not found");
    }
    m_k_conv1x1 = clCreateKernel(m_program, "conv1x1", &err);
    if (err != CL_SUCCESS) {
        throw std::runtime_error("OpenCL: kernel conv1x1 not found");
    }
    m_k_bn_relu = clCreateKernel(m_program, "bn_relu", &err);
    if (err != CL_SUCCESS) {
        throw std::runtime_error("OpenCL: kernel bn_relu not found");
    }
    m_k_add_res = clCreateKernel(m_program, "add_res", &err);
    if (err != CL_SUCCESS) {
        throw std::runtime_error("OpenCL: kernel add_res not found");
    }

    m_initialized = true;
}

cl_mem OpenCL::make_buffer(const size_t bytes, const void* data) {
    auto err = CL_SUCCESS;
    auto buf = clCreateBuffer(
        m_context,
        CL_MEM_READ_WRITE | (data ? CL_MEM_COPY_HOST_PTR : 0), bytes,
        const_cast<void*>(data), &err);
    if (err != CL_SUCCESS) {
        throw std::runtime_error("OpenCL: failed to allocate buffer (err="
                                 + std::to_string(err) + ")");
    }
    return buf;
}

void OpenCL::run_kernel(cl_kernel kernel, const size_t global) {
    auto err = clEnqueueNDRangeKernel(m_queue, kernel, 1, nullptr, &global,
                                      nullptr, 0, nullptr, nullptr);
    if (err != CL_SUCCESS) {
        throw std::runtime_error("OpenCL: kernel enqueue failed (err="
                                 + std::to_string(err) + ")");
    }
}

// 设置内核参数失败时必须报错: 内核会带着上一次的旧参数执行, 静默输出
// 错误结果 — 这是比崩溃更糟的失败模式。
static void set_kernel_arg(cl_kernel kernel, cl_uint idx, size_t size,
                           const void* value) {
    if (clSetKernelArg(kernel, idx, size, value) != CL_SUCCESS) {
        throw std::runtime_error("OpenCL: clSetKernelArg failed (arg "
                                 + std::to_string(idx) + ")");
    }
}

void OpenCL::push_weights(
    unsigned int /*filter_size*/, unsigned int /*channels*/,
    unsigned int /*outputs*/,
    std::shared_ptr<const ForwardPipeWeights> weights) {
    assert(m_initialized);

    m_weights = std::move(weights);

    m_input_has_bn = m_weights->m_input_has_bn;
    m_has_trunk = !m_weights->m_bn_trunk_means.empty();

    const auto C = m_channels;
    const auto N = NUM_INTERSECTIONS;

    // 输入 + 残差塔权重
    for (const auto& w : m_weights->m_conv_weights) {
        m_conv_w.emplace_back(make_buffer(w.size() * sizeof(float), w.data()));
    }
    // BN mean/stddev (已折叠 gamma/beta)
    for (const auto& v : m_weights->m_batchnorm_means) {
        m_bn_mean.emplace_back(make_buffer(v.size() * sizeof(float), v.data()));
    }
    for (const auto& v : m_weights->m_batchnorm_stddevs) {
        m_bn_stddev.emplace_back(
            make_buffer(v.size() * sizeof(float), v.data()));
    }
    // trunk BN
    if (m_has_trunk) {
        m_trunk_mean = make_buffer(m_weights->m_bn_trunk_means.size()
                                       * sizeof(float),
                                   m_weights->m_bn_trunk_means.data());
        m_trunk_stddev = make_buffer(m_weights->m_bn_trunk_stddevs.size()
                                         * sizeof(float),
                                     m_weights->m_bn_trunk_stddevs.data());
    }
    // 头部 1x1 权重
    m_pol_w = make_buffer(m_weights->m_conv_pol_w.size() * sizeof(float),
                          m_weights->m_conv_pol_w.data());
    m_val_w = make_buffer(m_weights->m_conv_val_w.size() * sizeof(float),
                          m_weights->m_conv_val_w.data());

    // 激活缓冲区
    m_input = make_buffer(static_cast<size_t>(Network::INPUT_CHANNELS) * N
                              * sizeof(float),
                          nullptr);
    m_conv_out[0] =
        make_buffer(static_cast<size_t>(C) * N * sizeof(float), nullptr);
    m_conv_out[1] =
        make_buffer(static_cast<size_t>(C) * N * sizeof(float), nullptr);
    m_res = make_buffer(static_cast<size_t>(C) * N * sizeof(float), nullptr);
    m_out_pol = make_buffer(static_cast<size_t>(Network::OUTPUTS_POLICY) * N
                                * sizeof(float),
                            nullptr);
    m_out_val = make_buffer(static_cast<size_t>(Network::OUTPUTS_VALUE) * N
                                * sizeof(float),
                            nullptr);
}

void OpenCL::conv3x3(cl_mem in, cl_mem w, cl_mem out, const int in_channels,
                     const int out_channels) {
    const auto board = BOARD_SIZE;
    auto arg = 0;
    set_kernel_arg(m_k_conv3x3, arg++, sizeof(in), &in);
    set_kernel_arg(m_k_conv3x3, arg++, sizeof(w), &w);
    set_kernel_arg(m_k_conv3x3, arg++, sizeof(out), &out);
    set_kernel_arg(m_k_conv3x3, arg++, sizeof(in_channels), &in_channels);
    set_kernel_arg(m_k_conv3x3, arg++, sizeof(out_channels), &out_channels);
    set_kernel_arg(m_k_conv3x3, arg++, sizeof(board), &board);
    run_kernel(m_k_conv3x3,
               static_cast<size_t>(out_channels) * NUM_INTERSECTIONS);
}

void OpenCL::conv1x1(cl_mem in, cl_mem w, cl_mem out, const int in_channels,
                     const int out_channels) {
    const auto board = BOARD_SIZE;
    auto arg = 0;
    set_kernel_arg(m_k_conv1x1, arg++, sizeof(in), &in);
    set_kernel_arg(m_k_conv1x1, arg++, sizeof(w), &w);
    set_kernel_arg(m_k_conv1x1, arg++, sizeof(out), &out);
    set_kernel_arg(m_k_conv1x1, arg++, sizeof(in_channels), &in_channels);
    set_kernel_arg(m_k_conv1x1, arg++, sizeof(out_channels), &out_channels);
    set_kernel_arg(m_k_conv1x1, arg++, sizeof(board), &board);
    run_kernel(m_k_conv1x1,
               static_cast<size_t>(out_channels) * NUM_INTERSECTIONS);
}

void OpenCL::bn_relu(cl_mem x, cl_mem mean, cl_mem stddev,
                     const int channels) {
    const auto board = BOARD_SIZE;
    auto arg = 0;
    set_kernel_arg(m_k_bn_relu, arg++, sizeof(x), &x);
    set_kernel_arg(m_k_bn_relu, arg++, sizeof(mean), &mean);
    set_kernel_arg(m_k_bn_relu, arg++, sizeof(stddev), &stddev);
    set_kernel_arg(m_k_bn_relu, arg++, sizeof(channels), &channels);
    set_kernel_arg(m_k_bn_relu, arg++, sizeof(board), &board);
    run_kernel(m_k_bn_relu,
               static_cast<size_t>(channels) * NUM_INTERSECTIONS);
}

void OpenCL::add_residual(cl_mem x, cl_mem res) {
    auto arg = 0;
    set_kernel_arg(m_k_add_res, arg++, sizeof(x), &x);
    set_kernel_arg(m_k_add_res, arg++, sizeof(res), &res);
    const auto total = static_cast<int>(m_channels) * NUM_INTERSECTIONS;
    set_kernel_arg(m_k_add_res, arg++, sizeof(total), &total);
    run_kernel(m_k_add_res,
               static_cast<size_t>(m_channels) * NUM_INTERSECTIONS);
}

void OpenCL::forward(const std::vector<float>& input,
                     std::vector<float>& output_pol,
                     std::vector<float>& output_val) {
    assert(m_initialized);
    // 搜索线程并发调用, 单命令队列需串行化。
    std::lock_guard<std::mutex> lock(m_mutex);

    const auto C = m_channels;
    const auto N = NUM_INTERSECTIONS;

    auto err = clEnqueueWriteBuffer(m_queue, m_input, CL_TRUE, 0,
                                    input.size() * sizeof(float),
                                    input.data(), 0, nullptr, nullptr);
    if (err != CL_SUCCESS) {
        throw std::runtime_error("OpenCL: input upload failed (err="
                                 + std::to_string(err) + ")");
    }

    // 输入卷积 + 输入 BN (有真实输入 BN 时)
    conv3x3(m_input, m_conv_w[0], m_conv_out[0], Network::INPUT_CHANNELS, C);
    // Same guards as CPUPipe::forward: a file with m_input_has_bn but no (or
    // wrong-sized) BN[0] means would index m_bn_mean[0] out of bounds here.
    // The stddev side is checked too (push_weights fills both vectors in
    // lockstep, so this is unreachable today — it keeps the two backends
    // symmetric and m_bn_stddev[0] below safe if they ever drift apart).
    if (m_input_has_bn && !m_bn_mean.empty() && !m_bn_stddev.empty()
        && !m_weights->m_batchnorm_means.empty()
        && !m_weights->m_batchnorm_stddevs.empty()
        && m_weights->m_batchnorm_means[0].size() == static_cast<size_t>(C)
        && m_weights->m_batchnorm_stddevs[0].size() == static_cast<size_t>(C)) {
        bn_relu(m_conv_out[0], m_bn_mean[0], m_bn_stddev[0], C);
    }

    // 调试开关: 每进程只查一次 getenv, 正常路径零额外开销。
    // (仅调试分支允许 GPU->CPU 回读同步, 正常路径不得追加。)
    static const bool ocl_debug = (std::getenv("OCL_DEBUG") != nullptr);
    if (ocl_debug) {
        auto dbg = std::vector<float>(input.size());
        clEnqueueReadBuffer(m_queue, m_input, CL_TRUE, 0,
                            dbg.size() * sizeof(float), dbg.data(), 0,
                            nullptr, nullptr);
        std::string planes;
        for (int c = 0; c < Network::INPUT_CHANNELS; c++) {
            int nz = 0;
            for (int i = 0; i < N; i++) {
                if (dbg[c * N + i] != 0.0f) nz++;
            }
            if (nz) planes += std::to_string(c) + ":" + std::to_string(nz) + " ";
        }
        myprintf("[OCL_DEBUG] input planes: %s\n", planes.c_str());

        auto dbg2 = std::vector<float>(static_cast<size_t>(C) * N);
        clEnqueueReadBuffer(m_queue, m_conv_out[0], CL_TRUE, 0,
                            dbg2.size() * sizeof(float), dbg2.data(), 0,
                            nullptr, nullptr);
        int nz2 = 0;
        for (const auto v : dbg2) {
            if (v != 0.0f) nz2++;
        }
        myprintf("[OCL_DEBUG] after input conv(+BN): nz=%d\n", nz2);
    }

    // 残差塔: BN+ReLU -> conv -> BN+ReLU -> conv -> +residual (无最后 ReLU)
    for (auto i = size_t{1}; i < m_conv_w.size(); i += 2) {
        // 保存残差
        err = clEnqueueCopyBuffer(m_queue, m_conv_out[0], m_res, 0, 0,
                                  static_cast<size_t>(C) * N * sizeof(float),
                                  0, nullptr, nullptr);
        if (err != CL_SUCCESS) {
            throw std::runtime_error("OpenCL: residual copy failed (err="
                                     + std::to_string(err) + ")");
        }
        bn_relu(m_conv_out[0], m_bn_mean[i], m_bn_stddev[i], C);
        conv3x3(m_conv_out[0], m_conv_w[i], m_conv_out[1], C, C);
        bn_relu(m_conv_out[1], m_bn_mean[i + 1], m_bn_stddev[i + 1], C);
        conv3x3(m_conv_out[1], m_conv_w[i + 1], m_conv_out[0], C, C);
        add_residual(m_conv_out[0], m_res);
    }

    // trunk BN + ReLU
    if (m_has_trunk) {
        bn_relu(m_conv_out[0], m_trunk_mean, m_trunk_stddev, C);
    }

    // 头部 1x1 卷积 (bias 已折叠为 0, 不传)
    conv1x1(m_conv_out[0], m_pol_w, m_out_pol, C, Network::OUTPUTS_POLICY);
    conv1x1(m_conv_out[0], m_val_w, m_out_val, C, Network::OUTPUTS_VALUE);

    output_pol.resize(Network::OUTPUTS_POLICY * N);
    output_val.resize(Network::OUTPUTS_VALUE * N);
    err = clEnqueueReadBuffer(m_queue, m_out_pol, CL_TRUE, 0,
                              output_pol.size() * sizeof(float),
                              output_pol.data(), 0, nullptr, nullptr);
    if (err != CL_SUCCESS) {
        throw std::runtime_error("OpenCL: policy readback failed (err="
                                 + std::to_string(err) + ")");
    }
    err = clEnqueueReadBuffer(m_queue, m_out_val, CL_TRUE, 0,
                              output_val.size() * sizeof(float),
                              output_val.data(), 0, nullptr, nullptr);
    if (err != CL_SUCCESS) {
        throw std::runtime_error("OpenCL: value readback failed (err="
                                 + std::to_string(err) + ")");
    }
}

void OpenCL::forward_batch(
    const std::vector<const std::vector<float>*>& inputs,
    std::vector<std::vector<float>>& output_pol,
    std::vector<std::vector<float>>& output_val) {
    // 批量路径未启用 (supports_batching() == false), 逐个前向。
    output_pol.clear();
    output_val.clear();
    for (const auto in : inputs) {
        std::vector<float> pol;
        std::vector<float> val;
        forward(*in, pol, val);
        output_pol.emplace_back(std::move(pol));
        output_val.emplace_back(std::move(val));
    }
}
