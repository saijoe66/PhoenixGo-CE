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

#include <boost/filesystem.hpp>
#include <boost/math/distributions/students_t.hpp>
#include <cstdarg>
#include <cstdio>
#include <mutex>

#include "Utils.h"

#ifdef _WIN32
#include <windows.h>
#else
#include <pwd.h>
#include <sys/select.h>
#include <sys/types.h>
#include <unistd.h>
#endif

#include "GTP.h"

Utils::ThreadPool thread_pool;

auto constexpr z_entries = 1000;
std::array<float, z_entries> z_lookup;

void Utils::create_z_table() {
    for (auto i = 1; i < z_entries + 1; i++) {
        boost::math::students_t dist(i);
        auto z =
            boost::math::quantile(boost::math::complement(dist, cfg_ci_alpha));
        z_lookup[i - 1] = z;
    }
}

float Utils::cached_t_quantile(const int v) {
    if (v < 1) {
        return z_lookup[0];
    }
    if (v < z_entries) {
        return z_lookup[v - 1];
    }
    // z approaches constant when v is high enough.
    // With default lookup table size the function is flat enough that we
    // can just return the last entry for all v bigger than it.
    return z_lookup[z_entries - 1];
}

bool Utils::input_pending() {
#ifdef HAVE_SELECT
    fd_set read_fds;
    FD_ZERO(&read_fds);
    FD_SET(0, &read_fds);
    struct timeval timeout{0, 0};
    select(1, &read_fds, nullptr, nullptr, &timeout);
    return FD_ISSET(0, &read_fds);
#else
    static int init = 0, pipe;
    static HANDLE inh = INVALID_HANDLE_VALUE;
    DWORD dw;

    if (!init) {
        init = 1;
        inh = GetStdHandle(STD_INPUT_HANDLE);
        if (inh == INVALID_HANDLE_VALUE || inh == nullptr) {
            // No valid stdin handle; pretend input is pending so loops exit.
            return true;
        }
        pipe = !GetConsoleMode(inh, &dw);
        if (!pipe) {
            SetConsoleMode(inh,
                           dw & ~(ENABLE_MOUSE_INPUT | ENABLE_WINDOW_INPUT));
            FlushConsoleInputBuffer(inh);
        }
    }

    if (inh == INVALID_HANDLE_VALUE || inh == nullptr) {
        return true;
    }

    if (pipe) {
        if (!PeekNamedPipe(inh, nullptr, 0, nullptr, &dw, nullptr)) {
            // Pipe broken or not a named pipe; treat as input available.
            return true;
        }
        return dw != 0;
    } else {
        if (!GetNumberOfConsoleInputEvents(inh, &dw)) {
            // Console input handle gone; treat as input available.
            return true;
        }
        // `> 1`, not `!= 0` like the pipe branch above: init disabled mouse
        // and window events (SetConsoleMode), leaving only keyboard records,
        // and Windows enqueues two records per keystroke (down + up) -- so dw
        // is always even and `> 1` is equivalent to `> 0` here. Registered
        // R35; do not "simplify" without re-deriving the parity.
        return dw > 1;
    }
    return false;
#endif
}

static std::mutex IOmutex;

static void myprintf_base(const char* const fmt, va_list ap) {
    va_list ap2;
    va_copy(ap2, ap);

    vfprintf(stderr, fmt, ap);

    if (cfg_logfile_handle) {
        std::lock_guard<std::mutex> lock(IOmutex);
        vfprintf(cfg_logfile_handle, fmt, ap2);
    }
    va_end(ap2);
}

void Utils::myprintf(const char* const fmt, ...) {
    if (cfg_quiet) {
        return;
    }

    va_list ap;
    va_start(ap, fmt);
    myprintf_base(fmt, ap);
    va_end(ap);
}

void Utils::myprintf_error(const char* const fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    myprintf_base(fmt, ap);
    va_end(ap);
}

static void gtp_fprintf(FILE* const file, const std::string& prefix,
                        const char* const fmt, va_list ap) {
    // Render the body into a string first so an EMPTY response can omit the
    // separator space. PhoenixGo (mcts/mcts_main.cc:287-294) writes
    // "?="[succ] + id + " " + output only when output is non-empty, so an
    // accepted command with no payload is "=\n\n" / "=17\n\n". The old
    // unconditional "%s " produced "= \n\n" / "=17 \n\n" for the ~48 empty
    // responses (play, quit, boardsize, every setoption success, ...) — one
    // stray byte per frame, and inconsistent with this repo's own stated
    // convention at GTP.cpp:1423 ("A GTP no-id command must answer = alone").
    // Two-pass vsnprintf: the sizing pass consumes a copy of the list.
    va_list ap_size;
    va_copy(ap_size, ap);
    const auto needed = std::vsnprintf(nullptr, 0, fmt, ap_size);
    va_end(ap_size);
    if (needed < 0) {
        // Formatting error: emit the bare frame rather than garbage.
        fprintf(file, "%s\n\n", prefix.c_str());
        return;
    }
    std::string body(static_cast<size_t>(needed), '\0');
    // C++17: std::string::data() returns a writable char*.
    std::vsnprintf(body.data(), body.size() + 1, fmt, ap);
    if (body.empty()) {
        fprintf(file, "%s\n\n", prefix.c_str());
    } else {
        fprintf(file, "%s %s\n\n", prefix.c_str(), body.c_str());
    }
}

static void gtp_base_printf(const int id, std::string prefix,
                            const char* const fmt, va_list ap) {
    if (id != -1) {
        prefix += std::to_string(id);
    }
    // vfprintf consumes the va_list; re-using it for the logfile write is UB
    // (the second call reads an already-advanced list). Match myprintf_base:
    // va_copy a fresh list BEFORE the first consumer runs — a copy made after
    // gtp_fprintf captures the consumed state and the logfile write reads
    // garbage arguments (wrong numbers, or a garbage %s pointer).
    va_list ap2;
    va_copy(ap2, ap);
    gtp_fprintf(stdout, prefix, fmt, ap);
    if (cfg_logfile_handle) {
        std::lock_guard<std::mutex> lock(IOmutex);
        gtp_fprintf(cfg_logfile_handle, prefix, fmt, ap2);
    }
    va_end(ap2);
}

void Utils::gtp_printf(const int id, const char* const fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    gtp_base_printf(id, "=", fmt, ap);
    va_end(ap);
}

void Utils::gtp_printf_raw(const char* const fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vfprintf(stdout, fmt, ap);
    va_end(ap);

    if (cfg_logfile_handle) {
        std::lock_guard<std::mutex> lock(IOmutex);
        // va_start again on a fresh list: re-using the ended list is UB.
        va_list ap2;
        va_start(ap2, fmt);
        vfprintf(cfg_logfile_handle, fmt, ap2);
        va_end(ap2);
    }
}

void Utils::gtp_fail_printf(const int id, const char* const fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    gtp_base_printf(id, "?", fmt, ap);
    va_end(ap);
}

void Utils::flush_logfile() {
    if (cfg_logfile_handle) {
        std::lock_guard<std::mutex> lock(IOmutex);
        // fflush (not fclose/fopen): reopening the FILE* per command races
        // concurrent pondering-thread vfprintf() on the same handle — the
        // close/free window is a use-after-free / heap-corruption hazard.
        // Flushing under the lock is race-free and keeps the same handle.
        std::fflush(cfg_logfile_handle);
    }
}

void Utils::log_input(const std::string& input) {
    if (cfg_logfile_handle) {
        std::lock_guard<std::mutex> lock(IOmutex);
        fprintf(cfg_logfile_handle, ">>%s\n", input.c_str());
    }
}

size_t Utils::ceilMultiple(const size_t a, const size_t b) {
    // Guard b==0: a % 0 is undefined behavior (integer divide by zero).
    // Currently unused, but keep it safe rather than a latent SIGFPE.
    if (b == 0) {
        return a;
    }
    if (a % b == 0) {
        return a;
    }

    auto ret = a + (b - a % b);
    return ret;
}

std::string Utils::leelaz_file(const std::string& file) {
#if defined(_WIN32) || defined(__ANDROID__)
    boost::filesystem::path dir(boost::filesystem::current_path());
#else
    // https://stackoverflow.com/a/26696759
    const char* homedir;
    if ((homedir = getenv("HOME")) == nullptr) {
        struct passwd* pwd;
        // NOLINTNEXTLINE(runtime/threadsafe_fn)
        if ((pwd = getpwuid(getuid())) == nullptr) {
            return std::string();
        }
        homedir = pwd->pw_dir;
    }
    boost::filesystem::path dir(homedir);
    dir /= ".local/share/leela-zero";
#endif
    boost::filesystem::create_directories(dir);
    dir /= file;
    return dir.string();
}
