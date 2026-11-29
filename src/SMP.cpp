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

#include <cassert>
#include <thread>

#include "SMP.h"

SMP::Mutex::Mutex() {
    m_lock = false;
}

SMP::Lock::Lock(Mutex& m) {
    m_mutex = &m;
    lock();
}

void SMP::Lock::lock() {
    assert(!m_owns_lock);
    // Test and Test-and-Set reduces memory contention
    // However, just trying to Test-and-Set first improves performance in almost
    // all cases
    while (m_mutex->m_lock.exchange(true, std::memory_order_acquire)) {
        while (m_mutex->m_lock.load(std::memory_order_relaxed)) {}
    }
    m_owns_lock = true;
}

void SMP::Lock::unlock() {
    assert(m_owns_lock);
    auto lock_held = m_mutex->m_lock.exchange(false, std::memory_order_release);

    // If this fails it means we are unlocking an unlocked lock
#ifdef NDEBUG
    (void)lock_held;
#else
    assert(lock_held);
#endif
    m_owns_lock = false;
}

SMP::Lock::~Lock() {
    // If we don't claim to hold the lock,
    // don't bother trying to unlock in the destructor.
    if (m_owns_lock) {
        unlock();
    }
}

size_t SMP::get_num_cpus() {
    // std::thread::hardware_concurrency() is allowed to return 0 when the
    // value is "not computable or well defined" (it really happens in
    // containers and restricted environments). calculate_thread_count_cpu()
    // copies this straight into cfg_num_threads, and a ThreadPool created
    // with 0 workers never runs a queued task: ThreadGroup::wait_all() then
    // blocks forever on future.get() — UCTSearch::advance_to_new_rootstate()
    // uses ThreadGroup for the lazy delete of the old root, so the engine
    // deadlocks on the second move (or on exit). Report at least one CPU so
    // the pool always has a worker.
    const auto cpus = std::thread::hardware_concurrency();
    return cpus == 0 ? size_t{1} : static_cast<size_t>(cpus);
}
