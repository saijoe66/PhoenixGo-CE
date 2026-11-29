/*
    This file is part of Leela Zero.
    Copyright (C) 2017-2019 Michael O and contributors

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

#include <functional>
#include <memory>

#include "NNCache.h"

#include "GTP.h"
#include "UCTSearch.h"
#include "Utils.h"

const int NNCache::MAX_CACHE_COUNT;
const int NNCache::MIN_CACHE_COUNT;
const size_t NNCache::ENTRY_SIZE;

NNCache::NNCache(const int size) : m_size(size) {}

bool NNCache::lookup(const std::uint64_t hash, Netresult& result) {
    // Copy the shared_ptr out under the lock, then copy the ~1.4 KiB
    // Netresult outside of it. Every NN evaluation probes the cache (and a
    // symmetry miss probes up to 8 times), so serialising the payload copy
    // behind one global mutex is the ceiling on multi-threaded search.
    // Taking a reference into the map and reading it unlocked would be a
    // use-after-free if another thread rehashed or evicted meanwhile; the
    // shared_ptr keeps the Entry alive until we are done with it.
    EntryPtr entry;
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        ++m_lookups;

        auto iter = m_cache.find(hash);
        if (iter == m_cache.end()) {
            return false; // Not found.
        }

        entry = iter->second;

        // Found it.
        ++m_hits;
    }

    result = entry->result;
    return true;
}

void NNCache::insert(const std::uint64_t hash, const Netresult& result) {
    std::lock_guard<std::mutex> lock(m_mutex);

    if (m_cache.find(hash) != m_cache.end()) {
        return; // Already in the cache.
    }

    m_cache.emplace(hash, std::make_shared<Entry>(result));
    m_order.push_back(hash);
    ++m_inserts;

    // If the cache is too large, remove the oldest entry.
    if (m_order.size() > m_size) {
        m_cache.erase(m_order.front());
        m_order.pop_front();
    }
}

void NNCache::resize(const int size) {
    std::lock_guard<std::mutex> lock(m_mutex);
    // Clamp negative sizes: a negative int would convert to a huge size_t
    // and the eviction loop below would never run (cache grows unbounded).
    m_size = std::max(size, 0);
    while (m_order.size() > m_size) {
        m_cache.erase(m_order.front());
        m_order.pop_front();
    }
}

void NNCache::clear() {
    std::lock_guard<std::mutex> lock(m_mutex);
    m_cache.clear();
    m_order.clear();
}

void NNCache::set_size_from_playouts(const int max_playouts) {
    // cache hits are generally from last several moves so setting cache
    // size based on playouts increases the hit rate while balancing memory
    // usage for low playout instances. 150'000 cache entries is ~208 MiB
    constexpr auto num_cache_moves = 3;
    auto max_playouts_per_move =
        std::min(max_playouts, UCTSearch::UNLIMITED_PLAYOUTS / num_cache_moves);
    auto max_size = num_cache_moves * max_playouts_per_move;
    max_size = std::min(MAX_CACHE_COUNT, std::max(MIN_CACHE_COUNT, max_size));
    resize(max_size);
}

void NNCache::dump_stats() {
    const auto hits = m_hits.load();
    const auto lookups = m_lookups.load();
    // m_cache is mutated under m_mutex by search threads; snapshot the size
    // under the lock (reading unordered_map::size() concurrently is a data
    // race). myprintf stays outside to keep the critical section tiny.
    size_t entries;
    {
        std::lock_guard<std::mutex> lock(m_mutex);
        entries = m_cache.size();
    }
    Utils::myprintf(
        "NNCache: %d/%d hits/lookups = %.1f%% hitrate, %d inserts, %zu size\n",
        hits, lookups, 100. * hits / (lookups + 1), m_inserts.load(),
        entries);
}

size_t NNCache::get_estimated_size() {
    // m_order is mutated by search threads under m_mutex; reading
    // std::deque::size() without the lock is a data race (and the size
    // can be torn). Hold the lock for a consistent snapshot.
    std::lock_guard<std::mutex> lock(m_mutex);
    return m_order.size() * NNCache::ENTRY_SIZE;
}
