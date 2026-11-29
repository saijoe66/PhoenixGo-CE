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

#ifndef NNCACHE_H_INCLUDED
#define NNCACHE_H_INCLUDED

#include "config.h"

#include <array>
#include <atomic>
#include <deque>
#include <memory>
#include <mutex>
#include <unordered_map>

class NNCache {
public:
    // Maximum size of the cache in number of items.
    static constexpr int MAX_CACHE_COUNT = 150'000;

    // Minimum size of the cache in number of items.
    static constexpr int MIN_CACHE_COUNT = 6'000;

    struct Netresult {
        // 19x19 board positions
        std::array<float, NUM_INTERSECTIONS> policy;

        // pass
        float policy_pass;

        // winrate
        float winrate;

        Netresult() : policy_pass(0.0f), winrate(0.0f) {
            policy.fill(0.0f);
        }
    };

    struct Entry {
        Entry(const Netresult& r) : result(r) {}
        Netresult result; // ~ 1.4KiB
    };

    // shared_ptr (not unique_ptr) so a lookup can take the node out under the
    // lock and copy the payload outside of it: see NNCache::lookup.
    using EntryPtr = std::shared_ptr<const Entry>;

    static constexpr size_t ENTRY_SIZE = sizeof(Netresult)
                                         + sizeof(std::uint64_t)
                                         + sizeof(EntryPtr);

    NNCache(int size = MAX_CACHE_COUNT); // ~ 208MiB

    // Set a reasonable size gives max number of playouts
    void set_size_from_playouts(int max_playouts);

    // Resize NNCache
    void resize(int size);
    void clear();

    // Try and find an existing entry.
    bool lookup(std::uint64_t hash, Netresult& result);

    // Insert a new entry.
    void insert(std::uint64_t hash, const Netresult& result);

    // Return the hit rate ratio.
    std::pair<int, int> hit_rate() const {
        return {m_hits, m_lookups};
    }

    void dump_stats();

    // Return the estimated memory consumption of the cache.
    size_t get_estimated_size();

private:
    std::mutex m_mutex;

    size_t m_size;

    // Statistics. Atomic: read by hit_rate()/dump_stats() without the lock
    // while the search threads update them under m_mutex.
    std::atomic<int> m_hits{0};
    std::atomic<int> m_lookups{0};
    std::atomic<int> m_inserts{0};

    // Map from board hash to cached result (upstream once cached features
    // here too; this fork's Entry carries the result only).
    std::unordered_map<std::uint64_t, EntryPtr> m_cache;
    // Order entries were added to the map (same type as the map key; size_t
    // would truncate the hash on 32-bit builds and evict the wrong entry).
    std::deque<std::uint64_t> m_order;
};

#endif
