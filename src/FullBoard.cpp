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
#include <array>
#include <cassert>

#include "FullBoard.h"

#include "Network.h"
#include "Utils.h"
#include "Zobrist.h"

using namespace Utils;

namespace {
// zobrist_pris has NUM_VERTICES*2 entries (882 on 19x19), indexed by the
// running prisoner count. Nothing clamps that count, so a game with more
// captures of one color than the table holds would read out of bounds. Such
// games are reachable in principle: GTP `play`/SGF replay do no positional
// superko precheck, and even self-play can sustain capture-heavy sequences,
// so sustained capture cycles can push one color past the cap.
// Clamp to the last entry. Beyond the cap the pris hash component simply
// stops changing: the incremental toggle in update_board() and the
// from-scratch calc_hash()/calc_symmetry_hash() use the identical clamp, so
// their equality invariant (m_hash == calc_hash(komove) ^ pass terms) still
// holds for any prisoner count. Within bounds the index is unchanged, so
// normal games hash exactly as before.
int pris_index(int prisoners) {
    return std::min(prisoners,
                    static_cast<int>(FastBoard::NUM_VERTICES) * 2 - 1);
}
}

int FullBoard::remove_string(const int i) {
    int pos = i;
    int removed = 0;
    int color = m_state[i];

    do {
        m_hash    ^= Zobrist::zobrist[m_state[pos]][pos];
        m_ko_hash ^= Zobrist::zobrist[m_state[pos]][pos];

        m_state[pos] = EMPTY;
        m_parent[pos] = NUM_VERTICES;

        remove_neighbour(pos, color);

        m_empty_idx[pos] = m_empty_cnt;
        m_empty[m_empty_cnt] = pos;
        m_empty_cnt++;

        m_hash    ^= Zobrist::zobrist[m_state[pos]][pos];
        m_ko_hash ^= Zobrist::zobrist[m_state[pos]][pos];

        removed++;
        pos = m_next[pos];
    } while (pos != i);

    return removed;
}

std::uint64_t FullBoard::calc_ko_hash() const {
    auto res = Zobrist::zobrist_empty;

    for (auto i = 0; i < m_numvertices; i++) {
        if (m_state[i] != INVAL) {
            res ^= Zobrist::zobrist[m_state[i]][i];
        }
    }

    /* Tromp-Taylor has positional superko */
    return res;
}

template <class Function>
std::uint64_t FullBoard::calc_hash(const int komove, Function transform) const {
    auto res = Zobrist::zobrist_empty;

    for (auto i = 0; i < m_numvertices; i++) {
        if (m_state[i] != INVAL) {
            res ^= Zobrist::zobrist[m_state[i]][transform(i)];
        }
    }

    /* prisoner hashing is rule set dependent */
    res ^= Zobrist::zobrist_pris[0][pris_index(m_prisoners[0])];
    res ^= Zobrist::zobrist_pris[1][pris_index(m_prisoners[1])];

    if (m_tomove == BLACK) {
        res ^= Zobrist::zobrist_blacktomove;
    }

    res ^= Zobrist::zobrist_ko[transform(komove)];

    return res;
}

std::uint64_t FullBoard::calc_hash(const int komove) const {
    return calc_hash(komove, [](const auto vertex) { return vertex; });
}

std::uint64_t FullBoard::calc_symmetry_hash(const int komove,
                                            const int symmetry) const {
    return calc_hash(komove, [this, symmetry](const auto vertex) {
        if (vertex == NO_VERTEX) {
            return NO_VERTEX;
        } else {
            const auto newvtx =
                Network::get_symmetry(get_xy(vertex), symmetry, m_boardsize);
            return get_vertex(newvtx.first, newvtx.second);
        }
    });
}

std::uint64_t FullBoard::get_hash() const {
    return m_hash;
}

std::uint64_t FullBoard::get_ko_hash() const {
    return m_ko_hash;
}

void FullBoard::set_to_move(const int tomove) {
    if (m_tomove != tomove) {
        m_hash ^= Zobrist::zobrist_blacktomove;
    }
    FastBoard::set_to_move(tomove);
}

int FullBoard::update_board(const int color, const int i) {
    assert(i != FastBoard::PASS);
    assert(m_state[i] == EMPTY);

    m_hash ^= Zobrist::zobrist[m_state[i]][i];
    m_ko_hash ^= Zobrist::zobrist[m_state[i]][i];

    m_state[i] = vertex_t(color);
    m_next[i] = i;
    m_parent[i] = i;
    m_libs[i] = count_pliberties(i);
    m_stones[i] = 1;

    m_hash ^= Zobrist::zobrist[m_state[i]][i];
    m_ko_hash ^= Zobrist::zobrist[m_state[i]][i];

    /* update neighbor liberties (they all lose 1) */
    add_neighbour(i, color);

    auto captured_stones = 0;
    // Initialized so the ko test below never reads an indeterminate value.
    // It is only meaningful when captured_stones == 1, which is exactly when
    // remove_string() has just assigned it.
    int captured_vtx = FastBoard::NO_VERTEX;

    for (int k = 0; k < 4; k++) {
        int ai = i + m_dirs[k];

        if (m_state[ai] == !color) {
            if (m_libs[m_parent[ai]] <= 0) {
                int this_captured = remove_string(ai);
                captured_vtx = ai;
                captured_stones += this_captured;
            }
        } else if (m_state[ai] == color) {
            int ip = m_parent[i];
            int aip = m_parent[ai];

            if (ip != aip) {
                if (m_stones[ip] >= m_stones[aip]) {
                    merge_strings(ip, aip);
                } else {
                    merge_strings(aip, ip);
                }
            }
        }
    }

    m_hash ^= Zobrist::zobrist_pris[color][pris_index(m_prisoners[color])];
    m_prisoners[color] += captured_stones;
    m_hash ^= Zobrist::zobrist_pris[color][pris_index(m_prisoners[color])];

    /* move last vertex in list to our position */
    auto lastvertex = m_empty[--m_empty_cnt];
    m_empty_idx[lastvertex] = m_empty_idx[i];
    m_empty[m_empty_idx[i]] = lastvertex;

    /* check whether we still live (i.e. detect suicide) */
    if (m_libs[m_parent[i]] == 0) {
        assert(captured_stones == 0);
        remove_string(i);
    }

    /* check for possible simple ko */
    // PhoenixGo (common/go_state.cc:415-418) sets ko_position_ only when the
    // captured block is a single stone AND the newly played stone is a lone
    // stone with exactly one liberty (the captured point). Note that PG's
    // TryMove still declares `GoSize libCnt = GoComm::GOBOARD_SIZE`
    // (go_state.h:268) and every call site omits it, so the guard at
    // go_state.cc:557 (`if (blk.CountLiberty() >= libNeed) return cnt;`,
    // libNeed = 361) can never fire -- a block always occupies at least one
    // point, so it can never have 361 liberties. The liberty-set correction
    // at :560-568 therefore always runs, i.e. CountLiberty() at :416 is the
    // liberty count *after* the captured point has been merged into the new
    // block's liberty set, which is what m_libs[] holds here.
    // (The guard used to read `if (GOBOARD_SIZE != libCnt) return;`; the
    // reference tree has since rephrased it as the >= comparison above. Same
    // unreachability, same conclusion -- do not "re-derive" a divergence.)
    // Upstream Leela Zero's looser `captured_stones == 1 && eyeplay` also
    // fires when the played stone merged into a larger friendly string --
    // then the ko point is that string's only liberty, the opponent's
    // recapture there is perfectly legal, yet is_move_legal()/
    // play_textmove() reject it as a simple ko. Match PhoenixGo.
    if (captured_stones == 1
        && m_stones[m_parent[i]] == 1
        && m_libs[m_parent[i]] == 1) {
        assert(get_state(captured_vtx) == FastBoard::EMPTY
               && !is_suicide(captured_vtx, !color));
        return captured_vtx;
    }

    // No ko
    return NO_VERTEX;
}

void FullBoard::display_board(const int lastmove) {
    FastBoard::display_board(lastmove);

    myprintf("Hash: %llX Ko-Hash: %llX\n\n", get_hash(), get_ko_hash());
}

void FullBoard::reset_board(const int size) {
    FastBoard::reset_board(size);

    m_hash = calc_hash();
    m_ko_hash = calc_ko_hash();
}
