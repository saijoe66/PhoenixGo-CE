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

#include <algorithm>
#include <array>
#include <cassert>
#include <cctype>
#include <iterator>
#include <memory>
#include <string>
#include <vector>

#include "GameState.h"

#include "FastBoard.h"
#include "FastState.h"
#include "FullBoard.h"
#include "KoState.h"
#include "Network.h"
#include "UCTSearch.h"
#include "Zobrist.h"

void GameState::init_game(const int size, const float komi) {
    KoState::init_game(size, komi);

    m_game_history.clear();
    m_game_history.emplace_back(std::make_shared<KoState>(*this));

    m_timecontrol.reset_clocks();

    m_resigned = FastBoard::EMPTY;
    m_resign_movenum = -1;
    m_resigned_color = FastBoard::EMPTY;
}

void GameState::reset_game() {
    KoState::reset_game();

    m_game_history.clear();
    m_game_history.emplace_back(std::make_shared<KoState>(*this));

    m_timecontrol.reset_clocks();

    m_resigned = FastBoard::EMPTY;
    m_resign_movenum = -1;
    m_resigned_color = FastBoard::EMPTY;
}

bool GameState::forward_move() {
    if (m_game_history.size() > m_movenum + 1) {
        m_movenum++;
        *(static_cast<KoState*>(this)) = *m_game_history[m_movenum];
        // The resign flag lives on GameState, not in the snapshotted KoState,
        // so it has to be derived here too. Undo and rewind apply the same
        // rule; without it, undoing a resign and stepping forward again would
        // leave the engine thinking nobody ever resigned, restarting pondering
        // and keeping the auto-genmove loop alive.
        // Note: `==`, not `<`. After a resign the game can keep going, so
        // m_movenum = m_resign_movenum + 1 with m_resign_movenum unchanged.
        if (m_resign_movenum >= 0
            && static_cast<int>(m_movenum) == m_resign_movenum) {
            m_resigned = m_resigned_color;
        } else {
            m_resigned = FastBoard::EMPTY;
        }
        return true;
    } else {
        return false;
    }
}

bool GameState::undo_move() {
    if (m_movenum > 0) {
        m_movenum--;

        // this is not so nice, but it should work
        *(static_cast<KoState*>(this)) = *m_game_history[m_movenum];

        // The resign flag is not part of the snapshotted KoState, so it has to
        // be recomputed here from the persistent record. Deriving it from
        // m_movenum == m_resign_movenum (rather than only clearing it when we
        // step *before* the resign) also covers undoing from after a resign
        // that the game continued past: landing back exactly on the resign
        // movenum must restore the flag, landing anywhere else must clear it.
        // A `<` comparison would leave the flag set at m_resign_movenum + 1,
        // where it no longer applies.
        // m_resigned_color and m_resign_movenum are deliberately kept so that
        // forward_move() can restore the flag; they are overwritten by the
        // next resign and dropped by reset_game()/init_game().
        if (m_resign_movenum >= 0
            && static_cast<int>(m_movenum) == m_resign_movenum) {
            m_resigned = m_resigned_color;
        } else {
            m_resigned = FastBoard::EMPTY;
        }

        // This also restores hashes as they're part of state
        return true;
    } else {
        return false;
    }
}

void GameState::rewind() {
    *(static_cast<KoState*>(this)) = *m_game_history[0];
    m_movenum = 0;
    // Apply the same rule forward_move() uses, so a resign recorded exactly at
    // movenum 0 survives the rewind (we are standing on that position), while a
    // resign from a later movenum is cleared. A plain unconditional clear would
    // miss the movenum-0 case, and a `<` comparison would miss it too
    // (0 < 0 is false).
    // m_resign_movenum and m_resigned_color are kept on purpose: rewind() only
    // moves the cursor back, it does not drop m_game_history, so forward_move()
    // can still step up to the resign and restore the flag.
    if (m_resign_movenum >= 0 && m_resign_movenum == 0) {
        m_resigned = m_resigned_color;
    } else {
        m_resigned = FastBoard::EMPTY;
    }
}

void GameState::play_move(const int vertex) {
    play_move(get_to_move(), vertex);
}

void GameState::play_move(const int color, const int vertex) {
    if (vertex == FastBoard::RESIGN) {
        m_resigned = color;
        m_resigned_color = color;
        m_resign_movenum = m_movenum;
    } else {
        KoState::play_move(color, vertex);

        // A real move has just been played on top of the history. The resign
        // flag describes exactly one movenum, so it now has to be re-derived
        // for the position we landed on -- the same rule undo_move() and
        // forward_move() apply. Two distinct situations:
        //
        //   * the game CONTINUED past the resign (the usual one: genmove
        //     answered "resign", the controller kept playing anyway). The
        //     landing movenum is m_resign_movenum + 1, the flag no longer
        //     applies, but the RECORD must survive: history[m_resign_movenum]
        //     is still the resigned snapshot, so undo_move() landing back on
        //     that movenum has to restore the flag (and who_resigned / the
        //     SGF RE[] property still have to name the right color).
        //   * we undid first and are now REPLAYING onto the resigned movenum.
        //     The resize() below truncates history[m_resign_movenum] and the
        //     emplace_back() overwrites it with this real position, so the
        //     record itself is stale and must be dropped -- keeping it would
        //     resurrect a resign on a position nobody resigned on.
        //
        // The old condition (`m_resign_movenum >= m_movenum`) only caught the
        // second case: after a plain continue it is false (k >= k+1), which
        // left m_resigned stuck at the resigned color. Every
        // `if (!game.has_resigned()) search->ponder();` site then skipped
        // pondering for the rest of the game, the auto-genmove loop exited
        // after one more move, and who_resigned / SGFTree's RE[] reported a
        // resign that the game had walked away from.
        if (m_resign_movenum >= 0) {
            if (m_resign_movenum == static_cast<int>(m_movenum)) {
                m_resign_movenum = -1;
                m_resigned_color = FastBoard::EMPTY;
            }
            m_resigned = FastBoard::EMPTY;
        }
    }

    // cut off any leftover moves from navigating
    m_game_history.resize(m_movenum);
    m_game_history.emplace_back(std::make_shared<KoState>(*this));
}

bool GameState::play_textmove(std::string color, const std::string& vertex) {
    int who;
    // std::tolower takes an int that must be representable as unsigned char
    // (or EOF); a negative char (non-ASCII byte) is UB. Cast before calling.
    transform(cbegin(color), cend(color), begin(color),
              [](const unsigned char c) { return std::tolower(c); });
    if (color == "w" || color == "white") {
        who = FullBoard::WHITE;
    } else if (color == "b" || color == "black") {
        who = FullBoard::BLACK;
    } else {
        return false;
    }

    const auto move = board.text_to_move(vertex);
    // GTP spec (and PhoenixGo's GoState::Move -> IsLegal -> CHECK_EQ(ret, 0))
    // require an illegal move to be rejected, not silently played. Upstream
    // Leela Zero only checked "empty" here, so `play b <ko point>` retook a
    // ko illegally and `play b <suicide point>` was accepted — the board and
    // the move record then diverge (update_board's suicide branch removes the
    // stone again, but movenum/history/passes already advanced), silently
    // poisoning every later analyze/replay built on that game.
    //
    // Deliberately NOT routed through FastState::is_move_legal(): that also
    // consults cfg_analyze_tags, which would leak lz-analyze's avoid/allow
    // restrictions into the plain `play` command.
    //
    // Positional superko is not pre-checked here. Upstream PhoenixGo *does*
    // reject it at legality-check time (go_state.cc:339-358 queries
    // board_hash_states_ inside GetSensibleMove), but doing so here would
    // require playing the move and rolling back, and every in-tree caller
    // (GTP `play`, set_free_handicap) is a setup path where the search-side
    // KoState::superko() (UCTSearch.cpp:290, UCTNodeRoot.cpp:63-121) remains
    // the authority. See AGENT_NOTES.md 6.13.4.
    //
    // The simple-ko point bans only the ko LOSER (the opponent of whoever
    // just captured). play_move() ASSIGNS m_tomove = !color (see
    // FastState.cpp — assignment, not a flip), so the capturer is exactly
    // !board.get_to_move() and the loser is board.get_to_move(), even
    // after out-of-turn plays.
    // GTP allows a client to name a color: `play <capturer> <ko point>`
    // fills the capturer's own ko — a legal move under simple ko and
    // Tromp-Taylor (it adds a stone, repeating nothing) — so the ban must
    // not fire for who == !board.get_to_move(). The in-engine
    // is_move_legal keeps the
    // upstream color-blind form because every caller passes the side to
    // move, which is always the loser here.
    if (move == FastBoard::NO_VERTEX
        || (move != FastBoard::PASS && move != FastBoard::RESIGN
            && (board.get_state(move) != FastBoard::EMPTY
                || (move == m_komove && who == board.get_to_move())
                || board.is_suicide(move, who)))) {
        return false;
    }

    set_to_move(who);
    play_move(move);

    return true;
}

void GameState::stop_clock(const int color) {
    m_timecontrol.stop(color);
}

void GameState::start_clock(const int color) {
    m_timecontrol.start(color);
}

std::string GameState::state_to_string() const {
    return FastState::state_to_string();
}

void GameState::display_state() {
    FastState::display_state();

    m_timecontrol.display_times();
}

int GameState::who_resigned() const {
    return m_resigned;
}

bool GameState::has_resigned() const {
    return m_resigned != FastBoard::EMPTY;
}

const TimeControl& GameState::get_timecontrol() const {
    return m_timecontrol;
}

void GameState::set_timecontrol(const TimeControl& timecontrol) {
    m_timecontrol = timecontrol;
}

void GameState::set_timecontrol(const int maintime, const int byotime,
                                const int byostones, const int byoperiods) {
    TimeControl timecontrol(maintime, byotime, byostones, byoperiods);

    m_timecontrol = timecontrol;
}

void GameState::adjust_time(const int color, const int time, const int stones) {
    m_timecontrol.adjust_time(color, time, stones);
}

void GameState::anchor_game_history() {
    // handicap moves don't count in game history
    m_movenum = 0;
    m_game_history.clear();
    m_game_history.emplace_back(std::make_shared<KoState>(*this));

    // The resign record points into m_game_history, which anchor just
    // rebuilt: whatever it named belongs to a purged game and must not leak
    // into the anchored one (a stale m_resigned makes who_resigned()/SGF
    // RE[] report a resignation from the previous game and skips every
    // `if (!game.has_resigned()) search->ponder()` guard). reset_game()/
    // init_game() drop it the same way; the GameState(const KoState*) ctor
    // path gets here with the record still at its fresh defaults, so this
    // is a no-op there.
    m_resigned = FastBoard::EMPTY;
    m_resign_movenum = -1;
    m_resigned_color = FastBoard::EMPTY;
}

int GameState::set_fixed_handicap(const int handicap,
                                 std::vector<int>* placed_vertices) {
    if (!valid_handicap(handicap)) {
        // Not a legal count for this board size: nothing was placed.
        return -1;
    }

    // The handicap count before this call, so the stones placed below are
    // ACCUMULATED onto it -- matching set_free_handicap's per-stone
    // `set_handicap(get_handicap() + 1)` (GTP.cpp) and place_free_handicap's
    // `set_handicap(orghandicap + placed_total)`. GTP does not require an
    // empty board, so a second fixed_handicap -- or one issued after
    // set_free_handicap / place_free_handicap / loadsgf with HA -- must not
    // silently drop the earlier stones from the count: final_score() =
    // area_score(komi + handicap) and should_resign's handicap divisor both
    // read it. After clear_board/init_game m_handicap is 0, so the normal
    // single-call flow is bit-for-bit unchanged.
    const int orghandicap = get_handicap();

    int board_size = board.get_boardsize();
    int high = board_size >= 13 ? 3 : 2;
    int mid = board_size / 2;

    int low = board_size - 1 - high;

    // GTP does not require the board to be empty before fixed_handicap, and
    // FastState::play_move() does not re-check legality. Playing onto an
    // occupied point drives FullBoard::update_board() through a stone that is
    // already in the union-find ring and the free-point table and corrupts
    // both (and in a Release build, where the EMPTY assert in
    // FullBoard::update_board is compiled out, writes out of m_empty). Skip
    // such points and record the number of stones actually placed.
    auto place = [&](int x, int y) -> int {
        const auto vertex = board.get_vertex(x, y);
        // Full legality — the same three checks play_textmove() applies, and
        // for the same reason NOT routed through is_move_legal(): that also
        // consults cfg_analyze_tags, which must not leak into a setup path.
        // update_board() does not re-check, and on a NON-empty board a
        // standard handicap point can be either:
        //   * a suicide point (surrounded by live enemy stones): the stone is
        //     played and immediately removed again by update_board's suicide
        //     branch, yet this lambda still counts it — set_handicap() and
        //     final_score() (komi + handicap) inflate by one, and the GTP
        //     response lists a stone that is not on the board;
        //   * the simple-ko point (m_komove): an illegal recapture in setup.
        // On an empty board neither can happen (m_komove is NO_VERTEX there
        // and every standard point has empty neighbours), so the normal
        // fixed_handicap flow is bit-for-bit unchanged.
        if (board.get_state(vertex) != FastBoard::EMPTY
            || vertex == m_komove
            || board.is_suicide(vertex, FastBoard::BLACK)) {
            return 0;
        }
        play_move(FastBoard::BLACK, vertex);
        if (placed_vertices != nullptr) {
            placed_vertices->push_back(vertex);
        }
        return 1;
    };
    int placed = 0;

    if (handicap >= 2) {
        placed += place(low, low) + place(high, high);
    }

    if (handicap >= 3) {
        placed += place(high, low);
    }

    if (handicap >= 4) {
        placed += place(low, high);
    }

    if (handicap >= 5 && handicap % 2 == 1) {
        placed += place(mid, mid);
    }

    if (handicap >= 6) {
        placed += place(low, mid) + place(high, mid);
    }

    if (handicap >= 8) {
        placed += place(mid, low) + place(mid, high);
    }

    board.set_to_move(FastBoard::WHITE);

    if (placed == 0) {
        // Nothing was played, so play_move()'s per-move resets never ran and
        // the previous game's end-of-game scalars would leak into the anchored
        // game: a stale m_passes (2 after a double pass) makes create_children
        // treat every node as terminal, so the first genmove of the new game
        // returns PASS on a non-terminal board; a stale m_komove forbids one
        // vertex; a stale m_lastmove mislabels the display. set_passes(0)
        // goes through the setter that maintains the zobrist pass component,
        // and the komove reset applies the same XOR pair play_move() uses, so
        // the m_hash == calc_hash(komove) ^ pass-terms identity still holds.
        set_passes(0);
        board.m_hash ^= Zobrist::zobrist_ko[m_komove];
        m_komove = FastBoard::NO_VERTEX;
        board.m_hash ^= Zobrist::zobrist_ko[m_komove];
        m_lastmove = FastBoard::NO_VERTEX;
    }

    // Accumulate, never overwrite: see orghandicap above. Set BEFORE the
    // anchor: the snapshot carries m_handicap (FastState.h:79), and a stale
    // count in m_game_history[0] is what rewind()-based SGF save reads when
    // writing HA (SGFTree.cpp) — a reload would then silently lose the
    // handicap (white's resign threshold divisor and area_score's bonus).
    set_handicap(orghandicap + placed);
    anchor_game_history();

    return placed;
}

int GameState::set_fixed_handicap_2(const int handicap,
                                    std::vector<int>* placed_vertices) {
    int board_size = board.get_boardsize();
    int low = board_size >= 13 ? 3 : 2;
    int mid = board_size / 2;
    int high = board_size - 1 - low;

    // Grid placement. On 19x19 the spacing starts at 3 (5x5 grid); on
    // smaller boards (high - mid) / 2 collapses below 3, so clamp it to 3
    // to keep the function useful on 13x13 and below (13x13: 3x3 grid,
    // 9x9: 2x2, 7x7: 1 point) instead of silently placing nothing.
    // BOARD_SIZE is fixed at 19 (config.h) and SGFTree::populate_states
    // rejects every other size, so (high - mid) / 2 <= 3 on every reachable
    // board: the halving below can never start a second, finer pass and this
    // loop runs exactly one coarse 3-spaced grid. The multi-resolution shape
    // is upstream LZ parity, not a working refinement -- do not "fix" it by
    // removing the halving without re-deriving it for a variable board size.
    int interval = std::max((high - mid) / 2, 3);
    int placed = 0;

    while (interval >= 3) {
        for (int i = low; i <= high; i += interval) {
            for (int j = low; j <= high; j += interval) {
                if (placed >= handicap) return placed;
                if (board.get_state(i - 1, j - 1) != FastBoard::EMPTY) continue;
                if (board.get_state(i - 1, j) != FastBoard::EMPTY) continue;
                if (board.get_state(i - 1, j + 1) != FastBoard::EMPTY) continue;
                if (board.get_state(i, j - 1) != FastBoard::EMPTY) continue;
                if (board.get_state(i, j) != FastBoard::EMPTY) continue;
                if (board.get_state(i, j + 1) != FastBoard::EMPTY) continue;
                if (board.get_state(i + 1, j - 1) != FastBoard::EMPTY) continue;
                if (board.get_state(i + 1, j) != FastBoard::EMPTY) continue;
                if (board.get_state(i + 1, j + 1) != FastBoard::EMPTY) continue;
                play_move(FastBoard::BLACK, board.get_vertex(i, j));
                if (placed_vertices != nullptr) {
                    placed_vertices->push_back(board.get_vertex(i, j));
                }
                placed++;
            }
        }
        interval = interval / 2;
    }

    return placed;
}

bool GameState::valid_handicap(const int handicap) {
    int board_size = board.get_boardsize();

    if (handicap < 2 || handicap > 9) {
        return false;
    }
    if (board_size % 2 == 0 && handicap > 4) {
        return false;
    }
    if (board_size == 7 && handicap > 4) {
        return false;
    }
    if (board_size < 7 && handicap > 0) {
        return false;
    }

    return true;
}

void GameState::place_free_handicap(int stones, Network& network,
                                    std::vector<int>* placed_vertices) {
    int limit = board.get_boardsize() * board.get_boardsize();
    if (stones > limit / 2) {
        stones = limit / 2;
    }

    int orgstones = stones;

    // The handicap count before this call. set_fixed_handicap() below sets it
    // as a side effect of placing the standard stones, so the final value has
    // to be computed from this baseline rather than from get_handicap() at the
    // end (which would already include this call's fixed stones).
    const int orghandicap = get_handicap();

    // set_fixed_handicap returns -1 for sizes where valid_handicap rejects the
    // count (even boards, 7x7 with > 4 stones). Instead of skipping the fixed
    // placement entirely, fall back to the largest count this board actually
    // accepts (7x7 with 9 stones first places the standard 4-point handicap,
    // even boards place up to 4). Track the number of stones REALLY placed:
    // set_fixed_handicap skips occupied points, so on a non-empty board the
    // request count overstates what landed on the board.
    int fixplace = std::min(9, stones);
    int placed_fixed_count = 0;
    int placed_total = 0;
    while (fixplace > 0) {
        const auto placed_fixed = set_fixed_handicap(fixplace, placed_vertices);
        if (placed_fixed >= 0) {
            placed_fixed_count = placed_fixed;
            placed_total = placed_fixed;
            break;
        }
        --fixplace;
    }
    // Deduct the stones that REALLY landed, not the requested count:
    // set_fixed_handicap skips occupied / suicidal / ko points (see its
    // comment), so on a non-empty board `fixplace` overstates what is now on
    // the board and the grid/search stages below would place fewer stones
    // than the caller asked for (e.g. `play b q16` then
    // `place_free_handicap 9` used to place only 8). On an empty board every
    // standard point is playable, so placed_fixed_count == fixplace and this
    // is bit-for-bit the old behaviour.
    stones -= placed_fixed_count;

    const auto placed_grid = set_fixed_handicap_2(stones, placed_vertices);
    stones -= placed_grid;
    placed_total += placed_grid;

    for (int i = 0; i < stones; i++) {
        auto search = std::make_unique<UCTSearch>(*this, network);
        auto move = search->think(FastBoard::BLACK,
                                  UCTSearch::NOPASS | UCTSearch::NORESIGN);
        // NOPASS still returns PASS when passing is the only option (or a
        // stale resign sneaks through despite NORESIGN); neither can be a
        // handicap stone, so substitute any legal empty point instead.
        if (move == FastBoard::PASS || move == FastBoard::RESIGN) {
            move = FastBoard::NO_VERTEX;
            const auto bsize = board.get_boardsize();
            for (auto y = 0; y < bsize && move == FastBoard::NO_VERTEX; y++) {
                for (auto x = 0; x < bsize; x++) {
                    const auto v = board.get_vertex(x, y);
                    if (is_move_legal(FastBoard::BLACK, v)) {
                        move = v;
                        break;
                    }
                }
            }
        }
        if (move == FastBoard::NO_VERTEX) {
            // No legal point left; cannot place the remaining stones. Skip
            // play_move: NO_VERTEX == 0 is a border cell, and playing it
            // would corrupt the board (out-of-bounds neighbor updates).
            break;
        }
        play_move(FastBoard::BLACK, move);
        if (placed_vertices != nullptr) {
            placed_vertices->push_back(move);
        }
        placed_total++;
    }

    if (orgstones) {
        board.set_to_move(FastBoard::WHITE);
    } else {
        board.set_to_move(FastBoard::BLACK);
    }

    if (placed_total == 0) {
        // Same stale-scalar hazard as set_fixed_handicap's placed==0 branch,
        // and also covers the path where every set_fixed_handicap attempt was
        // rejected by valid_handicap before reaching that branch. Idempotent:
        // if the inner branch already ran, every line here is a no-op
        // (passes already 0, komove already NO_VERTEX, both toggles cancel).
        set_passes(0);
        board.m_hash ^= Zobrist::zobrist_ko[m_komove];
        m_komove = FastBoard::NO_VERTEX;
        board.m_hash ^= Zobrist::zobrist_ko[m_komove];
        m_lastmove = FastBoard::NO_VERTEX;
    }

    // The handicap must equal the handicap stones on the board, not just the
    // ones this call placed: final_score() = area_score(komi + handicap) and
    // should_resign's handicap divisor both read it. Accumulate like
    // set_free_handicap does, so a second place_free_handicap (or one issued
    // after fixed_handicap / set_free_handicap) does not silently drop the
    // earlier stones from the count. Set BEFORE the anchor (same reason as
    // set_fixed_handicap above): the snapshot carries m_handicap, and SGF
    // save writes HA from the rewind()-restored anchor state.
    set_handicap(orghandicap + placed_total);
    anchor_game_history();
}

const FullBoard& GameState::get_past_board(const int moves_ago) const {
    assert(moves_ago >= 0 && (unsigned)moves_ago <= m_movenum);
    assert(m_movenum + 1 <= m_game_history.size());
    return m_game_history[m_movenum - moves_ago]->board;
}

const std::vector<std::shared_ptr<const KoState>>&
GameState::get_game_history() const {
    return m_game_history;
}
