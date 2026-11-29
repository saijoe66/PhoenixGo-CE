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
#include <bitset>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <memory>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <utility>

#include "Training.h"

#include "FastBoard.h"
#include "FullBoard.h"
#include "GTP.h"
#include "GameState.h"
#include "Random.h"
#include "SGFParser.h"
#include "SGFTree.h"
#include "Timing.h"
#include "UCTNode.h"
#include "Utils.h"
#include "string.h"
#include "zlib.h"

std::vector<TimeStep> Training::m_data{};

std::ostream& operator<<(std::ostream& stream, const TimeStep& timestep) {
    stream << timestep.planes.size() << ' ';
    for (const auto plane : timestep.planes) {
        stream << plane << ' ';
    }
    stream << timestep.probabilities.size() << ' ';
    for (const auto prob : timestep.probabilities) {
        stream << prob << ' ';
    }
    stream << timestep.to_move << ' ';
    stream << timestep.net_winrate << ' ';
    stream << timestep.root_uct_winrate << ' ';
    stream << timestep.child_uct_winrate << ' ';
    stream << timestep.bestmove_visits << std::endl;
    return stream;
}

std::istream& operator>>(std::istream& stream, TimeStep& timestep) {
    // Read into a fresh object: the caller may reuse a TimeStep, and the
    // pushes below would otherwise accumulate on top of the previous contents.
    timestep.planes.clear();
    timestep.probabilities.clear();

    int planes_size;
    stream >> planes_size;
    // Bound the declared sizes before looping. A corrupt file can claim e.g.
    // 1e9 planes, and `planes.push_back(BoardPlane{})` would then allocate
    // ~48 GB (each bitset<361> is 48 bytes) — an OOM crash instead of a clean
    // parse error. The legitimate producers of this format are
    // Training::record()/save_training(), which write INPUT_CHANNELS (17)
    // planes per step -- the 17th is the colour plane; dump_training() only
    // ever READS the first 16 of them when emitting chunks. So anything
    // above INPUT_CHANNELS is malformed (tightening to 16 would break the
    // save_training -> load_training round trip, P46-B F3).
    if (stream.fail() || planes_size < 0
        || planes_size > Network::INPUT_CHANNELS) {
        stream.setstate(std::ios::failbit);
        return stream;
    }
    for (auto i = 0; i < planes_size; ++i) {
        // Read the plane as text and validate its width: operator>>(istream&,
        // bitset<N>) sets failbit only when it extracts NO characters — a
        // short field (a truncated or hand-edited file) silently zero-fills
        // the missing bits and leaves the stream good, so the count guards
        // above would wave a "valid-looking" sample with shifted planes
        // through, and dump_training would re-emit it undiagnosed.
        // operator<< writes exactly NUM_INTERSECTIONS characters, so a
        // well-formed field always has that width; validating the character
        // set here also keeps the bitset construction from throwing.
        std::string plane_text;
        stream >> plane_text;
        if (stream.fail() || plane_text.size() != NUM_INTERSECTIONS
            || plane_text.find_first_not_of("01") != std::string::npos) {
            stream.setstate(std::ios::failbit);
            return stream;
        }
        TimeStep::BoardPlane plane{plane_text};
        timestep.planes.push_back(plane);
    }
    int prob_size;
    stream >> prob_size;
    if (stream.fail() || prob_size < 0 || prob_size > POTENTIAL_MOVES) {
        stream.setstate(std::ios::failbit);
        return stream;
    }
    timestep.probabilities.reserve(static_cast<size_t>(prob_size));
    for (auto i = 0; i < prob_size; ++i) {
        float prob;
        stream >> prob;
        // num_get accepts "nan"/"inf" tokens and leaves the stream good, so
        // neither the size guards above nor the state check can see them. A
        // non-finite probability is never legitimate (operator<< writes a
        // real distribution): it would ride through dump_training into the
        // chunk, and the training side's chunkparser rejects it
        // (training/tf/chunkparser.py isfinite check) only by silently
        // dropping the whole position. Reject here instead, with the same
        // failbit contract as the guards above.
        if (stream.fail() || !std::isfinite(prob)) {
            stream.setstate(std::ios::failbit);
            return stream;
        }
        timestep.probabilities.push_back(prob);
    }
    stream >> timestep.to_move;
    stream >> timestep.net_winrate;
    stream >> timestep.root_uct_winrate;
    stream >> timestep.child_uct_winrate;
    stream >> timestep.bestmove_visits;
    // Same nan/inf hole for the three winrate scalars: a NaN winrate passes
    // every num_get check, then silently poisons get_analysis/dump_debug
    // output (and any consumer that averages them). to_move and
    // bestmove_visits are integers — no nan/inf token exists for them — but
    // their DOMAIN was unchecked: a hand-edited/corrupted file with
    // to_move=5 (or -3) loaded fine and dump_training re-stamps it via
    // `to_move == BLACK ? "0" : "1"`, so the chunk got a legal-looking "1"
    // with the colour plane and the ±1 result label BOTH flipped — the R37
    // chunkparser to_move whitelist cannot see it because the engine
    // normalizes before writing. bestmove_visits is a visit count: negative
    // is equally meaningless. Reject here, same failbit contract as above.
    if (stream.fail() || !std::isfinite(timestep.net_winrate)
        || !std::isfinite(timestep.root_uct_winrate)
        || !std::isfinite(timestep.child_uct_winrate)
        || (timestep.to_move != FastBoard::BLACK
            && timestep.to_move != FastBoard::WHITE)
        || timestep.bestmove_visits < 0) {
        stream.setstate(std::ios::failbit);
    }
    return stream;
}

std::string OutputChunker::gen_chunk_name() const {
    auto base = std::string{m_basename};
    base.append("." + std::to_string(m_chunk_count) + ".gz");
    return base;
}

OutputChunker::OutputChunker(const std::string& basename, bool compress)
    : m_basename(basename), m_compress(compress) {}

OutputChunker::~OutputChunker() {
    // Destructors also run during stack unwinding. The clear-before-throw
    // discipline inside flush_chunks() only covers throws from INSIDE it;
    // an exception from anywhere else (e.g. dump_supervised's per-game
    // make_unique/GameState copy/append under memory pressure) reaches here
    // with a non-empty buffer, and a second failure in this salvage flush
    // would escape the destructor during unwinding -> std::terminate.
    // Swallow instead: losing the buffered games beats killing the process
    // (the 6.25 discipline, completed for the outside-throws paths).
    try {
        flush_chunks();
    } catch (...) {
    }
}

void OutputChunker::append(const std::string& str) {
    m_buffer.append(str);
    m_game_count++;
    if (m_game_count >= CHUNK_SIZE) {
        flush_chunks();
    }
}

void OutputChunker::flush_chunks() {
    // Nothing recorded (e.g. a game that produced zero steps): gzwrite of an
    // empty buffer returns 0 == size and would PASS the short-write check
    // below, producing an EMPTY chunk file that gets counted as valid output.
    // The early return also keeps the destructor path from touching the
    // filesystem, where an exception (e.g. gzopen failure) would
    // std::terminate.
    if (m_buffer.empty()) {
        m_buffer.clear();
        m_chunk_count++;
        m_game_count = 0;
        return;
    }
    if (m_compress) {
        // Allocate (and copy) BEFORE opening the file: a bad_alloc here must
        // also drop the buffered games before throwing, or the destructor's
        // flush retries the allocation and a second throw escapes the
        // destructor during unwinding -> std::terminate. Same discipline as
        // the gzopen/gzwrite paths below.
        auto in_buff_size = m_buffer.size();
        auto in_buff = std::unique_ptr<char[]>{};
        try {
            in_buff.reset(new char[in_buff_size]);
        } catch (...) {
            m_buffer.clear();
            m_game_count = 0;
            throw;
        }
        memcpy(in_buff.get(), m_buffer.data(), in_buff_size);

        auto chunk_name = gen_chunk_name();
        auto out = gzopen(chunk_name.c_str(), "wb9");
        if (out == nullptr) {
            // Drop the buffered games before throwing: the destructor flushes
            // again, and a throw escaping a destructor during unwinding would
            // std::terminate the process.
            m_buffer.clear();
            m_game_count = 0;
            throw std::runtime_error("Error opening gzip output: "
                                     + chunk_name);
        }

        auto comp_size = gzwrite(out, in_buff.get(), in_buff_size);
        // gzwrite returns the number of uncompressed bytes actually written;
        // a short write (disk full, quota) must fail the chunk, or training
        // data is silently truncated.
        if (comp_size != static_cast<int>(in_buff_size)) {
            gzclose(out);
            // 短写抛出前删掉已关闭的半成品文件：m_chunk_count 未递增，正常
            // 重试会同名重写，但进程终止时残件会留存，被误当作有效产出。
            std::remove(chunk_name.c_str());
            m_buffer.clear();
            m_game_count = 0;
            throw std::runtime_error("Error in gzip output");
        }
        Utils::myprintf("Writing chunk %zu\n", m_chunk_count);
        // gzclose does the final flush and close; a non-Z_OK return
        // (Z_ERRNO on fsync/close failure, Z_STREAM_ERROR on a bad handle)
        // means the chunk on disk may be truncated even though gzwrite
        // reported a full write. Same handling as the short-write path:
        // drop the half-written file, clear the buffer, and fail the chunk.
        if (gzclose(out) != Z_OK) {
            std::remove(chunk_name.c_str());
            m_buffer.clear();
            m_game_count = 0;
            throw std::runtime_error("Error closing gzip output");
        }
    } else {
        auto chunk_name = m_basename;
        auto flags = std::ofstream::out | std::ofstream::app;
        auto out = std::ofstream{chunk_name, flags};
        out << m_buffer;
        out.close();
    }

    m_buffer.clear();
    m_chunk_count++;
    m_game_count = 0;
}

void Training::clear_training() {
    Training::m_data.clear();
}

TimeStep::NNPlanes Training::get_planes(const GameState* const state) {
    const auto input_data = Network::gather_features(state, 0);

    auto planes = TimeStep::NNPlanes{};
    planes.resize(Network::INPUT_CHANNELS);

    for (auto c = size_t{0}; c < Network::INPUT_CHANNELS; c++) {
        for (auto idx = 0; idx < NUM_INTERSECTIONS; idx++) {
            planes[c][idx] = bool(input_data[c * NUM_INTERSECTIONS + idx]);
        }
    }
    return planes;
}

void Training::record(Network& network, const GameState& state,
                      const UCTNode& root) {
    auto step = TimeStep{};
    step.to_move = state.board.get_to_move();
    step.planes = get_planes(&state);

    const auto result = network.get_output(&state, Network::Ensemble::DIRECT,
                                           Network::IDENTITY_SYMMETRY);
    step.net_winrate = result.winrate;

    // Get total visit amount. We count rather
    // than trust the root to avoid ttable issues.
    auto sum_visits = 0.0;
    for (const auto& child : root.get_children()) {
        sum_visits += child->get_visits();
    }

    // In a terminal position (with 2 passes), we can have children, but we
    // will not able to accumulate search results on them because every attempt
    // to evaluate will bail immediately. So in this case there will be 0 total
    // visits, and we should not construct the (non-existent) probabilities.
    // Check before touching the children: get_best_root_child()/get_eval()
    // would divide by zero on a never-visited child (assert in debug, NaN in
    // release).
    if (sum_visits <= 0.0) {
        return;
    }

    const auto& best_node = root.get_best_root_child(step.to_move);
    step.root_uct_winrate = root.get_eval(step.to_move);
    step.child_uct_winrate = best_node.get_eval(step.to_move);
    step.bestmove_visits = best_node.get_visits();

    step.probabilities.resize(POTENTIAL_MOVES);

    for (const auto& child : root.get_children()) {
        auto prob = static_cast<float>(child->get_visits() / sum_visits);
        auto move = child->get_move();
        if (move != FastBoard::PASS) {
            auto xy = state.board.get_xy(move);
            step.probabilities[xy.second * BOARD_SIZE + xy.first] = prob;
        } else {
            step.probabilities[NUM_INTERSECTIONS] = prob;
        }
    }

    // v0.2.0: policy target pruning (PST) — self-developed top-K, NOT a
    // KataGo mechanism: the paper prunes policy targets via forced-playout
    // counts, and KataGo's extractPolicyTarget keeps every visited child
    // (see training_one.py POLICY_TARGET_PRUNING for the same conclusion).
    // Keep only the top-K moves by visit probability, zero the rest, then
    // renormalize the survivors — the long tail of near-zero MCTS
    // probabilities only adds label noise.
    if (cfg_pst_k > 0) {
        // Find the top-K indices (self-developed default K=16 for 19x19).
        auto indices = std::vector<int>(POTENTIAL_MOVES);
        std::iota(begin(indices), end(indices), 0);
        const auto keep =
            std::min(cfg_pst_k, static_cast<int>(POTENTIAL_MOVES));
        std::partial_sort(
            begin(indices), begin(indices) + keep, end(indices),
            [&step](const int a, const int b) {
                return step.probabilities[a] > step.probabilities[b];
            });
        // Zero out everything outside the top-K, then renormalize.
        auto kept_sum = 0.0f;
        for (auto i = 0; i < keep; i++) {
            kept_sum += step.probabilities[indices[i]];
        }
        if (kept_sum > std::numeric_limits<float>::min()) {
            for (auto i = keep; i < POTENTIAL_MOVES; i++) {
                step.probabilities[indices[i]] = 0.0f;
            }
            for (auto i = 0; i < keep; i++) {
                step.probabilities[indices[i]] /= kept_sum;
            }
        } else {
            // The top-K probabilities all sum to zero (degenerate root with
            // zero total visits producing an all-zero target): fall back to
            // a uniform distribution so the label stays a valid probability
            // mass instead of a zero vector with no gradient signal.
            for (auto i = 0; i < POTENTIAL_MOVES; i++) {
                step.probabilities[i] = 1.0f / POTENTIAL_MOVES;
            }
        }
    }

    m_data.emplace_back(step);
}

void Training::dump_training(const int winner_color,
                             const std::string& filename) {
    auto chunker = OutputChunker{filename, true};
    dump_training(winner_color, chunker);
}

void Training::save_training(std::ofstream& out) {
    out << m_data.size() << ' ';
    for (const auto& step : m_data) {
        out << step;
    }
}
void Training::load_training(std::ifstream& in) {
    int steps;
    in >> steps;
    // Check the stream before trusting `steps`: on a failed read C++11 sets it
    // to 0, but a truncated file whose header says e.g. "5000" would then loop
    // 5000 times over a dead stream. Each iteration constructs a default
    // TimeStep (planes/probabilities empty) and, without the state check
    // below, silently appends 5000 garbage entries that dump_training() would
    // later emit as malformed chunks.
    if (in.fail() || steps < 0) {
        Utils::myprintf("load_training: unreadable or invalid training file\n");
        return;
    }
    for (auto i = 0; i < steps; ++i) {
        TimeStep step;
        in >> step;
        if (in.fail()) {
            Utils::myprintf("load_training: truncated after %d of %d steps\n",
                            i, steps);
            return;
        }
        m_data.push_back(step);
    }
}

void Training::dump_training(const int winner_color, OutputChunker& outchunk) {
    auto training_str = std::string{};
    for (const auto& step : m_data) {
        auto out = std::stringstream{};
        // Guard the fixed 16-plane loop: m_data can also be populated by
        // load_training() from a file, whose plane count is only bounded
        // (<= INPUT_CHANNELS), not required to be 16. Indexing planes[p] on a
        // shorter vector would be an out-of-bounds read.
        if (step.planes.size() < 16) {
            Utils::myprintf("dump_training: skipping malformed step with %zu "
                            "planes\n", step.planes.size());
            continue;
        }
        // Same class of guard for the probability vector: the chunk format
        // (and chunkparser.py on the training side) expects exactly
        // POTENTIAL_MOVES values on the probabilities line. A step loaded from
        // a hand-edited or truncated file can carry fewer, and emitting a
        // short line would shift every later line of the chunk.
        if (step.probabilities.size() != POTENTIAL_MOVES) {
            Utils::myprintf("dump_training: skipping malformed step with %zu "
                            "probabilities\n", step.probabilities.size());
            continue;
        }
        // First output 16 times an input feature plane
        for (auto p = size_t{0}; p < 16; p++) {
            const auto& plane = step.planes[p];
            // Write it out as a string of hex characters
            for (auto bit = size_t{0}; bit + 3 < plane.size(); bit += 4) {
                auto hexbyte = plane[bit]     << 3
                             | plane[bit + 1] << 2
                             | plane[bit + 2] << 1
                             | plane[bit + 3] << 0;
                out << std::hex << hexbyte;
            }
            // NUM_INTERSECTIONS % 4 = 1 so the last bit goes by itself
            // for odd sizes
            assert(plane.size() % 4 == 1);
            out << plane[plane.size() - 1];
            out << std::dec << std::endl;
        }
        // The side to move planes can be compactly encoded into a single
        // bit, 0 = black to move.
        out << (step.to_move == FastBoard::BLACK ? "0" : "1") << std::endl;
        // Then a POTENTIAL_MOVES long array of float probabilities
        for (auto it = begin(step.probabilities); it != end(step.probabilities);
             ++it) {
            out << *it;
            if (next(it) != end(step.probabilities)) {
                out << " ";
            }
        }
        out << std::endl;
        // And the game result for the side to move
        if (step.to_move == winner_color) {
            out << "1";
        } else {
            out << "-1";
        }
        out << std::endl;
        training_str.append(out.str());
    }
    outchunk.append(training_str);
}

void Training::dump_debug(const std::string& filename) {
    auto chunker = OutputChunker{filename, true};
    dump_debug(chunker);
}

void Training::dump_debug(OutputChunker& outchunk) {
    auto debug_str = std::string{};
    {
        auto out = std::stringstream{};
        out << "2" << std::endl; // File format version
        out << cfg_resignpct << " " << cfg_weightsfile << std::endl;
        debug_str.append(out.str());
    }
    for (const auto& step : m_data) {
        auto out = std::stringstream{};
        out << step.net_winrate
            << " " << step.root_uct_winrate
            << " " << step.child_uct_winrate
            << " " << step.bestmove_visits << std::endl;
        debug_str.append(out.str());
    }
    outchunk.append(debug_str);
}

void Training::process_game(GameState& state, size_t& train_pos,
                            const int who_won,
                            const std::vector<std::pair<int, int>>& tree_moves,
                            OutputChunker& outchunker) {
    clear_training();
    auto counter = size_t{0};
    state.rewind();

    do {
        auto to_move = state.get_to_move();
        auto move_vertex = tree_moves[counter].second;
        auto move_color = tree_moves[counter].first;
        auto move_idx = size_t{0};

        // Detect if this SGF seems to be corrupted
        //
        // Two independent rejections share this branch:
        //  (a) the vertex is not playable for the side on move, and
        //  (b) the side on move disagrees with the colour the SGF itself
        //      declares for this move.
        // (b) is the interesting one: play_move() ASSIGNS m_tomove = !color
        // (§1.5), so replaying a mainline whose colours are not strictly
        // alternating leaves the state one ply "out of step" with the file.
        // Every label this loop emits is derived from to_move -- the 16
        // planes via gather_features() (me/opp are laid out for the side on
        // move), the 17th-channel bit at dump_training()'s to_move line, and
        // the ±1 result via `step.to_move == winner_color` -- so accepting
        // the game would silently poison the chunk with samples whose policy
        // target was played by the *other* colour. SGF forbids two consecutive
        // moves of the same colour, so such a file is corrupt: reject it.
        if (!state.is_move_legal(to_move, move_vertex)
            || to_move != move_color) {
            // dump_supervised is reachable from GTP (see GTP.cpp), so progress
            // and diagnostics must go to stderr: a stdout line would precede
            // the `=` response and desynchronize a strict controller.
            Utils::myprintf("Mainline move not found: %d\n", move_vertex);
            // Undo this game's contribution before bailing out: train_pos was
            // already incremented for the moves recorded above, but
            // dump_training() below is skipped and the next game's
            // clear_training() discards them, so leaving the count in place
            // would make the final "Dumped %zu training positions" banner (and
            // the every-1000-games progress line) over-report by exactly the
            // number of recorded-then-dropped positions.
            train_pos -= counter;
            return;
        }

        if (move_vertex != FastBoard::PASS) {
            // get x y coords for actual move
            auto xy = state.board.get_xy(move_vertex);
            move_idx = (xy.second * BOARD_SIZE) + xy.first;
        } else {
            move_idx = NUM_INTERSECTIONS; // PASS
        }

        auto step = TimeStep{};
        step.to_move = to_move;
        step.planes = get_planes(&state);

        step.probabilities.resize(POTENTIAL_MOVES);
        step.probabilities[move_idx] = 1.0f;

        train_pos++;
        m_data.emplace_back(step);

        counter++;
    } while (state.forward_move() && counter < tree_moves.size());

    dump_training(who_won, outchunker);
}

void Training::dump_supervised(const std::string& sgf_name,
                               const std::string& out_filename) {
    auto outchunker = OutputChunker{out_filename, true};
    auto games = SGFParser::chop_all(sgf_name);
    auto gametotal = games.size();
    auto train_pos = size_t{0};

    Utils::myprintf("Total games in file: %zu\n", gametotal);
    // Shuffle games around
    Utils::myprintf("Shuffling...");
    std::shuffle(begin(games), end(games), Random::get_Rng());
    Utils::myprintf("done.\n");

    Time start;
    for (auto gamecount = size_t{0}; gamecount < gametotal; gamecount++) {
        auto sgftree = std::make_unique<SGFTree>();
        try {
            sgftree->load_from_string(games[gamecount]);
        } catch (...) {
            continue;
        };

        if (gamecount > 0 && gamecount % 1000 == 0) {
            Time elapsed;
            auto elapsed_s = Time::timediff_seconds(start, elapsed);
            auto positions_per_sec =
                elapsed_s > 0.0 ? int(train_pos / elapsed_s) : 0;
            Utils::myprintf(
                "Game %5zu, %5zu positions in %5.2f seconds -> %d pos/s\n",
                gamecount, train_pos, elapsed_s, positions_per_sec);
        }

        auto tree_moves = sgftree->get_mainline();
        // Empty game or couldn't be parsed?
        if (tree_moves.size() == 0) {
            continue;
        }

        auto who_won = sgftree->get_winner();
        // Accept all komis and handicaps, but reject no usable result
        if (who_won != FastBoard::BLACK && who_won != FastBoard::WHITE) {
            continue;
        }

        // Replay the WHOLE mainline: the 999-move default of
        // follow_mainline_state() silently truncated longer games, while
        // get_mainline() below returns every move, so the tail of a long game
        // was dropped from the supervised data. The tree itself is already
        // depth-bounded by SGFParser, so the loop terminates on its own.
        auto state = std::make_unique<GameState>(
            sgftree->follow_mainline_state(std::numeric_limits<int>::max()));
        // Our board size is hardcoded in several places
        if (state->board.get_boardsize() != BOARD_SIZE) {
            continue;
        }

        process_game(*state, train_pos, who_won, tree_moves, outchunker);
    }

    Utils::myprintf("Dumped %zu training positions.\n", train_pos);
}
