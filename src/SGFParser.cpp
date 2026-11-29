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
#include <cctype>
#include <fstream>
#include <stdexcept>
#include <string>

#include "SGFParser.h"
#include "SGFTree.h"
#include "Utils.h"

std::vector<std::string> SGFParser::chop_stream(std::istream& ins,
                                                const size_t stopat) {
    std::vector<std::string> result;
    std::string gamebuff;

    ins >> std::noskipws;

    int nesting = 0;    // parentheses
    bool intag = false; // brackets
    int line = 0;
    gamebuff.clear();

    char c;
    while (ins >> c && result.size() <= stopat) {
        if (c == '\n') {
            line++;
        }

        gamebuff.push_back(c);
        if (c == '\\') {
            // read literal char
            ins >> c;
            gamebuff.push_back(c);
            // Skip special char parsing
            continue;
        }

        if (c == '(' && !intag) {
            if (nesting == 0) {
                // Standard SGF opens a variation with "(;". Skip the ';'
                // if present. The previous do/while read with default
                // skipws, so c was already non-whitespace: the loop body
                // ran once, the while condition was always false, and on
                // a non-';' char (or on EOF) that char was silently lost.
                // Read one char: eat it only if it is ';', otherwise put
                // it back so the main loop sees it.
                if (ins >> c) {
                    if (c != ';') {
                        ins.unget();
                    }
                }
                gamebuff.clear();
            }
            nesting++;
        } else if (c == ')' && !intag) {
            // Clamp at 0: a stray ')' (hand-edited / concatenated file) used to
            // drive nesting negative, after which no game ever closed again
            // and every following game was silently swallowed. Ignoring it
            // keeps the next '(' a real game start. Balanced (legal) input
            // never reaches nesting == 0 here, so it is unchanged.
            if (nesting > 0) {
                nesting--;

                if (nesting == 0) {
                    result.push_back(gamebuff);
                }
            }
        } else if (c == '[' && !intag) {
            intag = true;
        } else if (c == ']') {
            if (intag == false) {
                Utils::myprintf("Tag error on line %d", line);
            }
            intag = false;
        }
    }

    // No game found? Assume closing tag was missing (OGS)
    if (result.size() == 0) {
        result.push_back(gamebuff);
    }

    return result;
}

std::vector<std::string> SGFParser::chop_all(const std::string& filename,
                                             const size_t stopat) {
    std::ifstream ins(filename.c_str(),
                      std::ifstream::binary | std::ifstream::in);

    if (ins.fail()) {
        throw std::runtime_error("Error opening file");
    }

    auto result = chop_stream(ins, stopat);
    ins.close();

    return result;
}

// scan the file and extract the game with number index
std::string SGFParser::chop_from_file(const std::string& filename,
                                      const size_t index) {
    auto vec = chop_all(filename, index);
    if (index >= vec.size()) {
        // Requested game index out of range (fewer games in the file).
        return std::string();
    }
    return vec[index];
}

std::string SGFParser::parse_property_name(std::istringstream& strm) {
    std::string result;

    char c;
    while (strm >> c) {
        // SGF property names are guaranteed to be uppercase,
        // except that some implementations like IGS are retarded
        // and don't folow the spec. So allow both upper/lowercase.
        if (!std::isupper(static_cast<unsigned char>(c))
            && !std::islower(static_cast<unsigned char>(c))) {
            strm.unget();
            break;
        } else {
            result.push_back(c);
        }
    }

    return result;
}

bool SGFParser::parse_property_value(std::istringstream& strm,
                                     std::string& result) {
    strm >> std::noskipws;

    // Initialize so a failed extraction at EOF leaves a defined value
    // (comparing an uninitialized char afterwards is UB).
    char c = '\0';
    while (strm >> c) {
        if (!std::isspace(static_cast<unsigned char>(c))) {
            strm.unget();
            break;
        }
    }

    if (!(strm >> c)) {
        // EOF before any property value.
        return false;
    }

    if (c != '[') {
        strm.unget();
        return false;
    }

    while (strm >> c) {
        if (c == ']') {
            break;
        } else if (c == '\\') {
            strm >> c;
        }
        result.push_back(c);
    }

    strm >> std::skipws;

    return true;
}

void SGFParser::parse(std::istringstream& strm, SGFTree* node) {
    parse(strm, node, 0, 0);
}

void SGFParser::parse(std::istringstream& strm, SGFTree* node, int depth,
                      int treedepth) {
    bool splitpoint = false;

    char c;
    while (strm >> c) {
        if (strm.fail()) {
            return;
        }

        if (std::isspace(static_cast<unsigned char>(c))) {
            continue;
        }

        // parse a property
        // Lower-case names are dispatched too: parse_property_name() accepts
        // them for IGS-style files, but the upper-case-only test here dropped
        // every such property before the name parser ever saw it. Fold to
        // upper case so SGFTree's lookups (B/W/AB/SZ/KM/...) still match.
        // Legal FF[4] names are already upper case, so they are unchanged.
        if (std::isalpha(static_cast<unsigned char>(c))) {
            strm.unget();

            std::string propname = parse_property_name(strm);
            for (auto& ch : propname) {
                ch = static_cast<char>(
                    std::toupper(static_cast<unsigned char>(ch)));
            }
            bool success;

            do {
                std::string propval;
                success = parse_property_value(strm, propval);
                if (success) {
                    node->add_property(propname, propval);
                }
            } while (success);

            continue;
        }

        if (c == '(') {
            if (depth >= MAX_SGF_DEPTH
                || treedepth >= MAX_SGF_TREE_DEPTH) {
                // Too deeply nested: stop descending. Returning here (without
                // ungetting) lets the caller consume the rest of the stream as
                // flat siblings, so parsing always terminates and the tree can
                // never grow deeper than MAX_SGF_DEPTH (parse recursion) or
                // MAX_SGF_TREE_DEPTH (total node depth). Do NOT unget the '('
                // first: the parent would then re-read it, recurse to the same
                // depth and immediately return again, undoing all progress and
                // looping forever.
                return;
            }
            // eat first ;
            // Initialize and bail out at EOF: reading into an uninitialized
            // char on a failed extraction is UB, and a stale whitespace value
            // would spin the loop forever on a truncated file.
            char cc = ';';
            do {
                if (!(strm >> cc)) {
                    break;
                }
            } while (std::isspace(static_cast<unsigned char>(cc)));
            if (cc != ';') {
                strm.unget();
            }
            // start a variation here
            splitpoint = true;
            // new node
            SGFTree* newptr = node->add_child();
            parse(strm, newptr, depth + 1, treedepth + 1);
        } else if (c == ')') {
            // variation ends, go back
            // if the variation didn't start here, then
            // push the "variation ends" mark back
            // and try again one level up the tree
            if (!splitpoint) {
                strm.unget();
                return;
            } else {
                splitpoint = false;
                continue;
            }
        } else if (c == ';') {
            if (treedepth >= MAX_SGF_TREE_DEPTH) {
                // Same rationale as the "(" guard above: ';' chains nodes
                // without recursing in parse(), so nothing else bounds the
                // chain -- and populate_states()/the SGFTree destructor
                // recurse once per chain node. Stop descending without
                // ungetting, so parsing terminates and the tree can never
                // grow deeper than MAX_SGF_TREE_DEPTH.
                return;
            }
            // new node
            SGFTree* newptr = node->add_child();
            node = newptr;
            treedepth++;
            continue;
        }
    }
}
