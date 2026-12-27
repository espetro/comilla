// Reference decoder for the comilla-decode parity tests. Reads a CTC
// log-probability matrix on stdin and prints the decode as token ids:
//
//   beamref greedy
//   beamref beam [width]
//   beamref hybrid [width]
//   beamref phrases
//
// Input format: "frames vocab" then frames*vocab floats (whitespace separated).
// In phrases mode, phrase lines (space separated token ids) follow the matrix.
//
// CTC beam mirrors crates/decode/src/ctc.rs::beam_decode. Hybrid mirrors
// Engine/main.cpp::decode with a stub decoder (same formula as
// crates/decode/src/hybrid.rs::StubDecoder) so the loop, width, candidate
// shortlist and eos handling can be checked without ONNX.

#include "Beam.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <set>
#include <sstream>
#include <string>
#include <vector>

using namespace lip;

static void printIds(const std::vector<int>& ids, size_t skip) {
    for (size_t i = skip; i < ids.size(); ++i)
        std::printf("%d%s", ids[i], i + 1 < ids.size() ? " " : "\n");
    if (ids.size() <= skip) std::printf("\n");
}

int main(int argc, char** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: beamref greedy|beam|hybrid|phrases [width]\n");
        return 2;
    }
    std::string mode = argv[1];
    int width = argc > 2 ? std::atoi(argv[2]) : 0;

    std::string input((std::istreambuf_iterator<char>(std::cin)),
                      std::istreambuf_iterator<char>());
    std::istringstream in(input);
    int frames = 0, size = 0;
    if (!(in >> frames >> size) || frames <= 0 || size <= 3) return 2;
    std::vector<float> ctc(size_t(frames) * size);
    for (auto& v : ctc)
        if (!(in >> v)) return 2;
    Search search{ctc.data(), frames, size};

    if (mode == "greedy") {
        std::vector<int> ids;
        int previous = -1;
        for (int t = 0; t < frames; ++t) {
            const float* row = ctc.data() + t * size;
            int best = 0;
            for (int i = 1; i < size; ++i)
                if (row[i] > row[best]) best = i;
            if (best != previous && best > 0 && best < size - 1) ids.push_back(best);
            previous = best;
        }
        printIds(ids, 0);
        return 0;
    }

    if (mode == "phrases") {
        std::vector<std::vector<int>> phrases;
        std::string line;
        std::getline(in, line); // finish the matrix line
        while (std::getline(in, line)) {
            if (line.find_first_not_of(" \t\r") == std::string::npos) continue;
            std::istringstream ls(line);
            std::vector<int> ids;
            for (int id; ls >> id;) ids.push_back(id);
            if (!ids.empty()) phrases.push_back(ids);
        }
        std::printf("%d\n", search.match(phrases));
        return 0;
    }

    if (mode == "beam") {
        if (width <= 0) width = size < 100 ? 12 : 6;
        std::vector<int> candidates;
        for (int id = 2; id < size - 1; ++id) candidates.push_back(id);
        int take = std::min(width + 2, int(candidates.size()));

        std::vector<Beam> hyps{search.start()};
        std::set<std::vector<int>> seen;
        seen.insert(hyps[0].tokens);
        for (int t = 0; t < frames; ++t) {
            const float* row = ctc.data() + t * size;
            std::vector<int> top = candidates;
            std::sort(top.begin(), top.end(), [&](int a, int b) {
                if (row[a] != row[b]) return row[a] > row[b];
                return a < b;
            });
            top.resize(take);
            std::vector<Beam> next;
            for (size_t r = 0; r < hyps.size(); ++r) {
                next.push_back(hyps[r]); // the blank emission: the beam stays
                for (int id : top) {
                    Beam child = search.extend(hyps[r], int(r), id, 0.0f);
                    if (seen.insert(child.tokens).second)
                        next.push_back(std::move(child));
                }
            }
            auto scoreAt = [&](const Beam& b) { return b.paths[t + 1].total(); };
            std::sort(next.begin(), next.end(), [&](const Beam& a, const Beam& b) {
                float sa = scoreAt(a), sb = scoreAt(b);
                if (sa != sb) return sa > sb;
                return a.tokens < b.tokens;
            });
            next.resize(std::min(size_t(width), next.size()));
            hyps = std::move(next);
        }
        float bestScore = -1e30f;
        const Beam* best = &hyps[0];
        for (auto& b : hyps) {
            float s = b.paths[frames].total();
            if (s >= bestScore) { // last maximum wins, like Iterator::max_by
                bestScore = s;
                best = &b;
            }
        }
        printIds(best->tokens, 1); // skip the end-of-sentence sentinel
        return 0;
    }

    if (mode == "hybrid") {
        if (width <= 0) width = size < 100 ? 12 : 6;
        int eos = size - 1;
        std::vector<int> candidates;
        for (int id = 2; id < size - 1; ++id) candidates.push_back(id);
        int take = std::min(width + 2, int(candidates.size()));

        std::vector<Beam> beams{search.start()};
        Beam best;
        auto stub = [&](const std::vector<int>& last, int step) {
            std::vector<float> logits(last.size() * size);
            int span = size - 3;
            for (size_t row = 0; row < last.size(); ++row) {
                int preferred = 2 + ((last[row] + step + 2) % span + span) % span;
                for (int id = 0; id < size; ++id)
                    logits[row * size + id] = -std::fabs(float(id - preferred));
            }
            return logits;
        };

        for (int step = 0; step <= frames; ++step) {
            std::vector<int> tokens, parents;
            for (auto& beam : beams) {
                tokens.push_back(beam.tokens.back());
                parents.push_back(beam.parent);
            }
            auto logits = stub(tokens, step);
            std::vector<Beam> next;
            for (int row = 0; row < int(beams.size()); ++row) {
                const float* scores = logits.data() + row * size;
                float end = search.finish(beams[row], scores[eos]);
                if (end > best.score) {
                    next.push_back(beams[row]);
                    next.back().tokens.push_back(eos);
                    next.back().score = end;
                }
                std::sort(candidates.begin(), candidates.end(), [&](int a, int b) {
                    float sa = scores[a] + search.boost(a);
                    float sb = scores[b] + search.boost(b);
                    if (sa != sb) return sa > sb;
                    return a < b;
                });
                for (int i = 0; i < take; ++i) {
                    int id = candidates[i];
                    Beam b = search.extend(beams[row], row, id, scores[id]);
                    if (b.score > best.score) next.push_back(std::move(b));
                }
            }
            if (next.empty()) break;
            size_t keep = std::min(size_t(width), next.size());
            std::sort(next.begin(), next.end(), [](const Beam& a, const Beam& b) {
                if (a.score != b.score) return a.score > b.score;
                return a.tokens < b.tokens;
            });
            next.resize(keep);
            beams.clear();
            for (auto& b : next) {
                if (b.tokens.back() == eos) {
                    if (b.score > best.score) best = std::move(b);
                } else if (b.score > best.score) {
                    beams.push_back(std::move(b));
                }
            }
            if (beams.empty()) break;
        }
        printIds(best.tokens, 1);
        return 0;
    }

    return 2;
}
