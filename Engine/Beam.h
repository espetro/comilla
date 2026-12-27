#pragma once

#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>

namespace lip {
// CTC groups runs of the same symbol. A blank separates repeated symbols.
// Keep both paths for every time step so beams can share their prefix.
constexpr float impossible = -1e20f;

inline float logAdd(float a, float b) {
    float diff = std::abs(a - b);
    return std::max(a, b) + (diff > 18 ? 0.f : std::log1p(std::exp(-diff)));
}

struct Paths {
    float blank = impossible;
    float symbol = impossible;
    float total() const { return logAdd(blank, symbol); }
};

struct Beam {
    std::vector<int> tokens;
    std::vector<Paths> paths;
    float decoder = 0;
    float score = impossible;
    int parent = 0;
};

struct Search {
    const float* ctc;
    int frames;
    int size;
    // Personalization bonus per token, in permille (0..1000). An empty vector
    // means no bonus at all and the decoder behaves exactly as it did before.
    std::vector<int> bonus;

    // The largest bonus any token may add to its own score.
    static constexpr float maxBonus = 1.f;

    Beam start() const {
        Beam beam;
        beam.tokens.push_back(size - 1);
        beam.paths.resize(frames + 1);
        beam.paths[0].blank = 0;
        for (int t = 0; t < frames; ++t)
            beam.paths[t + 1].blank = beam.paths[t].blank + ctc[t * size];
        return beam;
    }

    Beam extend(const Beam& beam, int row, int id, float score) const {
        Beam next{beam.tokens, {}, beam.decoder + score, impossible, row};
        next.tokens.push_back(id);
        next.paths.resize(frames + 1);
        bool repeats = id == beam.tokens.back();
        float prefix = impossible;
        for (int t = 0; t < frames; ++t) {
            const float* probs = ctc + t * size;
            float first = repeats ? beam.paths[t].blank : beam.paths[t].total();
            next.paths[t + 1] = {
                next.paths[t].total() + probs[0],
                logAdd(first, next.paths[t].symbol) + probs[id]
            };
            prefix = logAdd(prefix, first + probs[id]);
        }
        next.score = 0.9f * next.decoder + 0.1f * prefix;
        return next;
    }

    // The score bonus of one token. The weight comes from the local profile
    // and the result is capped, so a strong preference can nudge the decoder
    // but never outvote the model on its own.
    float boost(int id) const {
        if (bonus.empty() || id < 0 || id >= (int)bonus.size()) return 0.f;
        int weight = std::min(std::max(bonus[id], 0), 1000);
        return maxBonus * float(weight) / 1000.f;
    }

    // Extend with the personalization bonus of the token. The phrase matcher
    // never uses this: a saved phrase is an exact answer, not a preference.
    Beam extendPersonalized(const Beam& beam, int row, int id, float score) const {
        return extend(beam, row, id, score + boost(id));
    }

    // Score the end token against a complete alignment, not an open prefix.
    float finish(const Beam& beam, float eos) const {
        return 0.9f * (beam.decoder + eos) + 0.1f * beam.paths.back().total();
    }

    // Compare the full CTC alignments with the best score at each frame.
    // Normalize by token count so a short phrase has no automatic advantage.
    int match(const std::vector<std::vector<int>>& phrases) const {
        float peak = 0;
        for (int t = 0; t < frames; ++t) {
            auto row = ctc + t * size;
            peak += *std::max_element(row, row + size);
        }
        float best = INFINITY, second = INFINITY;
        int winner = -1;
        for (int i = 0; i < phrases.size(); ++i) {
            const auto& ids = phrases[i];
            if (ids.empty() || ids.size() > frames) continue;
            Beam beam = start();
            for (int id : ids) beam = extend(beam, 0, id, 0);
            float cost = (peak - beam.paths.back().total()) / ids.size();
            if (cost < best) {
                second = best;
                best = cost;
                winner = i;
            } else {
                second = std::min(cost, second);
            }
        }
        // Reject weak and near-tied matches. Scale both thresholds for the
        // different vocabularies (English subwords and Spanish letters).
        float scale = std::log(float(size));
        return best < 0.55f * scale && second - best > 0.06f * scale ? winner : -1;
    }
};
} // namespace lip
