#include "Model.h"
#include "Beam.h"
#include "Bonus.h"
#include "Protocol.h"
#include <iostream>
#include <sstream>

namespace lip {
using Phrases = std::vector<std::vector<int>>;

static string decode(Model& model, const std::vector<uint8_t>& pixels, const Phrases& phrases,
                     const std::vector<int>& bonus, bool draft) {
    auto ctc = model.encode(pixels, draft);
    mlx::core::eval(ctc);
    int size = model.vocabulary.size(), eos = size - 1;
    int width = size < 100 ? 12 : 6;
    Search search{ctc.data<float>(), ctc.shape(0), size, bonus};
    if (!phrases.empty()) return std::to_string(search.match(phrases));
    std::vector<Beam> beams{search.start()};
    Beam best;
    std::vector<int> candidates(size - 3); // Exclude blank, unknown and end.
    std::iota(candidates.begin(), candidates.end(), 2);

    for (int step = 0; step <= search.frames; ++step) {
        std::vector<int> tokens, parents;
        for (auto& beam : beams) {
            tokens.push_back(beam.tokens.back());
            parents.push_back(beam.parent);
        }
        auto logits = model.step(tokens, parents, step);
        mlx::core::eval(logits);
        std::vector<Beam> next;
        for (int row = 0; row < beams.size(); ++row) {
            const float* scores = logits.data<float>() + row * size;
            float end = search.finish(beams[row], scores[eos]);
            if (end > best.score) {
                next.push_back(beams[row]);
                next.back().tokens.push_back(eos);
                next.back().score = end;
            }
            int count = std::min(width + 2, int(candidates.size()));
            // A personalized token keeps its place in the shortlist.
            std::partial_sort(candidates.begin(), candidates.begin() + count, candidates.end(),
                              [&](int a, int b) {
                                  return scores[a] + search.boost(a) > scores[b] + search.boost(b);
                              });
            for (int i = 0; i < count; ++i) {
                int id = candidates[i];
                auto b = search.extendPersonalized(beams[row], row, id, scores[id]);
                if (b.score > best.score) next.push_back(std::move(b));
            }
        }
        if (next.empty()) break;
        size_t keep = std::min(size_t(width), next.size());
        std::partial_sort(next.begin(), next.begin() + keep, next.end(),
                          [](const Beam& a, const Beam& b) { return a.score > b.score; });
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
    string text;
    for (int id : best.tokens) {
        if (id == eos) continue;
        auto& token = model.vocabulary.at(id);
        if (token == "<space>") text += " ";
        else if (token.starts_with("▁")) text += " " + token.substr(string("▁").size());
        else text += token;
    }
    return text;
}
} // namespace lip

// Read one or more sequences of 88x88 grayscale mouth crops from a private pipe.
// stdin starts with protocol v2 (magic CMLP + uint16 version). stdout is one
// transcript line per window. stderr is diagnostics only. Spec: docs/protocol.md
int main(int argc, char** argv) {
    try {
        if (argc == 4 && std::string(argv[1]) == "--pack") {
            lip::pack(argv[2], argv[3]);
            return 0;
        }
        if (argc == 5 && std::string(argv[1]) == "--import") {
            lip::pack(argv[2], argv[3], argv[4]);
            return 0;
        }
        if (argc != 2 && !(argc == 3 && (std::string(argv[2]) == "--phrases" ||
                                         std::string(argv[2]) == "--bonus"))) return 2;
        lip::Model model(argv[1]);
        if (!lip::readProtocolHeader(std::cin)) return 2;
        lip::Phrases phrases;
        std::vector<int> bonus;
        if (argc == 3 && std::string(argv[2]) == "--phrases") {
            // Read token IDs through the same pipe. Keep private phrases out of argv.
            std::string line;
            while (std::getline(std::cin, line) && !line.empty()) {
                std::istringstream input(line);
                auto& ids = phrases.emplace_back();
                for (int id; input >> id;) {
                    if (id < 2 || id >= int(model.vocabulary.size()) - 1) return 2;
                    ids.push_back(id);
                }
                if (!input.eof() || ids.empty()) return 2;
            }
            if (phrases.empty()) return 2;
        } else if (argc == 3) {
            // Personalization bonuses for the decoder, one "id permille" per
            // line. The profile stays on the Mac; only the weights travel.
            if (!lip::readBonus(std::cin, bonus, int(model.vocabulary.size()))) return 2;
        }
        uint32_t raw;
        while (std::cin.read(reinterpret_cast<char*>(&raw), sizeof(raw))) {
            lip::Window window;
            if (!lip::parseFrameCount(raw, window)) return 2;
            std::vector<uint8_t> pixels(window.frames * lip::kMouthSide * lip::kMouthSide);
            if (!std::cin.read(reinterpret_cast<char*>(pixels.data()), pixels.size())) return 2;
            std::cout << lip::decode(model, pixels, phrases, bonus, window.draft) << std::endl;
        }
        return std::cin.gcount() == 0 ? 0 : 2;
    } catch (const std::exception& e) {
        std::cerr << "Recognition failed: " << e.what() << std::endl;
        return 1;
    }
}
