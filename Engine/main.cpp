#include "Model.h"
#include "Beam.h"
#include "Bonus.h"
#include "Protocol.h"
#include <chrono>
#include <fstream>
#include <iomanip>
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

static string greedyCtc(const mlx::core::array& ctc, const std::vector<string>& vocabulary) {
    int frames = ctc.shape(0), size = ctc.shape(1), eos = size - 1;
    const float* data = ctc.data<float>();
    string text;
    int previous = -1;
    for (int t = 0; t < frames; ++t) {
        const float* row = data + t * size;
        int best = 0;
        for (int v = 1; v < size; ++v)
            if (row[v] > row[best]) best = v;
        if (best != previous && best > 0 && best < eos) {
            auto& token = vocabulary.at(best);
            if (token == "<space>") text += " ";
            else if (token.starts_with("▁")) text += " " + token.substr(string("▁").size());
            else text += token;
        }
        previous = best;
    }
    return text;
}

static void jsonEscape(std::ostream& out, const string& text) {
    out << '"';
    for (unsigned char c : text) {
        if (c == '"' || c == '\\') out << '\\' << c;
        else if (c == '\n') out << "\\n";
        else out << c;
    }
    out << '"';
}

static int evalFile(const string& modelPath, const string& cropPath) {
    Model model(modelPath);
    std::ifstream in(cropPath, std::ios::binary);
    if (!in) throw std::runtime_error("could not read " + cropPath);
    in.seekg(0, std::ios::end);
    auto bytes = static_cast<size_t>(in.tellg());
    in.seekg(0);
    if (bytes == 0 || bytes % (kMouthSide * kMouthSide) != 0)
        throw std::runtime_error("input is not a whole number of 88x88 frames");
    int frames = int(bytes / (kMouthSide * kMouthSide));
    if (frames > int(kMaxFrames)) frames = int(kMaxFrames);
    std::vector<uint8_t> pixels(size_t(frames) * kMouthSide * kMouthSide);
    if (!in.read(reinterpret_cast<char*>(pixels.data()), pixels.size()))
        throw std::runtime_error("short read of " + cropPath);

    auto encodeMs = [&](int n) {
        std::vector<uint8_t> prefix(pixels.begin(), pixels.begin() + n * kMouthSide * kMouthSide);
        auto started = std::chrono::steady_clock::now();
        auto ctc = model.encode(prefix, false);
        mlx::core::eval(ctc);
        auto elapsed = std::chrono::steady_clock::now() - started;
        return std::chrono::duration<double, std::milli>(elapsed).count();
    };

    auto started = std::chrono::steady_clock::now();
    auto ctc = model.encode(pixels, false);
    mlx::core::eval(ctc);
    double encode_ms = std::chrono::duration<double, std::milli>(
                           std::chrono::steady_clock::now() - started)
                           .count();
    int size = ctc.shape(1);
    const float* data = ctc.data<float>();
    std::vector<int> argmax(frames);
    for (int t = 0; t < frames; ++t) {
        const float* row = data + t * size;
        int best = 0;
        for (int v = 1; v < size; ++v)
            if (row[v] > row[best]) best = v;
        argmax[t] = best;
    }
    string greedy = greedyCtc(ctc, model.vocabulary);
    string text = decode(model, pixels, {}, {}, false);

    std::cerr << "COMILLA_EVAL {\"runtime\":\"mlx\",\"research_only\":true,\"frames\":" << frames
              << ",\"encode_ms\":" << std::fixed << std::setprecision(1) << encode_ms
              << ",\"argmax\":[";
    for (int t = 0; t < frames; ++t) {
        if (t) std::cerr << ',';
        std::cerr << argmax[t];
    }
    std::cerr << "],\"greedy_text\":";
    jsonEscape(std::cerr, greedy);
    std::cerr << ",\"window_latency_ms\":{";
    bool first = true;
    for (int t : {37, 73, 151}) {
        if (frames < t) continue;
        if (!first) std::cerr << ',';
        first = false;
        std::cerr << '"' << t << "\":" << std::fixed << std::setprecision(1) << encodeMs(t);
    }
    std::cerr << "},\"empty\":" << (greedy.find_first_not_of(" \t") == string::npos ? "true" : "false")
              << "}\n";
    std::cout << text << std::endl;
    return 0;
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
        if (argc == 4 && std::string(argv[1]) == "--eval") {
            return lip::evalFile(argv[2], argv[3]);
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
