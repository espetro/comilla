#pragma once

#include <istream>
#include <sstream>
#include <string>
#include <vector>

namespace lip {
// The personalization header travels through the same pipe as the frames:
// one "id permille" line per token, then a blank line. Only the weights
// leave the app, never the text they came from.
//
// The weight is in permille and the reader refuses anything out of range,
// so a broken profile can never bend the decoder.
inline bool readBonus(std::istream& input, std::vector<int>& bonus, int size) {
    bonus.assign(size, 0);
    std::string line;
    while (std::getline(input, line) && !line.empty()) {
        std::istringstream parts(line);
        int id = 0, weight = 0;
        if (!(parts >> id) || !(parts >> weight)) return false;
        std::string extra;
        if (parts >> extra) return false;
        // Exclude blank, unknown and end, exactly like the saved phrases.
        if (id < 2 || id >= size - 1) return false;
        if (weight < 0 || weight > 1000) return false;
        bonus[id] = weight;
    }
    return true;
}
} // namespace lip
