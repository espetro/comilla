#include "Beam.h"
#include "Bonus.h"
#include <cassert>
#include <sstream>
#include <vector>

// With just a blank and one letter, enumerate every valid alignment.
int main() {
    float x = std::log(0.5f);
    std::vector<float> ctc(3 * 4, lip::impossible);
    for (int i = 0; i < 3; ++i) ctc[4 * i] = ctc[4 * i + 2] = x;
    lip::Search search{ctc.data(), 3, 4};
    auto empty = search.start();
    auto a = search.extend(empty, 0, 2, 0);
    auto aa = search.extend(a, 0, 2, 0);
    auto check = [](float score, float probability) {
        assert(std::abs(std::exp(score / 0.1f) - probability) < 1e-5f);
    };
    check(a.score, 7.f / 8);
    check(search.finish(empty, 0), 1.f / 8);
    check(search.finish(a, 0), 6.f / 8);
    check(search.finish(aa, 0), 1.f / 8);
    check(search.extend(aa, 0, 2, 0).score, 0);

    // Two distinct symbols separated by a blank.
    std::vector<float> clear(3 * 5, lip::impossible);
    clear[2] = clear[5] = clear[13] = 0;
    lip::Search phrase{clear.data(), 3, 5};
    assert(phrase.match({{3, 2}, {2, 3}}) == 1);
    assert(phrase.match({{3, 2}, {3, 3}}) == -1);
    assert(phrase.match({{2, 3, 2, 3}, {}}) == -1);
    clear[12] = -0.01;
    assert(phrase.match({{2, 2}, {2, 3}}) == -1);

    // A personalization bonus lifts one token and leaves the rest alone.
    std::vector<int> bonus(5, 0);
    bonus[2] = 500;
    lip::Search personalized{clear.data(), 3, 5, bonus};
    assert(personalized.boost(2) == 0.5f);
    assert(personalized.boost(3) == 0.f);
    // The weight is capped: nothing adds more than the maximum bonus.
    personalized.bonus[3] = 5000;
    assert(personalized.boost(3) == 1.f);
    personalized.bonus[3] = -1;
    assert(personalized.boost(3) == 0.f);
    personalized.bonus[3] = 0;

    // The boosted token scores higher than the same token without a bonus.
    lip::Search plain{clear.data(), 3, 5};
    auto plainBeam = plain.extend(plain.start(), 0, 2, 0.f);
    auto lifted = personalized.extendPersonalized(personalized.start(), 0, 2, 0.f);
    assert(lifted.score > plainBeam.score);
    assert(std::abs(lifted.score - plainBeam.score - 0.9f * personalized.boost(2)) < 1e-6f);
    // A token without a bonus decodes exactly as it did before.
    auto untouched = personalized.extendPersonalized(personalized.start(), 0, 3, 0.f);
    auto before = plain.extend(plain.start(), 0, 3, 0.f);
    assert(untouched.score == before.score);
    // The phrase matcher ignores the bonus: a saved phrase is an exact answer.
    assert(personalized.match({{3, 2}, {2, 3}}) == plain.match({{3, 2}, {2, 3}}));
    // No profile at all means the stock decoder.
    lip::Search stock{clear.data(), 3, 5};
    assert(stock.boost(2) == 0.f);
    assert(stock.extendPersonalized(stock.start(), 0, 2, 0.f).score == plainBeam.score);

    // The header the app writes: one weight per token id, then a blank line.
    std::vector<int> weights;
    std::istringstream header("6 1000\n2 250\n\n");
    assert(lip::readBonus(header, weights, 8));
    assert(weights.size() == 8);
    assert(weights[6] == 1000 && weights[2] == 250 && weights[3] == 0);
    // An empty header means no bonus at all.
    std::istringstream blank("\n");
    assert(lip::readBonus(blank, weights, 8));
    assert(lip::Search(clear.data(), 3, 5, weights).boost(6) == 0.f);
    // A broken header is refused instead of guessed.
    std::istringstream broken("6 1000 5\n\n");
    assert(!lip::readBonus(broken, weights, 8));
    std::istringstream heavy("6 2000\n\n");
    assert(!lip::readBonus(heavy, weights, 8));
    std::istringstream unknown("1 500\n\n");
    assert(!lip::readBonus(unknown, weights, 8));
}
