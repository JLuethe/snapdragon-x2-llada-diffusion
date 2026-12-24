#include "policy.h"
#include <cassert>
#include <limits>
using namespace fast;
int main() {
    // Template EOT in the prefix must not stop the answer.
    Ids start = {1, eot, mask, mask, mask, mask};
    auto initial = plan(start, {}, 2, true);
    assert(initial.active == Ids({0, 1, 2, 3, 4, 5}) && initial.head == Ids({2, 3, 4, 5}));
    // An end marker can resolve out of order. Finish earlier holes first.
    Ids partial = {1, eot, mask, 8, eos, mask};
    auto p = plan(partial, start, 2, false);
    assert(p.limit == 4 && p.pending == Ids({2}) && p.active == Ids({2, 3, 4}) && p.head == Ids({0}));
    p = plan(partial, partial, 2, false);
    assert(p.active == Ids({2}));
    p = plan(partial, partial, 2, true);
    assert(p.active.size() == 6 && p.head == Ids({2}));
    partial[2] = 7;
    assert(plan(partial, start, 2, false).pending.empty());
    partial[2] = eot;
    assert(plan(partial, start, 2, false).limit == 2);
    // Block transitions must encode a just-revealed token and append new mask rows.
    p = plan({1, 2, 3, 4, mask, mask}, {1, 2, 3, mask}, 4, false);
    assert(p.active == Ids({3, 4, 5}) && p.head == Ids({1, 2}));
    start.assign(4, mask);
    std::vector<Choice> choices = {{0, 9, 1.2, 0.3}, {1, 7, 0.45, 0.95}, {2, 6, 0.1, 0.88}, {3, 5, 1.5, 0.5}};
    assert(reveal(start, choices, 4, 0.3, 0.93) == 2 && start == Ids({mask, 7, 6, mask}));
    choices = {{0, 2, 1, 0.4}, {3, eos, 2, 0.1}};
    assert(reveal(start, choices, 1, 0, 1) == 2 && start == Ids({2, 7, 6, eos}));
    float values[] = {1000, 1000};
    auto c = score(values, 2, 42);
    assert(c.pos == 42 && c.token == 0 && c.confidence == 0.5 && std::abs(c.entropy - std::log(2.)) < 1e-7);
    values[0] = std::numeric_limits<float>::quiet_NaN();
    try {
        score(values, 2, 0);
        return 1;
    } catch (const std::runtime_error &) {
    }

    // Force a second block and a short final block without loading weights.
    for (int last : {eot, 14}) {
        Ids lengths;
        auto seq = decode(
            {1, eot}, 5, 2, 2, 4, 0.3, 0.93,
            [&](const Ids &seq, const Plan &p) {
                assert(p.active.size() == seq.size());
                std::vector<Choice> candidates;
                for (int i : p.pending)
                    candidates.push_back({i, i == 6 ? last : i + 8, 0, 1});
                return candidates;
            },
            [&](int n, const Plan &, int) { lengths.push_back(n); });
        assert(lengths == Ids({4, 6, 7}));
        assert(seq == Ids({1, eot, 10, 11, 12, 13, last}));
    }
}
