#pragma once
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace fast {
using Ids = std::vector<int>;
constexpr int mask = 126336, eos = 126081, eot = 126348;
inline bool end(int token) { return token == eos || token == eot; }
struct Plan {
    Ids active, pending, head;
    int limit;
};

// Changed rows must be encoded again before their K/V state can be frozen.
// A committed stop token only bounds the search. Earlier gaps still need filling.
inline Plan plan(const Ids &seq, const Ids &encoded, int start, bool refresh) {
    Plan p;
    p.limit = seq.size();
    for (int i = start; i < (int)seq.size(); ++i)
        if (end(seq[i])) {
            p.limit = i;
            break;
        }
    for (int i = 0; i < (int)seq.size(); ++i) {
        bool pending = i >= start && i < p.limit && seq[i] == mask;
        if (pending) {
            p.pending.push_back(i);
            p.head.push_back(p.active.size());
        }
        if (refresh || pending || i >= (int)encoded.size() || encoded[i] != seq[i])
            p.active.push_back(i);
    }
    return p;
}
struct Choice {
    int pos, token;
    double entropy, confidence;
};
inline Choice score(const float *row, int n, int pos) {
    int best = -1;
    for (int i = 0; i < n; ++i) {
        if (!std::isfinite(row[i]))
            throw std::runtime_error("non-finite logits");
        if (i != mask && (best < 0 || row[i] > row[best]))
            best = i;
    }
    double sum = 0, weighted = 0;
    for (int i = 0; i < n; ++i)
        if (i != mask) {
            double delta = double(row[i]) - row[best];
            double v = std::exp(delta);
            sum += v;
            weighted += delta * v;
        }
    return {pos, best, std::log(sum) - weighted / sum, 1 / sum};
}
inline int reveal(Ids &seq, std::vector<Choice> &choices, int remaining, double entropy, double confidence) {
    auto easy = [&](const Choice &c) {
        return c.entropy <= entropy || (confidence < 1 && c.confidence >= confidence);
    };
    std::stable_sort(choices.begin(), choices.end(), [&](const Choice &a, const Choice &b) {
        if (easy(a) != easy(b))
            return easy(a);
        return a.entropy < b.entropy;
    });
    int count = std::count_if(choices.begin(), choices.end(), easy);
    count = std::max(count, std::max(1, (int)std::round(double(choices.size()) / remaining)));
    for (int i = 0; i < count; i++)
        seq[choices[i].pos] = choices[i].token;
    return count;
}

template <class Predict, class Report>
Ids decode(Ids seq, int slots, int block, int steps, int refresh, double entropy, double confidence,
           Predict predict, Report report) {
    int prefix = seq.size(), cap = prefix + slots;
    Ids encoded;
    bool done = false;
    for (int left = prefix; left < cap && !done; left += block) {
        seq.resize(std::min(cap, left + block), mask);
        for (int step = 0; step < steps; ++step) {
            bool full = step == 0 || (refresh && step % refresh == 0);
            auto p = plan(seq, encoded, left, full);
            if (p.pending.empty())
                break;
            auto choices = predict(seq, p);
            encoded = seq;
            auto accepted = reveal(seq, choices, steps - step, entropy, confidence);
            report(seq.size(), p, accepted);
            auto next = plan(seq, encoded, left, false);
            if (next.pending.empty()) {
                if (next.limit < (int)seq.size()) {
                    seq.resize(next.limit + 1);
                    done = true;
                }
                break;
            }
        }
    }
    return seq;
}
} // namespace fast
