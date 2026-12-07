#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <random>
#include <unordered_map>

// One tuner per loaded model and drafter, with a separate cell per KV bucket
// and actual offer width. The draft horizon is supplied by the caller.
class RouterBudgetTuner {
public:
    struct Decision {
        uint64_t key;
        int budget;
        int native;
        int incumbent;
        double exploration;

        double probability(int first, int end) const {
            // Half of the calibration distribution is native. The other half
            // is uniform across the genuine routed budgets [0, native).
            const int routed = std::min(end, native) - std::min(first, native);
            const double pilot = .5 * (double(routed) / native + (end > native));
            return exploration * pilot + (incumbent >= first && incumbent < end ? 1 - exploration : 0);
        }
    };

    Decision choose(uint32_t position, int width, int top_k) {
        const int native = (width - 1) * top_k;
        uint32_t bucket = 0;
        for (; position; position >>= 1) ++bucket;
        const uint64_t key = (uint64_t(bucket) << 32) | native;
        auto & cell = cells[key];
        const int best = cell.best(native);
        const double explore = cell.visits < 2 ? 0 : cell.visits < 14 ? 1 : .125;
        int chosen = best;
        if (explore > 0 && std::bernoulli_distribution(explore)(rng)) {
            chosen = std::bernoulli_distribution(.5)(rng) ? native : std::uniform_int_distribution<int>(0, native-1)(rng);
        }
        return {key, chosen, native, best, explore};
    }

    void observe(const Decision & d, int first, int end, int tokens, double us, bool share) {
        if (first < 0 || first > d.budget || end <= d.budget || end > d.native+1 || tokens <= 0 || us <= 0) return;
        if (!share) {
            first = d.budget;
            end = first + 1;
        }
        const double prob = d.probability(first, end);
        if (prob <= 0) return;
        auto & cell = cells.at(d.key);
        const double weight = 1/prob;
        for (int cap = first; cap < end; ++cap) {
            auto & arm = cell.arms[cap];
            arm.weight += weight;
            arm.weight_squared += weight*weight;
            arm.tokens += weight*tokens;
            arm.us += weight*us;
        }
        ++cell.visits;
    }

private:
    struct Arm {
        double weight = 0, weight_squared = 0, tokens = 0, us = 0;
    };
    struct Cell {
        // At most eight target rows and eight experts per row in this backend.
        std::array<Arm, 57> arms{};
        uint64_t visits = 0;
        int best(int native) const {
            const auto & base = arms[native];
            if (base.weight == 0) return native;
            int chosen = native;
            double rate = base.tokens/base.us;
            for (int cap = native-1; cap >= 0; --cap) {
                const auto & a = arms[cap];
                if (a.weight == 0) continue;
                const double ess = a.weight*a.weight/a.weight_squared;
                if (ess + 1e-8 < 2) continue;
                const double n = ess*a.tokens/a.weight + 4*base.tokens/base.weight;
                const double t = ess*a.us/a.weight + 4*base.us/base.weight;
                if (n/t > rate) {
                    chosen = cap;
                    rate = n/t;
                }
            }
            return chosen;
        }
    };
    std::unordered_map<uint64_t, Cell> cells;
    std::mt19937 rng{4937};
};
