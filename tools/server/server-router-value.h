#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <unordered_map>

// One instance per loaded model and drafter. An observation is a completed
// cycle at one physical width. The probability model is right-censored at
// the first rejection or the end of the prefix that the target checked.
class RouterValueTuner {
public:
    using Values = std::array<float, 8>;
    struct Decision {
        uint64_t key;
        uint32_t width;
        Values values{};
        Values confidence{};
        bool explore = false;
        bool compare_previous = false;
        uint32_t direct_width = 0;

        uint32_t certain_width(uint32_t top_k) const {
            // A later proposal cannot change an earlier stopping decision.
            // Its total union fits in j*top_k and one extension adds at most top_k.
            for (uint32_t j = 1; j < width; ++j) {
                if (values[j] < 0) return j;
                if (values[j] < (compare_previous ? top_k : j*top_k)) return 0;
            }
            return width;
        }
    };

    Decision choose(uint32_t position, uint32_t width, const Values & confidence, bool use_experts,
                    uint32_t planned_width = 0, bool compare_previous = false) {
        // The drafter can stop on the sampled path. Use the pre-draft horizon
        // for the learner and exploration, then truncate its rule to the offer.
        if (!planned_width) planned_width = width;
        const uint64_t key = (uint64_t(position / 256) << 4) | planned_width;
        Decision decision{key, width, {}, confidence};
        decision.compare_previous = compare_previous;
        auto & cell = cells[key];
        uint32_t fewest = 0;
        for (uint32_t row = 1; row < planned_width; ++row) {
            if (cell.rows[row].visits < cell.rows[fewest].visits) fewest = row;
        }
        // Give each physical width actual timing samples on this device.
        if (cell.rows[fewest].visits < 3 || cell.cycles % 32 == 0) {
            decision.explore = true;
            for (uint32_t i = 0; i < width; ++i) decision.values[i] = i <= fewest ? 1024.f : -1.f;
            return decision;
        }
        double covariance = 0, variance = 0;
        for (uint32_t i = 0; i < planned_width; ++i) {
            covariance += cell.rows[i].cross;
            variance += cell.rows[i].squares;
        }
        const double us_per_expert = use_experts && variance > 0 ? std::max(0.0, covariance / variance) : 0;
        const double us_per_token = cell.cycle_us / cell.tokens;
        double reach = 1, commits = 1;
        std::array<double, 8> values{};
        for (uint32_t row = 0; row < width; ++row) {
            if (row > 0) {
                const auto & stage = cell.survival[row-1];
                const auto & bin = stage.bins[confidence_bin(confidence[row-1])];
                const double base = (stage.hits+1.0)/(stage.trials+2.0);
                reach *= (bin.hits + 5.0*base)/(bin.trials+5.0);
                commits += reach;
            }
            const auto & costs = cell.rows[row];
            values[row] = commits*us_per_token - costs.mean_us + us_per_expert*costs.mean_extra;
        }
        for (uint32_t i = 1; i < width; ++i) {
            // Subtract the best prefix we can already retain. The GPU supplies
            // the corresponding difference of the two cumulative expert unions.
            const double premium = values[i] - values[compare_previous ? i-1 : 0];
            decision.values[i] = us_per_expert > 0 ? float(premium/us_per_expert)
                                                   : (premium > 0 ? 1024.f : -1.f);
        }
        return decision;
    }

    void observe(const Decision & decision, uint32_t rows, int extra, uint32_t tested,
                 uint32_t matches, uint32_t committed, double target_us, double cycle_us) {
        if ((extra < 0 && !decision.direct_width) || !rows || rows > decision.width ||
                !committed || target_us <= 0 || cycle_us <= 0) return;
        auto & cell = cells.at(decision.key);
        auto & cost = cell.rows[rows-1];
        if (extra >= 0) ++cost.visits;
        if (extra >= 0 && cell.cycles > 0) {
            // The first observation includes creation of the graph bank.
            const double n = ++cost.samples;
            const double dc = extra - cost.mean_extra;
            cost.mean_extra += dc/n;
            cost.mean_us += (target_us-cost.mean_us)/n;
            cost.squares += dc*(extra-cost.mean_extra);
            cost.cross += dc*(target_us-cost.mean_us);
        }
        for (uint32_t i = 0; i < tested && i + 1 < decision.width; ++i) {
            auto & stage = cell.survival[i];
            auto & bucket = stage.bins[confidence_bin(decision.confidence[i])];
            ++stage.trials;
            ++bucket.trials;
            if (i >= matches) break;
            ++stage.hits;
            ++bucket.hits;
        }
        cell.cycle_us += cycle_us;
        cell.tokens += committed;
        ++cell.cycles;
    }

private:
    struct Count { uint64_t hits = 0, trials = 0; };
    struct Stage : Count { std::array<Count, 6> bins{}; };
    struct Cost {
        uint64_t visits = 0, samples = 0;
        double mean_extra = 0, mean_us = 0, squares = 0, cross = 0;
    };
    struct Cell {
        std::array<Cost, 8> rows{};
        std::array<Stage, 7> survival{};
        uint64_t cycles = 0, tokens = 0;
        double cycle_us = 0;
    };
    static size_t confidence_bin(float p) {
        constexpr std::array<float, 5> thresholds{.25f, .5f, .75f, .9f, .98f};
        return std::upper_bound(thresholds.begin(), thresholds.end(), p)-thresholds.begin();
    }
    std::unordered_map<uint64_t, Cell> cells;
};

// Choose how much real draft work to do before target verification. A device
// action competes with the ordinary verifier at *each* legal draft depth.
class RouterHorizonTuner {
public:
    static bool enabled(const std::string & mode) {
        return mode == "joint-native" || mode == "joint-value" || mode == "joint-confidence";
    }

    struct Choice {
        uint64_t key;
        uint32_t arm, depth;
        bool routed;
    };

    Choice choose(uint32_t position, uint32_t limit, bool previous_match, bool allow_router) {
        uint32_t bucket = 0;
        for (auto v = position / 512; v; v >>= 1) ++bucket;
        const uint64_t key = (uint64_t(bucket) << 8) | (limit << 1) | allow_router;
        auto & cell = cells[key];
        const uint32_t count = limit * (allow_router ? 2 : 1);
        uint32_t best = 0, least = 0;
        double best_rate = 0;
        for (uint32_t i = 0; i < count; ++i) {
            const auto & arm = cell.arms[i];
            if (arm.visits < cell.arms[least].visits) least = i;
            if (!arm.visits) continue;
            const auto & local = arm.history[previous_match];
            // Pool rare observations across both histories. Minutes or tokens
            // from a different device, quantization or drafter never enter.
            const double n = std::min<double>(arm.visits, 8);
            const double rate = (local.tokens + n * arm.all.tokens / arm.visits) /
                                (local.us + n * arm.all.us / arm.visits);
            if (rate > best_rate) {
                best = i;
                best_rate = rate;
            }
        }
        if (cell.arms[least].visits < 3 || cell.cycles % 32 == 0) best = least;
        return {key, best, best % limit + 1, best >= limit};
    }

    void observe(const Choice & choice, bool previous_match, uint32_t committed, double us) {
        if (!committed || us <= 0) return;
        auto & cell = cells.at(choice.key);
        auto & arm = cell.arms[choice.arm];
        ++cell.cycles;
        ++arm.visits;
        arm.all.add(committed, us);
        arm.history[previous_match].add(committed, us);
    }

private:
    struct Total {
        double tokens = 0, us = 0;
        void add(uint32_t n, double t) { tokens += n; us += t; }
    };
    struct Arm {
        unsigned visits = 0;
        Total all, history[2];
    };
    struct Cell {
        uint64_t cycles = 0;
        std::array<Arm, 14> arms{};
    };
    std::unordered_map<uint64_t, Cell> cells;
};
