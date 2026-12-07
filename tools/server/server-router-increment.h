#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <random>
#include <unordered_map>

// Fit the extra time for each adjacent pair of physical widths on this loaded device.
// Both randomized arms observe the same candidate prefix's union, including on the shorter arm.
class RouterIncrementTuner {
public:
    explicit RouterIncrementTuner(bool use_anchor_cost = false) : anchor_cost(use_anchor_cost) {}
    bool uses_anchor_cost() const { return anchor_cost; }
    using Probs = std::array<float, 7>;
    using Bounds = std::array<float, 8>;
    struct Plan {
        uint64_t key;
        int offered;
        int horizon; // Width available before sampling any of this offer.
        int probe;   // Assigned physical width for a calibration observation.
        int direct;  // A positive width is determined before routing.
        Probs q;
        Bounds bounds{};
        bool native_probe = false;
        double dispatch_us = 0;
        bool longest = false;

        // Only the latest possibly affordable prefix can be a guaranteed choice.
        // Earlier failures do not rule out a later affordable verification width.
        int certain_longest_width() const {
            for (int j = offered - 1; j > 0; --j) {
                if (bounds[j] >= 0) return bounds[j] >= 8*j ? j + 1 : 0;
            }
            return 1;
        }
    };

    Plan choose(uint32_t kv, int horizon, int offered, const Probs & q, bool experts, bool explore = true, bool impute = false) {
        uint32_t bucket = 0;
        for (; kv > 1; kv >>= 1) ++bucket;
        const uint64_t key = (uint64_t(bucket) << 4) | horizon;
        Plan plan{key, offered, horizon, 0, offered, q};
        if (offered < 2 || offered > horizon || horizon > 8) return plan;
        auto & cell = cells[key];
        plan.dispatch_us = cell.dispatch_us;
        // A temporary native fallback can occur at a cache boundary. Retry
        // sparsely without paying to probe the same unsupported geometry every cycle.
        if (++cell.calls <= std::max(uint64_t(2), cell.retry_after)) return plan;
        // A drafter can stop early based on a later proposal. Assign against the
        // pre-draft horizon, then clip to the rows actually present. Scarce
        // complete offers must not keep the server in continuous exploration.
        const bool warming = cell.usable_probes < 16u*uint32_t(horizon) && cell.attempts < 32u*uint32_t(horizon);
        if (explore && (warming || std::uniform_int_distribution<int>(0, 15)(rng) == 0)) {
            // Draw the width independently of q and routing. Each full observation
            // also provides uncensored conditional acceptance through the first rejection.
            ++cell.attempts;
            const int assigned = std::bernoulli_distribution(.5)(rng) ? horizon :
                    std::uniform_int_distribution<int>(1, horizon-1)(rng);
            plan.probe = std::min(offered, assigned);
            // Within every four independent assignments of a width, use the
            // native verifier for one randomly selected control. Select against
            // the pre-draft horizon so an early end cannot change earlier rows.
            if (!anchor_cost) {
                auto & order = cell.route_order[assigned-1];
                const unsigned position = order.draws++ % 4;
                if (position == 0) order.native_at = std::uniform_int_distribution<unsigned>(0,3)(path_rng);
                plan.native_probe = position == order.native_at;
                if (plan.native_probe) {
                    plan.direct = plan.probe;
                    return plan;
                }
            }
            plan.bounds.fill(56);
            if (plan.probe < offered) plan.bounds[plan.probe] = -1;
            plan.direct = 0;
            return plan;
        }
        if (!cell.fitted) return plan;
        if (anchor_cost) {
            cell.choose_longest(plan);
            return plan;
        }
        plan.bounds.fill(56);
        double reach = 1;
        for (int j = 1; j < offered; ++j) {
            // Losing confidence metadata for a later draft cannot undo an
            // earlier cutoff. Leave the unresolved tail at native verification.
            if (!(q[j-1] > 0 && q[j-1] <= 1)) break;
            const Stage & stage = cell.stages[j];
            const int bin = prob_bin(q[j-1]);
            reach *= stage.acceptance(bin);
            const double value = reach + interpolate(cell.future[j+1], reach);
            const double surplus_us = value / cell.rate - stage.delta_us;
            const double slope = experts ? stage.price : 0;
            plan.bounds[j] = slope > 0 ? float(stage.center + surplus_us/slope) : (surplus_us >= 0 ? 56.f : -1.f);
            if (slope > 0 && plan.bounds[j] >= 0 && plan.bounds[j] < 8*j) {
                const double charge = cell.dispatch_us/(horizon-1);
                plan.bounds[j] = stage.price_consultation(bin, plan.bounds[j], charge, impute);
            }
            if (plan.direct == offered && plan.bounds[j] < 8*j) {
                plan.direct = plan.bounds[j] < 0 ? j : 0;
            }
        }
        return plan;
    }

    void observe(const Plan & plan, int physical, int packed, int available, int emitted,
                 double cycle_us, bool experts, double target_us = 0) {
        auto it = cells.find(plan.key);
        if (it == cells.end() || cycle_us <= 0 || emitted <= 0) return;
        auto & cell = it->second;
        if (!plan.probe) return;
        const bool complete = plan.offered == plan.horizon && plan.offered >= 2 && plan.offered <= 8;
        const bool assigned = physical == plan.probe && physical >= 1 && physical <= plan.offered;
        if (plan.native_probe) {
            if (complete && assigned && target_us > 0) {
                cell.native_time[physical-1].add(0, target_us);
                ++cell.usable_probes;
            }
            return;
        }
        if (packed < 0) {
            cell.retry_after = cell.calls + cell.retry_delay;
            cell.retry_delay = std::min(512u, cell.retry_delay*2);
            return;
        }
        if (!complete || !assigned || available < 1 || available > physical || (packed & (1 << 28))) return;
        cell.retry_delay = 32;
        int count = 0;
        for (int j = 1; j < plan.offered; ++j) {
            const int added = (packed >> (4*(j-1))) & 15;
            if (added > 8 || !(plan.q[j-1] > 0 && plan.q[j-1] <= 1)) return;
        }
        if (anchor_cost) cell.observe_anchor(plan, physical, packed, cycle_us);
        if (target_us > 0) cell.routed_time[physical-1].add(0, target_us);
        ++cell.usable_probes;
        for (int j = 1; j < plan.offered; ++j) {
            count += (packed >> (4*(j-1))) & 15;
            auto & stage = cell.stages[j];
            auto & b = stage.bins[prob_bin(plan.q[j-1])];
            ++b.offers;
            ++b.counts[count];
            b.experts += count;
            // Width j contains j-1 drafts. The next proposal is only observed
            // when the verifier reached it, before an earlier rejection.
            if (physical > j && available >= j) {
                ++b.trials;
                b.hits += available > j;
                ++stage.trials;
                stage.hits += available > j;
            }
            if (physical == j) stage.shorter.add(count, cycle_us);
            if (physical == j+1) stage.longer.add(count, cycle_us);
        }
        cell.time += cycle_us;
        cell.tokens += emitted;
        if (++cell.probes % 16 == 0) {
            if (anchor_cost) cell.fit_anchor(plan.offered);
            else cell.fit(plan.offered, experts);
        }
    }

private:
    struct Moments {
        unsigned n = 0;
        double x = 0, y = 0, xx = 0, xy = 0, yy = 0;
        void add(double c, double us) {
            ++n;
            const double dx = c-x, dy = us-y;
            x += dx/n;
            y += dy/n;
            xx += dx*(c-x);
            xy += dx*(us-y);
            yy += dy*(us-y);
        }
        double slope() const { return xx > 0 ? xy/xx : 0; }
        double slope_variance() const {
            return n > 2 && xx > 0 ? std::max(0., yy-xy*slope())/((n-2)*xx) : HUGE_VAL;
        }
    };
    struct Bin {
        unsigned offers = 0, trials = 0, hits = 0;
        double experts = 0;
        std::array<unsigned,57> counts{};
        // P(C <= i) and E[C * 1(C <= i)] for this confidence bin.
        std::array<double,57> cumulative_p{}, cumulative_cost{};
    };
    struct Stage {
        std::array<Bin,8> bins{};
        unsigned trials = 0, hits = 0;
        Moments shorter, longer;
        double center = 0, delta_us = 0, price = 0;
        int observed_min = 0, observed_max = 0;
        void fit_union_distribution() {
            std::array<unsigned,57> total{};
            unsigned samples = 0;
            for (const auto & bin : bins) {
                samples += bin.offers;
                for (size_t c = 0; c < total.size(); ++c) total[c] += bin.counts[c];
            }
            observed_min = 0;
            observed_max = int(total.size())-1;
            while (!total[observed_min]) ++observed_min;
            while (!total[observed_max]) --observed_max;
            for (auto & bin : bins) {
                double probability = 0, weighted_cost = 0;
                for (int c = 0; c <= observed_max; ++c) {
                    const double mass = (bin.counts[c] + 8.0*total[c]/samples)/(bin.offers+8.);
                    probability += mass;
                    weighted_cost += c*mass;
                    bin.cumulative_p[c] = probability;
                    bin.cumulative_cost[c] = weighted_cost;
                }
            }
        }
        float price_consultation(int k, float cap, double share_us, bool impute) const {
            if (cap < observed_min) return -1;
            if (cap >= observed_max) return 56;
            const auto & bin = bins[k];
            const int i = int(cap);
            const double p = bin.cumulative_p[i];
            const double partial = bin.cumulative_cost[i];
            const double lose_stop = price*std::max(0., cap*p - partial);
            const double lose_keep = price*std::max(0., bin.cumulative_cost[observed_max] - partial - cap*(1.-p));
            if (!impute && std::min(lose_stop,lose_keep) > share_us) return cap;
            return lose_keep <= lose_stop ? 56.f : -1.f;
        }
        double acceptance(int k) const {
            const double prior = (hits+1.)/(trials+2.);
            return (bins[k].hits+8*prior)/(bins[k].trials+8.);
        }
    };
    static int prob_bin(float q) {
        constexpr std::array<float,7> edges{.1f,.25f,.5f,.75f,.9f,.98f,.999f};
        return int(std::upper_bound(edges.begin(), edges.end(), q) - edges.begin());
    }
    using Grid = std::array<double,17>;
    static double interpolate(const Grid & grid, double probability) {
        const double x = std::clamp(probability, 0., 1.) * (grid.size()-1);
        const auto i = size_t(x);
        return i+1 == grid.size() ? grid[i] : grid[i]+(x-i)*(grid[i+1]-grid[i]);
    }
    struct Cell {
        std::array<Stage,8> stages{};
        std::array<Grid,9> future{};
        struct ProbeOrder { unsigned draws = 0, native_at = 0; };
        std::array<ProbeOrder,8> route_order{};
        std::array<Moments,8> native_time{}, routed_time{};
        double dispatch_us = 0;
        uint64_t usable_probes = 0;
        int probes = 0;
        uint64_t attempts = 0;
        uint64_t calls = 0;
        uint64_t retry_after = 0;
        unsigned retry_delay = 32;
        bool fitted = false;
        double tokens = 0, time = 0, rate = 0;
        std::array<Moments, 8> width_price{}, width_cost{};
        double expert_us = 0;

        void observe_anchor(const Plan & plan, int physical, int packed, double cycle_us) {
            int cumulative = 0, selected = 0;
            double expected = 0;
            // Center demand on this offer's randomized assignment distribution.
            for (int j = 1; j < plan.offered; ++j) {
                cumulative += (packed >> (4*(j-1))) & 15;
                if (j+1 == physical) selected = cumulative;
                expected += cumulative * (j+1 == plan.offered ? .5 : .5/(plan.offered-1));
            }
            width_price[physical-1].add(selected-expected, cycle_us);
            width_cost[physical-1].add(selected, cycle_us);
        }

        void fit_anchor(int offered) {
            double xx = 0, xy = 0, yy = 0;
            unsigned samples = 0;
            for (int j = 0; j < offered; ++j) {
                const auto & m = width_price[j];
                if (m.n < 3) return;
                xx += m.xx;
                xy += m.xy;
                yy += m.yy;
                samples += m.n;
            }
            const double slope = xx > 0 ? xy/xx : 0;
            const double se = xx > 0 ? std::sqrt(std::max(0., yy-xy*slope)/((samples-offered-1)*xx)) : HUGE_VAL;
            expert_us = std::max(0., slope-1.64*se);
            rate = tokens/time;
            fitted = true;
        }

        void choose_longest(Plan & plan) const {
            plan.longest = true;
            plan.bounds.fill(56);
            double reach = 1, expected_tokens = 0;
            for (int j = 1; j < plan.offered; ++j) {
                const float q = plan.q[j-1];
                if (!(q > 0 && q <= 1)) break;
                reach *= stages[j].acceptance(prob_bin(q));
                expected_tokens += reach;
                const auto & width = width_cost[j];
                const double base_us = width.y-width_cost[0].y-expert_us*width.x;
                const double margin_us = expected_tokens/rate-base_us;
                plan.bounds[j] = expert_us > 0 ? float(margin_us/expert_us) : (margin_us >= 0 ? 56.f : -1.f);
            }
            plan.direct = plan.certain_longest_width();
        }

        void fit(int offered, bool experts) {
            for (int j = 1; j < offered; ++j) {
                if (std::min(stages[j].shorter.n, stages[j].longer.n) < 3) return;
            }
            // Compare randomized target timings within the same physical
            // width. Only charge the positive lower estimate of the overhead.
            double weighted = 0, weight = 0, variance = 0;
            for (int j = 0; j < offered; ++j) {
                const auto & native = native_time[j];
                const auto & routed = routed_time[j];
                if (std::min(native.n, routed.n) < 2) continue;
                const double w = 1./(1./native.n + 1./routed.n);
                weighted += w*(routed.y-native.y);
                variance += w*w*(native.yy/(native.n-1)/native.n + routed.yy/(routed.n-1)/routed.n);
                weight += w;
            }
            dispatch_us = weight > 0 ? std::max(0., (weighted-1.64*std::sqrt(variance))/weight) : 0.;
            rate = tokens/time;
            for (int j = offered-1; j >= 1; --j) {
                auto & s = stages[j];
                s.fit_union_distribution();
                const auto & a = s.shorter;
                const auto & b = s.longer;
                double total = 0;
                for (auto & bin : s.bins) total += bin.experts;
                s.center = total/probes;
                s.delta_us = (b.y + b.slope()*(s.center-b.x)) - (a.y + a.slope()*(s.center-a.x));
                const double uncertainty = std::sqrt(a.slope_variance()+b.slope_variance());
                s.price = experts ? std::max(0., b.slope()-a.slope()-1.64*uncertainty) : 0;
                // Future proposals have not been admitted. Integrate their value
                // over previously seen offers, never over the current draft suffix.
                for (size_t g = 0; g < future[j].size(); ++g) {
                    const double prior = double(g)/(future[j].size()-1);
                    double option = 0;
                    for (int k = 0; k < int(s.bins.size()); ++k) {
                        auto & bin = s.bins[k];
                        if (!bin.offers) continue;
                        const double reach = prior*s.acceptance(k);
                        const double cost = s.delta_us + s.price*(bin.experts/bin.offers-s.center);
                        option += bin.offers*std::max(0., reach+interpolate(future[j+1],reach)-rate*cost);
                    }
                    future[j][g] = option/probes;
                }
            }
            fitted = true;
        }
    };
    bool anchor_cost;
    std::unordered_map<uint64_t, Cell> cells;
    std::mt19937 rng{39971}, path_rng{125159};
};
