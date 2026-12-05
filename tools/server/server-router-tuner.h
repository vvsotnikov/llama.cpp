#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <unordered_map>
#include <vector>

namespace {

// Per runtime (device, model and weight format), one active speculative slot.
// Arm zero bypasses the dispatch. Arms 1..topK cut on marginal routed IDs
// 0..topK-1. Further arms cap rows independent of routing.
class RouterCutTuner {
public:
  struct Choice {
    uint64_t key;
    uint32_t arm;
  };

  Choice choose(uint32_t context, uint32_t width, uint32_t topK) {
    unsigned bucket = 0;
    for (; context; context >>= 1) ++bucket;
    const uint64_t key = (uint64_t(bucket) << 32) | width;
    auto &cell = cells_[key];
    if (cell.arms.empty()) cell.arms.resize(topK + width);
    uint32_t chosen = 0;
    if (cell.cycles) {
      // Randomize exploration so a policy does not always get a particular
      // part of the prompt. After warm-up continue exploring for workload drift.
      std::vector<uint32_t> cold;
      for (uint32_t i = 0; i < cell.arms.size(); ++i)
        if (cell.arms[i].samples < 3) cold.push_back(i);
      if (!cold.empty()) chosen = cold[uniform(cold.size())];
      else if (uniform(16) == 0) chosen = uniform(cell.arms.size());
      else {
        for (uint32_t i = 1; i < cell.arms.size(); ++i)
          if (cell.arms[i].rate() > cell.arms[chosen].rate()) chosen = i;
      }
    }
    return {key, chosen};
  }

  void observe(Choice choice, uint32_t committed, double seconds) {
    if (!committed || !(seconds > 0)) return;
    auto &cell = cells_.at(choice.key);
    auto &arm = cell.arms.at(choice.arm);
    arm.tokens = 0.96 * arm.tokens + committed;
    arm.seconds = 0.96 * arm.seconds + seconds;
    ++arm.samples;
    ++cell.cycles;
  }

private:
  struct Arm {
    double tokens = 0, seconds = 0;
    uint64_t samples = 0;
    double rate() const { return seconds > 0 ? tokens / seconds : 0; }
  };
  struct Cell {
    uint64_t cycles = 0;
    std::vector<Arm> arms;
  };
  uint32_t uniform(uint32_t count) { return std::uniform_int_distribution<uint32_t>(0, count - 1)(rng_); }
  std::mt19937 rng_{1729};
  std::unordered_map<uint64_t, Cell> cells_;
};
}
