#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <numeric>
#include <random>
#include <span>
#include <vector>

namespace mdit::models {

struct LlmGenerateParams {
  int max_new_tokens = 256;
  float temperature = 0.6F;
  float top_p = 0.9F;
  int top_k = 40;
  float repetition_penalty = 1.05F;
  std::uint64_t seed = 42ULL;
  std::vector<std::int32_t> stop_token_ids;
};

struct LlmGenerateResult {
  std::vector<std::int32_t> generated_ids;
  double prefill_ms = 0.0;
  double decode_ms = 0.0;
  bool cancelled = false;
  bool stopped_by_eos = false;
};

using LlmTokenCallback = std::function<void(std::int32_t token_id)>;
using LlmCancelCheck = std::function<bool()>;

// Deterministic host-side token sampler supporting greedy, temperature,
// repetition penalty, top-k, and top-p (nucleus) sampling.
inline std::int32_t sample_next_token(std::span<float> logits,
                                      const LlmGenerateParams &params,
                                      std::span<const std::int32_t> history,
                                      std::mt19937_64 &rng) {
  const int vocab = static_cast<int>(logits.size());
  if (vocab <= 0) {
    return 0;
  }

  // 1. Repetition penalty (HF/llama.cpp convention) applied ONLY to a recent
  //    window of generated tokens and NEVER to stop_token_ids (so EOS is never
  //    suppressed by prompt templates or earlier occurrences).
  if (params.repetition_penalty > 1.0F && !history.empty()) {
    constexpr std::size_t REP_WINDOW = 128;
    const std::size_t start =
        (history.size() > REP_WINDOW) ? (history.size() - REP_WINDOW) : 0U;
    const float pen = params.repetition_penalty;
    const float inv_pen = 1.0F / pen;
    std::vector<std::int32_t> seen(history.begin() + static_cast<std::ptrdiff_t>(start),
                                   history.end());
    std::sort(seen.begin(), seen.end());
    seen.erase(std::unique(seen.begin(), seen.end()), seen.end());
    for (std::int32_t tid : seen) {
      if (tid < 0 || tid >= vocab) {
        continue;
      }
      if (std::find(params.stop_token_ids.begin(), params.stop_token_ids.end(),
                    tid) != params.stop_token_ids.end()) {
        continue;
      }
      float &v = logits[static_cast<std::size_t>(tid)];
      v = (v > 0.0F) ? (v * inv_pen) : (v * pen);
    }
  }

  // 2. Greedy decoding if temperature <= 0 or top_k == 1
  if (params.temperature <= 1.0e-5F || params.top_k == 1) {
    int best_idx = 0;
    float best_val = -std::numeric_limits<float>::infinity();
    for (int i = 0; i < vocab; ++i) {
      const float v = logits[static_cast<std::size_t>(i)];
      if (std::isfinite(v) && v > best_val) {
        best_val = v;
        best_idx = i;
      }
    }
    return static_cast<std::int32_t>(best_idx);
  }

  // 3. Top-K pre-selection (partial_sort on candidate indices)
  const int k = (params.top_k > 0 && params.top_k < vocab)
                    ? params.top_k
                    : std::min(vocab, 256);
  std::vector<std::pair<float, int>> cand;
  cand.reserve(static_cast<std::size_t>(k) + 1U);

  // Fast threshold scan: maintain min-heap of size k in O(V log K).
  auto cmp_min = [](const std::pair<float, int> &a,
                    const std::pair<float, int> &b) {
    return a.first > b.first;
  };
  for (int i = 0; i < vocab; ++i) {
    const float v = logits[static_cast<std::size_t>(i)];
    if (!std::isfinite(v)) {
      continue;
    }
    if (static_cast<int>(cand.size()) < k) {
      cand.emplace_back(v, i);
      if (static_cast<int>(cand.size()) == k) {
        std::make_heap(cand.begin(), cand.end(), cmp_min);
      }
    } else if (v > cand.front().first) {
      std::pop_heap(cand.begin(), cand.end(), cmp_min);
      cand.back() = {v, i};
      std::push_heap(cand.begin(), cand.end(), cmp_min);
    }
  }
  if (cand.empty()) {
    return 0;
  }

  // Sort descending by logit
  std::sort(cand.begin(), cand.end(),
            [](const auto &a, const auto &b) { return a.first > b.first; });

  const float inv_t = 1.0F / params.temperature;
  const float max_l = cand[0].first;
  std::vector<float> probs(cand.size());
  float sum_p = 0.0F;
  for (std::size_t i = 0; i < cand.size(); ++i) {
    const float p = std::exp((cand[i].first - max_l) * inv_t);
    probs[i] = p;
    sum_p += p;
  }
  if (sum_p <= 0.0F || !std::isfinite(sum_p)) {
    return static_cast<std::int32_t>(cand[0].second);
  }
  const float inv_sum = 1.0F / sum_p;
  for (float &p : probs) {
    p *= inv_sum;
  }

  // 4. Top-P (nucleus) truncation
  std::size_t cutoff = probs.size();
  if (params.top_p > 0.0F && params.top_p < 1.0F) {
    float cum = 0.0F;
    for (std::size_t i = 0; i < probs.size(); ++i) {
      cum += probs[i];
      if (cum >= params.top_p) {
        cutoff = i + 1;
        break;
      }
    }
  }

  float trunc_sum = 0.0F;
  for (std::size_t i = 0; i < cutoff; ++i) {
    trunc_sum += probs[i];
  }
  std::uniform_real_distribution<float> dist(0.0F, trunc_sum);
  float r = dist(rng);
  for (std::size_t i = 0; i < cutoff; ++i) {
    r -= probs[i];
    if (r <= 0.0F) {
      return static_cast<std::int32_t>(cand[i].second);
    }
  }
  return static_cast<std::int32_t>(cand[cutoff - 1].second);
}

} // namespace mdit::models
