#pragma once

#include "cuda/runtime.hpp"
#include "types.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace mdit::models {

struct PromptCacheKey {
  std::vector<std::int32_t> token_ids;
  int strip_prefix = 0;
  int valid_len = 0;

  bool operator==(const PromptCacheKey &other) const noexcept {
    return strip_prefix == other.strip_prefix && valid_len == other.valid_len &&
           token_ids == other.token_ids;
  }
};

// Bounded LRU cache storing encoded BF16 text-encoder outputs in host RAM
// (zero GPU VRAM footprint). Owned per recipe instance so entries are scoped
// to a specific text-encoder weight & tap layout and automatically freed on
// recipe unload.
class HostPromptCache {
public:
  explicit HostPromptCache(std::size_t max_entries = 8U,
                           std::size_t max_bytes = 256ULL * 1024ULL * 1024ULL)
      : max_entries_(max_entries), max_bytes_(max_bytes) {}

  bool try_fetch(const PromptCacheKey &key, DeviceId dev, cudaStream_t stream,
                 gpu::DeviceBuffer<__nv_bfloat16> &out) {
    for (auto &entry : entries_) {
      if (entry.key == key) {
        entry.tick = ++clock_;
        const std::size_t count = entry.bf16_data.size();
        out = gpu::DeviceBuffer<__nv_bfloat16>(dev, count);
        if (count > 0U) {
          gpu::check_cuda(
              cudaMemcpyAsync(out.data(), entry.bf16_data.data(), out.bytes(),
                              cudaMemcpyHostToDevice, stream),
              "HostPromptCache H2D copy");
          gpu::check_cuda(cudaStreamSynchronize(stream),
                          "HostPromptCache H2D sync");
        }
        return true;
      }
    }
    return false;
  }

  void store(PromptCacheKey key, cudaStream_t stream,
             const gpu::DeviceBuffer<__nv_bfloat16> &buf) {
    const std::size_t bytes = buf.bytes();
    if (bytes == 0U || bytes > max_bytes_ || max_entries_ == 0U) {
      return;
    }

    std::vector<std::uint16_t> host_data(buf.size());
    gpu::check_cuda(
        cudaMemcpyAsync(host_data.data(), buf.data(), bytes,
                        cudaMemcpyDeviceToHost, stream),
        "HostPromptCache D2H copy");
    gpu::check_cuda(cudaStreamSynchronize(stream), "HostPromptCache D2H sync");

    const std::uint64_t tick = ++clock_;
    for (auto &entry : entries_) {
      if (entry.key == key) {
        total_bytes_ -= entry.bf16_data.size() * sizeof(std::uint16_t);
        entry.bf16_data = std::move(host_data);
        entry.tick = tick;
        total_bytes_ += bytes;
        evict_if_needed();
        return;
      }
    }

    entries_.push_back(Entry{std::move(key), std::move(host_data), tick});
    total_bytes_ += bytes;
    evict_if_needed();
  }

  void clear() noexcept {
    entries_.clear();
    total_bytes_ = 0U;
  }

private:
  struct Entry {
    PromptCacheKey key;
    std::vector<std::uint16_t> bf16_data;
    std::uint64_t tick = 0U;
  };

  void evict_if_needed() {
    while (entries_.size() > max_entries_ || total_bytes_ > max_bytes_) {
      auto oldest = std::min_element(
          entries_.begin(), entries_.end(),
          [](const Entry &a, const Entry &b) { return a.tick < b.tick; });
      if (oldest == entries_.end()) {
        break;
      }
      total_bytes_ -= oldest->bf16_data.size() * sizeof(std::uint16_t);
      entries_.erase(oldest);
    }
  }

  std::size_t max_entries_;
  std::size_t max_bytes_;
  std::size_t total_bytes_ = 0U;
  std::uint64_t clock_ = 0U;
  std::vector<Entry> entries_;
};

} // namespace mdit::models
