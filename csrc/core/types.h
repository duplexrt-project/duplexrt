#pragma once

#include <chrono>
#include <cstdint>
#include <vector>

namespace duplexrt {

using SessionId = int32_t;
using StageId = int32_t;
using StreamId = int32_t;
using CausalStepId = uint64_t;
using PayloadId = uint64_t;

inline int64_t steady_now_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

enum class StreamDeliveryMode : uint8_t {
  kLatestFrame = 0,
  kLosslessEvent = 1,
};

enum class OutputBehavior : uint8_t {
  kContinuous = 0,
  kDiscrete = 1,
};

struct CausalLineageSpan {
  CausalStepId min_step{0};
  CausalStepId max_step{0};
  int64_t t_obs_ns{0};

  void merge(const CausalLineageSpan& other) {
    if (other.max_step == 0) {
      return;
    }
    if (max_step == 0) {
      *this = other;
      return;
    }
    if (other.min_step < min_step) {
      min_step = other.min_step;
    }
    if (other.max_step > max_step) {
      max_step = other.max_step;
    }
    if (other.t_obs_ns > t_obs_ns) {
      t_obs_ns = other.t_obs_ns;
    }
  }
};

struct StreamPacket {
  PayloadId payload_id{0};
  SessionId session_id{-1};
  StreamId stream_id{-1};
  int32_t num_tokens{0};
  int64_t duration_ns{0};
  int64_t target_playout_ns{0};
  CausalLineageSpan lineage{};
  std::vector<uint64_t> tile_keys{};
  std::vector<uint64_t> content_hashes{};
  int64_t tile_ttl_ns{0};
};

}  // namespace duplexrt
