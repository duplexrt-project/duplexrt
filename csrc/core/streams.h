#pragma once

#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <vector>

#include "core/types.h"

namespace duplexrt {

class StreamTransport {
 public:
  virtual ~StreamTransport() = default;
  virtual void send(StreamId edge_id, StreamPacket packet) = 0;
  virtual std::optional<StreamPacket> try_pop(StreamId edge_id, SessionId session_id) = 0;
  virtual bool has_ready(StreamId edge_id, SessionId session_id) const = 0;
  virtual std::optional<CausalStepId> min_pending_step(SessionId session_id) const = 0;
  virtual std::vector<PayloadId> purge_session(SessionId session_id) = 0;
};

class LocalMemoryTransport final : public StreamTransport {
 public:
  void send(StreamId edge_id, StreamPacket packet) override;
  std::optional<StreamPacket> try_pop(StreamId edge_id, SessionId session_id) override;
  bool has_ready(StreamId edge_id, SessionId session_id) const override;
  std::optional<CausalStepId> min_pending_step(SessionId session_id) const override;
  std::vector<PayloadId> purge_session(SessionId session_id) override;

 private:
  static uint64_t make_key(StreamId edge_id, SessionId session_id) {
    return (static_cast<uint64_t>(static_cast<uint32_t>(edge_id)) << 32) |
           static_cast<uint32_t>(session_id);
  }

  mutable std::mutex mu_;
  std::unordered_map<uint64_t, std::deque<StreamPacket>> queues_;
};

class InputStreamBuffer {
 public:
  InputStreamBuffer(StreamId stream_id, StreamDeliveryMode mode, size_t max_queue_depth = 1024);

  // Pushes a new packet; returns overwritten payload ID if LatestFrame mode coalesced a stale packet.
  std::optional<PayloadId> push(StreamPacket packet);

  std::optional<StreamPacket> pop();
  bool has_ready() const;
  std::optional<CausalStepId> min_pending_step() const;
  size_t size() const;
  uint64_t coalesced_drops() const { return coalesced_drops_; }
  StreamDeliveryMode mode() const { return mode_; }
  StreamId stream_id() const { return stream_id_; }

  std::vector<PayloadId> clear();

 private:
  StreamId stream_id_;
  StreamDeliveryMode mode_;
  size_t max_queue_depth_;
  uint64_t coalesced_drops_{0};
  mutable std::mutex mu_;
  std::optional<StreamPacket> latest_slot_;
  std::deque<StreamPacket> lossless_queue_;
};

struct OutputFlushResult {
  CausalStepId confirmed_step{0};
  std::vector<PayloadId> dropped_payloads{};
  bool requires_damping{false};
};

class OutputStreamTracker {
 public:
  OutputStreamTracker(StreamId stream_id, OutputBehavior behavior, int64_t deadline_ns);

  std::optional<PayloadId> enqueue_generated(StreamPacket packet, int64_t now_ns);
  std::optional<StreamPacket> pop_for_delivery();

  // Returns remaining playout slack in nanoseconds before buffer starvation relative to now_ns.
  int64_t playout_slack_ns(int64_t now_ns) const;

  // Returns true when an enabled continuous output stream has an active playout frontier within horizon_ns.
  bool approaching_playout_deadline(int64_t now_ns, int64_t horizon_ns) const;

  // Advances confirmed playout progress up to played_until_ns and returns newly confirmed causal step.
  CausalStepId acknowledge_playout(int64_t played_until_ns);

  // Resolves exact last experienced causal step at interrupt_ns without mutating state.
  CausalStepId resolve_confirmed_step(int64_t interrupt_ns) const;

  // Flushes all unplayed output beyond interrupt_ns and resolves exact last experienced causal step.
  OutputFlushResult barge_in_flush(int64_t interrupt_ns);

  std::vector<PayloadId> clear();
  std::vector<PayloadId> reset_to_step(CausalStepId baseline_step);

  StreamId stream_id() const { return stream_id_; }
  OutputBehavior behavior() const { return behavior_; }
  int64_t deadline_ns() const { return deadline_ns_; }
  CausalStepId confirmed_step() const;
  size_t pending_delivery_count() const;
  bool has_unacknowledged_output() const;
  void advance_confirmed_step(CausalStepId step);
  bool enabled() const;
  std::vector<PayloadId> set_enabled(bool enabled);

 private:
  struct DispatchedRecord {
    int64_t play_start_ns{0};
    int64_t play_end_ns{0};
    CausalStepId max_step{0};
  };

  StreamId stream_id_;
  OutputBehavior behavior_;
  int64_t deadline_ns_;

  mutable std::mutex mu_;
  bool enabled_{true};
  int64_t playout_frontier_ns_{0};
  int64_t confirmed_playout_ns_{0};
  CausalStepId confirmed_step_{0};
  std::deque<StreamPacket> pending_delivery_;
  std::deque<DispatchedRecord> inflight_history_;
};

}  // namespace duplexrt
