#pragma once

#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "core/state_pool.h"
#include "core/streams.h"
#include "core/types.h"

namespace duplexrt {

struct StageSpec {
  StageId stage_id{0};
  std::string name{};
  std::vector<StreamId> external_inputs{};
  std::vector<StreamId> internal_inputs{};
  std::vector<StreamId> internal_outputs{};
  std::vector<StreamId> external_outputs{};
  int32_t num_slices{1};
  bool urgent_output_stage{false};
  int64_t preemption_slack_ns{25'000'000};  // 25 ms default urgent preemption window
  std::vector<int32_t> batch_buckets{1, 2, 4, 8, 16, 32};
  std::vector<int32_t> token_buckets{
      1, 16, 32, 48, 64, 96, 128, 192, 256, 384, 512, 640, 768, 1024, 1280, 1536, 2048, 3072, 4096};
};

struct StreamSpec {
  StreamId stream_id{0};
  std::string name{};
  bool is_input{true};
  StreamDeliveryMode delivery_mode{StreamDeliveryMode::kLatestFrame};
  OutputBehavior output_behavior{OutputBehavior::kContinuous};
  int64_t deadline_ns{20'000'000};
  size_t max_queue_depth{1024};
};

struct ScheduledBatchItem {
  SessionId session_id{-1};
  CausalLineageSpan lineage{};
  int32_t total_input_tokens{0};
  int64_t playout_slack_ns{0};
  std::vector<StreamPacket> packets{};
};

struct ScheduledTask {
  uint64_t task_id{0};
  StageId stage_id{-1};
  int32_t slice_idx{0};
  int32_t num_slices{1};
  int32_t batch_bucket{1};
  int32_t token_bucket{1};
  bool preempted_inflight_slice{false};
  std::vector<ScheduledBatchItem> items{};

  bool is_final_slice() const { return (slice_idx + 1) >= num_slices; }
  std::vector<SessionId> session_ids() const {
    std::vector<SessionId> out;
    out.reserve(items.size());
    for (const auto& it : items) {
      out.push_back(it.session_id);
    }
    return out;
  }
};

struct BargeInRollbackPlan {
  SessionId session_id{-1};
  CausalStepId confirmed_step{0};
  int64_t rollback_duration_ns{0};
  std::vector<PayloadId> dropped_payloads{};
  std::vector<StreamId> damped_output_streams{};
  // Per registered RecurrentSnapshotArena index -> SlotCopyOp for single-copy device restore.
  std::vector<std::pair<int32_t, SlotCopyOp>> recurrent_restore_ops{};
  // Per registered PagedKVArena -> physical slots whose in-place t_obs_ns anchor was rewound.
  std::vector<KVTobsRestoreOp> kv_tobs_restore_ops{};
};

struct CausalTailResetPlan {
  SessionId session_id{-1};
  CausalStepId baseline_step{0};
  int32_t rewound_kv_tokens{0};
  std::vector<PayloadId> dropped_payloads{};
  std::vector<std::pair<int32_t, SlotCopyOp>> recurrent_snapshot_ops{};
};

struct SchedulerTelemetry {
  uint64_t tasks_scheduled{0};
  uint64_t slices_executed{0};
  uint64_t slice_preemptions{0};
  uint64_t barge_in_rollbacks{0};
  uint64_t last_rollback_ns{0};
  uint64_t max_rollback_ns{0};
};

class TimelineScheduler {
 public:
  TimelineScheduler(std::shared_ptr<StreamTransport> transport = nullptr);

  void register_stream_spec(const StreamSpec& spec);
  void register_stage_spec(StageSpec spec);
  int32_t attach_kv_arena(std::shared_ptr<PagedKVArena> arena);
  int32_t attach_recurrent_arena(std::shared_ptr<RecurrentSnapshotArena> arena);

  void open_session(SessionId session_id);
  std::vector<PayloadId> close_session(SessionId session_id);
  bool has_session(SessionId session_id) const;

  // Pushes an external input packet, assigning a fresh monotonic CausalStepId on arrival.
  // Returns overwritten payload ID if a LatestFrame slot coalesced a stale unconsumed packet.
  std::optional<PayloadId> push_external_input(
      SessionId session_id,
      StreamId stream_id,
      PayloadId payload_id,
      int32_t num_tokens,
      int64_t t_obs_ns,
      std::vector<uint64_t> tile_keys = {},
      std::vector<uint64_t> content_hashes = {},
      int64_t tile_ttl_ns = 0);

  // Selects the next micro-batch slice to execute at now_ns, enforcing <= 2 ms slice preemption
  // whenever an urgent output-producing stage crosses its playout slack threshold.
  std::optional<ScheduledTask> schedule_next(int64_t now_ns);

  // Completes a slice of a scheduled task. When slice_idx + 1 == num_slices, publishes generated
  // packets to internal transport edges and external output trackers with inherited CausalLineageSpan.
  // Returns any payload IDs immediately discarded because their target external output stream is disabled.
  std::vector<PayloadId> complete_task_slice(
      uint64_t task_id,
      int32_t slice_idx,
      const std::vector<StreamPacket>& emitted_packets,
      int64_t now_ns);

  // Pops ready output packets for delivery to external clients.
  std::optional<StreamPacket> pop_external_output(SessionId session_id, StreamId stream_id);
  int64_t session_min_output_slack_ns(SessionId session_id, int64_t now_ns) const;

  // Returns true when any urgent stage is ready or an active continuous output stream is approaching
  // its playout preemption horizon, requiring intermediate slice pacing on the device stream.
  bool requires_slice_sync(int64_t now_ns) const;

  // Returns true when a multi-slice non-urgent stage can safely coalesce into a single whole-stage
  // pass without risking deadline misses on any active continuous output stream or ready urgent stage.
  bool can_coalesce_slices(int64_t now_ns) const;

  // Enables or disables an external output stream for a session. Disabling flushes unplayed
  // packets on that stream and returns their payload IDs for immediate reclamation.
  std::vector<PayloadId> set_output_enabled(SessionId session_id, StreamId stream_id, bool enabled);
  bool is_output_enabled(SessionId session_id, StreamId stream_id) const;

  // Advances confirmed playout progress and retires obsolete CoW pages & recurrent snapshots.
  CausalStepId acknowledge_output_playout(
      SessionId session_id, StreamId stream_id, int64_t played_until_ns);

  // Executes full-duplex barge-in: flushes unplayed outputs, purges speculative inter-stage packets,
  // rewinds all PagedKV arenas, and returns exact single-copy RecurrentSnapshotArena restore ops.
  BargeInRollbackPlan barge_in(SessionId session_id, int64_t interrupt_ns);

  // Atomically resets transient causal KV tail, pending/inflight queues, and recurrent baseline at turn boundaries.
  CausalTailResetPlan reset_session_causal_tail(SessionId session_id);

  uint64_t input_coalesced_drops(SessionId session_id, StreamId stream_id) const;
  bool input_has_ready(SessionId session_id, StreamId stream_id) const;
  CausalStepId session_committed_step(SessionId session_id) const;
  CausalStepId session_latest_step(SessionId session_id) const;
  SchedulerTelemetry telemetry() const;
  void reset_telemetry();

  std::shared_ptr<StreamTransport> transport() const { return transport_; }

 private:
  struct SessionState {
    SessionId session_id{-1};
    CausalStepId next_step_id{1};
    CausalStepId active_latest_step{0};
    CausalStepId committed_step{0};
    std::optional<CausalStepId> min_unacked_generator_step{};
    std::unordered_map<StreamId, std::unique_ptr<InputStreamBuffer>> inputs{};
    std::unordered_map<StreamId, std::unique_ptr<OutputStreamTracker>> outputs{};
  };

  struct InFlightSlicedTask {
    ScheduledTask task{};
    int32_t next_slice_idx{0};
  };

  bool session_ready_for_stage_locked(const SessionState& sess, const StageSpec& stage) const;
  bool requires_slice_sync_locked(int64_t now_ns) const;
  int64_t session_min_slack_locked(const SessionState& sess, int64_t now_ns) const;
  int64_t stage_min_slack_locked(
      const SessionState& sess, const StageSpec& stage, int64_t now_ns) const;
  static int32_t select_bucket(const std::vector<int32_t>& buckets, int32_t value);
  ScheduledTask build_stage_batch_locked(const StageSpec& stage, int64_t now_ns, bool preempting);
  void commit_session_watermark_locked(SessionId session_id);

  std::shared_ptr<StreamTransport> transport_;
  mutable std::mutex mu_;

  std::unordered_map<StreamId, StreamSpec> stream_specs_;
  std::vector<StageSpec> stage_order_;
  std::unordered_map<StageId, size_t> stage_idx_by_id_;

  std::vector<std::shared_ptr<PagedKVArena>> kv_arenas_;
  std::vector<std::shared_ptr<RecurrentSnapshotArena>> recurrent_arenas_;

  std::unordered_map<SessionId, SessionState> sessions_;
  std::optional<InFlightSlicedTask> paused_sliced_task_;
  std::unordered_map<uint64_t, ScheduledTask> active_tasks_;

  uint64_t next_task_id_{1};
  SchedulerTelemetry telem_{};
};

}  // namespace duplexrt
