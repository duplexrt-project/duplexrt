#pragma once

#include <cstdint>
#include <deque>
#include <mutex>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>

#include "core/types.h"

namespace duplexrt {

struct TileUpsertPlan {
  // Indices into the caller's input tile array that actually changed and must be encoded & written.
  std::vector<int32_t> dirty_tile_indices{};
  // Flat physical token slots (page_id * page_size + offset) for dirty tiles only.
  std::vector<int32_t> write_phys_slots{};
  // Flat physical token slots of reused unchanged tiles whose t_obs_ns anchor shifted.
  std::vector<int32_t> reanchored_phys_slots{};
  // Flat physical token slots in the sealed partial causal page that must be marked empty (INT64_MIN).
  std::vector<int32_t> pad_phys_slots{};
  int32_t reused_tiles{0};
  int32_t updated_tiles{0};
};

struct KVTobsRestoreOp {
  int32_t arena_idx{0};
  std::vector<int32_t> phys_slots{};
  std::vector<int64_t> t_obs_ns{};
};

struct CausalBatchPlan {
  int32_t batch_bucket{0};
  int32_t seq_bucket{0};
  int32_t page_table_bucket{0};
  int32_t active_pages{0};
  std::vector<int32_t> write_slots{};     // [batch_bucket * seq_bucket]
  std::vector<int64_t> token_t_obs_ns{};  // [batch_bucket * seq_bucket]
  std::vector<int32_t> page_table{};      // [batch_bucket * page_table_bucket]
  std::vector<int32_t> seq_lens{};        // [batch_bucket]
  std::vector<int32_t> q_valid_lens{};    // [batch_bucket]
  std::vector<int64_t> t_now_ns{};        // [batch_bucket]
};

class PagedKVArena {
 public:
  PagedKVArena(int32_t max_pages, int32_t page_size);

  void register_session(SessionId session_id);
  void unregister_session(SessionId session_id);
  bool has_session(SessionId session_id) const;

  // Single-call C++ fast path: appends causal tokens for B >= 1 sessions and builds static-bucketed
  // page tables, write slots, and sequence lengths with zero Python loop overhead.
  CausalBatchPlan prepare_causal_batch(
      const std::vector<SessionId>& session_ids,
      const std::vector<CausalStepId>& step_ids,
      const std::vector<int64_t>& obs_timestamps_ns,
      const std::vector<int32_t>& valid_lens,
      int64_t now_ns,
      int32_t batch_bucket,
      int32_t seq_bucket);

  // Zero-allocation in-place metadata writer into caller-owned pre-allocated buffers.
  // Returns the maximum active page count (>= 1) across the batch on success, or -required_pages
  // if page_table_capacity is too small (without mutating arena state, allowing buffer growth).
  int32_t fill_causal_batch(
      const std::vector<SessionId>& session_ids,
      const std::vector<CausalStepId>& step_ids,
      const std::vector<int64_t>& obs_timestamps_ns,
      const std::vector<int32_t>& valid_lens,
      int64_t now_ns,
      int32_t batch_bucket,
      int32_t seq_bucket,
      int32_t page_table_capacity,
      int32_t* out_write_slots,
      int64_t* out_token_t_obs_ns,
      int32_t* out_page_table,
      int32_t* out_seq_lens,
      int32_t* out_q_valid_lens,
      int64_t* out_t_now_ns);

  // Appends num_tokens causal slots to session_id at step_id and returns their flat physical slot IDs.
  std::vector<int32_t> allocate_causal_slots(
      SessionId session_id, CausalStepId step_id, int32_t num_tokens);

  // Upserts spatial tiles (tokens_per_tile must be a positive multiple of page_size).
  // Unchanged tiles (matching content_hash) reuse existing pages with zero device KV writes.
  // When anchor_at_causal_end is true, seals any partial trailing causal page and anchors the
  // upserted tiles logically at the current causal frontier instead of the sequence prefix.
  TileUpsertPlan upsert_tiles(
      SessionId session_id,
      const std::vector<uint64_t>& tile_keys,
      const std::vector<uint64_t>& content_hashes,
      int32_t tokens_per_tile,
      CausalStepId step_id,
      int64_t t_obs_ns,
      int64_t ttl_ns = 0,
      bool defer_publish = false,
      bool anchor_at_causal_end = false);

  // Atomically publishes deferred multi-slice Copy-on-Write tile pages once all layers finish writing.
  void publish_staged_tiles(SessionId session_id, CausalStepId step_id);

  // Toggles page-table visibility of active spatial tiles while retaining their physical pages for reuse.
  void set_tiles_visible(
      SessionId session_id,
      const std::vector<uint64_t>& tile_keys,
      bool visible,
      CausalStepId step_id);

  // Deactivates active spatial tiles with Copy-on-Write undo logging when step_id > committed_step.
  void deactivate_tiles(
      SessionId session_id,
      const std::vector<uint64_t>& tile_keys,
      CausalStepId step_id);

  // Reclaims committed spatial tiles whose sliding TTL has expired as of now_ns.
  int32_t evict_expired_tiles(SessionId session_id, int64_t now_ns);

  // Retires undo history up to confirmed_step, freeing superseded Copy-on-Write pages.
  void commit_up_to(SessionId session_id, CausalStepId confirmed_step);

  // Atomically rewinds both causal tail tokens and uncommitted tile mutations after confirmed_step,
  // returning any reused active physical slots whose t_obs_ns must be restored on device.
  std::pair<std::vector<int32_t>, std::vector<int64_t>> rewind_to_step(
      SessionId session_id, CausalStepId confirmed_step);

  // Frees only transient causal tail pages while keeping all active spatial-tile KV pages intact.
  int32_t reset_causal_tail(SessionId session_id, CausalStepId baseline_step = 0);

  int32_t session_seq_len(SessionId session_id) const;
  int32_t session_active_pages(SessionId session_id) const;
  int32_t free_page_count() const;
  int32_t used_page_count() const;
  int32_t high_water_pages() const;
  int32_t max_pages() const { return max_pages_; }
  int32_t page_size() const { return page_size_; }

 private:
  struct TileRecord {
    uint64_t tile_key{0};
    uint64_t content_hash{0};
    std::vector<int32_t> pages{};
    CausalStepId step_id{0};
    int64_t t_obs_ns{0};
    int64_t expire_at_ns{0};
    int32_t causal_page_anchor{0};
    uint64_t order_seq{0};
    bool active{true};
    bool visible{true};

    bool has_staged{false};
    uint64_t staged_hash{0};
    std::vector<int32_t> staged_pages{};
    CausalStepId staged_step_id{0};
    int64_t staged_t_obs_ns{0};
    int64_t staged_expire_at_ns{0};
    int32_t staged_causal_page_anchor{0};
    uint64_t staged_order_seq{0};
  };

  struct TileUndoEntry {
    CausalStepId step_id{0};
    uint64_t tile_key{0};
    bool was_new_insert{false};
    bool metadata_only{false};
    uint64_t prev_hash{0};
    std::vector<int32_t> prev_pages{};
    CausalStepId prev_step_id{0};
    int64_t prev_t_obs_ns{0};
    int64_t prev_expire_at_ns{0};
    int32_t prev_causal_page_anchor{0};
    uint64_t prev_order_seq{0};
    bool prev_active{false};
    bool prev_visible{true};
  };

  struct SessionKVState {
    CausalStepId committed_step{0};
    uint64_t next_tile_order_seq{0};
    std::vector<TileRecord> tiles{};
    std::unordered_map<uint64_t, size_t> tile_idx_by_key{};
    std::deque<TileUndoEntry> tile_undo_log{};

    std::vector<int32_t> causal_pages{};
    std::vector<CausalStepId> causal_token_steps{};
  };

  int32_t alloc_page_locked();
  void retain_page_locked(int32_t page_id);
  void release_page_locked(int32_t page_id);

  int32_t max_pages_;
  int32_t page_size_;
  int32_t high_water_pages_{0};
  mutable std::mutex mu_;
  std::vector<int32_t> free_pages_;
  std::vector<int32_t> page_ref_counts_;
  std::vector<uint8_t> page_restore_dirty_;
  std::vector<int64_t> page_restore_tobs_;
  std::vector<int32_t> page_restore_touched_;
  std::unordered_map<SessionId, SessionKVState> sessions_;
};

struct SlotCopyOp {
  int32_t src_slot{-1};  // -1 indicates zero-initialization when rewinding to initial state.
  int32_t dst_slot{-1};
};

class RecurrentSnapshotArena {
 public:
  RecurrentSnapshotArena(int32_t max_slots, int32_t ring_capacity_per_session = 16);

  int32_t register_session(SessionId session_id);
  void unregister_session(SessionId session_id);
  bool has_session(SessionId session_id) const;

  int32_t active_slot(SessionId session_id) const;
  std::vector<int32_t> active_slots_batch(const std::vector<SessionId>& session_ids) const;

  // Allocates a snapshot slot for step_id and returns {src=active_slot, dst=snapshot_slot} for device copy.
  SlotCopyOp capture_snapshot(SessionId session_id, CausalStepId step_id);
  std::vector<SlotCopyOp> capture_snapshots_batch(
      const std::vector<SessionId>& session_ids,
      const std::vector<CausalStepId>& step_ids);

  // Releases obsolete snapshots older than the latest snapshot <= confirmed_step.
  void commit_up_to(SessionId session_id, CausalStepId confirmed_step);

  // Validates that confirmed_step lies within the retained snapshot window before mutating state.
  void validate_rewind_to_step(SessionId session_id, CausalStepId confirmed_step) const;

  // Discards speculative snapshots > confirmed_step and returns {src=snapshot_slot (or -1), dst=active_slot}.
  SlotCopyOp rewind_to_step(SessionId session_id, CausalStepId confirmed_step);

  // Commits the current active slot as the fresh baseline snapshot at baseline_step, retiring older ring history.
  SlotCopyOp reset_to_active(SessionId session_id, CausalStepId baseline_step);

  int32_t free_slot_count() const;
  int32_t max_slots() const { return max_slots_; }

 private:
  struct SnapshotEntry {
    CausalStepId step_id{0};
    int32_t slot_id{-1};
  };

  struct SessionRecurrentState {
    int32_t active_slot{-1};
    CausalStepId committed_step{0};
    CausalStepId oldest_retained_base_step{0};
    CausalStepId evicted_gap_begin{0};
    CausalStepId evicted_gap_end{0};
    std::deque<SnapshotEntry> ring{};
  };

  int32_t alloc_slot_locked();
  void free_slot_locked(int32_t slot_id);

  int32_t max_slots_;
  int32_t ring_capacity_;
  mutable std::mutex mu_;
  std::vector<int32_t> free_slots_;
  std::unordered_map<SessionId, SessionRecurrentState> sessions_;
};

}  // namespace duplexrt
