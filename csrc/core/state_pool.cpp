#include "core/state_pool.h"

#include <algorithm>
#include <functional>
#include <stdexcept>

namespace duplexrt {

PagedKVArena::PagedKVArena(int32_t max_pages, int32_t page_size)
    : max_pages_(max_pages),
      page_size_(page_size),
      page_ref_counts_(max_pages > 0 ? max_pages : 0, 0),
      page_restore_dirty_(max_pages > 0 ? max_pages : 0, 0),
      page_restore_tobs_(max_pages > 0 ? max_pages : 0, 0) {
  if (max_pages <= 0 || page_size <= 0) {
    throw std::invalid_argument("max_pages and page_size must be positive");
  }
  page_restore_touched_.reserve(256);
  free_pages_.reserve(max_pages);
  // Ascending [0 .. max_pages-1] already satisfies the std::greater<int32_t> min-heap invariant,
  // ensuring lowest physical page IDs are allocated first and recycled before touching higher slabs.
  for (int32_t i = 0; i < max_pages; ++i) {
    free_pages_.push_back(i);
  }
}

int32_t PagedKVArena::alloc_page_locked() {
  if (free_pages_.empty()) {
    throw std::runtime_error("PagedKVArena out of physical KV pages");
  }
  std::pop_heap(free_pages_.begin(), free_pages_.end(), std::greater<int32_t>{});
  const int32_t pid = free_pages_.back();
  free_pages_.pop_back();
  page_ref_counts_[pid] = 1;
  if (pid + 1 > high_water_pages_) {
    high_water_pages_ = pid + 1;
  }
  return pid;
}

void PagedKVArena::retain_page_locked(int32_t page_id) {
  if (page_id < 0 || page_id >= max_pages_ || page_ref_counts_[page_id] <= 0) {
    throw std::logic_error("Attempted to retain invalid physical page");
  }
  ++page_ref_counts_[page_id];
}

void PagedKVArena::release_page_locked(int32_t page_id) {
  if (page_id < 0 || page_id >= max_pages_ || page_ref_counts_[page_id] <= 0) {
    throw std::logic_error("Attempted to release invalid physical page");
  }
  --page_ref_counts_[page_id];
  if (page_ref_counts_[page_id] == 0) {
    free_pages_.push_back(page_id);
    std::push_heap(free_pages_.begin(), free_pages_.end(), std::greater<int32_t>{});
  }
}

void PagedKVArena::register_session(SessionId session_id) {
  std::lock_guard<std::mutex> lk(mu_);
  if (sessions_.find(session_id) != sessions_.end()) {
    throw std::invalid_argument("Session already registered in PagedKVArena");
  }
  sessions_.emplace(session_id, SessionKVState{});
}

void PagedKVArena::unregister_session(SessionId session_id) {
  std::lock_guard<std::mutex> lk(mu_);
  auto it = sessions_.find(session_id);
  if (it == sessions_.end()) {
    return;
  }
  auto& st = it->second;
  for (const auto& tile : st.tiles) {
    if (tile.active) {
      for (int32_t pid : tile.pages) {
        release_page_locked(pid);
      }
    }
    if (tile.has_staged) {
      for (int32_t pid : tile.staged_pages) {
        release_page_locked(pid);
      }
    }
  }
  for (const auto& undo : st.tile_undo_log) {
    if (undo.prev_active) {
      for (int32_t pid : undo.prev_pages) {
        release_page_locked(pid);
      }
    }
  }
  for (int32_t pid : st.causal_pages) {
    release_page_locked(pid);
  }
  sessions_.erase(it);
}

bool PagedKVArena::has_session(SessionId session_id) const {
  std::lock_guard<std::mutex> lk(mu_);
  return sessions_.find(session_id) != sessions_.end();
}

int32_t PagedKVArena::fill_causal_batch(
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
    int64_t* out_t_now_ns) {
  const int32_t real_b = static_cast<int32_t>(session_ids.size());
  if (step_ids.size() != session_ids.size() || obs_timestamps_ns.size() != session_ids.size() ||
      valid_lens.size() != session_ids.size()) {
    throw std::invalid_argument("Mismatched vector sizes in fill_causal_batch");
  }
  if (batch_bucket < real_b || seq_bucket <= 0 || page_table_capacity <= 0) {
    throw std::invalid_argument("Invalid bucket or page_table_capacity in fill_causal_batch");
  }

  std::lock_guard<std::mutex> lk(mu_);
  int32_t raw_max_pages = 1;
  SessionKVState* stack_ptrs[32];
  std::vector<SessionKVState*> heap_ptrs;
  SessionKVState** sess_ptrs = stack_ptrs;
  if (real_b > 32) {
    heap_ptrs.resize(real_b, nullptr);
    sess_ptrs = heap_ptrs.data();
  }

  // First pass: validate sessions/lengths and check required page_table capacity before mutating state.
  for (int32_t b = 0; b < real_b; ++b) {
    auto it = sessions_.find(session_ids[b]);
    if (it == sessions_.end()) {
      throw std::out_of_range("Unknown session_id in fill_causal_batch");
    }
    auto& st = it->second;
    sess_ptrs[b] = &st;
    if (valid_lens[b] > seq_bucket) {
      throw std::overflow_error("valid_lens exceeds seq_bucket in fill_causal_batch");
    }
    const int32_t vlen = std::max<int32_t>(0, valid_lens[b]);
    const CausalStepId step = step_ids[b];
    int32_t active_tile_pages = 0;
    for (const auto& tile : st.tiles) {
      const bool use_staged = (tile.has_staged && step > 0 && tile.staged_step_id == step);
      if (use_staged) {
        active_tile_pages += static_cast<int32_t>(tile.staged_pages.size());
      } else if (tile.active && tile.visible) {
        active_tile_pages += static_cast<int32_t>(tile.pages.size());
      }
    }
    const size_t new_causal_len = st.causal_token_steps.size() + static_cast<size_t>(vlen);
    const int32_t needed_causal_pages = std::max<int32_t>(
        static_cast<int32_t>(st.causal_pages.size()),
        static_cast<int32_t>((new_causal_len + static_cast<size_t>(page_size_) - 1) /
                             static_cast<size_t>(page_size_)));
    raw_max_pages = std::max(raw_max_pages, active_tile_pages + needed_causal_pages);
  }

  if (raw_max_pages > page_table_capacity) {
    return -raw_max_pages;
  }

  const size_t total_q_slots = static_cast<size_t>(batch_bucket) * static_cast<size_t>(seq_bucket);
  std::fill_n(out_write_slots, total_q_slots, -1);
  std::fill_n(out_token_t_obs_ns, total_q_slots, int64_t{0});
  std::fill_n(out_seq_lens, batch_bucket, 0);
  std::fill_n(out_q_valid_lens, batch_bucket, 0);
  std::fill_n(out_t_now_ns, batch_bucket, now_ns);
  std::fill_n(
      out_page_table,
      static_cast<size_t>(batch_bucket) * static_cast<size_t>(page_table_capacity),
      -1);

  int32_t max_active_cursor = 1;
  for (int32_t b = 0; b < real_b; ++b) {
    auto& st = *sess_ptrs[b];
    const int32_t vlen = std::max<int32_t>(0, valid_lens[b]);
    out_q_valid_lens[b] = vlen;
    const size_t base_q = static_cast<size_t>(b) * static_cast<size_t>(seq_bucket);
    const CausalStepId step = step_ids[b];
    const int64_t t_obs = obs_timestamps_ns[b];

    for (int32_t i = 0; i < vlen; ++i) {
      const size_t cur_len = st.causal_token_steps.size();
      const size_t page_idx = cur_len / static_cast<size_t>(page_size_);
      const int32_t offset = static_cast<int32_t>(cur_len % static_cast<size_t>(page_size_));
      if (page_idx >= st.causal_pages.size()) {
        st.causal_pages.push_back(alloc_page_locked());
      }
      out_write_slots[base_q + i] = st.causal_pages[page_idx] * page_size_ + offset;
      out_token_t_obs_ns[base_q + i] = t_obs;
      st.causal_token_steps.push_back(step);
    }

    struct ActiveTileView {
      int32_t anchor{0};
      uint64_t order_seq{0};
      const std::vector<int32_t>* pages{nullptr};
    };
    std::vector<ActiveTileView> views;
    views.reserve(st.tiles.size());
    int32_t active_tile_pages = 0;
    for (const auto& tile : st.tiles) {
      const bool use_staged = (tile.has_staged && step > 0 && tile.staged_step_id == step);
      if (use_staged) {
        active_tile_pages += static_cast<int32_t>(tile.staged_pages.size());
        views.push_back(ActiveTileView{
            .anchor = tile.staged_causal_page_anchor,
            .order_seq = tile.staged_order_seq,
            .pages = &tile.staged_pages,
        });
      } else if (tile.active && tile.visible) {
        active_tile_pages += static_cast<int32_t>(tile.pages.size());
        views.push_back(ActiveTileView{
            .anchor = tile.causal_page_anchor,
            .order_seq = tile.order_seq,
            .pages = &tile.pages,
        });
      }
    }
    std::sort(views.begin(), views.end(), [](const ActiveTileView& a, const ActiveTileView& b) {
      if (a.anchor != b.anchor) return a.anchor < b.anchor;
      return a.order_seq < b.order_seq;
    });

    int32_t cursor = 0;
    int32_t* row =
        out_page_table + static_cast<size_t>(b) * static_cast<size_t>(page_table_capacity);
    size_t v_idx = 0;
    while (v_idx < views.size() && views[v_idx].anchor <= 0) {
      for (int32_t pid : *views[v_idx].pages) {
        row[cursor++] = pid;
      }
      ++v_idx;
    }
    const int32_t num_cpages = static_cast<int32_t>(st.causal_pages.size());
    for (int32_t cp = 0; cp < num_cpages; ++cp) {
      row[cursor++] = st.causal_pages[cp];
      while (v_idx < views.size() && views[v_idx].anchor <= cp + 1) {
        for (int32_t pid : *views[v_idx].pages) {
          row[cursor++] = pid;
        }
        ++v_idx;
      }
    }
    while (v_idx < views.size()) {
      for (int32_t pid : *views[v_idx].pages) {
        row[cursor++] = pid;
      }
      ++v_idx;
    }
    max_active_cursor = std::max(max_active_cursor, cursor);
    out_seq_lens[b] =
        active_tile_pages * page_size_ + static_cast<int32_t>(st.causal_token_steps.size());
  }
  return max_active_cursor;
}

CausalBatchPlan PagedKVArena::prepare_causal_batch(
    const std::vector<SessionId>& session_ids,
    const std::vector<CausalStepId>& step_ids,
    const std::vector<int64_t>& obs_timestamps_ns,
    const std::vector<int32_t>& valid_lens,
    int64_t now_ns,
    int32_t batch_bucket,
    int32_t seq_bucket) {
  const int32_t real_b = static_cast<int32_t>(session_ids.size());
  if (step_ids.size() != session_ids.size() || obs_timestamps_ns.size() != session_ids.size() ||
      valid_lens.size() != session_ids.size()) {
    throw std::invalid_argument("Mismatched vector sizes in prepare_causal_batch");
  }
  if (batch_bucket < real_b || seq_bucket <= 0) {
    throw std::invalid_argument("Invalid batch_bucket or seq_bucket in prepare_causal_batch");
  }

  int32_t pt_bkt = (seq_bucket < 16) ? std::min<int32_t>(max_pages_, 8) : 80;
  pt_bkt = std::max<int32_t>(1, std::min<int32_t>(max_pages_, pt_bkt));

  CausalBatchPlan plan;
  plan.batch_bucket = batch_bucket;
  plan.seq_bucket = seq_bucket;
  const size_t total_q_slots = static_cast<size_t>(batch_bucket) * static_cast<size_t>(seq_bucket);
  plan.write_slots.resize(total_q_slots);
  plan.token_t_obs_ns.resize(total_q_slots);
  plan.seq_lens.resize(batch_bucket);
  plan.q_valid_lens.resize(batch_bucket);
  plan.t_now_ns.resize(batch_bucket);

  while (true) {
    plan.page_table_bucket = pt_bkt;
    plan.page_table.resize(static_cast<size_t>(batch_bucket) * static_cast<size_t>(pt_bkt));
    const int32_t status = fill_causal_batch(
        session_ids,
        step_ids,
        obs_timestamps_ns,
        valid_lens,
        now_ns,
        batch_bucket,
        seq_bucket,
        pt_bkt,
        plan.write_slots.data(),
        plan.token_t_obs_ns.data(),
        plan.page_table.data(),
        plan.seq_lens.data(),
        plan.q_valid_lens.data(),
        plan.t_now_ns.data());
    if (status > 0) {
      plan.active_pages = status;
      return plan;
    }
    const int32_t needed = -status;
    while (pt_bkt < needed && pt_bkt < max_pages_) {
      pt_bkt <<= 1;
    }
    pt_bkt = std::max(needed, std::min(max_pages_, pt_bkt));
  }
}

std::vector<int32_t> PagedKVArena::allocate_causal_slots(
    SessionId session_id, CausalStepId step_id, int32_t num_tokens) {
  if (num_tokens < 0) {
    throw std::invalid_argument("num_tokens must be >= 0 in allocate_causal_slots");
  }
  std::vector<int32_t> slots;
  if (num_tokens == 0) {
    return slots;
  }
  std::lock_guard<std::mutex> lk(mu_);
  auto it = sessions_.find(session_id);
  if (it == sessions_.end()) {
    throw std::out_of_range("Unknown session_id in allocate_causal_slots");
  }
  auto& st = it->second;
  slots.reserve(static_cast<size_t>(num_tokens));
  for (int32_t i = 0; i < num_tokens; ++i) {
    const size_t cur_len = st.causal_token_steps.size();
    const size_t page_idx = cur_len / static_cast<size_t>(page_size_);
    const int32_t offset = static_cast<int32_t>(cur_len % static_cast<size_t>(page_size_));
    if (page_idx >= st.causal_pages.size()) {
      st.causal_pages.push_back(alloc_page_locked());
    }
    slots.push_back(st.causal_pages[page_idx] * page_size_ + offset);
    st.causal_token_steps.push_back(step_id);
  }
  return slots;
}

TileUpsertPlan PagedKVArena::upsert_tiles(
    SessionId session_id,
    const std::vector<uint64_t>& tile_keys,
    const std::vector<uint64_t>& content_hashes,
    int32_t tokens_per_tile,
    CausalStepId step_id,
    int64_t t_obs_ns,
    int64_t ttl_ns,
    bool defer_publish,
    bool anchor_at_causal_end) {
  if (tile_keys.size() != content_hashes.size()) {
    throw std::invalid_argument("tile_keys and content_hashes size mismatch");
  }
  if (tokens_per_tile <= 0 || (tokens_per_tile % page_size_) != 0) {
    throw std::invalid_argument("tokens_per_tile must be a positive multiple of page_size");
  }
  if (defer_publish && anchor_at_causal_end) {
    throw std::invalid_argument("anchor_at_causal_end cannot be combined with defer_publish");
  }
  const int32_t pages_per_tile = tokens_per_tile / page_size_;
  const int64_t expire_ns = (ttl_ns > 0) ? (t_obs_ns + ttl_ns) : 0;

  TileUpsertPlan plan;
  std::lock_guard<std::mutex> lk(mu_);
  auto it = sessions_.find(session_id);
  if (it == sessions_.end()) {
    throw std::out_of_range("Unknown session_id in upsert_tiles");
  }
  auto& st = it->second;

  int32_t target_anchor = 0;
  if (anchor_at_causal_end) {
    const size_t rem = st.causal_token_steps.size() % static_cast<size_t>(page_size_);
    if (rem != 0 && !st.causal_pages.empty()) {
      const int32_t last_pid = st.causal_pages.back();
      for (size_t off = rem; off < static_cast<size_t>(page_size_); ++off) {
        plan.pad_phys_slots.push_back(last_pid * page_size_ + static_cast<int32_t>(off));
        st.causal_token_steps.push_back(step_id);
      }
    }
    target_anchor = static_cast<int32_t>(st.causal_pages.size());
  }

  for (size_t i = 0; i < tile_keys.size(); ++i) {
    const uint64_t key = tile_keys[i];
    const uint64_t hash = content_hashes[i];
    const uint64_t new_seq = ++st.next_tile_order_seq;
    auto idx_it = st.tile_idx_by_key.find(key);

    if (idx_it != st.tile_idx_by_key.end()) {
      TileRecord& rec = st.tiles[idx_it->second];
      if (rec.active && !rec.has_staged && rec.content_hash == hash &&
          static_cast<int32_t>(rec.pages.size()) == pages_per_tile) {
        // Unchanged spatial tile: reuse existing physical KV pages in place.
        const bool meta_changed =
            (rec.t_obs_ns != t_obs_ns) || (rec.expire_at_ns != expire_ns) ||
            (rec.causal_page_anchor != target_anchor) || !rec.visible;
        if (step_id > st.committed_step && meta_changed) {
          st.tile_undo_log.push_back(TileUndoEntry{
              .step_id = step_id,
              .tile_key = key,
              .was_new_insert = false,
              .metadata_only = true,
              .prev_hash = rec.content_hash,
              .prev_step_id = rec.step_id,
              .prev_t_obs_ns = rec.t_obs_ns,
              .prev_expire_at_ns = rec.expire_at_ns,
              .prev_causal_page_anchor = rec.causal_page_anchor,
              .prev_order_seq = rec.order_seq,
              .prev_active = true,
              .prev_visible = rec.visible,
          });
        }
        if (rec.t_obs_ns != t_obs_ns) {
          for (int32_t pid : rec.pages) {
            for (int32_t off = 0; off < page_size_; ++off) {
              plan.reanchored_phys_slots.push_back(pid * page_size_ + off);
            }
          }
        }
        rec.step_id = step_id;
        rec.t_obs_ns = t_obs_ns;
        rec.expire_at_ns = expire_ns;
        rec.causal_page_anchor = target_anchor;
        rec.order_seq = new_seq;
        rec.visible = true;
        ++plan.reused_tiles;
        continue;
      }

      if (rec.has_staged) {
        for (int32_t pid : rec.staged_pages) {
          release_page_locked(pid);
        }
        rec.staged_pages.clear();
        rec.has_staged = false;
      }

      if (defer_publish) {
        rec.staged_pages.reserve(pages_per_tile);
        for (int32_t p = 0; p < pages_per_tile; ++p) {
          const int32_t pid = alloc_page_locked();
          rec.staged_pages.push_back(pid);
          for (int32_t off = 0; off < page_size_; ++off) {
            plan.write_phys_slots.push_back(pid * page_size_ + off);
          }
        }
        rec.staged_hash = hash;
        rec.staged_step_id = step_id;
        rec.staged_t_obs_ns = t_obs_ns;
        rec.staged_expire_at_ns = expire_ns;
        rec.staged_causal_page_anchor = target_anchor;
        rec.staged_order_seq = new_seq;
        rec.has_staged = true;
        plan.dirty_tile_indices.push_back(static_cast<int32_t>(i));
        ++plan.updated_tiles;
        continue;
      }

      // Immediate Copy-on-Write tile update: record undo log for uncommitted speculative rollback.
      if (step_id > st.committed_step) {
        TileUndoEntry undo{
            .step_id = step_id,
            .tile_key = key,
            .was_new_insert = false,
            .metadata_only = false,
            .prev_hash = rec.content_hash,
            .prev_pages = rec.pages,
            .prev_step_id = rec.step_id,
            .prev_t_obs_ns = rec.t_obs_ns,
            .prev_expire_at_ns = rec.expire_at_ns,
            .prev_causal_page_anchor = rec.causal_page_anchor,
            .prev_order_seq = rec.order_seq,
            .prev_active = rec.active,
            .prev_visible = rec.visible,
        };
        if (rec.active) {
          for (int32_t pid : rec.pages) {
            retain_page_locked(pid);
          }
        }
        st.tile_undo_log.push_back(std::move(undo));
      }

      if (rec.active) {
        for (int32_t pid : rec.pages) {
          release_page_locked(pid);
        }
      }

      rec.pages.clear();
      rec.pages.reserve(pages_per_tile);
      for (int32_t p = 0; p < pages_per_tile; ++p) {
        const int32_t pid = alloc_page_locked();
        rec.pages.push_back(pid);
        for (int32_t off = 0; off < page_size_; ++off) {
          plan.write_phys_slots.push_back(pid * page_size_ + off);
        }
      }
      rec.content_hash = hash;
      rec.step_id = step_id;
      rec.t_obs_ns = t_obs_ns;
      rec.expire_at_ns = expire_ns;
      rec.causal_page_anchor = target_anchor;
      rec.order_seq = new_seq;
      rec.active = true;
      rec.visible = true;
      plan.dirty_tile_indices.push_back(static_cast<int32_t>(i));
      ++plan.updated_tiles;
    } else {
      TileRecord rec;
      rec.tile_key = key;
      if (defer_publish) {
        rec.active = false;
        rec.visible = true;
        rec.has_staged = true;
        rec.staged_hash = hash;
        rec.staged_step_id = step_id;
        rec.staged_t_obs_ns = t_obs_ns;
        rec.staged_expire_at_ns = expire_ns;
        rec.staged_causal_page_anchor = target_anchor;
        rec.staged_order_seq = new_seq;
        rec.staged_pages.reserve(pages_per_tile);
        for (int32_t p = 0; p < pages_per_tile; ++p) {
          const int32_t pid = alloc_page_locked();
          rec.staged_pages.push_back(pid);
          for (int32_t off = 0; off < page_size_; ++off) {
            plan.write_phys_slots.push_back(pid * page_size_ + off);
          }
        }
      } else {
        rec.content_hash = hash;
        rec.step_id = step_id;
        rec.t_obs_ns = t_obs_ns;
        rec.expire_at_ns = expire_ns;
        rec.causal_page_anchor = target_anchor;
        rec.order_seq = new_seq;
        rec.active = true;
        rec.visible = true;
        rec.pages.reserve(pages_per_tile);
        for (int32_t p = 0; p < pages_per_tile; ++p) {
          const int32_t pid = alloc_page_locked();
          rec.pages.push_back(pid);
          for (int32_t off = 0; off < page_size_; ++off) {
            plan.write_phys_slots.push_back(pid * page_size_ + off);
          }
        }
        if (step_id > st.committed_step) {
          st.tile_undo_log.push_back(TileUndoEntry{
              .step_id = step_id,
              .tile_key = key,
              .was_new_insert = true,
          });
        }
      }

      const size_t new_idx = st.tiles.size();
      st.tiles.push_back(std::move(rec));
      st.tile_idx_by_key[key] = new_idx;
      plan.dirty_tile_indices.push_back(static_cast<int32_t>(i));
      ++plan.updated_tiles;
    }
  }
  return plan;
}

void PagedKVArena::publish_staged_tiles(SessionId session_id, CausalStepId step_id) {
  std::lock_guard<std::mutex> lk(mu_);
  auto it = sessions_.find(session_id);
  if (it == sessions_.end()) {
    return;
  }
  auto& st = it->second;
  for (auto& rec : st.tiles) {
    if (!rec.has_staged || rec.staged_step_id != step_id) {
      continue;
    }
    if (step_id > st.committed_step) {
      if (!rec.active && rec.pages.empty()) {
        st.tile_undo_log.push_back(TileUndoEntry{
            .step_id = step_id,
            .tile_key = rec.tile_key,
            .was_new_insert = true,
        });
      } else {
        TileUndoEntry undo{
            .step_id = step_id,
            .tile_key = rec.tile_key,
            .was_new_insert = false,
            .metadata_only = false,
            .prev_hash = rec.content_hash,
            .prev_pages = rec.pages,
            .prev_step_id = rec.step_id,
            .prev_t_obs_ns = rec.t_obs_ns,
            .prev_expire_at_ns = rec.expire_at_ns,
            .prev_causal_page_anchor = rec.causal_page_anchor,
            .prev_order_seq = rec.order_seq,
            .prev_active = rec.active,
            .prev_visible = rec.visible,
        };
        if (rec.active) {
          for (int32_t pid : rec.pages) {
            retain_page_locked(pid);
          }
        }
        st.tile_undo_log.push_back(std::move(undo));
      }
    }
    if (rec.active) {
      for (int32_t pid : rec.pages) {
        release_page_locked(pid);
      }
    }
    rec.pages = std::move(rec.staged_pages);
    rec.staged_pages.clear();
    rec.content_hash = rec.staged_hash;
    rec.step_id = rec.staged_step_id;
    rec.t_obs_ns = rec.staged_t_obs_ns;
    rec.expire_at_ns = rec.staged_expire_at_ns;
    rec.causal_page_anchor = rec.staged_causal_page_anchor;
    rec.order_seq = rec.staged_order_seq;
    rec.active = true;
    rec.visible = true;
    rec.has_staged = false;
  }
}

void PagedKVArena::set_tiles_visible(
    SessionId session_id,
    const std::vector<uint64_t>& tile_keys,
    bool visible,
    CausalStepId step_id) {
  std::lock_guard<std::mutex> lk(mu_);
  auto it = sessions_.find(session_id);
  if (it == sessions_.end()) {
    return;
  }
  auto& st = it->second;
  for (uint64_t key : tile_keys) {
    auto idx_it = st.tile_idx_by_key.find(key);
    if (idx_it == st.tile_idx_by_key.end()) {
      continue;
    }
    TileRecord& rec = st.tiles[idx_it->second];
    if (!rec.active || rec.visible == visible) {
      continue;
    }
    if (step_id > st.committed_step) {
      st.tile_undo_log.push_back(TileUndoEntry{
          .step_id = step_id,
          .tile_key = key,
          .was_new_insert = false,
          .metadata_only = true,
          .prev_hash = rec.content_hash,
          .prev_step_id = rec.step_id,
          .prev_t_obs_ns = rec.t_obs_ns,
          .prev_expire_at_ns = rec.expire_at_ns,
          .prev_causal_page_anchor = rec.causal_page_anchor,
          .prev_order_seq = rec.order_seq,
          .prev_active = true,
          .prev_visible = rec.visible,
      });
    }
    rec.visible = visible;
    rec.step_id = step_id;
  }
}

void PagedKVArena::deactivate_tiles(
    SessionId session_id,
    const std::vector<uint64_t>& tile_keys,
    CausalStepId step_id) {
  std::lock_guard<std::mutex> lk(mu_);
  auto it = sessions_.find(session_id);
  if (it == sessions_.end()) {
    return;
  }
  auto& st = it->second;
  for (uint64_t key : tile_keys) {
    auto idx_it = st.tile_idx_by_key.find(key);
    if (idx_it == st.tile_idx_by_key.end()) {
      continue;
    }
    TileRecord& rec = st.tiles[idx_it->second];
    if (rec.has_staged) {
      for (int32_t pid : rec.staged_pages) {
        release_page_locked(pid);
      }
      rec.staged_pages.clear();
      rec.has_staged = false;
    }
    if (!rec.active) {
      continue;
    }
    if (step_id > st.committed_step) {
      st.tile_undo_log.push_back(TileUndoEntry{
          .step_id = step_id,
          .tile_key = key,
          .was_new_insert = false,
          .metadata_only = false,
          .prev_hash = rec.content_hash,
          .prev_pages = std::move(rec.pages),
          .prev_step_id = rec.step_id,
          .prev_t_obs_ns = rec.t_obs_ns,
          .prev_expire_at_ns = rec.expire_at_ns,
          .prev_causal_page_anchor = rec.causal_page_anchor,
          .prev_order_seq = rec.order_seq,
          .prev_active = true,
          .prev_visible = rec.visible,
      });
      rec.pages.clear();
    } else {
      for (int32_t pid : rec.pages) {
        release_page_locked(pid);
      }
      rec.pages.clear();
    }
    rec.step_id = step_id;
    rec.active = false;
    rec.visible = false;
  }
}

int32_t PagedKVArena::evict_expired_tiles(SessionId session_id, int64_t now_ns) {
  std::lock_guard<std::mutex> lk(mu_);
  auto it = sessions_.find(session_id);
  if (it == sessions_.end()) {
    return 0;
  }
  auto& st = it->second;
  int32_t evicted_pages = 0;
  for (auto& rec : st.tiles) {
    if (rec.active && rec.expire_at_ns > 0 && rec.expire_at_ns <= now_ns &&
        rec.step_id <= st.committed_step) {
      for (int32_t pid : rec.pages) {
        release_page_locked(pid);
        ++evicted_pages;
      }
      rec.pages.clear();
      rec.active = false;
    }
  }
  return evicted_pages;
}

void PagedKVArena::commit_up_to(SessionId session_id, CausalStepId confirmed_step) {
  std::lock_guard<std::mutex> lk(mu_);
  auto it = sessions_.find(session_id);
  if (it == sessions_.end()) {
    return;
  }
  auto& st = it->second;
  if (confirmed_step > st.committed_step) {
    st.committed_step = confirmed_step;
  }
  while (!st.tile_undo_log.empty() && st.tile_undo_log.front().step_id <= st.committed_step) {
    const auto& undo = st.tile_undo_log.front();
    if (!undo.metadata_only && undo.prev_active) {
      for (int32_t pid : undo.prev_pages) {
        release_page_locked(pid);
      }
    }
    st.tile_undo_log.pop_front();
  }
}

std::pair<std::vector<int32_t>, std::vector<int64_t>> PagedKVArena::rewind_to_step(
    SessionId session_id, CausalStepId confirmed_step) {
  std::pair<std::vector<int32_t>, std::vector<int64_t>> restored;
  std::lock_guard<std::mutex> lk(mu_);
  auto it = sessions_.find(session_id);
  if (it == sessions_.end()) {
    return restored;
  }
  auto& st = it->second;

  // 1. Rewind causal append tokens after confirmed_step in O(delta).
  while (!st.causal_token_steps.empty() && st.causal_token_steps.back() > confirmed_step) {
    st.causal_token_steps.pop_back();
  }
  const size_t needed_causal_pages =
      (st.causal_token_steps.size() + static_cast<size_t>(page_size_) - 1) /
      static_cast<size_t>(page_size_);
  while (st.causal_pages.size() > needed_causal_pages) {
    release_page_locked(st.causal_pages.back());
    st.causal_pages.pop_back();
  }

  // 2. Discard any unpublished in-flight staged tile pages after confirmed_step.
  for (auto& rec : st.tiles) {
    if (rec.has_staged && rec.staged_step_id > confirmed_step) {
      for (int32_t pid : rec.staged_pages) {
        release_page_locked(pid);
      }
      rec.staged_pages.clear();
      rec.has_staged = false;
    }
  }

  // 3. Rewind uncommitted spatial tile overwrites/inserts/metadata in reverse causal order.
  page_restore_touched_.clear();
  while (!st.tile_undo_log.empty() && st.tile_undo_log.back().step_id > confirmed_step) {
    TileUndoEntry undo = std::move(st.tile_undo_log.back());
    st.tile_undo_log.pop_back();

    auto idx_it = st.tile_idx_by_key.find(undo.tile_key);
    if (idx_it == st.tile_idx_by_key.end()) {
      continue;
    }
    TileRecord& rec = st.tiles[idx_it->second];
    if (undo.metadata_only) {
      if (rec.active && rec.t_obs_ns != undo.prev_t_obs_ns) {
        for (int32_t pid : rec.pages) {
          if (!page_restore_dirty_[pid]) {
            page_restore_dirty_[pid] = 1;
            page_restore_touched_.push_back(pid);
          }
          page_restore_tobs_[pid] = undo.prev_t_obs_ns;
        }
      }
      rec.step_id = undo.prev_step_id;
      rec.t_obs_ns = undo.prev_t_obs_ns;
      rec.expire_at_ns = undo.prev_expire_at_ns;
      rec.causal_page_anchor = undo.prev_causal_page_anchor;
      rec.order_seq = undo.prev_order_seq;
      rec.visible = undo.prev_visible;
      continue;
    }

    if (rec.active) {
      for (int32_t pid : rec.pages) {
        page_restore_dirty_[pid] = 0;
        release_page_locked(pid);
      }
      rec.pages.clear();
    }
    if (undo.was_new_insert) {
      rec.active = false;
      rec.visible = false;
    } else {
      rec.content_hash = undo.prev_hash;
      rec.pages = std::move(undo.prev_pages);
      rec.step_id = undo.prev_step_id;
      rec.t_obs_ns = undo.prev_t_obs_ns;
      rec.expire_at_ns = undo.prev_expire_at_ns;
      rec.causal_page_anchor = undo.prev_causal_page_anchor;
      rec.order_seq = undo.prev_order_seq;
      rec.active = undo.prev_active;
      rec.visible = undo.prev_visible;
    }
  }
  st.committed_step = std::min(st.committed_step, confirmed_step);

  if (!page_restore_touched_.empty()) {
    size_t live_pages = 0;
    for (int32_t pid : page_restore_touched_) {
      if (page_restore_dirty_[pid]) {
        ++live_pages;
      }
    }
    if (live_pages > 0) {
      const size_t total_slots = live_pages * static_cast<size_t>(page_size_);
      restored.first.reserve(total_slots);
      restored.second.reserve(total_slots);
      for (int32_t pid : page_restore_touched_) {
        if (!page_restore_dirty_[pid]) {
          continue;
        }
        const int32_t base_slot = pid * page_size_;
        const int64_t val = page_restore_tobs_[pid];
        for (int32_t off = 0; off < page_size_; ++off) {
          restored.first.push_back(base_slot + off);
          restored.second.push_back(val);
        }
      }
    }
    for (int32_t pid : page_restore_touched_) {
      page_restore_dirty_[pid] = 0;
    }
    page_restore_touched_.clear();
  }
  return restored;
}

int32_t PagedKVArena::reset_causal_tail(SessionId session_id, CausalStepId baseline_step) {
  std::lock_guard<std::mutex> lk(mu_);
  auto it = sessions_.find(session_id);
  if (it == sessions_.end()) {
    return 0;
  }
  auto& st = it->second;
  const int32_t rewound = static_cast<int32_t>(st.causal_token_steps.size());
  for (int32_t pid : st.causal_pages) {
    release_page_locked(pid);
  }
  st.causal_pages.clear();
  st.causal_token_steps.clear();

  CausalStepId max_tile_step = std::max(st.committed_step, baseline_step);
  for (auto& rec : st.tiles) {
    if (rec.has_staged) {
      for (int32_t pid : rec.staged_pages) {
        release_page_locked(pid);
      }
      rec.staged_pages.clear();
      rec.has_staged = false;
    }
    if (rec.active) {
      rec.causal_page_anchor = 0;
      rec.visible = true;
      if (rec.step_id > max_tile_step) {
        max_tile_step = rec.step_id;
      }
    }
  }
  while (!st.tile_undo_log.empty()) {
    const auto& undo = st.tile_undo_log.front();
    if (!undo.metadata_only && undo.prev_active) {
      for (int32_t pid : undo.prev_pages) {
        release_page_locked(pid);
      }
    }
    st.tile_undo_log.pop_front();
  }
  st.committed_step = max_tile_step;
  return rewound;
}

int32_t PagedKVArena::session_seq_len(SessionId session_id) const {
  std::lock_guard<std::mutex> lk(mu_);
  auto it = sessions_.find(session_id);
  if (it == sessions_.end()) {
    return 0;
  }
  const auto& st = it->second;
  int32_t tile_tokens = 0;
  for (const auto& tile : st.tiles) {
    if (tile.active && tile.visible) {
      tile_tokens += static_cast<int32_t>(tile.pages.size()) * page_size_;
    }
  }
  return tile_tokens + static_cast<int32_t>(st.causal_token_steps.size());
}

int32_t PagedKVArena::session_active_pages(SessionId session_id) const {
  std::lock_guard<std::mutex> lk(mu_);
  auto it = sessions_.find(session_id);
  if (it == sessions_.end()) {
    return 0;
  }
  const auto& st = it->second;
  int32_t count = static_cast<int32_t>(st.causal_pages.size());
  for (const auto& tile : st.tiles) {
    if (tile.active) {
      count += static_cast<int32_t>(tile.pages.size());
    }
  }
  return count;
}

int32_t PagedKVArena::free_page_count() const {
  std::lock_guard<std::mutex> lk(mu_);
  return static_cast<int32_t>(free_pages_.size());
}

int32_t PagedKVArena::used_page_count() const {
  std::lock_guard<std::mutex> lk(mu_);
  return max_pages_ - static_cast<int32_t>(free_pages_.size());
}

int32_t PagedKVArena::high_water_pages() const {
  std::lock_guard<std::mutex> lk(mu_);
  return high_water_pages_;
}

// ==================== RecurrentSnapshotArena ====================

RecurrentSnapshotArena::RecurrentSnapshotArena(
    int32_t max_slots, int32_t ring_capacity_per_session)
    : max_slots_(max_slots), ring_capacity_(ring_capacity_per_session) {
  if (max_slots <= 0 || ring_capacity_per_session <= 0) {
    throw std::invalid_argument("max_slots and ring_capacity_per_session must be positive");
  }
  free_slots_.reserve(max_slots);
  for (int32_t i = max_slots - 1; i >= 0; --i) {
    free_slots_.push_back(i);
  }
}

int32_t RecurrentSnapshotArena::alloc_slot_locked() {
  if (free_slots_.empty()) {
    throw std::runtime_error("RecurrentSnapshotArena out of physical state slots");
  }
  const int32_t sid = free_slots_.back();
  free_slots_.pop_back();
  return sid;
}

void RecurrentSnapshotArena::free_slot_locked(int32_t slot_id) {
  if (slot_id < 0 || slot_id >= max_slots_) {
    throw std::logic_error("Invalid slot_id freed in RecurrentSnapshotArena");
  }
  free_slots_.push_back(slot_id);
}

int32_t RecurrentSnapshotArena::register_session(SessionId session_id) {
  std::lock_guard<std::mutex> lk(mu_);
  if (sessions_.find(session_id) != sessions_.end()) {
    throw std::invalid_argument("Session already registered in RecurrentSnapshotArena");
  }
  const int32_t active = alloc_slot_locked();
  sessions_.emplace(session_id, SessionRecurrentState{.active_slot = active});
  return active;
}

void RecurrentSnapshotArena::unregister_session(SessionId session_id) {
  std::lock_guard<std::mutex> lk(mu_);
  auto it = sessions_.find(session_id);
  if (it == sessions_.end()) {
    return;
  }
  free_slot_locked(it->second.active_slot);
  for (const auto& snap : it->second.ring) {
    free_slot_locked(snap.slot_id);
  }
  sessions_.erase(it);
}

bool RecurrentSnapshotArena::has_session(SessionId session_id) const {
  std::lock_guard<std::mutex> lk(mu_);
  return sessions_.find(session_id) != sessions_.end();
}

int32_t RecurrentSnapshotArena::active_slot(SessionId session_id) const {
  std::lock_guard<std::mutex> lk(mu_);
  auto it = sessions_.find(session_id);
  if (it == sessions_.end()) {
    throw std::out_of_range("Unknown session_id in RecurrentSnapshotArena::active_slot");
  }
  return it->second.active_slot;
}

std::vector<int32_t> RecurrentSnapshotArena::active_slots_batch(
    const std::vector<SessionId>& session_ids) const {
  std::lock_guard<std::mutex> lk(mu_);
  std::vector<int32_t> out;
  out.reserve(session_ids.size());
  for (SessionId sid : session_ids) {
    auto it = sessions_.find(sid);
    if (it == sessions_.end()) {
      throw std::out_of_range("Unknown session_id in active_slots_batch");
    }
    out.push_back(it->second.active_slot);
  }
  return out;
}

SlotCopyOp RecurrentSnapshotArena::capture_snapshot(SessionId session_id, CausalStepId step_id) {
  std::lock_guard<std::mutex> lk(mu_);
  auto it = sessions_.find(session_id);
  if (it == sessions_.end()) {
    throw std::out_of_range("Unknown session_id in capture_snapshot");
  }
  auto& st = it->second;

  // Enforce monotonic causal step ordering in the snapshot ring.
  const bool truncated_newer = (!st.ring.empty() && st.ring.back().step_id > step_id);
  while (!st.ring.empty() && st.ring.back().step_id > step_id) {
    free_slot_locked(st.ring.back().slot_id);
    st.ring.pop_back();
  }
  if (truncated_newer || step_id < st.oldest_retained_base_step) {
    st.oldest_retained_base_step = std::min(st.oldest_retained_base_step, step_id);
    st.committed_step = std::min(st.committed_step, step_id);
  }
  if (st.evicted_gap_begin > 0) {
    if (step_id <= st.evicted_gap_begin) {
      st.evicted_gap_begin = 0;
      st.evicted_gap_end = 0;
    } else if (step_id <= st.evicted_gap_end) {
      st.evicted_gap_end = step_id - 1;
    }
  }
  if (!st.ring.empty() && st.ring.back().step_id == step_id) {
    if (step_id <= st.committed_step) {
      while (st.ring.size() >= 2) {
        free_slot_locked(st.ring.front().slot_id);
        st.ring.pop_front();
      }
      st.oldest_retained_base_step = std::max(st.oldest_retained_base_step, step_id);
      st.evicted_gap_begin = 0;
      st.evicted_gap_end = 0;
    }
    return SlotCopyOp{.src_slot = st.active_slot, .dst_slot = st.ring.back().slot_id};
  }
  if (step_id <= st.committed_step) {
    while (!st.ring.empty()) {
      free_slot_locked(st.ring.front().slot_id);
      st.ring.pop_front();
    }
    st.oldest_retained_base_step = std::max(st.oldest_retained_base_step, step_id);
    st.evicted_gap_begin = 0;
    st.evicted_gap_end = 0;
  }

  int32_t snap_slot = -1;
  if (static_cast<int32_t>(st.ring.size()) >= ring_capacity_) {
    const bool pin_committed_baseline =
        (st.ring.front().step_id <= st.committed_step && st.ring.size() >= 2);
    if (pin_committed_baseline) {
      const SnapshotEntry victim = st.ring[1];
      st.ring.erase(st.ring.begin() + 1);
      snap_slot = victim.slot_id;
      const CausalStepId next_step = (st.ring.size() >= 2) ? st.ring[1].step_id : step_id;
      if (st.evicted_gap_begin == 0) {
        st.evicted_gap_begin = victim.step_id;
      }
      st.evicted_gap_end = next_step - 1;
    } else if (st.ring.front().step_id > st.committed_step && st.ring.front().step_id > 0) {
      const SnapshotEntry victim = st.ring.front();
      st.ring.pop_front();
      snap_slot = victim.slot_id;
      const CausalStepId next_step = !st.ring.empty() ? st.ring.front().step_id : step_id;
      if (st.evicted_gap_begin == 0) {
        st.evicted_gap_begin = victim.step_id;
      }
      st.evicted_gap_end = next_step - 1;
    } else {
      // ring_capacity_ == 1: cannot retain both baseline and new step.
      snap_slot = st.ring.front().slot_id;
      st.ring.pop_front();
      st.oldest_retained_base_step = !st.ring.empty() ? st.ring.front().step_id : step_id;
      st.evicted_gap_begin = 0;
      st.evicted_gap_end = 0;
    }
  } else {
    snap_slot = alloc_slot_locked();
  }

  st.ring.push_back(SnapshotEntry{.step_id = step_id, .slot_id = snap_slot});
  return SlotCopyOp{.src_slot = st.active_slot, .dst_slot = snap_slot};
}

std::vector<SlotCopyOp> RecurrentSnapshotArena::capture_snapshots_batch(
    const std::vector<SessionId>& session_ids, const std::vector<CausalStepId>& step_ids) {
  if (session_ids.size() != step_ids.size()) {
    throw std::invalid_argument("session_ids and step_ids size mismatch");
  }
  std::vector<SlotCopyOp> ops;
  ops.reserve(session_ids.size());
  for (size_t i = 0; i < session_ids.size(); ++i) {
    ops.push_back(capture_snapshot(session_ids[i], step_ids[i]));
  }
  return ops;
}

void RecurrentSnapshotArena::commit_up_to(SessionId session_id, CausalStepId confirmed_step) {
  std::lock_guard<std::mutex> lk(mu_);
  auto it = sessions_.find(session_id);
  if (it == sessions_.end()) {
    return;
  }
  auto& st = it->second;
  if (confirmed_step > st.committed_step) {
    st.committed_step = confirmed_step;
  }
  if (st.evicted_gap_begin > 0 && st.committed_step >= st.evicted_gap_begin) {
    if (!st.ring.empty() && st.ring.front().step_id < st.evicted_gap_begin) {
      free_slot_locked(st.ring.front().slot_id);
      st.ring.pop_front();
    }
    st.oldest_retained_base_step =
        std::max(st.oldest_retained_base_step, st.evicted_gap_end + 1);
    st.evicted_gap_begin = 0;
    st.evicted_gap_end = 0;
  }
  // Keep the latest snapshot <= committed_step so rollback to committed_step remains exact.
  while (st.ring.size() >= 2 && st.ring[1].step_id <= st.committed_step) {
    free_slot_locked(st.ring.front().slot_id);
    st.ring.pop_front();
  }
  if (!st.ring.empty() && st.ring.front().step_id <= st.committed_step) {
    st.oldest_retained_base_step =
        std::max(st.oldest_retained_base_step, st.ring.front().step_id);
  }
  if (st.evicted_gap_begin > 0 && st.oldest_retained_base_step > st.evicted_gap_end) {
    st.evicted_gap_begin = 0;
    st.evicted_gap_end = 0;
  }
}

void RecurrentSnapshotArena::validate_rewind_to_step(
    SessionId session_id, CausalStepId confirmed_step) const {
  std::lock_guard<std::mutex> lk(mu_);
  auto it = sessions_.find(session_id);
  if (it == sessions_.end()) {
    throw std::out_of_range("Unknown session_id in RecurrentSnapshotArena::validate_rewind_to_step");
  }
  const auto& st = it->second;
  if (confirmed_step < st.oldest_retained_base_step ||
      (st.evicted_gap_begin > 0 && confirmed_step >= st.evicted_gap_begin &&
       confirmed_step <= st.evicted_gap_end)) {
    throw std::out_of_range(
        "Requested barge-in rollback step exceeds recurrent snapshot ring_capacity window");
  }
}

SlotCopyOp RecurrentSnapshotArena::rewind_to_step(
    SessionId session_id, CausalStepId confirmed_step) {
  std::lock_guard<std::mutex> lk(mu_);
  auto it = sessions_.find(session_id);
  if (it == sessions_.end()) {
    throw std::out_of_range("Unknown session_id in RecurrentSnapshotArena::rewind_to_step");
  }
  auto& st = it->second;
  if (confirmed_step < st.oldest_retained_base_step ||
      (st.evicted_gap_begin > 0 && confirmed_step >= st.evicted_gap_begin &&
       confirmed_step <= st.evicted_gap_end)) {
    throw std::out_of_range(
        "Requested barge-in rollback step exceeds recurrent snapshot ring_capacity window");
  }

  while (!st.ring.empty() && st.ring.back().step_id > confirmed_step) {
    free_slot_locked(st.ring.back().slot_id);
    st.ring.pop_back();
  }
  if (st.evicted_gap_begin > 0 && confirmed_step < st.evicted_gap_begin) {
    st.evicted_gap_begin = 0;
    st.evicted_gap_end = 0;
  }
  st.committed_step = std::min(st.committed_step, confirmed_step);

  if (st.ring.empty()) {
    return SlotCopyOp{.src_slot = -1, .dst_slot = st.active_slot};
  }
  return SlotCopyOp{.src_slot = st.ring.back().slot_id, .dst_slot = st.active_slot};
}

SlotCopyOp RecurrentSnapshotArena::reset_to_active(
    SessionId session_id, CausalStepId baseline_step) {
  std::lock_guard<std::mutex> lk(mu_);
  auto it = sessions_.find(session_id);
  if (it == sessions_.end()) {
    throw std::out_of_range("Unknown session_id in RecurrentSnapshotArena::reset_to_active");
  }
  auto& st = it->second;
  while (!st.ring.empty()) {
    free_slot_locked(st.ring.back().slot_id);
    st.ring.pop_back();
  }
  const int32_t snap_slot = alloc_slot_locked();
  st.ring.push_back(SnapshotEntry{.step_id = baseline_step, .slot_id = snap_slot});
  st.committed_step = baseline_step;
  st.oldest_retained_base_step = baseline_step;
  st.evicted_gap_begin = 0;
  st.evicted_gap_end = 0;
  return SlotCopyOp{.src_slot = st.active_slot, .dst_slot = snap_slot};
}

int32_t RecurrentSnapshotArena::free_slot_count() const {
  std::lock_guard<std::mutex> lk(mu_);
  return static_cast<int32_t>(free_slots_.size());
}

}  // namespace duplexrt
