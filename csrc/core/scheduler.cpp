#include "core/scheduler.h"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace duplexrt {

TimelineScheduler::TimelineScheduler(std::shared_ptr<StreamTransport> transport)
    : transport_(transport ? std::move(transport) : std::make_shared<LocalMemoryTransport>()) {}

void TimelineScheduler::register_stream_spec(const StreamSpec& spec) {
  std::lock_guard<std::mutex> lk(mu_);
  if (stream_specs_.find(spec.stream_id) != stream_specs_.end()) {
    throw std::invalid_argument("Duplicate stream_id in register_stream_spec");
  }
  stream_specs_[spec.stream_id] = spec;
}

void TimelineScheduler::register_stage_spec(StageSpec spec) {
  if (spec.num_slices <= 0) {
    throw std::invalid_argument("StageSpec.num_slices must be >= 1");
  }
  if (spec.urgent_output_stage && spec.num_slices > 1) {
    throw std::invalid_argument("Urgent output stages must execute as a single unfragmented slice");
  }
  if (spec.batch_buckets.empty() || spec.token_buckets.empty()) {
    throw std::invalid_argument("StageSpec batch_buckets and token_buckets must be non-empty");
  }
  std::sort(spec.batch_buckets.begin(), spec.batch_buckets.end());
  std::sort(spec.token_buckets.begin(), spec.token_buckets.end());

  std::lock_guard<std::mutex> lk(mu_);
  if (stage_idx_by_id_.find(spec.stage_id) != stage_idx_by_id_.end()) {
    throw std::invalid_argument("Duplicate stage_id in register_stage_spec");
  }
  const size_t idx = stage_order_.size();
  stage_idx_by_id_[spec.stage_id] = idx;
  stage_order_.push_back(std::move(spec));
}

int32_t TimelineScheduler::attach_kv_arena(std::shared_ptr<PagedKVArena> arena) {
  if (!arena) {
    throw std::invalid_argument("Cannot attach null PagedKVArena");
  }
  std::lock_guard<std::mutex> lk(mu_);
  const int32_t id = static_cast<int32_t>(kv_arenas_.size());
  for (const auto& [sid, _] : sessions_) {
    if (!arena->has_session(sid)) {
      arena->register_session(sid);
    }
  }
  kv_arenas_.push_back(std::move(arena));
  return id;
}

int32_t TimelineScheduler::attach_recurrent_arena(
    std::shared_ptr<RecurrentSnapshotArena> arena) {
  if (!arena) {
    throw std::invalid_argument("Cannot attach null RecurrentSnapshotArena");
  }
  std::lock_guard<std::mutex> lk(mu_);
  const int32_t id = static_cast<int32_t>(recurrent_arenas_.size());
  for (const auto& [sid, _] : sessions_) {
    if (!arena->has_session(sid)) {
      arena->register_session(sid);
    }
  }
  recurrent_arenas_.push_back(std::move(arena));
  return id;
}

void TimelineScheduler::open_session(SessionId session_id) {
  std::lock_guard<std::mutex> lk(mu_);
  if (sessions_.find(session_id) != sessions_.end()) {
    throw std::invalid_argument("Session already open in TimelineScheduler");
  }
  SessionState st;
  st.session_id = session_id;
  for (const auto& [stream_id, spec] : stream_specs_) {
    if (spec.is_input) {
      st.inputs.emplace(
          stream_id,
          std::make_unique<InputStreamBuffer>(stream_id, spec.delivery_mode, spec.max_queue_depth));
    } else {
      st.outputs.emplace(
          stream_id,
          std::make_unique<OutputStreamTracker>(
              stream_id, spec.output_behavior, spec.deadline_ns));
    }
  }
  for (auto& kv : kv_arenas_) {
    if (!kv->has_session(session_id)) {
      kv->register_session(session_id);
    }
  }
  for (auto& rec : recurrent_arenas_) {
    if (!rec->has_session(session_id)) {
      rec->register_session(session_id);
    }
  }
  sessions_.emplace(session_id, std::move(st));
}

std::vector<PayloadId> TimelineScheduler::close_session(SessionId session_id) {
  std::vector<PayloadId> released;
  std::lock_guard<std::mutex> lk(mu_);
  auto it = sessions_.find(session_id);
  if (it == sessions_.end()) {
    return released;
  }
  for (auto& [_, inp] : it->second.inputs) {
    auto ids = inp->clear();
    released.insert(released.end(), ids.begin(), ids.end());
  }
  for (auto& [_, out] : it->second.outputs) {
    auto ids = out->clear();
    released.insert(released.end(), ids.begin(), ids.end());
  }
  auto transport_ids = transport_->purge_session(session_id);
  released.insert(released.end(), transport_ids.begin(), transport_ids.end());

  if (paused_sliced_task_.has_value()) {
    auto& items = paused_sliced_task_->task.items;
    std::vector<ScheduledBatchItem> kept;
    kept.reserve(items.size());
    for (auto& item : items) {
      if (item.session_id == session_id) {
        for (const auto& pkt : item.packets) {
          if (pkt.payload_id != 0) {
            released.push_back(pkt.payload_id);
          }
        }
      } else {
        kept.push_back(std::move(item));
      }
    }
    items.swap(kept);
    if (items.empty()) {
      paused_sliced_task_.reset();
    }
  }

  for (auto& kv : kv_arenas_) {
    kv->unregister_session(session_id);
  }
  for (auto& rec : recurrent_arenas_) {
    rec->unregister_session(session_id);
  }
  sessions_.erase(it);
  return released;
}

bool TimelineScheduler::has_session(SessionId session_id) const {
  std::lock_guard<std::mutex> lk(mu_);
  return sessions_.find(session_id) != sessions_.end();
}

std::optional<PayloadId> TimelineScheduler::push_external_input(
    SessionId session_id,
    StreamId stream_id,
    PayloadId payload_id,
    int32_t num_tokens,
    int64_t t_obs_ns,
    std::vector<uint64_t> tile_keys,
    std::vector<uint64_t> content_hashes,
    int64_t tile_ttl_ns) {
  std::lock_guard<std::mutex> lk(mu_);
  auto sit = sessions_.find(session_id);
  if (sit == sessions_.end()) {
    throw std::out_of_range("Unknown session_id in push_external_input");
  }
  auto iit = sit->second.inputs.find(stream_id);
  if (iit == sit->second.inputs.end()) {
    throw std::out_of_range("Unknown external input stream_id");
  }

  const CausalStepId step = sit->second.next_step_id++;
  sit->second.active_latest_step = step;
  StreamPacket pkt;
  pkt.payload_id = payload_id;
  pkt.session_id = session_id;
  pkt.stream_id = stream_id;
  pkt.num_tokens = num_tokens;
  pkt.lineage = CausalLineageSpan{.min_step = step, .max_step = step, .t_obs_ns = t_obs_ns};
  pkt.tile_keys = std::move(tile_keys);
  pkt.content_hashes = std::move(content_hashes);
  pkt.tile_ttl_ns = tile_ttl_ns;
  return iit->second->push(std::move(pkt));
}

bool TimelineScheduler::session_ready_for_stage_locked(
    const SessionState& sess, const StageSpec& stage) const {
  if (stage.external_inputs.empty() && stage.internal_inputs.empty()) {
    return false;
  }
  // A stage fires as soon as at least one declared external or internal input stream has ready data.
  for (StreamId sid : stage.external_inputs) {
    auto it = sess.inputs.find(sid);
    if (it != sess.inputs.end() && it->second->has_ready()) {
      return true;
    }
  }
  for (StreamId eid : stage.internal_inputs) {
    if (transport_->has_ready(eid, sess.session_id)) {
      return true;
    }
  }
  return false;
}

int64_t TimelineScheduler::session_min_slack_locked(
    const SessionState& sess, int64_t now_ns) const {
  if (sess.outputs.empty()) {
    return std::numeric_limits<int64_t>::max() / 2;
  }
  int64_t min_slack = std::numeric_limits<int64_t>::max() / 2;
  for (const auto& [_, out] : sess.outputs) {
    min_slack = std::min(min_slack, out->playout_slack_ns(now_ns));
  }
  return min_slack;
}

int64_t TimelineScheduler::stage_min_slack_locked(
    const SessionState& sess, const StageSpec& stage, int64_t now_ns) const {
  if (stage.external_outputs.empty()) {
    return session_min_slack_locked(sess, now_ns);
  }
  int64_t min_slack = std::numeric_limits<int64_t>::max() / 2;
  bool found = false;
  for (StreamId sid : stage.external_outputs) {
    auto it = sess.outputs.find(sid);
    if (it != sess.outputs.end()) {
      min_slack = std::min(min_slack, it->second->playout_slack_ns(now_ns));
      found = true;
    }
  }
  return found ? min_slack : session_min_slack_locked(sess, now_ns);
}

int32_t TimelineScheduler::select_bucket(const std::vector<int32_t>& buckets, int32_t value) {
  for (int32_t b : buckets) {
    if (b >= value) {
      return b;
    }
  }
  throw std::overflow_error("Requested batch or token count exceeds largest configured bucket");
}

ScheduledTask TimelineScheduler::build_stage_batch_locked(
    const StageSpec& stage, int64_t now_ns, bool preempting) {
  struct Candidate {
    SessionId session_id;
    int64_t slack_ns;
  };
  std::vector<Candidate> ready;
  ready.reserve(sessions_.size());
  for (const auto& [sid, sess] : sessions_) {
    if (session_ready_for_stage_locked(sess, stage)) {
      ready.push_back(
          Candidate{.session_id = sid, .slack_ns = stage_min_slack_locked(sess, stage, now_ns)});
    }
  }
  // Earliest Playout Slack First (EDF) ordering across concurrent sessions.
  std::sort(ready.begin(), ready.end(), [](const Candidate& a, const Candidate& b) {
    if (a.slack_ns != b.slack_ns) {
      return a.slack_ns < b.slack_ns;
    }
    return a.session_id < b.session_id;
  });

  const int32_t max_b = stage.batch_buckets.back();
  const int32_t count = std::min<int32_t>(static_cast<int32_t>(ready.size()), max_b);

  ScheduledTask task;
  task.task_id = next_task_id_++;
  task.stage_id = stage.stage_id;
  task.slice_idx = 0;
  task.num_slices = stage.num_slices;
  task.batch_bucket = select_bucket(stage.batch_buckets, count);
  task.preempted_inflight_slice = preempting;
  task.items.reserve(count);

  int32_t max_tokens_in_batch = 1;
  for (int32_t i = 0; i < count; ++i) {
    SessionState& sess = sessions_.at(ready[i].session_id);
    ScheduledBatchItem item;
    item.session_id = sess.session_id;
    item.playout_slack_ns = ready[i].slack_ns;

    for (StreamId sid : stage.external_inputs) {
      auto pkt_opt = sess.inputs.at(sid)->pop();
      if (pkt_opt.has_value()) {
        item.lineage.merge(pkt_opt->lineage);
        item.total_input_tokens += pkt_opt->num_tokens;
        item.packets.push_back(std::move(*pkt_opt));
      }
    }
    for (StreamId eid : stage.internal_inputs) {
      auto pkt_opt = transport_->try_pop(eid, sess.session_id);
      if (pkt_opt.has_value()) {
        item.lineage.merge(pkt_opt->lineage);
        item.total_input_tokens += pkt_opt->num_tokens;
        item.packets.push_back(std::move(*pkt_opt));
      }
    }
    max_tokens_in_batch = std::max(max_tokens_in_batch, item.total_input_tokens);
    task.items.push_back(std::move(item));
  }
  task.token_bucket = select_bucket(stage.token_buckets, max_tokens_in_batch);
  return task;
}

std::optional<ScheduledTask> TimelineScheduler::schedule_next(int64_t now_ns) {
  std::lock_guard<std::mutex> lk(mu_);

  // Automatically reclaim any committed spatial-tile pages whose sliding TTL has expired.
  for (const auto& [sid, _] : sessions_) {
    for (auto& kv : kv_arenas_) {
      kv->evict_expired_tiles(sid, now_ns);
    }
  }

  // 1. Check urgent output-producing stages that may preempt an in-flight sliced prefill stage.
  const StageSpec* best_urgent = nullptr;
  int64_t best_urgent_slack = std::numeric_limits<int64_t>::max();

  for (const auto& stage : stage_order_) {
    if (!stage.urgent_output_stage) {
      continue;
    }
    for (const auto& [_, sess] : sessions_) {
      if (!session_ready_for_stage_locked(sess, stage)) {
        continue;
      }
      const int64_t slack = stage_min_slack_locked(sess, stage, now_ns);
      if (paused_sliced_task_.has_value()) {
        if (slack <= stage.preemption_slack_ns && slack < best_urgent_slack) {
          best_urgent_slack = slack;
          best_urgent = &stage;
        }
      } else if (slack < best_urgent_slack) {
        best_urgent_slack = slack;
        best_urgent = &stage;
      }
    }
  }

  if (best_urgent != nullptr) {
    const bool did_preempt = paused_sliced_task_.has_value();
    if (did_preempt) {
      ++telem_.slice_preemptions;
    }
    ScheduledTask task = build_stage_batch_locked(*best_urgent, now_ns, did_preempt);
    ++telem_.tasks_scheduled;
    active_tasks_[task.task_id] = task;
    return task;
  }

  // 2. Resume in-flight <= 2 ms sliced task if one is paused at an intermediate slice boundary.
  if (paused_sliced_task_.has_value()) {
    if (paused_sliced_task_->task.items.empty()) {
      paused_sliced_task_.reset();
    } else {
      ScheduledTask resumed = paused_sliced_task_->task;
      resumed.slice_idx = paused_sliced_task_->next_slice_idx;
      resumed.preempted_inflight_slice = false;
      active_tasks_[resumed.task_id] = resumed;
      return resumed;
    }
  }

  // 3. Otherwise schedule the next ready non-urgent stage (e.g., encoders / chunk prefill).
  const StageSpec* best_regular = nullptr;
  int64_t best_regular_slack = std::numeric_limits<int64_t>::max();
  for (const auto& stage : stage_order_) {
    if (stage.urgent_output_stage) {
      continue;
    }
    for (const auto& [_, sess] : sessions_) {
      if (!session_ready_for_stage_locked(sess, stage)) {
        continue;
      }
      const int64_t slack = stage_min_slack_locked(sess, stage, now_ns);
      if (slack < best_regular_slack) {
        best_regular_slack = slack;
        best_regular = &stage;
      }
    }
  }

  if (best_regular != nullptr) {
    ScheduledTask task = build_stage_batch_locked(*best_regular, now_ns, false);
    ++telem_.tasks_scheduled;
    active_tasks_[task.task_id] = task;
    if (task.num_slices > 1) {
      paused_sliced_task_ = InFlightSlicedTask{.task = task, .next_slice_idx = 0};
    }
    return task;
  }

  return std::nullopt;
}

std::vector<PayloadId> TimelineScheduler::complete_task_slice(
    uint64_t task_id,
    int32_t slice_idx,
    const std::vector<StreamPacket>& emitted_packets,
    int64_t now_ns) {
  std::vector<PayloadId> dropped_payloads;
  std::lock_guard<std::mutex> lk(mu_);
  auto ait = active_tasks_.find(task_id);
  if (ait == active_tasks_.end()) {
    return dropped_payloads;
  }
  const ScheduledTask completed = ait->second;
  active_tasks_.erase(ait);
  ++telem_.slices_executed;

  const bool final_slice = (slice_idx + 1) >= completed.num_slices;
  if (!final_slice) {
    if (paused_sliced_task_.has_value() && paused_sliced_task_->task.task_id == task_id) {
      paused_sliced_task_->next_slice_idx = slice_idx + 1;
    }
    return dropped_payloads;
  }

  if (paused_sliced_task_.has_value() && paused_sliced_task_->task.task_id == task_id) {
    paused_sliced_task_.reset();
  }

  // Build lookup of input lineage per session in this completed batch so emitted packets inherit it.
  std::unordered_map<SessionId, CausalLineageSpan> lineage_by_session;
  for (const auto& item : completed.items) {
    lineage_by_session[item.session_id] = item.lineage;
  }

  const StageSpec& stage = stage_order_.at(stage_idx_by_id_.at(completed.stage_id));
  // Align zero-duration discrete events emitted in the same step to any continuous chunk's playout start.
  std::unordered_map<SessionId, int64_t> session_step_play_start;
  std::unordered_map<SessionId, bool> session_emitted_any;
  std::vector<StreamPacket> deferred_discrete;

  for (StreamPacket pkt : emitted_packets) {
    auto lit = lineage_by_session.find(pkt.session_id);
    if (lit != lineage_by_session.end()) {
      if (pkt.lineage.max_step == 0) {
        pkt.lineage = lit->second;
      } else if (pkt.lineage.t_obs_ns == 0) {
        pkt.lineage.t_obs_ns = lit->second.t_obs_ns;
      }
    }

    const bool is_ext_out =
        std::find(stage.external_outputs.begin(), stage.external_outputs.end(), pkt.stream_id) !=
        stage.external_outputs.end();
    if (!is_ext_out) {
      const bool is_int_out =
          std::find(stage.internal_outputs.begin(), stage.internal_outputs.end(), pkt.stream_id) !=
          stage.internal_outputs.end();
      if (!is_int_out) {
        throw std::invalid_argument("Stage emitted packet to undeclared output stream_id");
      }
      session_emitted_any[pkt.session_id] = true;
      transport_->send(pkt.stream_id, std::move(pkt));
      continue;
    }

    if (pkt.duration_ns == 0 && pkt.target_playout_ns == 0) {
      deferred_discrete.push_back(std::move(pkt));
      continue;
    }

    auto sit = sessions_.find(pkt.session_id);
    if (sit != sessions_.end()) {
      auto oit = sit->second.outputs.find(pkt.stream_id);
      if (oit != sit->second.outputs.end()) {
        if (oit->second->enabled()) {
          session_emitted_any[pkt.session_id] = true;
          const int64_t rem = oit->second->playout_slack_ns(now_ns);
          const int64_t est_start = now_ns + std::max<int64_t>(0, rem);
          session_step_play_start[pkt.session_id] = est_start;
        }
        if (auto dropped = oit->second->enqueue_generated(std::move(pkt), now_ns);
            dropped.has_value()) {
          dropped_payloads.push_back(*dropped);
        }
      }
    }
  }

  for (StreamPacket& pkt : deferred_discrete) {
    auto sit = sessions_.find(pkt.session_id);
    if (sit == sessions_.end()) continue;
    auto oit = sit->second.outputs.find(pkt.stream_id);
    if (oit == sit->second.outputs.end()) continue;
    if (oit->second->enabled()) {
      session_emitted_any[pkt.session_id] = true;
    }
    auto pit = session_step_play_start.find(pkt.session_id);
    if (pit != session_step_play_start.end()) {
      pkt.target_playout_ns = pit->second;
      // Discrete event dispatched alongside a continuous chunk completes after that chunk begins.
      pkt.duration_ns = 1;
    }
    if (auto dropped = oit->second->enqueue_generated(std::move(pkt), now_ns);
        dropped.has_value()) {
      dropped_payloads.push_back(*dropped);
    }
  }

  for (const auto& [sid, lin] : lineage_by_session) {
    auto sit = sessions_.find(sid);
    if (sit != sessions_.end() && !session_emitted_any[sid]) {
      bool stage_has_active_output = !stage.internal_outputs.empty();
      if (!stage_has_active_output) {
        for (StreamId out_id : stage.external_outputs) {
          auto oit = sit->second.outputs.find(out_id);
          if (oit != sit->second.outputs.end() && oit->second->enabled()) {
            stage_has_active_output = true;
            break;
          }
        }
      }
      if (stage_has_active_output) {
        const CausalStepId step_s = (lin.min_step > 0) ? lin.min_step : lin.max_step;
        if (step_s > 0) {
          auto& pend = sit->second.min_unacked_generator_step;
          if (!pend.has_value() || step_s < *pend) {
            pend = step_s;
          }
        }
      }
    }
    commit_session_watermark_locked(sid);
  }
  return dropped_payloads;
}

void TimelineScheduler::commit_session_watermark_locked(SessionId session_id) {
  auto sit = sessions_.find(session_id);
  if (sit == sessions_.end()) {
    return;
  }
  const SessionState& sess = sit->second;
  const CausalStepId latest_step = sess.active_latest_step;
  if (latest_step <= 0) {
    return;
  }

  std::optional<CausalStepId> min_inflight_step;
  auto track_inflight = [&min_inflight_step](CausalStepId s) {
    const CausalStepId eff = (s > 0) ? s : 1;
    if (!min_inflight_step.has_value() || eff < *min_inflight_step) {
      min_inflight_step = eff;
    }
  };

  for (const auto& [_, task] : active_tasks_) {
    for (const auto& item : task.items) {
      if (item.session_id == session_id) {
        track_inflight(item.lineage.min_step > 0 ? item.lineage.min_step : item.lineage.max_step);
      }
    }
  }
  if (paused_sliced_task_.has_value()) {
    for (const auto& item : paused_sliced_task_->task.items) {
      if (item.session_id == session_id) {
        track_inflight(item.lineage.min_step > 0 ? item.lineage.min_step : item.lineage.max_step);
      }
    }
  }
  for (const auto& [_, inp] : sess.inputs) {
    if (auto s = inp->min_pending_step(); s.has_value()) {
      track_inflight(*s);
    }
  }
  if (auto s = transport_->min_pending_step(session_id); s.has_value()) {
    track_inflight(*s);
  }

  bool any_unacked_output = false;
  bool any_enabled_output = false;
  CausalStepId max_confirmed = 0;
  CausalStepId min_unacked_confirmed = std::numeric_limits<CausalStepId>::max();
  for (const auto& [_, out] : sess.outputs) {
    if (out->enabled()) {
      any_enabled_output = true;
    }
    const CausalStepId cstep = out->confirmed_step();
    max_confirmed = std::max(max_confirmed, cstep);
    if (out->has_unacknowledged_output()) {
      any_unacked_output = true;
      min_unacked_confirmed = std::min(min_unacked_confirmed, cstep);
    }
  }

  const CausalStepId eff_confirmed =
      any_unacked_output ? std::min(max_confirmed, min_unacked_confirmed) : max_confirmed;
  if (sit->second.min_unacked_generator_step.has_value()) {
    if (!any_enabled_output || eff_confirmed >= *sit->second.min_unacked_generator_step) {
      sit->second.min_unacked_generator_step.reset();
    } else {
      track_inflight(*sit->second.min_unacked_generator_step);
    }
  }

  CausalStepId commit_step = 0;
  if (!min_inflight_step.has_value() && !any_unacked_output) {
    commit_step = latest_step;
    for (auto& [_, out] : sit->second.outputs) {
      out->advance_confirmed_step(commit_step);
    }
  } else {
    commit_step = eff_confirmed;
    if (min_inflight_step.has_value()) {
      commit_step = std::min(commit_step, std::max<CausalStepId>(0, *min_inflight_step - 1));
    }
  }

  if (commit_step > 0) {
    sit->second.committed_step = std::max(sit->second.committed_step, commit_step);
    for (auto& kv : kv_arenas_) {
      kv->commit_up_to(session_id, commit_step);
    }
    for (auto& rec : recurrent_arenas_) {
      rec->commit_up_to(session_id, commit_step);
    }
  }
}

std::optional<StreamPacket> TimelineScheduler::pop_external_output(
    SessionId session_id, StreamId stream_id) {
  std::lock_guard<std::mutex> lk(mu_);
  auto sit = sessions_.find(session_id);
  if (sit == sessions_.end()) {
    throw std::out_of_range("Unknown session_id in pop_external_output");
  }
  auto oit = sit->second.outputs.find(stream_id);
  if (oit == sit->second.outputs.end()) {
    throw std::out_of_range("Unknown output stream_id in pop_external_output");
  }
  return oit->second->pop_for_delivery();
}

int64_t TimelineScheduler::session_min_output_slack_ns(
    SessionId session_id, int64_t now_ns) const {
  std::lock_guard<std::mutex> lk(mu_);
  auto sit = sessions_.find(session_id);
  if (sit == sessions_.end()) {
    throw std::out_of_range("Unknown session_id in session_min_output_slack_ns");
  }
  return session_min_slack_locked(sit->second, now_ns);
}

bool TimelineScheduler::requires_slice_sync_locked(int64_t now_ns) const {
  int64_t max_urgent_slack_ns = 25'000'000;
  for (const auto& stage : stage_order_) {
    if (!stage.urgent_output_stage) {
      continue;
    }
    max_urgent_slack_ns = std::max(max_urgent_slack_ns, stage.preemption_slack_ns);
    for (const auto& [_, sess] : sessions_) {
      if (session_ready_for_stage_locked(sess, stage)) {
        return true;
      }
    }
  }
  const int64_t horizon_ns = 2 * max_urgent_slack_ns;
  for (const auto& [_, sess] : sessions_) {
    for (const auto& [_, out] : sess.outputs) {
      if (out->approaching_playout_deadline(now_ns, horizon_ns)) {
        return true;
      }
    }
  }
  return false;
}

bool TimelineScheduler::requires_slice_sync(int64_t now_ns) const {
  std::lock_guard<std::mutex> lk(mu_);
  return requires_slice_sync_locked(now_ns);
}

bool TimelineScheduler::can_coalesce_slices(int64_t now_ns) const {
  std::lock_guard<std::mutex> lk(mu_);
  if (requires_slice_sync_locked(now_ns)) {
    return false;
  }
  for (const auto& [_, sess] : sessions_) {
    for (const auto& [_, out] : sess.outputs) {
      if (out->enabled() && out->behavior() == OutputBehavior::kContinuous &&
          out->has_unacknowledged_output()) {
        return false;
      }
    }
  }
  return true;
}

std::vector<PayloadId> TimelineScheduler::set_output_enabled(
    SessionId session_id, StreamId stream_id, bool enabled) {
  std::lock_guard<std::mutex> lk(mu_);
  auto sit = sessions_.find(session_id);
  if (sit == sessions_.end()) {
    throw std::out_of_range("Unknown session_id in set_output_enabled");
  }
  auto oit = sit->second.outputs.find(stream_id);
  if (oit == sit->second.outputs.end()) {
    throw std::out_of_range("Unknown output stream_id in set_output_enabled");
  }
  std::vector<PayloadId> dropped = oit->second->set_enabled(enabled);
  if (!enabled) {
    commit_session_watermark_locked(session_id);
  }
  return dropped;
}

bool TimelineScheduler::is_output_enabled(SessionId session_id, StreamId stream_id) const {
  std::lock_guard<std::mutex> lk(mu_);
  auto sit = sessions_.find(session_id);
  if (sit == sessions_.end()) {
    throw std::out_of_range("Unknown session_id in is_output_enabled");
  }
  auto oit = sit->second.outputs.find(stream_id);
  if (oit == sit->second.outputs.end()) {
    throw std::out_of_range("Unknown output stream_id in is_output_enabled");
  }
  return oit->second->enabled();
}

CausalStepId TimelineScheduler::acknowledge_output_playout(
    SessionId session_id, StreamId stream_id, int64_t played_until_ns) {
  std::lock_guard<std::mutex> lk(mu_);
  auto sit = sessions_.find(session_id);
  if (sit == sessions_.end()) {
    throw std::out_of_range("Unknown session_id in acknowledge_output_playout");
  }
  auto oit = sit->second.outputs.find(stream_id);
  if (oit == sit->second.outputs.end()) {
    throw std::out_of_range("Unknown output stream_id in acknowledge_output_playout");
  }
  const CausalStepId step = oit->second->acknowledge_playout(played_until_ns);
  commit_session_watermark_locked(session_id);
  return step;
}

BargeInRollbackPlan TimelineScheduler::barge_in(SessionId session_id, int64_t interrupt_ns) {
  const int64_t t0 = steady_now_ns();
  std::lock_guard<std::mutex> lk(mu_);
  auto sit = sessions_.find(session_id);
  if (sit == sessions_.end()) {
    throw std::out_of_range("Unknown session_id in barge_in");
  }

  BargeInRollbackPlan plan;
  plan.session_id = session_id;

  // 0. Validate up front that every RecurrentSnapshotArena retains the target rollback step
  // before mutating any output trackers, input queues, or KV arenas.
  CausalStepId pre_confirmed = sit->second.committed_step;
  for (const auto& [_, out] : sit->second.outputs) {
    pre_confirmed = std::max(pre_confirmed, out->resolve_confirmed_step(interrupt_ns));
  }
  for (const auto& rec : recurrent_arenas_) {
    rec->validate_rewind_to_step(session_id, pre_confirmed);
  }

  // 1. Flush all external output stream trackers and find exact last experienced CausalStepId.
  CausalStepId confirmed = sit->second.committed_step;
  for (auto& [stream_id, out] : sit->second.outputs) {
    OutputFlushResult fres = out->barge_in_flush(interrupt_ns);
    confirmed = std::max(confirmed, fres.confirmed_step);
    plan.dropped_payloads.insert(
        plan.dropped_payloads.end(), fres.dropped_payloads.begin(), fres.dropped_payloads.end());
    if (fres.requires_damping) {
      plan.damped_output_streams.push_back(stream_id);
    }
  }
  plan.confirmed_step = confirmed;

  // 2. Purge all unconsumed pre-interrupt external inputs and pending inter-stage packets.
  for (auto& [_, inp] : sit->second.inputs) {
    auto stale_in = inp->clear();
    plan.dropped_payloads.insert(plan.dropped_payloads.end(), stale_in.begin(), stale_in.end());
  }
  auto purged = transport_->purge_session(session_id);
  plan.dropped_payloads.insert(plan.dropped_payloads.end(), purged.begin(), purged.end());

  // 3. Remove speculative items for this session from any paused sliced batch.
  if (paused_sliced_task_.has_value()) {
    auto& items = paused_sliced_task_->task.items;
    std::vector<ScheduledBatchItem> kept;
    kept.reserve(items.size());
    for (auto& item : items) {
      if (item.session_id == session_id && item.lineage.max_step > confirmed) {
        for (const auto& pkt : item.packets) {
          if (pkt.payload_id != 0) {
            plan.dropped_payloads.push_back(pkt.payload_id);
          }
        }
      } else {
        kept.push_back(std::move(item));
      }
    }
    items.swap(kept);
    if (items.empty()) {
      paused_sliced_task_.reset();
    }
  }

  // 4. Rewind every PagedKVArena and RecurrentSnapshotArena to confirmed_step.
  for (size_t i = 0; i < kv_arenas_.size(); ++i) {
    auto [slots, vals] = kv_arenas_[i]->rewind_to_step(session_id, confirmed);
    if (!slots.empty()) {
      plan.kv_tobs_restore_ops.push_back(KVTobsRestoreOp{
          .arena_idx = static_cast<int32_t>(i),
          .phys_slots = std::move(slots),
          .t_obs_ns = std::move(vals),
      });
    }
  }
  for (size_t i = 0; i < recurrent_arenas_.size(); ++i) {
    SlotCopyOp op = recurrent_arenas_[i]->rewind_to_step(session_id, confirmed);
    plan.recurrent_restore_ops.emplace_back(static_cast<int32_t>(i), op);
  }
  sit->second.active_latest_step = confirmed;
  sit->second.min_unacked_generator_step.reset();
  CausalStepId eff_commit = confirmed;
  if (paused_sliced_task_.has_value()) {
    for (const auto& item : paused_sliced_task_->task.items) {
      if (item.session_id == session_id) {
        const CausalStepId s =
            (item.lineage.min_step > 0) ? item.lineage.min_step : item.lineage.max_step;
        eff_commit = std::min(eff_commit, std::max<CausalStepId>(0, (s > 0 ? s : 1) - 1));
      }
    }
  }
  sit->second.committed_step = eff_commit;

  const int64_t dt = std::max<int64_t>(0, steady_now_ns() - t0);
  plan.rollback_duration_ns = dt;
  ++telem_.barge_in_rollbacks;
  telem_.last_rollback_ns = static_cast<uint64_t>(dt);
  telem_.max_rollback_ns = std::max(telem_.max_rollback_ns, static_cast<uint64_t>(dt));
  return plan;
}

CausalTailResetPlan TimelineScheduler::reset_session_causal_tail(SessionId session_id) {
  std::lock_guard<std::mutex> lk(mu_);
  auto sit = sessions_.find(session_id);
  if (sit == sessions_.end()) {
    throw std::out_of_range("Unknown session_id in reset_session_causal_tail");
  }

  CausalTailResetPlan plan;
  plan.session_id = session_id;
  const CausalStepId baseline_step =
      (sit->second.next_step_id > 0) ? (sit->second.next_step_id - 1) : 0;
  plan.baseline_step = baseline_step;

  for (auto& [_, inp] : sit->second.inputs) {
    auto ids = inp->clear();
    plan.dropped_payloads.insert(plan.dropped_payloads.end(), ids.begin(), ids.end());
  }
  for (auto& [_, out] : sit->second.outputs) {
    auto ids = out->reset_to_step(baseline_step);
    plan.dropped_payloads.insert(plan.dropped_payloads.end(), ids.begin(), ids.end());
  }
  auto transport_ids = transport_->purge_session(session_id);
  plan.dropped_payloads.insert(
      plan.dropped_payloads.end(), transport_ids.begin(), transport_ids.end());

  if (paused_sliced_task_.has_value()) {
    auto& items = paused_sliced_task_->task.items;
    std::vector<ScheduledBatchItem> kept;
    kept.reserve(items.size());
    for (auto& item : items) {
      if (item.session_id == session_id) {
        for (const auto& pkt : item.packets) {
          if (pkt.payload_id != 0) {
            plan.dropped_payloads.push_back(pkt.payload_id);
          }
        }
      } else {
        kept.push_back(std::move(item));
      }
    }
    items.swap(kept);
    if (items.empty()) {
      paused_sliced_task_.reset();
    }
  }

  for (auto& kv : kv_arenas_) {
    plan.rewound_kv_tokens += kv->reset_causal_tail(session_id, baseline_step);
  }
  for (size_t i = 0; i < recurrent_arenas_.size(); ++i) {
    SlotCopyOp op = recurrent_arenas_[i]->reset_to_active(session_id, baseline_step);
    plan.recurrent_snapshot_ops.emplace_back(static_cast<int32_t>(i), op);
  }
  sit->second.active_latest_step = baseline_step;
  sit->second.min_unacked_generator_step.reset();
  sit->second.committed_step = std::max(sit->second.committed_step, baseline_step);
  return plan;
}

bool TimelineScheduler::input_has_ready(SessionId session_id, StreamId stream_id) const {
  std::lock_guard<std::mutex> lk(mu_);
  auto sit = sessions_.find(session_id);
  if (sit == sessions_.end()) {
    throw std::out_of_range("Unknown session_id");
  }
  auto iit = sit->second.inputs.find(stream_id);
  if (iit == sit->second.inputs.end()) {
    throw std::out_of_range("Unknown input stream_id");
  }
  return iit->second->has_ready();
}

CausalStepId TimelineScheduler::session_committed_step(SessionId session_id) const {
  std::lock_guard<std::mutex> lk(mu_);
  auto sit = sessions_.find(session_id);
  if (sit == sessions_.end()) {
    throw std::out_of_range("Unknown session_id");
  }
  return sit->second.committed_step;
}

CausalStepId TimelineScheduler::session_latest_step(SessionId session_id) const {
  std::lock_guard<std::mutex> lk(mu_);
  auto sit = sessions_.find(session_id);
  if (sit == sessions_.end()) {
    throw std::out_of_range("Unknown session_id");
  }
  return sit->second.active_latest_step;
}

uint64_t TimelineScheduler::input_coalesced_drops(SessionId session_id, StreamId stream_id) const {
  std::lock_guard<std::mutex> lk(mu_);
  auto sit = sessions_.find(session_id);
  if (sit == sessions_.end()) {
    throw std::out_of_range("Unknown session_id");
  }
  auto iit = sit->second.inputs.find(stream_id);
  if (iit == sit->second.inputs.end()) {
    throw std::out_of_range("Unknown input stream_id");
  }
  return iit->second->coalesced_drops();
}

SchedulerTelemetry TimelineScheduler::telemetry() const {
  std::lock_guard<std::mutex> lk(mu_);
  return telem_;
}

void TimelineScheduler::reset_telemetry() {
  std::lock_guard<std::mutex> lk(mu_);
  telem_ = SchedulerTelemetry{};
}

}  // namespace duplexrt
