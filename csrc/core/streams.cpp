#include "core/streams.h"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace duplexrt {

void LocalMemoryTransport::send(StreamId edge_id, StreamPacket packet) {
  std::lock_guard<std::mutex> lk(mu_);
  queues_[make_key(edge_id, packet.session_id)].push_back(std::move(packet));
}

std::optional<StreamPacket> LocalMemoryTransport::try_pop(StreamId edge_id, SessionId session_id) {
  std::lock_guard<std::mutex> lk(mu_);
  auto it = queues_.find(make_key(edge_id, session_id));
  if (it == queues_.end() || it->second.empty()) {
    return std::nullopt;
  }
  StreamPacket pkt = std::move(it->second.front());
  it->second.pop_front();
  return pkt;
}

bool LocalMemoryTransport::has_ready(StreamId edge_id, SessionId session_id) const {
  std::lock_guard<std::mutex> lk(mu_);
  auto it = queues_.find(make_key(edge_id, session_id));
  return it != queues_.end() && !it->second.empty();
}

std::optional<CausalStepId> LocalMemoryTransport::min_pending_step(SessionId session_id) const {
  std::lock_guard<std::mutex> lk(mu_);
  std::optional<CausalStepId> min_step;
  for (const auto& [key, q] : queues_) {
    if (static_cast<SessionId>(key & 0xFFFFFFFFULL) == session_id) {
      for (const auto& pkt : q) {
        const CausalStepId s = (pkt.lineage.min_step > 0) ? pkt.lineage.min_step : pkt.lineage.max_step;
        if (!min_step.has_value() || (s > 0 && s < *min_step)) {
          min_step = s;
        }
      }
    }
  }
  return min_step;
}

std::vector<PayloadId> LocalMemoryTransport::purge_session(SessionId session_id) {
  std::vector<PayloadId> dropped;
  std::lock_guard<std::mutex> lk(mu_);
  for (auto it = queues_.begin(); it != queues_.end();) {
    if (static_cast<SessionId>(it->first & 0xFFFFFFFFULL) == session_id) {
      for (const auto& pkt : it->second) {
        if (pkt.payload_id != 0) {
          dropped.push_back(pkt.payload_id);
        }
      }
      it = queues_.erase(it);
    } else {
      ++it;
    }
  }
  return dropped;
}

InputStreamBuffer::InputStreamBuffer(
    StreamId stream_id, StreamDeliveryMode mode, size_t max_queue_depth)
    : stream_id_(stream_id), mode_(mode), max_queue_depth_(max_queue_depth) {}

std::optional<PayloadId> InputStreamBuffer::push(StreamPacket packet) {
  std::lock_guard<std::mutex> lk(mu_);
  if (mode_ == StreamDeliveryMode::kLatestFrame) {
    std::optional<PayloadId> evicted;
    if (latest_slot_.has_value()) {
      ++coalesced_drops_;
      if (latest_slot_->payload_id != 0) {
        evicted = latest_slot_->payload_id;
      }
    }
    latest_slot_ = std::move(packet);
    return evicted;
  }

  if (lossless_queue_.size() >= max_queue_depth_) {
    throw std::overflow_error("Lossless input stream buffer capacity exceeded");
  }
  lossless_queue_.push_back(std::move(packet));
  return std::nullopt;
}

std::optional<StreamPacket> InputStreamBuffer::pop() {
  std::lock_guard<std::mutex> lk(mu_);
  if (mode_ == StreamDeliveryMode::kLatestFrame) {
    if (!latest_slot_.has_value()) {
      return std::nullopt;
    }
    StreamPacket pkt = std::move(*latest_slot_);
    latest_slot_.reset();
    return pkt;
  }

  if (lossless_queue_.empty()) {
    return std::nullopt;
  }
  StreamPacket pkt = std::move(lossless_queue_.front());
  lossless_queue_.pop_front();
  return pkt;
}

bool InputStreamBuffer::has_ready() const {
  std::lock_guard<std::mutex> lk(mu_);
  if (mode_ == StreamDeliveryMode::kLatestFrame) {
    return latest_slot_.has_value();
  }
  return !lossless_queue_.empty();
}

std::optional<CausalStepId> InputStreamBuffer::min_pending_step() const {
  std::lock_guard<std::mutex> lk(mu_);
  if (mode_ == StreamDeliveryMode::kLatestFrame) {
    if (!latest_slot_.has_value()) {
      return std::nullopt;
    }
    const auto& lin = latest_slot_->lineage;
    return (lin.min_step > 0) ? lin.min_step : lin.max_step;
  }
  if (lossless_queue_.empty()) {
    return std::nullopt;
  }
  const auto& lin = lossless_queue_.front().lineage;
  return (lin.min_step > 0) ? lin.min_step : lin.max_step;
}

size_t InputStreamBuffer::size() const {
  std::lock_guard<std::mutex> lk(mu_);
  if (mode_ == StreamDeliveryMode::kLatestFrame) {
    return latest_slot_.has_value() ? 1 : 0;
  }
  return lossless_queue_.size();
}

std::vector<PayloadId> InputStreamBuffer::clear() {
  std::vector<PayloadId> ids;
  std::lock_guard<std::mutex> lk(mu_);
  if (latest_slot_.has_value()) {
    if (latest_slot_->payload_id != 0) {
      ids.push_back(latest_slot_->payload_id);
    }
    latest_slot_.reset();
  }
  for (const auto& pkt : lossless_queue_) {
    if (pkt.payload_id != 0) {
      ids.push_back(pkt.payload_id);
    }
  }
  lossless_queue_.clear();
  return ids;
}

OutputStreamTracker::OutputStreamTracker(
    StreamId stream_id, OutputBehavior behavior, int64_t deadline_ns)
    : stream_id_(stream_id), behavior_(behavior), deadline_ns_(deadline_ns) {}

std::optional<PayloadId> OutputStreamTracker::enqueue_generated(
    StreamPacket packet, int64_t now_ns) {
  std::lock_guard<std::mutex> lk(mu_);
  if (!enabled_) {
    return (packet.payload_id != 0) ? std::optional<PayloadId>(packet.payload_id) : std::nullopt;
  }
  int64_t start_ns = std::max(playout_frontier_ns_, now_ns);
  if (packet.target_playout_ns > start_ns) {
    start_ns = packet.target_playout_ns;
  }
  const int64_t dur_ns = std::max<int64_t>(0, packet.duration_ns);
  const int64_t end_ns = start_ns + dur_ns;
  packet.target_playout_ns = start_ns;
  playout_frontier_ns_ = end_ns;
  pending_delivery_.push_back(std::move(packet));
  return std::nullopt;
}

std::optional<StreamPacket> OutputStreamTracker::pop_for_delivery() {
  std::lock_guard<std::mutex> lk(mu_);
  if (pending_delivery_.empty()) {
    return std::nullopt;
  }
  StreamPacket pkt = std::move(pending_delivery_.front());
  pending_delivery_.pop_front();
  const int64_t start_ns = pkt.target_playout_ns;
  const int64_t end_ns = start_ns + std::max<int64_t>(0, pkt.duration_ns);
  inflight_history_.push_back(DispatchedRecord{
      .play_start_ns = start_ns,
      .play_end_ns = end_ns,
      .max_step = pkt.lineage.max_step,
  });
  return pkt;
}

int64_t OutputStreamTracker::playout_slack_ns(int64_t now_ns) const {
  std::lock_guard<std::mutex> lk(mu_);
  if (!enabled_) {
    return std::numeric_limits<int64_t>::max() / 2;
  }
  if (behavior_ == OutputBehavior::kDiscrete) {
    if (playout_frontier_ns_ == 0) {
      return 0;
    }
    return std::max<int64_t>(0, playout_frontier_ns_ - now_ns);
  }
  if (playout_frontier_ns_ == 0) {
    return -deadline_ns_;
  }
  return playout_frontier_ns_ - now_ns;
}

bool OutputStreamTracker::approaching_playout_deadline(
    int64_t now_ns, int64_t horizon_ns) const {
  std::lock_guard<std::mutex> lk(mu_);
  if (!enabled_ || behavior_ != OutputBehavior::kContinuous || playout_frontier_ns_ <= 0) {
    return false;
  }
  const int64_t slack_ns = playout_frontier_ns_ - now_ns;
  if (slack_ns > horizon_ns) {
    return false;
  }
  if (slack_ns >= 0) {
    return true;
  }
  const bool has_unacked = !pending_delivery_.empty() || !inflight_history_.empty();
  return has_unacked && (slack_ns >= -2 * std::max<int64_t>(deadline_ns_, horizon_ns));
}

CausalStepId OutputStreamTracker::acknowledge_playout(int64_t played_until_ns) {
  std::lock_guard<std::mutex> lk(mu_);
  if (played_until_ns > confirmed_playout_ns_) {
    confirmed_playout_ns_ = played_until_ns;
  }
  while (!inflight_history_.empty() && inflight_history_.front().play_end_ns <= confirmed_playout_ns_) {
    if (inflight_history_.front().max_step > confirmed_step_) {
      confirmed_step_ = inflight_history_.front().max_step;
    }
    inflight_history_.pop_front();
  }
  return confirmed_step_;
}

CausalStepId OutputStreamTracker::resolve_confirmed_step(int64_t interrupt_ns) const {
  std::lock_guard<std::mutex> lk(mu_);
  const int64_t eff_ns = std::max(interrupt_ns, confirmed_playout_ns_);
  CausalStepId resolved_step = confirmed_step_;
  for (const auto& rec : inflight_history_) {
    const bool experienced = (behavior_ == OutputBehavior::kContinuous)
                                 ? (rec.play_start_ns < eff_ns)
                                 : (rec.play_end_ns <= eff_ns);
    if (experienced && rec.max_step > resolved_step) {
      resolved_step = rec.max_step;
    }
  }
  return resolved_step;
}

OutputFlushResult OutputStreamTracker::barge_in_flush(int64_t interrupt_ns) {
  std::lock_guard<std::mutex> lk(mu_);
  OutputFlushResult res;
  if (interrupt_ns > confirmed_playout_ns_) {
    confirmed_playout_ns_ = interrupt_ns;
  }
  const int64_t eff_ns = confirmed_playout_ns_;

  CausalStepId resolved_step = confirmed_step_;
  bool had_active_continuous = false;

  for (const auto& rec : inflight_history_) {
    // A chunk contributes to experienced history if its playout started before eff_ns
    // for continuous streams (partial audio/motion heard) or completed by eff_ns for discrete events.
    const bool experienced = (behavior_ == OutputBehavior::kContinuous)
                                 ? (rec.play_start_ns < eff_ns)
                                 : (rec.play_end_ns <= eff_ns);
    if (experienced) {
      if (rec.max_step > resolved_step) {
        resolved_step = rec.max_step;
      }
      if (behavior_ == OutputBehavior::kContinuous && rec.play_end_ns > eff_ns) {
        had_active_continuous = true;
      }
    }
  }
  inflight_history_.clear();

  for (const auto& pkt : pending_delivery_) {
    if (pkt.payload_id != 0) {
      res.dropped_payloads.push_back(pkt.payload_id);
    }
  }
  pending_delivery_.clear();

  confirmed_step_ = resolved_step;
  playout_frontier_ns_ = eff_ns;
  res.confirmed_step = resolved_step;
  res.requires_damping = (behavior_ == OutputBehavior::kContinuous) && had_active_continuous;
  return res;
}

std::vector<PayloadId> OutputStreamTracker::clear() {
  std::vector<PayloadId> dropped;
  std::lock_guard<std::mutex> lk(mu_);
  for (const auto& pkt : pending_delivery_) {
    if (pkt.payload_id != 0) {
      dropped.push_back(pkt.payload_id);
    }
  }
  pending_delivery_.clear();
  inflight_history_.clear();
  playout_frontier_ns_ = 0;
  confirmed_playout_ns_ = 0;
  confirmed_step_ = 0;
  return dropped;
}

std::vector<PayloadId> OutputStreamTracker::reset_to_step(CausalStepId baseline_step) {
  std::vector<PayloadId> dropped;
  std::lock_guard<std::mutex> lk(mu_);
  for (const auto& pkt : pending_delivery_) {
    if (pkt.payload_id != 0) {
      dropped.push_back(pkt.payload_id);
    }
  }
  pending_delivery_.clear();
  inflight_history_.clear();
  playout_frontier_ns_ = 0;
  confirmed_playout_ns_ = 0;
  confirmed_step_ = std::max(confirmed_step_, baseline_step);
  return dropped;
}

CausalStepId OutputStreamTracker::confirmed_step() const {
  std::lock_guard<std::mutex> lk(mu_);
  return confirmed_step_;
}

size_t OutputStreamTracker::pending_delivery_count() const {
  std::lock_guard<std::mutex> lk(mu_);
  return pending_delivery_.size();
}

bool OutputStreamTracker::has_unacknowledged_output() const {
  std::lock_guard<std::mutex> lk(mu_);
  return !pending_delivery_.empty() || !inflight_history_.empty();
}

void OutputStreamTracker::advance_confirmed_step(CausalStepId step) {
  std::lock_guard<std::mutex> lk(mu_);
  if (step > confirmed_step_) {
    confirmed_step_ = step;
  }
}

bool OutputStreamTracker::enabled() const {
  std::lock_guard<std::mutex> lk(mu_);
  return enabled_;
}

std::vector<PayloadId> OutputStreamTracker::set_enabled(bool enabled) {
  std::vector<PayloadId> dropped;
  std::lock_guard<std::mutex> lk(mu_);
  enabled_ = enabled;
  if (!enabled_) {
    for (const auto& pkt : pending_delivery_) {
      if (pkt.payload_id != 0) {
        dropped.push_back(pkt.payload_id);
      }
    }
    pending_delivery_.clear();
    inflight_history_.clear();
    playout_frontier_ns_ = 0;
    confirmed_playout_ns_ = 0;
  }
  return dropped;
}

}  // namespace duplexrt
