#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#ifndef _WIN32
#include <unistd.h>
#endif

#include "core/scheduler.h"
#include "core/state_pool.h"
#include "core/streams.h"
#include "core/types.h"

#ifdef DUPLEXRT_WITH_CUDA
#include <torch/extension.h>
#include "cuda/cuda_ops.h"
#endif

namespace py = pybind11;
using namespace duplexrt;

namespace {

void pread_batch_into(
    const std::vector<int32_t>& fds,
    const std::vector<int64_t>& file_offsets,
    const std::vector<int64_t>& byte_lengths,
    py::buffer dst,
    const std::vector<int64_t>& dst_byte_offsets,
    int32_t num_threads) {
#ifdef _WIN32
  (void)fds;
  (void)file_offsets;
  (void)byte_lengths;
  (void)dst;
  (void)dst_byte_offsets;
  (void)num_threads;
  throw std::runtime_error("pread_batch is only supported on POSIX hosts");
#else
  const size_t n = fds.size();
  if (file_offsets.size() != n || byte_lengths.size() != n || dst_byte_offsets.size() != n) {
    throw std::invalid_argument("pread_batch vector size mismatch");
  }
  if (n == 0) {
    return;
  }

  py::buffer_info info = dst.request(/*writable=*/true);
  if (info.ndim != 1 || info.itemsize != 1 || info.strides[0] != 1) {
    throw std::invalid_argument("pread_batch dst must be a contiguous 1D uint8 buffer");
  }
  const int64_t total_dst_bytes = static_cast<int64_t>(info.size);
  auto* base_ptr = static_cast<uint8_t*>(info.ptr);

  for (size_t i = 0; i < n; ++i) {
    if (fds[i] < 0 || file_offsets[i] < 0 || byte_lengths[i] < 0 || dst_byte_offsets[i] < 0) {
      throw std::invalid_argument("pread_batch received negative fd, offset, or length");
    }
    if (byte_lengths[i] > total_dst_bytes - dst_byte_offsets[i]) {
      throw std::out_of_range("pread_batch slice exceeds destination buffer bounds");
    }
  }

  py::gil_scoped_release release;
  std::atomic<bool> failed{false};
  std::atomic<int> first_errno{0};
  std::atomic<bool> unexpected_eof{false};

  auto read_range = [&](size_t idx_lo, size_t idx_hi) {
    for (size_t i = idx_lo; i < idx_hi; ++i) {
      if (failed.load(std::memory_order_relaxed)) {
        return;
      }
      const int fd = fds[i];
      int64_t f_off = file_offsets[i];
      int64_t rem = byte_lengths[i];
      uint8_t* out_p = base_ptr + dst_byte_offsets[i];
      while (rem > 0) {
        const size_t chunk = static_cast<size_t>(std::min<int64_t>(rem, 1LL << 28));
        const ssize_t got = ::pread(fd, out_p, chunk, static_cast<off_t>(f_off));
        if (got < 0) {
          if (errno == EINTR) {
            continue;
          }
          int expected = 0;
          first_errno.compare_exchange_strong(expected, errno);
          failed.store(true, std::memory_order_relaxed);
          return;
        }
        if (got == 0) {
          unexpected_eof.store(true, std::memory_order_relaxed);
          failed.store(true, std::memory_order_relaxed);
          return;
        }
        out_p += got;
        f_off += got;
        rem -= got;
      }
    }
  };

  const size_t workers = std::min<size_t>(
      n, static_cast<size_t>(std::max<int32_t>(1, num_threads)));
  if (workers <= 1) {
    read_range(0, n);
  } else {
    std::vector<std::thread> pool;
    pool.reserve(workers);
    const size_t per_worker = (n + workers - 1) / workers;
    for (size_t w = 0; w < workers; ++w) {
      const size_t lo = w * per_worker;
      if (lo >= n) {
        break;
      }
      const size_t hi = std::min<size_t>(n, lo + per_worker);
      pool.emplace_back(read_range, lo, hi);
    }
    for (auto& th : pool) {
      th.join();
    }
  }

  if (failed.load()) {
    if (unexpected_eof.load()) {
      throw std::runtime_error("pread_batch encountered unexpected EOF reading safetensors shard");
    }
    const int err = first_errno.load();
    throw std::runtime_error(std::string("pread_batch failed: ") + std::strerror(err));
  }
#endif
}

}  // namespace

PYBIND11_MODULE(_C, m) {
  m.doc() = "DuplexRT C++20 Narrow-Waist Core & Optional CUDA Intrinsics";

  m.def("steady_now_ns", &steady_now_ns);
  m.def(
      "pread_batch",
      &pread_batch_into,
      py::arg("fds"),
      py::arg("file_offsets"),
      py::arg("byte_lengths"),
      py::arg("dst"),
      py::arg("dst_byte_offsets"),
      py::arg("num_threads") = 8);

#ifdef DUPLEXRT_WITH_CUDA
  m.attr("HAS_CUDA") = true;
#else
  m.attr("HAS_CUDA") = false;
#endif

  py::enum_<StreamDeliveryMode>(m, "StreamDeliveryMode")
      .value("LATEST_FRAME", StreamDeliveryMode::kLatestFrame)
      .value("LOSSLESS_EVENT", StreamDeliveryMode::kLosslessEvent)
      .export_values();

  py::enum_<OutputBehavior>(m, "OutputBehavior")
      .value("CONTINUOUS", OutputBehavior::kContinuous)
      .value("DISCRETE", OutputBehavior::kDiscrete)
      .export_values();

  py::class_<CausalLineageSpan>(m, "CausalLineageSpan")
      .def(py::init<>())
      .def_readwrite("min_step", &CausalLineageSpan::min_step)
      .def_readwrite("max_step", &CausalLineageSpan::max_step)
      .def_readwrite("t_obs_ns", &CausalLineageSpan::t_obs_ns)
      .def("merge", &CausalLineageSpan::merge);

  py::class_<StreamPacket>(m, "StreamPacket")
      .def(py::init<>())
      .def_readwrite("payload_id", &StreamPacket::payload_id)
      .def_readwrite("session_id", &StreamPacket::session_id)
      .def_readwrite("stream_id", &StreamPacket::stream_id)
      .def_readwrite("num_tokens", &StreamPacket::num_tokens)
      .def_readwrite("duration_ns", &StreamPacket::duration_ns)
      .def_readwrite("target_playout_ns", &StreamPacket::target_playout_ns)
      .def_readwrite("lineage", &StreamPacket::lineage)
      .def_readwrite("tile_keys", &StreamPacket::tile_keys)
      .def_readwrite("content_hashes", &StreamPacket::content_hashes)
      .def_readwrite("tile_ttl_ns", &StreamPacket::tile_ttl_ns);

  py::class_<TileUpsertPlan>(m, "TileUpsertPlan")
      .def_readonly("dirty_tile_indices", &TileUpsertPlan::dirty_tile_indices)
      .def_readonly("write_phys_slots", &TileUpsertPlan::write_phys_slots)
      .def_readonly("reanchored_phys_slots", &TileUpsertPlan::reanchored_phys_slots)
      .def_readonly("pad_phys_slots", &TileUpsertPlan::pad_phys_slots)
      .def_readonly("reused_tiles", &TileUpsertPlan::reused_tiles)
      .def_readonly("updated_tiles", &TileUpsertPlan::updated_tiles);

  py::class_<KVTobsRestoreOp>(m, "KVTobsRestoreOp")
      .def_readonly("arena_idx", &KVTobsRestoreOp::arena_idx)
      .def_readonly("phys_slots", &KVTobsRestoreOp::phys_slots)
      .def_readonly("t_obs_ns", &KVTobsRestoreOp::t_obs_ns);

  py::class_<CausalBatchPlan>(m, "CausalBatchPlan")
      .def_readonly("batch_bucket", &CausalBatchPlan::batch_bucket)
      .def_readonly("seq_bucket", &CausalBatchPlan::seq_bucket)
      .def_readonly("page_table_bucket", &CausalBatchPlan::page_table_bucket)
      .def_readonly("active_pages", &CausalBatchPlan::active_pages)
      .def_property_readonly("write_slots", [](py::object self) {
        auto& p = self.cast<CausalBatchPlan&>();
        return py::array_t<int32_t>(static_cast<py::ssize_t>(p.write_slots.size()),
                                    p.write_slots.data(), self);
      })
      .def_property_readonly("token_t_obs_ns", [](py::object self) {
        auto& p = self.cast<CausalBatchPlan&>();
        return py::array_t<int64_t>(static_cast<py::ssize_t>(p.token_t_obs_ns.size()),
                                    p.token_t_obs_ns.data(), self);
      })
      .def_property_readonly("page_table", [](py::object self) {
        auto& p = self.cast<CausalBatchPlan&>();
        return py::array_t<int32_t>(
            {static_cast<py::ssize_t>(p.batch_bucket),
             static_cast<py::ssize_t>(p.page_table_bucket)},
            p.page_table.data(),
            self);
      })
      .def_property_readonly("seq_lens", [](py::object self) {
        auto& p = self.cast<CausalBatchPlan&>();
        return py::array_t<int32_t>(static_cast<py::ssize_t>(p.seq_lens.size()),
                                    p.seq_lens.data(), self);
      })
      .def_property_readonly("q_valid_lens", [](py::object self) {
        auto& p = self.cast<CausalBatchPlan&>();
        return py::array_t<int32_t>(static_cast<py::ssize_t>(p.q_valid_lens.size()),
                                    p.q_valid_lens.data(), self);
      })
      .def_property_readonly("t_now_ns", [](py::object self) {
        auto& p = self.cast<CausalBatchPlan&>();
        return py::array_t<int64_t>(static_cast<py::ssize_t>(p.t_now_ns.size()),
                                    p.t_now_ns.data(), self);
      });

  using GilRelease = py::call_guard<py::gil_scoped_release>;

  py::class_<PagedKVArena, std::shared_ptr<PagedKVArena>>(m, "PagedKVArena")
      .def(py::init<int32_t, int32_t>(), py::arg("max_pages"), py::arg("page_size"))
      .def("register_session", &PagedKVArena::register_session, GilRelease())
      .def("unregister_session", &PagedKVArena::unregister_session, GilRelease())
      .def("has_session", &PagedKVArena::has_session, GilRelease())
      .def("prepare_causal_batch", &PagedKVArena::prepare_causal_batch, GilRelease())
      .def("allocate_causal_slots", &PagedKVArena::allocate_causal_slots, GilRelease())
      .def(
          "fill_causal_batch",
          [](PagedKVArena& self,
             const std::vector<SessionId>& session_ids,
             const std::vector<CausalStepId>& step_ids,
             const std::vector<int64_t>& obs_timestamps_ns,
             const std::vector<int32_t>& valid_lens,
             int64_t now_ns,
             int32_t batch_bucket,
             int32_t seq_bucket,
             py::array_t<int32_t, py::array::c_style> write_slots,
             py::array_t<int64_t, py::array::c_style> token_t_obs_ns,
             py::array_t<int32_t, py::array::c_style> page_table,
             py::array_t<int32_t, py::array::c_style> seq_lens,
             py::array_t<int32_t, py::array::c_style> q_valid_lens,
             py::array_t<int64_t, py::array::c_style> t_now_ns) {
            const int64_t q_slots = static_cast<int64_t>(batch_bucket) * seq_bucket;
            if (write_slots.size() < q_slots || token_t_obs_ns.size() < q_slots ||
                seq_lens.size() < batch_bucket || q_valid_lens.size() < batch_bucket ||
                t_now_ns.size() < batch_bucket || page_table.ndim() != 2 ||
                page_table.shape(0) != batch_bucket || page_table.shape(1) <= 0) {
              throw std::invalid_argument("fill_causal_batch output buffer shape mismatch");
            }
            const int32_t pt_cap = static_cast<int32_t>(page_table.shape(1));
            int32_t* ws_p = write_slots.mutable_data();
            int64_t* tobs_p = token_t_obs_ns.mutable_data();
            int32_t* pt_p = page_table.mutable_data();
            int32_t* sl_p = seq_lens.mutable_data();
            int32_t* qv_p = q_valid_lens.mutable_data();
            int64_t* tn_p = t_now_ns.mutable_data();
            py::gil_scoped_release release;
            return self.fill_causal_batch(
                session_ids,
                step_ids,
                obs_timestamps_ns,
                valid_lens,
                now_ns,
                batch_bucket,
                seq_bucket,
                pt_cap,
                ws_p,
                tobs_p,
                pt_p,
                sl_p,
                qv_p,
                tn_p);
          })
      .def(
          "upsert_tiles",
          &PagedKVArena::upsert_tiles,
          py::arg("session_id"),
          py::arg("tile_keys"),
          py::arg("content_hashes"),
          py::arg("tokens_per_tile"),
          py::arg("step_id"),
          py::arg("t_obs_ns"),
          py::arg("ttl_ns") = 0,
          py::arg("defer_publish") = false,
          py::arg("anchor_at_causal_end") = false,
          GilRelease())
      .def("publish_staged_tiles", &PagedKVArena::publish_staged_tiles, GilRelease())
      .def("set_tiles_visible", &PagedKVArena::set_tiles_visible, GilRelease())
      .def("deactivate_tiles", &PagedKVArena::deactivate_tiles, GilRelease())
      .def("evict_expired_tiles", &PagedKVArena::evict_expired_tiles, GilRelease())
      .def("commit_up_to", &PagedKVArena::commit_up_to, GilRelease())
      .def("rewind_to_step", &PagedKVArena::rewind_to_step, GilRelease())
      .def(
          "reset_causal_tail",
          &PagedKVArena::reset_causal_tail,
          py::arg("session_id"),
          py::arg("baseline_step") = 0,
          GilRelease())
      .def("session_seq_len", &PagedKVArena::session_seq_len, GilRelease())
      .def("session_active_pages", &PagedKVArena::session_active_pages, GilRelease())
      .def("free_page_count", &PagedKVArena::free_page_count, GilRelease())
      .def("used_page_count", &PagedKVArena::used_page_count, GilRelease())
      .def("high_water_pages", &PagedKVArena::high_water_pages, GilRelease())
      .def("max_pages", &PagedKVArena::max_pages)
      .def("page_size", &PagedKVArena::page_size);

  py::class_<SlotCopyOp>(m, "SlotCopyOp")
      .def_readonly("src_slot", &SlotCopyOp::src_slot)
      .def_readonly("dst_slot", &SlotCopyOp::dst_slot);

  py::class_<RecurrentSnapshotArena, std::shared_ptr<RecurrentSnapshotArena>>(
      m, "RecurrentSnapshotArena")
      .def(
          py::init<int32_t, int32_t>(),
          py::arg("max_slots"),
          py::arg("ring_capacity_per_session") = 16)
      .def("register_session", &RecurrentSnapshotArena::register_session, GilRelease())
      .def("unregister_session", &RecurrentSnapshotArena::unregister_session, GilRelease())
      .def("has_session", &RecurrentSnapshotArena::has_session, GilRelease())
      .def("active_slot", &RecurrentSnapshotArena::active_slot, GilRelease())
      .def("active_slots_batch", &RecurrentSnapshotArena::active_slots_batch, GilRelease())
      .def("capture_snapshot", &RecurrentSnapshotArena::capture_snapshot, GilRelease())
      .def("capture_snapshots_batch", &RecurrentSnapshotArena::capture_snapshots_batch, GilRelease())
      .def("commit_up_to", &RecurrentSnapshotArena::commit_up_to, GilRelease())
      .def("rewind_to_step", &RecurrentSnapshotArena::rewind_to_step, GilRelease())
      .def("reset_to_active", &RecurrentSnapshotArena::reset_to_active, GilRelease())
      .def("free_slot_count", &RecurrentSnapshotArena::free_slot_count, GilRelease())
      .def("max_slots", &RecurrentSnapshotArena::max_slots);

  py::class_<StreamSpec>(m, "StreamSpec")
      .def(py::init<>())
      .def_readwrite("stream_id", &StreamSpec::stream_id)
      .def_readwrite("name", &StreamSpec::name)
      .def_readwrite("is_input", &StreamSpec::is_input)
      .def_readwrite("delivery_mode", &StreamSpec::delivery_mode)
      .def_readwrite("output_behavior", &StreamSpec::output_behavior)
      .def_readwrite("deadline_ns", &StreamSpec::deadline_ns)
      .def_readwrite("max_queue_depth", &StreamSpec::max_queue_depth);

  py::class_<StageSpec>(m, "StageSpec")
      .def(py::init<>())
      .def_readwrite("stage_id", &StageSpec::stage_id)
      .def_readwrite("name", &StageSpec::name)
      .def_readwrite("external_inputs", &StageSpec::external_inputs)
      .def_readwrite("internal_inputs", &StageSpec::internal_inputs)
      .def_readwrite("internal_outputs", &StageSpec::internal_outputs)
      .def_readwrite("external_outputs", &StageSpec::external_outputs)
      .def_readwrite("num_slices", &StageSpec::num_slices)
      .def_readwrite("urgent_output_stage", &StageSpec::urgent_output_stage)
      .def_readwrite("preemption_slack_ns", &StageSpec::preemption_slack_ns)
      .def_readwrite("batch_buckets", &StageSpec::batch_buckets)
      .def_readwrite("token_buckets", &StageSpec::token_buckets);

  py::class_<ScheduledBatchItem>(m, "ScheduledBatchItem")
      .def_readonly("session_id", &ScheduledBatchItem::session_id)
      .def_readonly("lineage", &ScheduledBatchItem::lineage)
      .def_readonly("total_input_tokens", &ScheduledBatchItem::total_input_tokens)
      .def_readonly("playout_slack_ns", &ScheduledBatchItem::playout_slack_ns)
      .def_readonly("packets", &ScheduledBatchItem::packets);

  py::class_<ScheduledTask>(m, "ScheduledTask")
      .def_readonly("task_id", &ScheduledTask::task_id)
      .def_readonly("stage_id", &ScheduledTask::stage_id)
      .def_readonly("slice_idx", &ScheduledTask::slice_idx)
      .def_readonly("num_slices", &ScheduledTask::num_slices)
      .def_readonly("batch_bucket", &ScheduledTask::batch_bucket)
      .def_readonly("token_bucket", &ScheduledTask::token_bucket)
      .def_readonly("preempted_inflight_slice", &ScheduledTask::preempted_inflight_slice)
      .def_readonly("items", &ScheduledTask::items)
      .def("is_final_slice", &ScheduledTask::is_final_slice)
      .def("session_ids", &ScheduledTask::session_ids);

  py::class_<BargeInRollbackPlan>(m, "BargeInRollbackPlan")
      .def_readonly("session_id", &BargeInRollbackPlan::session_id)
      .def_readonly("confirmed_step", &BargeInRollbackPlan::confirmed_step)
      .def_readonly("rollback_duration_ns", &BargeInRollbackPlan::rollback_duration_ns)
      .def_readonly("dropped_payloads", &BargeInRollbackPlan::dropped_payloads)
      .def_readonly("damped_output_streams", &BargeInRollbackPlan::damped_output_streams)
      .def_readonly("recurrent_restore_ops", &BargeInRollbackPlan::recurrent_restore_ops)
      .def_readonly("kv_tobs_restore_ops", &BargeInRollbackPlan::kv_tobs_restore_ops);

  py::class_<CausalTailResetPlan>(m, "CausalTailResetPlan")
      .def_readonly("session_id", &CausalTailResetPlan::session_id)
      .def_readonly("baseline_step", &CausalTailResetPlan::baseline_step)
      .def_readonly("rewound_kv_tokens", &CausalTailResetPlan::rewound_kv_tokens)
      .def_readonly("dropped_payloads", &CausalTailResetPlan::dropped_payloads)
      .def_readonly("recurrent_snapshot_ops", &CausalTailResetPlan::recurrent_snapshot_ops);

  py::class_<SchedulerTelemetry>(m, "SchedulerTelemetry")
      .def_readonly("tasks_scheduled", &SchedulerTelemetry::tasks_scheduled)
      .def_readonly("slices_executed", &SchedulerTelemetry::slices_executed)
      .def_readonly("slice_preemptions", &SchedulerTelemetry::slice_preemptions)
      .def_readonly("barge_in_rollbacks", &SchedulerTelemetry::barge_in_rollbacks)
      .def_readonly("last_rollback_ns", &SchedulerTelemetry::last_rollback_ns)
      .def_readonly("max_rollback_ns", &SchedulerTelemetry::max_rollback_ns);

  py::class_<StreamTransport, std::shared_ptr<StreamTransport>>(m, "StreamTransport")
      .def("send", &StreamTransport::send, GilRelease());
  py::class_<LocalMemoryTransport, StreamTransport, std::shared_ptr<LocalMemoryTransport>>(
      m, "LocalMemoryTransport")
      .def(py::init<>());

  py::class_<TimelineScheduler>(m, "TimelineScheduler")
      .def(py::init<std::shared_ptr<StreamTransport>>(), py::arg("transport") = nullptr)
      .def("register_stream_spec", &TimelineScheduler::register_stream_spec, GilRelease())
      .def("register_stage_spec", &TimelineScheduler::register_stage_spec, GilRelease())
      .def("attach_kv_arena", &TimelineScheduler::attach_kv_arena, GilRelease())
      .def("attach_recurrent_arena", &TimelineScheduler::attach_recurrent_arena, GilRelease())
      .def("open_session", &TimelineScheduler::open_session, GilRelease())
      .def("close_session", &TimelineScheduler::close_session, GilRelease())
      .def("has_session", &TimelineScheduler::has_session, GilRelease())
      .def(
          "push_external_input",
          &TimelineScheduler::push_external_input,
          py::arg("session_id"),
          py::arg("stream_id"),
          py::arg("payload_id"),
          py::arg("num_tokens"),
          py::arg("t_obs_ns"),
          py::arg("tile_keys") = std::vector<uint64_t>{},
          py::arg("content_hashes") = std::vector<uint64_t>{},
          py::arg("tile_ttl_ns") = 0,
          GilRelease())
      .def("schedule_next", &TimelineScheduler::schedule_next, GilRelease())
      .def("complete_task_slice", &TimelineScheduler::complete_task_slice, GilRelease())
      .def("pop_external_output", &TimelineScheduler::pop_external_output, GilRelease())
      .def("session_min_output_slack_ns", &TimelineScheduler::session_min_output_slack_ns, GilRelease())
      .def("requires_slice_sync", &TimelineScheduler::requires_slice_sync, GilRelease())
      .def("can_coalesce_slices", &TimelineScheduler::can_coalesce_slices, GilRelease())
      .def("set_output_enabled", &TimelineScheduler::set_output_enabled, GilRelease())
      .def("is_output_enabled", &TimelineScheduler::is_output_enabled, GilRelease())
      .def("acknowledge_output_playout", &TimelineScheduler::acknowledge_output_playout, GilRelease())
      .def("barge_in", &TimelineScheduler::barge_in, GilRelease())
      .def("reset_session_causal_tail", &TimelineScheduler::reset_session_causal_tail, GilRelease())
      .def("input_coalesced_drops", &TimelineScheduler::input_coalesced_drops, GilRelease())
      .def("input_has_ready", &TimelineScheduler::input_has_ready, GilRelease())
      .def("session_committed_step", &TimelineScheduler::session_committed_step, GilRelease())
      .def("session_latest_step", &TimelineScheduler::session_latest_step, GilRelease())
      .def("telemetry", &TimelineScheduler::telemetry, GilRelease())
      .def("reset_telemetry", &TimelineScheduler::reset_telemetry, GilRelease())
      .def("transport", &TimelineScheduler::transport);

#ifdef DUPLEXRT_WITH_CUDA
  auto cu = m.def_submodule("cuda", "DuplexRT CUDA Stateful & Sparse Intrinsics");
  cu.def("write_paged_kv", &duplexrt::cuda::write_paged_kv);
  cu.def("paged_temporal_attention", &duplexrt::cuda::paged_temporal_attention);
  cu.def(
      "recurrent_chunk_scan",
      &duplexrt::cuda::recurrent_chunk_scan,
      py::arg("q"),
      py::arg("k"),
      py::arg("v"),
      py::arg("decay"),
      py::arg("beta"),
      py::arg("state_pool"),
      py::arg("slot_ids"),
      py::arg("valid_lens"),
      py::arg("l2norm_q") = false);
  cu.def("streaming_causal_conv1d", &duplexrt::cuda::streaming_causal_conv1d);
  cu.def("copy_or_zero_slots", &duplexrt::cuda::copy_or_zero_slots);
  cu.def("int4_groupwise_gemm", &duplexrt::cuda::int4_groupwise_gemm);
  cu.def("int8_groupwise_gemm", &duplexrt::cuda::int8_groupwise_gemm);
  cu.def("fp8_gemv", &duplexrt::cuda::fp8_gemv);
  cu.def("quantize_fp8_rowwise", &duplexrt::cuda::quantize_fp8_rowwise);
  cu.def("fp8_rowwise_epilogue", &duplexrt::cuda::fp8_rowwise_epilogue);
  cu.def("moe_int4_grouped_gemm", &duplexrt::cuda::moe_int4_grouped_gemm);
  cu.def("moe_fp8_grouped_gemm", &duplexrt::cuda::moe_fp8_grouped_gemm);
  cu.def("moe_int8_grouped_gemm", &duplexrt::cuda::moe_int8_grouped_gemm);
  cu.def("moe_bf16_grouped_gemm", &duplexrt::cuda::moe_bf16_grouped_gemm);
  cu.def("device_gumbel_sample", &duplexrt::cuda::device_gumbel_sample);
  cu.def("device_gumbel_sample_vec", &duplexrt::cuda::device_gumbel_sample_vec);
#endif
}
