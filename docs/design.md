# DuplexRT Design Document

Serving full-duplex omni models on turn-based LLM engines hits three bottlenecks:

1. **Encoder-decode contention**: Unscheduled video encoding bursts monopolize GPU bandwidth, stalling concurrent speech/action decode by tens of milliseconds.
2. **Unbounded video KV growth**: Appending live frames linearly exhausts 24 GB VRAM in ~1–3 minutes.
3. **Generation-to-playout skew**: Backbones run ahead of real-time playout; on barge-in, stateless engines cannot rewind KV and codec/recurrent state to what actually played.

**DuplexRT** is a model-agnostic C++20 runtime between declarative omni model graphs and hardware backends (CUDA, Metal). Models register streams, state handles, and stateless stages once; the runtime handles deadline scheduling, <= 2 ms slice preemption, temporal state paging, and playout-synced rollback.

<p align="center">
  <img src="./architecture.svg" width="100%" alt="DuplexRT Architecture">
</p>

---

## 1. Live Input Streams

Input streams use two delivery modes:

- **Latest-Frame Streams** (*video, screen, sensors*): New frames overwrite unconsumed frames in O(1), preventing backlog under compute bursts.
- **Lossless Event Streams** (*audio, text, commands*): Ordered ring buffer with zero drops.

Device capture and network transports (WebRTC, OS screen capture, hardware buses) stay outside the engine as thin adapters pushing timestamped tensors.

---

## 2. C++ Timeline Scheduler & <= 2 ms Preemption

A GIL-free C++ control loop schedules active sessions along a monotonic clock:

- **Stream Multiplexer**: Aligns multi-rate inputs into micro-ticks and tags packets with causal lineage to their producing step.
- **Deadline Micro-Batcher**: Batches ready stages into static shape buckets, ordered by remaining output playout slack.
- **<= 2 ms Slice Preemption**: Slices encoders and prefills into <= 2 ms GPU steps. Urgent decode deadlines preempt prefill at the next slice boundary; slices coalesce when no deadline is active.

---

## 3. Temporal State Pool & Hardware Backends

### Unified Temporal State Pool
Model state maps to two pool primitives:

- **Paged KV Cache** (*attention*): Causal append for text/audio plus **in-place spatial-tile overwrite** for video (skipping unchanged tiles). Spatial RoPE applies on write; relative physical time rotates in SRAM during attention.
- **Recurrent State Snapshots** (*linear attention, SSMs, causal convolutions*): Fixed-size state slots with a ring buffer over unacknowledged output chunks, rewinding alongside paged KV in one device copy.

### Stateless Stages & Hardware Backend Interface
With state referenced through pool handles, every model stage reduces to a stateless tensor graph. Each hardware backend implements:
- **Stateless tensor operations** (projections, gating, RoPE math, residuals) compiled into static CUDA and Metal graphs.
- **Fused stateful and sparse kernels**: paged temporal attention, recurrent chunk scan, streaming causal 1D convolution, sparse MoE grouped GEMM, quantized linear projections, and in-graph decode/flow loops with device sampling.

### Hardware Backends
- **NVIDIA GPUs (CUDA)**: CUDA Graphs for single-token decode, exact-length fused 3D M-RoPE prefill, per-channel FP8 / INT4 Tensor Core kernels, and adaptive Split-KV attention.
- **Apple Silicon (Metal / MLX C++)**: Zero-copy unified memory buffers, MXFP4 4-bit MoE + INT8 dense compression, and <= 2 ms Metal command buffers.
- **Google TPUs (XLA PJRT / Pallas, *Roadmap*)**: Static StableHLO stage executables paired with Pallas paged temporal attention.

---

## 4. Output Streams & Barge-In Rollback

- **Continuous Streams** (*speech waveforms, motion trajectories*): Buffer short ahead-of-time horizons to absorb scheduling jitter.
- **Discrete Events** (*text tokens, tool calls, UI actions*): Emit immediately and drop queued unplayed events on interruption.

**Playout Ack & Rollback**: Clients acknowledge played chunks; ahead-of-playout state stays speculative. On barge-in, DuplexRT flushes unplayed buffers and follows causal lineage to atomically rewind Paged KV cursors and Recurrent State Snapshots to the last acknowledged step.

---

## 5. Mapping Omni Architectures Onto DuplexRT

| Omni Model Family | Representation in DuplexRT |
| :--- | :--- |
| **Coupled Dual-Autoregressive**<br>*(Qwen3-Omni, Qwen2.5-Omni)* | Thinker streams into Talker + Code2Wav vocoder; causal lineage aligns Thinker KV, Talker KV, and vocoder state on rollback. |
| **Synchronous Multi-Codebook**<br>*(Moshi, PersonaPlex)* | Fixed-rate backbone over Paged KV, streaming codec convolutions in Recurrent State Snapshots, and multi-codebook depth decoding in an in-graph loop. |
| **High-Rate Video & Tool Streaming**<br>*(Ming-flash-omni-2.0, Qwen2.5-VL)* | Spatial-tile KV overwrite skips unchanged video tiles while tool turns append causally to Paged KV. |
| **Hybrid Linear + Full Attention**<br>*(Qwen3.5, Holo4)* | GatedDeltaNet and causal convolution layers bind to Recurrent State Snapshots while 3D M-RoPE attention layers bind to Paged KV. |

### Non-Goals
- Multi-process ASR -> LLM -> TTS microservice orchestration or text-to-video diffusion pipelines.
- Built-in OS capture drivers, media containers, or application UI protocols.
