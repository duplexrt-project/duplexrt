# DuplexRT Benchmarks

Single-device (Batch = 1) streaming benchmarks across **video KV growth**, **concurrent output jitter** (|dt - period|), **update latency**, and **playout-synced rollback**.

---

## 1. Pretrained Checkpoints on Single <= 24 GB CUDA GPUs & Apple Silicon

Measured on Hugging Face safetensors checkpoints (Batch = 1, **0.00 MB/min visual KV growth** across all configurations):

### 1.1 Single 22.0 GiB NVIDIA L4 (CUDA 13, SM89, 300 GB/s)

| Pretrained Checkpoint | Precision | Active VRAM | Delta + Tool TTFT (P50) | Warm Full TTFT (P50) | Decode Speed (P50) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| [Qwen/Qwen3-Omni-30B-A3B-Instruct](https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct)<br>*(66 GB · 27L ViT + 32L Audio + 48L 128-exp Thinker + 20L MoE Talker + Code2Wav)* | INT4 *(4-bit MoE + FP8 dense)* | **18.83 GB** | **341.6 ms** | **542.6 ms** | **41.9 tok/s** |
| [Qwen/Qwen2.5-Omni-3B](https://huggingface.co/Qwen/Qwen2.5-Omni-3B)<br>*(11.2 GB · 32L ViT + 32L Audio + 36L Thinker)* | INT4 | **4.84 GB** | **230.8 ms** | **606.2 ms** | **77.9 tok/s** |
| | FP8 | **5.89 GB** | **214.2 ms** | **454.3 ms** | **58.9 tok/s** |
| | BF16 | **9.16 GB** | **214.9 ms** | **456.8 ms** | **34.4 tok/s** |

<sub>L4: 22.0 GiB VRAM, 300 GB/s bandwidth (vs. RTX 4090: 24 GB, 1,008 GB/s); 50 Hz output jitter on L4 (FP8): 2.39 ms P99, 0.00 ms underruns.</sub>

### 1.2 Apple M5 Max (Metal, Unified Memory, Zero PyTorch)

| Pretrained Checkpoint | Precision | Cold Load | Active Memory | Delta + Tool TTFT (P50) | Warm Full TTFT (P50) | Decode Speed (P50) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| [Qwen/Qwen3-Omni-30B-A3B-Instruct](https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct) *(66 GB)* | MXFP4 | **~8.8 s** | **21.12 GB** | **195.2 ms** | **353.7 ms** | **74.7 tok/s** *(73.8 w/ 24 kHz speech)* |
| | BF16 | **~7.5 s** | **66.37 GB** | **278.6 ms** | **429.3 ms** | **50.3 tok/s** *(51.9 w/ 24 kHz speech)* |
| [Qwen/Qwen2.5-Omni-3B](https://huggingface.co/Qwen/Qwen2.5-Omni-3B) *(11.2 GB)* | MXFP4 | **1.05 s** | **4.81 GB** | **119.7 ms** | **309.7 ms** | **117.5 tok/s** |
| | BF16 | **1.10 s** | **8.98 GB** | **134.9 ms** | **310.9 ms** | **63.9 tok/s** |
| [Qwen/Qwen2.5-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) *(16.5 GB)* | MXFP4 | **2.17 s** | **5.84 GB** | — | **294.6 ms** *(360p)* | **50.8 tok/s** |

Mid-sentence interruption on Apple M5 Max (MXFP4):
- **Qwen3-Omni-30B-A3B**: **2.83 us** Thinker + Talker rollback -> **46.4 ms** first text token / **265.2 ms** first 24 kHz speech audio.
- **Qwen2.5-Omni-3B**: **2.7 us** rollback -> **19.7 ms** first new output.

---

## 2. Same-GPU Comparison vs. vLLM-Omni, SGLang, and HF Transformers (RTX PRO 6000 96 GB)

720p @ 5 FPS live video + 40 ms output cadence (vLLM / HF: Qwen/Qwen2.5-Omni-3B; SGLang 1.0.0: Qwen/Qwen2.5-VL-3B-Instruct; DuplexRT: dimension-matched 32L ViT + 36L Thinker + 24L Talker graph):

| Category | Metric | DuplexRT (BF16) | DuplexRT (FP8) | DuplexRT (INT4) | vLLM-Omni (BF16) | SGLang (BF16) | HF SDPA (BF16) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Video Memory** | Visual KV Growth *(720p @ 5 FPS)* | **0.00 MB/min** | **0.00 MB/min** | **0.00 MB/min** | +12,635.2 MB/min | +12,635.2 MB/min | +12,672.0 MB/min |
| | 24 GB Single-GPU Runtime | **Unlimited video** *(~4.0 hr w/ audio)* | **Unlimited video** *(~5.1 hr w/ audio)* | **Unlimited video** *(~5.1 hr w/ audio)* | OOM in ~1.2 min | OOM in ~1.2 min | OOM in 1.03 min |
| | Device VRAM | **9.05 GB** | **6.01 GB** | **4.95 GB** | 75.28 GB | 76.55 GB | 12.49 GB *(at 10 frames)* |
| | Multi-Frame Turn Latency *(2 -> 8 frames)* | **64.89 ms (flat)** | **71.15 ms (flat)** | **95.69 ms (flat)** | 127.8 -> 158.4 ms | 123.6 -> 369.4 ms | 131.0 -> 155.8 ms |
| **2. Output Jitter** | Output Jitter P99 *(under live 720p)* | **1.43 ms** | **2.10 ms** | **1.80 ms** | 66.81 ms | 37.26 ms | 124.36 ms |
| | Max Output Interval *(40 ms target)* | **41.46 ms** | **42.11 ms** | **41.82 ms** | 92.08 ms | 42.95 ms | 165.01 ms |
| | Max Playout Underrun *(> 40 ms)* | **0.00 ms** | **0.00 ms** | **0.00 ms** | 52.08 ms | 2.95 ms | 81.68 ms |
| **3. Update Latency** | Cold-Turn 720p First Output | **75.41 ms** | **82.76 ms** | **107.77 ms** | 123.50 ms | 84.33 ms | 110.77 ms |
| | 3-Frame Uncached Video Burst -> Output | **64.89 ms** | **71.15 ms** | **95.69 ms** | 436.03 ms | 471.21 ms | 502.52 ms |
| | Live Audio Command -> Output | **21.12 ms** | **19.97 ms** | **17.47 ms** | Turn re-prefill | Unsupported on VL | Turn re-prefill |
| **4. Interruption** | State Rollback / In-Flight Slice Abort | **86.4 us / 1.12 ms** | **87.8 us / 1.12 ms** | **87.8 us / 1.12 ms** | Abort *(no state rewind)* | Abort *(no state rewind)* | Abort *(no state rewind)* |
| | Interrupt -> First New Output | **22.13 ms** | **20.99 ms** | **18.49 ms** | 142.73 ms | 196.84 ms | 435.92 ms |

### Capability Comparison

| Capability | DuplexRT | vLLM-Omni | SGLang | HF SDPA |
| :--- | :---: | :---: | :---: | :---: |
| **Hardware Support** | **NVIDIA CUDA + Apple Metal** | CUDA / ROCm only | CUDA / ROCm only | CUDA / MPS / CPU |
| **In-Place Spatial-Tile Video KV (0 MB/min)** | **Supported** | Linear append | Prefix invalidated on change | Linear append |
| **<= 2 ms Intra-GPU Encoder Slice Preemption** | **Supported** | Multi-process IPC | Multi-process queues | Monolithic forward |
| **Hybrid Recurrent Snapshots (GatedDeltaNet/SSM/Conv)** | **Ring-buffered rollback** | No playout rollback | No playout rollback | Unsupported |
| **Playout-Synced Barge-In Rollback** | **< 110 us exact rewind** | Abort + history re-prefill | Abort + prefix re-encode | Abort + full re-prefill |
| **In-Graph Multi-Step Flow-Matching Action Heads** | **Supported** | Unsupported | Unsupported | Unsupported |

---

## 3. Synthetic Hybrid Stress Test (1080p @ 10 FPS + 50 Hz Output)

~1.2B Sparse-MoE hybrid (GatedDeltaNet + Paged Attention + Flow-Matching Head + Multi-Codebook Vocoder; 2,048 tokens/frame) vs. a BF16 linear-append baseline:

### 3.1 Apple M5 Max (Metal)

| Category | Metric | BF16 Linear-Append Baseline | DuplexRT (MXFP4) |
| :--- | :--- | :---: | :---: |
| **1. Video Memory** | Resident Memory *(at 6 s)* | 1.704 GB | **0.203 GB** *(8.39x lower)* |
| | Visual KV Growth Rate | +7,227.2 MB/min | **0.00 MB/min** *(+17.2 w/ voice)* |
| | 24 GB Runtime Horizon | OOM in 3.26 min | **Unlimited** |
| | Max 30-min Real-Time Spec *(24 GB)* | None *(720p@5 needs 68 GB)* | **4K @ 30 FPS** |
| **2. Output Jitter** | Inter-Packet Interval P99 / Max | 38.75 / 39.98 ms | **25.89 / 27.31 ms** |
| | Output Jitter P99 (\|dt - 20 ms\|) | 18.75 ms | **5.89 ms** *(3.18x lower)* |
| | Playout Underrun Max / Total | 2.06 / 5.00 ms | **0.00 / 0.00 ms** |
| | 20 ms Control-Cycle Miss Rate | 18.6% | **1.7%** *(54 preemptions)* |
| **3. Update Latency** *(after 80 frames)* | Cold-Turn First Output | 46.49 ms | **11.82 ms** *(3.93x faster)* |
| | Live Video Delta -> Action (P50 / P99) | 159.56 / 165.41 ms | **10.57 / 11.91 ms** *(15.1x faster)* |
| | Live Voice Command -> Action (P50 / P99) | 271.44 / 276.02 ms | **9.28 / 10.13 ms** *(29.3x faster)* |
| **4. Interruption** *(24 played + 4 unplayed)* | Atomic KV + Recurrent State Rollback | N/A *(no snapshots)* | **40.4 us** *(P99 82.7 us)* |
| | In-Flight Slice Abort + Rollback (P50) | 12.13 ms | **1.52 ms** *(7.98x faster)* |
| | Interrupt -> First New Output (P50 / P99) | 14.19 / 15.10 ms | **3.39 / 4.13 ms** *(4.19x faster)* |
| | Post-Rollback Output Drift | 0.0 *(via full re-prefill)* | **0.0** *(single snapshot copy)* |

### 3.2 NVIDIA RTX PRO 6000 Blackwell (CUDA)

| Category | Metric | BF16 Linear-Append Baseline | DuplexRT (INT4) | DuplexRT (FP8) |
| :--- | :--- | :---: | :---: | :---: |
| **1. Video Memory** | Resident Memory *(at 6 s)* | 1.460 GB | **0.229 GB** *(6.38x lower)* | **0.383 GB** *(3.81x lower)* |
| | Visual KV Growth Rate | +7,225.3 MB/min | **0.00 MB/min** *(+16.6 w/ voice)* | **0.00 MB/min** *(+16.6 w/ voice)* |
| | 24 GB Runtime Horizon | OOM in 3.29 min | **Unlimited** | **Unlimited** |
| | Max 30-min Real-Time Spec *(24 GB)* | None *(4K@30 needs 2.5 TB)* | **4K @ 30 FPS** *(0.315 GB @ 30 min)* | **4K @ 30 FPS** *(0.469 GB @ 30 min)* |
| **2. Output Jitter** | Inter-Packet Interval P99 / Max | 24.93 / 25.02 ms | **21.20 / 21.20 ms** | **20.26 / 20.26 ms** |
| | Output Jitter P99 | 6.88 ms | **4.45 ms** | **4.07 ms** |
| | Playout Underrun Max / Total | 0.00 / 0.00 ms | **0.00 / 0.00 ms** | **0.00 / 0.00 ms** |
| | 20 ms Control-Cycle Miss Rate | 1.7% | **0.0%** *(11 preemptions)* | **0.0%** *(11 preemptions)* |
| **3. Update Latency** *(after 80 frames)* | Cold-Turn First Output | 4.36 ms | **5.26 ms** | **5.52 ms** |
| | Live Video Delta -> Action (P50 / P99) | 127.71 / 128.75 ms | **5.32 / 5.72 ms** *(24.0x faster)* | **5.88 / 6.52 ms** *(21.7x faster)* |
| | Live Voice Command -> Action (P50 / P99) | 235.58 / 667.37 ms | **4.27 / 12.11 ms** *(55.2x faster)* | **4.77 / 13.73 ms** *(49.5x faster)* |
| **4. Interruption** *(24 played + 4 unplayed)* | Atomic KV + Recurrent State Rollback | N/A | **109.5 us** | **109.6 us** |
| | In-Flight Slice Abort + Rollback (P50 / P99) | 6.66 / 56.48 ms | **0.72 / 0.76 ms** *(9.25x faster)* | **0.75 / 0.77 ms** *(8.88x faster)* |
| | Interrupt -> First New Output (P50 / P99) | 8.20 / 58.12 ms | **1.82 / 1.87 ms** *(4.51x faster)* | **2.15 / 2.19 ms** *(3.81x faster)* |
| | Post-Rollback Output Drift | 0.0 | **0.0** | **0.0** |

---

## 4. Reproduction Commands

```bash
# 1. GPU kernel & rollback verification (~1 s, zero model download)
duplexrt verify

# 2. Streaming benchmark suite (--suite {all,memory,jitter,latency,rollback})
duplexrt bench --backend auto --quant auto

# 3. Same-GPU comparison against vLLM, SGLang, and Hugging Face Transformers
python benchmarks/bench_vs_mainstream.py --backend auto --out results_head_to_head.json

# 4. Pretrained checkpoint latency & memory benchmark (Qwen2.5-Omni-3B / Qwen3-Omni-30B-A3B)
python benchmarks/bench_hardware_limits.py --model Qwen/Qwen2.5-Omni-3B --precisions auto
```
