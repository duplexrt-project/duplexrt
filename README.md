<p align="center">
  <img src="./docs/logo.svg" width="76" alt="DuplexRT Logo">
</p>

<h1 align="center">DuplexRT</h1>

<h3 align="center">
Fast real-time serving engine for full-duplex omni models
</h3>

<p align="center">
  <img src="https://img.shields.io/badge/NVIDIA-CUDA_12%2B-76b900.svg" alt="NVIDIA CUDA 12+">
  <img src="https://img.shields.io/badge/Apple_Silicon-Metal-0f172a.svg" alt="Apple Silicon Metal">
  <img src="https://img.shields.io/badge/API-OpenAI_Compatible-059669.svg" alt="OpenAI Compatible">
  <a href="./LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-green.svg" alt="License"></a>
</p>

<p align="center">
| <a href="#quickstart"><b>Quickstart</b></a> | <a href="#openai-compatible-server"><b>OpenAI Server</b></a> | <a href="#python-api"><b>Python API</b></a> | <a href="#supported-models"><b>Models</b></a> | <a href="#architecture"><b>Architecture</b></a> | <a href="#benchmarks"><b>Benchmarks</b></a> |
</p>

---

**DuplexRT** runs full-duplex omni models (Qwen3-Omni, Qwen2.5-Omni, Qwen3.5, Holo4, Ming-flash-omni-2.0) fast on a **single 24 GB GPU (e.g., RTX 4090)** and **Apple Silicon**—serving 66 GB Qwen3-Omni-30B-A3B in **18.8 GB VRAM** on CUDA and **21.1 GB** on Apple Silicon (74.7 tok/s), where turn-based LLM engines either cannot run or OOM in ~1 min of live video.

Continuous 720p @ 5 FPS video + 40 ms output on RTX PRO 6000 96 GB (Qwen2.5-Omni-3B topology):

| Metric | vLLM-Omni (BF16) | SGLang (BF16) | HF SDPA (BF16) | **DuplexRT (BF16)** | **DuplexRT (INT4)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **24 GB GPU Runtime** | OOM in 1.2 min | OOM in 1.2 min | OOM in 1.0 min | **Unlimited** | **Unlimited** |
| **Video KV Growth** | +12.6 GB/min | +12.6 GB/min | +12.7 GB/min | **0.00 MB/min** | **0.00 MB/min** |
| **Device VRAM** | 75.3 GB | 76.6 GB | 12.5 GB | **9.1 GB** | **5.0 GB** |
| **Output Jitter (P99)** | 66.8 ms | 37.3 ms | 124.4 ms | **1.4 ms** | **1.8 ms** |
| **3-Frame Update Latency** | 436.0 ms | 471.2 ms | 502.5 ms | **64.9 ms** | **95.7 ms** |
| **Interrupt -> New Reply** | 142.7 ms | 196.8 ms | 435.9 ms | **22.1 ms** | **18.5 ms** |

DuplexRT achieves this speed and memory efficiency through:
- **In-place spatial-tile KV paging** — overwrites only changed video tiles via 3D relative-time RoPE (0 MB/min video KV growth)
- **<= 2 ms GPU slice preemption** — pauses vision prefill at 2 ms boundaries so incoming frames never stall 24 kHz speech
- **Microsecond barge-in rollback** — tracks client playout and rewinds KV and GatedDeltaNet / Conv1d states in < 110 us
- **4-bit MoE + 8-bit dense execution** — MXFP4 / INT4 experts and INT8 / FP8 dense layers inside compiled CUDA and Metal graphs
- **Native C++20 runtime** — Linux CUDA and macOS Metal/MLX (no PyTorch on Apple Silicon)

---

## Quickstart

Install from source (Python 3.10–3.12, macOS 14+ or Linux CUDA 12+ SM80+):

```bash
git clone https://github.com/duplexrt-project/duplexrt.git && cd duplexrt

# Apple Silicon (Metal / MLX):
pip install -e ".[metal]"

# NVIDIA GPU (Linux, existing PyTorch >= 2.4 environment):
pip install "setuptools>=77.0.0" wheel "pybind11>=2.12"
pip install -e ".[cuda]" --no-build-isolation

# Optional: ~1 s GPU kernel check (no download)
duplexrt verify
```

Run a model from the CLI:

```bash
# Visual + text
duplexrt run Qwen/Qwen2.5-Omni-3B --demo-image --prompt "What shapes and colors are shown?" --stats

# Text + 24 kHz speech to WAV
duplexrt run Qwen/Qwen3-Omni-30B-A3B-Instruct --quantization 4bit --demo-image --prompt "Describe the scene briefly." --speech-out reply.wav --stats
```

---

## OpenAI-Compatible Server

Start an OpenAI-compatible HTTP/SSE server:

```bash
duplexrt serve Qwen/Qwen2.5-Omni-3B --port 8000
```

Include a session ID to persist visual and dialogue state across turns:

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen2.5-Omni-3B",
    "session_id": "cam-0",
    "stream": true,
    "messages": [
      {
        "role": "user",
        "content": [
          {"type": "image_url", "image_url": {"url": "file:///path/to/frame.png"}},
          {"type": "text", "text": "What changed on screen?"}
        ]
      }
    ],
    "max_tokens": 128
  }'

# Interrupt in-flight generation and rewind unplayed state
curl -X POST http://127.0.0.1:8000/v1/sessions/cam-0/barge_in -d '{}'
```

---

## Python API

### 1. Single-Turn Inference

```python
import numpy as np
from duplexrt import LLM, SamplingParams

frame = np.full((360, 640, 3), 245, dtype=np.uint8)
frame[100:260, 100:260] = (220, 48, 48)

llm = LLM("Qwen/Qwen2.5-Omni-3B", quantization="auto")
params = SamplingParams(temperature=0.0, max_tokens=64)

out = llm.generate("What shape and color is shown?", image=frame, sampling_params=params)
print(f"{out.text}  [TTFT {out.ttft_ms:.1f} ms | {out.tokens_per_sec:.1f} tok/s]")

chat_out = llm.chat(
    [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": frame},
                {"type": "text", "text": "Name the background and foreground colors briefly."},
            ],
        }
    ],
    sampling_params=params,
)
print(chat_out.text)
```

### 2. Live Streaming & Mid-Sentence Interruption

Stream live video and audio, acknowledge played chunks, and interrupt mid-sentence:

```python
import numpy as np
import duplexrt as drt

frame_0 = np.full((360, 640, 3), 245, dtype=np.uint8)
frame_0[100:260, 100:260] = (220, 48, 48)
frame_1 = frame_0.copy()
frame_1[100:260, 380:540] = (37, 99, 235)  # unchanged background tiles are skipped

engine = drt.Engine("Qwen/Qwen2.5-Omni-3B", quantization="auto")

with engine.session() as session:
    session.push("video", frame_0)
    session.push("text", "Write a four-line poem about the shape on screen.")

    # Call session.ack(pkt) as chunks finish playing; here only 5 of 13 tokens play before interruption
    seen = 0
    for pkt in session.stream(max_new_tokens=24):
        if pkt.text:
            print(pkt.text, end="", flush=True)
        if pkt.token_id is not None:
            seen += 1
            if seen <= 5:
                session.ack(pkt)
            if seen >= 13:
                break

    # Rewinds state to token 5 in microseconds and answers on Frame 1
    plan = session.barge_in("Stop the poem—what two colors are on screen now?", video=frame_1)
    print(f"\n[Rewound in {plan.rollback_duration_ns / 1e3:.1f} us] ", end="")

    for pkt in session.stream(max_new_tokens=32):
        if pkt.text:
            print(pkt.text, end="", flush=True)
        session.ack(pkt)
    print()
```

**Stream inputs & outputs**:
- **Video in**: image path, PIL image, or RGB NumPy array
- **Audio in**: WAV path or 16 kHz mono PCM chunks
- **Text & speech out**: streamed text tokens and 24 kHz mono PCM audio

---

## Supported Models

| Model Family | Modalities (In -> Out) | Checkpoints | 4-Bit Performance & Memory |
| :--- | :--- | :--- | :--- |
| **Qwen3-Omni MoE** | Video + Audio + Text -> Text + 24 kHz Speech | [Qwen/Qwen3-Omni-30B-A3B-Instruct](https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct) | **18.8 GB** VRAM, **41.9 tok/s** (L4 22 GB*); **21.1 GB**, **74.7 tok/s**, **195 ms** delta TTFT (M5 Max; 73.8 tok/s w/ 24 kHz speech) |
| **Qwen2.5-Omni / VL** | Video + Audio + Text -> Text *(VL: Video + Text)* | [Qwen/Qwen2.5-Omni-3B](https://huggingface.co/Qwen/Qwen2.5-Omni-3B), [Qwen/Qwen2.5-Omni-7B](https://huggingface.co/Qwen/Qwen2.5-Omni-7B), [Qwen/Qwen2.5-VL-7B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) | **4.8 GB**, **77.9 tok/s** (3B on L4 22 GB*); **4.8 GB**, **117.5 tok/s**, **120 ms** delta TTFT (3B on M5 Max); **5.8 GB**, **50.8 tok/s** (7B VL) |
| **Qwen3.5 & Holo4** | Video + Text -> Text & GUI Actions | [Hcompany/Holo4-27B](https://huggingface.co/Hcompany/Holo4-27B), [Hcompany/Holo4-35B-A3B](https://huggingface.co/Hcompany/Holo4-35B-A3B), Qwen/Qwen3.5-* | 3:1 GatedDeltaNet + 3D M-RoPE attention with instant recurrent + KV rollback |
| **Ming-flash-omni-2.0** | Video + Audio + Text -> Text & Tool Calls | [inclusionAI/Ming-flash-omni-2.0](https://huggingface.co/inclusionAI/Ming-flash-omni-2.0) (100B-A6B) | 256-expert MoE + centered VideoRoPE and multi-turn tool observation streaming |

<sub>*NVIDIA L4 has 22 GiB VRAM and 300 GB/s bandwidth (vs. 24 GB and 1,008 GB/s on RTX 4090). All visual models sustain 0.00 MB/min video KV growth.</sub>

See [examples/streaming_barge_in.py](./examples/streaming_barge_in.py) for live video + barge-in and [examples/custom_omni_model.py](./examples/custom_omni_model.py) for custom multi-stage models.

---

## Architecture

<p align="center">
  <img src="./docs/architecture.svg" width="100%" alt="DuplexRT Architecture">
</p>

System design → **[docs/design.md](./docs/design.md)**.

---

## Benchmarks

Full benchmark tables and methodology → **[benchmarks/README.md](./benchmarks/README.md)**.

```bash
duplexrt bench --backend auto --quant auto
python benchmarks/bench_vs_mainstream.py --backend auto
```

## License

Apache-2.0 — see [LICENSE](./LICENSE).
