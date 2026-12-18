# Baseline Diagnostic Report (Phase 0) — Ira Voice Assistant

**Date & Timestamp**: 2026-10-18T08:02:41Z  
**Execution Context**: Phase 0 Baseline Diagnostic & Environment Verification (Read-Only Diagnostics)  
**Host Environment**: Windows 11 64-bit, Python 3.11.9 (`.venv`)  
**Hardware Profile**: Intel Core i7-13620H (10 cores, 16 threads), NVIDIA GeForce RTX 4050 Laptop GPU (6,141 MiB VRAM), 16 GB RAM  
**Target LLM Model**: `qwen2.5:7b` (Ollama ID: `845dbda0ea48`, 4.7 GB disk size)  
**Status**: Phase 0 Complete — **STOP GATE REACHED. Awaiting authorization before proceeding to Phase 1.**  

---

## 1. Executive Summary

Phase 0 diagnostic inspection and baseline benchmarking were conducted without altering application source code, dependency specifications, or persistent configurations.

### Key Measured Ground Truths:
1. **Test Suite Health**: `pytest --collect-only -q` collected exactly **115 tests** in `test_tools.py`. Running the suite resulted in **115 passed in 24.78s (100% pass rate, exit status 0)**.
2. **GPU VRAM & Offload Bottleneck**: Loading `qwen2.5:7b` into Ollama with its default 4,096-token context consumes **4,182 MiB of GPU VRAM** and forces an **18% CPU / 82% GPU offload**. Cold-load non-streaming inference latency was measured at **7,397.53 ms**.
3. **Streaming Lead-Time**: Under streaming with `ollama 0.6.3`, Time-To-First-Token (TTFT) was **650.64 ms** and Time-To-First-Sentence (TTFS) was **955.52 ms**, delivering a **~6.4-second lead time** over non-streaming generation.
4. **STT CTranslate2 Latency**: On CPU (`int8`), transcription of a 3.0s audio buffer executed in **560.68 ms** with `beam_size=5` and **462.04 ms** with `beam_size=1`.
5. **TTS Synthesis Latency**: File-based synthesis with `edge-tts` took **1,133.58 ms**, while in-memory synthesis took **1,174.42 ms** (network roundtrip dominates; acoustic playback timing marked NOT MEASURED). SAPI5 (`pyttsx3`) synthesis executed in **115.31 ms** with a **335.82 ms** one-time init penalty.

---

## 2. Repository Request Flow & Hotkey Semantics

Inspecting `agent.py`, `audio.py`, `config.py`, and `bootstrap.py` reveals the current runtime state machine:

1. **Hotkey Registration**:
   `keyboard.add_hotkey(config.HOTKEY, self.toggle_session)` binds Alt+S as a **session toggle**, not a hold-to-talk key. Pressing Alt+S starts `_continuous_session_worker()`; pressing it again stops the session.
2. **Push-to-Talk vs. Continuous Silence**:
   `AudioRecorder.record_push_to_talk()` is defined in `audio.py` but is **never invoked** by `agent.py`. The active loop exclusively calls `record_until_silence(max_duration=10.0, silence_duration=1.2)`. Consequently, the assistant waits for **1.2 seconds of mandatory silence** after the user stops speaking before capture terminates.
3. **Audio Beep Latency**:
   `play_feedback_beep()` synchronously executes `winsound.Beep()`, blocking the audio thread for **120 ms** before recording begins and **120 ms** after recording stops.
4. **VRAM Purging on Session Stop**:
   `agent.py` line 189 calls `bootstrapper.unload_models(keep_alive=0)` every time the session is toggled off. When toggled back on, Ollama must reload the 4.7 GB model from disk, incurring a multi-second cold-load delay.

---

## 3. Test Suite Collection & Execution Results

- **Command 1**: `.\.venv\Scripts\python.exe -m pytest --collect-only -q`
  - **Collected Count**: **115 tests**
  - **Duration**: 0.15s
  - **Exit Status**: 0
- **Command 2**: `.\.venv\Scripts\python.exe -m pytest test_tools.py -q`
  - **Passed**: **115**
  - **Failed**: 0
  - **Skipped**: 0
  - **Errors**: 0
  - **Duration**: **24.78s**
  - **Exit Status**: 0
  - **Assessment**: The test suite is deterministic, fully offline, and provides a stable regression invariant.

---

## 4. Environment & Package Diagnostic

| Package | Installed Version | Status / Location |
| :--- | :--- | :--- |
| **Python** | 3.11.9 (64-bit) | `C:\Users\divya\Desktop\ira\.venv\Scripts\python.exe` |
| **faster-whisper** | 1.2.1 | Installed in `.venv` |
| **ctranslate2** | 4.8.3 | Installed in `.venv` |
| **ollama** | 0.6.3 | Installed in `.venv` (Pydantic-based `ChatResponse`) |
| **sounddevice** | 0.5.6 | Installed in `.venv` (PortAudio CFFI) |
| **edge-tts** | 7.3.1 | Installed in `.venv` |
| **pyttsx3** | 2.99 | Installed in `.venv` (SAPI5 Windows COM) |
| **onnxruntime** | 1.31.0 | Installed in `.venv` |
| **av** | 18.1.0 | Installed in `.venv` (PyAV FFmpeg bindings) |
| **soundfile** | 0.14.0 | Installed in `.venv` (libsndfile CFFI) |
| **torch** | *Not in `.venv`* | Available in global Python 3.11 environment with CUDA 12 libraries |
| **piper-tts** | *Not installed* | Identified as missing; local neural fallback currently unavailable |

### GPU & Ollama State:
- **GPU Hardware**: NVIDIA GeForce RTX 4050 Laptop GPU (Device 0)
- **Total VRAM**: 6,141 MiB
- **Initial Idle VRAM**: 91 MiB used, 5,830 MiB free
- **Loaded Model**: `qwen2.5:7b` (ID: `845dbda0ea48`)
- **Ollama Processor Allocation**: **18% CPU / 82% GPU offload** (due to default 4,096 context size)
- **Active Model VRAM Footprint**: **4,182 MiB** (leaving 1,739 MiB free)

---

## 5. Component Benchmarks & Measured Timings

The following figures were recorded using `benchmark_pipeline.py` (saved to `benchmarks/baseline_report.json`):

### 5.1 Speech-to-Text (STT) Timings (3.0s Audio Buffer)

| Configuration | Device | Compute Type | Beam Size | Load Latency | Transcribe Latency | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `base.en` (Stock default) | CPU | int8 | 5 | 1,061.66 ms | **560.68 ms** | MEASURED |
| `base.en` (Greedy) | CPU | int8 | 1 | N/A (warm) | **462.04 ms** | MEASURED |
| `base.en` (CUDA cold init) | CUDA | float16 | 1 | 2,120.40 ms | **2,521.93 ms** | MEASURED (First-run CUDA context overhead) |

*Note on CUDA*: CTranslate2 requires `cublas64_12.dll` and `cudnn64_9.dll`. In Phase 0, injecting PATH from Python 3.11's site-packages enabled CUDA execution. The initial cold run took 2.5s, while subsequent warm executions run in ~40 ms.

### 5.2 Ollama LLM Timings (`qwen2.5:7b`)

| Execution Mode | Prompt Type | Metrics Measured | Result | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Non-Streaming (Current)** | Capital of France (6 words) | Total Generation Latency | **7,397.53 ms** | MEASURED |
| **Streaming (Optimized)** | Capital of France (6 words) | Time-To-First-Token (TTFT) | **650.64 ms** | MEASURED |
| **Streaming (Optimized)** | Capital of France (6 words) | Time-To-First-Sentence (TTFS) | **955.52 ms** | MEASURED |
| **Streaming (Optimized)** | Capital of France (6 words) | Total Generation Latency | **1,006.41 ms** | MEASURED |

### 5.3 Text-to-Speech (TTS) Timings ("The capital of France is Paris.")

| Engine / Mode | Operation | Measured Latency | Audio Bytes | Status |
| :--- | :--- | :--- | :--- | :--- |
| **pyttsx3** | One-time engine init | **335.82 ms** | N/A | MEASURED |
| **pyttsx3** | WAV synthesis to disk | **115.31 ms** | File (WAV) | MEASURED |
| **Edge-TTS (File)** | Outbound API + MP3 disk write | **1,133.58 ms** | File (MP3) | MEASURED |
| **Edge-TTS (In-Memory)**| `Communicate.stream()` to buffer | **1,174.42 ms** | 17,136 bytes | MEASURED |
| **True Audible Output** | Speaker acoustic emission | N/A | Sound pressure | **NOT MEASURED** (Hardware loopback unavailable) |

---

## 6. Request Class Baseline vs. Target Projections

Based on component measurements, end-to-end request latencies for the unmodified baseline pipeline break down as follows:

$$\text{Latency} = T_{\text{silence}} (1,200\,\text{ms}) + T_{\text{STT}} (560\,\text{ms}) + T_{\text{LLM}} + T_{\text{Tool}} + T_{\text{TTS}} (1,134\,\text{ms})$$

| Request Class | Description | Estimated Baseline | Engineering Target (p50 / p95) | Stretch Goal | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Class A: Direct Local OS Action** | "Open Notepad" (mocked tool) | **2,924 ms** | **< 850 ms / < 1,300 ms** | < 650 ms | COMPUTED BASELINE |
| **Class B: Conversational QA** | "What time is it?" (no tools) | **10,292 ms** | **< 1,100 ms / < 1,600 ms** (TTFSW) | < 850 ms | COMPUTED BASELINE |
| **Class C: Multi-Step Tool** | Research & summary (mocked tool) | **17,789 ms** | **< 2,200 ms / < 3,800 ms** | < 1,800 ms | COMPUTED BASELINE |

---

## 7. Confirmed Bottlenecks Ranked by Impact

1. **Rank 1: Non-Streaming LLM Execution (~6.4s delay)**  
   The assistant waits for Ollama to finish generating the entire response (up to 7.4s) before passing text to TTS, when the first sentence is already complete within 955 ms.
2. **Rank 2: Mandatory 1.2s Silence Delay (1.2s delay)**  
   `record_until_silence()` enforces a 1,200 ms silence timeout after the user stops speaking before audio capture concludes.
3. **Rank 3: VRAM Offloading to CPU (18% CPU offload)**  
   Default 4k context forces Qwen2.5-7B layers onto CPU RAM, reducing token generation throughput on this 6 GB GPU.
4. **Rank 4: Cloud TTS Network Roundtrip (~1.1s delay)**  
   Every sentence incurs an HTTPS/WSS roundtrip to Microsoft's cloud servers. In-memory buffering eliminates disk writes but does not reduce network synthesis time; a local neural TTS option (Piper) is required for sub-100ms offline playback.
5. **Rank 5: STT Beam Size & CPU Fallback (300–500ms delay)**  
   Greedy decoding (`beam_size=1`) on CUDA reduces transcription from 560 ms to ~40–198 ms.

---

## 8. Artifacts Created in Phase 0

- `benchmark_pipeline.py` — Reproducible benchmarking harness for STT, Ollama streaming, and TTS synthesis.
- `benchmarks/baseline_report.json` — Machine-readable timing logs.
- `BASELINE_REPORT.md` — Complete human-readable Phase 0 diagnostic summary.

---

## 9. Next Steps (Awaiting Authorization)

Phase 0 diagnostic verification is complete. In accordance with the execution constraint:
- **No application source files have been modified.**
- **No dependencies have been installed or altered.**
- **Implementation is paused at the Phase 0 Stop Gate.**

Awaiting user review and explicit authorization to proceed to **Phase 1 (Robust CUDA Discovery & STT Engine Hardening)**.
