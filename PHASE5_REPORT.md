# Ira — Phase 5 Verification Report: GPU Memory Profiling, Ollama Context Optimization, and Model Retention

**Repository:** `ira` (Windows 11, Intel Core i7-13620H, NVIDIA GeForce RTX 4050 Laptop GPU 6 GB VRAM, 16 GB System RAM)  
**Execution Phase:** Phase 5 of `IMPLEMENTATION_PLAN.md`  
**Date:** 2026-10-18  
**Status:** ✅ **COMPLETED & VERIFIED (178/178 TESTS PASSING)**

---

## Executive Summary

Phase 5 addresses memory management, context window sizing, and warm model retention across the shared 6 GB VRAM of the NVIDIA RTX 4050 Laptop GPU. Prior to this phase, every voice session stop or hotkey toggle triggered an immediate call to unload models from VRAM with `keep_alive=0`, penalizing every subsequent user query with an 8 to 14-second cold-load delay from disk. Furthermore, context sizes were unconfigured, relying on Ollama defaults that either bloated KV-cache memory or risked context overflow during multi-turn tool interactions.

Through empirical benchmarking across 6 isolated hardware states and 3 candidate context lengths (1,024, 2,048, 4,096 tokens), we established that:
1. **Ollama Processor Placement**: At 2,048 context, Ollama places **84% of Qwen2.5-7B layers on GPU and 16% on CPU**, allocating 4,247 MiB of VRAM and leaving 1,674 MiB of free headroom.
2. **Stable Concurrent Residency**: Faster-Whisper `small` on CUDA float16 consumes 739 MiB of VRAM. When both Qwen2.5-7B (84% GPU) and Whisper CUDA reside concurrently, total GPU VRAM used is **4,985 MiB (81.2% of 6,141 MiB)** with **936 MiB of safe margin**. End-to-end concurrent roundtrip inference completed in **2,127 ms** with zero out-of-memory errors or GPU swapping.
3. **Context Length Sizing**: Context length **2,048 tokens** proved optimal. It achieved the fastest follow-up TTFT (**572.0 ms**), maintained an 8.4-second cold start (versus 14.5 seconds for 4,096 tokens), and preserved multi-turn dialogue plus full tool schemas without truncation.
4. **Sensible Retention**: Setting `OLLAMA_KEEP_ALIVE="15m"` eliminates the 7–10s cold reload between interactions. Immediate eviction on session stop has been replaced by warm retention, reserving explicit `keep_alive=0` unloading for application shutdown (`agent.stop()`) or manual invocation.
5. **Zero Regressions**: All 162 baseline tests from Phases 1–4 continue to pass, alongside 16 new Phase 5 deterministic unit tests in `test_model_memory.py` (**178 passed in 24.71s**).

---

## 1. Test Suite Verification

All tests were independently executed inside `.venv` on Python 3.11.9:

```powershell
.\.venv\Scripts\python.exe -m pytest test_tools.py test_push_to_talk.py test_streaming.py test_tts.py test_model_memory.py -q
```

| Test File | Focus Area | Collected | Passed | Regressions |
|:---|:---|:---:|:---:|:---:|
| `test_tools.py` | OS automation, tool schemas, safe execution, bootstrap lifecycle | 115 | 115 | 0 |
| `test_push_to_talk.py` | Alt+S PTT hotkey, state machine, hold vs tap VAD | 10 | 10 | 0 |
| `test_streaming.py` | Ollama streaming chunking, sentence pipelining, thinking parsing | 24 | 24 | 0 |
| `test_tts.py` | In-memory Edge TTS, Piper ONNX, pyttsx3 fallback, speech queuing | 13 | 13 | 0 |
| `test_model_memory.py` | **Phase 5**: num_ctx propagation, keep_alive retention, shutdown unload, cache TTL | 16 | 16 | 0 |
| **Total** | **Regression + Phase 5 Suite** | **178** | **178** | **0** |

---

## 2. Empirical Hardware & Memory Baseline (6 States)

Live hardware metrics were captured using `nvidia-smi` and `ollama ps` on the physical Intel i7-13620H + RTX 4050 Laptop GPU system:

| State | Condition | GPU Used (MiB) | GPU Free (MiB) | VRAM Delta | System RAM Used (GB) | CPU % | Ollama Placement (`ollama ps`) |
|:---|:---|:---:|:---:|:---:|:---:|:---:|:---|
| **State 1** | Idle Assistant (all models unloaded) | 124 MiB | 5,797 MiB | Baseline | 11.48 GB (73.4%) | 7.2% | `[]` (Empty) |
| **State 2** | Ollama Qwen2.5-7B loaded alone | 4,247 MiB | 1,674 MiB | +4,123 MiB | 12.55 GB (80.3%) | 31.3% | `5.0 GB`, `16%/84% CPU/GPU`, `ctx=2048`, `until=14m` |
| **State 3** | Whisper `small` loaded & active on CUDA | 863 MiB | 5,058 MiB | +739 MiB | 12.01 GB (76.8%) | 1.5% | `[]` (Whisper weights in torch/ctranslate2 CUDA memory) |
| **State 4** | Sequential voice session (STT -> LLM) | 4,985 MiB | 936 MiB | +4,861 MiB | 13.06 GB (83.5%) | 38.9% | `16%/84% CPU/GPU` |
| **State 5** | **Concurrent residency** (Both models resident) | **4,985 MiB** | **936 MiB** | **+4,861 MiB** | **13.07 GB (83.6%)** | **17.7%** | **`16%/84% CPU/GPU` (81.2% VRAM utilized, 0 OOM)** |
| **State 6** | Post explicit unload (`keep_alive=0`) | 863 MiB* | 5,058 MiB | -4,122 MiB | 11.95 GB (76.4%) | 5.2% | `[]` (Ollama VRAM cleanly released) |

*\*Note: In State 6, 863 MiB reflects active Whisper Python worker memory; upon Python exit, VRAM drops back to 124 MiB.*

### Cold Start vs. Warm Latency
- **Ollama Qwen2.5-7B Cold Load**: 7,036.93 ms (first inference from SSD into VRAM).
- **Ollama Qwen2.5-7B Warm Inference**: 1,060.33 ms (reduction of **84.9%** in conversational turn turnaround).
- **Whisper CUDA Cold Initialization**: 2,606.25 ms.
- **Whisper CUDA Warm Transcription**: 304.78 ms (2.0s sample transcribed in ~300ms).
- **Concurrent End-to-End Roundtrip**: 2,127.25 ms (Whisper STT 149ms + Ollama LLM 1,978ms).

### Piper TTS / ONNX GPU Footprint
- Model: `models/piper/en_US-lessac-medium.onnx`
- Load Time: 2,420.15 ms | Synthesis Time: 106.41 ms
- **GPU VRAM Delta: 0 MiB**. Piper operates via `CPUExecutionProvider` on ONNX Runtime; it imposes zero VRAM overhead on the GPU.

---

## 3. Context Length Profiling (1024 vs 2048 vs 4096 Tokens)

Identical prompts were evaluated across 3 runs per setting to compute median and p95 timings:

| Metric / Scenario | num_ctx = 1,024 | num_ctx = 2,048 (Selected Default) | num_ctx = 4,096 | Analysis & Rationale |
|:---|:---:|:---:|:---:|:---|
| **Cold Load Duration** | 8,239.2 ms | **8,387.8 ms** | 14,452.3 ms | 4096 context increases cold reload time by **+72.3%** due to KV cache allocation. |
| **GPU VRAM Allocation** | 4,295 MiB | **4,345 MiB** | 4,313 MiB | VRAM consumption differs by only ~50 MiB because Ollama maintains 84%/16% layer split. |
| **Conversational Q (Median TTFT)** | 680.2 ms | **654.6 ms** | 639.5 ms | Sub-700ms TTFT across all three context sizes. |
| **Conversational Q (Total Latency)** | 1,978.6 ms | **2,238.6 ms** | 2,233.3 ms | Comparable generation completion speed. |
| **Follow-up Turn (Median TTFT)** | 693.4 ms | **572.0 ms** ⚡ | 672.1 ms | **2,048 context achieved the fastest follow-up TTFT.** |
| **Follow-up Turn (Total Latency)** | 3,126.7 ms | **3,385.7 ms** | 4,241.6 ms | 4096 context had +25.3% higher completion latency. |
| **Tool Request (TTFT / Total)** | 1,331.9 ms / 7,582.8 ms | **1,356.6 ms / 1,356.6 ms** ⚡ | 1,528.9 ms / 1,528.9 ms | Native tool calling emitted in first chunk at 2048 and 4096. |
| **Extended History (Total Latency)** | 6,908.2 ms | **7,072.0 ms** | 8,632.9 ms | 4096 context was +22.1% slower on multi-turn dialogue. |
| **Tool Schema Headroom** | ~370 tokens free | **~1,400 tokens free** | ~3,450 tokens free | At 1024, system prompt + tools consume ~650 tokens, causing truncation after 2 turns. |
| **Recommendation** | ❌ Truncation Risk | ✅ **OPTIMAL DEFAULT** | ❌ High Cold Latency Penalty | **2048 provides safety, speed, and adequate dialogue depth.** |

---

## 4. Key Architectural Changes

### 1. Centralized Configuration (`config.py`)
Added environment-overridable settings for context window and model retention:
```python
OLLAMA_NUM_CTX = int(os.environ.get("OLLAMA_NUM_CTX", "2048"))
OLLAMA_KEEP_ALIVE = os.environ.get("OLLAMA_KEEP_ALIVE", "15m")
```

### 2. Request Options Propagation (`agent.py`)
`_chat_with_ollama()` propagates `options={"num_ctx": config.OLLAMA_NUM_CTX}` and `keep_alive=config.OLLAMA_KEEP_ALIVE` to:
- Streaming `client.chat(..., stream=True)`
- Streaming fallback `client.chat(..., stream=False)`
- Non-streaming `client.chat(..., stream=False)`

### 3. Sensible Model Retention Lifecycle (`agent.py` & `bootstrap.py`)
- **Session Stop (`stop_session()`)**: No longer immediately evicts models with `keep_alive=0`. It dispatches a background task confirming warm retention (`keep_alive="15m"`), keeping weights in VRAM so subsequent Alt+S queries respond within ~1.0s instead of ~8.4s.
- **Application Shutdown (`agent.stop()`)**: Explicitly unloads models using `self.bootstrapper.unload_models(..., keep_alive=0)` to cleanly release all 4.2 GB of GPU VRAM when Ira exits.
- **On-Demand Manual Unload**: Added public `agent.unload_models()` for explicit memory flushing.

### 4. Reachability Cache TTL (`bootstrap.py`)
Added a 60-second in-memory TTL cache to `is_server_reachable()` to eliminate redundant HTTP ping requests to `http://127.0.0.1:11434/api/tags` on repeated checks.

---

## 5. Verification Against Project Constraints

| Constraint | Requirement | Phase 5 Implementation | Verified |
|:---|:---|:---|:---:|
| **Do not immediately unload on hotkey/toggle** | Prevent forced eviction on session stop | `stop_session()` preserves retention via `OLLAMA_KEEP_ALIVE="15m"` | ✅ |
| **Do not permanently pin model without justification** | Avoid permanent `-1` keep-alive | Default is `"15m"` sliding window; model unloads after 15m inactivity | ✅ |
| **Do not send redundant empty inference requests** | Set retention directly in supported chat requests | Passed as `keep_alive` parameter in standard `client.chat()` calls | ✅ |
| **Preserve shutdown unload path** | Clean VRAM release on exit | `agent.stop()` calls `unload_models(keep_alive=0)` | ✅ |
| **Do not claim 100% GPU residency without verification** | Empirical verification of processor placement | Verified via `ollama ps`: **16% CPU / 84% GPU** offloaded on RTX 4050 | ✅ |
| **Preserve tool behavior & history** | No truncation of tools schema | `TOOLS_SCHEMA` passed intact; 2048 tokens provides ~1,400 token headroom | ✅ |
| **Preserve all 162 existing tests** | Zero regressions across test suite | **178 passing tests** (162 baseline + 16 new Phase 5 tests) | ✅ |

---

## 6. Safe Rollback Instructions

If context size or retention needs adjustment in production:
1. **Reduce Context Size**: Run with `OLLAMA_NUM_CTX=1024` via environment variable or update `config.py`.
2. **Shorten Retention Window**: Run with `OLLAMA_KEEP_ALIVE="5m"` or `OLLAMA_KEEP_ALIVE="0"` (for immediate eviction upon response completion).
3. **Full Git Restoration**:
   ```powershell
   git checkout config.py agent.py bootstrap.py
   ```
   *(A full backup of the Phase 4 working state is also safely preserved in `..\ira_phase4_backup`.)*

---

## 7. Scope Gate & Next Steps

Phase 5 is complete. In strict adherence to the scope gate:
- No Phase 6 HUD visualizer modifications or Phase 7 acceptance tests have been started.
- All modifications are confined to `config.py`, `agent.py`, `bootstrap.py`, `benchmarks/run_phase5_benchmarks.py`, `benchmarks/phase5_baseline.json`, `benchmarks/phase5_report.json`, `test_model_memory.py`, and `PHASE5_REPORT.md`.

**Awaiting explicit user authorization before proceeding to Phase 6.**
