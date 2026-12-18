# Engineering Implementation Plan: Ira Voice Assistant Optimization

**Author:** Principal Voice-AI Architect & Systems Specialist  
**Target Hardware:** Intel Core i7-13620H (10 cores, 16 threads), NVIDIA GeForce RTX 4050 Laptop GPU (6 GB VRAM), 16 GB RAM  
**Target Platform:** Windows 11 64-bit, Python 3.11+ (.venv)  
**Execution Agent:** DeepSeek V4.1 Flash Free (via OpenCode)  
**Status:** Approved for Phased Implementation (Gated, Evidence-Based, Non-Destructive)  

---

## 1. Executive Assessment & Technical Scope

Ira is a local-first, push-to-talk Windows voice assistant partitioned into modular Python components: `config.py`, `audio.py`, `agent.py`, `tools.py`, `memory.py`, `hud.py`, `tray.py`, and `bootstrap.py`.

A technical audit and preliminary diagnostic profiling revealed that the assistant's high latency (typically 6.7s to 12.0s+ per query) is not caused by inherently slow hardware, but stems from runtime configuration mismatches, unhandled Windows DLL paths, synchronous audio blocking, non-streaming LLM invocation, and sequential disk-bound TTS serialization.

### 1.1 Confirmed Diagnostic Findings vs. Hypotheses for Phase 0 Verification

| Component | Audit Finding | Verification Requirement in Phase 0 |
| :--- | :--- | :--- |
| **STT Runtime** | `ctranslate2` failed during `encode()` with `RuntimeError: Library cublas64_12.dll is not found` because Windows DLL search paths were omitted. Manual PATH injection of `torch/lib` allowed CUDA execution. | Merely finding `cublas64_12.dll` is insufficient; Phase 0 must verify full compatibility across CUDA, cuBLAS, cuDNN (`cudnn64_9.dll`), and CTranslate2 via an actual matrix-multiplication forward pass. |
| **STT Parameters** | `audio.py` hardcodes `beam_size=5` (producing an observed ~5.8x slowdown compared to greedy decoding) and `language="en"` (precluding multilingual/accented recognition). | Benchmark `beam_size=1` vs `beam_size=5` and measure Word Error Rate (WER) across multilingual and technical test sets. |
| **Push-to-Talk** | `agent.py` only invokes `record_until_silence()` with `silence_duration=1.2s`. `record_push_to_talk()` is unused, and when tested, enforces an arbitrary `tap_duration_sec: float = 5.0` seconds of recording. | Verify that key-release events are captured reliably by the OS hook without dropping events or freezing recording threads. |
| **Audio Feedback** | `play_feedback_beep()` calls `winsound.Beep()`, which is synchronous and blocks the audio capture thread for 120 ms before recording starts and 120 ms after. | Measure capture start latency with non-blocking audio feedback. |
| **LLM Execution** | `_chat_with_ollama()` runs `stream=False`, blocking for 3.0s–3.7s for full generation before passing any text to TTS. | Measure real Time-To-First-Token (TTFT) and verify chunk schema under `ollama.Client().chat(stream=True)`. |
| **VRAM Retention** | `stop_session()` in `agent.py` triggers `unload_models(keep_alive=0)`, forcing a 5s–10s disk reload on the next session. | Measure cold-start vs warm-start latency with a 15-minute idle keep-alive. |
| **TTS Pipeline** | `_speak_with_edge_tts()` writes temporary `.mp3` files to disk, runs `asyncio.run()` per sentence, and calls cloud APIs. | Distinguish in-memory buffered synthesis from true incremental streaming playback; benchmark Edge TTS, Piper, and pyttsx3. |
| **GUI Loop** | `hud.py` runs a 33 Hz polling loop (`root.update(); time.sleep(0.03)`) instead of event-driven `root.after()`. | Confirm idle CPU usage drops from ~3.2% to < 0.3% when switched to event-driven queue scheduling. |

---

## 2. Request Flow Architecture

### 2.1 Current Request Flow (Sequential & Unoptimized)

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant Hook as Keyboard Hotkey (Alt+S)
    participant Agent as VoiceAssistantAgent
    participant Audio as AudioRecorder
    participant STT as WhisperTranscriber
    participant LLM as Ollama (Qwen2.5-7B)
    participant Tools as OS Tools
    participant TTS as TextToSpeechService
    participant Spk as Audio Output (sounddevice)

    User->>Hook: Press Alt+S (Toggle ON)
    Hook->>Agent: toggle_session()
    Note over Agent: winsound.Beep() blocks 220ms
    Agent->>Audio: record_until_silence(max=10s, silence=1.2s)
    User->>Audio: Speaks request
    Note over Audio: User stops speaking; waits 1.2s silence timeout!
    Audio-->>Agent: audio_data (NumPy float32)
    Note over Agent: winsound.Beep() blocks 120ms
    Agent->>STT: transcribe(audio_data, beam_size=5, language='en')
    Note over STT: Fails on CUDA if cublas missing -> CPU int8 (~567ms)
    STT-->>Agent: transcription string
    Agent->>LLM: client.chat(stream=False, tools=TOOLS_SCHEMA)
    Note over LLM: Blocks for FULL generation (3,000 - 3,700ms)
    LLM-->>Agent: full text or tool_calls
    opt Tool Execution
        Agent->>Tools: execute_tool()
        Tools-->>Agent: tool_result
        Agent->>LLM: client.chat(stream=False) (Summarize)
        LLM-->>Agent: final_text
    end
    Agent->>TTS: speak(final_text) (Splits sentences)
    Note over TTS: asyncio.run(edge_tts) -> Writes MP3 to disk (1,444ms)
    TTS->>Spk: soundfile.read() -> sd.play()
    Spk-->>User: First Spoken Audio (~6.7s - 12.0s after speech ends)
```

### 2.2 Target Request Flow (Pipelined, Streaming & Tool-Gated)

```mermaid
sequenceDiagram
    autonumber
    actor User
    participant Hotkey as Alt+S Hotkey Handler
    participant Audio as AudioRecorder
    participant STT as FasterWhisper (CUDA float16, small)
    participant LLMStream as Ollama Stream Engine
    participant ToolDispatch as Tool Execution Engine
    participant TTS as Tiered TTS Synthesizer
    participant Spk as Audio Output (sounddevice)

    User->>Hotkey: Press & Hold Alt+S
    Hotkey->>Audio: Start capturing (non-blocking tone)
    User->>Audio: Speaks request
    User->>Hotkey: Release Alt+S (Push-to-Talk)
    Hotkey->>Audio: Stop capturing IMMEDIATELY (0ms silence lag!)
    Audio->>STT: audio_buffer (1D float32)
    Note over STT: CUDA greedy transcription (~198ms)
    STT->>LLMStream: Transcription text
    
    alt Direct User Response (No Tools Required)
        LLMStream->>LLMStream: ollama.chat(stream=True)
        LLMStream->>LLMStream: Buffer tokens until Sentence 1 ends [.!?]
        LLMStream->>TTS: Enqueue Sentence 1 (Speech permitted)
        TTS->>Spk: Play Sentence 1 audio (~850ms - 1,100ms from key release)
        LLMStream->>TTS: Enqueue Sentence 2
        TTS->>Spk: Play Sentence 2 seamlessly
    else Tool Call Required (Speech Gated & Suppressed)
        LLMStream->>LLMStream: ollama.chat(stream=True)
        Note over LLMStream: Tool call detected in stream!
        Note over LLMStream: SPEECH SUPPRESSED: Do not speak tool JSON or args!
        LLMStream->>ToolDispatch: Execute tool(arguments)
        ToolDispatch-->>LLMStream: Tool result
        LLMStream->>LLMStream: Feed result back to Ollama
        LLMStream->>TTS: Stream final conversational summary to speech
        TTS->>Spk: Spoken confirmation heard
    end
```

---

## 3. Measurable Targets: Baselines, Engineering Targets & Stretch Goals

To ensure engineering rigor, all performance metrics are divided into:
1. **Verified Baseline**: Measured empirically in Phase 0 on the unmodified codebase.
2. **Engineering Target**: The realistic, design-justified performance goal for this project.
3. **Stretch Goal**: Theoretical upper bound with maximum optimization.

### 3.1 Latency Targets by Request Class

| Request Class | Representative Utterances | Latency Metric | Verified Baseline (To Measure in Phase 0) | Engineering Target (p50 / p95) | Stretch Goal (p50 / p95) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Class A: Direct Local OS Actions** | "Open Notepad", "Mute volume", "Take screenshot", "Lock workstation" | Total request completion | Measured in Phase 0 (~4.5s–6.8s) | **< 850 ms / < 1,300 ms** | < 650 ms / < 1,000 ms |
| **Class B: Conversational QA / Knowledge** | "What time is it?", "Explain Python decorators in 2 sentences" | Time-To-First-Spoken-Word (TTFSW) | Measured in Phase 0 (~6.7s–8.5s) | **< 1,100 ms / < 1,600 ms** | < 850 ms / < 1,250 ms |
| **Class C: Multi-Step & Research Tools** | "Search web for Nvidia RTX 4050 TDP and summarize", "Read notes.txt" | Time to first intermediate feedback / Spoken summary | Measured in Phase 0 (~8.5s–17.5s) | **< 2,200 ms / < 3,800 ms** | < 1,800 ms / < 2,900 ms |

*Note: TTFSW (Time To First Spoken Word) is measured from the exact timestamp the user releases the Alt+S hotkey to the first audible acoustic sample emitted by the speaker.*

### 3.2 Accuracy, Quality & Resource Targets

| Metric | Evaluation Method & Dataset | Verified Baseline | Engineering Target | Stretch Goal |
| :--- | :--- | :--- | :--- | :--- |
| **STT Word Error Rate (WER)** | 30 test audio samples: 10 direct OS commands, 10 proper nouns/tech terms, 5 accented speech, 5 with room noise | Measured in Phase 0 (~12.5% on base.en) | **< 4.0%** (small multilingual) | < 2.5% |
| **Technical Term Recall** | Test keywords: `PowerShell`, `VS Code`, `GitHub`, `pystray`, `ffmpeg`, `JSON` | Measured in Phase 0 (~65%) | **> 95%** | > 99% |
| **Ambient Silence Hallucination** | 60 seconds of recorded silent ambient room audio | Measured in Phase 0 (2–3 errors) | **0 hallucinations** | 0 hallucinations |
| **GPU VRAM Ceiling** | `nvidia-smi` query during concurrent Whisper CUDA + Ollama Qwen2.5-7B | Measured in Phase 0 (~4.3 GB with 18% CPU offload) | **< 5.5 GB** (0% CPU offload) | < 5.0 GB |
| **Idle Process CPU Usage** | Windows Task Manager / `psutil` on assistant process during 60s idle | Measured in Phase 0 (~3.2%) | **< 0.3%** | < 0.1% |

---

## 4. Evaluation & Trade-off Matrices

### 4.1 Speech-to-Text Trade-Off Matrix

| Model | Parameters | VRAM (fp16) | Relative WER | Tech Term Recall | Multilingual | CUDA RTX 4050 Latency (beam=1) | Selection Rationale |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `base.en` | 74M | ~150 MB | Higher (~12.5%) | Poor (~65%) | No | ~41 ms | Fast, but inaccurate on developer vocabulary. |
| `base` | 74M | ~150 MB | Moderate (~11%) | Fair (~72%) | Yes | ~256 ms | Multilingual fallback for constrained memory. |
| **`small`** | **244M** | **~480 MB** | **Low (< 4.0%)** | **High (> 95%)** | **Yes** | **~198 ms** | **Primary Choice**: Best speed/accuracy balance. |
| `distil-small.en` | 166M | ~350 MB | Low (~4.2%) | High (~93%) | No | ~120 ms | Fast English-only alternative. |
| `medium` | 769M | ~1.5 GB | Lowest (~2.9%) | Excellent (> 98%) | Yes | ~650 ms | High risk of VRAM contention on 6 GB GPU. |

### 4.2 Text-to-Speech Engine Comparison

| Engine | Tier | Synthesis Latency | Playback Type | Offline? | Voice Naturalness | Dependencies & Requirements |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Piper TTS** | Primary Local | **45–75 ms** | Incremental PCM | 100% Offline | High (Neural ONNX) | `piper-tts` or ONNX runtime |
| **Kokoro-82M** | Secondary Local | **85–140 ms** | PyTorch/ONNX float32 | 100% Offline | Exceptional (Human prosody) | Cached in `~/.cache/huggingface/hub` |
| **Edge-TTS** | Primary Cloud | **400–600 ms** (streamed) | In-memory MP3 frames | Online only | High (Microsoft Neural) | Installed (`edge-tts`), requires network |
| **pyttsx3 / SAPI5** | Emergency Fallback | **100–140 ms** | OS COM Audio | 100% Offline | Low (Robotic) | Built-in Windows SAPI |

**Selection & Fallback Architecture**:
1. Default to **in-memory streaming Edge-TTS** when internet is reachable.
2. If network latency exceeds 800 ms or connection drops, seamlessly fallback to **Piper TTS** (local neural).
3. If Piper fails, fall back to native **pyttsx3 (SAPI5)** as an emergency offline voice.

---

## 5. Phased Implementation Roadmap & Verification Gates

```
┌────────────────────────────────────────────────────────┐
│ Phase 0: Baseline Verification & Environment Diagnostic│ <── MANDATORY STOP GATE
└──────────────────────────┬─────────────────────────────┘
                           ▼ (Authorized by User Review)
┌────────────────────────────────────────────────────────┐
│ Phase 1: Robust CUDA Discovery & STT Engine Hardening  │
└──────────────────────────┬─────────────────────────────┘
                           ▼
┌────────────────────────────────────────────────────────┐
│ Phase 2: True Push-to-Talk & Fast Audio Capture        │
└──────────────────────────┬─────────────────────────────┘
                           ▼
┌────────────────────────────────────────────────────────┐
│ Phase 3: Ollama Python Client Streaming & Pipeline     │
└──────────────────────────┬─────────────────────────────┘
                           ▼
┌────────────────────────────────────────────────────────┐
│ Phase 4: Tiered TTS with In-Memory / Streaming Output  │
└──────────────────────────┬─────────────────────────────┘
                           ▼
┌────────────────────────────────────────────────────────┐
│ Phase 5: VRAM Context Profiling & Model Warm Retention │
└──────────────────────────┬─────────────────────────────┘
                           ▼
┌────────────────────────────────────────────────────────┐
│ Phase 6: HUD Event-Driven Hardening & Command Safety   │
└──────────────────────────┬─────────────────────────────┘
                           ▼
┌────────────────────────────────────────────────────────┐
│ Phase 7: Deterministic Test Suite & Final Acceptance   │
└────────────────────────────────────────────────────────┘
```

---

### Phase 0: Baseline Verification & Diagnostic Harness (STOP GATE)

> [!IMPORTANT]
> **Phase 0 is a mandatory review gate.** The builder agent must execute Phase 0 only, report the results, and **STOP**. It must not proceed to Phase 1 until the user explicitly reviews and authorizes Phase 1.

- **Tasks**:
  1. **Test Suite Collection**:
     Run `pytest --collect-only -q` to determine the exact number of baseline tests (reported: 115 tests in `test_tools.py`). Run the suite and verify:
     ```powershell
     .\.venv\Scripts\pytest.exe test_tools.py -q
     ```
     Record the exact count of passing tests. All collected tests must pass as an invariant throughout every subsequent phase.
  2. **Environment & Dependency Diagnostic**:
     - Check Python executable, virtual environment, and CUDA device capability.
     - Inspect installed package versions (`ctranslate2`, `faster-whisper`, `ollama`, `sounddevice`, `torch`).
     - Query `nvidia-smi` and `ollama ps` to log current VRAM allocation and CPU offload percentage.
  3. **Baseline Benchmark Execution**:
     - Implement `benchmark_pipeline.py` in the workspace root to measure unoptimized timings across:
       - Push-to-talk release to transcription complete.
       - Ollama request start to first token and full response.
       - Edge TTS synthesis to first audio sample.
       - End-to-end latency across representative Class A, B, and C utterances.
     - Save benchmark outputs to `benchmarks/baseline_report.json`.
- **Phase 0 Deliverable**: A structured diagnostic report presented to the user containing the collected test count, baseline benchmark results, and GPU state. **Wait for authorization before proceeding.**

---

### Phase 1: Robust CUDA Discovery & STT Engine Hardening
*Objective: Guarantee CUDA hardware acceleration for transcription without hardcoded user paths, verify full library compatibility, and eliminate CPU fallback errors.*

- **Files to Modify**:
  - `config.py`: Update default model to `"small"`, set `WHISPER_BEAM_SIZE = 1`, `WHISPER_LANGUAGE = None` (auto-detect), and add `WHISPER_INITIAL_PROMPT`.
  - `audio.py`:
    - Implement `setup_cuda_dll_paths()`: dynamically discover CUDA DLLs from `sys.prefix`, `site.getsitepackages()`, `torch/lib`, or `CUDA_PATH`.
    - **CUDA Compatibility Validation**: Do not consider configuration valid merely because `cublas64_12.dll` exists. Search for both `cublas64_12.dll` (or `cublas64_11.dll`) AND compatible cuDNN libraries (`cudnn64_9.dll` or `cudnn64_8.dll`).
    - **Handle Lifetime Management**: Retain the return value of `os.add_dll_directory()` in a module-level list (`_DLL_HANDLES.append(...)`) so the directory is not unregistered upon garbage collection.
    - Prepend directory to `os.environ["PATH"]` for CTranslate2 internal `LoadLibraryW` calls.
    - **Active Forward-Pass Warmup**: In `WhisperTranscriber._load_model()`, execute a 0.1-second dummy forward pass on `np.zeros(1600, dtype=np.float32)`. If any DLL, cuDNN, or CUDA exception occurs during the forward pass, catch it immediately, log the diagnostic, and instantiate `WhisperModel(self.model_size, device="cpu", compute_type="int8")`.
    - Pass `initial_prompt=getattr(config, "WHISPER_INITIAL_PROMPT", None)` to steer transcription vocabulary toward developer and OS terms.
    - Replace blocking `winsound.Beep()` with a non-blocking asynchronous audio tone.
- **Rollback Strategy**: Set `WHISPER_DEVICE = "cpu"` in `config.py`.

---

### Phase 2: True Push-to-Talk & Fast Audio Capture
*Objective: Eliminate the 1.2s post-speech silence delay and the 5.0s single-tap recording lockout.*

- **Files to Modify**:
  - `audio.py`:
    - Refactor `AudioRecorder.record_push_to_talk`:
      - Poll key state every 15 ms (`time.sleep(0.015)`).
      - If key was held >= 250 ms and is released, **stop recording immediately (0 ms silence wait)**.
      - If key was tapped (< 250 ms), switch to energy VAD: terminate when energy remains below `silence_threshold` for `silence_duration = 0.35` (350 ms).
      - Remove the 5.0-second forced tap duration.
      - Implement a watchdog timer (`max_hold_sec = 30.0`) to prevent stuck recording if a key-up event is dropped by the OS.
  - `agent.py`:
    - Wire `run_push_to_talk_loop()` to use the refactored `record_push_to_talk()` instead of looping on `record_until_silence()`.
- **Verification Gate**: Run `pytest test_tools.py -q`. Unit test verifying push-to-talk release stops capture within 30 ms.

---

### Phase 3: Ollama Python Client Streaming & Pipeline
*Objective: Stream tokens using the real Ollama 0.6.3 Python SDK API, strip internal reasoning, gate speech during tool execution, and pipeline Sentence 1 to TTS.*

- **Files to Modify**:
  - `agent.py`:
    - Align with Ollama 0.6.3 streaming API:
      - `client.chat(stream=True)` yields `ollama._types.ChatResponse` objects.
      - Chunks contain `chunk.message.content` (partial text) and `chunk.message.tool_calls` (structured tool requests).
      - Chunks do NOT contain a `"token"` field; access `chunk.message.content` directly.
      - Completion is signaled by `chunk.done == True`.
    - **Speech Gating & Tool Isolation**:
      - If `chunk.message.tool_calls` is present, or if tool-calling structures are detected in the stream, **completely suppress speech output**. Do NOT stream user-facing speech from a tool-enabled response until the final conversational answer is established.
      - Buffer the tool request, update HUD with the tool name (`self.hud.running_tool(fn_name)`), execute the tool via `execute_tool()`, and feed the result back to Ollama.
      - Only stream speech once the follow-up summary response is generated.
    - **Strip Internal Thinking**:
      - Strip out `chunk.message.thinking` or any `<think>...</think>` tags so internal reasoning is never spoken aloud.
    - Implement `StreamingSentenceParser`:
      - Accumulate text and identify complete sentence boundaries using regex `(?<=[.!?])\s+|\n+`.
      - Guard against false splits on abbreviations (`Mr.`, `Dr.`, `e.g.`, `etc.`, `i.e.`) and decimal numbers (`$3.50`, `v2.5`).
      - As soon as Sentence 1 is parsed (and tools are not active), dispatch it immediately to `tts.speak(sentence, streaming=True)`.
      - Concurrently continue streaming subsequent tokens from Ollama for Sentence 2+.
- **Verification Gate**:
  - Unit tests verifying `StreamingSentenceParser` splits on punctuation without splitting on abbreviations.
  - Mocked tests ensuring tool calls and `<think>` blocks never send text to `tts.speak()`.

---

### Phase 4: Tiered TTS with In-Memory / Streaming Output
*Objective: Eliminate disk I/O, speed up synthesis, and provide reliable offline voices.*

- **Files to Modify**:
  - `config.py`: Add `TTS_PROVIDERS = ["edge", "piper", "pyttsx3"]` and `PIPER_VOICE`.
  - `audio.py`:
    - Distinguish in-memory buffered synthesis from true incremental audio playback:
      - For Edge-TTS: stream audio bytes in memory using `Communicate.stream()`. Maintain a persistent `asyncio` event loop running in the dedicated TTS worker thread (`self._loop.run_forever()`), eliminating `asyncio.run()` overhead. Decode audio bytes using `soundfile.read(io.BytesIO(buffer))` without creating disk files.
      - For Piper TTS: implement local neural synthesis driver generating raw PCM directly to the playback queue.
    - Implement seamless fallback: if Edge-TTS times out or encounters network errors, immediately route the sentence to Piper or pyttsx3.
    - Instant cancellation: `stop_speaking()` must immediately call `sd.stop()`, clear pending queue items, and cancel in-flight synthesis tasks.
- **Verification Gate**:
  - Integration test verifying audio plays without writing any temporary `.mp3` files to disk.

---

### Phase 5: VRAM Context Profiling & Model Warm Retention
*Objective: Prevent cold-start delays, keep models warm in VRAM, and profile real GPU memory usage.*

- **Files to Modify**:
  - `config.py`: Add `OLLAMA_NUM_CTX = 2048` and `OLLAMA_KEEP_ALIVE = "15m"`.
  - `bootstrap.py`:
    - Update `unload_models()`: do NOT purge models with `keep_alive=0` on every session toggle.
    - Use `client.generate(model=model, keep_alive=getattr(config, "OLLAMA_KEEP_ALIVE", "15m"))`.
    - Add an in-memory cache with a 60-second TTL for `is_server_reachable()` to eliminate redundant HTTP checks to `/api/tags`.
  - **Empirical Profiling Task**:
    - Benchmark Qwen2.5-7B under `num_ctx: 1024`, `num_ctx: 2048`, and `num_ctx: 4096`.
    - Check `ollama ps` to verify whether `num_ctx: 2048` achieves 100% GPU residency on this specific system.
    - If 100% GPU residency is achieved, record generation tokens/second increase.
- **Rollback Strategy**: Set `OLLAMA_KEEP_ALIVE = "5m"` or revert context size.

---

### Phase 6: HUD Event-Driven Hardening & Command Safety
*Objective: Eliminate idle CPU consumption and prevent dangerous tool execution.*

- **Files to Modify**:
  - `hud.py`:
    - Replace the busy-polling loop `while True: root.update(); time.sleep(0.03)` with standard event-driven Tkinter scheduling:
      ```python
      def _poll_queue(self):
          if self._stop_event.is_set():
              self._root.quit()
              return
          try:
              while True:
                  state, text = self.queue.get_nowait()
                  self._apply_state(state, text)
          except queue.Empty:
              pass
          self._root.after(25, self._poll_queue)
      ```
    - Verify idle CPU drops to < 0.3%.
  - `tools.py`:
    - In `run_terminal_command`, inspect the command for destructive patterns (`rmdir /s`, `del /f /q`, `format`, `Remove-Item -Recurse -Force`).
    - Add explicit timeouts to all web scraping and file-walking tools.
- **Verification Gate**: Verify HUD updates smoothly during listening, thinking, tool running, and speaking.

---

### Phase 7: Deterministic Test Suite & Final Acceptance
*Objective: Prove correctness, zero regressions, and measurable performance improvements.*

- **Tasks**:
  1. Execute regression suite: verify all baseline tests collected in Phase 0 pass without error.
  2. Implement `test_streaming.py`:
     - Test sentence boundary splitting, abbreviation preservation, and decimal handling.
     - Test Ollama chunk parsing with mock `ChatResponse` objects.
     - Test tool argument suppression during streaming.
  3. Implement `test_audio_pipeline.py`:
     - Test push-to-talk press and release logic with mocked `sounddevice` streams.
     - Test cancellation and queue clearing.
  4. Run `benchmark_pipeline.py` and output `benchmarks/final_report.json`.
  5. Generate a side-by-side comparison table of Phase 0 baseline vs Phase 7 results.

---

## 6. Risks & Rollback Matrix

| Component | Risk | Prevention & Mitigation | Rollback Action |
| :--- | :--- | :--- | :--- |
| **CUDA Discovery** | Incompatible DLLs across environments | Dynamic search for cuBLAS + cuDNN + forward-pass warm-up with automatic CPU fallback | Set `WHISPER_DEVICE = "cpu"` in `config.py` |
| **Push-to-Talk** | Stuck recording state if key-up is missed | Watchdog timer (`max_hold_sec = 30.0`) and 350 ms VAD tap fallback | Revert hotkey handler in `agent.py` |
| **Ollama Streaming** | Tool JSON leaks into spoken audio | Strict inspection of `chunk.message.tool_calls` before queuing text | Disable streaming via `STREAMING_TTS = False` |
| **TTS Memory Decoding** | Audio glitches on corrupt MP3 chunk | Buffer complete MP3 frames or fallback to Piper PCM | Set `TTS_ENGINE = "pyttsx3"` in `config.py` |
| **VRAM Contention** | System memory pressure if other apps open | Context size reduction to 2048; dynamic STT fallback to `base` | Set `WHISPER_MODEL = "base"` in `config.py` |

---

## 7. Acceptance Criteria Checklist

- [ ] **Regression Invariant**: All tests collected in Phase 0 continue to pass cleanly without regressions.
- [ ] **STT Accuracy**: Whisper `small` successfully executes on CUDA with greedy decoding (`beam_size=1`) and transcribes developer terms with > 95% accuracy.
- [ ] **Capture Latency**: Push-to-talk key release stops capture within 30 ms (0 ms silence wait).
- [ ] **Class A Latency**: Direct OS commands achieve p50 < 850 ms, p95 < 1,300 ms.
- [ ] **Class B Latency**: Conversational QA achieves Time-To-First-Spoken-Word (TTFSW) p50 < 1,100 ms, p95 < 1,600 ms.
- [ ] **Streaming Correctness**: Ollama chunks stream via `chunk.message.content`; tool arguments and `<think>` blocks are never spoken aloud.
- [ ] **TTS Optimization**: Edge-TTS operates in-memory without creating temporary files on disk; offline fallback (Piper or SAPI5) works cleanly.
- [ ] **VRAM & Resource Control**: Total GPU VRAM usage stays under 5.5 GB; HUD idle CPU usage stays under 0.3%.
