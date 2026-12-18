# DeepSeek V4.1 Flash Free Builder Prompt: Ira Voice Assistant Optimization

> **Target Agent**: DeepSeek V4.1 Flash Free (via OpenCode)  
> **Role**: Expert Python Systems & Speech Performance Engineer  
> **Repository Root:** `.` (Windows 11, Python 3.11+ in `.venv`)  
> **Reference Document:** Read `IMPLEMENTATION_PLAN.md` from the current project root before executing.  
> **Execution Constraint:** Work phase-by-phase in small, reviewable increments. Run tests after each phase. Execute Phase 0 only, then STOP and report the results. Do not proceed to Phase 1 until the user explicitly authorizes it.

---

## 1. Operating Rules & Engineering Principles

1. **Phase 0 Stop-and-Wait Gate**: You must execute Phase 0 first, compile a structured diagnostic and baseline report, and stop. Wait for explicit user authorization before writing any Phase 1 code.
2. **Independent Verification**: Inspect the actual source code and runtime environment independently. Never accept estimates or reported figures as facts without verifying them on the live system.
3. **Verified Test Count & Regression Invariant**: Run `pytest --collect-only -q` to determine the exact number of baseline tests (reported: 115 tests in `test_tools.py`). Run the suite and record the actual collected count. All collected tests must pass as an invariant throughout all phases.
4. **No Hardcoded User Paths**: Never hardcode user-specific paths (e.g. `C:\Users\divya\...`). Discover environment paths dynamically using `sys.prefix`, `site.getsitepackages()`, or environment variables.
5. **Separate Verified Results from Estimates**: In your reports, distinguish:
   - (a) Verified Baselines (empirically measured in Phase 0).
   - (b) Engineering Targets (primary design goals).
   - (c) Stretch Goals (maximum theoretical bounds).

---

## 2. Phase-by-Phase Implementation Instructions

### Phase 0: Baseline Verification & Environment Diagnostic (MANDATORY STOP GATE)

> [!IMPORTANT]
> **Execute Phase 0 only, compile the diagnostic report, and STOP.** Do not proceed to Phase 1 without explicit authorization.

#### 0.1 Test Suite Collection & Execution
Run pytest collection and record the exact number of passing tests:
```powershell
.\.venv\Scripts\pytest.exe --collect-only -q
.\.venv\Scripts\pytest.exe test_tools.py -q
```
Record the exact count of collected tests and verify 100% pass rate.

#### 0.2 Environment & Hardware Diagnostic
Run commands to inspect the live environment:
```powershell
ollama list
ollama ps
nvidia-smi --query-gpu=memory.total,memory.used,memory.free --format=csv
.\.venv\Scripts\python.exe -c "import sys, site; print('sys.prefix:', sys.prefix); print('site-packages:', site.getsitepackages())"
```
Check if cuBLAS and cuDNN libraries exist within the active Python environment or CUDA Toolkit.

#### 0.3 Baseline Benchmark Execution
Create and run a baseline benchmark script `benchmark_pipeline.py` to record unoptimized timings for:
- Speech capture end to transcription complete (current `base.en`, `beam_size=5`).
- Ollama non-streaming generation latency (`qwen2.5:7b`).
- Edge TTS synthesis to first audio sample.
- End-to-end latency across representative test utterances:
  - Class A: Direct OS action ("open notepad").
  - Class B: Conversational QA ("What time is it?").
  - Class C: Multi-step tool ("search the web for python news").
Save results to `benchmarks/baseline_report.json`.

#### 0.4 Phase 0 Report Format
Present a report containing:
- Exact test collection count and verification status.
- GPU VRAM allocation and current Ollama processor assignment (GPU vs CPU offload %).
- Measured baseline latencies for Class A, B, and C.
- **STOP and request authorization to begin Phase 1.**

---

### Phase 1: Robust CUDA Discovery & STT Engine Hardening

**Goal**: Enable reliable CUDA float16 execution for Faster-Whisper, eliminate runtime DLL crashes, upgrade to `small` multilingual model, and unblock audio feedback beeps.

#### 1.1 Update `config.py`
- Set `WHISPER_MODEL = "small"`.
- Set `WHISPER_BEAM_SIZE = 1` (greedy decoding for real-time responsiveness).
- Set `WHISPER_LANGUAGE = None` (auto-detect language; do not hardcode `"en"`).
- Add `WHISPER_INITIAL_PROMPT = "Ira, Windows, VS Code, PowerShell, Terminal, Chrome, YouTube, GitHub, Python, system control."`.

#### 1.2 CUDA & cuDNN Discovery in `audio.py`
In `audio.py`, implement dynamic CUDA and cuDNN library discovery *before* importing `ctranslate2` or `faster_whisper`:
```python
import os
import sys
import site
from pathlib import Path

_DLL_HANDLES = []  # CRITICAL: Keep persistent references to prevent garbage collection!

def setup_cuda_dll_paths() -> None:
    """Discovers and injects compatible CUDA cuBLAS and cuDNN DLL paths dynamically."""
    if sys.platform != "win32":
        return

    search_dirs = [
        # Active virtualenv or python site-packages
        Path(sys.prefix) / "Lib" / "site-packages" / "torch" / "lib",
    ]
    for sp in site.getsitepackages():
        search_dirs.append(Path(sp) / "torch" / "lib")
    cuda_path = os.environ.get("CUDA_PATH")
    if cuda_path:
        search_dirs.append(Path(cuda_path) / "bin")

    for directory in search_dirs:
        # Validate that BOTH cuBLAS and cuDNN libraries are present
        has_cublas = (directory / "cublas64_12.dll").exists() or (directory / "cublas64_11.dll").exists()
        has_cudnn = (directory / "cudnn64_9.dll").exists() or (directory / "cudnn64_8.dll").exists()

        if directory.is_dir() and has_cublas and has_cudnn:
            try:
                handle = os.add_dll_directory(str(directory))
                _DLL_HANDLES.append(handle)  # Retain reference!
            except (AttributeError, OSError):
                pass
            os.environ["PATH"] = str(directory) + os.pathsep + os.environ.get("PATH", "")
            logger.info(f"Loaded verified CUDA & cuDNN runtime libraries from: {directory}")
            break

setup_cuda_dll_paths()
```

#### 1.3 Active Forward-Pass Warmup & CPU Fallback in `audio.py`
In `WhisperTranscriber._load_model()`:
- Do not consider configuration valid merely because files exist. Execute a warm-up dummy forward pass:
  ```python
  dummy = np.zeros(1600, dtype=np.float32)  # 0.1s dummy audio
  list(self.model.transcribe(dummy, beam_size=1)[0])
  ```
- If a `RuntimeError` or `OSError` occurs during this forward pass, catch it immediately, log the diagnostic, and instantiate `WhisperModel(self.model_size, device="cpu", compute_type="int8")`.

#### 1.4 Decoding Parameters in `WhisperTranscriber.transcribe()`
- Use:
  ```python
  segments, info = self.model.transcribe(
      audio_data,
      beam_size=getattr(config, "WHISPER_BEAM_SIZE", 1),
      language=getattr(config, "WHISPER_LANGUAGE", None),
      initial_prompt=getattr(config, "WHISPER_INITIAL_PROMPT", None),
      vad_filter=True,
      vad_parameters=dict(min_silence_duration_ms=300),
  )
  ```

#### 1.5 Non-Blocking Audio Beeps
In `play_feedback_beep()` and `play_toggle_beep()`, execute `winsound.Beep()` inside a lightweight daemon thread so audio capture starts and ends with zero latency.

*Phase 1 Verification Gate*:
- Run `pytest test_tools.py -q` (all collected baseline tests must pass).
- Verify `WhisperTranscriber` transcribes on CUDA in < 250 ms without crashing.

---

### Phase 2: True Push-to-Talk & Fast Audio Capture

**Goal**: Terminate audio recording immediately when Alt+S is released (0 ms silence wait), provide 350 ms VAD for tap mode, and remove the 5.0s lockout.

#### 2.1 Refactor `AudioRecorder.record_push_to_talk()` in `audio.py`
Refactor `record_push_to_talk`:
1. Distinguish between hold and tap using `tap_threshold = 0.25` (250 ms):
   - **Hold Mode**: If the user holds the hotkey past 250 ms, poll `check_key_pressed_fn()` every 15 ms. The instant `key_down` becomes `False`, **exit the recording loop immediately** (0 ms silence wait).
   - **Tap Mode**: If the user tapped the key (< 250 ms), switch to VAD silence monitoring: terminate as soon as audio energy stays below silence threshold for `silence_duration = 0.35` (350 ms).
   - **Watchdog Timeout**: Add `max_hold_sec = 30.0` to terminate capture if a key-up event is dropped by the OS, preventing stuck recording states.
2. Remove the hardcoded `tap_duration_sec: float = 5.0` seconds.

#### 2.2 Wire Push-to-Talk in `agent.py`
In `agent.py`:
- Replace the continuous `record_until_silence()` loop in `_continuous_session_worker()` with `record_push_to_talk(self.check_hotkey_pressed)`.
- Ensure hotkey listener captures state transitions cleanly.

*Phase 2 Verification Gate*:
- Run `pytest test_tools.py -q`.
- Unit test verifying push-to-talk release stops capture within 30 ms.

---

### Phase 3: Ollama Python Client Streaming, Tool Isolation & Pipelining

**Goal**: Stream tokens using the real `ollama 0.6.3` API, strip internal reasoning, isolate tool calls completely, and pipeline Sentence 1 to TTS.

#### 3.1 Ollama 0.6.3 API Alignment
- `client.chat(stream=True)` yields `ollama._types.ChatResponse` objects.
- Access `chunk.message.content` for partial text.
- Inspect `chunk.message.tool_calls` for structured tool requests.
- Completion is signaled by `chunk.done == True`.
- Strip `chunk.message.thinking` or `<think>...</think>` tags completely.

#### 3.2 Speech Gating & Tool Isolation Rule
> [!CRITICAL]
> **Do not stream user-facing speech from a tool-enabled response until the implementation can safely establish that the content is a final, user-facing answer.**
- If `chunk.message.tool_calls` is detected or if tool execution is underway:
  - **Completely suppress speech output.** Do NOT feed partial tool arguments, JSON strings, or intermediate reasoning to TTS.
  - Buffer the tool request, display the tool name in the HUD (`self.hud.running_tool(fn_name)`), execute the tool via `execute_tool()`, and feed the result back to Ollama.
  - Only stream speech once the follow-up conversational summary is generated.

#### 3.3 Implement `StreamingSentenceParser` in `agent.py`
Create a helper class `StreamingSentenceParser`:
- Accumulate incoming `chunk.message.content` text.
- Strip out any `<think>...</think>` content.
- Identify complete sentence boundaries using regex `(?<=[.!?])\s+|\n+`.
- **Abbreviation Protection**: Do not split on common abbreviations (`Mr.`, `Dr.`, `e.g.`, `etc.`, `i.e.`) or decimal numbers (`$3.50`, `v2.5`).
- If tool calls are not active, yield complete sentence clauses as soon as they are ready.

#### 3.4 Pipelined First-Sentence Synthesis
- In `process_user_query()`:
  - As soon as Sentence 1 is yielded by `StreamingSentenceParser`, pass it immediately to `tts.speak(sentence, streaming=True)`.
  - Concurrently continue streaming subsequent tokens from the Ollama generator for Sentence 2+.

*Phase 3 Verification Gate*:
- Run `pytest test_tools.py -q`.
- Unit tests verifying `StreamingSentenceParser` does not split on abbreviations or decimal numbers.
- Verify tool calls never send raw JSON to `tts.speak()`.

---

### Phase 4: Tiered TTS with In-Memory / Streaming Output

**Goal**: Eliminate temporary MP3 files on disk, reduce first-speech synthesis delay, and provide an offline neural fallback.

#### 4.1 In-Memory Edge-TTS in `audio.py`
Refactor `_speak_with_edge_tts(text)` in `TextToSpeechService`:
1. Distinguish in-memory synthesis from true incremental streaming playback:
   - Stream audio bytes into memory via `edge_tts.Communicate.stream()`.
   - Maintain a persistent `asyncio` event loop running in the dedicated TTS worker thread (`self._loop.run_forever()`), eliminating `asyncio.run()` overhead.
   - Decode audio bytes in memory using `soundfile.read(io.BytesIO(buffer))` without creating disk files.
2. Benchmark first-audio latency and verify MP3 decoding integrity.

#### 4.2 Seamless Offline Fallback
1. If `_speak_with_edge_tts()` fails (due to network timeout or offline state), immediately route the sentence to local `PiperTTS` (if installed) or native `pyttsx3` (SAPI5).
2. The user should never experience silence or an unhandled crash because of internet connectivity issues.

#### 4.3 Instant Audio Cancellation
In `stop_speaking()`:
- Immediately call `sd.stop()`.
- Clear all queued items from `self._queue`.
- Cancel any pending synthesis tasks.

*Phase 4 Verification Gate*:
- Run `pytest test_tools.py -q`.
- Verify speech synthesis works without creating any temporary files on disk.

---

### Phase 5: VRAM Context Profiling & Model Warm Retention

**Goal**: Prevent cold-start delays, keep models warm in VRAM, and profile real GPU memory usage.

#### 5.1 Keep Models Warm in `bootstrap.py`
- In `unload_models()`:
  - Do NOT purge models with `keep_alive=0` on every session toggle!
  - Replace with `client.generate(model=model, keep_alive=getattr(config, "OLLAMA_KEEP_ALIVE", "15m"))`.
- Add an in-memory cache with a 60-second TTL for `is_server_reachable()` to eliminate redundant HTTP checks to `/api/tags`.

#### 5.2 Context Profiling in `config.py`
- Add `OLLAMA_NUM_CTX = 2048` and pass `options={"num_ctx": config.OLLAMA_NUM_CTX}` to `client.chat()`.
- Benchmark VRAM usage and CPU offload percentage via `ollama ps`:
  - Verify whether `num_ctx: 2048` achieves 100% GPU residency on this RTX 4050.
  - If 100% GPU residency is achieved, record the generation tokens/second improvement.

*Phase 5 Verification Gate*:
- Run `pytest test_tools.py -q`.
- Log `ollama ps` output showing processor assignment (target: 100% GPU).

---

### Phase 6: HUD Event-Driven Hardening & Command Safety

**Goal**: Eliminate idle CPU consumption and prevent dangerous tool execution.

#### 6.1 Event-Driven Tkinter in `hud.py`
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
- Verify idle CPU utilization of the assistant process drops to < 0.3%.

#### 6.2 Destructive Action Confirmation in `tools.py`
- In `run_terminal_command`, inspect the command for destructive patterns (`rmdir /s`, `del /f /q`, `format`, `Remove-Item -Recurse -Force`).
- If a destructive pattern is detected, require explicit confirmation or return an informative safety error unless explicitly authorized.

*Phase 6 Verification Gate*:
- Run `pytest test_tools.py -q`.
- Verify the HUD responds smoothly and does not consume CPU when idle.

---

### Phase 7: Deterministic Test Suite & Final Acceptance

**Goal**: Prove correctness, zero regressions, and measurable performance improvements.

#### 7.1 Regression Suite
- Run the full test suite:
  ```powershell
  .\.venv\Scripts\pytest.exe test_tools.py -v
  ```
  **Hard Requirement**: All tests collected in Phase 0 MUST pass without regressions.

#### 7.2 New Automated Unit Tests
- Create `test_streaming.py`:
  - Unit tests for `StreamingSentenceParser` with normal sentences, multi-sentence streams, abbreviations, and decimal numbers.
  - Mock tests verifying tool arguments and `<think>` blocks are never spoken.
- Create `test_audio_pipeline.py`:
  - Unit tests for push-to-talk press and release logic with mocked `sounddevice` streams.
  - Test speech cancellation and queue clearing.

#### 7.3 Reproducible Benchmark Verification
- Run `benchmark_pipeline.py` and output `benchmarks/final_report.json`.
- Compare Phase 0 baseline vs Phase 7 results across:
  - Class A (Direct OS Actions): Target p50 < 850 ms, p95 < 1,300 ms.
  - Class B (Conversational QA): TTFSW Target p50 < 1,100 ms, p95 < 1,600 ms.
  - STT Accuracy: WER < 4.0% on developer vocabulary.
  - VRAM: < 5.5 GB total usage with 0% CPU offload.

---

## 3. Builder Agent Self-Check & Deliverables Checklist

When executing this prompt in OpenCode, DeepSeek must:
- [ ] **STOP after Phase 0**: Present Phase 0 baseline measurements and wait for explicit user approval before proceeding to Phase 1.
- [ ] Execute Phase 1 through Phase 6 in separate, reviewable increments.
- [ ] Run `pytest` after each phase and confirm all collected baseline tests pass.
- [ ] Ensure `_DLL_HANDLES` retains persistent references for CUDA and cuDNN discovery.
- [ ] Align with `ollama 0.6.3` API (`chunk.message.content`, `chunk.done`).
- [ ] Never speak raw tool JSON or `<think>` tags aloud.
- [ ] Completely suppress speech during tool generation until final summary is ready.
- [ ] Preserve all existing tool behaviors and safety rules.
- [ ] Produce a verified before-and-after benchmark summary report.
