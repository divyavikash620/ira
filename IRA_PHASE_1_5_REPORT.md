# IRA 2.0 — Phase 1.5 Report: Natural Intelligence and Real-World Reliability

**Date:** 2026-12-01  
**Baseline:** IRA 2.0 Phase 1 (334-test suite; recoverable pre-Phase-1.5 checkpoint in [`checkpoints/pre_phase1_5_checkpoint.zip`](file:///c:/Users/divya/Desktop/ira/checkpoints/pre_phase1_5_checkpoint.zip))  
**Hardware / Environment:** Windows 11 Home, Intel Core i7-13620H, NVIDIA RTX 4050 Laptop GPU (6 GB VRAM), 16 GB RAM, Python 3.11.9 ([`.venv`](file:///c:/Users/divya/Desktop/ira/.venv)), Faster-Whisper `small` (CUDA `int8_float16`), Ollama `qwen2.5:3b` + `moondream`

---

## 1. Root Causes of Actual User-Reported Failures

Forensic inspection of [`logs/ira.log`](file:///c:/Users/divya/Desktop/ira/logs/ira.log) traced every failed or partial interactive test across Whisper STT, intent routing, `qwen2.5:3b` reasoning, Win32/UIA tooling, and TTS playback:

| Live User Test | Logged Outcome | Traced Root Cause(s) in Code / Logs |
|---|---|---|
| **5–6. Maximize / Minimize this window** (`22:10:52`, `22:11:04`) | **FAIL** | (1) Whisper misheard phrase phonetics (`"Maximize is not bad Windows."`, `"Maximize the current hodpad window."`); (2) `qwen2.5:3b` emitted `tool_calls=0` and hallucinated `"TextEdit is maximized"`; (3) [`jarvis_features.py`](file:///c:/Users/divya/Desktop/ira/jarvis_features.py) `window_control` with empty `target` lacked Win32 `IsZoomed`/`IsIconic` verification; (4) [`hud.py`](file:///c:/Users/divya/Desktop/ira/hud.py) lacked `WS_EX_NOACTIVATE` and HWND exclusion, risking focus interference with [`windows_apps.py`](file:///c:/Users/divya/Desktop/ira/windows_apps.py). |
| **7. Open my Downloads folder** (`22:11:45`) | **FAIL** | [`config.py`](file:///c:/Users/divya/Desktop/ira/config.py) left `WHISPER_LANGUAGE=None`; auto-detection picked `'ml'` (prob=0.52), producing `'OPPAN my downloads folder.'` followed by Indic script noise (5.2s). `FastIntentRouter` missed `'OPPAN'`, and `qwen2.5:3b` returned `tool_calls=0`, hallucinating `"Your downloads folder is opened in File Explorer."` |
| **8. Open the FileHandling folder on my desktop** (`22:12:10`) | **FAIL** | `open_user_folder(folder='the file handling folder on my desktop')` failed (`NOT_FOUND`) because `resolve_user_folder` in [`windows_apps.py`](file:///c:/Users/divya/Desktop/ira/windows_apps.py) did not strip leading `"the "` / trailing `" folder"` inside `<sub_name> on <root>` and did not fold whitespace (`"file handling"` vs `FileHandling`). |
| **2. Open Chrome (two profiles visible)** (`22:09:28–22:09:51`) | **PARTIAL** | Local Chrome `Local State` defines 2 profiles (`Default` -> `Divya Vikash`/`Your Chrome`, `Profile 1` -> `Trevor`). No UI Automation layer existed, so `"Open Trevor here"` routed to `open_application(app_name='trevor here')` (`NOT_FOUND`), and `"Open Chrome in guest mode"` reached `qwen2.5:3b` which hallucinated `tool_calls=0`. |
| **11. Tell me what is on my screen** (`22:13:43–22:14:19`) | **PARTIAL** | `analyze_screen()` hit the 15.0s `ACTION_TIMEOUT_SEC` twice while Ollama cold-swapped `qwen2.5:3b` and `moondream` in 6 GB VRAM, before finishing at 35.9s with generic ungrounded vision output (no Win32/UIA element context). |
| **13. Tell me a long story / cancellation** (`22:15:46–22:16:02`) | **FAIL** | `SYSTEM_PROMPT` forced 1–2 sentences and all 30+ tool schemas were sent, so the model asked `"Would you like to hear a random one?"`. Replying `"Anything."` caused `qwen2.5:3b` to emit `run_terminal_command` (blocked by `DISABLED_BY_POLICY`). Meanwhile [`audio.py`](file:///c:/Users/divya/Desktop/ira/audio.py) `TextToSpeechService.speak()` never cleared `self._cancel_speech` on a new utterance, silently dropping subsequent speech after cancellation. |
| **9. Find latest PDF (efficiency defect)** (`22:12:37–42`) | **PASS (looping)** | Although the answer succeeded, `qwen2.5:3b` executed 5 identical `list_directory` calls before answering because there was no duplicate read-only loop breaker and all tool schemas were sent unfiltered. |

---

## 2. Fixes Implemented

1. **Non-Activating HUD & Win32 Window Control ([`hud.py`](file:///c:/Users/divya/Desktop/ira/hud.py), [`windows_apps.py`](file:///c:/Users/divya/Desktop/ira/windows_apps.py), [`jarvis_features.py`](file:///c:/Users/divya/Desktop/ira/jarvis_features.py))**:
   - Applied Win32 `WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW` in [`hud.py`](file:///c:/Users/divya/Desktop/ira/hud.py) and registered the HUD HWND via `windows_apps.register_assistant_hwnd(hwnd)`.
   - Added `get_target_foreground_window(exclude_ira=True)` to skip IRA's own HUD/overlay HWNDs and fall back to the highest Z-order non-minimized user window.
   - Rewrote the empty-target `minimize` / `maximize` / `restore` path in `jarvis_features.window_control` to target `get_target_foreground_window(exclude_ira=True)` via `_apply_win32_window_state`, using `ShowWindow` + `PostMessageW(WM_SYSCOMMAND)` fallback and verifying `IsIconic` / `IsZoomed` before claiming `"success"`.
2. **Space/Case-Folded Folder & Ambiguity Resolution ([`windows_apps.py`](file:///c:/Users/divya/Desktop/ira/windows_apps.py), [`jarvis_features.py`](file:///c:/Users/divya/Desktop/ira/jarvis_features.py))**:
   - Upgraded `resolve_user_folder_detailed()` and `open_user_folder()` with article/suffix normalization (`"the file handling folder on my desktop"` -> `Desktop\FileHandling`), whitespace/hyphen folding (`_fold_name`), confidence-gated fuzzy matching, SQLite `folder_alias:*` lookup, and explicit `AMBIGUOUS_TARGET` candidate reporting.
3. **Whisper English Default, Custom Vocabulary Bias & Noise Filtering ([`config.py`](file:///c:/Users/divya/Desktop/ira/config.py), [`audio.py`](file:///c:/Users/divya/Desktop/ira/audio.py), [`agent.py`](file:///c:/Users/divya/Desktop/ira/agent.py))**:
   - Set `WHISPER_LANGUAGE="en"` by default (`"auto"` / `""` sets `None` for multilingual mode), added dynamic vocabulary injection (`set_dynamic_vocab`), and added `transcribe_detailed()` filtering ultra-short audio (`< 0.25s`), punctuation-only transcripts, and low-confidence / high-`no_speech_prob` noise bursts.
4. **Vision Timeout & UIA Screen Grounding ([`config.py`](file:///c:/Users/divya/Desktop/ira/config.py), [`tools.py`](file:///c:/Users/divya/Desktop/ira/tools.py), [`agent.py`](file:///c:/Users/divya/Desktop/ira/agent.py))**:
   - Added `VISION_TIMEOUT_SEC=25.0` and enforced it for `analyze_screen` in `agent.execute_tool()`.
   - Enriched `tools.analyze_screen()` with compact active-window + `ui_perception.inspect_active_window_ui` control names for both visual `moondream` prompts and non-visual partial fallbacks (preserving `status="partial"` / `is_visual=False`).
5. **Story Streaming, Post-Cancel TTS Recovery & Read-Only Loop Breaker ([`audio.py`](file:///c:/Users/divya/Desktop/ira/audio.py), [`agent.py`](file:///c:/Users/divya/Desktop/ira/agent.py))**:
   - Cleared `self._cancel_speech.clear()` cleanly at the start of `TextToSpeechService.speak()` and cancelled `_active_edge_future` safely inside `stop_speaking()`.
   - Enabled `skip_tools=True` (`tools_schema=None`, `num_predict=450`) and chunk-by-chunk `StreamingSentenceParser` streaming for story/creative prompts, and added `executed_readonly_cache` in `agent.process_user_query()` to stop redundant static read-only repeats.
   - Masked typed text length in `execute_tool` logs (`<N chars>`) and redacted secrets across NLU and STT logs.

---

## 3. Updated Architecture

```mermaid
flowchart TD
    Voice["Voice (Alt+S / Hey Ira) or Text CLI"] --> Whisper["WhisperTranscriber (en default, dynamic vocab, noise gate)"]
    Voice --> Cancel["Alt+Esc / Voice Cancel"]
    Cancel --> TaskMgr["TaskManager & CancellationToken"]

    Whisper --> NLU["NaturalLanguageUnderstander (nlu.py)"]
    NLU -->|"Protect Quoted/Dictated Spans"| Repair["Command ASR Repair + Alias Substitution"]
    Repair --> Ctx["WorkingMemory (session_context.py) + SQLite Preferences (memory.py)"]

    Ctx -->|"Cancel / Clarify"| Reply["Immediate Honest Reply / Abort"]
    Ctx -->|"Unambiguous Direct Tool"| Dispatch["execute_tool (Contract, Schema Validation, Policy, Serial Lock)"]
    Ctx -->|"Story / Casual Chat (skip_tools=True)"| Stream["Ollama / Cloud LLM (tools_schema=None) -> StreamingSentenceParser"]
    Ctx -->|"Compound / Multi-Step -> Focused tool_group"| LLM["LLM ReAct Loop + Duplicate Read-Only Loop Breaker"]

    LLM --> Dispatch
    Dispatch --> UIA["ui_perception.py (pywinauto UIA & Chrome Profiles)"]
    Dispatch --> OS["windows_apps.py / tools.py / jarvis_features.py"]
    UIA --> Result["ToolResult + WorkingMemory Sync"]
    OS --> Result
    Result --> TTS["Tiered TTS (_cancel_speech reset per utterance) + WS_EX_NOACTIVATE HUD"]
```

---

## 4. New Intent-Resolution and Context Mechanisms

- **[`nlu.py`](file:///c:/Users/divya/Desktop/ira/nlu.py) (`NaturalLanguageUnderstander`, `InterpretationResult`)**:
  - `extract_protected_literal_spans` / `restore_protected_literal_spans` isolates quoted text, dictation payloads (`type ...`), file paths, and URLs BEFORE command ASR repair so `"Open Notepad and type oppan hodpad"` keeps `"oppan hodpad"` untouched while `"Oppan my downloads folder"` normalizes to `"open my downloads folder"`.
  - Resolves conversational paraphrases (`"Make this window bigger"`, `"Shrink the window"`, `"Pull up Chrome"`, `"Open an application called xyz123"`), context corrections (`"No, I meant chrome"`), story requests/follow-ups (`"Tell me a long story"`, `"Anything"` after story offer), and ambiguities (`is_ambiguous=True` with options instead of guessing).
  - Classifies prompts into focused domain groups (`window_app`, `files`, `ui_chrome`, `memory_prefs`, `web_media`, `system`, `conversation`) via `tool_group` and `skip_tools` so `agent._select_tools_for_group()` sends 8–11 relevant schemas instead of 34 on turn 0.
- **[`session_context.py`](file:///c:/Users/divya/Desktop/ira/session_context.py) (`WorkingMemory`, `ClarificationState`, `UIObservation`)**:
  - Thread-safe session memory tracking `last_active_app`, `last_active_window`, `previous_window`, `last_opened_folder`, `last_opened_file`, `last_chrome_profile`, `chrome_profiles_visible`, `last_action`, and `pending_clarification`.
  - `UIObservation` automatically invalidates cached UIA element snapshots whenever `window_hwnd` changes (`get_valid_ui_elements`) or TTL (`25s`) expires.

---

## 5. Personalization Implementation

- Extended [`memory.py`](file:///c:/Users/divya/Desktop/ira/memory.py) with an SQLite `preferences` table (`key`, `category`, `value`, `source`, `updated_at`), CRUD helpers (`set_preference`, `get_preference`, `list_preferences`, `delete_preference`, `get_profile_summary`), and `get_db_path()` synchronized dynamically with `config.MEMORY_DB_PATH` while keeping existing `memories`, `tasks`, `reminders`, and user data in `ira_memory.db` intact.
- Exposed [`jarvis_features.py`](file:///c:/Users/divya/Desktop/ira/jarvis_features.py) `manage_preferences` tool governed by [`safety_policy.py`](file:///c:/Users/divya/Desktop/ira/safety_policy.py) (`READ_ONLY` for `get`/`list`/`summary`, `REVERSIBLE_DESKTOP` for single-key `set`/`delete`, `HIGH_RISK` for `clear`).
- Enforced `_is_sensitive_preference()` blocking any preference key or value containing `password`, `passwd`, `pwd`, `cookie`, `cookies`, `credential`, `api_key`, `access_token`, `refresh_token`, `client_secret`, `private_key`, `ssn`, `credit_card`, `passcode`, `banking_pin`, `pin`, `otp`, `token`, `secret`, `cvv`, or detected secret prefixes (`redact_sensitive_text`).
- `agent._refresh_whisper_vocab()` injects non-sensitive saved aliases and local Chrome profile display names into Whisper's `initial_prompt`.

---

## 6. Chrome Profile Handling

- [`ui_perception.py`](file:///c:/Users/divya/Desktop/ira/ui_perception.py) reads non-sensitive profile metadata (`profile_dir`, `display_name`, `shortcut_name`, `label`) from `%LOCALAPPDATA%\Google\Chrome\User Data\Local State` (`get_chrome_profiles`), omitting account emails (`user_name`) from returned metadata.
- Added `find_chrome_profile_picker_window()`, `_resolve_profile_record()` (checking exact directory names `'Default'` / `'Profile N'` before ordinals `'first'` / `'second'`, and blocking bare generic words like `'chrome'` from matching `'Your Chrome'`), and `select_chrome_profile(selector)` supporting:
  1. **Live UIA Profile Picker Click**: Uses `pywinauto` UIA (`Desktop(backend="uia")`) to locate and invoke the profile button/card in `"Who's using Chrome?"` without guessing ties (`AMBIGUOUS_TARGET`).
  2. **Chrome Supported CLI `--profile-directory=<dir>` & `--guest`**: Validated strictly against `Default` / `Profile \d+` and `shell=False` when the picker window is absent or explicitly requested (`"Open Chrome in guest mode"`).
- Upgraded `tools.open_application("chrome")`: automatically launches with `--profile-directory` when `preferred_chrome_profile` is saved, or detects the multi-profile picker post-launch, sets `chrome_profile_picker_visible=True`, populates `WorkingMemory`, and speaks the visible profile choices so `"Open the first one"`, `"Open Trevor here"`, `"Open the other one"`, and `"Use this profile by default"` all work in sequence.

---

## 7. Local LLM Benchmark Results

Reproducible benchmark executed on local `qwen2.5:3b` via [`benchmark_phase1_5.py`](file:///c:/Users/divya/Desktop/ira/benchmark_phase1_5.py) (`--live`) saved in [`benchmarks/phase1_5_benchmark.json`](file:///c:/Users/divya/Desktop/ira/benchmarks/phase1_5_benchmark.json) (no unauthorized models pulled; `moondream:latest` and `qwen2.5:3b` remain the only local models):

### A. 70-Prompt NLU & Hybrid Routing Benchmark

- **Total prompts:** 70 (paraphrases, Whisper ASR slips, context follow-ups, compound/protected-literal commands, story/cancel, ambiguity/edge cases)
- **Passed:** **70 / 70 (`100.0%` accuracy)** — exceeds `>= 90%` unambiguous target
- **Average latency:** **`5.384 ms`** per query

### B. Live Local Ollama `qwen2.5:3b` Comparison (Baseline Unfiltered 34 Schemas vs Phase 1.5 Focused Schemas)

| Prompt | Baseline Schemas / Tool(s) | Baseline ms | Baseline Hit | Phase 1.5 Schemas / Tool(s) | Phase 1.5 ms | Phase 1.5 Hit |
|---|---|---:|---|---|---:|---|
| Open Notepad and type Hello IRA | 34 / `ui_click` | 9141.6 *(cold load)* | No | 11 / `open_application`, `type_text` | 1638.0 | Yes |
| Find the latest PDF in my downloads folder | 34 / `list_directory` | 1381.0 | Yes | 10 / `list_directory` | 1412.3 | Yes |
| Tell me a short story about the moon | 34 / `[]` | 768.3 | Yes | 0 (`skip_tools`) / `[]` | 2293.6 *(full story)* | Yes |
| Open FileHandling on my desktop | 34 / `open_user_folder` | 1199.4 | Yes | 10 / `open_user_folder` | 1327.3 | Yes |
| Select the second Chrome profile | 34 / `select_chrome_profile` | 1109.9 | Yes | 10 / `select_chrome_profile` | 1056.2 | Yes |
| What do you remember about me? | 34 / `manage_preferences` | 935.6 | Yes | 8 / `recall_memory` | 955.0 | Yes |
| **Aggregate (`n=6` paired probes)** | **34 schemas** | **2422.6 ms avg** | **83.3% (5/6)** | **0–11 schemas** | **1447.1 ms avg** | **100.0% (6/6)** |

*Note on VRAM measurement:* `ollama_ps` in [`benchmarks/phase1_5_benchmark.json`](file:///c:/Users/divya/Desktop/ira/benchmarks/phase1_5_benchmark.json) recorded an empty row because `ag.stop()` cleanly unloaded `qwen2.5:3b` and `moondream` (`keep_alive=0`) immediately before `_sample_ollama_ps()` executed. Retaining `qwen2.5:3b` (versus larger 7B/8B/Qwen3 alternatives requiring >4.8 GB VRAM alongside Faster-Whisper `small` CUDA on 6 GB VRAM RTX 4050) avoids CPU offload and vision-swap OOMs; no larger model was downloaded.

---

## 8. Automated Regression Results

Executed full test suite after final Python edits (`.\.venv\Scripts\pytest.exe -q --tb=short`): **357 passed in 68.77s** (0 failures, 0 errors, 0 skipped):

| Test File | Collected / Passed | Scope Covered |
|---|---:|---|
| [`test_tools.py`](file:///c:/Users/divya/Desktop/ira/test_tools.py) | 115 | Core OS tools, 20-tool schema integrity, app launching, multi-turn cap, streaming & ReAct |
| [`test_acceptance.py`](file:///c:/Users/divya/Desktop/ira/test_acceptance.py) | 60 | Security policy, command inspection, process-tree cleanup, lifecycle & redaction |
| [`test_hud.py`](file:///c:/Users/divya/Desktop/ira/test_hud.py) | 40 | Tkinter HUD queuing, threading, preview formatting |
| [`test_phase1_foundation.py`](file:///c:/Users/divya/Desktop/ira/test_phase1_foundation.py) | 30 | Structured contracts, serialization locks, 1-to-1 tool history, cancellation, policy tiers |
| [`test_jarvis_features.py`](file:///c:/Users/divya/Desktop/ira/test_jarvis_features.py) | 26 | Wake-word extraction, AST math, reminders, fast router & window controls |
| [`test_streaming.py`](file:///c:/Users/divya/Desktop/ira/test_streaming.py) | 24 | Sentence streaming parser, `<think>` stripping, chunked speech gating |
| [`test_phase1_5.py`](file:///c:/Users/divya/Desktop/ira/test_phase1_5.py) | 23 | Phase 1.5 preferences/security, `FileHandling`, HUD HWND exclusion, Win32 max/min, NLU, UIA/Chrome profiles, Whisper noise filter, post-cancel TTS recovery, loop breaker, story streaming |
| [`test_model_memory.py`](file:///c:/Users/divya/Desktop/ira/test_model_memory.py) | 16 | Model retention/unload, Ollama bootstrapper, SQLite memory & tasks |
| [`test_tts.py`](file:///c:/Users/divya/Desktop/ira/test_tts.py) | 13 | Edge-TTS, Piper ONNX, and SAPI5 pyttsx3 tiered playback |
| [`test_push_to_talk.py`](file:///c:/Users/divya/Desktop/ira/test_push_to_talk.py) | 10 | Push-to-talk capture, tap vs hold VAD, barge-in logic |
| **Total Suite** | **357 / 357** | **100% pass after final `.py` edits** |

---

## 9. Live Versus Mocked Verification Evidence

| Check / Capability | Verification Type | Result / Evidence |
|---|---|---|
| Environment, Audio, CUDA STT, Piper/Edge TTS (`agent.py --doctor`) | **Live Hardware & Runtime** | Passed (`Python 3.11.9`, 17 mic inputs, 14 outputs, Faster-Whisper `small` CUDA `int8_float16` warmed in 8432ms, Piper `en_US-lessac-medium.onnx` exists=True, Edge-TTS 13536 bytes synthesized, `shell=False`, `cancel_hotkey=alt+esc`, Tkinter HUD available=True). |
| 70-prompt NLU/hybrid benchmark (`benchmark_phase1_5.py`) | **Live Python Module Run (Mocked FS/Profiles)** | Passed `70/70` (`100.0%`, avg `5.384 ms`). |
| Ollama `qwen2.5:3b` tool calling (`benchmark_phase1_5.py --live`) | **Live Ollama Server + Model Inference** | Passed `6/6` focused (`100.0%`, avg `1447.1 ms`) vs `5/6` unfiltered baseline (`83.3%`, avg `2422.6 ms`). |
| Full pytest regression suite (`357` tests) | **Automated Isolated/Mocked** | Passed `357/357` in `68.77s`; Win32 `IsZoomed`/`IsIconic`, `pywinauto` UIA `Desktop`, Chrome `Local State`, `Popen`, `os.startfile`, and Whisper segments mocked inside Session 0 CI. |
| Interactive Desktop GUI (live HWND focus, visual Chrome picker click, real Explorer launch, real mic `Alt+S` + `Alt+Esc`) | **Not Executed Here (Headless Session 0)** | Must be verified interactively in your unlocked Windows desktop session using [`verify_phase1_5_interactive.py`](file:///c:/Users/divya/Desktop/ira/verify_phase1_5_interactive.py). |

---

## 10. Before-and-After Response Examples

| Scenario | Before (Phase 1 Live Logs) | After (Phase 1.5 Pipeline) |
|---|---|---|
| `"Oppan my downloads folder."` | Whisper detected `'ml'` (`0.52`), LLM emitted `tool_calls=0` and falsely claimed `"Your downloads folder is opened in File Explorer."` | Whisper defaults to `'en'`; NLU repairs `oppan` -> `open`; `open_user_folder('downloads')` opens `Downloads` cleanly. |
| `"Open the FileHandling folder on my desktop"` | `open_user_folder` returned `NOT_FOUND`. | `resolve_user_folder_detailed` strips `"the "`/`" folder"` and folds spaces -> resolves and opens `Desktop\FileHandling`. |
| `"Maximize this window"` / `"Make this window bigger"` | Misheard `hodpad`; LLM hallucinated `"TextEdit is maximized"`. | Excluded HUD HWND via `WS_EX_NOACTIVATE`; NLU maps to `window_control(action='maximize', target='')`; Win32 `ShowWindow` + `IsZoomed` verifies real target window state. |
| `"Open Chrome"` -> `"Open Trevor here"` | Chrome opened profile picker; `"Open Trevor here"` failed with `NOT_FOUND` for app `'trevor here'`. | `open_application('chrome')` detects profile picker, lists profiles in speech/WorkingMemory; `select_chrome_profile('Trevor')` clicks picker card or launches `--profile-directory=Profile 1`. |
| `"Tell me a long story"` -> `Alt+Esc` -> `"What time is it?"` | Refused story (`"Would you like a random one?"`), `"Anything"` called `run_terminal_command`; cancel broke subsequent TTS. | `skip_tools=True` streams story sentences to TTS immediately; `Alt+Esc` aborts stream/TTS cleanly; `speak()` resets `_cancel_speech` so `"What time is it?"` speaks normally. |

---

## 11. Remaining Limitations

1. **Interactive Desktop GUI Coverage**: Live Win32 Explorer launches, live Chrome `"Who's using Chrome?"` UIA clicking against real browser rendering, and acoustic `Alt+S` microphone push-to-talk were not run in headless Session 0 and await interactive execution via `verify_phase1_5_interactive.py`.
2. **Half-Duplex Voice Interaction**: Full-duplex continuous acoustic echo cancellation / speaking-over-playback without pressing `Alt+S` or `Alt+Esc` is not implemented (barge-in occurs via hotkey press during playback).
3. **VRAM Cold-Swap Overhead for Vision**: Switching between `qwen2.5:3b` and `moondream` on 6 GB VRAM caused `35.9s` cold completion after two `15.0s` timeouts in `logs/ira.log`; `VISION_TIMEOUT_SEC=25.0` extends the per-tool allowance while UIA element lists provide fast structural screen context.
4. **Live `ollama ps` VRAM Figure**: Exact `qwen2.5:3b` MiB residency during active Phase 1.5 benchmark execution was not captured before teardown unload; re-running `ollama ps` during an active `--text` session will show live MiB allocation.

---

## 12. Exact Interactive Verification Commands

Run inside an **unlocked Windows 11 desktop session** from `c:\Users\divya\Desktop\ira`:

```powershell
# 1. Automated interactive GUI harness (Notepad max/min, Downloads, FileHandling, Chrome picker + profile, screen inspect, story stream + cancel recovery)
.\.venv\Scripts\python.exe verify_phase1_5_interactive.py --with-tts --chrome-profile "Trevor"

# 2. Launch full Push-to-Talk Voice Assistant + WS_EX_NOACTIVATE HUD + System Tray
.\.venv\Scripts\python.exe agent.py
```

Manual voice checks to speak once running (`Alt+S` to speak, `Alt+Esc` to cancel):
1. `"Open Notepad"` -> `"Maximize it"` -> `"Minimize it"` -> verify HUD does not steal focus and Notepad physically maximizes/minimizes.
2. `"Open my downloads folder"` -> `"Remember that this is my main downloads"` (or test Desktop folder: `"Open the file handling folder on my desktop"` -> `"Remember that this is my coding folder"` -> `"What do you remember about me?"`).
3. `"Open Chrome"` -> wait for picker prompt -> `"Open the first one"` or `"Open Trevor here"` -> `"Use this profile by default"` -> close Chrome -> `"Open my usual browser"` (verifies saved profile launches directly) -> `"Forget that preference"`.
4. `"Open Notepad and type oppan hodpad"` (verifies literal text stays `"oppan hodpad"` verbatim).
5. `"Tell me a long story about space"` -> press `Alt+Esc` mid-story -> press `Alt+S` and ask `"What time is it?"` (verifies cancellation stops story AND next spoken answer plays audibly).

---

## 13. Files Modified and Rollback Instructions

### New Files Created
- [`nlu.py`](file:///c:/Users/divya/Desktop/ira/nlu.py) — Conversational NLU, protected literal span extraction, command ASR repairs, ambiguity detection, and tool-group classification.
- [`session_context.py`](file:///c:/Users/divya/Desktop/ira/session_context.py) — Session `WorkingMemory`, `ClarificationState`, and HWND/TTL-invalidated `UIObservation`.
- [`ui_perception.py`](file:///c:/Users/divya/Desktop/ira/ui_perception.py) — Minimal Windows UI Automation layer (`pywinauto` UIA) and Chrome profile picker / `--profile-directory` workflow.
- [`test_phase1_5.py`](file:///c:/Users/divya/Desktop/ira/test_phase1_5.py) — 23 Phase 1.5 regression tests.
- [`benchmark_phase1_5.py`](file:///c:/Users/divya/Desktop/ira/benchmark_phase1_5.py) & [`benchmarks/phase1_5_benchmark.json`](file:///c:/Users/divya/Desktop/ira/benchmarks/phase1_5_benchmark.json) — Reproducible 70-prompt NLU + live Ollama benchmark.
- [`verify_phase1_5_interactive.py`](file:///c:/Users/divya/Desktop/ira/verify_phase1_5_interactive.py) — Unlocked-desktop interactive verification harness.
- [`IRA_PHASE_1_5_REPORT.md`](file:///c:/Users/divya/Desktop/ira/IRA_PHASE_1_5_REPORT.md) — This report.

### Existing Files Modified
- [`config.py`](file:///c:/Users/divya/Desktop/ira/config.py), [`requirements.txt`](file:///c:/Users/divya/Desktop/ira/requirements.txt), [`memory.py`](file:///c:/Users/divya/Desktop/ira/memory.py), [`hud.py`](file:///c:/Users/divya/Desktop/ira/hud.py), [`audio.py`](file:///c:/Users/divya/Desktop/ira/audio.py), [`windows_apps.py`](file:///c:/Users/divya/Desktop/ira/windows_apps.py), [`safety_policy.py`](file:///c:/Users/divya/Desktop/ira/safety_policy.py), [`execution_contract.py`](file:///c:/Users/divya/Desktop/ira/execution_contract.py), [`tools.py`](file:///c:/Users/divya/Desktop/ira/tools.py), [`jarvis_features.py`](file:///c:/Users/divya/Desktop/ira/jarvis_features.py), [`agent.py`](file:///c:/Users/divya/Desktop/ira/agent.py), [`AGENTS.md`](file:///c:/Users/divya/Desktop/ira/AGENTS.md), [`README.md`](file:///c:/Users/divya/Desktop/ira/README.md).
- Added dependency in `.venv`: `pywinauto==0.6.9` (`comtypes==1.4.17` & `pywin32==312` already present). SQLite user database [`ira_memory.db`](file:///c:/Users/divya/Desktop/ira/ira_memory.db) preserved intact.

### Rollback Instructions
To restore the exact pre-Phase-1.5 codebase checkpoint (stored in [`checkpoints/pre_phase1_5_checkpoint.zip`](file:///c:/Users/divya/Desktop/ira/checkpoints/pre_phase1_5_checkpoint.zip) with SHA-256 inventory [`checkpoints/pre_phase1_5_manifest.json`](file:///c:/Users/divya/Desktop/ira/checkpoints/pre_phase1_5_manifest.json)):

```powershell
# Preview or extract the pre-Phase-1.5 checkpoint over the workspace (preserving ira_memory.db)
Expand-Archive -Path .\checkpoints\pre_phase1_5_checkpoint.zip -DestinationPath . -Force
```
