# IRA 2.0 — Phase 1 Report: Agent Foundation and Execution Reliability

**Date:** 2026-11-29  
**Baseline Audited:** IRA 1.0 (304-test baseline; pre-Phase-1 checkpoint saved in `checkpoints/pre_phase1_checkpoint.zip`)  
**Target Hardware:** Intel Core i7-13620H, NVIDIA RTX 4050 Laptop GPU (6 GB VRAM), 16 GB RAM, Windows 11  
**Baseline Local Model Retained:** `qwen2.5:3b` via Ollama + Faster-Whisper `small` (CUDA `int8_float16`) + Tiered TTS (`edge` / local Piper ONNX / `pyttsx3`)

---

## 1. Executive Summary

Phase 1 transforms IRA from a fragile prototype with greedy regex interception, unverified OS calls, unsafe parallel desktop mutations, corrupted ReAct tool-call history, and unauthenticated shell execution into a **verifiable, cancellable, policy-gated local-first Windows assistant architecture**—while preserving audio pipelines, SQLite user data (`ira_memory.db`), Tkinter HUD, Windows System Tray, and `qwen2.5:3b` compatibility.

All 10 Phase 1 engineering tasks were implemented across 4 new core foundation modules, 8 updated runtime modules, updated documentation, and 30 new automated regression/integration tests (`334 / 334` tests passing in `48.61s` after final edits). Live non-destructive verification confirmed real Windows Registry/PATH discovery (`chrome.exe`, `msedge.exe`, `notepad.exe`, `code.cmd`), known-folder resolution (`Downloads`, `Desktop\FileHandling`), metadata-sorted PDF discovery, CUDA Whisper + Edge-TTS + Piper health (`agent.py --doctor`), and live `qwen2.5:3b` tool execution. Because automated shell execution in this environment runs inside a headless Windows Session 0 context (`GetForegroundWindow() == 0`, 0 visible desktop windows), live visual GUI interactions (real Win32 window appearance, Z-order focus switching, keystrokes into live Notepad, and maximize/minimize rendering) were exercised via Win32 mocks and are explicitly flagged for user validation in Section 10.

---

## 2. Updated Architecture Diagram

```mermaid
flowchart TD
    User["User Voice (Alt+S / Hey Ira) or Text CLI"] --> CancelKey["Emergency Hotkey (Alt+Esc) / Tray Cancel"]
    User --> AudioIn["AudioRecorder + Faster-Whisper STT (CUDA)"]
    AudioIn --> Orchestrator["VoiceAssistantAgent (agent.py)"]
    CancelKey --> TaskEngine["TaskManager & CancellationToken (task_engine.py)"]

    Orchestrator --> Profile["Runtime Profile (config.resolve_runtime_profile)"]
    Orchestrator --> Router["FastIntentRouter (jarvis_features.py) — Non-Greedy + Diagnostics"]

    Router -->|"Deterministic Match (e.g. Time, Chrome, Downloads, Previous Window)"| ToolDispatch
    Router -->|"Compound / Contextual / Ambiguous -> Deferred"| LLM["Multi-Provider LLM Layer (Ollama / OpenAI / Gemini / Auto)"]

    LLM -->|"Streaming / Tool Calls + Unique ID Assignment"| BatchCtrl["Batch Ordering & History Lock (execution_contract.py)"]
    BatchCtrl -->|"Read-Only Batch"| ConcurrentExec["Concurrent Read-Only Workers (TaskContext Propagated)"]
    BatchCtrl -->|"Stateful Batch (Window/Keyboard/Desktop/Browser)"| SerialExec["Serialized Desktop State Lock"]

    ConcurrentExec --> ToolDispatch["VoiceAssistantAgent.execute_tool()"]
    SerialExec --> ToolDispatch

    ToolDispatch --> ArgVal["Pre-Execution Schema Validation (execution_contract.py)"]
    ArgVal --> Policy["Central 3-Tier PermissionPolicy & Taint Gate (safety_policy.py)"]
    Policy -->|"Approved"| ExecBounds["Bounded Timeout + Cancel-Polling Runner"]
    Policy -->|"Denied / Needs Confirmation"| ContractOut

    ExecBounds --> WinApps["Windows Resolver & Win32 Verifier (windows_apps.py)"]
    ExecBounds --> Tools["OS & Jarvis Tools (tools.py, jarvis_features.py, memory.py)"]
    WinApps --> ContractOut["Normalized ToolResult Envelope"]
    Tools --> ContractOut

    ContractOut -->|"Compact Payload + 1-to-1 Tool Call ID"| LLM
    ContractOut -->|"Retry-Eligible Outcome Only (Never String Search)"| LLM
    LLM -->|"Final Answer"| SpeechGate["Tiered TTS + Queued HUD Idle Callback (audio.py / hud.py)"]
```

---

## 3. Files Created and Modified

### New Core Modules & Artifacts Created

| File | Purpose | Size | Link |
|---|---|---:|---|
| `execution_contract.py` | `ToolResult` contract envelope, `ToolOutcome` / `VerificationStatus` enums, schema validator (`validate_tool_arguments`), `is_retry_eligible`, desktop serialization lock | 437 lines | [execution_contract.py](file:///c:/Users/divya/Desktop/ira/execution_contract.py) |
| `safety_policy.py` | 3-tier `PermissionPolicy`, multi-layer shell safety & bypass detection, env-aware secret redaction, prompt-injection sanitization, target-scoped `ConfirmationRequest` | 455 lines | [safety_policy.py](file:///c:/Users/divya/Desktop/ira/safety_policy.py) |
| `task_engine.py` | `AgentState` (`IDLE`..`ERROR`), `TaskManager`, `TaskContext`, `CancellationToken`, `terminate_process_tree()` scoped strictly to task-owned PIDs | 365 lines | [task_engine.py](file:///c:/Users/divya/Desktop/ira/task_engine.py) |
| `windows_apps.py` | Multi-source `ApplicationResolver`, Win32 Z-order enumeration, foreground & delegated launch verification, `switch_to_previous_window`, user-folder & `mtime` file search | 1,085 lines | [windows_apps.py](file:///c:/Users/divya/Desktop/ira/windows_apps.py) |
| `test_phase1_foundation.py` | 30 automated Phase 1 regression, contract, ordering, cancellation, safety, discovery, and verification tests | 671 lines | [test_phase1_foundation.py](file:///c:/Users/divya/Desktop/ira/test_phase1_foundation.py) |
| `README.md` | Project overview, Phase 1 architecture summary, startup/CLI/test instructions | 41 lines | [README.md](file:///c:/Users/divya/Desktop/ira/README.md) |
| `IRA_PHASE_1_REPORT.md` | This Phase 1 architectural, verification, and handoff report | — | [IRA_PHASE_1_REPORT.md](file:///c:/Users/divya/Desktop/ira/IRA_PHASE_1_REPORT.md) |
| `checkpoints/pre_phase1_checkpoint.zip` + manifest | Recoverable SHA-256 verified snapshot of all 43 pre-Phase-1 source/test/doc files | 241,482 bytes | `checkpoints/pre_phase1_checkpoint.zip` |

### Existing Files Modified

| File | Key Changes | Link |
|---|---|---|
| `config.py` | Preserved test/baseline defaults (`OLLAMA_NUM_CTX=2048`, `TTS_ENGINE="edge"`), added `CANCEL_HOTKEY="alt+esc"`, `ALLOW_ARBITRARY_SHELL=False`, `FAST_INTENT_ROUTING_ENABLED`, `DIAGNOSE_ROUTING`, `ACTION_TIMEOUT_SEC`, `TASK_BUDGET_SEC`, `APP_VERIFY_TIMEOUT_SEC`, plus `resolve_runtime_profile()` | [config.py](file:///c:/Users/divya/Desktop/ira/config.py) |
| `agent.py` | Integrated `TaskManager`, `PermissionPolicy`, desktop serialization lock, `RLock`-guarded history & logical-turn `_trim_history()`, 1-to-1 unique `tool_call_id` assignment during ReAct retries, cooperative stream cancellation & late-result discard, `Alt+Esc` emergency cancel hotkey, unified wake listener loop, compact LLM tool payload formatting, `--diagnose-routing` & `--no-fast` CLI flags | [agent.py](file:///c:/Users/divya/Desktop/ira/agent.py) |
| `tools.py` | Unified `APP_COMMAND_MAP` with `windows_apps`, added verified `open_application`, metadata `search_local_files`, directory-aware `open_file_or_folder`, foreground-verified `type_text` & `press_hotkey`, honest `partial` fallback on `analyze_screen` (`is_visual=False`), default-disabled `run_terminal_command` gated by `PermissionPolicy`, untrusted data sanitization | [tools.py](file:///c:/Users/divya/Desktop/ira/tools.py) |
| `jarvis_features.py` | Rebuilt `FastIntentRouter` with non-greedy entity classification (`RoutingDecision`, `route_detailed`, `diagnose`), added `open_user_folder`, `list_directory`, `close_application`, upgraded `window_control` (`switch_previous`, targeted minimize/maximize/restore/close with Win32 post-state checks) | [jarvis_features.py](file:///c:/Users/divya/Desktop/ira/jarvis_features.py) |
| `audio.py` | Added `_active_edge_future` cancellation in `stop_speaking()` and `enqueue_callback()` (`__CALLBACK__` sentinel) to fix premature HUD idle resets | [audio.py](file:///c:/Users/divya/Desktop/ira/audio.py) |
| `hud.py` | Added `"verifying"` & `"cancelled"` HUD visual states and `StatusHUD.verifying()` | [hud.py](file:///c:/Users/divya/Desktop/ira/hud.py) |
| `tray.py` | Added `"Cancel Current Task (Alt+Esc)"` tray item and `on_cancel_task` callback | [tray.py](file:///c:/Users/divya/Desktop/ira/tray.py) |
| `requirements.txt` | Removed unused `google-generativeai`; added `httpx` and `PyGetWindow` to match actual runtime imports | [requirements.txt](file:///c:/Users/divya/Desktop/ira/requirements.txt) |
| `AGENTS.md` | Updated module map and standing reliability/verification rules to match IRA 2.0 Phase 1 | [AGENTS.md](file:///c:/Users/divya/Desktop/ira/AGENTS.md) |
| `test_tools.py`, `test_acceptance.py`, `test_hud.py`, `test_streaming.py` | Updated unit test stubs/assertions where Phase 1 intentionally superseded legacy insecure/unverified behavior (documented in Section 6) | [test_tools.py](file:///c:/Users/divya/Desktop/ira/test_tools.py) |

---

## 4. Bugs Fixed

1. **Greedy Regex Intent Interception (`jarvis_features.py`)**: Commands such as `"Open YouTube and search for lofi beats"` or `"Open my downloads folder and find the latest PDF"` were previously captured by loose open/browser rules and truncated or mistargeted. Replaced with `FastIntentRouter.route_detailed()`, deferring compound/contextual/website/file phrases to the LLM agent while preserving `original_instruction`.
2. **Silent Failures & False Successes (`tools.py`, `jarvis_features.py`, `windows_apps.py`)**:
   - `open_application` previously returned `"status": "success"` immediately after `Popen` without checking if a window appeared. Now delegates to `verify_application_launch()` (handling single-instance delegating apps like Chrome/Edge/VS Code/Notepad) and returns `status="unverified", error_code="WINDOW_NOT_VERIFIED"` if no desktop window appears.
   - `analyze_screen` previously returned `"status": "success"` when screen grab or vision model failed. Now returns `status="partial", outcome="partial", is_visual=False, error_code="NONVISUAL_FALLBACK"`.
3. **String-Based Error Detection & Blind Retries (`agent.py`)**: Replaced `isinstance(res, str) and "error" in res.lower()` with structured `execution_contract.is_retry_eligible()`. Benign file content containing `"error"` no longer causes spurious retries, and non-retryable failures (`NOT_FOUND`, `CONFIRMATION_REQUIRED`, `DISABLED_BY_POLICY`) stop cleanly.
4. **Unsafe Parallel State-Changing Execution (`agent.py`)**: Multi-tool batches previously ran unconditionally on `ThreadPoolExecutor`. Added `batch_requires_serialization()` and `_desktop_state_lock` so state-mutating batches run strictly sequentially in order while independent read-only batches still run concurrently with propagated `TaskContext`.
5. **Corrupted Tool History & Duplicate `tool_call_id`s (`agent.py`)**: Fixed ReAct reflection retries that previously reused the failed `tool_call_id`, omitted retry `assistant(tool_calls)` messages, or appended duplicate `role: "tool"` messages. Added `_ensure_unique_tool_calls()`, `_sanitize_tool_history_sequence()`, logical-turn `_trim_history()`, and `self._history_lock`.
6. **Unrestricted Shell Execution & Weak Bypass Filtering (`tools.py`, `safety_policy.py`)**: Disabled arbitrary shell execution by default (`ALLOW_ARBITRARY_SHELL=False`), replaced string blocklist-only checks with multi-layer shell/subshell/interpreter inspection (`$(...)`, backticks, `python -c`, `powershell -c`, `cmd /c`, env dumps), added prompt-injection neutralization + task untrusted taint tracking, and required target-scoped confirmations.
7. **Unbounded Execution Without Mid-Flight Cancellation (`task_engine.py`, `agent.py`, `tools.py`)**: Added cooperative stream abort on `Alt+Esc`, late uninterruptible LLM result discard, bounded per-action/task budgets, and strict task-owned child PID tree cleanup.
8. **Infrastructure Defects Across Audio, Ollama, Dependencies, Config, and Tests**:
   - **Premature HUD idle reset**: Replaced `tts.speak(" ", on_done=...)` with `TextToSpeechService.enqueue_callback()`.
   - **Duplicate Ollama offline timeouts**: Added fast pre-check before launching duplicate blocking client chats.
   - **`MagicMock.pid` TypeError in mocked tests**: Guarded `isinstance(launched_pid, int)` prior to `psutil.pid_exists()`.
   - **Nullable optional JSON args from `qwen2.5:3b`**: Stripped optional `None` keys (`{"extension": null}`) in `validate_tool_arguments()` so valid calls are not rejected.
   - **False-positive process leak check in `test_acceptance.py`**: Scoped process lookup to exact `"ping.exe"` and newly spawned PIDs so unrelated user processes (`SnippingTool.exe`) never falsely match `"ping"`.
   - **Gemini API key URL exposure**: Moved Gemini API key from query string `?key=` into header `"x-goog-api-key"` and scrubbed exceptions via `redact_sensitive_text()`.

---

## 5. New Execution Interfaces

- **`execution_contract.py`**:
  - `ToolOutcome`: `"success"`, `"failure"`, `"cancelled"`, `"partial"`, `"unverified"`, `"permission_required"`
  - `VerificationStatus`: `"verified"`, `"failed"`, `"partial"`, `"not_applicable"`, `"unverified"`
  - `make_tool_result(...)`, `normalize_tool_result(...)`, `is_retry_eligible(...)`, `validate_tool_arguments(...)`, `is_tool_stateful(...)`, `batch_requires_serialization(...)`, `get_desktop_state_lock()`
- **`safety_policy.py`**:
  - `PermissionLevel`: `READ_ONLY` (1), `REVERSIBLE_DESKTOP` (2), `HIGH_RISK` (3)
  - `PermissionPolicy.authorize(...)`, `inspect_command_safety(...)`, `redact_sensitive_text(...)`, `sanitize_untrusted_text(...)`, `compute_action_scope_hash(...)`, `ConfirmationRequest`
- **`task_engine.py`**:
  - `AgentState`: `IDLE`, `LISTENING`, `THINKING`, `EXECUTING`, `VERIFYING`, `SPEAKING`, `CANCELLED`, `ERROR`
  - `TaskManager`, `TaskContext`, `CancellationToken`, `terminate_process_tree()`
- **`windows_apps.py` + `tools.py` + `jarvis_features.py`**:
  - New Jarvis tools: `open_user_folder`, `list_directory`, `close_application`
  - Upgraded tools: `open_application`, `search_local_files(extension, sort_by, folder)`, `open_file_or_folder`, `type_text(..., expected_window=...)`, `press_hotkey(..., expected_window=...)`, `window_control("switch_previous", ...)`, `analyze_screen`
  - `FastIntentRouter.route_detailed()` and `FastIntentRouter.diagnose()` returning `RoutingDecision`
  - CLI flags on `agent.py`: `--diagnose-routing "<query>"`, `--no-fast`

---

## 6. Test Results with Evidence

All test categories are separated strictly by actual execution evidence. Never interpret mocked GUI checks as live WinSta0 proof.

### A. Passed Automated Test Suite (`pytest`)

Command executed after final code/doc edits: `.\.venv\Scripts\pytest.exe -q --tb=short` -> **`334 passed in 48.61s`** (`0` failed, `0` skipped).

| Suite File | Cases Passed | Execution Mode | Evidence Summary |
|---|---:|---|---|
| [test_phase1_foundation.py](file:///c:/Users/divya/Desktop/ira/test_phase1_foundation.py) | 30 | Mixed (Live OS / Subprocess / Mocked Win32 & LLM) | Covers Phase 1 Tasks 1–9 + Task 10 scenarios, child process cleanup via real Python subprocesses, CLI `--diagnose-routing`, real Windows Registry Chrome/Edge resolution, real Downloads/`FileHandling` lookup, mocked Win32 focus/maximize/minimize |
| [test_tools.py](file:///c:/Users/divya/Desktop/ira/test_tools.py) | 115 | Predominantly Mocked + Temp FS | All OS tools, ReAct loop, multi-step chaining, schema checks (20 `tools.py` tools), TTS, HUD, Tray |
| [test_acceptance.py](file:///c:/Users/divya/Desktop/ira/test_acceptance.py) | 60 | Security / Subprocess / Mocked | Dangerous command rejection, obfuscation/encoded blocking, token redaction, real `ping.exe` timeout tree termination (`ping.exe` exact PID delta check), HUD thread isolation, audio/TTS fallbacks |
| [test_hud.py](file:///c:/Users/divya/Desktop/ira/test_hud.py) | 40 | Mocked + Real Tkinter | HUD lifecycle, queue timers, command timeout clamping, redaction, path traversal guards |
| [test_jarvis_features.py](file:///c:/Users/divya/Desktop/ira/test_jarvis_features.py) | 26 | Isolated Temp SQLite + Mocked LLM | Fast intent routing, weather parsing, reminder scheduling, wake-word extraction, Gemini/OpenAI/Auto routing |
| [test_streaming.py](file:///c:/Users/divya/Desktop/ira/test_streaming.py) | 24 | Mocked Streaming + Unit | `StreamingSentenceParser`, tool call streaming, speech gating, argument/type error handling |
| [test_model_memory.py](file:///c:/Users/divya/Desktop/ira/test_model_memory.py) | 16 | Mocked Ollama + Real Config | `OLLAMA_NUM_CTX=2048` default preservation, keep-alive management, rolling conversation history |
| [test_tts.py](file:///c:/Users/divya/Desktop/ira/test_tts.py) | 13 | Mocked Audio Drivers + Real Edge-TTS Unit | Non-blocking TTS queue, `on_done` callbacks, barge-in generation clearing |
| [test_push_to_talk.py](file:///c:/Users/divya/Desktop/ira/test_push_to_talk.py) | 10 | Mocked Audio Hardware | Hold vs tap VAD transitions, cancellation, concurrency locking |
| **Total** | **334** | **All Passed (`0` failures)** | **`48.61s` runtime after final edit** |

### B. Passed Live Non-GUI / OS / Hardware / Model Checks

1. **`.\.venv\Scripts\python.exe agent.py --doctor`** (exit code `0`):
   - Python `3.11.9` (`c:\Users\divya\Desktop\ira\.venv\Scripts\python.exe`)
   - 12 microphone input devices (`default=[1, 3]`), 9 speaker output devices
   - Faster-Whisper `small` loaded & warmed on CUDA (`int8_float16`) in `4310ms`
   - Piper local neural model verified present; Edge-TTS synthesized `13536` bytes
   - SQLite `ira_memory.db` ready (`0` active reminders); Tkinter HUD available (`True`)
   - Safety policy reported `shell=False, cancel_hotkey=alt+esc`
2. **Live Windows App Resolver, Folders, and Read-Only File Metadata Checks**:
   - Resolved live paths: `chrome` -> `C:\Program Files\Google\Chrome\Application\chrome.exe` (`registry_app_paths`), `edge` -> `...\msedge.exe` (`registry_app_paths`), `notepad` -> `C:\windows\system32\notepad.exe`, `vscode` -> `...\code.cmd`, `nonexistent_app_xyz` -> `NOT_FOUND`.
   - Resolved live directories: `Downloads` -> `C:\Users\divya\Downloads`, `Desktop` -> `C:\Users\divya\Desktop`, `FileHandling on desktop` -> `C:\Users\divya\Desktop\FileHandling` (`18` files matched cleanly).
   - Live PDF search in `Downloads` (`extension='.pdf'`, `sort_by='mtime'`): found latest PDF `AWS_Academy_Graduate___Cloud_Foundations___Training_Badge_Badge20261124-20-yovutt.pdf`.
3. **Live Ollama + `qwen2.5:3b` Execution**:
   - Auto-bootstrapped `ollama serve` cleanly (`2.68s`); verified installed models `['moondream:latest', 'qwen2.5:3b']`.
   - Query `"Check what files are inside FileHandling on my desktop and tell me briefly."` -> deferred cleanly (`route="agent"`), invoked `list_directory`, verified directory contents, returned `"Constructor.cpp is the most recently modified file in C:\Users\divya\Desktop\FileHandling."`
   - Query `"Find the latest PDF in my downloads folder."` -> deferred (`route="agent"`), invoked `list_directory`, responded in `2.62s` naming exact newest PDF & ISO timestamp.
   - Query `"Tell me what is on my screen."` -> deferred (`route="agent"`), invoked `analyze_screen`, received `outcome=partial, error_code=NONVISUAL_FALLBACK`, and reported honestly in `1.59s` without hallucinating window contents.
4. **Live Secret Redaction Check (`Select-String`)**: Scanned production `.py` and `.md` files (`exclude test_*`); zero leaked API keys or bearer tokens found.

### C. Intentionally Updated Baseline Test Assertions

- **`test_tools.py` (`TestOpenApplication`, `TestAnalyzeScreen`, `TestAdvancedOSAutomation`)**: Updated mocked `Popen` app launch tests to stub `verify_application_launch` (no real GUI window spawns when `Popen` is mocked); updated `TestAnalyzeScreen` fallback tests from `status=="success"` to `status=="partial", is_visual is False` (Task 8 honesty fix); updated `test_type_text_success` to mock `verify_foreground_window` in Session 0; updated `test_run_terminal_command_*` to supply explicit `allow_arbitrary_shell=True` + scoped hash since default shell is disabled (Task 6).
- **`test_acceptance.py` & `test_hud.py`**: Added explicit `allow_arbitrary_shell=True` + `explicit_confirm_scope` to opt-in redaction/timeout tests; fixed `test_timeout_kills_process_tree` to match exact `"ping.exe"` new PIDs rather than substring `"ping"` (which falsely flagged user's `SnippingTool.exe`).
- **`test_streaming.py`**: Provided test `confirmation_handler` for synthetic `type_error_tool` / `failing_tool` exception tests so unknown tools fail closed in production.

### D. Tests Not Performed (Headless Session 0 Limitation)

- Live interactive desktop scenarios (**Task 10 #1–4, #7, #8** on an interactive `WinSta0\Default` desktop session with real keyboard hooks): launching real visible GUI windows for Notepad and Chrome, bringing a live Chrome window to the foreground, Win32 Z-order `Alt+Tab` / `switch_previous` switching, live keystroke entry into physical Notepad (`"IRA Phase 1 test."`), live Notepad maximize/minimize verification, and interactive physical `Alt+Esc` keyboard hook interruption during live push-to-talk audio were **not executed live** because the automation shell runs in headless Session 0 (`GetForegroundWindow() == 0`).

---

## 7. Before-and-After Behavior

| Scenario / Aspect | Before Phase 1 | After Phase 1 |
|---|---|---|
| `"Open YouTube and search for lofi beats"` | Risk of greedy open/browser fast-path capture or misinterpretation as app target | `route="agent"` (`deferred:contains_compound_or_contextual_cue:and`), preserved full instruction for agent |
| `"Switch to the previous window"` | No explicit `switch_previous` target action; fragile hotkey guessing | Classified as `window` -> `window_control(action="switch_previous")` enumerating visible Win32 Z-order and verifying foreground activation |
| `"Open my downloads folder and find the latest PDF"` | No structured metadata mtime search (`search_local_files` returned unsorted first 5 paths) | Deferred to agent; `search_local_files`/`list_directory` sort by `st_mtime` descending returning newest PDF + timestamp |
| App launch without visible window | Immediately reported `status="success"` after `Popen` even if EXE delegated/crashed/headless | Polls `verify_application_launch()`; reports `outcome="unverified", error_code="WINDOW_NOT_VERIFIED"` if unverified |
| `type_text` without focus check | Sent blind `pyautogui.write()` into whichever background/wrong window held focus | Verifies foreground match via `verify_foreground_window()` first; aborts on mismatch or `hwnd=0` |
| `analyze_screen` capture/vision failure | Returned `status="success"` with window title text | Returns `status="partial", outcome="partial", is_visual=False, error_code="NONVISUAL_FALLBACK"` |
| `run_terminal_command` | Enabled by default; bypassed by subshell/interpreter expressions | Disabled by default (`ALLOW_ARBITRARY_SHELL=False`); multi-layer bypass inspection + scoped confirmation required |
| ReAct retry tool history | Reused `tool_call_id` and omitted retry assistant turn, breaking OpenAI/Gemini schema | Assigns globally unique IDs, maintains strict 1-to-1 `assistant(tool_calls)` -> `tool` pairs, trims cleanly by logical turns |
| Emergency interruption | No mid-inference cancellation hotkey | `Alt+Esc` (`CANCEL_HOTKEY`) aborts active stream/TTS, kills only task-owned PIDs, discards late LLM outputs |

---

## 8. Remaining Limitations

1. **Interactive GUI Verification**: Real Win32 desktop rendering, `pyautogui` keystrokes, `Alt+Esc` hardware keyboard hook, and Edge/Piper speaker audio output require running on an unlocked interactive Windows session (`WinSta0`).
2. **Synchronous Single-Turn Non-Streaming LLM Calls**: Blocking non-streaming HTTP calls cannot abort TCP sockets instantaneously mid-packet; Phase 1 mitigates this by checking `CancellationToken` per stream chunk and discarding late non-streaming results immediately upon completion.
3. **High-Risk Interactive Confirmation Prompt**: Console/UI interactive confirmation prompt wiring (pop-up or voice confirmation dialog) is intentionally not built yet in Phase 1; therefore, high-risk actions fail closed (`PERMISSION_REQUIRED`) unless a `confirmation_handler` is supplied programmatically.
4. **Full Web Page / UI Element Automation**: Opening YouTube + searching/clicking DOM results (`"Scroll down and click the second result"`) and Win32 UI Automation element inspection remain deferred to Phase 2/3 per scope restrictions.
5. **Local `qwen2.5:3b` Multi-Turn Stop Tendency**: Under 3B quantization, `qwen2.5:3b` occasionally re-issues a second read-only lookup (`list_directory`) until hitting `MAX_TOOL_TURNS=6` before summarizing cleanly.

---

## 9. Exact Startup and Test Commands

```powershell
# Activate virtual environment
cd c:\Users\divya\Desktop\ira

# 1. Run full automated verification suite (334 tests)
.\.venv\Scripts\pytest.exe -v

# 2. Hardware / Audio / LLM / Safety diagnostic
.\.venv\Scripts\python.exe agent.py --doctor

# 3. Inspect deterministic vs agent routing (dry run, zero side effects)
.\.venv\Scripts\python.exe agent.py --diagnose-routing "Open YouTube and search for lofi beats"
.\.venv\Scripts\python.exe agent.py --diagnose-routing "Switch to the previous window"

# 4. Run full voice assistant interactively on Windows desktop (Alt+S speak, Alt+Esc cancel)
.\.venv\Scripts\python.exe agent.py

# 5. Run text console mode (also supports `/route <phrase>`)
.\.venv\Scripts\python.exe agent.py --text
```

---

## 10. Manual Verification Checklist for the User

Run the assistant (`.\.venv\Scripts\python.exe agent.py` or `--text`) on your unlocked interactive Windows 11 desktop to confirm live GUI & hotkey scenarios that headless Session 0 cannot exercise:

- [ ] **"Open Notepad"** -> Confirm Notepad launches, becomes visible, and logs `verification=verified`.
- [ ] **"Open Chrome"** -> Confirm Chrome opens/focuses (including when Chrome is already running via single-instance delegation).
- [ ] **"Bring Chrome to foreground"** (with another window active) -> Confirm Chrome raises to foreground cleanly.
- [ ] **"Switch to the previous window"** -> Confirm focus switches cleanly back to the prior window via Win32 Z-order.
- [ ] **"Open Downloads"** & **"Open FileHandling on desktop"** -> Confirm File Explorer opens both directories cleanly.
- [ ] **"Open Notepad and type IRA Phase 1 test."** -> Confirm strict sequential launch -> foreground focus check -> exact typed text in Notepad.
- [ ] **"Open Notepad, maximize it, then minimize it."** -> Confirm Win32 post-state verification sees maximized then minimized transitions.
- [ ] **Trigger a long task + press `Alt+Esc`** -> Confirm active speech/task stops immediately, HUD shows `Cancelled`, and follow-up commands still work cleanly.
- [ ] **"Open nonexistent_app_xyz"** -> Confirm IRA reports `NOT_FOUND` honestly without claiming success.
- [ ] **Trigger `"Close Notepad"` or `run_terminal_command`** -> Confirm high-risk action is refused safely (`permission_required` / `DISABLED_BY_POLICY`) without unintended execution.
- [ ] **"Open YouTube and search for lofi beats"** -> Confirm diagnostic routing defers to `agent` (never misclassified as an app name).

---

## 11. Rollback Instructions

A complete pre-Phase-1 recoverable snapshot of all 43 workspace files (excluding `.venv`, `models`, caches, and logs) was saved prior to any modifications:

- Archive: `checkpoints\pre_phase1_checkpoint.zip` (`241,482` bytes)
- Manifest: `checkpoints\pre_phase1_manifest.json` (SHA-256 checksums for every archived file)

To restore the repository to the exact pre-Phase-1 state:

```powershell
cd c:\Users\divya\Desktop\ira
Expand-Archive -Path .\checkpoints\pre_phase1_checkpoint.zip -DestinationPath . -Force
Remove-Item -ErrorAction SilentlyContinue execution_contract.py, safety_policy.py, task_engine.py, windows_apps.py, test_phase1_foundation.py, IRA_PHASE_1_REPORT.md, README.md
.\.venv\Scripts\pytest.exe -q
```

---

## 12. Recommendations for Phase 2

1. **Interactive Scoped Confirmation Modal / Voice Confirmation Flow**: Wire a non-blocking Tkinter + voice Y/N confirmation handler into `VoiceAssistantAgent(confirmation_handler=...)` so user-approved Level 3 actions can run safely with exact `scope_hash` binding.
2. **Playwright & Browser Session Controller**: Build a dedicated Playwright-backed browser controller module (scoped under `_desktop_state_lock` and `CancellationToken`) to support multi-step web workflows (`"Open YouTube and search for lofi beats"`, `"Scroll down and click the second result"`).
3. **Windows UI Automation (`uiautomation`) Inspector**: Replace blind coordinate/hotkey guesses with structured accessibility-tree inspection for UI element click, scroll, and state reads.
4. **Loop Guard for Small Local Models (`qwen2.5:3b`)**: Add repeated identical read-only `(tool_name, args)` deduplication/short-circuit hints in `agent.py` to shave excess turns off 3B tool loops.
5. **Semantic Vector Memory & Full-Duplex Audio Barge-In**: Layer vector retrieval alongside SQLite `memory.py` and dedicated VAD interruption once execution & confirmation loops are proven rock-solid.
