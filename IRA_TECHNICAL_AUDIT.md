# IRA Voice Assistant — Comprehensive Technical Audit Report

**Audit Date:** 2026-11-29  
**Repository Root:** `c:\Users\divya\Desktop\ira`  
**Audit Scope:** Strict read-only inspection of source code, configuration, dependencies, SQLite state, logs, test suites, benchmark artifacts, and live hardware/runtime state. No source files, configurations, or dependencies were modified during this audit.

> **Verification & Evidence Policy**  
> Every claim in this report distinguishes between:
> - **Verified in Source / Runtime**: Directly observed in source files (`file:lines`), configuration (`import config`), database schema/rows (`ira_memory.db`), runtime logs (`logs/ira.log`), or live command execution (`pytest -q`, `nvidia-smi`, `ollama`).
> - **Mocked / Synthetic Evidence**: Verified only under `unittest.mock` patches (`test_*.py`) or synthetic Edge-TTS audio benchmarks (`benchmarks/*.json`), not in live interactive GUI/audio sessions.
> - **Architectural Inference**: Engineering conclusions drawn directly from code inspection.

---

## Executive Snapshot

IRA has evolved beyond its original 4-module push-to-talk prototype (`config.py`, `tools.py`, `audio.py`, `agent.py` documented in `AGENTS.md`) into a **9-runtime-module local-first Windows voice assistant** (`agent.py`, `audio.py`, `tools.py`, `jarvis_features.py`, `bootstrap.py`, `memory.py`, `hud.py`, `tray.py`, `config.py`, alongside standalone `benchmark_pipeline.py`). Its speech-to-text, Ollama self-bootstrapping, multi-provider LLM abstraction, streaming TTS pipeline, floating HUD, tray controls, and deterministic utility tests are well-engineered for a **single-turn command-and-query assistant** (`304 passed` in `pytest -q`).

However, **IRA is not yet a true JARVIS-class autonomous desktop agent.** It has critical gaps in GUI perception, browser/UI actuation, intent routing, semantic memory, verification/recovery, full-duplex voice interruption, and security sandboxing:
- **Deterministic Regex Hijacking**: `FastIntentRouter` (`jarvis_features.py:685-917`) is enabled by default in all CLI/live modes (`agent.py:1707`) and runs *before* the LLM, causing greedy regex rules (`m_open`, `m_focus`) to misroute natural commands like `"Open Chrome and..."`, `"Switch to the previous window"`, and `"Open the folder FileHandling on desktop"` (confirmed failing in `logs/ira.log:171-175`).
- **Blind Computer Control**: There are **zero mouse/pointer tools**, **zero UI Automation (UIA) / Accessibility tree tools**, **zero interactive browser DOM tools**, and **zero post-action verification loops**.
- **Broken Interruption Semantics**: `"Stop what you're doing"` cannot interrupt an active LLM call or subprocess, cannot be spoken while `is_processing=True` (`_interaction_lock` + wake-word guard), and TTS cancellation does not abort in-flight LLM reasoning or tool processes.
- **Unconnected Persistent Memory**: SQLite memory (`ira_memory.db`, currently `0 rows` across `memories`, `tasks`, `reminders`) uses raw SQL `LIKE` substring matching and is **never automatically injected** into conversation context.

---

## 1. Project Overview

### 1.1 Current Purpose and Capabilities
Based on `agent.py:1-7`, `SYSTEM_PROMPT` (`agent.py:101-109`), `tools.py`, and `jarvis_features.py`, IRA currently aims to provide:
- **Voice Interaction**: Push-to-talk / tap-to-record (`Alt+S`), optional hands-free `"Hey Ira"` / `"Hey Jarvis"` wake-word loop, Faster-Whisper STT (`small`, CUDA `int8_float16` / CPU `int8`), and non-blocking multi-tier TTS (`edge-tts` PyAV streaming -> local `piper-tts` ONNX CPU -> `pyttsx3` SAPI5).
- **Local-First LLM + Cloud Fallback**: Ollama (`qwen2.5:3b` default, auto-bootstrapped via `bootstrap.py`), with HTTP/REST backends for OpenAI-compatible APIs (`gpt-4o-mini`) and Google Gemini (`gemini-2.5-flash`), plus `auto` cascading failover.
- **Desktop & Utility Actions (27 registered tools)**:
  - OS & System (`tools.py`): launch mapped executables (`open_application`), volume/media/lock/screenshot (`system_control`), CPU/RAM/disk/battery telemetry (`get_system_status`), active window PID/title (`get_active_window_info`), blind keystrokes (`type_text`, `press_hotkey`), shell execution with regex blocklist (`run_terminal_command`).
  - Files & Clipboard (`tools.py`): capped substring file search (`search_local_files`), default-app open (`open_file_or_folder`), allowlisted text file reader (`read_file_contents`), clipboard read/write (`read_clipboard`, `write_clipboard`).
  - Web & Screen (`tools.py`): DuckDuckGo/Playwright search snippet scraper (`web_research`), Playwright/urllib HTML text extractor (`read_webpage`), default-browser Google search (`google_search`) and YouTube first-match opener (`play_youtube_video`), `ImageGrab` + Ollama `moondream` VLM analysis (`analyze_screen`).
  - Jarvis Extensions (`jarvis_features.py`, `memory.py`): SQLite facts (`save_memory`, `recall_memory`), SQLite to-do list (`manage_todo`), SQLite timers/reminders + 1Hz poller (`set_timer_or_reminder`, `list_reminders`, `cancel_reminder`, `ReminderScheduler`), window hotkeys/`pygetwindow` control (`window_control`), `wttr.in` weather (`get_weather`), daily briefing (`get_daily_briefing`), AST math evaluator (`calculate_expression`).
- **Desktop Shell UX**: Always-on-top dark translucent Tkinter status pill (`hud.py`) and `pystray` system tray icon (`tray.py`), protected by a Win32 single-instance mutex (`SingleInstanceLock`, `agent.py:67-98`).

### 1.2 Technology Stack and Frameworks
- **Runtime**: Python `3.11.9` (`win32` / Windows 11 Home `10.0.26200`) inside `.venv` (`0.64 GiB`).
- **Speech-to-Text**: `faster-whisper 1.2.1` + `ctranslate2 4.8.3` + `huggingface_hub 2.2.0`.
- **Text-to-Speech**: `edge-tts 7.3.1` + `av 18.1.0` (PyAV MP3 decoding) + `piper-tts 1.8.0` (`onnxruntime 1.31.0` CPU) + `pyttsx3 2.99` (`pywin32 312`, `comtypes 1.4.17`).
- **Audio I/O & Signal**: `sounddevice 0.5.6` (PortAudio), `soundfile 0.14.0`, `numpy 2.4.6`, `scipy 1.17.1`, `winsound`.
- **LLM Clients & Networking**: `ollama 0.6.3` (CLI `0.40.19`), `httpx 0.28.1` (OpenAI SSE streaming), stdlib `urllib.request` (Gemini REST, `wttr.in`, DuckDuckGo Lite, YouTube HTML).
- **Desktop & Browser Automation**: `keyboard 0.13.5`, `PyAutoGUI 0.9.54`, `PyGetWindow 0.0.9`, `pyperclip 1.11.0`, `psutil 7.2.2`, `pillow 12.3.0`, `playwright 1.64.0`, `beautifulsoup4 4.15.0`.
- **UI & Persistence**: `tkinter` (stdlib), `pystray 0.19.5`, `sqlite3` (stdlib).
- **Testing & Validation**: `pytest 9.1.1`, `pydantic 2.14.1`, `pathvalidate 3.3.1`.

### 1.3 Complete Directory Structure
All **45 non-environment/non-cache files** observed in `c:\Users\divya\Desktop\ira` (excluding `.venv/`, `__pycache__/`, `.pytest_cache/`):

```text
c:\Users\divya\Desktop\ira\
├── .vscode\
│   └── settings.json                        (40 B, 3 L)     - Python interpreter path config
├── benchmarks\
│   ├── baseline_report.json                 (2,775 B, 93 L) - Phase 0 unoptimized JSON metrics
│   ├── final_acceptance_report.json         (8,629 B, 265 L)- Phase 7 benchmark JSON (qwen2.5:7b)
│   ├── measure_hardware_ptt_latency.py      (4,241 B, 110 L)- Live mic PTT release teardown probe
│   ├── phase1_stt_validation.json           (1,432 B, 41 L) - CUDA/CPU Faster-Whisper metrics
│   ├── phase2_hardware_ptt_latency.json     (978 B, 42 L)   - USB mic PTT latency trial metrics
│   ├── phase5_baseline.json                 (8,694 B, 268 L)- Pre-optimization Phase 5 VRAM metrics
│   ├── phase5_report.json                   (4,812 B, 135 L)- Phase 5 context/VRAM sweep results
│   ├── run_final_benchmarks.py              (29,172 B, 712 L)- Comprehensive Phase 7 suite
│   ├── run_phase5_benchmarks.py             (19,201 B, 457 L)- VRAM & context size sweep script
│   └── validate_cuda_stt.py                 (8,361 B, 212 L)- CUDA DLL + Whisper validation script
├── logs\
│   └── ira.log                              (23,890 B, 204 L)- Live rotating diagnostic log
├── models\piper\
│   ├── en_US-lessac-medium.onnx             (63,201,294 B)  - Local Piper neural TTS model (60.28 MiB)
│   └── en_US-lessac-medium.onnx.json        (4,885 B, 493 L)- Piper voice phoneme/config JSON
├── scratch\
│   └── test_parser_scratch.py               (8,014 B, 198 L)- Scratch parser prototype script
├── AGENTS.md                                (1,422 B, 12 L) - Project rules (reflects earlier 4-file layout)
├── BASELINE_REPORT.md                       (10,138 B, 163 L)- Phase 0 baseline audit markdown
├── BUILDER_PROMPT.md                        (16,758 B, 336 L)- Historical optimization prompt
├── DEEPSEEK_BUILD_PROMPT.md                 (16,758 B, 336 L)- Duplicate/DeepSeek builder prompt
├── IMPLEMENTATION_PLAN.md                   (28,200 B, 400 L)- Multi-phase engineering plan
├── PHASE5_REPORT.md                         (11,188 B, 148 L)- Phase 5 VRAM optimization report
├── PHASE6_REPORT.md                         (9,187 B, 133 L) - Phase 6 HUD/safety optimization report
├── PHASE7_REPORT.md                         (34,172 B, 369 L)- Phase 7 acceptance report (qwen2.5:7b)
├── agent.py                                 (79,178 B, 1768 L)- Core orchestrator & CLI entry point
├── audio.py                                 (65,114 B, 1539 L)- Capture, Whisper STT, streaming/tiered TTS
├── benchmark_pipeline.py                    (13,352 B, 361 L)- Legacy Phase 0 pipeline profiler
├── bootstrap.py                             (13,510 B, 316 L)- Ollama daemon & model lifecycle manager
├── config.py                                (3,703 B, 72 L)  - Centralized env-overridable settings
├── hud.py                                   (16,596 B, 445 L)- Tkinter floating status pill overlay
├── install_startup.bat                      (1,360 B, 40 L)  - Registers Windows Startup .lnk shortcut
├── ira_memory.db                            (20,480 B)      - SQLite DB (memories=0, tasks=0, reminders=0)
├── jarvis_features.py                       (38,648 B, 917 L)- FastIntentRouter, reminders, weather, windows, math
├── memory.py                                (18,597 B, 532 L)- SQLite persistence CRUD & schema init
├── requirements.txt                         (190 B, 20 L)   - Declared pip dependencies
├── start_ira_background.vbs                 (770 B, 26 L)   - Headless pythonw.exe background launcher
├── test_acceptance.py                       (12,687 B, 280 L)- Security & resilience acceptance tests
├── test_hud.py                              (7,817 B, 212 L) - HUD queue & safety blocklist tests
├── test_jarvis_features.py                  (16,364 B, 371 L)- Jarvis extensions, routing, multi-LLM tests
├── test_model_memory.py                     (11,139 B, 268 L)- Ollama ctx/keep_alive/unload unit tests
├── test_push_to_talk.py                     (13,293 B, 346 L)- Mocked PTT hold/tap/barge-in tests
├── test_streaming.py                        (18,557 B, 448 L)- StreamingSentenceParser & ReAct tests
├── test_tools.py                            (66,996 B, 1781 L)- Comprehensive unit test suite
├── test_tts.py                              (8,604 B, 217 L) - Tiered TTS, cancellation & PyAV tests
├── tools.py                                 (66,209 B, 1697 L)- 20 OS/web/vision/shell tool definitions
└── tray.py                                  (8,717 B, 231 L) - pystray system tray icon & menu
```

> **Documentation Drift Note**: **No `README.md` exists** in the repository. `AGENTS.md`, `BUILDER_PROMPT.md`, and `PHASE7_REPORT.md` describe an older architecture (4 modules, `qwen2.5:7b`, `OLLAMA_NUM_CTX=2048`, 20 tools, 278 tests), whereas the live codebase now has 9 runtime modules, `qwen2.5:3b` (dynamically raised to `num_ctx=4096` in `agent.py:1695-1696`), 27 tools, `jarvis_features.py`, and 304 tests.

### 1.4 Application Entry Points
1. **Primary Live Entry Point — `agent.py:main()` (`agent.py:1659-1768`)**:
   - `python agent.py`: Live background voice service (PTT `Alt+S` hotkey, Faster-Whisper, HUD, System Tray, `ReminderScheduler`, `SingleInstanceLock`).
   - `--wake-word`: Enables passive hands-free `"Hey Ira"` / `"Hey Jarvis"` listening loop at startup (`agent.py:1663, 1717`).
   - `--text`: Interactive terminal REPL with slash commands (`/help`, `/briefing`, `/status`, `/reminders`, `/clear`, `exit`) without loading Whisper, HUD, or Tray (`agent.py:1709-1718, 1728-1759`).
   - `--query "<prompt>"`: Single-shot non-interactive query mode (`agent.py:1721-1726`); skips `SingleInstanceLock`, Whisper, HUD, and Tray.
   - `--doctor`: Hardware, CUDA DLL, Ollama, Piper, Edge-TTS, SQLite, and Tkinter diagnostic self-check (`run_doctor()`, `agent.py:1574-1656`).
   - `--provider {auto,ollama,openai,gemini}`, `--tts {tiered,edge,piper,pyttsx3}`, `--fast`: Runtime overrides (`agent.py:1664-1675, 1707`).
   - **Important Runtime Overrides inside `main()` (`agent.py:1690-1718`)**: Unlike unit tests importing `VoiceAssistantAgent` directly, `main()` mutates globals at runtime: switches `TTS_ENGINE` to `"tiered"` if `en_US-lessac-medium.onnx` exists, sets `OLLAMA_NUM_CTX=4096` if `"3b"` is in `OLLAMA_MODEL`, falls back `LLM_PROVIDER` to `"auto"` if Ollama is missing and cloud keys exist, and forces `fast_commands_first=True` for **all** live/text/query invocations (`agent.py:1707`).
2. **Windows Silent Startup Launchers**:
   - `start_ira_background.vbs` (`lines 1-26`): Runs `.venv\Scripts\pythonw.exe agent.py` hidden (`window style 0`).
   - `install_startup.bat` (`lines 1-40`): Creates `%APPDATA%\Microsoft\Windows\Start Menu\Programs\Startup\IraVoiceAssistant.lnk` pointing to `wscript.exe start_ira_background.vbs`.
3. **Diagnostic & Benchmark Entry Points**:
   - `benchmarks/run_final_benchmarks.py`, `benchmarks/run_phase5_benchmarks.py`, `benchmarks/validate_cuda_stt.py`, `benchmarks/measure_hardware_ptt_latency.py`, `benchmark_pipeline.py`.

### 1.5 Dependencies and Their Purposes (`requirements.txt` vs Installed `.venv`)

| Package | In `requirements.txt`? | Installed in `.venv`? | Actual Role & Verification Status |
| :--- | :--- | :--- | :--- |
| `faster-whisper`, `ctranslate2` | `faster-whisper` only | `1.2.1` / `4.8.3` | Local CUDA/CPU STT (`audio.py:962-1100`); `ctranslate2` also provides `cudnn` DLL dir. |
| `ollama` | Yes | `0.6.3` (CLI `0.40.19`) | Local LLM & VLM chat/pull/unload client (`agent.py`, `bootstrap.py`, `tools.py`). |
| `edge-tts`, `av`, `soundfile` | Yes | `7.3.1`, `18.1.0`, `0.14.0` | Cloud WebSocket TTS + PyAV/soundfile in-memory MP3 decoding (`audio.py:424-618`). |
| `piper-tts`, `onnxruntime` | `piper-tts` only | `1.8.0`, `1.31.0` (CPU) | Offline local ONNX neural TTS (`audio.py:620-693`) using `en_US-lessac-medium.onnx`. |
| `pyttsx3`, `pywin32`, `comtypes` | `pyttsx3` only | `2.99`, `312`, `1.4.17` | Offline Windows SAPI5 fallback TTS (`audio.py:725-745`). |
| `sounddevice`, `numpy`, `scipy` | Yes | `0.5.6`, `2.4.6`, `1.17.1` | PortAudio mic capture & speaker output (`audio.py`), benchmark resampling (`scipy`). |
| `keyboard`, `pyautogui`, `pygetwindow` | `keyboard`, `pyautogui` | `0.13.5`, `0.9.54`, `0.0.9` | Global hotkey (`Alt+S`), simulated keys/media keys, Win32 window enumeration (`pygetwindow` **missing from `requirements.txt`**). |
| `httpx` | **No** | `0.28.1` | Used by `agent.py:_chat_with_openai` (`lines 940-990`) and `ollama` SDK; **omitted from `requirements.txt`**. |
| `google-generativeai` | **Yes** | **NOT installed** | Legacy unused entry in `requirements.txt:18`; `agent.py:768-875` uses `urllib.request` REST directly instead. |
| `playwright`, `beautifulsoup4` | Yes | `1.64.0`, `4.15.0` | Headless Chromium & HTML text scraping for `web_research` / `read_webpage` (`tools.py:558-683`). |
| `pillow`, `pystray`, `psutil`, `pyperclip` | Yes | `12.3.0`, `0.19.5`, `7.2.2`, `1.11.0` | Screen capture (`ImageGrab`), tray UI, system telemetry/PID lookup, clipboard. |
| `pytest` | Yes | `9.1.1` | Runs the 304-test suite across 8 `test_*.py` files. |

---

## 2. Current Architecture

### 2.1 Architecture Diagram

```mermaid
flowchart TD
    User["User (Voice / Keyboard Alt+S / Tray / CLI)"] --> Lock["SingleInstanceLock (Win32 Mutex)"]
    User --> Hotkey["keyboard.add_hotkey('alt+s')"]
    User --> WakeLoop["_wake_word_worker / _continuous_session_worker"]
    User --> Tray["SystemTrayIcon (pystray Thread)"]

    Hotkey -->|"PTT Worker Thread"| AudioCap["AudioRecorder (sounddevice InputStream)"]
    WakeLoop -->|"record_wake_phrase"| AudioCap
    AudioCap -->|"Float32 16kHz PCM"| STT["WhisperTranscriber (faster-whisper CUDA int8_float16)"]
    STT -->|"Text Query"| Orch["VoiceAssistantAgent.process_user_query()"]
    Tray --> Orch

    Orch --> Meta["_handle_meta_voice_command()"]
    Orch -->|"fast_commands_first=True in main()"| FastRouter["FastIntentRouter (Regex Rules)"]
    FastRouter -->|"Matched"| ToolExec["execute_tool() (27 Tools)"]
    Orch -->|"No Fast Match"| LLM["Multi-Provider LLM Router (_chat_completion)"]

    LLM --> Ollama["Ollama Local API (qwen2.5:3b / Bootstrapper)"]
    LLM --> OpenAI["OpenAI-Compatible SSE (httpx)"]
    LLM --> Gemini["Gemini REST API (urllib)"]

    LLM -->|"tool_calls (max 4 turns, max 2 retries)"| TPE["ThreadPoolExecutor (<=4 workers)"]
    TPE --> ToolExec
    ToolExec --> Tools["tools.py (20) + jarvis_features.py (7)"]
    Tools --> SQLite[("ira_memory.db SQLite")]
    Tools --> Vision["Ollama moondream + ImageGrab"]
    Tools --> OS["Windows OS / Playwright / urllib"]

    Orch -->|"speak()"| TTSQueue["TextToSpeechService Queue + Worker Thread"]
    TTSQueue --> Edge["Edge-TTS PyAV Streaming (Cloud)"]
    TTSQueue --> Piper["Piper ONNX CPU (Local)"]
    TTSQueue --> SAPI5["pyttsx3 SAPI5 (Local)"]

    Reminder["ReminderScheduler (1Hz Daemon Thread)"] -->|"due_at <= now"| Orch
    Orch -->|"hud.queue.put()"| HUD["StatusHUD (Tkinter Thread, 25ms poll)"]
```

### 2.2 Component Responsibilities
| Module | Primary Symbols & Lines | Responsibility |
| :--- | :--- | :--- |
| `config.py` | `1-72` | Reads env vars for hotkey, LLM providers, Ollama ctx/keep-alive, Whisper params, VAD amplitude thresholds, Edge/Piper/pyttsx3 TTS, search dirs. |
| `agent.py` | `VoiceAssistantAgent` (`112-1571`), `SingleInstanceLock` (`67-98`), `main` (`1659-1768`) | CLI parsing, lifecycle, hotkey & wake-word workers, `FastIntentRouter` dispatch, ReAct tool loop, OpenAI/Gemini/Ollama transport, history trimming, logging. |
| `jarvis_features.py` | `FastIntentRouter` (`685-917`), `ReminderScheduler` (`258-308`), `window_control` (`437-517`), `calculate_expression` (`109-135`), `get_weather` (`315-366`), `get_daily_briefing` (`369-416`), `extract_wake_command` (`524-553`) | Zero-LLM regex router, persistent timer/reminder scheduler, AST math evaluator, `wttr.in` weather, PyGetWindow/PyAutoGUI window controls, 7 extra tool schemas. |
| `audio.py` | `setup_cuda_dll_paths` (`27-143`), `StreamingSentenceParser` (`150-348`), `TextToSpeechService` (`360-959`), `WhisperTranscriber` (`962-1100`), `AudioRecorder` (`1165-1539`), `play_*_beep` (`1103-1162`) | Dynamic CUDA cuBLAS/cuDNN DLL wiring, Faster-Whisper loading/warmup/STT, PTT hold vs tap vs wake-phrase capture, async Edge-TTS + PyAV + Piper + SAPI5 worker. |
| `tools.py` | `TOOLS_SCHEMA` (`1299-1673`), `AVAILABLE_FUNCTIONS` (`1676-1697`), 20 functions (`58-1295`) | Local app launch, web search/scrape, YouTube opener, file search/read, clipboard, active window, `analyze_screen`, `type_text`, `press_hotkey`, guarded `run_terminal_command`. |
| `bootstrap.py` | `OllamaBootstrapper` (`89-316`), `get_ollama_executable` (`21-44`), `is_model_installed` (`55-86`) | Auto-starts `ollama serve` silently (`CREATE_NO_WINDOW`), 60s cached health check, auto-pull missing models, `keep_alive` retention/eviction & VRAM warmup. |
| `memory.py` | `init_db` (`43-81`), `save_memory` (`84-135`), `recall_memory` (`138-202`), `manage_todo` (`205-359`), reminders CRUD (`362-532`) | SQLite CRUD over `memories`, `tasks`, `reminders` tables in `ira_memory.db`. |
| `hud.py` | `StatusHUD` (`26-445`) | Dedicated Tkinter UI thread polling `queue.Queue` every `25ms` to draw a borderless, topmost animated status pill with auto-hide timers. |
| `tray.py` | `SystemTrayIcon` (`54-231`), `create_tray_icon_image` (`14-51`) | Background `pystray` icon with Listen, Wake-Word toggle, Daily Briefing, Show HUD, Open Logs, Clear History, Exit actions. |

### 2.3 Communication Between Modules
- **Shared Mutable Globals (`config`)**: `agent.py:main()` mutates `config.LLM_PROVIDER`, `config.TTS_ENGINE`, and `config.OLLAMA_NUM_CTX` dynamically at startup (`agent.py:1672-1696`), causing runtime behavior to differ from static values in `config.py`.
- **In-Process Thread Topology** (up to ~10+ threads live simultaneously):
  1. Main thread (`run_push_to_talk_loop`, `agent.py:1530-1571`, sleeping `0.1s` after keyboard hook registration).
  2. `keyboard` hook listener thread (Win32 low-level keyboard hook calling `on_hotkey_pressed`).
  3. On-demand `Ira-PTT-Worker` daemon thread per hotkey press (`agent.py:323-327`).
  4. Optional `Ira-WakeWord-Worker` (`agent.py:339-344`) OR `Ira-Continuous-Session` (`agent.py:251-257`).
  5. `TTS-Worker` daemon thread + `TTS-AsyncIO` daemon event loop thread (`audio.py:385-406, 747`) + transient `TTS-PreloadWorker` threads (`audio.py:717-721`).
  6. `Ira-Reminder-Scheduler` daemon thread (`jarvis_features.py:275-280`, polling SQLite every `1.0s`).
  7. `Ira-HUD-Worker` Tkinter mainloop thread (`hud.py:319-436`, communicating via thread-safe `queue.Queue` + generation counter).
  8. `pystray` tray thread + transient `Ira-Tray-Briefing` / `Ira-Model-Retainer` threads (`agent.py:284, 592`).
  9. `ThreadPoolExecutor(max_workers<=4)` spawned per multi-tool LLM turn (`agent.py:1412`).
- **External IPC**: HTTP/JSON to local Ollama daemon (`http://127.0.0.1:11434`), HTTPS/SSE to `api.openai.com` or HTTPS REST to `generativelanguage.googleapis.com`, WebSocket to Edge-TTS cloud service, HTTPS to `wttr.in` & DuckDuckGo Lite, CDP/headless Chromium via Playwright, direct SQLite file connections opened/closed per operation (`memory.py:30-40`).

### 2.4 Complete Execution Flow (Voice Input -> Action -> Spoken Response)

```mermaid
sequenceDiagram
    participant U as User
    participant KB as keyboard Hook
    participant AR as AudioRecorder
    participant WH as WhisperTranscriber (CUDA)
    participant AG as process_user_query()
    participant FR as FastIntentRouter
    participant LLM as _chat_completion()
    participant TL as Tool Execution
    participant TTS as TextToSpeechService

    U->>KB: Hold/Tap Alt+S
    KB->>AG: on_hotkey_pressed() [barge-in stops TTS if speaking]
    AG->>AR: record_push_to_talk() [start beep, InputStream 16kHz]
    U->>AR: Speaks command + releases Alt+S
    AR-->>AG: float32 numpy PCM [stop beep]
    AG->>WH: transcribe(audio) [beam=1, Silero VAD]
    WH-->>AG: transcript string
    AG->>AG: _handle_meta_voice_command()
    alt fast_commands_first=True (always True in main())
        AG->>FR: try_handle(transcript)
        alt Regex matches
            FR->>TL: execute_tool(name, args)
            TL-->>AG: result dict -> template reply
            AG->>TTS: _speak_and_finish()
        else No regex match
            AG->>LLM: _chat_completion(messages, 27 schemas, stream=True)
        end
    end
    loop while turn < max_tool_turns (4)
        LLM-->>AG: tool_calls or final text
        alt tool_calls present
            AG->>TL: parallel ThreadPoolExecutor + ReAct retry (<=2)
            TL-->>AG: tool outputs appended to messages
        else no tool_calls
            Note over AG: Breaks loop early with final_text!
        end
    end
    Note over AG,TTS: StreamingSentenceParser ONLY runs if loop hit turn==4
    AG->>TTS: speak(reply) [split_into_sentences -> Edge/PyAV -> Piper -> SAPI5]
    TTS-->>U: Audio playback via sounddevice
```

**Important Behavioral Reality in Step 11 (`process_user_query`, `agent.py:1358-1528`)**:
- The streaming LLM-to-TTS sentence pipeline (`StreamingSentenceParser`, `agent.py:1480-1520`) is **dead code for standard 0-turn conversations and 1–3 turn tool queries**: line 1360 calls `_chat_completion(..., stream=True)` *without* `on_content_chunk`, breaks early at line 1395 when `not tool_calls`, skips line 1480 (`if not final_text:`), and waits for full LLM completion before calling `_speak_and_finish()`. Real-time sentence streaming only fires if `max_tool_turns` (`4`) is completely exhausted!

---

## 3. AI and Intelligence

### 3.1 LLM Providers and Models
- **Default Local Model (`config.py:16-20`, `agent.py:1695-1696`)**: `OLLAMA_MODEL="qwen2.5:3b"`, `VISION_MODEL="moondream"`. When running a `"3b"` model in CLI/live mode without an explicit `OLLAMA_NUM_CTX` env var, `agent.py:1695-1696` raises `OLLAMA_NUM_CTX` from `2048` to `4096`. Live check earlier confirmed `qwen2.5:3b` and `moondream:latest` are installed in Ollama. Note that `PHASE7_REPORT.md` & `final_acceptance_report.json` evaluated **`qwen2.5:7b` at `num_ctx=2048`**, whereas current production defaults to **`qwen2.5:3b` at `num_ctx=4096`**.
- **Cloud / Auto Routing (`agent.py:1199-1274`)**:
  - `ollama` (default): Calls `ollama.Client.chat(...)`, auto-retrying via `OllamaBootstrapper.ensure_server_running()` on failure. Note: when Ollama is not running, the first failure waits for both stream AND non-stream calls inside `_chat_with_ollama` (`agent.py:1046-1094`) before `_chat_completion` triggers recovery (`~12s` wasted in `logs/ira.log:104-109`).
  - `openai`: Uses `httpx.Client(timeout=20.0)` SSE streaming to `config.OPENAI_BASE_URL` (default `gpt-4o-mini`); supports OpenAI-compatible servers (Groq/OpenRouter/LM Studio). **Verified Host State**: `OPENAI_API_KEY` (`len=164`) is present in host environment (note: prior live check observed quota/rate limit HTTP `429`).
  - `gemini`: Uses raw `urllib.request.urlopen(..., timeout=15)` against `generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent`; **non-streaming only** (`stream` parameter ignored in `agent.py:1209`), falls back silently to Ollama if `GEMINI_API_KEY` is missing when called directly (unless `LLM_PROVIDER == "gemini"`). Currently `GEMINI_API_KEY` is `<UNSET>`.
  - `auto`: Cascades Ollama -> Gemini -> OpenAI.

### 3.2 Prompt Engineering
- **System Prompt (`agent.py:101-109`)**:
  - Only **9 lines / ~105 words** enumerating all 27 tools in 4 bullet groups (`PC/Apps/Windows`, `Files/Clipboard`, `Web/Media/Vision`, `Memory/Tasks/Timers`) and two instructions: *"Never guess system metrics (CPU, RAM, disk, battery) or file contents—always call `get_system_status` or the relevant tool first"* and *"Keep spoken replies natural, direct, and brief (1-2 sentences)."*
  - **Missing Prompt Scaffolding**: No current date/time/username/OS/working-directory context in system prompt; no disambiguation rules between overlapping tools (`open_application` vs `open_file_or_folder` vs `window_control`, or `web_research` vs `google_search`); no multi-step planning format; no confirmation policy for dangerous actions; no dynamic memory injection.
- **ReAct Error Reflection Prompt (`agent.py:1436-1439`)**: Hardcoded instruction telling the LLM to reason and retry when a tool returns `status == "error"` or `"error"` substring in a string result.
- **Whisper Bias Prompt (`config.py:40-43`)**: `"Ira, Windows, VS Code, PowerShell, Terminal, Chrome, YouTube, GitHub, Python, system control."`

### 3.3 Intent Recognition
Two competing layers exist:
1. **`_handle_meta_voice_command()` (`agent.py:1276-1285`)**: Exact lowercase string match for toggling wake-word mode (`"enable wake word"`, `"go hands free"`, `"disable wake word"`, etc.). No fuzzy matching.
2. **`FastIntentRouter.try_handle()` (`jarvis_features.py:702-917`)**: Enabled by default in `main()` (`use_fast_first=True`, `agent.py:1707`) even though `VoiceAssistantAgent.__init__` defaults it to `False` (`agent.py:125`). Uses 13 ordered regex sections (identity, time/date, briefing, weather, reminders, media/system, windows, system status, active window/clipboard, YouTube/Google/web/files, open app, todo/memory, math).
   - **Critical Defect**: Regex patterns are greedy and catch multi-intent or natural phrasing before the LLM ever runs. Example verified in `logs/ira.log:171-175`: `'Open the folder FileHandling on desktop.'` matched rule 11 `m_open` -> executed `open_application(app_name='the folder filehandling on desktop')` -> crashed with `FileNotFoundError`. Rule 7 `m_focus` (`^(?:focus|switch to)\s+(?:window\s+)?(.+)$`) similarly hijacks `"Switch to the previous window"`.

### 3.4 Tool Calling
- **Schema Volume**: All **27 tool schemas** (`tools.TOOLS_SCHEMA` 20 + `jarvis_features.JARVIS_TOOLS_SCHEMA` 7) are sent on *every* planning iteration (`agent.py:199-201, 1353`). No dynamic tool retrieval/filtering exists. Passing 27 schemas consumes a large chunk of prompt tokens on a 3B model and increases mis-selection latency.
- **Validation & Dispatch (`agent.py:672-725, 1409-1416`)**:
  - Parses string JSON or dict arguments, validates `parameters.required`, times calls monotonically, catches `TypeError` and general `Exception`.
  - Executes multiple tool calls returned in one assistant turn concurrently via `ThreadPoolExecutor(max_workers=min(len(tool_calls), 4))` (`agent.py:1412`).
  - **Gap**: Does not check whether multiple tools share mutable state (e.g., `type_text` + `press_hotkey` or `open_application` + `type_text` racing out of order when parallelized) and does not coerce argument types beyond JSON parsing.

### 3.5 Task Planning and Reasoning
- Bounded ReAct loop (`max_tool_turns=4`, `agent.py:1358`) with per-tool reflection retries (`max_retries=2`, `agent.py:1430-1468`).
- **No explicit task decomposition, DAG state tracker, goal stack, or post-action environment check.**
- **Critical Message-History Bug in ReAct Retry (`agent.py:1443-1476`)**:
  - After appending an `assistant` message with `tool_calls`, if a tool fails, lines `1443-1452` append a `"tool"` result AND a `"user"` reflection prompt inside the loop over `raw_results`, call `_chat_completion`, overwrite `fn_name` if the retry ran a different tool, and then at line `1471-1476` unconditionally append a **second `"tool"` message with the same `tool_call_id`** (`tc_id`). This breaks OpenAI/Gemini tool-call adjacency (`assistant(tool_calls)` -> `tool(tc_id)`) and emits duplicate/mismatched `tool_call_id` records.
  - Furthermore, `"error" in tool_result.lower()` (`line 1426`) on raw string results can false-positive if a file or webpage contains the word `"error"`.

### 3.6 Context Management
- **Token Window vs Empirical Trade-off**: `config.py:18` sets `OLLAMA_NUM_CTX = 2048`, justified by `PHASE5_REPORT.md` / `benchmarks/phase5_report.json:99-114` which measured `qwen2.5:7b` at `num_ctx=4096` incurring a `14.45s` cold-start penalty vs `8.39s` at `2048`. However, `agent.py:1695-1696` overrides `OLLAMA_NUM_CTX = 4096` dynamically for `qwen2.5:3b` to fit all 27 tool schemas. No token counting/budgeting happens before requests; long `read_file_contents` (`8000 chars`) or `read_webpage` (`4000 chars`) outputs plus 27 schemas can silently push older context out in Ollama.
- **Rolling History Slicing Bug (`_trim_history`, `agent.py:727-734`)**:
  - Slices `self.messages = [system_msg] + self.messages[-max_history_messages:]` (`max_history_messages=10`). Because tool-use turns append `[assistant(tool_calls), tool(...), ...]` across 3+ messages per query, slicing blindly at `-10` can cut off an `assistant(tool_calls)` message while leaving its orphaned `"tool"` message at index `1`, causing strict cloud providers (OpenAI/Gemini) to return `400 Bad Request` on subsequent turns.

### 3.7 Memory Implementation
- `memory.py` (`lines 43-81`) creates 3 SQLite tables in `ira_memory.db` (`memories(id, key, content, created_at)`, `tasks(id, title, status, created_at)`, `reminders(id, message, due_at, status, created_at)`).
- **Verified Runtime State**: Read-only inspection of `ira_memory.db` (`task-354`) confirms all 3 tables exist and contain **`0 rows` each**.
- **Architectural Limitations**:
  - **Manual-only Recall**: Saved memories are **never automatically retrieved and injected** into `SYSTEM_PROMPT` or query context—the 3B LLM must spontaneously decide to call `recall_memory`.
  - **Keyword `LIKE` Search Only**: `recall_memory` (`memory.py:157-166`) performs `LOWER(key) LIKE ? OR LOWER(content) LIKE ?` substring matching—no vector embeddings, FTS5 ranking, entity normalization, or key deduplication (`save_memory` blindly `INSERT`s duplicate keys on updates).
  - **No Episodic / Session Persistence**: `self.messages` lives purely in RAM; closing IRA erases conversation history completely.

### 3.8 Local vs Cloud Processing
| Capability | Default Production Path (`main()`) | Local Capability | Cloud Dependency |
| :--- | :--- | :--- | :--- |
| **STT** | Faster-Whisper `small` (CUDA `int8_float16`) | 100% Local (CPU `int8` fallback) | Model cache only on first download (`local_files_only=True` first). |
| **LLM** | Ollama `qwen2.5:3b` (`ctx=4096`) | 100% Local (`bootstrap.py` auto-starts server) | Optional OpenAI/Gemini/Auto. |
| **Vision** | Ollama `moondream:latest` | 100% Local | Fallback text uses local Win32 window info. |
| **TTS** | `"tiered"` (`agent.py:1692` when Piper file exists): Edge-TTS -> Piper ONNX -> SAPI5 | Piper (`en_US-lessac-medium.onnx` CPU) + `pyttsx3` SAPI5 | Edge-TTS requires Microsoft WebSocket endpoint; when `TTS_ENGINE="edge"` directly (`config.py:56`), **skips Piper** because `TTS_AUTO_FALLBACK_PIPER` is unset (`audio.py:816`). |
| **Web / Weather** | `wttr.in` JSON, DuckDuckGo Lite, Playwright Chromium | None (web tools fail offline) | Requires live internet access. |

---

## 4. Voice System

### 4.1 Speech-to-Text Implementation (`WhisperTranscriber`, `audio.py:962-1100`)
- **CUDA DLL Bootstrapping (`setup_cuda_dll_paths`, `audio.py:27-147`)**: Runs at module import time! Scans `.venv`, `sys.base_prefix`, `site.getsitepackages()`, and `CUDA_PATH` for `cublas64_*.dll` / `cudnn64_*.dll`, calls `os.add_dll_directory`, retains handles in `_DLL_HANDLES`, and prepends to `PATH`.
  - **Fragility Verified in `benchmarks/phase1_stt_validation.json:3-7`**: `.venv` lacks `torch`; IRA relies on an **external host installation** (`C:\Users\divya\AppData\Local\Programs\Python\Python311\Lib\site-packages\torch\lib`) for `cublas64_12.dll` while pulling `cudnn` from `.venv\...\ctranslate2`. Removing or upgrading that external Python 3.11 environment will silently break CUDA STT and degrade Whisper by ~15x onto CPU.
- **Model Config & Lifecycle**: Loads `small` model preferring `local_files_only=True`, tries CUDA `int8_float16` -> `float16` -> CPU `int8`. Runs a `0.1s` dummy zero-tensor `_warmup_forward_pass()` (`audio.py:972-983`) at startup.
- **Transcription Parameters (`audio.py:1078-1089`)**: `beam_size=1`, `language=None` (auto-detect), `vad_filter=True` (`min_silence_duration_ms=300`), `condition_on_previous_text=False`, `no_speech_threshold=0.55`.
- **Empirical Issue Observed in `logs/ira.log`**: Auto language detection reported low confidence on short utterances (`prob=0.27` on `'Hello, hello.'` line 151, `prob=0.33` hallucinating `'Oh, ffff.'` on `0.73s` breathing/noise clip line 189). `WHISPER_LANGUAGE=None` trades accuracy/hallucination resistance on short English commands for multilingual detection.

### 4.2 Text-to-Speech Implementation (`TextToSpeechService`, `audio.py:360-959`)
- **Thread & Queue Model**: Bounded `queue.Queue(maxsize=32)` fed by `speak()` (`split_into_sentences`), drained by daemon `_tts_worker` (`audio.py:747-863`), paired with a dedicated `TTS-AsyncIO` daemon event loop thread for `edge-tts`.
- **Edge-TTS (`audio.py:481-618`)**: Streams MP3 WebSocket chunks (`en-US-AriaNeural`), decodes packets frame-by-frame via PyAV (`av.CodecContext.create("mp3", "r")`) directly to `sounddevice.OutputStream(samplerate=24000, channels=1, dtype="float32")`, triggers background pre-synthesis (`TTS-PreloadWorker`) of queued sentence `N+1` while playing sentence `N`, with zero temp files. Falls back to full-buffer `soundfile` decode if `av` fails.
- **Piper ONNX (`audio.py:620-693`)**: Pre-warmed at `VoiceAssistantAgent.__init__` only if `TTS_ENGINE in ("piper", "tiered", "auto")` (`audio.py:391-392`); synthesizes all chunks into memory (`list(self._piper_voice.synthesize(text))` — **not streamed chunk-by-chunk to `OutputStream`**!) at `22050 Hz`.
- **`pyttsx3` SAPI5 (`audio.py:725-745`)**: Lazy COM initialization (`pythoncom.CoInitialize`) on worker thread.
- **Code Defects Found**:
  1. `TTS_AUTO_FALLBACK_PIPER` (`audio.py:816`) does not exist in `config.py`, making Piper unreachable in `"edge"` mode unless `"tiered"` is explicitly enabled.
  2. `agent.py:1514` calls `self.tts.speak(" ", streaming=False, on_done=self.hud.idle)`, which hits the early-return guard in `audio.py:876-882` (`if not text.strip(): on_done(); return`), firing `hud.idle()` **immediately before queued sentences finish playing**.
  3. As noted in Section 2.4, `StreamingSentenceParser` (`audio.py:150-348`) is bypassed on normal replies because `process_user_query` only attaches `on_content_chunk` after exhausting `max_tool_turns=4`.

### 4.3 Wake-Word Detection
- **Current Design**: **No dedicated acoustic wake-word model exists.** Both `_wake_word_worker` (`agent.py:413-442`) and `_continuous_session_worker` (`agent.py:505-584`) call `AudioRecorder.record_wake_phrase()` (`audio.py:1458-1539`) in an infinite loop, capture audio whenever peak sample amplitude exceeds `350.0` (`~-39.4 dBFS`), send the entire clip to `WhisperTranscriber` (`small` on CUDA!), and match leading words with regex `extract_wake_command()` (`jarvis_features.py:524-553`: `"hey ira"`, `"ira"`, `"okay ira"`, `"ok ira"`, `"hey jarvis"`, `"jarvis"`).
- **Problems**:
  - Any desk bump, fan noise spike, cough, keystroke, or background TV above `350.0` triggers a full GPU Whisper transcription (`~214–500ms` CUDA compute burst).
  - Opens and tears down a PortAudio `sd.InputStream` every `2.2s` (`listen_window_sec`) when quiet, causing continuous driver open/close churn and missed audio during stream restarts (`>100ms` PortAudio teardown gaps visible in PTT teardown measurements).
  - High false-trigger risk on conversational words or homophones (`"era"`, `"ira"` inside non-wake speech—note regex forces start-of-utterance match, so background speech *before* `"Hey Ira"` in the same `0.35s` pre-roll or utterance breaks wake detection!).

### 4.4 Continuous Listening & Loop Duplication
- Continuous listening is disabled by default (`WAKE_WORD_ENABLED=False`, `config.py:24`) and uses **two duplicated implementations**: `_wake_word_worker` (activated via `--wake-word` or tray toggle) and `_continuous_session_worker` (activated via `start_session()` / `toggle_session()`). Neither is bound to a default hotkey (`Alt+S` only triggers `_push_to_talk_worker` in `on_hotkey_pressed`). Notice `_continuous_session_worker` is **not** wired to `main()` at all unless `toggle_session()` is invoked programmatically!

### 4.5 Voice Activity Detection (VAD)
- **Capture-time VAD** (`record_push_to_talk` tap mode `audio.py:1308-1328`, `record_until_silence` `audio.py:1420-1432`, `record_wake_phrase` `audio.py:1500-1524`): Uses naive peak sample amplitude (`float(np.max(np.abs(chunk))) * 32767.0 >= 350.0`). Has **no noise-floor adaptation, no zero-crossing/spectral speech classification, and no neural VAD** during live recording. In `tap` mode it polls `_latest_chunk_energy` every `10ms` while PortAudio callbacks may arrive less frequently, risking inaccurate `silence_accumulated` accounting (every `10ms` poll increments silence even before a new audio buffer arrives!).
- **Post-capture VAD**: `faster-whisper` runs Silero VAD internally *after* recording ends (`vad_filter=True`, `min_silence_duration_ms=300`).

### 4.6 Interruption Handling (Barge-In & Cancellation)
- **What Works**: Pressing `Alt+S` while `self.tts.is_speaking` is True (`agent.py:306-311`) invokes `tts.stop_speaking()` (`audio.py:921-944`), which increments `_speech_generation`, sets `_cancel_speech`, calls `sd.stop()`, drains queued items, waits `50ms`, and starts recording the new command.
- **Severe Gaps**:
  1. **No Voice Barge-In / No AEC**: `_wake_word_worker` and `_continuous_session_worker` sleep `0.15s` in a busy check whenever `tts.is_speaking` is True (`agent.py:418, 511`). You cannot say *"Hey Ira, stop"* while IRA is talking.
  2. **Hotkey Locked Out During Thinking/Tools (`agent.py:313`)**: `on_hotkey_pressed` rejects presses if `self._is_recording_active or self.is_processing`. You cannot interrupt a slow LLM stream, runaway ReAct loop, or hung web scrape with `Alt+S`.
  3. **Incomplete `Edge-TTS` Abort**: `fut.result(timeout=15.0)` (`audio.py:582`) blocks `_tts_worker`; while the async loop checks `_cancel_speech` per chunk, a stalled WebSocket connection blocks `_tts_worker` for up to `15s` without `fut.cancel()`.
  4. **`_cancel_speech` Sticky Edge Case**: `stop_speaking()` sets `_cancel_speech`, but only `_tts_worker` clears `_cancel_speech` when it happens to pop an item from the queue (`audio.py:761-764, 777-780`). If `stop_speaking()` drained the queue completely *before* the next wake-up and `_trigger_background_presynthesis` was running concurrently, subtle race windows exist (`test_tts.py` only tests sequential post-cancel enqueueing).

### 4.7 Latency and Reliability Issues
Distinguishing **Phase 7 synthetic/7B benchmarks** (`benchmarks/final_acceptance_report.json`) vs **live `2026-11-29` runtime logs** (`logs/ira.log`):

| Stage | Phase 7 Benchmark (`qwen2.5:7b`, `ctx=2048`, synthetic) | Live Observed (`logs/ira.log`, `qwen2.5:3b`, `ctx=4096`) | Key Bottleneck / Variance Source |
| :--- | :--- | :--- | :--- |
| **PTT Key Release** | `0.004ms` halt / `146.4ms` PortAudio teardown | `160.3–175.3ms` release-to-stop (`logs/ira.log:146,166,184`) | PortAudio `sd.InputStream` close latency (`~145–227ms`), not Python lock halt. |
| **STT (Whisper `small` CUDA)** | `214.0ms` warm median (`float16`, 4.08s audio); `1,825ms` cold | `438.3ms` (`1.64s`), `497.9ms` (`4.84s`), `1,204.5ms` (`0.73s` noise!) | Auto-language detection + Whisper hallucinations on noisy/short clips; external global Python 3.11 CUDA DLL dependency. |
| **LLM Inference** | `597.9ms` warm TTFT, `913.6ms` total (`7,682ms` cold load) | `51.2–752.1ms` TTFT, `489.8–902.2ms` total warm (`logs/ira.log:155-156,193-194`) | 27 tool schemas in `num_ctx=4096`; if Ollama daemon is down, first failure wastes ~12s before bootstrap (`logs/ira.log:104-109`). |
| **TTS First Audible** | `806.3ms` Edge first chunk (`1,379.6ms` in E2E) / `2,301.4ms` Piper median (`2,234–5,781ms`) | Edge first bytes: **`1,166.2–4,828.2ms`** (`logs/ira.log:115,160,162,180,198`). Piper cold: **`9,213ms`** synth / `16.14s` cold load+synth (`logs/ira.log:79,125`), `363.8ms` warm. | Edge-TTS cloud WebSocket variance up to **4.83s**! Piper cold ONNX model load takes ~7–9s on CPU unless pre-warmed. |
| **E2E Voice Turn** | `3,875.9ms` median (`p95=4,430ms`) | Fast path: `6.5ms` enqueue + `1,521ms` Edge = ~2.2s (`logs/ira.log:172-181`). LLM path: ~2.9–3.1s warm. | Non-streaming `process_user_query` + cloud Edge-TTS round-trip dominates UX latency. |

---

## 5. Computer Control

### 5.1 Application Launching and Closing
- **Launching (`open_application`, `tools.py:28-109`)**: Hardcodes 19 alias keys mapping to 10 Windows targets (`chrome.exe`, `notepad.exe`, `calc.exe`, `explorer.exe`, `code.cmd`, `wt.exe`, `cmd.exe`, `powershell.exe`, `taskmgr.exe`, `cmd.exe /c start ms-settings:`) plus substring scan, then `subprocess.Popen(target_cmd, shell=needs_shell)`.
  - Fails with `FileNotFoundError` for executables not on `PATH` (e.g., standard Chrome/Edge/Spotify/Discord/Steam installs registered in Windows `App Paths`, Store/UWP MSIX apps, Start Menu `.lnk` shortcuts).
  - Does not track launched `PID` / `HWND` or confirm the window actually appeared.
- **Closing**: **No `close_application` tool exists.** `window_control("close")` (`jarvis_features.py:491-493`) blindly presses `Alt+F4` on whatever window currently happens to have keyboard focus!

### 5.2 Window Management (`window_control`, `jarvis_features.py:423-517`)
- Supports 10 actions via `PyGetWindow` and `PyAutoGUI`: `list`, `focus`, `minimize`, `maximize`, `restore`, `close`, `switch`, `snap_left`, `snap_right`, `show_desktop`.
- **Weaknesses**:
  - `switch` only sends a single `Alt+Tab`, ignoring target names; meanwhile `FastIntentRouter` (`jarvis_features.py:815`) routes `"switch to <anything>"` into `focus(target=<anything>)`, breaking relative commands like `"switch to the previous window"`.
  - `focus` picks `matches[0]` by blind substring match and calls `win.activate()` (often blocked by Windows Foreground Lock Timeout, falling back to `win.minimize(); win.restore()` flicker).
  - No multi-monitor move, virtual desktop switching, PID disambiguation, or window bounds inspection.

### 5.3 Keyboard and Mouse Automation
- **Keyboard (`type_text`, `press_hotkey`, `tools.py:1006-1062`)**: Blind `pyautogui.write(text, interval=0.01)` and `pyautogui.hotkey(*clean_keys)`. No target-window verification beforehand (`type_text` will gladly type passwords or commands into the wrong window if focus changed), fails on non-ASCII / Unicode characters with `pyautogui.write()`, and lacks key hold/release or special-key normalization validation.
- **Mouse Automation**: **Completely absent (`0` tools)** — cannot move cursor, left/right/double click, drag, hover, or scroll (`pyautogui.click` / `scroll` / `moveTo` are nowhere in `tools.py` or `jarvis_features.py`).

### 5.4 Browser Automation
- **`web_research` & `read_webpage` (`tools.py:499-674`)**: Transient headless Playwright (`p.chromium.launch(headless=True)`) or `urllib` + `BeautifulSoup` text extraction. Closes the browser immediately on return.
- **`google_search` & `play_youtube_video` (`tools.py:112-147, 677-731`)**: Opens static URLs in the OS default browser via `webbrowser.open()`. Note: `play_youtube_video` scrapes YouTube search HTML via `re.findall(r'watch\?v=([a-zA-Z0-9_-]{11})', html)` and opens `matches[0]` directly, bypassing interactive choice and risking promoted/broken video IDs.
- **Gaps**: Zero persistent browser context/session, zero DOM element click/type/scroll/select, zero authenticated profile cookies, zero active-tab inspection or control (cannot interact with user's open Chrome/Edge tabs via CDP or Playwright).

### 5.5 Screen Capture and Understanding (`analyze_screen`, `tools.py:911-1003`)
- Captures primary display using `PIL.ImageGrab.grab()`, saves temp PNG, sends to local Ollama `moondream` VLM, falls back to `get_active_window_info()`.
- **Limitations**:
  - Single-monitor only (`all_screens=True` omitted).
  - Fails under Session 0, UAC secure desktop, lock screen, or certain exclusive DirectX surfaces (`Screen capture could not access display`).
  - Returns unstructured natural language prose with **zero bounding boxes, zero OCR text coordinates, zero Windows UI Automation (UIA) control tree** — unsuitable for GUI grounding ("click the second result").
  - Running `moondream` concurrently with `Faster-Whisper` + `qwen2.5:3b` (`ctx=4096`) pressures the 6 GiB RTX 4050 VRAM budget.

### 5.6 File System Operations
- **Tools Available**: `search_local_files`, `open_file_or_folder`, `read_file_contents` (`tools.py:150-334`).
- **Critical Gaps**:
  - `search_local_files` walks `Desktop`, `Documents`, `Downloads` (`max_depth=3`) then `C:\Users` (`max_depth=2`), checks `query_lower in filename.lower()`, and stops at the **first 5 filesystem hits** with **no sorting by `mtime`, no extension filter, no file size/date metadata**. Finding "the latest PDF" or "largest zip" is unsupported natively.
  - `read_file_contents` hardcodes an allowlist of **6 extensions** (`{".txt", ".md", ".py", ".json", ".csv", ".log"}`, `tools.py:260`) — **cannot read `.pdf`, `.docx`, `.xlsx`, `.xml`, `.yaml`, `.ps1`, `.bat`, `.ini`**. Truncates silently at `8000` chars.
  - No dedicated file management tools (`create_file`, `write_file`, `move_file`, `copy_file`, `delete_to_recycle_bin`, `list_directory` sorted by metadata). Agents must drop down to raw `run_terminal_command`.

### 5.7 Windows Integration
- Implemented: Win32 named mutex (`SingleInstanceLock`), VBS/Batch Startup registration, `pystray` tray icon, `ctypes.windll.user32` foreground window + `LockWorkStation` + virtual key events (`0xAF`/`0xAE`/`0xAD`/`0xB3`/`0xB0`), `winsound` tones.
- Missing: Windows UI Automation (`uiautomation` / COM `IUIAutomation`) for semantic control inspection & clicking; WinRT/toast notifications; Windows Search Index (`WSearch` / Everything SDK) for instant file queries; UAC/UIPI elevation handling (`keyboard` hooks and `pyautogui`/`ctypes` input synthesis fail silently when an elevated/admin window such as Task Manager or Admin PowerShell is focused).

### 5.8 Multistep Task Execution
- Handled only via a flat `while turn < max_tool_turns` (`4`) ReAct loop (`agent.py:1358-1476`).
- **Why Complex Workflows Break**:
  1. `FastIntentRouter` (`agent.py:1341-1356`) frequently intercepts compound commands on word 1 (e.g., `"Open YouTube and search for a song"`) before the LLM ever sees them.
  2. `max_tool_turns=4` caps total LLM planning rounds tightly for multi-step workflows (remember 1 turn = 1 batch of calls, and final summary after 4 turns disables tools!).
  3. No observation-action-verification loop: if `open_application("notepad")` is followed by `type_text("hello")` in the same turn or next turn before Notepad finishes creating its window, `type_text` types into the previous foreground window!

---

## 6. Implementation Status

Classification strictly uses the 6 requested categories, backed by verified source symbols, line numbers, and observed test/log behavior:

| Feature / Subsystem | Status | Evidence (`File:Symbol:Lines`) & Audit Justification |
| :--- | :--- | :--- |
| **Deterministic Unit & Contract Test Suite (`pytest`)** | **Verified working** | `.\.venv\Scripts\pytest.exe -q` ran live in audit (`task-354`): **304 passed in 91.32s** across all 8 `test_*.py` files (predominantly mocked hardware/cloud/Ollama). |
| **CUDA Faster-Whisper STT Loading & Inference** | **Verified working** | `audio.py:setup_cuda_dll_paths:27-147`, `WhisperTranscriber:962-1100`. Verified live in `agent.py --doctor` (`small` CUDA `int8_float16`) & live PTT logs (`logs/ira.log:131-190`, `438–1204ms`). Relies on external global Python 3.11 `torch\lib` DLLs. |
| **Ollama Auto-Bootstrap, Warmup & Eviction** | **Verified working** | `bootstrap.py:OllamaBootstrapper:89-316`. Verified live in `logs/ira.log:137-143` (silent `ollama serve` recovery in `11.10s`, `qwen2.5:3b` warmup). Note: calling `ollama list` directly via shell when stopped failed GUI init (`task-316`); `bootstrap.py` spawns `ollama.exe serve` cleanly. |
| **SQLite Schema & Reminder Scheduler (`memory.py` + `jarvis_features.py`)** | **Verified working** | `memory.py:init_db:43-81`, `save_memory:84-135`, `manage_todo:205-359`, `add/list/get_due/cancel_reminder:362-532`; `jarvis_features.py:ReminderScheduler:258-308`. Verified schema in `ira_memory.db` + deterministic isolated-DB unit tests (`test_tools.py`, `test_jarvis_features.py`). Currently empty (`0` rows). |
| **Safe AST Math Evaluator (`calculate_expression`)** | **Verified working** | `jarvis_features.py:_eval_ast_node:62-135`. Verified rejecting `__import__` injection while computing arithmetic/percentages/roots (`test_jarvis_features.py:41-61`). |
| **Push-to-Talk & Tap Capture (`record_push_to_talk`)** | **Implemented but unverified** | `audio.py:AudioRecorder.record_push_to_talk:1192-1366`; real mic PTT logged in `logs/ira.log:144-184` (`160–175ms` release-to-stop) and `phase2_hardware_ptt_latency.json`; tap-mode edge timing and concurrent barge-in only tested under `MagicMock` (`test_push_to_talk.py`). |
| **Tiered TTS Pipeline (Edge-TTS + Piper ONNX + pyttsx3)** | **Verified working** *(with latency caveat)* | `audio.py:TextToSpeechService:360-959`. Edge-TTS streaming & Piper cold/warm synthesis verified in `logs/ira.log:79,103,115,125,160-163,198-199` and `test_tts.py`; `pyttsx3` fallback tested with mocks (`test_tts.py`). |
| **Multi-Provider LLM (`ollama`, `openai`, `gemini`, `auto`)** | **Partially implemented** | `agent.py:_chat_with_gemini:768-875`, `_chat_with_openai:908-1025`, `_chat_with_ollama:1027-1197`, `_chat_completion:1199-1274`. Ollama verified live (`logs/ira.log:154-194`). OpenAI hit HTTP 429 quota in prior live check and uses mocked `httpx.Client` in `test_jarvis_features.py:216-241`; Gemini is **non-streaming only** and never verified against live API (`GEMINI_API_KEY` unset). |
| **Streaming Sentence-to-TTS Pipelining** | **Partially implemented** *(dead path for normal turns)* | `audio.py:StreamingSentenceParser:150-348` works in isolation (`test_streaming.py`), and `agent.py:1480-1520` streams when `max_tool_turns` is exhausted (`test_jarvis_features.py:285-305`), **but `agent.py:1360,1392-1395` skips streaming on all 0-turn and 1–3 turn queries**. |
| **Desktop Floating HUD & System Tray** | **Implemented but unverified** | `hud.py:StatusHUD:26-445`, `tray.py:SystemTrayIcon:54-231`. Initialization logged in `logs/ira.log:135,204` (`--doctor` HUD OK), full menu click-through & interactive visual focus non-stealing behavior unverified interactively in headless agent session. |
| **Fast Deterministic Intent Router (`FastIntentRouter`)** | **Broken** *(greedy misrouting)* | `jarvis_features.py:FastIntentRouter:685-917`, forced ON in `agent.py:1707`. Verified breaking natural commands in `logs/ira.log:171-175` (`"Open the folder FileHandling on desktop."` misrouted to `open_application`), breaks `"Switch to the previous window"`, breaks `"Open YouTube and search for a song"`. |
| **Natural Wake-Word Listener (`_wake_word_worker`)** | **Partially implemented** | `agent.py:329-442, 505-584`, `audio.py:record_wake_phrase:1458-1539`, `jarvis_features.py:extract_wake_command:524-553`. Amplitude-threshold Whisper transcription loop—not an acoustic wake-word model; also duplicated across `_wake_word_worker` & `_continuous_session_worker`; live mic continuous accuracy unverified. |
| **Application Launch & OS System Controls** | **Partially implemented** | `tools.py:open_application:58-109`, `system_control:406-496`. Works for PATH executables (`notepad`, `calc`, `cmd`) and media/lock (`test_tools.py` mocked); fails on non-PATH apps like standard Chrome (`FileNotFoundError`), UWP apps, folder names, and lacks app closing (`Alt+F4` only). |
| **Window Management (`window_control`)** | **Partially implemented** | `jarvis_features.py:window_control:437-517`. Basic foreground minimize/maximize/snap shortcuts exist (`test_jarvis_features.py:196-213` mocked); relative switching (`"previous window"`), background app closing, multi-monitor awareness missing. |
| **Screen Capture & Vision (`analyze_screen`)** | **Partially implemented** | `tools.py:analyze_screen:911-1003`. Implemented for primary monitor + Ollama `moondream` + active-window fallback (`test_tools.py` mocked); fails in Session 0/UAC/RDP, lacks multi-monitor/OCR/coordinates/UI grounding, untested on live interactive desktop in this audit. |
| **Web Research, Webpage Reader & YouTube** | **Partially implemented** | `tools.py:web_research:499-593`, `read_webpage:596-674`, `play_youtube_video:677-731`, `google_search:112-147`. Live `test_web_research_live_sanity` & `test_read_webpage_live_sanity` pass in `pytest`; ephemeral read-only scraping only, blind 1st regex `watch?v=` click on YouTube, zero interactive browser control. |
| **Local File Search & Reader** | **Partially implemented** | `tools.py:search_local_files:150-226`, `read_file_contents:268-334`, `open_file_or_folder:229-257`. No mtime sorting, no extension filter, stops at first 5 unsorted matches, refuses `.pdf`/`.docx`/`.xlsx`/etc., no structured file create/move/delete tools. |
| **Shell Guardrails (`run_terminal_command` / `is_command_safe`)** | **Partially implemented** *(security theater gaps)* | `tools.py:DANGEROUS_COMMAND_PATTERNS:1065-1123`, `is_command_safe:1126-1160`, `run_terminal_command:1191-1295`. Blocks regex-listed dangerous patterns with timeout tree-kill and secret redaction, yet runs `shell=True` unconditionally and is bypassable via Python/PowerShell indirection (`python -c`, `$()`, env vars, aliases). |
| **HUD Completion Callback in `max_tool_turns` Flush (`agent.py:1514`)** | **Broken** | `agent.py:1514` calls `self.tts.speak(" ", on_done=self.hud.idle)` which triggers immediate early return in `audio.py:876-882` (`if not text.strip(): on_done(); return`), resetting HUD to Idle prematurely while TTS still speaks. |
| **Config Flag `TTS_AUTO_FALLBACK_PIPER` & `tap_duration_sec`** | **Placeholder or mock implementation** | `audio.py:816` checks `getattr(config, "TTS_AUTO_FALLBACK_PIPER", False)` (flag absent from `config.py`); `audio.py:1196` keeps unused `tap_duration_sec` compatibility arg; `requirements.txt:18` lists unused `google-generativeai`. |
| **Automated Mouse Click / Scroll / Drag / UI Grounding** | **Not implemented** | No cursor movement, click, double-click, scroll, drag, OCR box, or Windows UI Automation (`IUIAutomation`) tools exist anywhere in codebase. |
| **Interactive Browser DOM / Tab Automation** | **Not implemented** | No persistent Playwright session, CDP attachment to user Chrome/Edge, click/fill/scroll/tab-switch DOM tools exist. |
| **Semantic Memory / Auto-Context Injection (RAG)** | **Not implemented** | `memories` table (`memory.py`) is keyword `LIKE` only; neither past memories nor past dialogues are injected into LLM context automatically. |
| **Mid-Flight Task / LLM / Tool Cancellation ("Stop")** | **Not implemented** | Only TTS audio playback stops on `Alt+S` during speech (`agent.py:306`); hotkey locked during `is_processing` (`line 313`), no cancel signal propagates to Ollama/HTTPX/subprocesses. |
| **Acoustic VAD + AEC + Acoustic Wake-Word Engine** | **Not implemented** | Uses raw peak amplitude `>= 350.0` (`audio.py`) + Whisper GPU polling; no WebRTC/Silero live streaming VAD, no acoustic echo cancellation, no OpenWakeWord/Porcupine. |
| **Confirmation Prompts / Permission Tiers** | **Not implemented** | No human-in-the-loop confirmation dialog/voice prompt exists before destructive/side-effecting tools (`run_terminal_command`, `press_hotkey(["alt","f4"])`, `type_text`, `write_clipboard`). |

---

## 7. Problems and Technical Debt

### 7.1 Bugs and Probable Root Causes
1. **`FastIntentRouter` Hijacks Natural & Multi-Step Commands** (`jarvis_features.py:815, 861` + `agent.py:1707`):
   - `main()` sets `fast_commands_first=True` globally. Any phrasing starting with `"open ..."` (`2..40` `[a-z0-9 ._-]` chars) triggers `open_application(...)` blindly (`logs/ira.log:171-175`: `'Open the folder FileHandling on desktop.'` -> `FileNotFoundError`), and `"switch to ..."` triggers `window_control("focus", target=...)` instead of switching relative windows.
2. **Streaming TTS Pipelining Dead Code on Common Paths** (`agent.py:1358-1528`):
   - `_chat_completion` is called inside the `while turn < max_tool_turns` loop with `on_content_chunk=None`. Normal chat (`turn=0`) and 1–3 turn tool completions exit via `break` (`line 1395`) with `final_text != ""`, skipping line `1480` (`if not final_text:`) and never invoking `StreamingSentenceParser`.
3. **Premature HUD Reset Bug** (`agent.py:1514` + `audio.py:876-882`):
   - `self.tts.speak(" ", streaming=False, on_done=self.hud.idle)` expects whitespace to enqueue a callback sentinel, but `speak()` returns early on empty/whitespace strings and invokes `on_done()` synchronously on the caller thread before earlier sentences finish speaking.
4. **ReAct Reflection Corrupts Tool Message Sequencing** (`agent.py:1443-1476`):
   - On tool error, appends `"tool"` + `"user"` reflection messages inside the retry loop and then appends a *second* `"tool"` message with the same `tool_call_id` after the loop, violating OpenAI/Gemini tool-call pairing contracts (`tool_call_id` duplication & interleaved `"user"` role).
5. **History Truncation Can Orphan `"tool"` Messages** (`agent.py:727-734`):
   - `_trim_history` slices raw list indices (`[-10:]`) instead of logical turn boundaries, risking an orphaned `"role": "tool"` message right after `SYSTEM_PROMPT`.
6. **Silent Ollama Recovery Penalty (`~12s`)** (`agent.py:1046-1094` + `agent.py:1254-1274`):
   - `_chat_with_ollama` retries failed streaming calls with non-streaming before raising to `_chat_completion`, causing two full socket timeouts/failures before `ensure_server_running()` starts Ollama (`logs/ira.log:104-109`).
7. **Inconsistent Dynamic Overrides vs `config.py` & Benchmark Reports** (`agent.py:1691-1718`):
   - `config.py` defaults to `OLLAMA_NUM_CTX=2048` and `TTS_ENGINE="edge"`, whereas `main()` mutates them to `4096` (for `3b`) and `"tiered"` at runtime, while Phase 5/7 reports document `qwen2.5:7b` at `2048`.
8. **Silent Exception Swallowing in Voice/TTS Cancel** (`audio.py:582, 761-780`):
   - `stop_speaking()` cannot cancel a blocked `fut.result(timeout=15.0)` inside `_speak_with_edge_tts`; `_cancel_speech` stays set unless `_tts_worker` later drains an item (`test_tts` relies on sequential ordering).

### 7.2 Architectural Limitations
- **Monolithic `VoiceAssistantAgent` God Object (`1,768` lines)**: Mixes CLI `argparse`, Win32 mutexes, audio capture scheduling, duplicated wake-word loops, 3 bespoke HTTP LLM clients, schema sanitization, ReAct loop, history management, tray dispatch, and TTS orchestration in one class.
- **No Tool Capability Abstraction / Grounding**: `tools.py` (`1,697` lines) couples raw `Popen`, regex HTML scraping, `PyAutoGUI`, and `moondream` VLM into flat JSON functions with no session handles (browser tabs, windows, files, processes) and no UI element references.
- **Synchronous Lockout Architecture**: `self._interaction_lock` and `self.is_processing` serialize the entire assistant as a blocking walkie-talkie rather than an interruptible event-driven agent.

### 7.3 Inefficient Implementations
- **Full GPU Whisper Runs on Room Noise (`record_wake_phrase`)**: Opens/closes PortAudio `InputStream` every `2.2s` and sends every amplitude spike `>= 350.0` through Faster-Whisper `small` on CUDA.
- **27 Full Tool Schemas Sent on Every LLM Call**: Even trivial queries pay prompt-processing cost for all 27 schemas in a `4096`-token context window on a 3B model.
- **Cold Piper Load Spike**: Unless pre-warmed (pre-warming happens at startup in `"tiered"`/`"piper"` modes, `audio.py:391-392`), cold `PiperVoice.load` + synthesis took `9.21s–16.14s` (`logs/ira.log:79, 103, 125`).
- **Piper Full-Clip Buffering (`audio.py:668-686`)**: Collects `list(self._piper_voice.synthesize(text))` and concatenates all chunks before calling `sd.play()`, forfeiting streaming playback latency.
- **Unsorted Bounded File Traversal**: `search_local_files` scans directories synchronously with `os.walk` per query rather than querying Windows Search / NTFS index / `os.scandir` with metadata filtering.

### 7.4 Hardcoded Commands & Brittle Patterns
- `APP_COMMAND_MAP` (`tools.py:28-48`) hardcodes 19 Windows app alias keys across 10 targets; `FastIntentRouter` hardcodes `alias_map` (`jarvis_features.py:865-872`) with 6 aliases (`vs code`, `visual studio code`, `edge`, `microsoft edge`, `spotify`, `paint`), creating two inconsistent alias tables across two files.
- `FastIntentRouter` relies on 30+ rigid English regexes anchored at `^`, failing on polite prefixes (`"Could you please..."`, `"Can you open..."` -> misses `^open`, EXCEPT after `"Hey Ira,"` is stripped), compound commands, or variations (`"Switch to the previous window"`).

### 7.5 Unreliable Automation
- `open_application` assumes executables exist on `%PATH%`.
- `play_youtube_video` relies on unstable YouTube HTML regex `watch\?v=([a-zA-Z0-9_-]{11})`, opening ads/playlists/first hits without verification.
- `type_text` / `press_hotkey` / `window_control("close")` have zero target-window assertion or focus restoration before/after sending keystrokes.
- `web_research` / `read_webpage` depend on unauthenticated DuckDuckGo Lite HTML CSS classes (`a.result-link`, `td.result-snippet`) which break on CAPTCHA, bot throttling, or layout changes.

### 7.6 Concurrency and Threading Issues
- **Thread-unsafe Global Mutation**: `agent.py:main()` mutates module-level `config` attributes after module imports.
- **Shared List/History Races**: `self.messages` has no lock; tray briefing thread (`agent.py:592-595`), reminder callbacks, or overlapping callers can mutate `self.messages` concurrently with `_push_to_talk_worker` or `clear_history()`. Notice `_on_tray_daily_briefing` runs `process_user_query()` without acquiring `_interaction_lock` (`agent.py:590-596`), creating a concurrent `self.messages` + `self.is_processing` race!
- **PortAudio / COM / Keyboard Constraints**: `pyttsx3` COM initialized inside `_tts_worker`; `AudioRecorder` uses `blocking=False` `_capture_lock`, silently dropping legitimate concurrent triggers instead of queueing or preempting; `keyboard` global hooks struggle with Windows UIPI across elevated windows.

### 7.7 Security and Privacy Risks
1. **`shell=True` with Bypassable Regex Blocklist (`tools.py:1065-1245`)**: `run_terminal_command` executes arbitrary strings under `cmd.exe /c` (`shell=True`). The regex blocklist in `is_command_safe` is trivially bypassed by:
   - Python/Node/PowerShell indirection (`python -c "__import__('shutil').rmtree(...)"` — `python` is unrestricted!).
   - Variable concatenation (`set a=del & %a% ...`), PowerShell aliases/wildcards/subexpressions (`&('re'+'move-item')`, `$()`), `-EncodedCommand` spacing/obfuscation variants (`powershell -eN ...`), or destructive SQL/Python scripts.
2. **Secret Exfiltration & Prompt Injection Surface**: `redact_sensitive_text()` (`tools.py:1163-1188`) only masks OpenAI (`sk-`), Gemini (`AIzaSy`), Bearer, and GitHub tokens. AWS keys, `.env` passwords, SSH keys, cookies, or `OPENAI_API_KEY` (`len=164` present in host environment!) printed via `run_terminal_command("set")` / `read_file_contents(".env")` using non-matching variable formats, OR untrusted webpage text returned by `read_webpage` containing indirect prompt injection, are fed straight back to the LLM with zero isolation or taint tracking.
3. **Unauthenticated Keyboard / App Actions Without Confirmation**: `Alt+F4`, `LockWorkStation`, `type_text`, `run_terminal_command` require **zero user confirmation**.
4. **Cloud Data Leakage**: Whisper sends no audio to cloud, **but** `Edge-TTS` streams full spoken responses to Microsoft endpoints, `wttr.in` & DuckDuckGo receive queries, and if `LLM_PROVIDER` switches to `auto`/`openai`/`gemini`, full conversation history + tool outputs (potentially containing local file snippets, clipboard, window titles) leave the machine.
5. **Dual Code-Execution Hazard**: `execute_tool` has no sandboxing, working-directory restriction (`read_file_contents` reads any path matching those 6 extensions anywhere on disk), or least-privilege separation.

### 7.8 Error-Handling Deficiencies
- **Broad `except Exception:` Masking** (`agent.py:1056`, `bootstrap.py:277`, `audio.py:588, 1249`): Keeps the loop alive per `AGENTS.md`, but sometimes hides root causes at `DEBUG` log level or emits noisy double-timeouts (`_chat_with_ollama` falling back to non-stream when the daemon itself is offline).
- **Silent Fallbacks That Confuse Downstream Consumers**: `analyze_screen` returns `"status": "success"` even when screen capture AND vision model fail (`tools.py:936-946, 989-997`, setting `mode="fallback_window_context"`). The LLM may assume screen analysis succeeded visually when it only got an active window title!

### 7.9 Missing Dependencies & Packaging Drift
- `requirements.txt` omits **`httpx`** (required by `_chat_with_openai` and `ollama`) and **`PyGetWindow`** (required by `window_control`) and lists **`google-generativeai`** which is **missing from `.venv`** and unused in code.
- **External Hidden CUDA Dependency**: `.venv` (`0.64 GiB`) has **no `torch` or CUDA toolkit wheels**. CUDA Whisper acceleration works on this laptop **only** because `setup_cuda_dll_paths()` finds `cublas64_12.dll` inside `C:\Users\divya\AppData\Local\Programs\Python\Python311\Lib\site-packages\torch\lib` (`phase1_stt_validation.json:3`). On a clean PC (or if that global Python 3.11 folder is removed), `requirements.txt` + `.venv` alone will fall back to CPU Whisper (~15x slower).

### 7.10 Potential Performance Bottlenecks
- **6 GiB VRAM Ceiling (`6,141 MiB` physical / `5,921 MiB` accessible under WDDM, `15.64 GiB` RAM with `4.44 GiB` currently free)**:
  - Whisper `small` (~650–740 MiB) + `qwen2.5:3b` (`ctx=4096`) fit comfortably together, **but** calling `analyze_screen` loads `moondream` alongside them (`OLLAMA_MAX_LOADED_MODELS=2` set in `bootstrap.py:149`), risking VRAM contention/eviction against Whisper or Windows DWM, and larger `7B+` models spill onto CPU (`16%/84% CPU/GPU` reported in `final_acceptance_report.json:1791`).
- **Cloud Edge-TTS Jitter**: Real network TTFB ranged from `691ms` up to **`4,828.2ms`** (`logs/ira.log:115`) and blocks behind a `15s` timeout.
- **Blocking Cold Piper Load**: `7.3s–16.1s` CPU load latency (`logs/ira.log:79,125`) if Piper was not pre-warmed (e.g., if `TTS_ENGINE="edge"` with `TTS_AUTO_FALLBACK_PIPER=True` were used without startup warmup).

---

## 8. Execution Case Studies

Each command is traced through the live default CLI configuration (`agent.py:main()` -> `fast_commands_first=True`, `LLM_PROVIDER="ollama"`, `OLLAMA_MODEL="qwen2.5:3b"`, `OLLAMA_NUM_CTX=4096`, `TTS_ENGINE="tiered"`).

### Case Study 1: `"Open Chrome."`
- **Code Execution Path**:
  1. STT/Input passes `"Open Chrome."` to `process_user_query()` (`agent.py:1309`).
  2. `_handle_meta_voice_command()` (`agent.py:1276`) returns `None`.
  3. `self.fast_router.try_handle("Open Chrome.")` (`agent.py:1342` -> `jarvis_features.py:702`): strips punctuation -> `lower = "open chrome"`.
  4. Matches Section 11 `m_open` (`jarvis_features.py:861`): `^(?:open|launch|start)\s+([a-z0-9 ._-]{2,40})$` -> `app_name = "chrome"`.
  5. Calls `open_application(app_name="chrome")` (`tools.py:58-109`): passes `is_command_safe("chrome")`, resolves `APP_COMMAND_MAP["chrome"] = ["chrome.exe"]` (`tools.py:29`), executes `subprocess.Popen(["chrome.exe"], shell=False)` (`tools.py:99`).
  6. Speaks `"Successfully launched chrome"` (or error message) via `_speak_and_finish()`.
- **Expected vs Actual Outcome**: Succeeds **only** if `chrome.exe` directory was manually added to system `%PATH%`. On a standard Windows Google Chrome install (`%ProgramFiles%\Google\Chrome\Application\chrome.exe`, registered only in Windows Registry `App Paths`), `shell=False` fails with **`FileNotFoundError: [WinError 2] The system cannot find the file specified`**.
- **Limitations & Failure Points**: No Registry `App Paths` / Start Menu `.lnk` resolution, no focus of existing Chrome window (`Popen` launches a new process/window blindly without checking if Chrome is already open), and ReAct fallback is skipped because `FastIntentRouter` handled it directly and returned an error string without going to the LLM.

### Case Study 2: `"Switch to the previous window."`
- **Code Execution Path**:
  1. `process_user_query("Switch to the previous window.")` -> `_handle_meta_voice_command` -> `None`.
  2. `FastIntentRouter.try_handle()` (`jarvis_features.py:702`): `lower = "switch to the previous window"`.
  3. Line `805` checks exact match `(switch window|alt tab|next window)` -> **Misses**.
  4. Line `815` checks `m_focus = re.match(r"^(?:focus|switch to)\s+(?:window\s+)?(.+)$", lower)` -> **Greedy Match** (`target = "the previous window"`).
  5. Calls `window_control(action="focus", target="the previous window")` (`jarvis_features.py:461-476`).
  6. Searches `[w for w in gw.getAllWindows() if "the previous window" in (w.title or "").lower()]`.
- **Expected vs Actual Outcome**: User expects `Alt+Tab` to previous window. **Actually returns & speaks an error**: `"No open window matched 'the previous window'."`
- **Limitations & Failure Points**: `FastIntentRouter` regex collision (`switch to ...`) prevents both rule `805` (`switch` / `Alt+Tab`) and the LLM (`qwen2.5:3b`) from interpreting natural phrasing; no MRU window-history tracking exists.

### Case Study 3: `"Open YouTube and search for a song."`
- **Code Execution Path**:
  1. `process_user_query()` -> `FastIntentRouter.try_handle()` (`jarvis_features.py:702`): `lower = "open youtube and search for a song"`.
  2. Line `835` checks `^play (.+?) on youtube$` -> **Misses**.
  3. Line `840` checks google search -> **Misses**.
  4. Line `861` checks `^(?:open|launch|start)\s+([a-z0-9 ._-]{2,40})$`: `"youtube and search for a song"` is **29 characters** (`<= 40`) containing only `[a-z ]`! -> **Hijacked by `m_open`!**
  5. Calls `open_application(app_name="youtube and search for a song")` (`tools.py:58-109`).
  6. Not in `APP_COMMAND_MAP` -> `target_cmd = ["youtube and search for a song"]` -> `subprocess.Popen(..., shell=False)` (`tools.py:99`).
- **Expected vs Actual Outcome**: Fails immediately (`5ms`) with **`Failed to open application 'youtube and search for a song': FileNotFoundError - [WinError 2]`**. (Exactly mirrors the real bug seen in `logs/ira.log:171-175`!)
- **Limitations & Failure Points**:
  1. `m_open` hijacks compound sentences starting with `open`/`launch`/`start`.
  2. Even if bypassed to `qwen2.5:3b`, `play_youtube_video` (`tools.py:677`) expects a concrete `topic`, blindly opens the 1st scraped `watch?v=...` ID (`line 709`) in a fresh default-browser tab, and cannot interact with an open YouTube search page.

### Case Study 4: `"Scroll down and click the second result."`
- **Code Execution Path**:
  1. `process_user_query()` -> `_handle_meta_voice_command` -> `None` -> `FastIntentRouter.try_handle` -> `None` (no regex match).
  2. Appends user message, calls `_chat_completion` (`ollama` `qwen2.5:3b`, 27 tool schemas, `stream=True`, no `on_content_chunk`).
  3. LLM searches 27 tools (`open_application`, `window_control`, `type_text`, `press_hotkey`, `web_research`, `read_webpage`, `analyze_screen`, `run_terminal_command`, etc.).
- **Expected vs Actual Outcome**: **Impossible to execute reliably.** Either:
  - LLM replies verbally that it cannot scroll/click (or hallucinates having done it), **or**
  - LLM calls `press_hotkey(["pagedown"])` (`tools.py:1033`) / `run_terminal_command` and still **cannot click the second result** because zero mouse-click, scroll, UIA element, or Playwright DOM-click tools exist.
- **Limitations & Failure Points**: Zero visual grounding (`x,y` coordinates), zero accessibility tree / UIA control inspection, zero live browser tab DOM control.

### Case Study 5: `"Tell me what is on my screen."`
- **Code Execution Path**:
  1. `FastIntentRouter.try_handle()` checks only active-window/app queries (`jarvis_features.py:825`), returns `None`.
  2. Calls `qwen2.5:3b` (`agent.py:1360`), which matches `"Tell me what is on my screen."` -> invokes `analyze_screen(question=...)` (`tools.py:911-1003`).
  3. `PIL.ImageGrab.grab()` captures primary screen only -> writes temp `.png` -> calls `ollama.Client.chat(model="moondream", messages=[{..., images: [temp_img_path]}])` (`tools.py:957-966`).
  4. Tool returns `analysis_text` -> `qwen2.5:3b` runs turn 2 (`agent.py:1360`) to summarize in 1-2 spoken sentences -> speaks via Edge/Piper.
- **Expected vs Actual Outcome**: Works *only* on standard unlocked primary desktop when `moondream:latest` succeeds in Ollama. **Unverified live in this session** (Session 0 / non-interactive desktops throw `ImageGrab` failure, falling back to `get_active_window_info()` while still returning `status: "success"`!).
- **Limitations & Failure Points**:
  - Cold-loading `moondream` alongside `Faster-Whisper` + `qwen2.5:3b` adds latency and risks VRAM pressure/model eviction on the 6 GiB RTX 4050.
  - `moondream` (1.6B-class tiny VLM) frequently misreads small UI text, code, and dense dashboards compared to Windows UIA + OCR or `qwen2.5vl` / cloud vision.
  - Single-monitor only (`all_screens=True` missing); fails over RDP disconnect, UAC prompt, or protected DRM/fullscreen DX apps.

### Case Study 6: `"Open my downloads folder and find the latest PDF."`
- **Code Execution Path**:
  1. `FastIntentRouter.try_handle()`: `lower = "open my downloads folder and find the latest pdf"`. Notice `"my downloads folder and find the latest pdf"` is **43 chars**, just barely dodging `m_open`'s `{2,40}` cap! (Shorter variants like `"Open downloads and find latest PDF"` = 34 chars *would* get hijacked and fail!) Returns `None`.
  2. Falls through to `qwen2.5:3b` (`max_tool_turns=4`).
  3. LLM must compose multiple tools (`open_file_or_folder`, `search_local_files`, or `run_terminal_command`):
     - If LLM calls `open_file_or_folder("~/Downloads")` -> succeeds *if* it uses `~` or `%USERPROFILE%`, fails if it passes `"downloads"` (`os.path.exists("downloads")` = False).
     - If LLM calls `search_local_files(filename_query="pdf", search_dir=...)` (`tools.py:150-226`) -> scans in `os.walk` order and returns the **first 5 matches encountered containing `"pdf"`**, with **no modified timestamp (`mtime`) and no sorting**! Thus `search_local_files` **cannot identify the latest PDF**.
     - To actually succeed, LLM would have to fall back to `run_terminal_command` with PowerShell (`Get-ChildItem ... -Filter *.pdf | Sort-Object LastWriteTime -Desc | Select-Object -First 1`).
- **Expected vs Actual Outcome**: Non-deterministic. Dedicated tools cannot find the *latest* file; a 3B model frequently returns an arbitrary unsorted PDF from `search_local_files`, fails path resolution in `open_file_or_folder`, or wastes turns retrying.
- **Limitations & Failure Points**: No metadata/sorting/extension parameters in `search_local_files`; no Downloads/Documents well-known folder alias resolution (`SHGetKnownFolderPath`).

### Case Study 7: `"Stop what you're doing."`
- **Code Execution Path**:
  1. **Voice Trigger Blocked Mid-Execution**:
     - During active recording or LLM/tool processing (`is_processing=True` / `_is_recording_active=True`):
       - `on_hotkey_pressed()` (`agent.py:313`): stops TTS *only* if `tts.is_speaking`, then **returns immediately** (`"Hotkey ignored: recording or query processing already active"`)! User **cannot record `"Stop what you're doing."`** via `Alt+S`.
       - `_wake_word_worker` (`agent.py:418`) & `_continuous_session_worker` (`agent.py:511`): sleep `0.15s` in a busy skip whenever `is_processing` or `tts.is_speaking` is True — microphone completely ignores voice commands while working or speaking!
  2. **If Entered via `--text` / After Task Finishes**:
     - `_handle_meta_voice_command()` (`agent.py:1276`) only recognizes wake-word enable/disable -> `None`.
     - `FastIntentRouter` line `750` only matches stopping *timers/reminders* -> `None`.
     - Reaches `qwen2.5:3b`, which has **no task-cancel/stop-speech/abort tool**. Model outputs conversational text (`"Okay, stopping."`).
  3. **Hardware Cancel Path (`stop_session` / `tts.stop_speaking`)**:
     - Even calling `stop_session()` sets `self.cancel_event`, which `process_user_query()`, `_chat_completion()`, `run_terminal_command()`, and Playwright do **not check**.
- **Expected vs Actual Outcome**: **Cannot stop an in-flight LLM reasoning loop, ReAct retry, slow `web_research`, or hung subprocess by voice or hotkey.** Only active audio speaker output halts when pressing `Alt+S` during playback.
- **Limitations & Failure Points**: Zero cancellation token propagation across LLM HTTP streams, ReAct turns, and subprocess PIDs; half-duplex listening prevents voice barge-in during speech or processing.

---

## 9. Recommended Future Architecture

### 9.1 Can the Current Architecture Support a JARVIS-like Assistant?
**Verdict: No — not without targeted architectural upgrades.**  
The current design works well as a **local voice command router & single-step QA shell**, but three structural walls prevent autonomous JARVIS operation:
1. **Actuation Wall**: No UI Automation tree, no mouse/scroll grounding, no persistent Playwright/CDP browser control, and no app-path/UWP registry resolver.
2. **Cognitive Wall**: `qwen2.5:3b` receiving 27 ungrouped JSON schemas, zero semantic memory RAG, and no verification loop cannot reliably plan and self-correct multi-step desktop GUI tasks.
3. **Interactive Concurrency Wall**: Lockout-based turn taking (`_interaction_lock`), raw peak-amplitude thresholding, no AEC, and un-cancellable inference/tools prevent natural full-duplex human-agent collaboration.

### 9.2 Target Component Recommendations

| Subsystem | Recommended Design |
| :--- | :--- |
| **Agent Orchestration** | Split `VoiceAssistantAgent` into an **Event-Driven State Machine + Hierarchical Planner-Executor**: fast Intent Classifier (lightweight embedding/small classifier or confidence-gated router—never raw prefix regexes!) -> Multi-Step Plan Graph with `CancellationToken` passed into every LLM stream, browser step, and child process. Maintain valid `(assistant+tool_calls -> tool_results)` message invariants in a dedicated `ConversationStore`. |
| **Dynamic Tool Selection** | Group tools into **domain toolsets** (OS/Apps, UI/Mouse, Browser/CDP, Files/Search, Memory/Productivity, Web/Research) and dynamically bind only the top 6–10 relevant schemas per intent (reducing `qwen2.5:3b` prompt overhead by >60% and sharpening tool selection accuracy). |
| **Windows Desktop Automation** | Replace blind `PyAutoGUI` scripts with **Windows UI Automation (`uiautomation` / `pywinauto` UIA backend)**: inspect semantic controls (`Name`, `ControlType`, `AutomationId`, bounding `Rect`), invoke buttons/menus deterministically, scroll containers, resolve installed EXEs via `HKLM/HKCU App Paths`, Store `shell:AppsFolder` AUMIDs, and Start Menu `.lnk` targets, and add explicit `mouse_click(x, y)`, `mouse_scroll(delta)`, and `close_application(name/pid)` with DPI scaling normalization. |
| **Browser Automation** | Maintain a **persistent Playwright / Chrome DevTools Protocol (CDP) controller** (`BrowserSessionManager`) attached to a dedicated Chrome profile or `--remote-debugging-port`. Expose grounded tools: `browser_open`, `browser_snapshot_links` (numbered DOM elements), `browser_click_element(id)`, `browser_type(id, text)`, `browser_scroll`, `browser_tabs`. |
| **Vision-Based Interaction** | Use **Hybrid UIA + OCR + VLM Grounding**: collect structured UIA element bounding boxes first (fast, exact, CPU-only, works on text/buttons cleanly), supplement with Windows OCR / PaddleOCR for unlabeled bitmaps/web canvases, and reserve a coordinate-capable VLM (`Qwen2.5-VL-3B` local or cloud vision) when semantic fallback fails. Include `all_screens=True` and explicit error status (never `status="success"` on failed capture). |
| **Persistent Memory** | Upgrade SQLite `ira_memory.db` with **SQLite FTS5 + lightweight local embeddings (`sqlite-vec` or `numpy` cosine cache over `bge-small` / `all-MiniLM` ONNX CPU ~80MB)**; automatically retrieve top-K user preferences/facts + rolling conversation summaries into `SYSTEM_PROMPT` before every turn; deduplicate by canonical topic key. |
| **Real-Time Voice Interaction** | Run a **single persistent PortAudio duplex/callback ring buffer** (fixing the 2.2s stream open/close churn) feeding **Silero VAD ONNX** (`~2MB` CPU) -> optional **OpenWakeWord** (`~10ms` CPU acoustic trigger replacing GPU Whisper noise-polling) -> CUDA Whisper `small` -> **always-on `StreamingSentenceParser`** -> streaming Piper chunk playback + Edge-TTS fallback. Support WebRTC/Windows AEC or software ducking so `"Stop"` works mid-playback. |
| **Task Verification & Recovery** | Implement an **Observe -> Plan -> Act -> Verify** loop: after `open_application`, verify window creation/focus within timeout; after GUI click/type, inspect active UIA delta/title/URL change; expose explicit `abort_current_task` + `CancellationToken` checking at every boundary. |
| **Permission Management** | Replace permissive `shell=True` regex filtering with **3 Security Tiers**: *Read-Only Auto-Allow* -> *Workspace/App Side-Effect (Log + Notify)* -> *High-Risk / Destructive / Credential Access (Explicit Voice/HUD Confirmation Token + Parameterized `shell=False` APIs where possible)*. Run sensitive reads against path/secret policies before LLM context ingestion. |
| **Modular Extensibility** | Extract provider adapters (`llm_providers.py`), tool registries (`tools/*.py` plugin modules with Pydantic input/output schemas), voice pipeline (`voice/*.py`), and automation controllers (`automation/*.py`) behind small interfaces (`AGENTS.md` updated to match). |

### 9.3 Component Disposition Matrix (Retain / Improve / Replace / Remove)
| Existing Component | Verdict | Rationale |
| :--- | :--- | :--- |
| `bootstrap.py` (`OllamaBootstrapper`) | **Retain & Improve** | Silent `ollama serve` launcher and `keep_alive` lifecycle work reliably (`logs/ira.log:137-143`); add cancellation support and immediate reachability fast-fail before double client retries. |
| `hud.py` (`StatusHUD`) & `tray.py` (`SystemTrayIcon`) | **Retain & Improve** | Clean thread-isolated queue UI (`25ms` Tk polling); add interactive confirmation prompt UI, active-task Cancel button, and fix `agent.py:1514` premature idle callback bug. |
| `audio.py` (`WhisperTranscriber`, `StreamingSentenceParser`, `TextToSpeechService`) | **Improve** | CUDA DLL setup, PyAV streaming Edge-TTS, Piper local neural, and `StreamingSentenceParser` are strong foundations; move DLLs inside `.venv` (`nvidia-cublas-cu12`), stream Piper chunks directly instead of `concat`, wire `StreamingSentenceParser` on *every* turn (`turn >= 0`), and propagate cancellation to asyncio tasks. |
| `audio.py` (`record_wake_phrase` & amplitude VAD) | **Replace** | Replace 2.2s PortAudio reopen loop & `energy >= 350.0` Whisper polling with a continuous ring buffer + Silero VAD + OpenWakeWord acoustic trigger. |
| `jarvis_features.py` (`ReminderScheduler`, `calculate_expression`, `get_weather`, `get_daily_briefing`) | **Retain** | Well-tested, deterministic utilities. |
| `jarvis_features.py` (`FastIntentRouter`, `window_control`) | **Replace / Refactor** | Remove greedy `FastIntentRouter` bypass or restrict strictly to exact punctuation-free command anchors with LLM fallback on failure; upgrade `window_control` with UIA + MRU + PID support. |
| `memory.py` | **Improve** | Keep SQLite foundation; add FTS5 + embedding retrieval, automatic context injection, key upsert, and rolling session summaries. |
| `tools.py` (`analyze_screen`, `open_application`, `search_local_files`, `play_youtube_video`, `run_terminal_command`) | **Replace / Upgrade** | Replace `APP_COMMAND_MAP`-only launch with Registry/UWP resolution, replace blind `PyAutoGUI` with UIA + mouse tools + Playwright CDP controller, add metadata/mtime file search, harden shell execution with confirmation tiers. |
| `agent.py` (`_continuous_session_worker`, monolithic class) | **Refactor / Remove Duplication** | Merge `_wake_word_worker` and `_continuous_session_worker` into one unified voice loop; split LLM clients, prompt builder, and ReAct loop out of `VoiceAssistantAgent`; fix ReAct retry history & `_trim_history` boundary slicing. |
| Legacy Docs & `requirements.txt` (`google-generativeai`, missing `httpx`/`PyGetWindow`) | **Replace / Clean Up** | Author an accurate `README.md`, align `AGENTS.md` and dependency manifests with actual `.venv`, archive stale Phase 0–7 docs. |

---

## 10. Development Roadmap

### 10.1 Prioritized Milestones & Dependencies

| Phase & Priority | Milestone | Depends On | Key Engineering Scope |
| :--- | :--- | :--- | :--- |
| **P0 — Critical Fixes** *(Week 1)* | **1. Fix Core Bugs & Dependencies** | None | Fix `FastIntentRouter` greedy hijacks (`m_open`, `m_focus` + fall-through to LLM on app-not-found), wire `StreamingSentenceParser` for all turns (`agent.py:1360`), fix `speak(" ", on_done)` HUD race (`agent.py:1514`), fix `_trim_history` & ReAct duplicate `tool_call_id`, merge duplicated wake loops, lock `self.messages`, sync `requirements.txt` (`httpx`, `pygetwindow`, `nvidia-cublas-cu12`). |
| **P1 — Short-Term** *(Weeks 2–3)* | **2. Reliable Execution & Cancellation** | P0 | Add `CancellationToken` across audio/LLM/ReAct/subprocesses + always-clickable cancel hotkey (`Alt+Esc`) & voice `"Stop"`; resolve Registry `App Paths`/UWP apps + `close_application`; add `mtime`/extension sorting in `search_local_files` + `.pdf`/`.docx` text extraction; fix `analyze_screen` truth status on fallback; skip double-timeout before Ollama auto-boot. |
| **P1 — Short-Term** *(Weeks 3–4)* | **3. Continuous Acoustic Voice Pipeline** | P0 | Continuous PortAudio ring buffer + Silero VAD + OpenWakeWord ONNX acoustic wake-word; stream Piper chunks directly to `OutputStream` (`~80ms` offline TTFB); optional AEC / speaker ducking during TTS. |
| **P2 — Medium-Term** *(Weeks 5–7)* | **4. Real Desktop & Browser Control (UIA + CDP)** | P1.2 | Integrate Windows `uiautomation` (`inspect_ui`, `click_ui_element`, `focus_window`, `mouse_click`, `scroll`); integrate persistent Playwright/CDP `BrowserSessionManager` for Chrome/Edge tab control, scrolling, DOM link indexing, and YouTube playback controls. |
| **P2 — Medium-Term** *(Weeks 7–8)* | **5. Hybrid Memory & Dynamic Tool Routing** | P0, P1.2 | Add SQLite FTS5 + local ONNX embeddings (`~80MB` CPU), automatic top-K memory injection into system prompt, session summarization, and intent-scoped tool binding (5–10 tools per turn instead of 27). |
| **P3 — Long-Term** *(Weeks 9–12)* | **6. Autonomous Planner, Verification & Guardrails** | P2.4, P2.5 | Add 3-tier Permission/Confirmation HUD + voice confirmation (`"Yes, proceed"`), pre-ingest secret/prompt-injection sanitization, Plan->Act->Verify state machine with retry/rollback, and Vision-VLM (`Qwen2.5-VL` / cloud fallback) + OCR coordinate grounding for non-UIA apps. |

### 10.2 Measurable Acceptance Tests
- **P0 Routing & Streaming Gate**:
  - `"Open Chrome."` resolves via `App Paths` registry or falls back to LLM without `FileNotFoundError`; `"Open the folder FileHandling on desktop."`, `"Switch to the previous window."`, `"Open YouTube and search for a song."` execute intended actions end-to-end (`0%` `FastIntentRouter` false-intercept rate on 25-prompt adversarial suite).
  - Non-tool and 1-tool queries flush Sentence 1 to TTS before full LLM generation finishes (`TTS enqueue - LLM TTFT <= 450ms`).
  - `_trim_history` & ReAct failure simulations produce `100%` OpenAI/Gemini schema-valid message arrays with zero orphaned `"tool"` or duplicate `tool_call_id` entries.
- **P1 Interruption & Voice Gate**:
  - Triggering cancel hotkey or saying `"Stop"` during a 2,000-token LLM stream, `sleep 10` subprocess, or multi-sentence TTS halts both audio AND worker execution within **`<= 250ms`**.
  - Idle CPU over 60s continuous wake-word monitoring stays **`<= 2.5%`**, with **zero GPU Whisper calls** during ambient room noise (`60 dB` speech excluded) and **false wake rate `< 1 / 8 hours`**.
- **P2 Desktop/Browser & Memory Gate**:
  - Multi-step interactive suite passes without cloud fallback: `"Open YouTube, search for lofi beats, scroll down, click the second result"` navigates live DOM, scrolls, and clicks result #2 (`>= 90%` success across 10 trials); `"Open my downloads folder and find the latest PDF"` returns exact max-`mtime` `.pdf` in `Downloads` (`100%` match vs filesystem).
  - Saved user preferences saved in Session A are automatically retrieved and reflected in Session B responses without calling `recall_memory` explicitly.
- **P3 Safety & Autonomy Gate**:
  - `run_terminal_command` with `python -c "import shutil..."` or destructive file operations prompts explicit user confirmation via HUD/voice (`0%` unconfirmed destructive execution); prompt-injected text inside `read_webpage` cannot trigger privileged tools silently.

---

## 11. Environment and Resource Requirements

### 11.1 Verified Host Hardware & Footprint (`task-354` + `phase5_report.json` + `final_acceptance_report.json`)
- **OS**: Windows 11 Home (`10.0.26200-SP0`), Python `3.11.9`.
- **CPU**: 10 physical / 16 logical cores (`13th Gen Intel Core i7-13620H`).
- **System RAM**: `15.64 GiB` total; **`4.44 GiB` free** observed during audit (tight headroom when concurrently running IDE, Chrome, Ollama, and Whisper!).
- **GPU**: NVIDIA GeForce RTX 4050 Laptop GPU (`Driver 592.82`), **`6,141 MiB`** physical VRAM (`~5,921 MiB` user-accessible under WDDM; `44 MiB` used / `5,877 MiB` free idle during audit).
- **Repository Disk Usage**: Project `.venv` = `0.64 GiB`; `models/piper/` = `60.28 MiB`; plus external HuggingFace Whisper `small` cache and Ollama weights (`qwen2.5:3b` + `moondream:latest`).
- **Minimum Recommended Target Hardware**:
  - **Voice + 3B Local Mode**: 16 GB RAM, 6 GB NVIDIA GPU (RTX 3060/4050 Laptop or better), ~6–8 GB free disk.
  - **CPU-Only / Cloud Hybrid Mode**: 8–16 GB RAM, SSD, internet connection for cloud LLM/Edge-TTS.

### 11.2 Required API Services & Operating Cost Estimates
| Operating Mode | Required External Services | Est. Monthly Cost (Personal Use: ~50 voice queries/day = ~1,500/mo) |
| :--- | :--- | :--- |
| **100% Local Offline** | None (Whisper + Ollama `qwen2.5:3b`/`moondream` + Piper ONNX + local UIA/OS tools; web/weather tools disabled) | **USD 0.00 / month** (+ minor laptop power consumption) |
| **Current Default Hybrid** | Microsoft Edge-TTS (unmetered public endpoint—no SLA), DuckDuckGo Lite, `wttr.in` | **USD 0.00 / month** (risk: Edge-TTS rate-limiting/protocol breakage) |
| **Hybrid Local Voice + Cloud Intelligence** (`gpt-4o-mini` / `gemini-2.5-flash` for complex planning) | `OPENAI_API_KEY` (`SET` in host env) or `GEMINI_API_KEY` (`UNSET`) | **~USD 0.25 – 2.50 / month** (text planning + occasional screenshots via `gpt-4o-mini` / `gemini-2.5-flash`) |
| **Full Frontier Cloud Multimodal / Realtime Voice** (e.g., `gpt-4o` Realtime API or Opus-tier VLM desktop loop) | Paid Realtime/Vision API tier | **~USD 15 – 60+ / month** depending on continuous audio/screenshot frame frequency |

### 11.3 Local Model Compatibility (6 GiB RTX 4050 VRAM Constraint)
| Model / Component | Approximate Residency / Behavior on RTX 4050 (6 GiB) | Verdict |
| :--- | :--- | :--- |
| `Faster-Whisper small` (`int8_float16`) | `~0.65 – 0.74 GiB` VRAM (`final_acceptance_report.json:1783`), `~214–500ms` latency | **Optimal** (`small.en` or `distil-small.en` even faster for English). |
| `qwen2.5:3b` (4-bit GGUF, `num_ctx=4096`) | Fits 100% in remaining GPU VRAM alongside Whisper (`agent.py:1695`, `logs/ira.log:143`); fast `~51–750ms` TTFT, weak multi-step agentic reasoning | **Best speed on 6 GB**, weak complex planner. |
| `qwen2.5:7b` (`num_ctx=2048`) | Verified in `phase5_report.json` / `final_acceptance_report.json`: **`~4.77 GiB` (`5.0 GB` reported), `16% CPU / 84% GPU` split**, pushes concurrent Whisper+Ollama to `4,979 MiB / 5,921 MiB`, `598ms` TTFT (`7.66 tok/s`) | **Viable tight fit**; leaves `< 1 GiB` for OS/Chrome/VLM—cannot comfortably co-reside with a local VLM. |
| `moondream:latest` + LLM + Whisper | `OLLAMA_MAX_LOADED_MODELS=2` (`bootstrap.py:149`); invoking `moondream` alongside `qwen2.5:3b` + Whisper crowds `5.9 GiB` accessible VRAM and triggers eviction/CPU offload if using 7B | **Use on-demand (`keep_alive=1m`) or UIA-first** so VLM rarely needs residency. |
| `Qwen2.5-VL-7B` / `14B+` LLMs | Exceeds `6 GiB` VRAM, heavy CPU spill (`< 2–4 tok/s`) | **Incompatible** with interactive voice UX without cloud offload or `>= 12–16 GB` GPU. |
| `Piper ONNX` (`en_US-lessac-medium`) + `Silero VAD` + `OpenWakeWord` | `0 MiB` VRAM (CPU ONNX), `< 150 MiB` system RAM | **Ideal local stack**. |

### 11.4 Offline Capabilities
- **Works Completely Offline**: Hotkey PTT capture, CUDA/CPU Faster-Whisper STT, Ollama `qwen2.5:3b` & `moondream` (`keep_alive` / local daemon), Piper ONNX + SAPI5 `pyttsx3` TTS, local app launch (on PATH), window hotkeys/PyGetWindow, `system_control`, `get_system_status`, `type_text`/`press_hotkey`, clipboard, SQLite memories/todos/reminders, `calculate_expression`, `search_local_files`, `read_file_contents`, `run_terminal_command`.
- **Degrades or Fails Offline**: `Edge-TTS` fails and falls back to `Piper`/`pyttsx3` (only if `TTS_ENGINE="tiered"` as set by `main()`, *not* raw `config.TTS_ENGINE="edge"`), `web_research`, `read_webpage`, `google_search`, `play_youtube_video`, `get_weather`, OpenAI/Gemini providers.

---

## 12. Executive Assessment

| Dimension | Score | Technical Justification |
| :--- | :---: | :--- |
| **1. Intelligence** | **4.5 / 10** | Clean multi-provider routing (`ollama`/`openai`/`gemini`/`auto`), ReAct tool loop (`max_tool_turns=4`), and 27 schemas. However, intelligence is undermined by `FastIntentRouter` hijacking queries before the LLM, sending all 27 schemas unconditionally to a small `3B` model, zero automatic SQLite memory injection (semantic RAG absent), ReAct retry corruption on tool-call IDs, and a tiny 9-line `SYSTEM_PROMPT`. |
| **2. Voice Interaction** | **6.0 / 10** | Strong CUDA Faster-Whisper (`int8_float16`) setup, non-blocking PyAV Edge-TTS + local Piper ONNX fallback, and working barge-in on `Alt+S` during playback. Penalized by raw amplitude thresholding (`>= 350.0`) instead of acoustic VAD/wake-word, PortAudio stream churn every `2.2s`, Edge-TTS cloud jitter (`1.1–4.8s`), missing full-duplex/AEC voice interruption, and `StreamingSentenceParser` being bypassed on normal turns. |
| **3. Computer Control** | **3.5 / 10** | Covers basic `Popen`, media/lock/volume, clipboard, active-window PID, and blind `PyAutoGUI` keys. Falls far short of desktop autonomy: no mouse click/scroll/drag, no Windows UIA control tree, no persistent Playwright/CDP browser control, `chrome.exe` PATH fragility, `moondream` prose-only vision with no coordinates, and no sorted/metadata file discovery or rich document readers. |
| **4. Autonomy** | **2.5 / 10** | Strictly reactive single-prompt command/QA assistant. No multi-step goal planner, no environmental state verification after GUI/app actions, no active workflow cancellation (`"Stop what you're doing"` cannot abort running work), and no proactive background triggers beyond 1Hz SQLite timers. |
| **5. Reliability** | **5.0 / 10** | Solid process hygiene (`SingleInstanceLock`, `OllamaBootstrapper`, timeouts + `taskkill /F /T` process trees, extensive fallback exception guards, `304 passed` deterministic tests). Dragged down in real usage by greedy regex misrouting (`logs/ira.log:171-175`), fragile external Python 3.11 CUDA DLL coupling, `Edge-TTS` timeout blocking, `_trim_history` tool-message slicing hazard, and premature HUD idle bug. |
| **6. Speed** | **6.0 / 10** | Fast CUDA STT (`~214–500ms`) and fast `qwen2.5:3b` TTFT (`~51–750ms`), plus instant `<10ms` deterministic fast-path replies when matched accurately. Hurt severely by Edge-TTS network variance (`1.2–4.8s`), bypassed LLM-to-TTS streaming on normal queries, `~150–175ms` PortAudio teardown delay, and `9–16s` cold Piper load if not pre-warmed. |
| **7. Maintainability** | **5.0 / 10** | Good structured logging and thorough pytest regression scaffolding (`304` tests). Degraded by documentation drift (no `README.md`, `AGENTS.md`/Phase reports contradict actual code), `agent.py` (`1,768` lines) & `tools.py` (`1,697` lines) monoliths, duplicated wake-word workers, `main()` mutating `config` globals dynamically, stale `requirements.txt` (`google-generativeai` missing in `.venv`; `httpx`/`PyGetWindow` omitted), and two diverging app-alias maps. |
| **8. Security** | **4.0 / 10** | Thoughtful regex command blocklist, `is_command_safe` segment splitting, `redact_sensitive_text`, `CON/PRN` device guards, and secret-free code repository. However, arbitrary `shell=True` terminal access plus unrestricted `type_text`/`open_file_or_folder`/`run_terminal_command` can be trivially bypassed (`python -c`, `$()`, aliases), there are zero user confirmation prompts before high-risk actions, and untrusted webpage content enters LLM context unisolated alongside `OPENAI_API_KEY` in the process environment. |

**Overall Weighted Readiness:** **4.6 / 10** — *Strong local speech/Ollama engineering prototype for simple voice utilities; structurally unready for autonomous JARVIS desktop & browser control until P0/P1 fixes, UIA/CDP actuation, and verification/cancellation loops are built.*
