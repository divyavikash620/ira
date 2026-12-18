# IRA — Local-First Jarvis Windows Voice & Computer-Use Assistant (IRA 2.0 Phase 2)

IRA is a modular, local-first Windows 11 voice and autonomous computer-use assistant built with Python 3.11, Faster-Whisper (CUDA), tiered TTS (Edge-TTS, local Piper ONNX, SAPI5 fallback), full Windows UI Automation (`pywinauto`), native Windows WinRT OCR (`Windows.Media.Ocr`), persistent Playwright Chromium automation, and local Ollama (`qwen2.5:3b` + serialized `moondream` vision) alongside optional OpenAI-compatible and Gemini providers.

## Key Architecture & Phase 2 Capabilities

- **Environment Observation & Window Tiling ([automation/environment.py](file:///c:/Users/divya/Desktop/ira/automation/environment.py), [automation/window_controller.py](file:///c:/Users/divya/Desktop/ira/automation/window_controller.py))**: On-demand `EnvironmentObserver` tracks multi-monitor bounds/DPI scale, foreground/previous windows, dialogs, assistant HUD (`WS_EX_NOACTIVATE`) exclusion, and delta changes. `arrange_windows` snaps apps side-by-side or across monitors; `manage_workspace_setup` saves and restores reusable monitor-relative layouts without storing private titles or URLs.
- **Full UIA Accessibility Control & Physical Input ([automation/ui_controller.py](file:///c:/Users/divya/Desktop/ira/automation/ui_controller.py), [automation/element_resolver.py](file:///c:/Users/divya/Desktop/ira/automation/element_resolver.py), [automation/input_controller.py](file:///c:/Users/divya/Desktop/ira/automation/input_controller.py))**: Inspects/acts on UIA controls (`invoke`, `select`, `expand`, `collapse`, `toggle`, `focus`, `set_value`, `scroll`, `read_text`, `wait`) with `observation_id`/`element_id`, live revalidation, `STALE_ELEMENT` rejection, visual/spatial/contextual ranking (`the second result`, `button on the left`, `the other one`), and strict ambiguity tie refusal (`AMBIGUOUS_TARGET`). Physical mouse/keyboard input uses DPI awareness, virtual-screen clamping, Win32 Unicode `SendInput`, foreground checks, and guaranteed held-input release.
- **3-Level Perception Cascade ([automation/perception.py](file:///c:/Users/divya/Desktop/ira/automation/perception.py))**: `understand_screen` resolves active context from Level 1 structured Win32/UIA/Browser DOM first, falls back to Level 2 native CPU `Windows.Media.Ocr` with bounding boxes, and reserves Level 3 Moondream VLM strictly for visual queries behind `_VISION_INFERENCE_LOCK`.
- **Persistent Browser Automation ([automation/browser_controller.py](file:///c:/Users/divya/Desktop/ira/automation/browser_controller.py))**: `BrowserSessionManager` executes Chromium automation on a dedicated Playwright worker thread with interactive DOM refs, result discovery, tabs, back/forward/scroll, dropdowns, HTML5 `<video>` media control, untrusted prompt-injection sanitization, password/purchase confirmation gating, and strict localhost-only optional CDP attachment.
- **Hierarchical Autonomy & Truthful Safeguard ([intelligence/tool_registry.py](file:///c:/Users/divya/Desktop/ira/intelligence/tool_registry.py), [intelligence/planner.py](file:///c:/Users/divya/Desktop/ira/intelligence/planner.py), [intelligence/task_verifier.py](file:///c:/Users/divya/Desktop/ira/intelligence/task_verifier.py), [hud.py](file:///c:/Users/divya/Desktop/ira/hud.py))**: Organizes 55 tools across 10 capability groups for 3B models, runs `OBSERVE -> PLAN -> AUTHORIZE -> EXECUTE -> VERIFY -> REPLAN`, aborts non-progress failure loops, gates high-risk actions via fail-closed `StatusHUD.request_confirmation`, and blocks hallucinated success claims when zero verified tools executed.

## Running IRA

```powershell
# Interactive push-to-talk + HUD + System Tray (Alt+S to speak, Alt+Esc to cancel)
.\.venv\Scripts\python.exe agent.py

# Hardware, STT, TTS, LLM & policy self-check
.\.venv\Scripts\python.exe agent.py --doctor

# Interactive text console
.\.venv\Scripts\python.exe agent.py --text

# Inspect deterministic vs agent routing without side effects
.\.venv\Scripts\python.exe agent.py --diagnose-routing "Put Chrome on the right and VS Code on the left"

# Run unified Phase 1 / 1.5 / 2 verification harness (safe headless checks or --interactive desktop mode)
.\.venv\Scripts\python.exe verify_ira_unified.py --text
.\.venv\Scripts\python.exe verify_ira_unified.py --interactive

# Run 108-prompt Phase 2 generalization & live Ollama/Playwright benchmark
.\.venv\Scripts\python.exe benchmark_phase2.py --live
```

## Running Tests

```powershell
.\.venv\Scripts\pytest.exe -q
```

See [IRA_PHASE_2_REPORT.md](file:///c:/Users/divya/Desktop/ira/IRA_PHASE_2_REPORT.md), [IRA_PHASE_1_5_REPORT.md](file:///c:/Users/divya/Desktop/ira/IRA_PHASE_1_5_REPORT.md), and [IRA_PHASE_1_REPORT.md](file:///c:/Users/divya/Desktop/ira/IRA_PHASE_1_REPORT.md) for architecture, benchmarks, and verification records.

## Linux development and headless testing

Use an isolated virtual environment and run from the repository root. Python 3.11 is the Windows target. The CLI also runs under Python 3.12 on Linux. The SOCKS extra supports environments configured with a SOCKS proxy.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt 'httpx[socks]'
python -m py_compile agent.py
python agent.py --diagnose-routing 'Open Downloads'
python agent.py --query 'check system status'
python agent.py --text
```

Text mode defaults to silent on Linux. Voice mode needs PortAudio, audio devices, and local speech models. General conversation requires a configured provider. For browser tests install Chromium during setup with `python -m playwright install chromium --only-shell` or set `IRA_CHROMIUM_EXECUTABLE` to the absolute path of an existing working Chromium executable. Set `BROWSER_HEADLESS=true` when a display is unavailable.

Run the unmodified test selection with `python -m pytest -q`. For Linux unit testing without desktop hardware, the following optional mode supplies patch targets for unavailable OS and audio APIs. Unpatched native operations raise errors. Use it only in a dedicated pytest process. It leaves the real OCR and browser integration tests enabled.

```bash
(
  export HOME="$(mktemp -d)"
  mkdir -p "$HOME/Desktop" "$HOME/Documents" "$HOME/Downloads"
  python -m pytest -p headless_tests -q
)
```

If Playwright browsers are cached under your normal home, export PLAYWRIGHT_BROWSERS_PATH pointing to that cache before switching HOME. Windows.Media.Ocr requires Windows. Run live voice and window checks separately on an unlocked Windows desktop with `.\.venv\Scripts\python.exe verify_ira_unified.py --interactive --voice`. Use disposable documents and save other work first.
