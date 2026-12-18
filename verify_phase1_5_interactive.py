"""Standalone interactive Windows 11 desktop verification harness for IRA 2.0 Phase 1.5.

Run this script directly inside an unlocked interactive user desktop session (Session >= 1)
to verify real GUI actions, Win32 minimize/maximize states, Explorer folder launches,
Chrome profile selection, HUD WS_EX_NOACTIVATE exclusion, and streaming cancellation
separately from the headless unit test suite.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import sys
import threading
import time
from typing import Any, Dict, List

import agent as ira_agent
import config
import jarvis_features
import memory
import ui_perception
import windows_apps


def _is_interactive_session() -> bool:
    """Checks whether the current process runs on an interactive desktop (not Session 0 service)."""
    if sys.platform != "win32":
        return False
    try:
        pid = ctypes.windll.kernel32.GetCurrentProcessId()
        sess_id = ctypes.c_uint(0)
        ctypes.windll.kernel32.ProcessIdToSessionId(pid, ctypes.byref(sess_id))
        return sess_id.value != 0 and ctypes.windll.user32.GetDesktopWindow() != 0
    except Exception:
        return False


def main() -> int:
    parser = argparse.ArgumentParser(description="IRA Phase 1.5 Interactive Desktop Verification Harness")
    parser.add_argument("--with-tts", action="store_true", help="Enable spoken TTS during live verification")
    parser.add_argument("--chrome-profile", default="", help="Optional Chrome profile selector to test after opening Chrome (e.g. 'first' or 'Trevor')")
    args = parser.parse_args()

    if not _is_interactive_session():
        print("[SKIP] Interactive desktop required (Session 0 / locked workstation detected).")
        return 2

    _c = memory.get_connection()
    _c.close()
    agent = ira_agent.VoiceAssistantAgent(
        init_whisper=False,
        init_tts=bool(args.with_tts),
        init_hud=True,
        init_tray=False,
        init_scheduler=False,
        fast_commands_first=True,
    )
    time.sleep(0.6)  # Allow HUD window to register HWND with WS_EX_NOACTIVATE

    results: List[Dict[str, Any]] = []

    def _run_step(name: str, query: str) -> str:
        t0 = time.perf_counter()
        reply = agent.process_user_query(query)
        dt_ms = round((time.perf_counter() - t0) * 1000, 1)
        dec = agent.last_routing_decision or {}
        rec = {
            "step": name,
            "query": query,
            "duration_ms": dt_ms,
            "route": dec.get("route"),
            "tool": dec.get("tool_name"),
            "reply": reply,
        }
        results.append(rec)
        print(f"[STEP] {name} ({dt_ms}ms) -> {reply}")
        return reply

    try:
        _run_step("open_notepad", "Open Notepad")
        time.sleep(0.5)
        _run_step("maximize_current", "Maximize this window")
        time.sleep(0.4)
        _run_step("minimize_current", "Minimize it")
        time.sleep(0.4)
        _run_step("open_downloads", "Oppan my downloads folder")
        time.sleep(0.5)

        if (config.USER_HOME / "Desktop" / "FileHandling").exists():
            _run_step("open_filehandling", "Open the file handling folder on my desktop")
            time.sleep(0.5)

        _run_step("open_chrome", "Open Chrome")
        time.sleep(0.6)
        if args.chrome_profile:
            _run_step("chrome_profile_select", f"Open {args.chrome_profile} here")
            time.sleep(0.8)

        _run_step("switch_to_notepad", "Switch to Notepad")
        time.sleep(0.4)
        _run_step("switch_previous", "Switch to the previous window")
        time.sleep(0.4)

        _run_step("list_prefs", "What do you remember about me?")
        _run_step("screen_inspect", "Tell me what is on my screen")

        # Streaming story + programmatic emergency cancel + recovery check
        cancel_timer = threading.Timer(1.8, agent.on_cancel_hotkey_pressed)
        cancel_timer.start()
        story_reply = _run_step("story_and_cancel", "Tell me a long story about a brave explorer")
        cancel_timer.join(timeout=1.0)
        _run_step("post_cancel_recovery", "What time is it?")

        print("\n=== INTERACTIVE VERIFICATION SUMMARY ===")
        print(json.dumps(results, indent=2, ensure_ascii=False))
    finally:
        agent.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
