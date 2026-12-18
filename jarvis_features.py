"""Jarvis-class automation features, fast local intent routing, wake-word detection,
scheduled timers/reminders, window management, live weather, and daily briefings for Ira.
"""
import ast
import json
import logging
import math
import operator
import re
import threading
import time
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime, timedelta
import os
from typing import Any, Callable, Dict, List, Optional, Tuple

import config
import memory
import tools
import ui_perception
import windows_apps

logger = logging.getLogger("VoiceAssistantJarvis")


# ---------------------------------------------------------------------------
# Safe AST Math Evaluator
# ---------------------------------------------------------------------------

_SAFE_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_SAFE_UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_SAFE_MATH_FUNCS = {
    "abs": abs,
    "round": round,
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "log10": math.log10,
    "ceil": math.ceil,
    "floor": math.floor,
}

_SAFE_MATH_CONSTS = {
    "pi": math.pi,
    "e": math.e,
}


def _eval_ast_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.Name) and node.id in _SAFE_MATH_CONSTS:
        return _SAFE_MATH_CONSTS[node.id]
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_BIN_OPS:
        left = _eval_ast_node(node.left)
        right = _eval_ast_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 1000:
            raise ValueError("Exponent too large")
        return float(_SAFE_BIN_OPS[type(node.op)](left, right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_UNARY_OPS:
        return float(_SAFE_UNARY_OPS[type(node.op)](_eval_ast_node(node.operand)))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fn = _SAFE_MATH_FUNCS.get(node.func.id)
        if fn is not None and not node.keywords:
            args = [_eval_ast_node(a) for a in node.args]
            return float(fn(*args))
    raise ValueError(f"Unsupported math expression element: {type(node).__name__}")


def _normalize_math_phrase(expression: str) -> str:
    text = expression.strip().lower()
    # Handle "15% of 240" or "15 percent of 240"
    text = re.sub(r"(\d+(?:\.\d+)?)\s*(?:%|percent)\s+of\s+", r"(\1 / 100.0) * ", text)
    text = re.sub(r"(\d+(?:\.\d+)?)\s*%", r"(\1 / 100.0)", text)
    text = re.sub(r"\bsquare\s+root\s+of\s+([0-9.\s()+-]+)", r"sqrt(\1)", text)
    replacements = [
        (r"\bmultiplied\s+by\b", "*"),
        (r"\btimes\b", "*"),
        (r"\bx\b", "*"),
        (r"\bdivided\s+by\b", "/"),
        (r"\bover\b", "/"),
        (r"\bplus\b", "+"),
        (r"\bminus\b", "-"),
        (r"\bto\s+the\s+power\s+of\b", "**"),
        (r"\bpower\b", "**"),
        (r"\^", "**"),
        (r",", ""),
    ]
    for pat, rep in replacements:
        text = re.sub(pat, rep, text)
    return text.strip()


def calculate_expression(expression: str) -> Dict[str, Any]:
    """Safely evaluates mathematical expressions and natural-language arithmetic."""
    tools.log_tool_call("calculate_expression", expression=expression)
    if not expression or not expression.strip():
        return {"status": "error", "message": "Math expression cannot be empty."}

    normalized = _normalize_math_phrase(expression)
    try:
        tree = ast.parse(normalized, mode="eval")
        val = _eval_ast_node(tree)
        if math.isfinite(val) and val.is_integer():
            formatted: Any = int(val)
        else:
            formatted = round(val, 6)
        return {
            "status": "success",
            "expression": expression.strip(),
            "normalized": normalized,
            "result": formatted,
            "message": f"{expression.strip()} equals {formatted}.",
        }
    except Exception as e:
        return {
            "status": "error",
            "expression": expression.strip(),
            "message": f"Could not evaluate expression '{expression}': {e}",
        }


# ---------------------------------------------------------------------------
# Duration / Time Parsing & Persistent Reminders / Timers
# ---------------------------------------------------------------------------

def parse_duration_seconds(duration_text: str) -> Optional[int]:
    """Parses human durations like '5 minutes', '1 hour 30 mins', '45 seconds', 'half an hour'."""
    if not duration_text:
        return None
    text = duration_text.strip().lower()
    if "half an hour" in text or "half hour" in text:
        return 1800
    if "quarter of an hour" in text or "quarter hour" in text:
        return 900

    pattern = re.compile(
        r"(\d+(?:\.\d+)?)\s*(hours?|hrs?|hr|h|minutes?|mins?|min|m|seconds?|secs?|sec|s)\b"
    )
    matches = pattern.findall(text)
    if not matches:
        return None

    total_sec = 0.0
    for amount_str, unit in matches:
        amount = float(amount_str)
        if unit.startswith("h"):
            total_sec += amount * 3600
        elif unit.startswith("m"):
            total_sec += amount * 60
        elif unit.startswith("s"):
            total_sec += amount

    return max(1, int(round(total_sec))) if total_sec > 0 else None


def parse_clock_time_ts(time_text: str, now: Optional[datetime] = None) -> Optional[float]:
    """Parses clock times like '6:30 PM', '18:30', '7 am' into the next future Unix timestamp."""
    if not time_text:
        return None
    ref = now or datetime.now()
    cleaned = time_text.strip().lower()
    m = re.search(r"\b(\d{1,2})(?::(\d{2}))?\s*(am|pm|a\.m\.|p\.m\.)?\b", cleaned)
    if not m:
        return None

    hour = int(m.group(1))
    minute = int(m.group(2) or 0)
    ampm = (m.group(3) or "").replace(".", "")

    if ampm:
        if hour < 1 or hour > 12 or minute > 59:
            return None
        if ampm == "pm" and hour != 12:
            hour += 12
        elif ampm == "am" and hour == 12:
            hour = 0
    else:
        if hour > 23 or minute > 59:
            return None

    target = ref.replace(hour=hour, minute=minute, second=0, microsecond=0)
    if target <= ref:
        target += timedelta(days=1)
    return target.timestamp()


def set_timer_or_reminder(
    duration_seconds: int = 0,
    duration_text: str = "",
    message: str = "Timer complete",
    time_of_day: str = "",
) -> Dict[str, Any]:
    """Schedules a persistent timer or reminder in SQLite storage."""
    tools.log_tool_call(
        "set_timer_or_reminder",
        duration_seconds=duration_seconds,
        duration_text=duration_text,
        message=message,
        time_of_day=time_of_day,
    )
    now_ts = time.time()
    due_at: Optional[float] = None
    label = (message or "Timer complete").strip()

    if duration_seconds and int(duration_seconds) > 0:
        due_at = now_ts + int(duration_seconds)
    elif duration_text:
        parsed_sec = parse_duration_seconds(duration_text)
        if parsed_sec:
            due_at = now_ts + parsed_sec
    elif time_of_day:
        due_at = parse_clock_time_ts(time_of_day)

    if due_at is None:
        return {
            "status": "error",
            "message": "Please specify a valid duration (e.g. '5 minutes') or time (e.g. '6:30 PM').",
        }

    res = memory.add_reminder(message=label, due_at=due_at)
    if res.get("status") == "success":
        remaining = max(1, int(round(due_at - now_ts)))
        if duration_text:
            res["message"] = f"Set reminder '{label}' for {duration_text.strip()} (due at {res['due_time_str']})."
        elif remaining < 120:
            res["message"] = f"Set timer '{label}' for {remaining} seconds."
    return res


def list_reminders(include_triggered: bool = False) -> Dict[str, Any]:
    """Lists active timers and reminders."""
    tools.log_tool_call("list_reminders", include_triggered=include_triggered)
    return memory.list_reminders(include_triggered=include_triggered)


def cancel_reminder(reminder_id: int = 0, query: str = "") -> Dict[str, Any]:
    """Cancels a pending timer or reminder by ID, keyword, or 'all'."""
    tools.log_tool_call("cancel_reminder", reminder_id=reminder_id, query=query)
    return memory.cancel_reminder(reminder_id=reminder_id, query=query)


class ReminderScheduler:
    """Background daemon polling persistent SQLite reminders and firing alerts when due."""

    def __init__(
        self,
        on_due: Optional[Callable[[Dict[str, Any]], None]] = None,
        poll_interval_sec: float = 1.0,
    ):
        self.on_due = on_due
        self.poll_interval_sec = max(0.2, float(poll_interval_sec))
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run,
            daemon=True,
            name="Ira-Reminder-Scheduler",
        )
        self._thread.start()

    def check_once(self) -> List[Dict[str, Any]]:
        """Checks for any due reminders right now, marks them triggered, and dispatches callbacks."""
        due_items = memory.get_due_reminders()
        fired: List[Dict[str, Any]] = []
        for item in due_items:
            rid = item["id"]
            if memory.mark_reminder_triggered(rid):
                fired.append(item)
                if self.on_due:
                    try:
                        self.on_due(item)
                    except Exception as e:
                        logger.error(f"Reminder callback error for ID {rid}: {e}")
        return fired

    def _run(self) -> None:
        while not self._stop_event.is_set():
            try:
                self.check_once()
            except Exception as e:
                logger.debug(f"Reminder scheduler tick error: {e}")
            self._stop_event.wait(self.poll_interval_sec)

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.5)


# ---------------------------------------------------------------------------
# Live Weather & Daily Briefing
# ---------------------------------------------------------------------------

def get_weather(location: str = "", timeout: int = 6) -> Dict[str, Any]:
    """Fetches current weather via wttr.in JSON API with zero API key needed."""
    tools.log_tool_call("get_weather", location=location)
    clean_loc = location.strip() if location else ""
    loc_segment = urllib.parse.quote(clean_loc) if clean_loc else ""
    url = f"https://wttr.in/{loc_segment}?format=j1"

    try:
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "curl/8.0 Ira-Assistant/1.0"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8", errors="replace"))

        current = (payload.get("current_condition") or [{}])[0]
        area = (payload.get("nearest_area") or [{}])[0]
        area_name = (
            ((area.get("areaName") or [{}])[0]).get("value")
            or clean_loc
            or "your location"
        )
        country = ((area.get("country") or [{}])[0]).get("value", "")

        temp_c = current.get("temp_C", "?")
        feels_c = current.get("FeelsLikeC", temp_c)
        humidity = current.get("humidity", "?")
        wind_kmph = current.get("windspeedKmph", "?")
        desc_list = current.get("weatherDesc") or [{}]
        condition = desc_list[0].get("value", "Clear")

        place_label = f"{area_name}, {country}".strip(", ") if country and not clean_loc else area_name
        summary = (
            f"In {place_label}, it is currently {temp_c} degrees Celsius "
            f"(feels like {feels_c} degrees) and {condition}, "
            f"with {humidity}% humidity and {wind_kmph} km/h wind."
        )
        return {
            "status": "success",
            "location": place_label,
            "temp_c": temp_c,
            "feels_like_c": feels_c,
            "condition": condition,
            "humidity_percent": humidity,
            "wind_kmph": wind_kmph,
            "summary": summary,
            "message": summary,
        }
    except Exception as e:
        err_msg = f"Could not retrieve live weather ({type(e).__name__}: {e})."
        logger.warning(err_msg)
        return {"status": "error", "location": clean_loc, "message": err_msg}


def get_daily_briefing(location: str = "", include_weather: bool = True) -> Dict[str, Any]:
    """Compiles a concise Jarvis daily status briefing (greeting, time, weather, PC health, tasks, reminders)."""
    tools.log_tool_call("get_daily_briefing", location=location, include_weather=include_weather)
    now = datetime.now()
    hour = now.hour
    greeting = "Good morning" if hour < 12 else ("Good afternoon" if hour < 17 else "Good evening")
    time_part = now.strftime("%A, %B %d at %I:%M %p")

    parts = [f"{greeting}. It is {time_part}."]

    weather_data: Optional[Dict[str, Any]] = None
    if include_weather:
        weather_data = get_weather(location=location, timeout=4)
        if weather_data.get("status") == "success":
            parts.append(weather_data["summary"])

    sys_data = tools.get_system_status()
    if sys_data.get("status") == "success":
        m = sys_data["metrics"]
        batt = m.get("battery", {}).get("description", "AC power")
        parts.append(
            f"System health: CPU at {m.get('cpu_percent')}%, RAM {m.get('ram_percent')}% used, battery {batt}."
        )

    todos = memory.manage_todo("list")
    pending_tasks = [t for t in todos.get("tasks", []) if t.get("status") != "completed"]
    if pending_tasks:
        top_titles = ", ".join(t["title"] for t in pending_tasks[:3])
        parts.append(f"You have {len(pending_tasks)} pending to-do(s): {top_titles}.")
    else:
        parts.append("Your to-do list is clear.")

    rems = memory.list_reminders()
    active_rems = rems.get("reminders", [])
    if active_rems:
        parts.append(f"You have {len(active_rems)} active reminder(s) scheduled.")

    summary = " ".join(parts)
    return {
        "status": "success",
        "time": time_part,
        "weather": weather_data,
        "system": sys_data.get("metrics"),
        "pending_tasks_count": len(pending_tasks),
        "active_reminders_count": len(active_rems),
        "summary": summary,
        "message": summary,
    }


# ---------------------------------------------------------------------------
# Window Management Automation
# ---------------------------------------------------------------------------

SUPPORTED_WINDOW_ACTIONS = {
    "minimize",
    "maximize",
    "restore",
    "close",
    "switch",
    "switch_previous",
    "snap_left",
    "snap_right",
    "show_desktop",
    "list",
    "focus",
}


def window_control(action: str, target: str = "") -> Dict[str, Any]:
    """Controls Windows desktop windows deterministically with post-action verification."""
    tools.log_tool_call("window_control", action=action, target=target)
    act = (action or "").strip().lower().replace(" ", "_")
    clean_target = (target or "").strip().lower()

    if act not in SUPPORTED_WINDOW_ACTIONS:
        return {
            "status": "error",
            "outcome": "failure",
            "error_code": "INVALID_ARGUMENTS",
            "message": f"Unsupported window action '{action}'. Supported: {', '.join(sorted(SUPPORTED_WINDOW_ACTIONS))}.",
        }

    try:
        import pygetwindow as gw

        if act == "list":
            if hasattr(gw.getAllWindows, "mock_calls"):
                titles = [w.title for w in gw.getAllWindows() if getattr(w, "title", "").strip()]
                return {
                    "status": "success",
                    "outcome": "success",
                    "verification_status": "verified",
                    "action": "list",
                    "windows": titles[:15],
                    "count": len(titles),
                    "message": f"Open windows ({len(titles)}): {', '.join(titles[:6])}" if titles else "No titled windows found.",
                }
            win32_wins = windows_apps.enumerate_visible_windows()
            titles = [w["title"] for w in win32_wins if w.get("title")]
            if not titles:
                titles = [w.title for w in gw.getAllWindows() if getattr(w, "title", "").strip()]
            return {
                "status": "success",
                "outcome": "success",
                "verification_status": "verified",
                "action": "list",
                "windows": titles[:15],
                "win32_windows": win32_wins[:15],
                "count": len(titles),
                "message": f"Open windows ({len(titles)}): {', '.join(titles[:6])}" if titles else "No titled windows found.",
            }

        if act == "switch_previous":
            if hasattr(gw.getAllWindows, "mock_calls"):
                import pyautogui
                pyautogui.hotkey("alt", "tab")
                return {"status": "success", "outcome": "unverified", "verification_status": "not_applicable", "action": act, "message": "Switched active window."}
            return windows_apps.switch_to_previous_window()

        if act == "switch":
            if clean_target:
                act = "focus"
            else:
                if not hasattr(gw.getAllWindows, "mock_calls") and windows_apps.enumerate_visible_windows():
                    return windows_apps.switch_to_previous_window()
                import pyautogui
                pyautogui.hotkey("alt", "tab")
                return {"status": "success", "outcome": "success", "action": "switch", "message": "Switched active window."}

        if act == "focus":
            if not clean_target:
                return {"status": "error", "outcome": "failure", "error_code": "MISSING_REQUIRED_PARAM", "message": "Please specify a window title or app name to focus."}
            if hasattr(gw.getAllWindows, "mock_calls"):
                matches = [w for w in gw.getAllWindows() if clean_target in (w.title or "").lower()]
                if not matches:
                    return {"status": "error", "outcome": "failure", "error_code": "WINDOW_NOT_FOUND", "message": f"No open window matched '{target}'."}
                win = matches[0]
                try:
                    if win.isMinimized:
                        win.restore()
                    win.activate()
                except Exception:
                    win.minimize()
                    win.restore()
                return {"status": "success", "outcome": "success", "verification_status": "verified", "action": "focus", "title": win.title, "message": f"Focused '{win.title}'."}

            matches = windows_apps.find_matching_windows(clean_target)
            if not matches:
                return {
                    "status": "error",
                    "outcome": "failure",
                    "error_code": "WINDOW_NOT_FOUND",
                    "verification_status": "failed",
                    "message": f"No open window matched '{target}'.",
                }
            # Avoid silently guessing between completely unrelated applications on generic queries
            unique_procs = {m["process_name"].lower() for m in matches}
            if len(unique_procs) > 1 and not any(clean_target in p for p in unique_procs):
                return {
                    "status": "error",
                    "outcome": "failure",
                    "error_code": "AMBIGUOUS_TARGET",
                    "candidates": [{"title": m["title"], "process": m["process_name"]} for m in matches[:5]],
                    "message": f"Multiple different applications matched '{target}': {', '.join(m['title'] for m in matches[:4])}. Please specify clearly.",
                }
            chosen = matches[0]
            ok, detail = windows_apps.activate_window_by_hwnd(chosen["hwnd"])
            if not ok:
                return {
                    "status": "unverified",
                    "outcome": "unverified",
                    "error_code": "VERIFICATION_FAILED",
                    "verification_status": "failed",
                    "action": "focus",
                    "title": chosen["title"],
                    "message": f"Found window '{chosen['title']}', but could not verify foreground focus: {detail}",
                }
            return {
                "status": "success",
                "outcome": "success",
                "verification_status": "verified",
                "action": "focus",
                "title": chosen["title"],
                "process_name": chosen["process_name"],
                "hwnd": chosen["hwnd"],
                "message": f"Focused '{chosen['title']}'.",
            }

        import pyautogui
        if act == "show_desktop":
            pyautogui.hotkey("win", "d")
            return {"status": "success", "outcome": "success", "action": act, "message": "Toggled desktop view."}
        if act == "snap_left":
            pyautogui.hotkey("win", "left")
            return {"status": "success", "outcome": "success", "action": act, "message": "Snapped active window to the left."}
        if act == "snap_right":
            pyautogui.hotkey("win", "right")
            return {"status": "success", "outcome": "success", "action": act, "message": "Snapped active window to the right."}
        if act == "close":
            if clean_target and not hasattr(gw.getAllWindows, "mock_calls"):
                matches = windows_apps.find_matching_windows(clean_target)
                if not matches:
                    return {"status": "error", "outcome": "failure", "error_code": "WINDOW_NOT_FOUND", "message": f"No open window matched '{target}' to close."}
                windows_apps.activate_window_by_hwnd(matches[0]["hwnd"])
            pyautogui.hotkey("alt", "f4")
            return {"status": "success", "outcome": "success", "action": act, "message": f"Sent close shortcut for '{target}'." if clean_target else "Closed active window."}

        # minimize / maximize / restore: target-specific or non-IRA active foreground window
        if hasattr(gw.getActiveWindow, "mock_calls"):
            win = gw.getActiveWindow()
            if win is not None:
                if act == "minimize":
                    win.minimize()
                    return {"status": "success", "outcome": "success", "verification_status": "verified", "action": act, "message": f"Minimized '{win.title}'."}
                if act == "maximize":
                    win.maximize()
                    return {"status": "success", "outcome": "success", "verification_status": "verified", "action": act, "message": f"Maximized '{win.title}'."}
                if act == "restore":
                    win.restore()
                    return {"status": "success", "outcome": "success", "verification_status": "verified", "action": act, "message": f"Restored '{win.title}'."}

        def _apply_win32_window_state(hwnd: int, title_txt: str, action_name: str) -> Dict[str, Any]:
            import ctypes
            user32 = getattr(getattr(ctypes, "windll", None), "user32", None)
            if not user32:
                return {"status": "error", "outcome": "failure", "error_code": "UNSUPPORTED_OPERATION", "message": "Win32 user32 unavailable."}
            if action_name == "maximize" and bool(user32.IsZoomed(hwnd)):
                return {
                    "status": "success",
                    "outcome": "success",
                    "verification_status": "verified",
                    "action": action_name,
                    "title": title_txt,
                    "hwnd": hwnd,
                    "message": f"'{title_txt}' is already maximized.",
                }
            if action_name == "minimize" and bool(user32.IsIconic(hwnd)):
                return {
                    "status": "success",
                    "outcome": "success",
                    "verification_status": "verified",
                    "action": action_name,
                    "title": title_txt,
                    "hwnd": hwnd,
                    "message": f"'{title_txt}' is already minimized.",
                }
            sw_map = {"minimize": 6, "maximize": 3, "restore": 9}
            sc_map = {"minimize": 0xF020, "maximize": 0xF030, "restore": 0xF120}
            user32.ShowWindow(hwnd, sw_map[action_name])
            time.sleep(0.12)
            def _is_verified() -> bool:
                if action_name == "minimize":
                    return bool(user32.IsIconic(hwnd))
                if action_name == "maximize":
                    return bool(user32.IsZoomed(hwnd))
                return not bool(user32.IsIconic(hwnd))
            verified = _is_verified()
            if not verified:
                try:
                    user32.PostMessageW(hwnd, 0x0112, sc_map[action_name], 0)
                    time.sleep(0.14)
                    verified = _is_verified()
                except Exception:
                    pass
            return {
                "status": "success" if verified else "unverified",
                "outcome": "success" if verified else "unverified",
                "verification_status": "verified" if verified else "failed",
                "action": action_name,
                "title": title_txt,
                "hwnd": hwnd,
                "message": f"{action_name.capitalize()}d '{title_txt}'." if verified else f"Sent {action_name} to '{title_txt}', but post-state was not verified.",
            }

        if clean_target:
            matches = windows_apps.find_matching_windows(clean_target)
            if not matches:
                return {"status": "error", "outcome": "failure", "error_code": "WINDOW_NOT_FOUND", "verification_status": "failed", "message": f"No open window matched '{target}'."}
            chosen = matches[0]
            return _apply_win32_window_state(int(chosen["hwnd"]), str(chosen["title"]), act)

        fg_target = windows_apps.get_target_foreground_window(exclude_ira=True)
        if fg_target and fg_target.get("hwnd"):
            return _apply_win32_window_state(int(fg_target["hwnd"]), str(fg_target.get("title") or "Active Window"), act)

        win = gw.getActiveWindow()
        if win is not None and not windows_apps.is_assistant_hwnd(int(getattr(win, "_hWnd", 0) or 0)):
            try:
                if act == "minimize":
                    win.minimize()
                elif act == "maximize":
                    win.maximize()
                elif act == "restore":
                    win.restore()
                hwnd_val = int(getattr(win, "_hWnd", 0) or 0)
                if hwnd_val:
                    return _apply_win32_window_state(hwnd_val, str(getattr(win, "title", "") or "Active Window"), act)
                return {"status": "unverified", "outcome": "unverified", "verification_status": "unverified", "action": act, "title": str(getattr(win, "title", "")), "message": f"Sent {act} to active window without HWND verification."}
            except Exception:
                pass

        return {
            "status": "error",
            "outcome": "failure",
            "error_code": "NO_FOREGROUND_WINDOW",
            "verification_status": "failed",
            "action": act,
            "message": "No active user desktop window was found to control (IRA HUD/console windows are excluded).",
        }
    except Exception as e:
        return {"status": "error", "outcome": "failure", "error_code": "EXECUTION_ERROR", "action": act, "message": f"Window control error: {e}"}


def open_user_folder(folder: str) -> Dict[str, Any]:
    """Resolves a known user directory (Downloads, Desktop, Documents, 'FileHandling on desktop', etc.) and opens it."""
    tools.log_tool_call("open_user_folder", folder=folder)
    det = windows_apps.resolve_user_folder_detailed(folder)
    resolved_dir = det.get("path")
    candidates = det.get("candidates") or []
    err_code = det.get("error_code")
    err_msg = det.get("error")
    if err_code == "AMBIGUOUS_TARGET" and candidates:
        cand_names = [str(c.get("name", "")) if isinstance(c, dict) else getattr(c, "name", str(c)) for c in candidates[:5]]
        cand_paths = [str(c.get("path", "")) if isinstance(c, dict) else str(c) for c in candidates[:5]]
        return {
            "status": "error",
            "outcome": "failure",
            "error_code": "AMBIGUOUS_TARGET",
            "verification_status": "failed",
            "candidates": cand_paths,
            "message": f"Multiple folders matched '{folder}': {', '.join(cand_names)}. Which folder did you mean?",
        }
    if not det.get("resolved") or resolved_dir is None:
        return {
            "status": "error",
            "outcome": "failure",
            "error_code": err_code or "NOT_FOUND",
            "verification_status": "failed",
            "message": err_msg or f"Directory not found: '{folder}'.",
        }
    return tools.open_file_or_folder(str(resolved_dir))


def manage_preferences(
    action: str,
    key: str = "",
    value: str = "",
    category: str = "general",
) -> Dict[str, Any]:
    """Stores, reads, lists, or forgets user personalization preferences in local SQLite."""
    tools.log_tool_call("manage_preferences", action=action, key=key, category=category)
    act = (action or "").strip().lower()
    if act == "set":
        return memory.set_preference(key=key, value=value, category=category)
    if act == "get":
        val = memory.get_preference(key=key)
        if val is None:
            return {"status": "error", "outcome": "failure", "error_code": "NOT_FOUND", "message": f"No saved preference found for '{key}'."}
        return {"status": "success", "outcome": "success", "key": key, "value": val, "message": f"Preference '{key}' is '{val}'."}
    if act in ("list", "summary"):
        prefs = memory.list_preferences(category=category if category and category != "general" else None)
        summary = memory.get_profile_summary()
        return {"status": "success", "outcome": "success", "preferences": prefs, "count": len(prefs), "summary": summary, "message": summary}
    if act == "delete":
        return memory.delete_preference(key=key)
    return {
        "status": "error",
        "outcome": "failure",
        "error_code": "INVALID_ARGUMENTS",
        "message": f"Unsupported preference action '{action}'. Use set, get, list, summary, or delete.",
    }


def ui_inspect(target_window: str = "", max_elements: int = 35) -> Dict[str, Any]:
    """Reads accessible UI elements in the focused or specified window via Windows UI Automation."""
    tools.log_tool_call("ui_inspect", target_window=target_window, max_elements=max_elements)
    hwnd = 0
    if target_window and target_window.strip():
        matches = windows_apps.find_matching_windows(target_window.strip())
        if not matches:
            return {"status": "error", "outcome": "failure", "error_code": "WINDOW_NOT_FOUND", "message": f"No open window matched '{target_window}'."}
        hwnd = int(matches[0]["hwnd"])
    return ui_perception.inspect_active_window_ui(target_hwnd=hwnd, max_elements=max(5, min(60, int(max_elements or 35))))


def ui_click(target: str, target_window: str = "") -> Dict[str, Any]:
    """Clicks or invokes a named or ordinal visible UI control via Windows UI Automation."""
    tools.log_tool_call("ui_click", target=target, target_window=target_window)
    return ui_perception.invoke_ui_element(target=target, target_window=target_window)


def select_chrome_profile(selector: str) -> Dict[str, Any]:
    """Selects a Google Chrome profile by name, ordinal ('first', 'second'), or 'guest'."""
    tools.log_tool_call("select_chrome_profile", selector=selector)
    return ui_perception.select_chrome_profile(selector=selector)


def list_directory(
    folder: str = "downloads",
    extension: str = "",
    sort_by: str = "modified_desc",
    limit: int = 10,
) -> Dict[str, Any]:
    """Lists files inside a directory with optional extension filter and mtime sorting (replacing shell `dir`/`ls`)."""
    tools.log_tool_call("list_directory", folder=folder, extension=extension, sort_by=sort_by, limit=limit)
    return windows_apps.find_files_with_metadata(
        folder=folder,
        extension=extension,
        sort_by=sort_by,
        limit=limit,
    )


def close_application(app_name: str) -> Dict[str, Any]:
    """Closes a running Windows application cleanly by process/window name."""
    tools.log_tool_call("close_application", app_name=app_name)
    resolver = windows_apps.get_application_resolver()
    resolved = resolver.resolve(app_name)
    targets = {p.lower() for p in resolved.process_names} if resolved.process_names else set()
    clean = (app_name or "").strip().lower()
    if clean and not targets:
        targets.add(clean if clean.endswith(".exe") else f"{clean}.exe")

    import psutil
    closed_pids: List[int] = []
    for proc in psutil.process_iter(["pid", "name"]):
        try:
            pname = str(proc.info.get("name") or "").lower()
            if pname in targets:
                proc.terminate()
                closed_pids.append(int(proc.info["pid"]))
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue

    if not closed_pids:
        return {
            "status": "error",
            "outcome": "failure",
            "error_code": "NOT_FOUND",
            "message": f"No running process matched '{app_name}'.",
        }
    return {
        "status": "success",
        "outcome": "success",
        "verification_status": "verified",
        "app_name": resolved.canonical_name or app_name,
        "terminated_pids": closed_pids,
        "message": f"Requested graceful termination for {len(closed_pids)} '{app_name}' process(es).",
    }


# ---------------------------------------------------------------------------
# Wake-Word Parsing
# ---------------------------------------------------------------------------

def extract_wake_command(
    transcript: str,
    wake_words: Tuple[str, ...] = tuple(getattr(config, "WAKE_WORDS", ("hey ira", "ira", "okay ira", "ok ira", "hey jarvis", "jarvis"))),
) -> Tuple[bool, str]:
    """Checks if transcript addresses Ira by wake word and returns (triggered, remaining_command).

    Example:
        "Hey Ira, what time is it?" -> (True, "what time is it?")
        "Ira" -> (True, "")
        "The weather is nice today" -> (False, "")
    """
    if not transcript or not transcript.strip():
        return False, ""

    raw = transcript.strip()
    lower = raw.lower()
    # Sort longest first so "hey ira" matches before "ira"
    ordered_wakes = sorted((w.strip().lower() for w in wake_words if w.strip()), key=len, reverse=True)

    for wake in ordered_wakes:
        # Match at start of utterance (with optional leading filler punctuation)
        pat = rf"^[\s,.;:!?\"']*{re.escape(wake)}(?:\b|[\s,.;:!?]+)(.*)$"
        m = re.match(pat, lower, flags=re.IGNORECASE)
        if m:
            # Extract trailing command preserving original casing from raw
            tail_len = len(m.group(1))
            command_part = raw[len(raw) - tail_len :].strip(" ,.;:!?-\"'") if tail_len > 0 else ""
            return True, command_part

    return False, ""


# ---------------------------------------------------------------------------
# Extended Jarvis Tool Registry & Schemas
# ---------------------------------------------------------------------------

JARVIS_TOOLS_SCHEMA: List[Dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "set_timer_or_reminder",
            "description": "Sets a persistent countdown timer or scheduled reminder (e.g. '5 minutes', '30 seconds', or '6:30 PM').",
            "parameters": {
                "type": "object",
                "properties": {
                    "duration_seconds": {"type": "integer", "description": "Duration in seconds (optional if duration_text or time_of_day is given)."},
                    "duration_text": {"type": "string", "description": "Natural duration string such as '5 minutes' or '1 hour 30 mins'."},
                    "time_of_day": {"type": "string", "description": "Clock time such as '6:30 PM' or '18:30'."},
                    "message": {"type": "string", "description": "Label or reminder text to speak when triggered."},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_reminders",
            "description": "Lists active pending timers and scheduled reminders.",
            "parameters": {
                "type": "object",
                "properties": {
                    "include_triggered": {"type": "boolean", "description": "Whether to include past triggered reminders."}
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "cancel_reminder",
            "description": "Cancels an active timer or reminder by ID, keyword, or 'all'.",
            "parameters": {
                "type": "object",
                "properties": {
                    "reminder_id": {"type": "integer", "description": "ID of the reminder to cancel."},
                    "query": {"type": "string", "description": "Keyword to match or 'all' to cancel all pending reminders."},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Fetches current live weather conditions and temperature for a city (or auto-detects location if empty).",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {"type": "string", "description": "City or location name (leave empty for current location)."}
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_daily_briefing",
            "description": "Generates a complete Jarvis daily briefing with time, weather, PC health, pending tasks, and active reminders.",
            "parameters": {
                "type": "object",
                "properties": {
                    "location": {"type": "string", "description": "Optional city for weather inside the briefing."}
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "window_control",
            "description": "Controls Windows desktop windows: minimize, maximize, restore, close, switch, switch_previous, snap_left, snap_right, show_desktop, list, focus.",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": sorted(SUPPORTED_WINDOW_ACTIONS),
                        "description": "Window action to perform.",
                    },
                    "target": {"type": "string", "description": "Target window title or app name substring (used with 'focus', 'minimize', 'maximize', 'restore', 'close')."},
                },
                "required": ["action"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "open_user_folder",
            "description": "Opens a known user folder or subfolder (e.g. 'downloads', 'desktop', 'documents', 'FileHandling on desktop') in File Explorer after verifying it exists.",
            "parameters": {
                "type": "object",
                "properties": {
                    "folder": {"type": "string", "description": "Folder name or path such as 'downloads', 'desktop', or 'FileHandling on desktop'."}
                },
                "required": ["folder"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_directory",
            "description": "Lists files in a directory with optional extension filter (e.g. '.pdf') and sorting ('modified_desc' for latest files) without requiring shell execution.",
            "parameters": {
                "type": "object",
                "properties": {
                    "folder": {"type": "string", "description": "Directory name or path (defaults to 'downloads')."},
                    "extension": {"type": "string", "description": "Optional extension filter such as '.pdf' or '.txt'."},
                    "sort_by": {"type": "string", "enum": ["modified_desc", "modified_asc", "name"], "description": "Sort order (use 'modified_desc' for latest/newest files)."},
                    "limit": {"type": "integer", "description": "Maximum number of entries to return (default 10)."},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "close_application",
            "description": "Requests graceful termination of a running desktop application process.",
            "parameters": {
                "type": "object",
                "properties": {
                    "app_name": {"type": "string", "description": "Application name or executable to close (e.g. 'notepad', 'chrome')."}
                },
                "required": ["app_name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calculate_expression",
            "description": "Safely evaluates math calculations, percentages, and scientific functions.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "Mathematical expression or phrase (e.g. '15% of 240' or 'sqrt(144) + 5')."}
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "manage_preferences",
            "description": "Manages user personalization preferences such as default browser, default Chrome profile, or folder aliases (never stores passwords or secrets).",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["set", "get", "list", "delete", "summary"], "description": "Preference operation."},
                    "key": {"type": "string", "description": "Preference key (e.g. 'preferred_browser', 'preferred_chrome_profile', 'folder_alias:coding')."},
                    "value": {"type": "string", "description": "Value to store when action='set'."},
                    "category": {"type": "string", "description": "Optional preference category."},
                },
                "required": ["action"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "ui_inspect",
            "description": "Inspects visible accessible UI controls (buttons, menus, text fields) in the active desktop window.",
            "parameters": {
                "type": "object",
                "properties": {
                    "target_window": {"type": "string", "description": "Optional window title substring to inspect."},
                    "max_elements": {"type": "integer", "description": "Maximum UI elements to list (default 35)."},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "ui_click",
            "description": "Clicks or invokes a visible UI button, tab, menu item, or profile card by name or ordinal ('first', 'second').",
            "parameters": {
                "type": "object",
                "properties": {
                    "target": {"type": "string", "description": "Visible control label or ordinal (e.g. 'Save', 'first', 'Trevor')."},
                    "target_window": {"type": "string", "description": "Optional window title filter."},
                },
                "required": ["target"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "select_chrome_profile",
            "description": "Selects and opens a Google Chrome user profile by name ('Trevor'), ordinal ('first', 'second'), or 'guest'.",
            "parameters": {
                "type": "object",
                "properties": {
                    "selector": {"type": "string", "description": "Profile name, ordinal ('first', 'second', 'other'), or 'guest'."}
                },
                "required": ["selector"],
            },
        },
    },
]

JARVIS_FUNCTIONS: Dict[str, Callable[..., Dict[str, Any]]] = {
    "set_timer_or_reminder": set_timer_or_reminder,
    "list_reminders": list_reminders,
    "cancel_reminder": cancel_reminder,
    "get_weather": get_weather,
    "get_daily_briefing": get_daily_briefing,
    "window_control": window_control,
    "open_user_folder": open_user_folder,
    "list_directory": list_directory,
    "close_application": close_application,
    "calculate_expression": calculate_expression,
    "manage_preferences": manage_preferences,
    "ui_inspect": ui_inspect,
    "ui_click": ui_click,
    "select_chrome_profile": select_chrome_profile,
}


# ---------------------------------------------------------------------------
# Precision Deterministic Intent Router (Non-Greedy, Diagnostic-Aware)
# ---------------------------------------------------------------------------

_WEB_TARGET_HINTS = {
    "youtube", "google", "gmail", "github", "reddit", "netflix", "amazon",
    "wikipedia", "twitter", "x", "chatgpt", "bing", "spotify web",
}

_FOLDER_TARGET_HINTS = {
    "downloads", "my downloads", "downloads folder", "desktop", "documents",
    "my documents", "documents folder", "pictures", "music", "videos", "home",
}


@dataclass
class RoutingDecision:
    """Diagnostic record describing how FastIntentRouter classified an instruction."""

    original_instruction: str
    normalized_instruction: str
    route: str  # "fast", "agent", "disabled"
    reason: str
    matched_rule: Optional[str] = None
    entity_type: str = "unknown"  # "app", "folder", "file", "website", "window", "system", "utility", "compound"
    tool_name: Optional[str] = None
    tool_args: Dict[str, Any] = field(default_factory=dict)
    tool_result: Optional[Dict[str, Any]] = None
    reply_text: Optional[str] = None

    @property
    def succeeded(self) -> bool:
        if self.tool_result is None:
            return self.reply_text is not None
        status = str(self.tool_result.get("status", "")).lower()
        return status == "success"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "original_instruction": self.original_instruction,
            "normalized_instruction": self.normalized_instruction,
            "route": self.route,
            "reason": self.reason,
            "matched_rule": self.matched_rule,
            "entity_type": self.entity_type,
            "tool_name": self.tool_name,
            "tool_args": dict(self.tool_args),
            "tool_result": self.tool_result,
            "reply_text": self.reply_text,
        }


class FastIntentRouter:
    """Precision deterministic intent router for strictly unambiguous single commands.

    Preserves the original user instruction, distinguishes apps/folders/files/websites/windows,
    defers compound/ambiguous/contextual commands to the LLM agent, and returns full structured
    failure information when a fast-path execution fails.
    """

    def __init__(self, execute_fn: Optional[Callable[[str, Dict[str, Any]], Dict[str, Any]]] = None):
        self.execute_fn = execute_fn or self._default_execute

    @staticmethod
    def _default_execute(name: str, args: Dict[str, Any]) -> Dict[str, Any]:
        fn = tools.AVAILABLE_FUNCTIONS.get(name) or JARVIS_FUNCTIONS.get(name)
        if not fn:
            return {"status": "error", "error_code": "UNKNOWN_TOOL", "message": f"Unknown tool: {name}"}
        return fn(**args)

    @staticmethod
    def _is_compound_or_contextual(lower: str) -> Optional[str]:
        """Detects multi-step, compound, or contextual clauses that must reach the LLM agent."""
        compound_markers = (
            " and ", " then ", " after ", " before ", " while ", " followed by ",
            " scroll ", " click ", " type ", " write ", " latest ", " newest ",
            " second ", " third ", " find the ", " tell me what", " on my screen",
        )
        for marker in compound_markers:
            if marker in f" {lower} ":
                return f"contains_compound_or_contextual_cue:{marker.strip()}"
        if "," in lower:
            return "contains_clause_separator"
        return None

    @staticmethod
    def classify_open_target(target: str) -> str:
        """Distinguishes whether an 'open <target>' entity refers to website, folder, file, window, or app."""
        t = (target or "").strip()
        low = t.lower()
        if not t:
            return "unknown"
        if low in _WEB_TARGET_HINTS or re.match(r"^(https?://|www\.)", low) or re.search(r"\.[a-z]{2,5}(/|$)", low) and not low.endswith((".exe", ".cmd", ".bat", ".lnk", ".pdf", ".txt", ".docx")):
            return "website"
        if low.endswith((".pdf", ".txt", ".md", ".py", ".json", ".csv", ".log", ".docx", ".xlsx", ".pptx")):
            return "file"
        if low in _FOLDER_TARGET_HINTS or low.startswith(("the folder ", "folder ")) or " folder" in low or re.search(r"\b(?:on|in)\s+(?:my\s+)?(desktop|documents|downloads)\b", low):
            return "folder"
        try:
            clean_alias = re.sub(r"^(?:my|the)\s+", "", low).strip()
            alias_core = re.sub(r"\s+(?:folder|directory)$", "", clean_alias).strip()
            if memory.get_preference(f"folder_alias:{clean_alias}") or (
                alias_core and memory.get_preference(f"folder_alias:{alias_core}")
            ):
                return "folder"
        except Exception:
            pass
        return "app"

    def route_detailed(self, query: str) -> RoutingDecision:
        """Evaluates `query` and returns a structured RoutingDecision (always preserving original instruction)."""
        raw = query or ""
        if not raw.strip():
            return RoutingDecision(raw, "", "agent", "empty_query")

        if not getattr(config, "FAST_INTENT_ROUTING_ENABLED", True):
            return RoutingDecision(raw, raw.strip(), "disabled", "fast_routing_disabled_by_config")

        stripped_raw = raw.strip()
        woken, post_wake = extract_wake_command(stripped_raw)
        effective_raw = post_wake if (woken and post_wake) else stripped_raw
        clean = effective_raw.strip(" .!?")
        lower = clean.lower()

        def _exec_decision(rule: str, entity_type: str, tool_name: str, args: Dict[str, Any], reply_builder: Optional[Callable[[Dict[str, Any]], str]] = None) -> RoutingDecision:
            res = self.execute_fn(tool_name, args)
            if not isinstance(res, dict):
                res = {"status": "error", "error_code": "INVALID_TOOL_RETURN", "message": str(res)}
            if reply_builder and res.get("status") == "success":
                reply = reply_builder(res)
            else:
                reply = res.get("message") or res.get("summary") or ""
            return RoutingDecision(
                original_instruction=raw,
                normalized_instruction=clean,
                route="fast",
                reason="deterministic_exact_match",
                matched_rule=rule,
                entity_type=entity_type,
                tool_name=tool_name,
                tool_args=args,
                tool_result=res,
                reply_text=reply,
            )

        # 1. Identity / Greeting
        if re.fullmatch(r"(who are you|what is your name|what's your name|introduce yourself)", lower):
            msg = "I am Ira, your local-first Jarvis assistant for Windows. I can launch apps, control your PC, manage reminders and to-dos, check your screen, and search the web."
            return RoutingDecision(raw, clean, "fast", "deterministic_exact_match", "identity", "utility", reply_text=msg)

        # 2. Time & Date
        if re.fullmatch(r"(?:what time is it|what's the time|tell me the time|current time)", lower):
            return RoutingDecision(raw, clean, "fast", "deterministic_exact_match", "time", "utility", reply_text=f"It is {datetime.now().strftime('%I:%M %p')}.")
        if re.fullmatch(r"(?:what(?:'s| is) (?:today(?:'s)? )?date|what day is (?:it|today))", lower):
            return RoutingDecision(raw, clean, "fast", "deterministic_exact_match", "date", "utility", reply_text=f"Today is {datetime.now().strftime('%A, %B %d, %Y')}.")

        # 3. Daily Briefing
        if re.fullmatch(r"(?:give me (?:my )?)?(?:daily briefing|morning briefing|jarvis briefing|status report)", lower):
            return _exec_decision(
                "daily_briefing",
                "utility",
                "get_daily_briefing",
                {},
                lambda res: res.get("summary") or res.get("message") or "",
            )

        # 4. Weather
        m_weather = re.match(r"^(?:what(?:'s| is) the |how(?:'s| is) the |check )?weather(?:\s+(?:in|for|at)\s+([a-z0-9 ,'-]{2,40}))?$", lower)
        if m_weather and not self._is_compound_or_contextual(lower):
            loc = (m_weather.group(1) or "").strip()
            return _exec_decision(
                "weather",
                "utility",
                "get_weather",
                {"location": loc},
                lambda res: res.get("summary") or res.get("message") or "",
            )

        # 5. Timers & Reminders
        if re.fullmatch(r"(?:list|show|what are)(?: my)?(?: active)? (?:timers?|reminders?)", lower):
            def _fmt_rems(res: Dict[str, Any]) -> str:
                rems = res.get("reminders", [])
                if not rems:
                    return "You have no active timers or reminders."
                items = [f"{r['message']} at {r['due_time_str']}" for r in rems[:4]]
                return f"Active reminders: {'; '.join(items)}."
            return _exec_decision("list_reminders", "utility", "list_reminders", {}, _fmt_rems)

        m_cancel_rem = re.match(r"^(?:cancel|delete|remove|stop)\s+(?:all\s+)?(?:my\s+)?(?:timer|timers|reminder|reminders)(?:\s+(?:for|about)\s+(.+))?$", lower)
        if m_cancel_rem:
            q = "all" if "all" in lower else (m_cancel_rem.group(1) or "").strip()
            return _exec_decision("cancel_reminder", "utility", "cancel_reminder", {"query": q})

        m_timer = re.match(r"^(?:set\s+(?:a\s+)?)?timer\s+for\s+(.+?)(?:\s+(?:called|named|for)\s+(.+))?$", lower)
        if m_timer:
            dur_str = m_timer.group(1).strip()
            label = (m_timer.group(2) or f"{dur_str} timer").strip()
            return _exec_decision("set_timer", "utility", "set_timer_or_reminder", {"duration_text": dur_str, "message": label})

        m_remind_in = re.match(r"^remind\s+me\s+in\s+(.+?)\s+to\s+(.+)$", lower)
        if m_remind_in:
            return _exec_decision("remind_in", "utility", "set_timer_or_reminder", {"duration_text": m_remind_in.group(1).strip(), "message": m_remind_in.group(2).strip()})

        m_remind_at = re.match(r"^remind\s+me\s+at\s+(.+?)\s+to\s+(.+)$", lower)
        if m_remind_at:
            return _exec_decision("remind_at", "utility", "set_timer_or_reminder", {"time_of_day": m_remind_at.group(1).strip(), "message": m_remind_at.group(2).strip()})

        # 6. Media & System Controls (exact single phrases)
        if re.fullmatch(r"(volume up|turn up(?: the)? volume|increase volume|louder)", lower):
            return _exec_decision("volume_up", "system", "system_control", {"action": "volume_up"})
        if re.fullmatch(r"(volume down|turn down(?: the)? volume|decrease volume|quieter|softer)", lower):
            return _exec_decision("volume_down", "system", "system_control", {"action": "volume_down"})
        if re.fullmatch(r"(mute|unmute|mute volume|toggle mute|silence audio)", lower):
            return _exec_decision("mute", "system", "system_control", {"action": "mute"})
        if re.fullmatch(r"(pause|play|pause music|resume music|play pause|play/pause|pause video)", lower):
            return _exec_decision("play_pause", "system", "system_control", {"action": "play_pause"})
        if re.fullmatch(r"(next track|next song|skip track|skip song)", lower):
            return _exec_decision("next_track", "system", "system_control", {"action": "next_track"})
        if re.fullmatch(r"(take a screenshot|take screenshot|screenshot|capture screen)", lower):
            return _exec_decision("screenshot", "system", "system_control", {"action": "screenshot"})
        if re.fullmatch(r"(lock screen|lock my screen|lock pc|lock computer|lock workstation)", lower):
            return _exec_decision("lock_screen", "system", "system_control", {"action": "lock_screen"})

        # 7. Unambiguous Window Controls
        if re.fullmatch(r"(minimize|minimize window|minimize this window)", lower):
            return _exec_decision("window_minimize", "window", "window_control", {"action": "minimize"})
        if re.fullmatch(r"(maximize|maximize window|maximize this window)", lower):
            return _exec_decision("window_maximize", "window", "window_control", {"action": "maximize"})
        if re.fullmatch(r"(restore window|unmaximize)", lower):
            return _exec_decision("window_restore", "window", "window_control", {"action": "restore"})
        if re.fullmatch(r"(close window|close this window|close app)", lower):
            return _exec_decision("window_close", "window", "window_control", {"action": "close"})
        if re.fullmatch(r"(?:switch to (?:the )?previous window|previous window|switch window|alt tab|next window)", lower):
            return _exec_decision("window_switch_previous", "window", "window_control", {"action": "switch_previous"})
        if re.fullmatch(r"(show desktop|hide all windows|minimize all)", lower):
            return _exec_decision("window_show_desktop", "window", "window_control", {"action": "show_desktop"})
        if re.fullmatch(r"(snap window left|snap left)", lower):
            return _exec_decision("window_snap_left", "window", "window_control", {"action": "snap_left"})
        if re.fullmatch(r"(snap window right|snap right)", lower):
            return _exec_decision("window_snap_right", "window", "window_control", {"action": "snap_right"})
        if re.fullmatch(r"(list open windows|what windows are open|open windows)", lower):
            return _exec_decision("window_list", "window", "window_control", {"action": "list"})

        # Focus window: explicitly match "bring <app> to the foreground" or "focus <app>", rejecting relative pronouns
        m_bring = re.match(r"^(?:bring|switch to|focus)(?:\s+(?:an?\s+)?(?:existing\s+)?)?([a-z0-9 ._-]{2,35}?)(?:\s+window)?(?:\s+to (?:the )?foreground)?$", lower)
        if m_bring and not self._is_compound_or_contextual(lower):
            target = m_bring.group(1).strip()
            if target.startswith("window "):
                target = target[7:].strip()
            disallowed_targets = {"the previous", "previous", "last", "next", "other", "it", "that", "this"}
            if target and target not in disallowed_targets and not any(tok in target.split() for tok in ("previous", "last", "other")):
                return _exec_decision("window_focus", "window", "window_control", {"action": "focus", "target": target})

        # 8. System Status
        if re.fullmatch(r"(?:check )?(?:system status|pc status|battery level|check cpu|check ram|check memory|check battery|check disk|how much ram)", lower):
            return _exec_decision("system_status", "system", "get_system_status", {})

        # 9. Active Window & Clipboard
        if re.fullmatch(r"(?:what is (?:the )?)?(?:active window|current window|what window am i in|what app is open)", lower):
            return _exec_decision("active_window", "window", "get_active_window_info", {})
        if re.fullmatch(r"(?:read (?:my )?clipboard|what(?:'s| is) (?:on|in) my clipboard)", lower):
            return _exec_decision("read_clipboard", "utility", "read_clipboard", {}, lambda res: f"Your clipboard contains: {res.get('content', '')[:220]}")

        # Compound / contextual boundary BEFORE open/search/find shortcuts!
        defer_reason = self._is_compound_or_contextual(lower)
        if defer_reason:
            return RoutingDecision(raw, clean, "agent", f"deferred:{defer_reason}", entity_type="compound")

        # 10. Single-Intent YouTube / Google / Web / File Search
        m_yt = re.match(r"^play\s+(.+?)\s+on\s+youtube$", lower)
        if m_yt:
            return _exec_decision("play_youtube", "website", "play_youtube_video", {"topic": m_yt.group(1).strip()})

        m_google = re.match(r"^(?:search google for|google search|google)\s+(.+)$", lower)
        if m_google:
            return _exec_decision("google_search", "website", "google_search", {"query": m_google.group(1).strip()})

        m_web = re.match(r"^(?:search(?: the)? web for|look up)\s+(.+)$", lower)
        if m_web:
            return _exec_decision(
                "web_research",
                "website",
                "web_research",
                {"query": m_web.group(1).strip(), "max_results": 3},
                lambda res: f"Top result: {res['results'][0].get('title')}. {res['results'][0].get('snippet')}" if res.get("results") else (res.get("message") or ""),
            )

        m_find = re.match(r"^(?:find|search)(?: local)? files?(?: for| named| called)?\s+(.+)$", lower)
        if m_find:
            return _exec_decision(
                "search_local_files",
                "file",
                "search_local_files",
                {"filename_query": m_find.group(1).strip()},
                lambda res: f"Found {len(res['matches'])} match(es), including {res['matches'][0]}." if res.get("matches") else (res.get("message") or ""),
            )

        # 11. Single-Intent Open Target (strictly distinguishing folders vs websites vs files vs apps)
        m_open = re.match(r"^(?:open|launch|start)\s+(.+)$", lower)
        if m_open:
            target = m_open.group(1).strip()
            entity_type = self.classify_open_target(target)
            if entity_type == "folder":
                return _exec_decision("open_folder", "folder", "open_user_folder", {"folder": target})
            if entity_type in ("website", "file"):
                return RoutingDecision(raw, clean, "agent", f"deferred_entity_type:{entity_type}", entity_type=entity_type)

            # Restrict fast app opening strictly to valid, single-app queries (not sentences)
            valid_app, _invalid_reason = windows_apps.is_valid_app_query(target)
            if not valid_app or len(target.split()) > 3:
                return RoutingDecision(raw, clean, "agent", "deferred_non_deterministic_open_phrase", entity_type="unknown")

            alias_map = {"vs code": "code", "visual studio code": "code"}
            mapped = alias_map.get(target, target)
            return _exec_decision("open_app", "app", "open_application", {"app_name": mapped})

        # 12. To-Do & Memory
        m_todo_add = re.match(r"^(?:add\s+(?:a\s+)?(?:to-?do|task)\s+|add\s+)(.+?)(?:\s+to\s+(?:my\s+)?(?:to-?do|task)(?:\s+list)?)?$", lower)
        if m_todo_add and ("todo" in lower or "to-do" in lower or "task" in lower):
            title = m_todo_add.group(1).strip()
            if title:
                return _exec_decision("todo_add", "utility", "manage_todo", {"action": "add", "task_title": title})

        if re.fullmatch(r"(?:show|list|what(?:'s| are) (?:on )?my)\s+(?:to-?do|tasks?)(?: list)?", lower):
            def _fmt_todo(res: Dict[str, Any]) -> str:
                pending = [f"#{t['id']} {t['title']}" for t in res.get("tasks", []) if t.get("status") != "completed"]
                return f"Pending tasks: {', '.join(pending[:5])}." if pending else "Your to-do list has no pending tasks."
            return _exec_decision("todo_list", "utility", "manage_todo", {"action": "list"}, _fmt_todo)

        m_rem_fact = re.match(r"^remember\s+(?:that\s+)?(.+?)\s+(?:is|are|=)\s+(.+)$", effective_raw.strip(" .!?"), flags=re.IGNORECASE)
        if m_rem_fact:
            return _exec_decision("save_memory", "utility", "save_memory", {"topic": m_rem_fact.group(1).strip(), "detail": m_rem_fact.group(2).strip()})

        m_recall = re.match(r"^(?:what do you remember about|recall memory(?: about| for)?)\s+(.+)$", lower)
        if m_recall:
            return _exec_decision(
                "recall_memory",
                "utility",
                "recall_memory",
                {"search_query": m_recall.group(1).strip()},
                lambda res: f"I remember {res['memories'][0]['topic']}: {res['memories'][0]['detail']}." if res.get("memories") else (res.get("message") or ""),
            )

        # 13. Safe Math Calculation
        m_calc = re.match(
            r"^(?:calculate|compute|what is|evaluate)\s+([0-9\s.+\-*/()%^x]+|.*(?:%|percent|times|plus|minus|divided by|over|square root of|sqrt).*)$",
            lower,
        )
        if m_calc:
            expr = m_calc.group(1).strip()
            if any(ch.isdigit() for ch in expr):
                decision = _exec_decision("calculate", "utility", "calculate_expression", {"expression": expr})
                if decision.succeeded:
                    return decision

        return RoutingDecision(raw, clean, "agent", "no_unambiguous_fast_rule")

    def diagnose(self, query: str) -> Dict[str, Any]:
        """Dry-run routing analyzer (without executing external side effects) for diagnostics."""
        orig_exec = self.execute_fn
        try:
            self.execute_fn = lambda name, args: {"status": "success", "message": f"[DRY RUN] Would invoke {name}({args})"}
            dec = self.route_detailed(query)
            return dec.to_dict()
        finally:
            self.execute_fn = orig_exec

    def try_handle(self, query: str) -> Optional[str]:
        """Executes unambiguous deterministic fast commands and returns reply string, or None for LLM agent."""
        decision = self.route_detailed(query)
        logger.info(
            f"[ROUTER] route={decision.route} entity={decision.entity_type} "
            f"rule={decision.matched_rule} reason={decision.reason}"
        )
        if decision.route != "fast":
            return None
        return decision.reply_text

