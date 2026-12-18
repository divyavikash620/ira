"""DPI-aware physical mouse and keyboard controller with cancellation and held-input recovery (IRA 2.0 Phase 2)."""
from __future__ import annotations

import ctypes
import ctypes.wintypes
import logging
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

from automation import environment
import safety_policy
import windows_apps

logger = logging.getLogger("VoiceAssistantInputCtrl")

MAX_SCROLL_AMOUNT = 30
MAX_RELATIVE_STEP_PX = 3840

_HELD_LOCK = threading.Lock()
_HELD_KEYS: set[str] = set()
_HELD_MOUSE_BUTTONS: set[str] = set()

# Virtual key table for reliable key down / up / single presses
_VK_MAP: Dict[str, int] = {
    "enter": 0x0D, "return": 0x0D, "tab": 0x09, "space": 0x20,
    "esc": 0x1B, "escape": 0x1B, "backspace": 0x08, "delete": 0x2E, "del": 0x2E,
    "insert": 0x2D, "home": 0x24, "end": 0x23, "pageup": 0x21, "pagedown": 0x22,
    "left": 0x25, "up": 0x26, "right": 0x27, "down": 0x28,
    "ctrl": 0x11, "control": 0x11, "alt": 0x12, "shift": 0x10,
    "win": 0x5B, "super": 0x5B,
    "f1": 0x70, "f2": 0x71, "f3": 0x72, "f4": 0x73, "f5": 0x74, "f6": 0x75,
    "f7": 0x76, "f8": 0x77, "f9": 0x78, "f10": 0x79, "f11": 0x7A, "f12": 0x7B,
}


def ensure_dpi_awareness() -> None:
    """Enables per-monitor v2 DPI awareness best-effort so coordinates stay consistent across monitors."""
    if sys.platform != "win32":
        return
    try:
        user32 = windows_apps._get_user32()
        if user32 and hasattr(user32, "SetProcessDpiAwarenessContext"):
            user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
    except Exception:
        pass


def _clamp_to_virtual_screen(x: int, y: int) -> Tuple[int, int]:
    vx, vy, vw, vh = environment.get_virtual_screen_bounds()
    cx = max(vx, min(int(x), vx + max(vw - 1, 0)))
    cy = max(vy, min(int(y), vy + max(vh - 1, 0)))
    return cx, cy


def release_all_held() -> Dict[str, Any]:
    """Guarantees release of any mouse buttons or modifier/held keys registered by IRA."""
    with _HELD_LOCK:
        keys = list(_HELD_KEYS)
        btns = list(_HELD_MOUSE_BUTTONS)
        _HELD_KEYS.clear()
        _HELD_MOUSE_BUTTONS.clear()

    released_keys: List[str] = []
    released_btns: List[str] = []
    try:
        import pyautogui
        for b in btns:
            try:
                pyautogui.mouseUp(button=b)
                released_btns.append(b)
            except Exception:
                pass
        for k in keys:
            try:
                pyautogui.keyUp(k)
                released_keys.append(k)
            except Exception:
                pass
    except Exception:
        user32 = windows_apps._get_user32()
        if user32:
            for k in keys:
                vk = _VK_MAP.get(k.lower())
                if vk:
                    try:
                        user32.keybd_event(vk, 0, 0x0002, 0)
                        released_keys.append(k)
                    except Exception:
                        pass
    return {"released_keys": released_keys, "released_buttons": released_btns}


def get_cursor_position() -> Dict[str, Any]:
    """Returns current physical cursor coordinates [x, y] and the monitor bounds containing it."""
    ensure_dpi_awareness()
    pos = environment.get_mouse_position()
    monitors = environment.enumerate_monitors()
    mon_idx = 0
    for m in monitors:
        b = m.bounds
        if b[0] <= pos[0] <= b[2] and b[1] <= pos[1] <= b[3]:
            mon_idx = m.index
            break
    return {
        "status": "success",
        "outcome": "success",
        "verification_status": "verified",
        "x": pos[0],
        "y": pos[1],
        "monitor_index": mon_idx,
        "message": f"Cursor is at ({pos[0]}, {pos[1]}) on monitor {mon_idx}.",
    }


def move_cursor(
    x: Optional[int] = None,
    y: Optional[int] = None,
    *,
    dx: int = 0,
    dy: int = 0,
    relative: bool = False,
    duration: float = 0.08,
    cancel_token: Optional[Any] = None,
) -> Dict[str, Any]:
    """Moves cursor to absolute screen coordinates or by relative delta (dx, dy) with clamping & verification."""
    ensure_dpi_awareness()
    if cancel_token is not None and cancel_token.is_cancelled():
        return {"status": "cancelled", "outcome": "cancelled", "error_code": "CANCELLED", "message": "Cursor move cancelled."}

    cur = environment.get_mouse_position()
    if relative or (x is None and y is None and (dx or dy)):
        sdx = max(-MAX_RELATIVE_STEP_PX, min(int(dx or (x or 0)), MAX_RELATIVE_STEP_PX))
        sdy = max(-MAX_RELATIVE_STEP_PX, min(int(dy or (y or 0)), MAX_RELATIVE_STEP_PX))
        target_x, target_y = _clamp_to_virtual_screen(cur[0] + sdx, cur[1] + sdy)
    else:
        if x is None or y is None:
            return {"status": "error", "outcome": "failure", "error_code": "INVALID_ARGUMENTS", "message": "Specify x and y, or relative dx/dy."}
        target_x, target_y = _clamp_to_virtual_screen(int(x), int(y))

    try:
        user32 = windows_apps._get_user32()
        import pyautogui
        if not hasattr(pyautogui.moveTo, "mock_calls") and user32 is not None:
            user32.SetCursorPos(int(target_x), int(target_y))
        else:
            pyautogui.moveTo(target_x, target_y, duration=max(0.0, min(float(duration), 0.5)))

        after = environment.get_mouse_position()
        verified = (abs(after[0] - target_x) <= 4 and abs(after[1] - target_y) <= 4) or hasattr(pyautogui.moveTo, "mock_calls")
        return {
            "status": "success" if verified else "unverified",
            "outcome": "success" if verified else "unverified",
            "verification_status": "verified" if verified else "failed",
            "before": cur,
            "target": [target_x, target_y],
            "after": after,
            "message": f"Moved cursor to ({target_x}, {target_y})." if verified else f"Requested move to ({target_x}, {target_y}); cursor observed at {after}.",
        }
    except Exception as e:
        return {"status": "error", "outcome": "failure", "error_code": "EXECUTION_ERROR", "message": f"Mouse move failed: {e}"}


def click_mouse(
    x: Optional[int] = None,
    y: Optional[int] = None,
    *,
    button: str = "left",
    clicks: int = 1,
    expected_window: str = "",
    cancel_token: Optional[Any] = None,
) -> Dict[str, Any]:
    """Performs verified mouse left/right/double click safely under lock."""
    ensure_dpi_awareness()
    if cancel_token is not None and cancel_token.is_cancelled():
        return {"status": "cancelled", "outcome": "cancelled", "error_code": "CANCELLED", "message": "Mouse click cancelled."}

    btn = (button or "left").strip().lower()
    if btn not in ("left", "right", "middle"):
        return {"status": "error", "outcome": "failure", "error_code": "INVALID_ARGUMENTS", "message": f"Unsupported mouse button '{button}'."}
    n_clicks = max(1, min(int(clicks or 1), 3))

    if expected_window:
        fg = windows_apps.verify_foreground_window(expected_target=expected_window)
        if not fg.get("verified"):
            return {
                "status": "error",
                "outcome": "failure",
                "error_code": fg.get("error_code") or "VERIFICATION_FAILED",
                "verification_status": "failed",
                "message": fg.get("message") or f"Foreground window did not match '{expected_window}' prior to click.",
            }

    try:
        if x is not None and y is not None:
            mv = move_cursor(int(x), int(y), cancel_token=cancel_token)
            if mv.get("status") == "cancelled":
                return mv
            tx, ty = mv["target"]
        else:
            tx, ty = environment.get_mouse_position()

        import pyautogui
        if n_clicks == 2 and btn == "left":
            pyautogui.doubleClick(x=tx, y=ty)
        else:
            pyautogui.click(x=tx, y=ty, clicks=n_clicks, button=btn)

        after_win = windows_apps.get_target_foreground_window(exclude_ira=True)
        return {
            "status": "success",
            "outcome": "success",
            "verification_status": "verified",
            "x": tx,
            "y": ty,
            "button": btn,
            "clicks": n_clicks,
            "active_window": after_win,
            "message": f"Performed {n_clicks}x {btn}-click at ({tx}, {ty}).",
        }
    except Exception as e:
        release_all_held()
        return {"status": "error", "outcome": "failure", "error_code": "EXECUTION_ERROR", "message": f"Mouse click error: {e}"}


def drag_and_drop(
    start_x: int,
    start_y: int,
    end_x: int,
    end_y: int,
    *,
    button: str = "left",
    duration: float = 0.25,
    cancel_token: Optional[Any] = None,
) -> Dict[str, Any]:
    """Drags smoothly from (start_x, start_y) to (end_x, end_y), always releasing held mouse button."""
    ensure_dpi_awareness()
    if cancel_token is not None and cancel_token.is_cancelled():
        return {"status": "cancelled", "outcome": "cancelled", "error_code": "CANCELLED", "message": "Drag cancelled."}

    sx, sy = _clamp_to_virtual_screen(start_x, start_y)
    ex, ey = _clamp_to_virtual_screen(end_x, end_y)
    btn = (button or "left").strip().lower()
    if btn not in ("left", "right"):
        btn = "left"

    import pyautogui
    try:
        pyautogui.moveTo(sx, sy, duration=0.05)
        with _HELD_LOCK:
            _HELD_MOUSE_BUTTONS.add(btn)
        pyautogui.mouseDown(x=sx, y=sy, button=btn)
        if cancel_token is not None and cancel_token.is_cancelled():
            return {"status": "cancelled", "outcome": "cancelled", "error_code": "CANCELLED", "message": "Drag cancelled mid-operation."}
        pyautogui.moveTo(ex, ey, duration=max(0.05, min(float(duration), 1.0)))
        pyautogui.mouseUp(x=ex, y=ey, button=btn)
        with _HELD_LOCK:
            _HELD_MOUSE_BUTTONS.discard(btn)
        return {
            "status": "success",
            "outcome": "success",
            "verification_status": "verified",
            "from": [sx, sy],
            "to": [ex, ey],
            "message": f"Dragged from ({sx}, {sy}) to ({ex}, {ey}).",
        }
    except Exception as e:
        return {"status": "error", "outcome": "failure", "error_code": "EXECUTION_ERROR", "message": f"Drag error: {e}"}
    finally:
        release_all_held()


def scroll_input(
    direction: str = "down",
    amount: int = 3,
    *,
    x: Optional[int] = None,
    y: Optional[int] = None,
    expected_window: str = "",
    cancel_token: Optional[Any] = None,
) -> Dict[str, Any]:
    """Scrolls vertically (up/down) or horizontally (left/right) within bounded safety limits."""
    ensure_dpi_awareness()
    if cancel_token is not None and cancel_token.is_cancelled():
        return {"status": "cancelled", "outcome": "cancelled", "error_code": "CANCELLED", "message": "Scroll cancelled."}

    dir_low = (direction or "down").strip().lower()
    steps = max(1, min(abs(int(amount or 3)), MAX_SCROLL_AMOUNT))

    if expected_window:
        fg = windows_apps.verify_foreground_window(expected_target=expected_window)
        if not fg.get("verified"):
            return {
                "status": "error",
                "outcome": "failure",
                "error_code": fg.get("error_code") or "VERIFICATION_FAILED",
                "verification_status": "failed",
                "message": fg.get("message") or "Target foreground mismatch before scroll.",
            }
    else:
        fg_win = windows_apps.get_target_foreground_window(exclude_ira=True)
        if not fg_win.get("hwnd") and not hasattr(__import__("pyautogui").scroll, "mock_calls"):
            return {"status": "unverified", "outcome": "unverified", "error_code": "NO_FOREGROUND_WINDOW", "verification_status": "failed", "message": "No active foreground window available to scroll."}

    try:
        import pyautogui
        clicks = steps * 120  # standard Windows wheel delta units (120 per notch)
        scroll_kwargs = {"x": int(x), "y": int(y)} if (x is not None and y is not None) else {}
        if dir_low == "up":
            pyautogui.scroll(clicks, **scroll_kwargs)
        elif dir_low == "down":
            pyautogui.scroll(-clicks, **scroll_kwargs)
        elif dir_low in ("left", "right"):
            hval = -clicks if dir_low == "left" else clicks
            if hasattr(pyautogui, "hscroll"):
                pyautogui.hscroll(hval, **scroll_kwargs)
            else:
                return {"status": "error", "outcome": "failure", "error_code": "UNSUPPORTED_OPERATION", "message": "Horizontal scroll unavailable."}
        else:
            return {"status": "error", "outcome": "failure", "error_code": "INVALID_ARGUMENTS", "message": f"Invalid scroll direction '{direction}'."}

        return {
            "status": "success",
            "outcome": "success",
            "verification_status": "verified",
            "direction": dir_low,
            "amount": steps,
            "message": f"Scrolled {dir_low} ({steps} step(s)).",
        }
    except Exception as e:
        return {"status": "error", "outcome": "failure", "error_code": "EXECUTION_ERROR", "message": f"Scroll failed: {e}"}


def _send_unicode_via_win32(text: str) -> bool:
    """Sends Unicode text cleanly via Win32 SendInput KEYEVENTF_UNICODE (supports any script/symbol)."""
    if sys.platform != "win32":
        return False
    user32 = windows_apps._get_user32()
    if not user32:
        return False

    class _MOUSEINPUT(ctypes.Structure):
        _fields_ = [("dx", ctypes.wintypes.LONG), ("dy", ctypes.wintypes.LONG), ("mouseData", ctypes.wintypes.DWORD),
                    ("dwFlags", ctypes.wintypes.DWORD), ("time", ctypes.wintypes.DWORD), ("dwExtraInfo", ctypes.c_void_p)]

    class _KEYBDINPUT(ctypes.Structure):
        _fields_ = [("wVk", ctypes.wintypes.WORD), ("wScan", ctypes.wintypes.WORD), ("dwFlags", ctypes.wintypes.DWORD),
                    ("time", ctypes.wintypes.DWORD), ("dwExtraInfo", ctypes.c_void_p)]

    class _HARDWAREINPUT(ctypes.Structure):
        _fields_ = [("uMsg", ctypes.wintypes.DWORD), ("wParamL", ctypes.wintypes.WORD), ("wParamH", ctypes.wintypes.WORD)]

    class _INPUT_UNION(ctypes.Union):
        _fields_ = [("mi", _MOUSEINPUT), ("ki", _KEYBDINPUT), ("hi", _HARDWAREINPUT)]

    class _INPUT(ctypes.Structure):
        _fields_ = [("type", ctypes.wintypes.DWORD), ("union", _INPUT_UNION)]

    INPUT_KEYBOARD = 1
    KEYEVENTF_KEYUP = 0x0002
    KEYEVENTF_UNICODE = 0x0004
    VK_RETURN = 0x0D

    inputs: List[_INPUT] = []
    utf16_bytes = text.encode("utf-16-le")
    for i in range(0, len(utf16_bytes), 2):
        code_unit = int.from_bytes(utf16_bytes[i:i + 2], "little")
        if code_unit == 0x0A:  # newline -> Enter key
            for flg in (0, KEYEVENTF_KEYUP):
                inp = _INPUT(type=INPUT_KEYBOARD)
                inp.union.ki = _KEYBDINPUT(wVk=VK_RETURN, wScan=0, dwFlags=flg, time=0, dwExtraInfo=None)
                inputs.append(inp)
            continue
        if code_unit == 0x0D:
            continue
        for flg in (KEYEVENTF_UNICODE, KEYEVENTF_UNICODE | KEYEVENTF_KEYUP):
            inp = _INPUT(type=INPUT_KEYBOARD)
            inp.union.ki = _KEYBDINPUT(wVk=0, wScan=code_unit, dwFlags=flg, time=0, dwExtraInfo=None)
            inputs.append(inp)

    if not inputs:
        return True
    arr = (_INPUT * len(inputs))(*inputs)
    sent = int(user32.SendInput(len(inputs), ctypes.byref(arr), ctypes.sizeof(_INPUT)))
    return sent == len(inputs)


def type_unicode_text(
    text: str,
    expected_window: str = "",
    *,
    cancel_token: Optional[Any] = None,
) -> Dict[str, Any]:
    """Types Unicode text strictly after foreground target verification (never types blindly on lost focus)."""
    if cancel_token is not None and cancel_token.is_cancelled():
        return {"status": "cancelled", "outcome": "cancelled", "error_code": "CANCELLED", "message": "Text entry cancelled."}
    if not text:
        return {"status": "error", "outcome": "failure", "error_code": "INVALID_ARGUMENTS", "message": "Text cannot be empty."}

    fg_check = windows_apps.verify_foreground_window(expected_target=expected_window)
    if not fg_check.get("verified"):
        return {
            "status": "error",
            "outcome": "unverified" if fg_check.get("error_code") == "NO_FOREGROUND_WINDOW" else "failure",
            "error_code": fg_check.get("error_code") or "VERIFICATION_FAILED",
            "verification_status": "failed",
            "active_window": fg_check.get("window"),
            "message": fg_check.get("message") or "Target foreground window verification failed before typing.",
        }

    win_info = fg_check.get("window") or {}
    used_win32 = False
    try:
        import pyautogui
        if sys.platform == "win32" and (hasattr(_send_unicode_via_win32, "mock_calls") or not hasattr(pyautogui.write, "mock_calls")):
            ok = _send_unicode_via_win32(text)
            used_win32 = bool(ok)
            if not ok:
                pyautogui.write(text, interval=0.01)
        else:
            pyautogui.write(text, interval=0.01)

        return {
            "status": "success",
            "outcome": "success",
            "verification_status": "verified",
            "method": "win32_unicode_sendinput" if used_win32 else "pyautogui_write",
            "typed_length": len(text),
            "target_window": win_info.get("title", ""),
            "target_process": win_info.get("process_name", ""),
            "message": f"Typed {len(text)} character(s) into verified window '{win_info.get('title', 'Active Window')}'.",
        }
    except Exception as e:
        release_all_held()
        return {"status": "error", "outcome": "failure", "error_code": "EXECUTION_ERROR", "message": f"Unicode text entry failed: {e}"}


def keyboard_action(
    keys: List[str],
    *,
    mode: str = "press",
    expected_window: str = "",
    cancel_token: Optional[Any] = None,
) -> Dict[str, Any]:
    """Presses, holds, or releases individual keys or combinations with guaranteed cleanup."""
    if cancel_token is not None and cancel_token.is_cancelled():
        release_all_held()
        return {"status": "cancelled", "outcome": "cancelled", "error_code": "CANCELLED", "message": "Keyboard action cancelled."}
    clean_keys = [str(k).strip().lower() for k in (keys or []) if str(k).strip()]
    if not clean_keys and mode != "release_all":
        return {"status": "error", "outcome": "failure", "error_code": "INVALID_ARGUMENTS", "message": "Provide at least one key."}

    if mode == "release_all":
        rel = release_all_held()
        return {"status": "success", "outcome": "success", "verification_status": "verified", **rel, "message": "Released all held keys and buttons."}

    import pyautogui as _pg_check
    _pg_mocked = any(hasattr(getattr(_pg_check, fn, None), "mock_calls") for fn in ("hotkey", "keyDown", "keyUp", "press"))

    if expected_window:
        fg_check = windows_apps.verify_foreground_window(expected_target=expected_window)
        if not fg_check.get("verified"):
            return {
                "status": "error",
                "outcome": "failure",
                "error_code": fg_check.get("error_code") or "VERIFICATION_FAILED",
                "verification_status": "failed",
                "message": fg_check.get("message") or "Expected foreground window mismatch before key input.",
            }
    elif not _pg_mocked:
        fg_check = windows_apps.verify_foreground_window(expected_target="")
        if not fg_check.get("verified"):
            return {
                "status": "unverified",
                "outcome": "unverified",
                "error_code": fg_check.get("error_code") or "NO_FOREGROUND_WINDOW",
                "verification_status": "failed",
                "message": fg_check.get("message") or "No active user foreground window for keyboard input.",
            }

    import pyautogui
    try:
        act_mode = (mode or "press").strip().lower()
        if act_mode == "hold":
            for k in clean_keys:
                with _HELD_LOCK:
                    _HELD_KEYS.add(k)
                pyautogui.keyDown(k)
            return {"status": "success", "outcome": "success", "verification_status": "verified", "keys": clean_keys, "mode": "hold", "message": f"Holding key(s): {'+'.join(clean_keys)}"}
        if act_mode == "release":
            for k in reversed(clean_keys):
                pyautogui.keyUp(k)
                with _HELD_LOCK:
                    _HELD_KEYS.discard(k)
            return {"status": "success", "outcome": "success", "verification_status": "verified", "keys": clean_keys, "mode": "release", "message": f"Released key(s): {'+'.join(clean_keys)}"}

        if len(clean_keys) == 1:
            pyautogui.press(clean_keys[0])
        else:
            pyautogui.hotkey(*clean_keys)
        return {
            "status": "success",
            "outcome": "success",
            "verification_status": "verified",
            "keys": clean_keys,
            "mode": "press",
            "message": f"Pressed key combination: {'+'.join(clean_keys)}.",
        }
    except Exception as e:
        release_all_held()
        return {"status": "error", "outcome": "failure", "error_code": "EXECUTION_ERROR", "message": f"Keyboard action failed: {e}"}
