"""Unified on-demand Windows desktop & interface environment model (IRA 2.0 Phase 2).

Provides typed, timestamped observations of foreground/previous windows, visible top-level
windows, running apps, monitor/DPI geometry, mouse position, open modal dialogs,
optional browser session state, and incremental environmental deltas while strictly
excluding IRA's own HUD, tray, and internal confirmation windows.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import ctypes
import ctypes.wintypes
import logging
import time
from typing import Any, Dict, List, Optional
import uuid

import psutil

import windows_apps

logger = logging.getLogger("VoiceAssistantEnv")


@dataclass
class MonitorInfo:
    index: int
    device: str
    bounds: List[int]       # [left, top, right, bottom]
    work_area: List[int]    # [left, top, right, bottom] excluding taskbar
    width: int
    height: int
    dpi: int = 96
    scale: float = 1.0
    is_primary: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class WindowInfo:
    hwnd: int
    title: str
    pid: int
    process_name: str
    rect: List[int] = field(default_factory=list)  # [left, top, right, bottom]
    is_minimized: bool = False
    is_maximized: bool = False
    monitor_index: int = 0
    z_index: int = 0
    is_dialog: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class EnvironmentSnapshot:
    observation_id: str
    observed_at: float
    foreground_window: Optional[WindowInfo]
    previous_window: Optional[WindowInfo]
    visible_windows: List[WindowInfo]
    running_apps: List[str]
    monitors: List[MonitorInfo]
    virtual_screen: List[int]   # [left, top, width, height]
    mouse_position: List[int]   # [x, y]
    open_dialogs: List[WindowInfo]
    focused_input: Optional[Dict[str, Any]] = None
    active_browser: Optional[Dict[str, Any]] = None
    visible_ui_summary: List[Dict[str, Any]] = field(default_factory=list)
    recent_changes: List[Dict[str, Any]] = field(default_factory=list)
    available: bool = True
    confidence: float = 1.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "observation_id": self.observation_id,
            "observed_at": round(self.observed_at, 3),
            "foreground_window": self.foreground_window.to_dict() if self.foreground_window else None,
            "previous_window": self.previous_window.to_dict() if self.previous_window else None,
            "visible_windows": [w.to_dict() for w in self.visible_windows],
            "running_apps": list(self.running_apps),
            "monitors": [m.to_dict() for m in self.monitors],
            "virtual_screen": list(self.virtual_screen),
            "mouse_position": list(self.mouse_position),
            "open_dialogs": [d.to_dict() for d in self.open_dialogs],
            "focused_input": self.focused_input,
            "active_browser": self.active_browser,
            "visible_ui_summary": list(self.visible_ui_summary),
            "recent_changes": list(self.recent_changes),
            "available": self.available,
            "confidence": self.confidence,
        }

    def compact_summary(self) -> str:
        """Concise token-efficient summary safe for local LLM prompt context."""
        parts: List[str] = [f"obs_id={self.observation_id}"]
        if self.foreground_window and self.foreground_window.hwnd:
            fg = self.foreground_window
            state = "max" if fg.is_maximized else ("min" if fg.is_minimized else "normal")
            parts.append(f"fg='{fg.title[:50]}' ({fg.process_name}, hwnd={fg.hwnd}, {state})")
        else:
            parts.append("fg=none")
        if self.previous_window and self.previous_window.hwnd:
            parts.append(f"prev='{self.previous_window.title[:35]}' ({self.previous_window.process_name})")
        if self.open_dialogs:
            parts.append(f"dialogs={[d.title[:30] for d in self.open_dialogs[:3]]}")
        if self.active_browser and self.active_browser.get("active"):
            parts.append(f"managed_browser_url='{str(self.active_browser.get('url') or '')[:60]}'")
        parts.append(f"monitors={len(self.monitors)} mouse={self.mouse_position}")
        return "; ".join(parts)


def get_virtual_screen_bounds() -> List[int]:
    """Returns [left, top, width, height] across all active Windows monitors."""
    user32 = windows_apps._get_user32()
    if not user32:
        return [0, 0, 1920, 1080]
    try:
        vx = int(user32.GetSystemMetrics(76))   # SM_XVIRTUALSCREEN
        vy = int(user32.GetSystemMetrics(77))   # SM_YVIRTUALSCREEN
        vw = int(user32.GetSystemMetrics(78))   # SM_CXVIRTUALSCREEN
        vh = int(user32.GetSystemMetrics(79))   # SM_CYVIRTUALSCREEN
        if vw > 0 and vh > 0:
            return [vx, vy, vw, vh]
    except Exception:
        pass
    return [0, 0, 1920, 1080]


def enumerate_monitors() -> List[MonitorInfo]:
    """Enumerates attached monitors, work areas, and per-monitor DPI scaling via Win32."""
    user32 = windows_apps._get_user32()
    if not user32:
        return [MonitorInfo(0, "DISPLAY0", [0, 0, 1920, 1080], [0, 0, 1920, 1040], 1920, 1080, 96, 1.0, True)]

    class _MONITORINFOEXW(ctypes.Structure):
        _fields_ = [
            ("cbSize", ctypes.wintypes.DWORD),
            ("rcMonitor", ctypes.wintypes.RECT),
            ("rcWork", ctypes.wintypes.RECT),
            ("dwFlags", ctypes.wintypes.DWORD),
            ("szDevice", ctypes.c_wchar * 32),
        ]

    shcore = getattr(getattr(ctypes, "windll", None), "shcore", None)
    monitors: List[MonitorInfo] = []
    MONENUMPROC = ctypes.WINFUNCTYPE(
        ctypes.c_int,
        ctypes.wintypes.HMONITOR,
        ctypes.wintypes.HDC,
        ctypes.POINTER(ctypes.wintypes.RECT),
        ctypes.wintypes.LPARAM,
    )

    def _cb(hmon, _hdc, _lprect, _lparam):
        try:
            mi = _MONITORINFOEXW()
            mi.cbSize = ctypes.sizeof(_MONITORINFOEXW)
            if not user32.GetMonitorInfoW(hmon, ctypes.byref(mi)):
                return 1
            rc = mi.rcMonitor
            wk = mi.rcWork
            dpi = 96
            if shcore is not None and hasattr(shcore, "GetDpiForMonitor"):
                dx = ctypes.c_uint(96)
                dy = ctypes.c_uint(96)
                try:
                    if shcore.GetDpiForMonitor(hmon, 0, ctypes.byref(dx), ctypes.byref(dy)) == 0 and dx.value > 0:
                        dpi = int(dx.value)
                except Exception:
                    pass
            bounds = [int(rc.left), int(rc.top), int(rc.right), int(rc.bottom)]
            work = [int(wk.left), int(wk.top), int(wk.right), int(wk.bottom)]
            monitors.append(
                MonitorInfo(
                    index=len(monitors),
                    device=str(mi.szDevice or f"DISPLAY{len(monitors)}"),
                    bounds=bounds,
                    work_area=work,
                    width=max(0, bounds[2] - bounds[0]),
                    height=max(0, bounds[3] - bounds[1]),
                    dpi=dpi,
                    scale=round(dpi / 96.0, 2),
                    is_primary=bool(mi.dwFlags & 1),
                )
            )
        except Exception:
            pass
        return 1

    try:
        user32.EnumDisplayMonitors(0, 0, MONENUMPROC(_cb), 0)
    except Exception:
        pass
    if not monitors:
        vs = get_virtual_screen_bounds()
        return [MonitorInfo(0, "PRIMARY", [vs[0], vs[1], vs[0] + vs[2], vs[1] + vs[3]], [vs[0], vs[1], vs[0] + vs[2], vs[1] + vs[3] - 40], vs[2], vs[3], 96, 1.0, True)]
    return monitors


def get_mouse_position() -> List[int]:
    """Reads current physical screen cursor coordinates [x, y]."""
    user32 = windows_apps._get_user32()
    if user32:
        try:
            pt = ctypes.wintypes.POINT()
            if user32.GetCursorPos(ctypes.byref(pt)):
                return [int(pt.x), int(pt.y)]
        except Exception:
            pass
    try:
        import pyautogui
        pos = pyautogui.position()
        return [int(pos[0]), int(pos[1])]
    except Exception:
        return [0, 0]


def get_window_rect(hwnd: int) -> List[int]:
    """Returns [left, top, right, bottom] for a Win32 HWND, or empty list if unavailable."""
    user32 = windows_apps._get_user32()
    if not user32 or not hwnd:
        return []
    try:
        rc = ctypes.wintypes.RECT()
        if user32.GetWindowRect(int(hwnd), ctypes.byref(rc)):
            return [int(rc.left), int(rc.top), int(rc.right), int(rc.bottom)]
    except Exception:
        pass
    return []


def _assign_monitor_index(rect: List[int], monitors: List[MonitorInfo]) -> int:
    if len(rect) != 4 or not monitors:
        return 0
    cx = (rect[0] + rect[2]) // 2
    cy = (rect[1] + rect[3]) // 2
    for m in monitors:
        b = m.bounds
        if b[0] <= cx <= b[2] and b[1] <= cy <= b[3]:
            return m.index
    return 0


def _is_dialog_hwnd(hwnd: int, title: str) -> bool:
    user32 = windows_apps._get_user32()
    if user32 and hwnd:
        try:
            buf = ctypes.create_unicode_buffer(128)
            if user32.GetClassNameW(int(hwnd), buf, 128) > 0:
                if buf.value == "#32770":
                    return True
        except Exception:
            pass
    low = (title or "").lower()
    return any(k in low for k in ("confirm", "dialog", "who's using chrome", "save as", "open file"))


class EnvironmentObserver:
    """Captures structured, on-demand Windows environment observations and deltas."""

    def __init__(self):
        self._last_snapshot: Optional[EnvironmentSnapshot] = None

    @property
    def last_snapshot(self) -> Optional[EnvironmentSnapshot]:
        return self._last_snapshot

    def observe(
        self,
        *,
        include_ui: bool = False,
        include_browser: bool = True,
        working_memory: Optional[Any] = None,
        max_ui_elements: int = 25,
    ) -> EnvironmentSnapshot:
        """Observes live OS/window/input/monitor state on demand without continuous recording."""
        now = time.time()
        obs_id = f"obs_{uuid.uuid4().hex[:8]}"
        monitors = enumerate_monitors()
        v_screen = get_virtual_screen_bounds()
        mouse_pos = get_mouse_position()
        user32 = windows_apps._get_user32()

        raw_windows = windows_apps.enumerate_visible_windows()
        win_objs: List[WindowInfo] = []
        dialogs: List[WindowInfo] = []
        running_set: set[str] = set()

        for rw in raw_windows:
            hwnd = int(rw.get("hwnd") or 0)
            title = str(rw.get("title") or "")
            proc = str(rw.get("process_name") or "")
            rect = get_window_rect(hwnd)
            is_min = bool(rw.get("is_minimized", False))
            is_max = bool(rw.get("is_maximized", False))
            if user32 and hwnd and "is_minimized" not in rw:
                is_min = bool(user32.IsIconic(hwnd))
            if user32 and hwnd and "is_maximized" not in rw:
                is_max = bool(user32.IsZoomed(hwnd))
            dlg = _is_dialog_hwnd(hwnd, title)
            w_obj = WindowInfo(
                hwnd=hwnd,
                title=title,
                pid=int(rw.get("pid") or 0),
                process_name=proc,
                rect=rect,
                is_minimized=is_min,
                is_maximized=is_max,
                monitor_index=_assign_monitor_index(rect, monitors),
                z_index=int(rw.get("z_index", len(win_objs))),
                is_dialog=dlg,
            )
            win_objs.append(w_obj)
            if dlg:
                dialogs.append(w_obj)
            if proc:
                running_set.add(proc.lower())

        # Resolve target foreground excluding IRA's own windows
        fg_raw = windows_apps.get_target_foreground_window(exclude_ira=True)
        fg_hwnd = int(fg_raw.get("hwnd") or 0)
        fg_win: Optional[WindowInfo] = next((w for w in win_objs if w.hwnd == fg_hwnd), None)
        if fg_win is None and fg_hwnd:
            fg_rect = get_window_rect(fg_hwnd)
            is_min_fg = bool(user32.IsIconic(fg_hwnd)) if user32 else False
            is_max_fg = bool(user32.IsZoomed(fg_hwnd)) if user32 else False
            fg_win = WindowInfo(
                hwnd=fg_hwnd,
                title=str(fg_raw.get("title") or ""),
                pid=int(fg_raw.get("pid") or 0),
                process_name=str(fg_raw.get("process_name") or ""),
                rect=fg_rect,
                is_minimized=is_min_fg,
                is_maximized=is_max_fg,
                monitor_index=_assign_monitor_index(fg_rect, monitors),
                is_dialog=_is_dialog_hwnd(fg_hwnd, str(fg_raw.get("title") or "")),
            )

        prev_win: Optional[WindowInfo] = next(
            (w for w in win_objs if w.hwnd != fg_hwnd and not w.is_minimized),
            None,
        )
        if prev_win is None and working_memory and getattr(working_memory, "previous_window", None):
            pw = working_memory.previous_window
            if int(pw.get("hwnd") or 0) != fg_hwnd:
                prev_win = WindowInfo(
                    hwnd=int(pw.get("hwnd") or 0),
                    title=str(pw.get("title") or ""),
                    pid=int(pw.get("pid") or 0),
                    process_name=str(pw.get("process_name") or ""),
                )

        # Optional running non-windowed processes summary capped concisely
        try:
            for p in psutil.process_iter(["name"]):
                pname = str(p.info.get("name") or "").strip().lower()
                if pname and pname.endswith(".exe"):
                    running_set.add(pname)
                    if len(running_set) >= 60:
                        break
        except Exception:
            pass

        browser_state: Optional[Dict[str, Any]] = None
        if include_browser:
            try:
                from automation import browser_controller
                mgr = browser_controller.get_browser_manager(create=False)
                if mgr is not None:
                    browser_state = mgr.get_status_snapshot()
            except Exception:
                browser_state = None
            if browser_state is None and fg_win and fg_win.process_name.lower() in ("chrome.exe", "msedge.exe", "firefox.exe", "brave.exe"):
                browser_state = {
                    "active": True,
                    "controller": "user_browser_window",
                    "browser": fg_win.process_name.lower(),
                    "title": fg_win.title,
                }

        ui_summary: List[Dict[str, Any]] = []
        focused_input: Optional[Dict[str, Any]] = None
        if include_ui and fg_win and fg_win.hwnd:
            try:
                from automation import ui_controller
                ui_res = ui_controller.inspect_window(target_hwnd=fg_win.hwnd, max_elements=max_ui_elements, timeout_sec=0.8)
                if ui_res.get("status") == "success":
                    ui_summary = ui_res.get("elements") or []
                    focused_input = ui_res.get("focused_element")
            except Exception:
                pass

        changes: List[Dict[str, Any]] = []
        if self._last_snapshot is not None:
            prev_snap = self._last_snapshot
            prev_fg_hwnd = prev_snap.foreground_window.hwnd if prev_snap.foreground_window else 0
            cur_fg_hwnd = fg_win.hwnd if fg_win else 0
            if cur_fg_hwnd != prev_fg_hwnd:
                changes.append({"type": "focus_changed", "from_hwnd": prev_fg_hwnd, "to_hwnd": cur_fg_hwnd})
            elif fg_win and prev_snap.foreground_window and fg_win.title != prev_snap.foreground_window.title:
                changes.append({"type": "title_changed", "hwnd": cur_fg_hwnd, "title": fg_win.title})
            prev_hwnds = {w.hwnd for w in prev_snap.visible_windows}
            cur_hwnds = {w.hwnd for w in win_objs}
            for added in sorted(cur_hwnds - prev_hwnds)[:5]:
                w_add = next((w for w in win_objs if w.hwnd == added), None)
                changes.append({"type": "window_opened", "hwnd": added, "title": w_add.title if w_add else ""})
            for closed in sorted(prev_hwnds - cur_hwnds)[:5]:
                changes.append({"type": "window_closed", "hwnd": closed})

        snapshot = EnvironmentSnapshot(
            observation_id=obs_id,
            observed_at=now,
            foreground_window=fg_win,
            previous_window=prev_win,
            visible_windows=win_objs,
            running_apps=sorted(running_set),
            monitors=monitors,
            virtual_screen=v_screen,
            mouse_position=mouse_pos,
            open_dialogs=dialogs,
            focused_input=focused_input,
            active_browser=browser_state,
            visible_ui_summary=ui_summary,
            recent_changes=changes,
            available=bool(win_objs or fg_win or v_screen),
            confidence=1.0 if fg_hwnd else (0.7 if win_objs else 0.35),
        )
        self._last_snapshot = snapshot
        return snapshot


_DEFAULT_OBSERVER = EnvironmentObserver()


def get_environment_observer() -> EnvironmentObserver:
    return _DEFAULT_OBSERVER


def get_environment_state(include_ui: bool = False, include_browser: bool = True) -> Dict[str, Any]:
    """Tool-callable wrapper returning a structured snapshot of the current Windows environment."""
    snap = _DEFAULT_OBSERVER.observe(include_ui=include_ui, include_browser=include_browser)
    return {
        "status": "success" if snap.available else "partial",
        "outcome": "success" if snap.available else "partial",
        "verification_status": "verified" if snap.foreground_window else "partial",
        "snapshot": snap.to_dict(),
        "message": f"Environment observed ({snap.compact_summary()}).",
    }
