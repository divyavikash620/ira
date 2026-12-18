"""Windows application discovery, known-folder resolution, process/window tracking, and environment verification.

Replaces fragile hardcoded executable guesses and blind shortcuts with:
- Multi-source discovery: built-in system apps, PATH (`shutil.which`), Registry `App Paths`,
  Start Menu `.lnk` shortcuts, and Uninstall metadata (no admin required).
- Z-order Win32 window enumeration, foreground verification, MRU previous-window switching,
  and delegation-aware launch verification (for Chrome, Edge, VS Code, Explorer, Calculator).
- Structured known-folder resolution and mtime-sorted file search.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from difflib import SequenceMatcher
import logging
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    import winreg
except ImportError:  # pragma: no cover - non-Windows fallback
    winreg = None  # type: ignore

import psutil

import config

logger = logging.getLogger("VoiceAssistantWindows")

# Excluded shell / overlay window titles and assistant HWNDs so foreground inspection never targets HUD.
_ASSISTANT_HWNDS: set = set()

_IGNORED_WINDOW_TITLES = {
    "program manager",
    "windows input experience",
    "microsoft text input application",
    "ira hud",
    "settings",  # only ignored if empty/cloaked; handled carefully below
}

_IGNORED_EXACT_TITLES = {
    "program manager",
    "windows input experience",
    "microsoft text input application",
    "ira hud",
}


def register_assistant_hwnd(hwnd: int) -> None:
    """Registers an IRA-owned HUD/overlay HWND so target window checks ignore it."""
    if isinstance(hwnd, int) and hwnd > 0:
        _ASSISTANT_HWNDS.add(hwnd)


def is_assistant_hwnd(hwnd: int, title: str = "") -> bool:
    """Returns True if an HWND or title belongs to IRA's own HUD/overlay windows."""
    if isinstance(hwnd, int) and hwnd in _ASSISTANT_HWNDS:
        return True
    if title and title.strip().lower() == "ira hud":
        return True
    return False


@dataclass(frozen=True)
class AppSpec:
    canonical_name: str
    aliases: Tuple[str, ...]
    executable: str
    process_names: Tuple[str, ...]
    title_hints: Tuple[str, ...] = ()
    uri_target: Optional[str] = None
    single_instance_delegating: bool = False


# Canonical app definitions shared identically across tools and intent router.
KNOWN_WINDOWS_APPS: Tuple[AppSpec, ...] = (
    AppSpec(
        canonical_name="chrome",
        aliases=("chrome", "google chrome"),
        executable="chrome.exe",
        process_names=("chrome.exe",),
        title_hints=("chrome", "google chrome", "new tab"),
        single_instance_delegating=True,
    ),
    AppSpec(
        canonical_name="msedge",
        aliases=("edge", "microsoft edge", "msedge", "msedge.exe"),
        executable="msedge.exe",
        process_names=("msedge.exe",),
        title_hints=("edge", "microsoft edge"),
        single_instance_delegating=True,
    ),
    AppSpec(
        canonical_name="firefox",
        aliases=("firefox", "mozilla firefox"),
        executable="firefox.exe",
        process_names=("firefox.exe",),
        title_hints=("firefox", "mozilla firefox"),
        single_instance_delegating=True,
    ),
    AppSpec(
        canonical_name="notepad",
        aliases=("notepad", "text editor"),
        executable="notepad.exe",
        process_names=("notepad.exe",),
        title_hints=("notepad", "untitled"),
        single_instance_delegating=True,  # Win11 Notepad tabs can delegate to existing process
    ),
    AppSpec(
        canonical_name="calculator",
        aliases=("calc", "calculator"),
        executable="calc.exe",
        process_names=("calculatorapp.exe", "calculator.exe", "calc.exe", "applicationframehost.exe"),
        title_hints=("calculator",),
        single_instance_delegating=True,
    ),
    AppSpec(
        canonical_name="explorer",
        aliases=("explorer", "file explorer", "files"),
        executable="explorer.exe",
        process_names=("explorer.exe",),
        title_hints=("file explorer", "home", "downloads", "documents", "desktop", "this pc"),
        single_instance_delegating=True,
    ),
    AppSpec(
        canonical_name="vscode",
        aliases=("code", "vscode", "vs code", "visual studio code"),
        executable="code.cmd",
        process_names=("code.exe",),
        title_hints=("visual studio code",),
        single_instance_delegating=True,
    ),
    AppSpec(
        canonical_name="terminal",
        aliases=("terminal", "windows terminal"),
        executable="wt.exe",
        process_names=("windowsterminal.exe", "wt.exe", "cmd.exe"),
        title_hints=("terminal", "powershell", "command prompt"),
        single_instance_delegating=True,
    ),
    AppSpec(
        canonical_name="cmd",
        aliases=("cmd", "command prompt"),
        executable="cmd.exe",
        process_names=("cmd.exe", "windowsterminal.exe", "conhost.exe"),
        title_hints=("command prompt", "cmd.exe"),
    ),
    AppSpec(
        canonical_name="powershell",
        aliases=("powershell", "windows powershell"),
        executable="powershell.exe",
        process_names=("powershell.exe", "pwsh.exe", "windowsterminal.exe"),
        title_hints=("powershell",),
    ),
    AppSpec(
        canonical_name="taskmgr",
        aliases=("task manager", "taskmgr"),
        executable="taskmgr.exe",
        process_names=("taskmgr.exe",),
        title_hints=("task manager",),
        single_instance_delegating=True,
    ),
    AppSpec(
        canonical_name="mspaint",
        aliases=("paint", "mspaint", "mspaint.exe"),
        executable="mspaint.exe",
        process_names=("mspaint.exe",),
        title_hints=("paint",),
    ),
    AppSpec(
        canonical_name="spotify",
        aliases=("spotify", "spotify.exe"),
        executable="spotify.exe",
        process_names=("spotify.exe",),
        title_hints=("spotify",),
        single_instance_delegating=True,
    ),
    AppSpec(
        canonical_name="settings",
        aliases=("settings", "windows settings"),
        executable="ms-settings:",
        process_names=("systemsettings.exe", "applicationframehost.exe"),
        title_hints=("settings",),
        uri_target="ms-settings:",
        single_instance_delegating=True,
    ),
)

_ALIAS_TO_SPEC: Dict[str, AppSpec] = {
    alias.lower(): spec for spec in KNOWN_WINDOWS_APPS for alias in spec.aliases
}


@dataclass
class ResolvedApplication:
    query: str
    canonical_name: str
    command: List[str]
    source: str
    executable_path: Optional[str] = None
    process_names: Tuple[str, ...] = ()
    title_hints: Tuple[str, ...] = ()
    needs_shell: bool = False
    use_startfile: bool = False
    single_instance_delegating: bool = False
    ambiguous: bool = False
    candidates: List[Dict[str, str]] = field(default_factory=list)
    error_code: Optional[str] = None
    error_message: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "query": self.query,
            "canonical_name": self.canonical_name,
            "command": list(self.command),
            "source": self.source,
            "executable_path": self.executable_path,
            "process_names": list(self.process_names),
            "title_hints": list(self.title_hints),
            "needs_shell": self.needs_shell,
            "use_startfile": self.use_startfile,
            "single_instance_delegating": self.single_instance_delegating,
            "ambiguous": self.ambiguous,
            "candidates": list(self.candidates),
            "error_code": self.error_code,
            "error_message": self.error_message,
        }


def is_valid_app_query(query: str) -> Tuple[bool, str]:
    """Rejects obvious URLs, file paths, folders, or multi-step clauses passed as app names."""
    q = (query or "").strip()
    if not q:
        return False, "Application name cannot be empty."
    low = q.lower()

    if re.search(r"[&|;><\n\r`$]", q):
        return False, "Application name contains illegal shell characters."
    if re.match(r"^(https?://|www\.)", low) or re.search(r"\b[a-z0-9-]+\.(com|org|net|io|dev|in|edu)\b", low):
        return False, f"'{q}' appears to be a website/URL, not a local desktop application."
    if any(tok in low for tok in (" and ", " then ", "search for ", "find the ", "scroll down", "click the ")):
        return False, f"'{q}' is a multi-step instruction, not a single application name."
    if low.startswith(("the folder ", "folder ", "my downloads", "downloads folder", "my documents", "desktop ")):
        return False, f"'{q}' refers to a folder or file location, not an application."
    if ("\\" in q or "/" in q) and not q.lower().endswith((".exe", ".cmd", ".bat", ".lnk")):
        return False, f"'{q}' is a path rather than a registered application name."
    return True, ""


class ApplicationResolver:
    """Resolves Windows applications via system paths, Registry App Paths, Start Menu, and Uninstall metadata."""

    def __init__(self) -> None:
        self._shortcut_cache: Optional[List[Tuple[str, Path]]] = None
        self._shortcut_cache_ts: float = 0.0
        self._uninstall_cache: Optional[List[Dict[str, str]]] = None
        self._uninstall_cache_ts: float = 0.0

    @staticmethod
    def lookup_registry_app_path(exe_name: str) -> Optional[str]:
        """Queries HKCU/HKLM Windows `App Paths` registry entries without admin rights."""
        if winreg is None or not exe_name:
            return None
        candidates = [exe_name] if exe_name.lower().endswith(".exe") else [f"{exe_name}.exe", exe_name]
        subkeys = (
            r"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths",
            r"SOFTWARE\WOW6432Node\Microsoft\Windows\CurrentVersion\App Paths",
        )
        for cand in candidates:
            for root_hive in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
                for base_key in subkeys:
                    try:
                        with winreg.OpenKey(root_hive, f"{base_key}\\{cand}") as key:
                            val, _ = winreg.QueryValueEx(key, None)
                            if val:
                                cleaned = os.path.expandvars(str(val).strip().strip('"'))
                                if cleaned:
                                    return cleaned
                    except OSError:
                        continue
        return None

    def _scan_start_menu_shortcuts(self, force_refresh: bool = False) -> List[Tuple[str, Path]]:
        now = time.time()
        if not force_refresh and self._shortcut_cache is not None and (now - self._shortcut_cache_ts) < 60.0:
            return self._shortcut_cache

        dirs: List[Path] = []
        for env_key in ("ProgramData", "APPDATA"):
            base = os.environ.get(env_key)
            if base:
                p = Path(base) / "Microsoft" / "Windows" / "Start Menu" / "Programs"
                if p.is_dir():
                    dirs.append(p)

        shortcuts: List[Tuple[str, Path]] = []
        for root_dir in dirs:
            try:
                for p in root_dir.rglob("*.lnk"):
                    shortcuts.append((p.stem.lower(), p))
            except OSError as e:
                logger.debug(f"Start Menu scan note for {root_dir}: {e}")

        self._shortcut_cache = shortcuts
        self._shortcut_cache_ts = now
        return shortcuts

    def _scan_uninstall_metadata(self, force_refresh: bool = False) -> List[Dict[str, str]]:
        now = time.time()
        if not force_refresh and self._uninstall_cache is not None and (now - self._uninstall_cache_ts) < 60.0:
            return self._uninstall_cache

        entries: List[Dict[str, str]] = []
        if winreg is None:
            self._uninstall_cache = entries
            self._uninstall_cache_ts = now
            return entries

        hives_paths = (
            (winreg.HKEY_CURRENT_USER, r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall"),
            (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall"),
            (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall"),
        )
        for hive, reg_path in hives_paths:
            try:
                with winreg.OpenKey(hive, reg_path) as parent:
                    sub_count = winreg.QueryInfoKey(parent)[0]
                    for i in range(sub_count):
                        try:
                            sub_name = winreg.EnumKey(parent, i)
                            with winreg.OpenKey(parent, sub_name) as sub:
                                try:
                                    disp_name, _ = winreg.QueryValueEx(sub, "DisplayName")
                                except OSError:
                                    continue
                                exe_candidate = ""
                                for field_name in ("DisplayIcon", "InstallLocation"):
                                    try:
                                        raw_v, _ = winreg.QueryValueEx(sub, field_name)
                                        if raw_v:
                                            v_clean = os.path.expandvars(str(raw_v).split(",")[0].strip().strip('"'))
                                            if field_name == "DisplayIcon" and v_clean.lower().endswith(".exe") and os.path.exists(v_clean):
                                                exe_candidate = v_clean
                                                break
                                    except OSError:
                                        pass
                                if disp_name and exe_candidate:
                                    entries.append({"name": str(disp_name), "exe": exe_candidate})
                        except OSError:
                            continue
            except OSError:
                continue

        self._uninstall_cache = entries
        self._uninstall_cache_ts = now
        return entries

    @staticmethod
    def _which_executable(candidate: str) -> Optional[str]:
        if not candidate:
            return None
        resolved = shutil.which(candidate)
        if resolved:
            return resolved
        if os.name == "nt":
            sys32 = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32"
            p = sys32 / candidate
            if p.exists():
                return str(p)
        return None

    def resolve(self, app_name: str) -> ResolvedApplication:
        """Resolves an application query across PATH, Registry App Paths, Start Menu, and Uninstall metadata."""
        valid, reason = is_valid_app_query(app_name)
        if not valid:
            return ResolvedApplication(
                query=app_name,
                canonical_name="",
                command=[],
                source="validation",
                error_code="INVALID_TARGET",
                error_message=reason,
            )

        clean = app_name.strip()
        low = clean.lower()

        # 1. Exact or normalized alias match against canonical Windows apps
        spec = _ALIAS_TO_SPEC.get(low)
        if spec is None and not low.endswith(".exe"):
            spec = _ALIAS_TO_SPEC.get(f"{low}.exe")

        if spec is not None:
            if spec.uri_target:
                return ResolvedApplication(
                    query=clean,
                    canonical_name=spec.canonical_name,
                    command=["cmd.exe", "/c", "start", spec.uri_target],
                    source="windows_uri",
                    executable_path=spec.uri_target,
                    process_names=spec.process_names,
                    title_hints=spec.title_hints,
                    needs_shell=False,
                    single_instance_delegating=spec.single_instance_delegating,
                )

            reg_path = self.lookup_registry_app_path(spec.executable)
            which_path = self._which_executable(spec.executable)
            resolved_path = which_path or reg_path
            launch_cmd = [resolved_path] if resolved_path else [spec.executable]
            needs_shell = any(str(arg).lower().endswith((".cmd", ".bat")) for arg in launch_cmd)
            return ResolvedApplication(
                query=clean,
                canonical_name=spec.canonical_name,
                command=launch_cmd,
                source="path" if which_path else ("registry_app_paths" if reg_path else "known_system_alias"),
                executable_path=resolved_path,
                process_names=spec.process_names,
                title_hints=spec.title_hints,
                needs_shell=needs_shell,
                single_instance_delegating=spec.single_instance_delegating,
            )

        # 2. Direct PATH / System32 lookup
        which_direct = self._which_executable(low) or (self._which_executable(f"{low}.exe") if not low.endswith((".exe", ".cmd", ".bat")) else None)
        if which_direct:
            stem = Path(which_direct).stem.lower()
            return ResolvedApplication(
                query=clean,
                canonical_name=stem,
                command=[which_direct],
                source="path",
                executable_path=which_direct,
                process_names=(f"{stem}.exe", Path(which_direct).name.lower()),
                title_hints=(stem, low),
                needs_shell=which_direct.lower().endswith((".cmd", ".bat")),
            )

        # 3. Windows Registry App Paths lookup
        reg_direct = self.lookup_registry_app_path(low)
        if reg_direct:
            stem = Path(reg_direct).stem.lower()
            return ResolvedApplication(
                query=clean,
                canonical_name=stem,
                command=[reg_direct],
                source="registry_app_paths",
                executable_path=reg_direct,
                process_names=(Path(reg_direct).name.lower(),),
                title_hints=(stem, low),
                single_instance_delegating=(stem in ("chrome", "msedge", "firefox", "code")),
            )

        # 4. Start Menu .lnk shortcuts & Uninstall metadata (ambiguity-checked!)
        candidates: List[Dict[str, str]] = []
        shortcuts = self._scan_start_menu_shortcuts()
        exact_lnk = [p for stem, p in shortcuts if stem == low]
        if len(exact_lnk) == 1:
            lnk_path = str(exact_lnk[0])
            return ResolvedApplication(
                query=clean,
                canonical_name=low,
                command=[lnk_path],
                source="start_menu_shortcut",
                executable_path=lnk_path,
                process_names=(f"{low}.exe",),
                title_hints=(low,),
                use_startfile=True,
                single_instance_delegating=True,
            )

        seen_names: set = set()
        for stem, p in shortcuts:
            if low in stem and stem not in seen_names:
                seen_names.add(stem)
                candidates.append({"name": p.stem, "path": str(p), "source": "start_menu_shortcut"})

        for entry in self._scan_uninstall_metadata():
            disp_low = entry["name"].lower()
            if disp_low == low:
                exe = entry["exe"]
                return ResolvedApplication(
                    query=clean,
                    canonical_name=low,
                    command=[exe],
                    source="uninstall_metadata",
                    executable_path=exe,
                    process_names=(Path(exe).name.lower(),),
                    title_hints=(low, Path(exe).stem.lower()),
                )
            if low in disp_low and disp_low not in seen_names:
                seen_names.add(disp_low)
                candidates.append({"name": entry["name"], "path": entry["exe"], "source": "uninstall_metadata"})

        if len(candidates) == 1:
            only = candidates[0]
            use_sf = only["source"] == "start_menu_shortcut"
            p_obj = Path(only["path"])
            return ResolvedApplication(
                query=clean,
                canonical_name=only["name"].lower(),
                command=[only["path"]],
                source=only["source"],
                executable_path=only["path"],
                process_names=(p_obj.name.lower(), f"{low}.exe") if not use_sf else (f"{low}.exe",),
                title_hints=(low, p_obj.stem.lower()),
                use_startfile=use_sf,
                single_instance_delegating=use_sf,
            )

        if len(candidates) > 1:
            return ResolvedApplication(
                query=clean,
                canonical_name="",
                command=[],
                source="ambiguous_match",
                ambiguous=True,
                candidates=candidates[:5],
                error_code="AMBIGUOUS_TARGET",
                error_message=(
                    f"Application query '{clean}' matched multiple installed apps: "
                    f"{', '.join(c['name'] for c in candidates[:5])}. Please be more specific."
                ),
            )

        return ResolvedApplication(
            query=clean,
            canonical_name="",
            command=[],
            source="not_found",
            error_code="NOT_FOUND",
            error_message=f"Could not find installed application matching '{clean}'.",
        )


_GLOBAL_RESOLVER = ApplicationResolver()


def get_application_resolver() -> ApplicationResolver:
    return _GLOBAL_RESOLVER


# ---------------------------------------------------------------------------
# Process & Win32 Window Tracking and Verification
# ---------------------------------------------------------------------------

def _get_user32():
    import ctypes
    windll = getattr(ctypes, "windll", None)
    return getattr(windll, "user32", None)


def get_foreground_window_snapshot() -> Dict[str, Any]:
    """Reads the current Win32 foreground window handle, title, PID, and process name."""
    import ctypes
    user32 = _get_user32()
    if not user32:
        return {"hwnd": 0, "title": "", "pid": 0, "process_name": "Unavailable", "available": False}
    try:
        hwnd = int(user32.GetForegroundWindow() or 0)
        if not hwnd:
            return {"hwnd": 0, "title": "", "pid": 0, "process_name": "None", "available": True}
        length = int(user32.GetWindowTextLengthW(hwnd) or 0)
        buf_size = max(length + 1, 512)
        buff = ctypes.create_unicode_buffer(buf_size)
        if length > 0:
            user32.GetWindowTextW(hwnd, buff, buf_size)
            title = buff.value
        else:
            title = ""
        pid_c = ctypes.c_ulong()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid_c))
        pid = int(pid_c.value)
        proc_name = "Unknown"
        if pid > 0:
            try:
                proc_name = psutil.Process(pid).name()
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        return {
            "hwnd": hwnd,
            "title": title,
            "pid": pid,
            "process_name": proc_name,
            "available": True,
        }
    except Exception as e:
        logger.debug(f"get_foreground_window_snapshot error: {e}")
        return {"hwnd": 0, "title": "", "pid": 0, "process_name": "Error", "available": False}


def enumerate_visible_windows(include_untitled: bool = False) -> List[Dict[str, Any]]:
    """Enumerates visible top-level Win32 windows in Z-order (front-to-back)."""
    import ctypes
    user32 = _get_user32()
    if not user32:
        return []

    results: List[Dict[str, Any]] = []
    WNDENUMPROC = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
    pid_cache: Dict[int, str] = {}

    def _callback(hwnd_ptr, _lparam):
        try:
            hwnd = int(hwnd_ptr)
            if not user32.IsWindowVisible(hwnd):
                return True
            length = int(user32.GetWindowTextLengthW(hwnd) or 0)
            title = ""
            if length > 0:
                buf = ctypes.create_unicode_buffer(length + 1)
                user32.GetWindowTextW(hwnd, buf, length + 1)
                title = buf.value.strip()
            if not include_untitled and not title:
                return True
            if is_assistant_hwnd(hwnd, title) or title.lower() in _IGNORED_EXACT_TITLES:
                return True

            pid_c = ctypes.c_ulong()
            user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid_c))
            pid = int(pid_c.value)
            if pid not in pid_cache:
                pname = "Unknown"
                if pid > 0:
                    try:
                        pname = psutil.Process(pid).name()
                    except (psutil.NoSuchProcess, psutil.AccessDenied):
                        pass
                pid_cache[pid] = pname

            is_minimized = bool(user32.IsIconic(hwnd))
            is_maximized = bool(user32.IsZoomed(hwnd))
            results.append(
                {
                    "hwnd": hwnd,
                    "title": title,
                    "pid": pid,
                    "process_name": pid_cache[pid],
                    "is_minimized": is_minimized,
                    "is_maximized": is_maximized,
                    "z_index": len(results),
                }
            )
        except Exception:
            pass
        return True

    try:
        user32.EnumWindows(WNDENUMPROC(_callback), 0)
    except Exception as e:
        logger.debug(f"EnumWindows note: {e}")
    return results


def activate_window_by_hwnd(hwnd: int) -> Tuple[bool, str]:
    """Restores (if minimized) and activates a Win32 window, verifying foreground status."""
    import ctypes
    user32 = _get_user32()
    if not user32 or not hwnd:
        return False, "No valid Win32 window handle."

    try:
        SW_RESTORE = 9
        if user32.IsIconic(hwnd):
            user32.ShowWindow(hwnd, SW_RESTORE)

        fg_hwnd = int(user32.GetForegroundWindow() or 0)
        if fg_hwnd != hwnd:
            cur_tid = ctypes.windll.kernel32.GetCurrentThreadId()
            fg_tid = user32.GetWindowThreadProcessId(fg_hwnd, None) if fg_hwnd else 0
            attached = False
            if fg_tid and fg_tid != cur_tid:
                try:
                    attached = bool(user32.AttachThreadInput(fg_tid, cur_tid, True))
                except Exception:
                    attached = False
            try:
                user32.BringWindowToTop(hwnd)
                user32.SetForegroundWindow(hwnd)
            finally:
                if attached:
                    try:
                        user32.AttachThreadInput(fg_tid, cur_tid, False)
                    except Exception:
                        pass

        # Brief settle and verify
        deadline = time.perf_counter() + 0.45
        while time.perf_counter() < deadline:
            now_fg = int(user32.GetForegroundWindow() or 0)
            if now_fg == hwnd:
                return True, "Window is now active in the foreground."
            time.sleep(0.05)

        now_fg = int(user32.GetForegroundWindow() or 0)
        if now_fg == hwnd:
            return True, "Window is now active in the foreground."
        return False, f"Window activation requested for HWND {hwnd}, but foreground HWND is {now_fg}."
    except Exception as e:
        return False, f"Window activation failed: {type(e).__name__}: {e}"


def get_target_foreground_window(exclude_ira: bool = True) -> Dict[str, Any]:
    """Returns the user's real active target window, ignoring IRA HUD or overlay HWNDs."""
    snap = get_foreground_window_snapshot()
    hwnd = int(snap.get("hwnd") or 0)
    title = str(snap.get("title") or "")
    if hwnd and (
        not exclude_ira
        or (not is_assistant_hwnd(hwnd, title) and title.lower() not in _IGNORED_EXACT_TITLES)
    ):
        return snap

    # Foreground was HUD/ignored or transiently unfocused; pick highest Z-order non-minimized user window.
    visible = enumerate_visible_windows()
    for w in visible:
        if not w.get("is_minimized"):
            return {
                "hwnd": w["hwnd"],
                "title": w["title"],
                "pid": w["pid"],
                "process_name": w["process_name"],
                "available": True,
            }
    if visible:
        w = visible[0]
        return {
            "hwnd": w["hwnd"],
            "title": w["title"],
            "pid": w["pid"],
            "process_name": w["process_name"],
            "available": True,
        }
    return snap


def verify_foreground_window(expected_target: str = "") -> Dict[str, Any]:
    """Verifies whether a valid user foreground window (and optional expected title/process) is active."""
    snap = get_target_foreground_window(exclude_ira=True)
    hwnd = int(snap.get("hwnd") or 0)
    title = str(snap.get("title") or "")
    proc = str(snap.get("process_name") or "")

    if hwnd == 0:
        return {
            "verified": False,
            "error_code": "NO_FOREGROUND_WINDOW",
            "message": "No active foreground desktop window detected (headless or locked session).",
            "window": snap,
        }

    exp = (expected_target or "").strip().lower()
    if exp:
        exp_stem = exp.removesuffix(".exe")
        if exp in title.lower() or exp in proc.lower() or exp_stem in title.lower() or exp_stem in proc.lower():
            return {
                "verified": True,
                "error_code": None,
                "message": f"Verified active foreground window '{title}' ({proc}) matches '{expected_target}'.",
                "window": snap,
            }
        return {
            "verified": False,
            "error_code": "VERIFICATION_FAILED",
            "message": (
                f"Expected foreground window matching '{expected_target}', "
                f"but active window is '{title}' ({proc})."
            ),
            "window": snap,
        }

    if title.lower() in _IGNORED_EXACT_TITLES:
        return {
            "verified": False,
            "error_code": "VERIFICATION_FAILED",
            "message": f"Active window '{title}' is a desktop overlay/shell, not an input target.",
            "window": snap,
        }

    return {
        "verified": True,
        "error_code": None,
        "message": f"Active foreground window verified: '{title}' ({proc}).",
        "window": snap,
    }


def verify_application_launch(
    *,
    resolved: ResolvedApplication,
    launched_pid: Optional[int],
    pre_pids: set,
    pre_hwnds: set,
    timeout_sec: float = 5.0,
) -> Dict[str, Any]:
    """Verifies that a launched application created or activated an actual visible window.

    Handles both newly spawned PIDs and single-instance delegating apps (Chrome, Edge, VS Code, Notepad)
    whose launcher PID exits while an existing process opens or surfaces a window.
    """
    proc_targets = tuple(p.lower() for p in resolved.process_names)
    hints = tuple(h.lower() for h in resolved.title_hints if h)
    deadline = time.perf_counter() + max(0.3, float(timeout_sec))

    while time.perf_counter() <= deadline:
        windows = enumerate_visible_windows()
        # 1. Exact new window matching launched PID or newly spawned process
        for w in windows:
            is_new_win = w["hwnd"] not in pre_hwnds
            pid_match = launched_pid and w["pid"] == launched_pid
            proc_match = w["process_name"].lower() in proc_targets
            hint_match = any(h in w["title"].lower() for h in hints)
            if pid_match or (is_new_win and (proc_match or hint_match)):
                return {
                    "verified": True,
                    "status": "success",
                    "outcome": "success",
                    "verification_status": "verified",
                    "delegated": not bool(pid_match),
                    "window": w,
                    "message": f"Verified '{resolved.canonical_name}' window '{w['title']}' ({w['process_name']}).",
                }

        # 2. Single-instance delegation: check if foreground or any visible window already matches target app
        if resolved.single_instance_delegating:
            fg = get_foreground_window_snapshot()
            fg_proc = str(fg.get("process_name") or "").lower()
            if fg.get("hwnd") and (fg_proc in proc_targets or any(h in str(fg.get("title", "")).lower() for h in hints)):
                return {
                    "verified": True,
                    "status": "success",
                    "outcome": "success",
                    "verification_status": "verified",
                    "delegated": True,
                    "window": fg,
                    "message": f"Verified active '{resolved.canonical_name}' window '{fg.get('title')}' (delegated).",
                }
            for w in windows:
                if w["process_name"].lower() in proc_targets:
                    return {
                        "verified": True,
                        "status": "success",
                        "outcome": "success",
                        "verification_status": "verified",
                        "delegated": True,
                        "window": w,
                        "message": f"Verified running '{resolved.canonical_name}' window '{w['title']}' (single-instance).",
                    }

        time.sleep(0.15)

    # Post-timeout diagnostic: check if process itself exists without a visible window (e.g. headless Session 0)
    running_target_pids: List[int] = []
    valid_pid = launched_pid if (isinstance(launched_pid, int) and not isinstance(launched_pid, bool) and launched_pid > 0) else None
    if valid_pid and psutil.pid_exists(valid_pid):
        try:
            p = psutil.Process(valid_pid)
            if p.is_running() and p.status() != psutil.STATUS_ZOMBIE:
                running_target_pids.append(valid_pid)
        except Exception:
            pass
    if not running_target_pids:
        for p in psutil.process_iter(["pid", "name"]):
            try:
                pname = str(p.info.get("name") or "").lower()
                if pname in proc_targets and p.info["pid"] not in pre_pids:
                    running_target_pids.append(int(p.info["pid"]))
            except Exception:
                continue

    if running_target_pids:
        return {
            "verified": False,
            "status": "unverified",
            "outcome": "unverified",
            "verification_status": "unverified",
            "error_code": "WINDOW_NOT_VERIFIED",
            "delegated": False,
            "pids": running_target_pids,
            "message": (
                f"Started process for '{resolved.canonical_name}' (PID {running_target_pids[0]}), "
                "but could not verify a visible desktop window within timeout."
            ),
        }

    return {
        "verified": False,
        "status": "error",
        "outcome": "failure",
        "verification_status": "failed",
        "error_code": "VERIFICATION_FAILED",
        "delegated": False,
        "message": f"Launched '{resolved.canonical_name}', but neither a window nor a running target process was detected.",
    }


def switch_to_previous_window() -> Dict[str, Any]:
    """Switches deterministically to the most recent previous visible desktop window via Z-order."""
    fg_before = get_foreground_window_snapshot()
    windows = enumerate_visible_windows()
    if not windows:
        return {
            "status": "unverified",
            "outcome": "unverified",
            "error_code": "NO_VISIBLE_WINDOWS",
            "verification_status": "failed",
            "message": "No visible desktop windows available to switch to in this session.",
        }

    fg_hwnd = int(fg_before.get("hwnd") or 0)
    target = next((w for w in windows if w["hwnd"] != fg_hwnd), None)
    if target is None:
        return {
            "status": "error",
            "outcome": "failure",
            "error_code": "NOT_FOUND",
            "verification_status": "not_applicable",
            "message": "No previous window exists to switch to.",
        }

    ok, detail = activate_window_by_hwnd(target["hwnd"])
    if not ok:
        return {
            "status": "unverified",
            "outcome": "unverified",
            "error_code": "VERIFICATION_FAILED",
            "verification_status": "failed",
            "target_window": target,
            "message": f"Attempted switching to '{target['title']}', but focus verification failed: {detail}",
        }

    return {
        "status": "success",
        "outcome": "success",
        "verification_status": "verified",
        "previous_window": target["title"],
        "window": target,
        "message": f"Switched to previous window '{target['title']}' ({target['process_name']}).",
    }


def find_matching_windows(target: str) -> List[Dict[str, Any]]:
    """Matches visible windows against a user-specified window title or application name."""
    clean = (target or "").strip().lower()
    if not clean:
        return []
    spec = _ALIAS_TO_SPEC.get(clean)
    hints: List[str] = [clean]
    proc_names: set = set()
    if spec:
        hints.extend(spec.title_hints)
        proc_names.update(p.lower() for p in spec.process_names)

    windows = enumerate_visible_windows()
    scored: List[Tuple[int, Dict[str, Any]]] = []
    for w in windows:
        w_title = w["title"].lower()
        w_proc = w["process_name"].lower()
        if w_proc in proc_names or w_proc.removesuffix(".exe") == clean:
            scored.append((0, w))
        elif w_title == clean:
            scored.append((0, w))
        elif any(h in w_title for h in hints):
            scored.append((1, w))
    scored.sort(key=lambda item: (item[0], item[1]["z_index"]))
    return [item[1] for item in scored]


# ---------------------------------------------------------------------------
# Known User Directories & Structured Metadata-Aware File Search
# ---------------------------------------------------------------------------

KNOWN_USER_FOLDERS = {
    "home": config.USER_HOME,
    "userprofile": config.USER_HOME,
    "desktop": config.USER_HOME / "Desktop",
    "documents": config.USER_HOME / "Documents",
    "my documents": config.USER_HOME / "Documents",
    "downloads": config.USER_HOME / "Downloads",
    "my downloads": config.USER_HOME / "Downloads",
    "pictures": config.USER_HOME / "Pictures",
    "music": config.USER_HOME / "Music",
    "videos": config.USER_HOME / "Videos",
}


def _normalize_folder_phrase(text: str) -> str:
    """Strips articles, possessives, and trailing directory words cleanly."""
    clean = " ".join(str(text or "").strip().strip('"').strip("'").split()).lower()
    changed = True
    while changed and clean:
        changed = False
        for prefix in ("the ", "my ", "that ", "this ", "a ", "an ", "folder ", "directory "):
            if clean.startswith(prefix):
                clean = clean[len(prefix):].strip()
                changed = True
        for suffix in (" folder", " directory", " dir"):
            if clean.endswith(suffix):
                clean = clean[:-len(suffix)].strip()
                changed = True
    return clean


def _fold_name(text: str) -> str:
    """Folds casing, spaces, underscores, and hyphens so 'file handling' == 'FileHandling'."""
    return re.sub(r"[\s_\-]+", "", _normalize_folder_phrase(text))


def _match_child_directory(root_path: Path, raw_sub: str) -> Tuple[Optional[Path], List[Dict[str, str]], Optional[str]]:
    """Matches a subdirectory cleanly by exact name, folded name, or high-confidence fuzzy score."""
    if not root_path or not root_path.is_dir():
        return None, [], f"Root folder '{root_path}' does not exist."

    clean_sub = _normalize_folder_phrase(raw_sub)
    folded_sub = _fold_name(raw_sub)
    if not clean_sub:
        return root_path, [], None

    direct = root_path / raw_sub.strip()
    if direct.is_dir():
        return direct, [], None
    direct_clean = root_path / clean_sub
    if direct_clean.is_dir():
        return direct_clean, [], None

    children: List[Path] = []
    try:
        children = [c for c in root_path.iterdir() if c.is_dir()]
    except OSError:
        children = []

    for child in children:
        if child.name.lower() == clean_sub or _normalize_folder_phrase(child.name) == clean_sub:
            return child, [], None

    folded_matches = [child for child in children if _fold_name(child.name) == folded_sub and folded_sub]
    if len(folded_matches) == 1:
        return folded_matches[0], [], None
    if len(folded_matches) > 1:
        cands = [{"name": c.name, "path": str(c)} for c in folded_matches[:5]]
        return None, cands, f"Multiple folders matched '{raw_sub}' inside {root_path}."

    # Confidence-gated fuzzy directory matching (never silently pick among close ties)
    scored: List[Tuple[float, Path]] = []
    for child in children:
        cf = _fold_name(child.name)
        if not cf:
            continue
        score = SequenceMatcher(None, folded_sub, cf).ratio()
        if folded_sub in cf or cf in folded_sub:
            score = max(score, 0.84)
        if score >= 0.72:
            scored.append((score, child))

    if scored:
        scored.sort(key=lambda item: item[0], reverse=True)
        top_score, top_path = scored[0]
        second_score = scored[1][0] if len(scored) > 1 else 0.0
        if top_score >= 0.80 and (top_score - second_score) >= 0.12:
            return top_path, [], None
        if len(scored) > 1 and (top_score - second_score) < 0.12:
            cands = [{"name": p.name, "path": str(p)} for _, p in scored[:4]]
            return None, cands, f"Multiple folders in {root_path} are close matches for '{clean_sub}'."

    return None, [], f"Folder '{clean_sub}' was not found inside {root_path}."


def resolve_user_folder_detailed(folder_query: str) -> Dict[str, Any]:
    """Resolves user directories with alias lookup, space/case folding, and ambiguity detection."""
    raw = (folder_query or "").strip().strip('"').strip("'")
    if not raw:
        return {"resolved": False, "path": None, "error_code": "INVALID_TARGET", "candidates": [], "error": "Folder name or path cannot be empty."}

    norm = _normalize_folder_phrase(raw)
    # 1. Check user-approved personal folder aliases in SQLite preferences cleanly
    try:
        import memory
        pref_exact = memory.get_preference(f"folder_alias:{norm}")
        if pref_exact and Path(pref_exact).is_dir():
            return {"resolved": True, "path": Path(pref_exact), "source": "preference_alias", "candidates": [], "error": None}
        prefs = memory.list_preferences(category="folder_alias").get("preferences", [])
        folded_norm = _fold_name(norm)
        for p_item in prefs:
            k_alias = str(p_item.get("key", "")).removeprefix("folder_alias:")
            if _fold_name(k_alias) == folded_norm and Path(p_item.get("value", "")).is_dir():
                return {"resolved": True, "path": Path(p_item["value"]), "source": "preference_alias", "candidates": [], "error": None}
    except Exception:
        pass

    # 2. Known top-level Windows folders
    if norm in KNOWN_USER_FOLDERS:
        p = KNOWN_USER_FOLDERS[norm]
        if p.is_dir():
            return {"resolved": True, "path": p, "source": "known_folder", "candidates": [], "error": None}
        return {"resolved": False, "path": None, "error_code": "NOT_FOUND", "candidates": [], "error": f"Known folder '{p}' does not exist."}

    # 3. Pattern: "<sub_phrase> on/in <root>" e.g. "the file handling folder on my desktop"
    m_on = re.match(
        r"^(.+?)\s+(?:on|in|inside|under)\s+(?:the\s+|my\s+)?(desktop|documents|downloads|pictures|music|videos|home)(?:\s+(?:folder|directory))?$",
        raw.strip(),
        re.IGNORECASE,
    )
    if m_on:
        sub_phrase = m_on.group(1).strip()
        root_key = m_on.group(2).lower()
        root_path = KNOWN_USER_FOLDERS.get(root_key)
        if root_path and root_path.is_dir():
            match, cands, err = _match_child_directory(root_path, sub_phrase)
            if match is not None:
                return {"resolved": True, "path": match, "source": f"{root_key}_child", "candidates": [], "error": None}
            return {
                "resolved": False,
                "path": None,
                "error_code": "AMBIGUOUS_TARGET" if cands else "NOT_FOUND",
                "candidates": cands,
                "error": err,
            }

    # 4. Direct expanded path
    expanded = Path(os.path.expandvars(os.path.expanduser(raw)))
    if expanded.is_dir():
        return {"resolved": True, "path": expanded, "source": "direct_path", "candidates": [], "error": None}

    # 5. Child directories under Desktop / Downloads / Documents (with space/case folding)
    ambiguous_pool: List[Dict[str, str]] = []
    for base in (KNOWN_USER_FOLDERS["desktop"], KNOWN_USER_FOLDERS["downloads"], KNOWN_USER_FOLDERS["documents"]):
        match, cands, _ = _match_child_directory(base, norm or raw)
        if match is not None:
            return {"resolved": True, "path": match, "source": f"{base.name.lower()}_child", "candidates": [], "error": None}
        ambiguous_pool.extend(cands)

    if ambiguous_pool:
        return {
            "resolved": False,
            "path": None,
            "error_code": "AMBIGUOUS_TARGET",
            "candidates": ambiguous_pool[:5],
            "error": f"Multiple folders matched '{norm}': {', '.join(c['name'] for c in ambiguous_pool[:4])}.",
        }

    return {
        "resolved": False,
        "path": None,
        "error_code": "NOT_FOUND",
        "candidates": [],
        "error": f"Could not resolve directory '{folder_query}'.",
    }


def resolve_user_folder(folder_query: str) -> Tuple[Optional[Path], Optional[str]]:
    """Resolves natural directory phrases (e.g. 'downloads', 'the file handling folder on my desktop') safely."""
    det = resolve_user_folder_detailed(folder_query)
    return det.get("path"), det.get("error")


def find_files_with_metadata(
    *,
    filename_query: str = "",
    folder: str = "",
    extension: str = "",
    sort_by: str = "modified_desc",
    limit: int = 10,
    max_depth: int = 3,
) -> Dict[str, Any]:
    """Searches directories cleanly with optional extension filter and mtime sorting."""
    clean_ext = extension.strip().lower()
    if clean_ext and not clean_ext.startswith("."):
        clean_ext = f".{clean_ext}"
    q_low = (filename_query or "").strip().lower()

    if folder:
        base_path, err = resolve_user_folder(folder)
        if err or base_path is None:
            return {
                "status": "error",
                "outcome": "failure",
                "error_code": "NOT_FOUND",
                "matches": [],
                "files": [],
                "message": err or f"Directory not found: '{folder}'.",
            }
        search_roots = [base_path]
    else:
        search_roots = [d for d in config.DEFAULT_SEARCH_DIRS if d.exists()]

    collected: List[Dict[str, Any]] = []
    seen_paths: set = set()

    for root_dir in search_roots:
        try:
            for dirpath, dirnames, filenames in os.walk(root_dir):
                rel = Path(dirpath).relative_to(root_dir)
                if len(rel.parts) > max_depth:
                    dirnames.clear()
                    continue
                for fname in filenames:
                    if clean_ext and not fname.lower().endswith(clean_ext):
                        continue
                    if q_low and q_low not in fname.lower():
                        continue
                    full_p = os.path.join(dirpath, fname)
                    if full_p in seen_paths:
                        continue
                    seen_paths.add(full_p)
                    try:
                        st = os.stat(full_p)
                        collected.append(
                            {
                                "name": fname,
                                "path": full_p,
                                "size_bytes": int(st.st_size),
                                "mtime": float(st.st_mtime),
                                "modified_iso": datetime.fromtimestamp(st.st_mtime).isoformat(timespec="seconds"),
                            }
                        )
                    except OSError:
                        continue
        except OSError as e:
            logger.debug(f"File scan note on {root_dir}: {e}")

    norm_sort = str(sort_by or "modified_desc").strip().lower()
    if norm_sort in ("mtime", "latest", "newest", "modified", "modified_desc"):
        collected.sort(key=lambda item: item["mtime"], reverse=True)
    elif norm_sort in ("oldest", "modified_asc"):
        collected.sort(key=lambda item: item["mtime"])
    elif norm_sort == "name":
        collected.sort(key=lambda item: item["name"].lower())

    capped = collected[: max(1, min(int(limit or 10), 25))]
    paths = [item["path"] for item in capped]
    return {
        "status": "success",
        "outcome": "success",
        "verification_status": "verified",
        "path": str(search_roots[0]) if search_roots else None,
        "search_roots": [str(r) for r in search_roots],
        "count": len(capped),
        "total_matched": len(collected),
        "matches": paths,
        "files": capped,
        "latest": capped[0] if capped else None,
        "message": (
            f"Found {len(collected)} matching file(s); top match is '{capped[0]['name']}'."
            if capped
            else "No matching files found."
        ),
    }
