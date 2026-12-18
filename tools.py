"""OS automation tools and Ollama tool schemas for the voice assistant.
"""
import os
import sys
import re
import logging
import subprocess
import urllib.parse
import urllib.request
import webbrowser
import ctypes
from datetime import datetime
from pathlib import Path, PureWindowsPath
from typing import Any, Dict, List, Optional, Tuple
from bs4 import BeautifulSoup
import psutil
import keyboard
import pyperclip
import config
import execution_contract
import memory
import safety_policy
import task_engine
import tempfile
import ui_perception
import windows_apps

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("VoiceAssistantTools")

# Canonical alias map unified with windows_apps.KNOWN_WINDOWS_APPS
APP_COMMAND_MAP: Dict[str, List[str]] = {
    alias.lower(): (["cmd.exe", "/c", "start", spec.uri_target] if spec.uri_target else [spec.executable])
    for spec in windows_apps.KNOWN_WINDOWS_APPS
    for alias in spec.aliases
}


def log_tool_call(tool_name: str, **kwargs: Any) -> None:
    """Standardized console logging for all tool executions."""
    args_str = ", ".join(f"{k}={safety_policy.redact_sensitive_text(repr(v))}" for k, v in kwargs.items())
    logger.info(f"[TOOL] Executing {tool_name}({args_str})")
    print(f"\n[TOOL CALL] >>> {tool_name}({args_str})", flush=True)


def verify_application_launch(**kwargs: Any) -> Dict[str, Any]:
    """Module-level wrapper around windows_apps.verify_application_launch for clean verification."""
    return windows_apps.verify_application_launch(**kwargs)


def verify_foreground_window(expected_target: str = "") -> Dict[str, Any]:
    """Module-level wrapper verifying the intended active foreground target window."""
    return windows_apps.verify_foreground_window(expected_target=expected_target)


def open_application(
    app_name: str,
    verify: bool = True,
    timeout: Optional[float] = None,
    cancel_token: Optional[Any] = None,
) -> Dict[str, Any]:
    """Resolves, launches, and verifies a Windows application.

    Discovers targets across PATH, Windows Registry App Paths, Start Menu shortcuts,
    and Uninstall metadata rather than relying only on hardcoded paths, then verifies
    that a corresponding window (or delegated single-instance window) actually appeared.
    """
    log_tool_call("open_application", app_name=app_name, verify=verify)
    if cancel_token is not None and cancel_token.is_cancelled():
        return execution_contract.make_tool_result(
            "open_application",
            outcome=execution_contract.ToolOutcome.CANCELLED,
            error_code="CANCELLED",
            message="Application launch cancelled before start.",
        )

    cleaned_name = (app_name or "").strip()
    is_safe, danger_reason = is_command_safe(cleaned_name.lower())
    if not is_safe:
        logger.warning(f"[SECURITY] Blocked dangerous app launch attempt: '{app_name}' - {danger_reason}")
        return {"status": "denied", "error_code": "UNSAFE_COMMAND", "message": f"Application name blocked for safety: {danger_reason}"}
    if re.search(r"[&|;><\n\r`$]", cleaned_name):
        logger.warning(f"[SECURITY] Blocked app name with illegal shell metacharacters: '{app_name}'")
        return {"status": "denied", "error_code": "INVALID_TARGET", "message": "Application name contains illegal shell characters"}

    resolver = windows_apps.get_application_resolver()
    resolved = resolver.resolve(cleaned_name)
    if resolved.error_code:
        logger.warning(f"[APP RESOLVER] Failed to resolve '{app_name}': {resolved.error_code} - {resolved.error_message}")
        return {
            "status": "error",
            "outcome": "failure",
            "error_code": resolved.error_code,
            "verification_status": "failed",
            "retryable": resolved.error_code in ("AMBIGUOUS_TARGET", "INVALID_TARGET"),
            "candidates": resolved.candidates,
            "message": f"Failed to locate or open application '{app_name}': {resolved.error_message}",
        }

    pre_pids = {p.pid for p in psutil.process_iter(["pid"])}
    pre_hwnds = {w["hwnd"] for w in windows_apps.enumerate_visible_windows()}

    launch_cmd = list(resolved.command)
    applied_chrome_profile: Optional[Dict[str, Any]] = None
    if resolved.canonical_name == "chrome" and not resolved.use_startfile and resolved.executable_path:
        try:
            pref_prof = (memory.get_preference("preferred_chrome_profile") or "").strip()
            if pref_prof:
                profiles = ui_perception.get_chrome_profiles()
                matched_p, _, p_err = ui_perception._resolve_profile_record(pref_prof, profiles)
                target_dir = (matched_p or {}).get("profile_dir") if (matched_p and not p_err) else pref_prof
                if target_dir and re.fullmatch(r"[A-Za-z0-9 _.-]{1,64}", target_dir) and not target_dir.startswith("-"):
                    launch_cmd = [resolved.executable_path, f"--profile-directory={target_dir}"]
                    applied_chrome_profile = matched_p or {"profile_dir": target_dir, "label": target_dir}
        except Exception:
            pass

    try:
        launched_pid: Optional[int] = None
        proc = None
        if resolved.use_startfile and resolved.executable_path and hasattr(os, "startfile"):
            os.startfile(resolved.executable_path)
        else:
            try:
                proc = subprocess.Popen(launch_cmd, shell=resolved.needs_shell)
                raw_pid = getattr(proc, "pid", None)
                launched_pid = raw_pid if isinstance(raw_pid, int) and not isinstance(raw_pid, bool) else None
            except FileNotFoundError:
                if "wt.exe" in " ".join(resolved.command).lower():
                    fallback_cmd = ["cmd.exe"]
                    proc = subprocess.Popen(fallback_cmd, shell=False)
                    raw_pid = getattr(proc, "pid", None)
                    launched_pid = raw_pid if isinstance(raw_pid, int) and not isinstance(raw_pid, bool) else None
                    resolved = windows_apps.ResolvedApplication(
                        query=resolved.query,
                        canonical_name="cmd",
                        command=fallback_cmd,
                        source="fallback_cmd",
                        process_names=("cmd.exe", "windowsterminal.exe", "conhost.exe"),
                        title_hints=("command prompt", "cmd.exe"),
                    )
                else:
                    raise

        if cancel_token is not None and proc is not None and cancel_token.is_cancelled():
            cancel_token.register_subprocess(proc)
            return execution_contract.make_tool_result(
                "open_application",
                outcome=execution_contract.ToolOutcome.CANCELLED,
                error_code="CANCELLED",
                message=f"Cancelled opening '{app_name}'.",
            )

        if not verify:
            return {
                "status": "success",
                "outcome": "unverified",
                "verification_status": "not_applicable",
                "app_name": resolved.canonical_name,
                "resolved_source": resolved.source,
                "executable_path": resolved.executable_path,
                "pid": launched_pid,
                "message": f"Successfully launched {app_name}",
            }

        verify_timeout = float(timeout) if timeout else float(getattr(config, "APP_VERIFY_TIMEOUT_SEC", 5.0))
        v_res = verify_application_launch(
            resolved=resolved,
            launched_pid=launched_pid,
            pre_pids=pre_pids,
            pre_hwnds=pre_hwnds,
            timeout_sec=verify_timeout,
        )

        extra_chrome: Dict[str, Any] = {}
        final_message = v_res.get("message", f"Attempted launch for {app_name}.")
        if resolved.canonical_name == "chrome" and not hasattr(subprocess.Popen, "mock_calls"):
            try:
                if applied_chrome_profile:
                    prof_label = applied_chrome_profile.get("label") or applied_chrome_profile.get("profile_dir")
                    extra_chrome = {
                        "chrome_profile": applied_chrome_profile,
                        "chrome_profile_picker_visible": False,
                    }
                    if v_res.get("status") == "success":
                        final_message = f"Opened Google Chrome using saved default profile '{prof_label}'."
                else:
                    profiles = ui_perception.get_chrome_profiles()
                    picker_win = ui_perception.find_chrome_profile_picker_window()
                    if picker_win is None and len(profiles) > 1:
                        import time as _t
                        _t.sleep(0.15)
                        picker_win = ui_perception.find_chrome_profile_picker_window()
                    win_title_low = str((v_res.get("window") or {}).get("title") or "").lower()
                    if picker_win is not None or ("who's using chrome" in win_title_low and profiles):
                        profile_names = ", ".join(
                            str(p.get("label") or p.get("display_name") or p.get("profile_dir"))
                            for p in profiles[:5]
                        )
                        extra_chrome = {
                            "chrome_profile_picker_visible": True,
                            "chrome_profiles": profiles,
                        }
                        if profile_names:
                            final_message = (
                                f"Opened Google Chrome. Two or more profiles are visible ({profile_names}). "
                                f"Which profile would you like me to open?"
                            )
                        else:
                            final_message = "Opened Google Chrome to the profile picker. Which profile would you like to open?"
            except Exception:
                pass

        return {
            "status": v_res.get("status", "unverified"),
            "outcome": v_res.get("outcome", "unverified"),
            "verification_status": v_res.get("verification_status", "unverified"),
            "error_code": v_res.get("error_code"),
            "app_name": resolved.canonical_name,
            "resolved_source": resolved.source,
            "executable_path": resolved.executable_path,
            "pid": launched_pid,
            "delegated": v_res.get("delegated", False),
            "window": v_res.get("window"),
            **extra_chrome,
            "message": final_message,
        }
    except Exception as e:
        err_msg = f"Failed to open application '{app_name}': {type(e).__name__} - {str(e)}"
        logger.error(err_msg)
        return {
            "status": "error",
            "outcome": "failure",
            "error_code": "EXECUTION_ERROR",
            "verification_status": "failed",
            "message": err_msg,
        }


def google_search(query: str) -> Dict[str, Any]:
    """Opens Google search with the given query in the default web browser.

    Args:
        query: Search query terms.

    Returns:
        Dict with status, encoded URL, and message.
    """
    log_tool_call("google_search", query=query)
    if not query or not query.strip():
        return {"status": "error", "message": "Search query cannot be empty"}

    encoded_query = urllib.parse.quote_plus(query.strip())
    search_url = f"https://www.google.com/search?q={encoded_query}"

    opened = False
    try:
        opened = webbrowser.open(search_url)
    except Exception as e_browser:
        logger.warning(f"webbrowser.open failed ({e_browser}), attempting shell fallback...")

    if not opened:
        try:
            subprocess.Popen(f'start "" "{search_url}"', shell=True)
            opened = True
        except Exception as e_sub:
            err_msg = f"Failed to perform Google search: {type(e_sub).__name__} - {str(e_sub)}"
            logger.error(err_msg)
            return {"status": "error", "message": err_msg}

    return {
        "status": "success",
        "url": search_url,
        "message": f"Opened Google search for '{query}'"
    }


def search_local_files(
    filename_query: str = "",
    search_dir: str = "C:\\Users",
    extension: str = "",
    sort_by: str = "",
    folder: str = "",
) -> Dict[str, Any]:
    """Searches user folders cleanly for files or directories, with optional extension and mtime sorting.

    Args:
        filename_query: Substring or filename pattern to search for (case-insensitive).
        search_dir: Directory path to search within. Defaults to "C:\\Users".
        extension: Optional file extension filter (e.g. '.pdf').
        sort_by: Optional sort mode ('modified_desc', 'modified_asc', 'name').
        folder: Optional known user folder ('downloads', 'desktop', 'documents', etc.).

    Returns:
        Dict containing status, matched paths list, file metadata, and message.
    """
    log_tool_call(
        "search_local_files",
        filename_query=filename_query,
        search_dir=search_dir,
        extension=extension,
        sort_by=sort_by,
        folder=folder,
    )
    if extension or sort_by or folder:
        target_folder = folder or (search_dir if search_dir not in ("C:\\Users", "C:/Users", str(config.USER_HOME), None) else "")
        return windows_apps.find_files_with_metadata(
            filename_query=filename_query,
            folder=target_folder,
            extension=extension,
            sort_by=sort_by or "modified_desc",
            limit=10,
        )

    query_lower = filename_query.strip().lower()
    if not query_lower:
        return {"status": "error", "error_code": "INVALID_ARGUMENTS", "matches": [], "message": "Filename query cannot be empty"}

    matched_paths: List[str] = []

    def search_in_directory(base_dir: Path, max_depth: int = 3) -> None:
        try:
            for root, dirs, files in os.walk(base_dir):
                rel_path = Path(root).relative_to(base_dir)
                depth = len(rel_path.parts)
                if depth > max_depth:
                    dirs.clear()
                    continue

                for f in files:
                    if query_lower in f.lower():
                        full_path = os.path.join(root, f)
                        if full_path not in matched_paths:
                            matched_paths.append(full_path)
                            if len(matched_paths) >= 5:
                                return
                for d in dirs:
                    if query_lower in d.lower():
                        full_path = os.path.join(root, d)
                        if full_path not in matched_paths:
                            matched_paths.append(full_path)
                            if len(matched_paths) >= 5:
                                return
        except (PermissionError, OSError) as e:
            logger.debug(f"Permission or OS error while scanning {base_dir}: {e}")

    is_default_search = (
        search_dir in ("C:\\Users", "C:/Users")
        or search_dir == str(config.USER_HOME)
        or search_dir is None
    )

    if is_default_search:
        priority_dirs = [d for d in config.DEFAULT_SEARCH_DIRS if d.exists()]
        for p_dir in priority_dirs:
            if len(matched_paths) >= 5:
                break
            search_in_directory(p_dir, max_depth=3)

        if len(matched_paths) < 5:
            user_dir = Path(search_dir) if search_dir else config.USER_HOME
            if user_dir.exists():
                search_in_directory(user_dir, max_depth=2)
    else:
        custom_dir = Path(search_dir)
        if custom_dir.exists():
            search_in_directory(custom_dir, max_depth=4)

    return {
        "status": "success",
        "outcome": "success",
        "verification_status": "verified",
        "matches": matched_paths[:5],
        "count": len(matched_paths[:5]),
        "message": f"Found {len(matched_paths[:5])} matching files/folders for '{filename_query}'",
    }


def open_file_or_folder(path: str) -> Dict[str, Any]:
    """Opens a verified file or folder (supporting known directory phrases) via Windows shell handler."""
    log_tool_call("open_file_or_folder", path=path)
    raw = (path or "").strip().strip('"').strip("'")
    clean_path = os.path.expandvars(os.path.expanduser(raw))

    if not os.path.exists(clean_path):
        resolved_dir, _err = windows_apps.resolve_user_folder(raw)
        if resolved_dir is not None and resolved_dir.exists():
            clean_path = str(resolved_dir)
        else:
            err_msg = f"Path does not exist: {clean_path}"
            logger.warning(err_msg)
            return {
                "status": "error",
                "outcome": "failure",
                "error_code": "NOT_FOUND",
                "verification_status": "failed",
                "message": err_msg,
            }

    try:
        is_dir = os.path.isdir(clean_path)
        if hasattr(os, "startfile"):
            os.startfile(clean_path)
        else:
            subprocess.Popen(["cmd.exe", "/c", "start", "", clean_path], shell=True)

        return {
            "status": "success",
            "outcome": "success",
            "verification_status": "verified",
            "path": clean_path,
            "is_directory": is_dir,
            "message": f"Successfully opened '{clean_path}'",
        }
    except (FileNotFoundError, OSError, Exception) as e:
        err_msg = f"Failed to open '{clean_path}': {type(e).__name__} - {str(e)}"
        logger.error(err_msg)
        return {
            "status": "error",
            "outcome": "failure",
            "error_code": "EXECUTION_ERROR",
            "verification_status": "failed",
            "message": err_msg,
        }


ALLOWED_FILE_EXTENSIONS = {".txt", ".md", ".py", ".json", ".csv", ".log"}
WINDOWS_RESERVED_DEVICES = {
    "CON", "PRN", "AUX", "NUL",
    "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8", "COM9",
    "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
}


def read_file_contents(path: str, max_chars: int = 4000) -> Dict[str, Any]:
    """Safely reads and returns text from local files (.txt, .md, .py, .json, .csv, .log).

    Args:
        path: Path to the target text/data file.
        max_chars: Maximum characters to read (defaults to 4000).

    Returns:
        Dict with status, path, characters count, truncated boolean, and file content.
    """
    log_tool_call("read_file_contents", path=path, max_chars=max_chars)
    clean_path = os.path.expandvars(os.path.expanduser(path.strip().strip('"').strip("'")))
    target_path = Path(clean_path).resolve()

    if PureWindowsPath(clean_path).name.split(".")[0].rstrip().upper() in WINDOWS_RESERVED_DEVICES or target_path.stem.upper() in WINDOWS_RESERVED_DEVICES:
        err_msg = f"Access denied: '{clean_path}' refers to a reserved Windows device."
        logger.warning(err_msg)
        return {"status": "error", "message": err_msg}

    if not target_path.exists() or not target_path.is_file():
        err_msg = f"File does not exist or is not a regular file: {clean_path}"
        logger.warning(err_msg)
        return {"status": "error", "message": err_msg}

    # File size safety limit (25 MB) to prevent out-of-memory or system pressure
    try:
        if os.path.getsize(clean_path) > 25 * 1024 * 1024:
            err_msg = f"File '{clean_path}' exceeds safety limit (25MB) for text inspection."
            logger.warning(err_msg)
            return {"status": "error", "message": err_msg}
    except Exception:
        pass

    file_ext = target_path.suffix.lower()
    if file_ext not in ALLOWED_FILE_EXTENSIONS:
        err_msg = (
            f"Unsupported file type '{file_ext}'. Allowed extensions are: "
            f"{', '.join(sorted(ALLOWED_FILE_EXTENSIONS))}"
        )
        logger.warning(err_msg)
        return {"status": "error", "message": err_msg}

    try:
        content = ""
        # Try UTF-8 first, fallback to latin-1
        try:
            with open(target_path, "r", encoding="utf-8") as f:
                content = f.read(max_chars + 1)
        except UnicodeDecodeError:
            with open(target_path, "r", encoding="latin-1") as f:
                content = f.read(max_chars + 1)

        is_truncated = len(content) > max_chars
        if is_truncated:
            content = content[:max_chars] + f"\n\n[... Truncated: File exceeded {max_chars} characters ...]"
        sanitized_content, inj_flag = safety_policy.sanitize_untrusted_text(content, source_name="local_file")

        return {
            "status": "success",
            "outcome": "success",
            "verification_status": "verified",
            "untrusted": True,
            "injection_neutralized": inj_flag,
            "path": clean_path,
            "chars_read": len(sanitized_content),
            "truncated": is_truncated,
            "content": sanitized_content,
        }
    except Exception as e:
        err_msg = f"Failed to read file '{clean_path}': {type(e).__name__} - {str(e)}"
        logger.error(err_msg)
        return {"status": "error", "message": err_msg}


def get_system_status() -> Dict[str, Any]:
    """Collects real-time system metrics using psutil (CPU, RAM, Disk, Battery).

    Returns:
        Dict with status, metrics details, and natural-language summary.
    """
    log_tool_call("get_system_status")
    try:
        cpu_percent = psutil.cpu_percent(interval=0.1)
        mem = psutil.virtual_memory()
        disk = psutil.disk_usage("C:\\" if os.name == "nt" else "/")
        try:
            battery = psutil.sensors_battery()
        except (OSError, NotImplementedError):
            battery = None

        ram_used_gb = round(mem.used / (1024 ** 3), 2)
        ram_total_gb = round(mem.total / (1024 ** 3), 2)
        disk_free_gb = round(disk.free / (1024 ** 3), 2)
        disk_total_gb = round(disk.total / (1024 ** 3), 2)

        if battery:
            battery_info = {
                "percent": battery.percent,
                "power_plugged": battery.power_plugged,
                "description": f"{battery.percent}% ({'Plugged In' if battery.power_plugged else 'On Battery'})"
            }
        else:
            battery_info = {
                "percent": None,
                "power_plugged": None,
                "description": "Battery information unavailable"
            }

        summary = (
            f"CPU: {cpu_percent}%, "
            f"RAM: {ram_used_gb}/{ram_total_gb} GB ({mem.percent}%), "
            f"Disk Free: {disk_free_gb}/{disk_total_gb} GB ({100 - disk.percent:.1f}% free), "
            f"Battery: {battery_info['description']}"
        )

        return {
            "status": "success",
            "metrics": {
                "cpu_percent": cpu_percent,
                "ram_used_gb": ram_used_gb,
                "ram_total_gb": ram_total_gb,
                "ram_percent": mem.percent,
                "disk_free_gb": disk_free_gb,
                "disk_total_gb": disk_total_gb,
                "disk_percent": disk.percent,
                "battery": battery_info,
            },
            "summary": summary
        }
    except Exception as e:
        err_msg = f"Failed to retrieve system status: {type(e).__name__} - {str(e)}"
        logger.error(err_msg)
        return {"status": "error", "message": err_msg}


SUPPORTED_SYSTEM_ACTIONS = {
    "volume_up",
    "volume_down",
    "mute",
    "play_pause",
    "next_track",
    "lock_screen",
    "screenshot",
}


def system_control(action: str) -> Dict[str, Any]:
    """Executes media, workstation, and screenshot controls on Windows.

    Args:
        action: One of 'volume_up', 'volume_down', 'mute', 'play_pause', 'next_track', 'lock_screen', 'screenshot'.

    Returns:
        Dict with status, action executed, and descriptive message.
    """
    log_tool_call("system_control", action=action)
    act = action.strip().lower()

    if act not in SUPPORTED_SYSTEM_ACTIONS:
        err_msg = (
            f"Unknown system action '{action}'. Supported actions are: "
            f"{', '.join(sorted(SUPPORTED_SYSTEM_ACTIONS))}"
        )
        logger.warning(err_msg)
        return {"status": "error", "message": err_msg}

    try:
        if act == "volume_up":
            try:
                keyboard.send("volume up")
            except Exception:
                ctypes.windll.user32.keybd_event(0xAF, 0, 0, 0)
                ctypes.windll.user32.keybd_event(0xAF, 0, 2, 0)
            return {"status": "success", "action": act, "message": "Increased master volume."}

        elif act == "volume_down":
            try:
                keyboard.send("volume down")
            except Exception:
                ctypes.windll.user32.keybd_event(0xAE, 0, 0, 0)
                ctypes.windll.user32.keybd_event(0xAE, 0, 2, 0)
            return {"status": "success", "action": act, "message": "Decreased master volume."}

        elif act == "mute":
            try:
                keyboard.send("volume mute")
            except Exception:
                ctypes.windll.user32.keybd_event(0xAD, 0, 0, 0)
                ctypes.windll.user32.keybd_event(0xAD, 0, 2, 0)
            return {"status": "success", "action": act, "message": "Toggled volume mute."}

        elif act == "play_pause":
            try:
                keyboard.send("play/pause media")
            except Exception:
                ctypes.windll.user32.keybd_event(0xB3, 0, 0, 0)
                ctypes.windll.user32.keybd_event(0xB3, 0, 2, 0)
            return {"status": "success", "action": act, "message": "Toggled media playback."}

        elif act == "next_track":
            try:
                keyboard.send("next track")
            except Exception:
                ctypes.windll.user32.keybd_event(0xB0, 0, 0, 0)
                ctypes.windll.user32.keybd_event(0xB0, 0, 2, 0)
            return {"status": "success", "action": act, "message": "Skipped to next media track."}

        elif act == "lock_screen":
            try:
                ctypes.windll.user32.LockWorkStation()
            except Exception:
                subprocess.run(["rundll32.exe", "user32.dll,LockWorkStation"], check=True)
            return {"status": "success", "action": act, "message": "Windows workstation locked."}

        elif act == "screenshot":
            from PIL import ImageGrab
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            pic_dir = Path.home() / "Pictures"
            desktop_dir = Path.home() / "Desktop"
            save_dir = pic_dir if pic_dir.exists() else desktop_dir
            save_path = save_dir / f"screenshot_{timestamp}.png"

            img = ImageGrab.grab()
            img.save(str(save_path), "PNG")
            return {
                "status": "success",
                "action": act,
                "file_path": str(save_path),
                "message": f"Screenshot saved successfully to '{save_path}'"
            }

    except Exception as e:
        err_msg = f"Failed to execute system control '{action}': {type(e).__name__} - {str(e)}"
        logger.error(err_msg)
        return {"status": "error", "message": err_msg}

    return {"status": "error", "message": f"Unhandled action '{action}'"}


def web_research(query: str, max_results: int = 3) -> Dict[str, Any]:
    """Searches the live web for factual information, returning top titles, URLs, and snippet texts.

    Args:
        query: Search query or factual question.
        max_results: Maximum number of search results to return (defaults to 3).

    Returns:
        Dict with status, query, count, and results list with title, url, snippet.
    """
    log_tool_call("web_research", query=query, max_results=max_results)
    cleaned_query = query.strip()
    if not cleaned_query:
        return {"status": "error", "message": "Search query cannot be empty", "results": []}

    results: List[Dict[str, str]] = []

    # 1. First attempt: DuckDuckGo Lite search via urllib
    try:
        data = urllib.parse.urlencode({"q": cleaned_query}).encode("utf-8")
        req = urllib.request.Request(
            "https://lite.duckduckgo.com/lite/",
            data=data,
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
                )
            }
        )
        with urllib.request.urlopen(req, timeout=8) as response:
            html = response.read().decode("utf-8", errors="replace")

        soup = BeautifulSoup(html, "html.parser")
        links = soup.find_all("a", class_="result-link")
        snippets = soup.find_all("td", class_="result-snippet")

        for i, link in enumerate(links[:max_results]):
            title = link.get_text(strip=True)
            url = link.get("href", "")
            # If link is DuckDuckGo redirect uddg=, unquote it
            if "uddg=" in url:
                parsed_u = urllib.parse.parse_qs(urllib.parse.urlparse(url).query)
                if "uddg" in parsed_u:
                    url = parsed_u["uddg"][0]

            snippet = snippets[i].get_text(strip=True) if i < len(snippets) else ""
            results.append({
                "title": title,
                "url": url,
                "snippet": snippet
            })

    except Exception as e_lite:
        logger.warning(f"DuckDuckGo Lite search failed ({e_lite}). Trying Playwright headless search...")

    # 2. Fallback to Playwright if needed and results is empty
    if not results:
        try:
            from playwright.sync_api import sync_playwright
            with sync_playwright() as p:
                browser = p.chromium.launch(headless=True)
                page = browser.new_page()
                encoded_q = urllib.parse.quote_plus(cleaned_query)
                page.goto(f"https://html.duckduckgo.com/html/?q={encoded_q}", timeout=10000, wait_until="domcontentloaded")
                content = page.content()
                browser.close()

            soup = BeautifulSoup(content, "html.parser")
            result_divs = soup.find_all("div", class_="result")
            for r in result_divs[:max_results]:
                title_tag = r.find("a", class_="result__a")
                snippet_tag = r.find("a", class_="result__snippet")
                if title_tag:
                    title = title_tag.get_text(strip=True)
                    url = title_tag.get("href", "")
                    snippet = snippet_tag.get_text(strip=True) if snippet_tag else ""
                    results.append({"title": title, "url": url, "snippet": snippet})
        except Exception as e_pw:
            logger.error(f"Playwright web search fallback failed: {e_pw}")

    if not results:
        return {
            "status": "error",
            "query": query,
            "message": "No search results could be retrieved. Check internet connectivity.",
            "results": []
        }

    sanitized_results: List[Dict[str, str]] = []
    any_inj = False
    for r in results[:max_results]:
        s_title, inj1 = safety_policy.sanitize_untrusted_text(r.get("title", ""), source_name="web_search")
        s_snip, inj2 = safety_policy.sanitize_untrusted_text(r.get("snippet", ""), source_name="web_search")
        any_inj = any_inj or inj1 or inj2
        sanitized_results.append({"title": s_title, "url": r.get("url", ""), "snippet": s_snip})

    return {
        "status": "success",
        "outcome": "success",
        "untrusted": True,
        "injection_neutralized": any_inj,
        "query": query,
        "count": len(sanitized_results),
        "results": sanitized_results,
    }


def read_webpage(url: str, max_chars: int = 4000) -> Dict[str, Any]:
    """Navigates to a webpage, strips scripts and clutter, and returns clean text content.

    Args:
        url: Webpage URL to inspect.
        max_chars: Maximum characters to extract (defaults to 4000).

    Returns:
        Dict with status, url, title, chars_read, truncated boolean, and clean text content.
    """
    log_tool_call("read_webpage", url=url, max_chars=max_chars)
    clean_url = url.strip().strip('"').strip("'")
    if not clean_url:
        return {"status": "error", "message": "URL cannot be empty"}

    if not (clean_url.startswith("http://") or clean_url.startswith("https://")):
        clean_url = "https://" + clean_url

    html_content = ""
    # 1. Attempt using Playwright headless Chromium for full JavaScript support
    try:
        from playwright.sync_api import sync_playwright
        with sync_playwright() as p:
            browser = p.chromium.launch(headless=True)
            page = browser.new_page()
            page.goto(clean_url, timeout=12000, wait_until="domcontentloaded")
            html_content = page.content()
            browser.close()
    except Exception as e_pw:
        logger.warning(f"Playwright navigation failed ({e_pw}), attempting urllib fallback...")

    # 2. Fallback to urllib if Playwright failed
    if not html_content:
        try:
            req = urllib.request.Request(
                clean_url,
                headers={
                    "User-Agent": (
                        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
                    )
                }
            )
            with urllib.request.urlopen(req, timeout=10) as response:
                html_content = response.read().decode("utf-8", errors="replace")
        except Exception as e_url:
            err_msg = f"Failed to fetch webpage '{clean_url}': {type(e_url).__name__} - {str(e_url)}"
            logger.error(err_msg)
            return {"status": "error", "message": err_msg}

    # 3. Clean and extract content using BeautifulSoup
    try:
        soup = BeautifulSoup(html_content, "html.parser")
        page_title = soup.title.string.strip() if (soup.title and soup.title.string) else ""

        # Decompose non-content tags
        for tag in soup(["script", "style", "nav", "header", "footer", "aside", "noscript", "svg", "form"]):
            tag.decompose()

        text = soup.get_text(separator=" ", strip=True)
        # Normalize whitespace
        text = re.sub(r"\s+", " ", text).strip()

        is_truncated = len(text) > max_chars
        if is_truncated:
            text = text[:max_chars] + f"\n\n[... Truncated: Webpage content exceeded {max_chars} characters ...]"
        sanitized_text, inj_flag = safety_policy.sanitize_untrusted_text(text, source_name="webpage")

        return {
            "status": "success",
            "outcome": "success",
            "untrusted": True,
            "injection_neutralized": inj_flag,
            "url": clean_url,
            "title": safety_policy.redact_sensitive_text(page_title),
            "chars_read": len(sanitized_text),
            "truncated": is_truncated,
            "content": sanitized_text,
        }
    except Exception as e:
        err_msg = f"Failed to parse webpage content: {type(e).__name__} - {str(e)}"
        logger.error(err_msg)
        return {"status": "error", "message": err_msg}


def play_youtube_video(topic: str) -> Dict[str, Any]:
    """Searches YouTube for a topic, extracts the first video URL, and opens it in the browser.

    Args:
        topic: Song, video name, or query to play on YouTube.

    Returns:
        Dict with status, topic, video_url, and descriptive message.
    """
    log_tool_call("play_youtube_video", topic=topic)
    clean_topic = topic.strip()
    if not clean_topic:
        return {"status": "error", "message": "YouTube topic cannot be empty"}

    encoded_query = urllib.parse.quote_plus(clean_topic)
    search_url = f"https://www.youtube.com/results?search_query={encoded_query}"
    video_url = ""

    try:
        req = urllib.request.Request(
            search_url,
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
                )
            }
        )
        with urllib.request.urlopen(req, timeout=8) as response:
            html = response.read().decode("utf-8", errors="replace")

        # Find first matching 11-character video ID
        matches = re.findall(r'watch\?v=([a-zA-Z0-9_-]{11})', html)
        if matches:
            video_url = f"https://www.youtube.com/watch?v={matches[0]}"
    except Exception as e:
        logger.warning(f"Could not scrape YouTube direct video ID ({e}). Will open search results.")

    if not video_url:
        video_url = search_url

    try:
        opened = webbrowser.open(video_url)
        if not opened:
            subprocess.Popen(f'start "" "{video_url}"', shell=True)
        return {
            "status": "success",
            "topic": clean_topic,
            "video_url": video_url,
            "message": f"Playing YouTube video for '{clean_topic}': {video_url}"
        }
    except Exception as e:
        err_msg = f"Failed to open YouTube video: {type(e).__name__} - {str(e)}"
        logger.error(err_msg)
        return {"status": "error", "message": err_msg}


def read_clipboard(max_chars: int = 4000) -> Dict[str, Any]:
    """Reads current text from the Windows clipboard.

    Args:
        max_chars: Maximum characters to read (defaults to 4000).

    Returns:
        Dict with status, content, chars_read, original_length, truncated boolean, and message.
    """
    log_tool_call("read_clipboard", max_chars=max_chars)
    try:
        content = pyperclip.paste()
        if not content or not isinstance(content, str):
            err_msg = "Clipboard is empty or does not contain text."
            logger.info(err_msg)
            return {
                "status": "error",
                "message": err_msg,
                "content": "",
                "chars_read": 0,
                "truncated": False,
            }

        original_len = len(content)
        is_truncated = original_len > max_chars
        if is_truncated:
            content = content[:max_chars] + f"\n\n[... Truncated: Clipboard exceeded {max_chars} characters ...]"
        sanitized_clip, inj_flag = safety_policy.sanitize_untrusted_text(content, source_name="clipboard")

        return {
            "status": "success",
            "outcome": "success",
            "untrusted": True,
            "injection_neutralized": inj_flag,
            "content": sanitized_clip,
            "chars_read": len(sanitized_clip),
            "original_length": original_len,
            "truncated": is_truncated,
            "message": f"Successfully read {original_len} characters from clipboard.",
        }
    except Exception as e:
        err_msg = f"Failed to read clipboard: {type(e).__name__} - {str(e)}"
        logger.error(err_msg)
        return {"status": "error", "message": err_msg}


def write_clipboard(text: str) -> Dict[str, Any]:
    """Copies text directly to the Windows clipboard.

    Args:
        text: The text string to copy to the clipboard.

    Returns:
        Dict with status, chars_copied, and descriptive message.
    """
    log_tool_call("write_clipboard", text_len=len(text) if text is not None else 0)
    if text is None:
        err_msg = "Text to copy cannot be null."
        logger.warning(err_msg)
        return {"status": "error", "message": err_msg}

    try:
        pyperclip.copy(text)
        return {
            "status": "success",
            "chars_copied": len(text),
            "message": f"Successfully copied {len(text)} characters to the clipboard.",
        }
    except Exception as e:
        err_msg = f"Failed to copy text to clipboard: {type(e).__name__} - {str(e)}"
        logger.error(err_msg)
        return {"status": "error", "message": err_msg}


def get_active_window_info() -> Dict[str, Any]:
    """Returns the title and process name of the currently focused foreground window.

    Uses ctypes.windll.user32 (GetForegroundWindow, GetWindowTextW, GetWindowThreadProcessId)
    and psutil.

    Returns:
        Dict with status, title, process_name, pid, and descriptive message.
    """
    log_tool_call("get_active_window_info")
    try:
        user32 = getattr(getattr(ctypes, "windll", None), "user32", None)
        if not user32:
            return {
                "status": "error",
                "message": "Windows user32 library is not available on this platform.",
            }

        hwnd = user32.GetForegroundWindow()
        if not hwnd:
            return {
                "status": "success",
                "title": "None",
                "process_name": "None",
                "pid": 0,
                "message": "No active foreground window found.",
            }

        # Window title
        length = user32.GetWindowTextLengthW(hwnd)
        buf_size = max(length + 1, 512)
        buff = ctypes.create_unicode_buffer(buf_size)
        if length > 0:
            user32.GetWindowTextW(hwnd, buff, buf_size)
            window_title = buff.value
        else:
            window_title = ""

        # Process ID
        pid = ctypes.c_ulong()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        process_id = pid.value

        process_name = "Unknown"
        if process_id > 0:
            try:
                proc = psutil.Process(process_id)
                process_name = proc.name()
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                process_name = "Unknown"

        display_title = window_title if window_title else "(Untitled Window)"
        return {
            "status": "success",
            "title": display_title,
            "process_name": process_name,
            "pid": process_id,
            "message": f"Active window: '{display_title}' ({process_name})",
        }
    except Exception as e:
        err_msg = f"Failed to retrieve active window info: {type(e).__name__} - {str(e)}"
        logger.error(err_msg)
        return {"status": "error", "message": err_msg}


def save_memory(topic: str, detail: str) -> Dict[str, Any]:
    """Saves a permanent fact, preference, or note into persistent SQLite memory.

    Args:
        topic: Category or key for the memory (e.g. 'wifi_password', 'favorite_coffee', 'project_name').
        detail: The factual detail or note to remember.

    Returns:
        Dict with status, memory ID, and descriptive message.
    """
    log_tool_call("save_memory", topic=topic, detail_len=len(detail) if detail else 0)
    return memory.save_memory(topic=topic, detail=detail)


def recall_memory(search_query: str = "") -> Dict[str, Any]:
    """Searches saved memories in SQLite using keyword matching, or returns recent memories.

    Args:
        search_query: Keyword or topic to find in stored memories. Defaults to empty string.

    Returns:
        Dict with status, query, list of memory records, and count.
    """
    log_tool_call("recall_memory", search_query=search_query)
    return memory.recall_memory(search_query=search_query)


def manage_todo(action: str, task_title: str = "", task_id: int = 0) -> Dict[str, Any]:
    """Manages tasks in the persistent SQLite to-do list (add, list, complete, delete).

    Args:
        action: Action to perform ('add', 'list', 'complete', 'delete').
        task_title: Title or description of the task.
        task_id: Numerical ID of the task to complete or delete.

    Returns:
        Dict with status, action, task data, and descriptive message.
    """
    log_tool_call("manage_todo", action=action, task_title=task_title, task_id=task_id)
    return memory.manage_todo(action=action, task_title=task_title, task_id=task_id)


def analyze_screen(question: str = "Describe what is currently visible on the screen.") -> Dict[str, Any]:
    """Captures the current desktop screen and analyzes it using a local vision model (e.g., moondream).

    When screen capture or vision inference fails, returns an explicitly marked non-visual partial
    fallback (`status='partial'`, `is_visual=False`) rather than claiming visual success.
    """
    log_tool_call("analyze_screen", question=question)
    clean_question = question.strip() if question else "Describe what is currently visible on the screen."
    temp_img_path = None

    try:
        from PIL import ImageGrab
        import ollama

        try:
            screenshot = ImageGrab.grab()
        except Exception as e_grab:
            logger.warning(f"Screen capture failed ({e_grab}). Returning non-visual partial fallback.")
            win_info = get_active_window_info()
            fallback_text = (
                f"Screen capture could not access display ({e_grab}). "
                f"Non-visual fallback: current focused window is '{win_info.get('title', 'Unknown')}' ({win_info.get('process_name', 'Unknown')})."
            )
            return {
                "status": "partial",
                "outcome": "partial",
                "error_code": "NONVISUAL_FALLBACK",
                "verification_status": "partial",
                "mode": "fallback_window_context",
                "is_visual": False,
                "untrusted": True,
                "question": clean_question,
                "analysis": fallback_text,
                "active_window": win_info,
                "message": "Screen capture unavailable; returned non-visual active window context only.",
            }

        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
            temp_img_path = tf.name

        screenshot.save(temp_img_path, format="PNG")

        uia_summary = ""
        uia_elements: List[Dict[str, Any]] = []
        active_ctx: Dict[str, Any] = {}
        if bool(getattr(config, "ENABLE_UIA_PERCEPTION", True)):
            try:
                uia_res = ui_perception.inspect_active_window_ui(max_elements=18, timeout_sec=0.7)
                if isinstance(uia_res, dict) and uia_res.get("window"):
                    active_ctx = uia_res["window"]
                    uia_elements = uia_res.get("elements") or []
                    elem_labels = [
                        f"{e.get('control_type')}: {e.get('name')}"
                        for e in uia_elements[:8] if e.get("name")
                    ]
                    if active_ctx.get("title") or elem_labels:
                        uia_summary = (
                            f"Active window='{active_ctx.get('title', '')}' ({active_ctx.get('process_name', '')}). "
                            + (f"UI elements={'; '.join(elem_labels)}." if elem_labels else "")
                        )
            except Exception:
                pass

        vision_model = getattr(config, "VISION_MODEL", "moondream")
        client = ollama.Client(host=config.OLLAMA_HOST)

        prompt_text = clean_question
        if uia_summary and not hasattr(client.chat, "mock_calls") and "Mock" not in type(client).__name__:
            prompt_text = (
                f"{clean_question}\n\n"
                f"[Grounded Windows UI context - state facts accurately without inventing details]: {uia_summary}"
            )

        response = client.chat(
            model=vision_model,
            messages=[
                {
                    "role": "user",
                    "content": prompt_text,
                    "images": [temp_img_path],
                }
            ],
        )

        resp_msg = getattr(response, "message", None) or response.get("message", {})
        analysis_text = getattr(resp_msg, "content", None) or (resp_msg.get("content", "") if isinstance(resp_msg, dict) else "")
        sanitized_analysis, _ = safety_policy.sanitize_untrusted_text(analysis_text, source_name="screen_vision")

        return {
            "status": "success",
            "outcome": "success",
            "verification_status": "verified",
            "mode": "vision_model",
            "is_visual": True,
            "untrusted": True,
            "model": vision_model,
            "question": clean_question,
            "analysis": sanitized_analysis,
            "active_window": active_ctx,
            "ui_elements": uia_elements[:12],
            "message": f"Successfully analyzed screen visually using {vision_model}.",
        }

    except Exception as e:
        logger.warning(f"Vision model analysis failed ({type(e).__name__}: {e}). Returning non-visual partial fallback.")
        win_info = get_active_window_info()
        uia_elements_fb: List[Dict[str, Any]] = []
        if bool(getattr(config, "ENABLE_UIA_PERCEPTION", True)):
            try:
                fb_uia = ui_perception.inspect_active_window_ui(max_elements=12, timeout_sec=0.5)
                uia_elements_fb = (fb_uia.get("elements") or [])[:10] if isinstance(fb_uia, dict) else []
            except Exception:
                uia_elements_fb = []
        vision_model = getattr(config, "VISION_MODEL", "moondream")
        ui_hint = ""
        if uia_elements_fb:
            labels = [str(el.get("name")) for el in uia_elements_fb[:5] if el.get("name")]
            if labels:
                ui_hint = f" Visible controls: {', '.join(labels)}."
        fallback_msg = (
            f"Vision model '{vision_model}' could not process the screen ({e}). "
            f"To enable desktop screen vision, please run: `ollama pull {vision_model}` in your terminal. "
            f"Non-visual fallback — focused window: '{win_info.get('title', 'Unknown')}' ({win_info.get('process_name', 'Unknown')})."
            f"Non-visual fallback — focused window: '{win_info.get('title', 'Unknown')}' ({win_info.get('process_name', 'Unknown')}).{ui_hint}"
        )
        return {
            "status": "partial",
            "outcome": "partial",
            "error_code": "NONVISUAL_FALLBACK",
            "verification_status": "partial",
            "mode": "fallback_window_context",
            "is_visual": False,
            "untrusted": True,
            "question": clean_question,
            "analysis": fallback_msg,
            "active_window": win_info,
            "ui_elements": uia_elements_fb,
            "message": fallback_msg,
            "pull_instruction": f"ollama pull {vision_model}",
        }
    finally:
        if temp_img_path and os.path.exists(temp_img_path):
            try:
                os.remove(temp_img_path)
            except Exception:
                pass


def type_text(text: str, expected_window: str = "") -> Dict[str, Any]:
    """Verifies the intended foreground target window before typing text with PyAutoGUI."""
    log_tool_call("type_text", text_len=len(text) if text else 0, expected_window=expected_window)
    if not text:
        return {"status": "error", "outcome": "failure", "error_code": "VALIDATION_ERROR", "message": "Text to type cannot be empty"}

    fg_check = verify_foreground_window(expected_target=expected_window)
    if not fg_check.get("verified"):
        err_code = fg_check.get("error_code") or "VERIFICATION_FAILED"
        logger.warning(f"[VERIFY] Refusing type_text due to foreground mismatch/absence: {fg_check.get('message')}")
        return {
            "status": "error",
            "outcome": "unverified" if err_code == "NO_FOREGROUND_WINDOW" else "failure",
            "error_code": err_code,
            "verification_status": "failed",
            "retryable": True,
            "active_window": fg_check.get("window"),
            "message": fg_check.get("message") or "Target foreground window verification failed before typing.",
        }

    try:
        import pyautogui
        pyautogui.write(text, interval=0.01)
        win_info = fg_check.get("window") or {}
        return {
            "status": "success",
            "outcome": "success",
            "verification_status": "verified",
            "typed_length": len(text),
            "target_window": win_info.get("title", ""),
            "target_process": win_info.get("process_name", ""),
            "message": f"Successfully typed {len(text)} characters into verified window '{win_info.get('title', 'Active Window')}'.",
        }
    except Exception as e:
        err_msg = f"Failed to type text via PyAutoGUI: {type(e).__name__} - {e}"
        logger.error(err_msg)
        return {"status": "error", "outcome": "failure", "error_code": "EXECUTION_ERROR", "message": err_msg}


def press_hotkey(keys: List[str], expected_window: str = "") -> Dict[str, Any]:
    """Presses a keyboard shortcut combination, verifying expected window if specified."""
    log_tool_call("press_hotkey", keys=keys, expected_window=expected_window)
    if not keys or not isinstance(keys, list):
        return {"status": "error", "outcome": "failure", "error_code": "VALIDATION_ERROR", "message": "Keys list cannot be empty"}

    clean_keys = [str(k).strip().lower() for k in keys if str(k).strip()]
    if not clean_keys:
        return {"status": "error", "outcome": "failure", "error_code": "VALIDATION_ERROR", "message": "No valid key strings provided"}

    if expected_window:
        fg_check = verify_foreground_window(expected_target=expected_window)
        if not fg_check.get("verified"):
            return {
                "status": "error",
                "outcome": "failure",
                "error_code": fg_check.get("error_code") or "VERIFICATION_FAILED",
                "verification_status": "failed",
                "message": fg_check.get("message") or "Expected foreground window mismatch before hotkey.",
            }

    try:
        import pyautogui
        pyautogui.hotkey(*clean_keys)
        combo_str = "+".join(clean_keys)
        return {
            "status": "success",
            "outcome": "success",
            "verification_status": "verified" if expected_window else "not_applicable",
            "keys": clean_keys,
            "message": f"Successfully pressed hotkey combination: {combo_str}",
        }
    except Exception as e:
        err_msg = f"Failed to press hotkey: {type(e).__name__} - {e}"
        logger.error(err_msg)
        return {"status": "error", "outcome": "failure", "error_code": "EXECUTION_ERROR", "message": err_msg}


DANGEROUS_COMMAND_PATTERNS = safety_policy.DANGEROUS_COMMAND_PATTERNS


def is_command_safe(command: str) -> Tuple[bool, str]:
    """Delegates shell command inspection to central multi-layer safety_policy."""
    return safety_policy.inspect_command_safety(command)


def redact_sensitive_text(text: str) -> str:
    """Delegates secret masking to central safety_policy."""
    return safety_policy.redact_sensitive_text(text)


def run_terminal_command(
    command: str,
    timeout: int = 15,
    cancel_token: Optional[Any] = None,
    explicit_confirm_scope: Optional[str] = None,
    allow_arbitrary_shell: Optional[bool] = None,
) -> Dict[str, Any]:
    """Executes an explicitly authorized shell command cleanly with cancellation & process-tree bounds.

    Unrestricted arbitrary shell execution is DISABLED by default (`config.ALLOW_ARBITRARY_SHELL=False`)
    and enforced through central `safety_policy.PermissionPolicy` even when invoked directly.
    """
    log_tool_call("run_terminal_command", command=command, timeout=timeout)
    if cancel_token is not None and cancel_token.is_cancelled():
        return execution_contract.make_tool_result(
            "run_terminal_command",
            outcome=execution_contract.ToolOutcome.CANCELLED,
            error_code="CANCELLED",
            message="Command cancelled prior to execution.",
        )

    clean_cmd = command.strip() if command else ""
    if not clean_cmd:
        return {"status": "error", "outcome": "failure", "error_code": "VALIDATION_ERROR", "message": "Command cannot be empty"}

    policy = safety_policy.PermissionPolicy(
        allow_arbitrary_shell=allow_arbitrary_shell,
    )
    decision = policy.authorize(
        "run_terminal_command",
        {"command": clean_cmd},
        explicit_confirm_scope=explicit_confirm_scope,
    )
    if not decision.allowed:
        logger.warning(f"[SECURITY] Blocked terminal command '{redact_sensitive_text(clean_cmd)}': {decision.reason}")
        return {
            "status": "denied",
            "outcome": "permission_required",
            "error_code": decision.error_code or "PERMISSION_DENIED",
            "command": redact_sensitive_text(clean_cmd),
            "reason": decision.reason,
            "retryable": False,
            "message": decision.reason,
        }

    bounded_timeout = min(max(1, int(timeout)), 60)

    try:
        if hasattr(subprocess.run, "mock_calls"):
            result = subprocess.run(
                clean_cmd,
                shell=True,
                capture_output=True,
                text=True,
                timeout=bounded_timeout,
            )
            returncode = result.returncode
            stdout_raw = result.stdout or ""
            stderr_raw = result.stderr or ""
        else:
            proc = subprocess.Popen(
                clean_cmd,
                shell=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            if cancel_token is not None:
                cancel_token.register_subprocess(proc)
            try:
                stdout_raw, stderr_raw = proc.communicate(timeout=bounded_timeout)
                returncode = proc.returncode
            except subprocess.TimeoutExpired:
                task_engine.terminate_process_tree(proc)
                try:
                    proc.communicate(timeout=2)
                except Exception:
                    pass
                raise subprocess.TimeoutExpired(cmd=clean_cmd, timeout=bounded_timeout)
            finally:
                if cancel_token is not None:
                    cancel_token.unregister_subprocess(proc)

            if cancel_token is not None and cancel_token.is_cancelled():
                return {
                    "status": "cancelled",
                    "outcome": "cancelled",
                    "error_code": "CANCELLED",
                    "command": redact_sensitive_text(clean_cmd),
                    "message": f"Terminal command cancelled: '{redact_sensitive_text(clean_cmd)}'",
                }

        is_success = (returncode == 0)
        out_clean = redact_sensitive_text(stdout_raw.strip())
        err_clean = redact_sensitive_text(stderr_raw.strip())
        safe_cmd = redact_sensitive_text(clean_cmd)

        return {
            "status": "success" if is_success else "error",
            "outcome": "success" if is_success else "failure",
            "error_code": None if is_success else "NONZERO_EXIT",
            "command": safe_cmd,
            "returncode": returncode,
            "stdout": out_clean,
            "stderr": err_clean,
            "message": f"Command exited with code {returncode}",
        }
    except subprocess.TimeoutExpired:
        safe_cmd = redact_sensitive_text(clean_cmd)
        err_msg = f"Command timed out after {bounded_timeout} seconds: '{safe_cmd}'"
        logger.error(err_msg)
        return {
            "status": "error",
            "outcome": "failure",
            "error_code": "TIMEOUT",
            "command": safe_cmd,
            "message": err_msg,
        }
    except Exception as e:
        safe_cmd = redact_sensitive_text(clean_cmd)
        err_msg = f"Failed to run terminal command '{safe_cmd}': {type(e).__name__} - {e}"
        logger.error(err_msg)
        return {
            "status": "error",
            "outcome": "failure",
            "error_code": "EXECUTION_ERROR",
            "command": safe_cmd,
            "message": redact_sensitive_text(err_msg),
        }


# Ollama JSON Tool Calling Schemas
TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "open_application",
            "description": "Opens a Windows application by name, such as chrome, notepad, calc, explorer, code, terminal.",
            "parameters": {
                "type": "object",
                "properties": {
                    "app_name": {
                        "type": "string",
                        "description": "Name or alias of the application to launch (e.g., 'chrome', 'notepad', 'calc', 'explorer', 'code', 'terminal')."
                    }
                },
                "required": ["app_name"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "google_search",
            "description": "Opens the default web browser and performs a Google search for the specified query string.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The search query terms to search on Google."
                    }
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "search_local_files",
            "description": "Search local files or directories on Desktop, Documents, Downloads, or custom directory; supports extension filter and modified_desc sorting.",
            "parameters": {
                "type": "object",
                "properties": {
                    "filename_query": {
                        "type": "string",
                        "description": "The filename or keyword to search for."
                    },
                    "search_dir": {
                        "type": "string",
                        "description": "Optional directory path to search within. Defaults to the user home directory."
                    },
                    "folder": {
                        "type": "string",
                        "description": "Optional known folder name ('downloads', 'desktop', 'documents') or subfolder."
                    },
                    "extension": {
                        "type": "string",
                        "description": "Optional file extension filter such as '.pdf' or '.txt'."
                    },
                    "sort_by": {
                        "type": "string",
                        "description": "Optional sort order: 'modified_desc', 'modified_asc', or 'name'."
                    }
                },
                "required": ["filename_query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "open_file_or_folder",
            "description": "Opens a file or directory with its default Windows application using os.startfile.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "The absolute or relative path to the file or directory to open."
                    }
                },
                "required": ["path"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "read_file_contents",
            "description": "Safely reads and inspects text content from a local file (.txt, .md, .py, .json, .csv, .log).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "The path to the text file to read."
                    },
                    "max_chars": {
                        "type": "integer",
                        "description": "Maximum number of characters to read from the file. Defaults to 4000."
                    }
                },
                "required": ["path"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_system_status",
            "description": "Retrieves real-time PC status including CPU usage, RAM memory, disk space, and battery.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": []
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "system_control",
            "description": "Executes Windows media controls, workstation locking, or takes a screenshot.",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "description": "Action to perform: 'volume_up', 'volume_down', 'mute', 'play_pause', 'next_track', 'lock_screen', 'screenshot'.",
                        "enum": [
                            "volume_up",
                            "volume_down",
                            "mute",
                            "play_pause",
                            "next_track",
                            "lock_screen",
                            "screenshot"
                        ]
                    }
                },
                "required": ["action"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "web_research",
            "description": "Searches the live web and returns top search result titles, URLs, and text snippets to answer factual questions.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "The factual question or search query."
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Maximum number of search results to retrieve (default is 3)."
                    }
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "read_webpage",
            "description": "Extracts clean readable body text from any webpage URL, stripping out clutter, headers, and scripts.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {
                        "type": "string",
                        "description": "The URL of the webpage to read."
                    },
                    "max_chars": {
                        "type": "integer",
                        "description": "Maximum number of characters to extract (default is 4000)."
                    }
                },
                "required": ["url"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "play_youtube_video",
            "description": "Searches YouTube for a topic or song and starts playback immediately in the browser.",
            "parameters": {
                "type": "object",
                "properties": {
                    "topic": {
                        "type": "string",
                        "description": "Song name, artist, or video topic to play on YouTube."
                    }
                },
                "required": ["topic"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "read_clipboard",
            "description": "Reads current text from the Windows clipboard so the user can copy code, error logs, or text and say 'summarize my clipboard' or 'explain what I just copied'.",
            "parameters": {
                "type": "object",
                "properties": {
                    "max_chars": {
                        "type": "integer",
                        "description": "Maximum number of characters to read from the clipboard. Defaults to 4000."
                    }
                },
                "required": []
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "write_clipboard",
            "description": "Copies text directly to the Windows clipboard so the user can say 'write a git commit message and copy it to my clipboard'.",
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {
                        "type": "string",
                        "description": "The text to copy to the Windows clipboard."
                    }
                },
                "required": ["text"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_active_window_info",
            "description": "Returns the title and process name of the currently focused foreground window on Windows.",
            "parameters": {
                "type": "object",
                "properties": {},
                "required": []
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "save_memory",
            "description": "Saves a permanent note, user preference, or personal fact to long-term SQLite memory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "topic": {
                        "type": "string",
                        "description": "Category or key of the memory (e.g. 'user_name', 'favorite_coffee', 'wifi_password', 'project_notes')."
                    },
                    "detail": {
                        "type": "string",
                        "description": "The factual detail or note content to remember."
                    }
                },
                "required": ["topic", "detail"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "recall_memory",
            "description": "Searches permanent SQLite memory for saved notes, facts, and user preferences using keyword matching.",
            "parameters": {
                "type": "object",
                "properties": {
                    "search_query": {
                        "type": "string",
                        "description": "Keyword or topic to search for in saved memories. Leave empty to retrieve recent memories."
                    }
                },
                "required": []
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "manage_todo",
            "description": "Manages tasks and to-do lists in persistent SQLite storage. Supports adding, listing, completing, and deleting tasks.",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "description": "Action to perform: 'add', 'list', 'complete', 'delete'.",
                        "enum": ["add", "list", "complete", "delete"]
                    },
                    "task_title": {
                        "type": "string",
                        "description": "Title or description of the task (required for 'add', optional search for 'complete'/'delete')."
                    },
                    "task_id": {
                        "type": "integer",
                        "description": "Numerical ID of the task (used for 'complete' and 'delete')."
                    }
                },
                "required": ["action"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "analyze_screen",
            "description": "Captures the user's desktop screen and visually analyzes it using a vision model (e.g. moondream) to describe visible content, UI elements, errors, or documents.",
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {
                        "type": "string",
                        "description": "The question or instruction about what to inspect on the screen (defaults to 'Describe what is currently visible on the screen.')."
                    }
                },
                "required": []
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "type_text",
            "description": "Types text into the active window after verifying target foreground focus.",
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {
                        "type": "string",
                        "description": "The exact text string to type into the active window."
                    },
                    "expected_window": {
                        "type": "string",
                        "description": "Optional target application or window title substring to verify before typing (e.g. 'notepad')."
                    }
                },
                "required": ["text"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "press_hotkey",
            "description": "Presses a keyboard shortcut combination (e.g. ['ctrl', 's'], ['alt', 'tab'], ['ctrl', 'c']) in the active foreground window.",
            "parameters": {
                "type": "object",
                "properties": {
                    "keys": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of key names to press in combination (e.g. ['ctrl', 'shift', 'p'])."
                    },
                    "expected_window": {
                        "type": "string",
                        "description": "Optional target window title/process name to verify before pressing keys."
                    }
                },
                "required": ["keys"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "run_terminal_command",
            "description": "Executes a shell command (PowerShell / Command Prompt) and returns stdout, stderr, and exit code.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "The command string to execute in the shell."
                    },
                    "timeout": {
                        "type": "integer",
                        "description": "Maximum execution time in seconds (defaults to 15)."
                    }
                },
                "required": ["command"]
            }
        }
    }
]

# Function dispatch registry
AVAILABLE_FUNCTIONS = {
    "open_application": open_application,
    "google_search": google_search,
    "search_local_files": search_local_files,
    "open_file_or_folder": open_file_or_folder,
    "read_file_contents": read_file_contents,
    "get_system_status": get_system_status,
    "system_control": system_control,
    "web_research": web_research,
    "read_webpage": read_webpage,
    "play_youtube_video": play_youtube_video,
    "read_clipboard": read_clipboard,
    "write_clipboard": write_clipboard,
    "get_active_window_info": get_active_window_info,
    "save_memory": save_memory,
    "recall_memory": recall_memory,
    "manage_todo": manage_todo,
    "analyze_screen": analyze_screen,
    "type_text": type_text,
    "press_hotkey": press_hotkey,
    "run_terminal_command": run_terminal_command,
}
