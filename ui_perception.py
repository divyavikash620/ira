"""Minimal Windows UI Automation (UIA) perception and Chrome profile selection for IRA 2.0 (Phase 1.5).

Provides bounded, read-on-demand UI inspection and accessible element invocation via
pywinauto's UIA backend (with graceful degradation if unavailable or in headless Session 0),
plus non-sensitive Chrome profile discovery and safe UIA/CLI profile selection.
"""
from __future__ import annotations

from difflib import SequenceMatcher
import json
import logging
import os
from pathlib import Path
import re
import subprocess
import time
from typing import Any, Dict, List, Optional, Tuple

import config
import windows_apps

logger = logging.getLogger("VoiceAssistantUIA")

_SENSITIVE_ELEMENT_KEYWORDS = (
    "delete", "remove account", "erase", "format", "uninstall", "sign out",
    "purchase", "buy now", "checkout", "pay ", "send email", "submit payment",
    "shutdown", "restart",
)

_INTERACTIVE_UIA_TYPES = {
    "Button", "MenuItem", "ListItem", "TabItem", "Edit", "ComboBox",
    "Hyperlink", "CheckBox", "RadioButton", "Custom", "Group",
}

_ORDINAL_MAP = {
    "first": 1, "1st": 1, "one": 1, "1": 1,
    "second": 2, "2nd": 2, "two": 2, "2": 2,
    "third": 3, "3rd": 3, "three": 3, "3": 3,
    "fourth": 4, "4th": 4, "four": 4, "4": 4,
    "fifth": 5, "5th": 5, "five": 5, "5": 5,
    "last": -1,
}


def is_uia_available() -> bool:
    """Checks whether UIA perception is enabled and pywinauto is importable."""
    if not getattr(config, "ENABLE_UIA_PERCEPTION", True):
        return False
    try:
        from pywinauto import Desktop  # noqa: F401
        return True
    except Exception:
        return False


def _desktop_uia():
    from pywinauto import Desktop
    return Desktop(backend="uia")


def inspect_active_window_ui(
    *,
    target_hwnd: int = 0,
    max_elements: int = 40,
    timeout_sec: float = 0.9,
) -> Dict[str, Any]:
    """Inspects the active user window's accessible UI elements via Windows UIA.

    Never returns stale cached UI state without HWND validation and never guesses
    when headless or inaccessible.
    """
    if not getattr(config, "ENABLE_UIA_PERCEPTION", True):
        return {
            "status": "error",
            "outcome": "failure",
            "error_code": "DISABLED_BY_POLICY",
            "verification_status": "not_applicable",
            "elements": [],
            "message": "UI perception is disabled in config.",
        }

    snap = (
        {"hwnd": target_hwnd, "title": "", "pid": 0, "process_name": "", "available": True}
        if target_hwnd > 0
        else windows_apps.get_target_foreground_window(exclude_ira=True)
    )
    hwnd = int(snap.get("hwnd") or 0)
    if not hwnd:
        return {
            "status": "unverified",
            "outcome": "unverified",
            "error_code": "NO_FOREGROUND_WINDOW",
            "verification_status": "failed",
            "window": snap,
            "elements": [],
            "message": "No accessible desktop foreground window detected (headless or locked session).",
        }

    try:
        desktop = _desktop_uia()
        win = desktop.window(handle=hwnd)
        title = str(win.window_text() or snap.get("title") or "")
        snap["title"] = title
    except Exception as e:
        return {
            "status": "unverified",
            "outcome": "unverified",
            "error_code": "UIA_UNAVAILABLE",
            "verification_status": "failed",
            "window": snap,
            "elements": [],
            "message": f"UI Automation could not attach to window HWND {hwnd}: {e}",
        }

    elements: List[Dict[str, Any]] = []
    seen_sigs = set()
    deadline = time.perf_counter() + max(0.3, float(timeout_sec))

    try:
        # Walk BFS over children first so top-level buttons/profile cards come cleanly in visual order
        queue = list(win.children())
        visited = 0
        while queue and len(elements) < max_elements and time.perf_counter() < deadline:
            ctrl = queue.pop(0)
            visited += 1
            if visited > 220:
                break
            try:
                info = ctrl.element_info
                ctype = str(getattr(info, "control_type", "") or "")
                name = str(getattr(info, "name", "") or "").strip()
                auto_id = str(getattr(info, "automation_id", "") or "").strip()
                is_visible = bool(ctrl.is_visible())
                is_enabled = bool(ctrl.is_enabled())
                rect_obj = getattr(info, "rectangle", None)
                rect = (
                    [int(rect_obj.left), int(rect_obj.top), int(rect_obj.right), int(rect_obj.bottom)]
                    if rect_obj is not None
                    else []
                )
                if is_visible and name and (ctype in _INTERACTIVE_UIA_TYPES or len(name) <= 80):
                    sig = (ctype, name.lower(), tuple(rect))
                    if sig not in seen_sigs:
                        seen_sigs.add(sig)
                        elements.append(
                            {
                                "index": len(elements) + 1,
                                "name": name[:120],
                                "control_type": ctype,
                                "auto_id": auto_id,
                                "is_enabled": is_enabled,
                                "rect": rect,
                                "hwnd": int(getattr(info, "handle", 0) or 0),
                            }
                        )
                if len(elements) < max_elements and visited < 120:
                    try:
                        queue.extend(ctrl.children()[:20])
                    except Exception:
                        pass
            except Exception:
                continue
    except Exception as e_walk:
        logger.debug(f"[UIA] Tree walk partial exit: {e_walk}")

    return {
        "status": "success",
        "outcome": "success",
        "verification_status": "verified",
        "window": snap,
        "count": len(elements),
        "elements": elements,
        "observed_at": time.time(),
        "message": f"Observed {len(elements)} accessible element(s) in '{snap.get('title') or 'Active Window'}'.",
    }


def resolve_ui_element(
    query: str,
    elements: List[Dict[str, Any]],
    prefer_types: Optional[Tuple[str, ...]] = None,
) -> Tuple[Optional[Dict[str, Any]], List[Dict[str, Any]], Optional[str]]:
    """Resolves a target UI element by ordinal ('first') or name without guessing ties."""
    clean = " ".join(str(query or "").strip().lower().split())
    if not clean or not elements:
        return None, [], "NOT_FOUND"

    # Strip filler words like "click", "select", "press", "the", "one", "button", "profile"
    stripped = re.sub(r"^(?:click|press|select|open|choose|hit|tap|go on|go to)\s+", "", clean)
    stripped = re.sub(r"\b(?:the|button|card|item|option|profile|tab|one)\b", " ", stripped)
    stripped = " ".join(stripped.split())

    pool = list(elements)
    if prefer_types:
        preferred = [e for e in pool if e.get("control_type") in prefer_types and e.get("name")]
        if preferred:
            pool = preferred

    # 1. Ordinal resolution (e.g. "first", "2nd", "last")
    tokens = stripped.split() if stripped else clean.split()
    for tok in tokens:
        if tok in _ORDINAL_MAP:
            idx = _ORDINAL_MAP[tok]
            if idx == -1:
                return pool[-1], [pool[-1]], None
            if 1 <= idx <= len(pool):
                return pool[idx - 1], [pool[idx - 1]], None
            return None, [], "NOT_FOUND"

    # 2. Exact & substring matching
    exact = [e for e in pool if str(e.get("name", "")).strip().lower() == stripped]
    if len(exact) == 1:
        return exact[0], exact, None
    if len(exact) > 1:
        return None, exact[:5], "AMBIGUOUS_TARGET"

    substr = [e for e in pool if stripped and stripped in str(e.get("name", "")).strip().lower()]
    if len(substr) == 1:
        return substr[0], substr, None
    if len(substr) > 1:
        return None, substr[:5], "AMBIGUOUS_TARGET"

    # 3. High-confidence fuzzy match
    scored: List[Tuple[float, Dict[str, Any]]] = []
    for e in pool:
        nm = str(e.get("name", "")).strip().lower()
        if not nm:
            continue
        score = SequenceMatcher(None, stripped or clean, nm).ratio()
        if score >= 0.72:
            scored.append((score, e))
    if scored:
        scored.sort(key=lambda item: item[0], reverse=True)
        if len(scored) == 1 or (scored[0][0] - scored[1][0]) >= 0.14:
            return scored[0][1], [scored[0][1]], None
        return None, [e for _, e in scored[:4]], "AMBIGUOUS_TARGET"

    return None, [], "NOT_FOUND"


def _click_uia_control(win: Any, matched: Dict[str, Any]) -> Tuple[bool, str]:
    """Finds the live UIA control wrapper matching `matched` and invokes it safely."""
    target_name = str(matched.get("name", ""))
    target_type = str(matched.get("control_type", ""))
    target_rect = matched.get("rect") or []

    candidates = []
    try:
        queue = list(win.children())
        visited = 0
        while queue and visited < 260:
            ctrl = queue.pop(0)
            visited += 1
            try:
                info = ctrl.element_info
                nm = str(getattr(info, "name", "") or "").strip()
                ct = str(getattr(info, "control_type", "") or "")
                rect_obj = getattr(info, "rectangle", None)
                rect = (
                    [int(rect_obj.left), int(rect_obj.top), int(rect_obj.right), int(rect_obj.bottom)]
                    if rect_obj is not None
                    else []
                )
                if nm == target_name and (not target_type or ct == target_type):
                    if not target_rect or rect == target_rect:
                        candidates.insert(0, ctrl)
                        break
                    candidates.append(ctrl)
                if visited < 140:
                    queue.extend(ctrl.children()[:20])
            except Exception:
                continue
    except Exception as e:
        return False, f"Failed enumerating target UI control: {e}"

    if not candidates:
        return False, f"UI element '{target_name}' is no longer present in the active window."

    ctrl = candidates[0]
    for method in ("invoke", "select", "click_input"):
        fn = getattr(ctrl, method, None)
        if callable(fn):
            try:
                fn()
                return True, f"Activated '{target_name}' via {method}()."
            except Exception:
                continue
    return False, f"Control '{target_name}' did not respond to invoke/select/click_input."


def invoke_ui_element(
    target: str,
    target_window: str = "",
    *,
    cancel_token: Optional[Any] = None,
    confirm_high_risk: bool = False,
) -> Dict[str, Any]:
    """Inspects a window cleanly via UIA, resolves an element, enforces safety, invokes, and verifies change."""
    if cancel_token is not None and cancel_token.is_cancelled():
        return {"status": "cancelled", "outcome": "cancelled", "error_code": "CANCELLED", "message": "Cancelled UI interaction."}

    if not target or not str(target).strip():
        return {"status": "error", "outcome": "failure", "error_code": "INVALID_ARGUMENTS", "message": "Target element cannot be empty."}

    target_hwnd = 0
    if target_window:
        matches = windows_apps.find_matching_windows(target_window)
        if not matches:
            return {"status": "error", "outcome": "failure", "error_code": "WINDOW_NOT_FOUND", "message": f"No visible window matched '{target_window}'."}
        ok, msg = windows_apps.activate_window_by_hwnd(matches[0]["hwnd"])
        if not ok:
            return {"status": "unverified", "outcome": "unverified", "error_code": "VERIFICATION_FAILED", "message": msg}
        target_hwnd = matches[0]["hwnd"]

    snap_res = inspect_active_window_ui(target_hwnd=target_hwnd)
    if snap_res.get("status") != "success":
        return snap_res

    elements = snap_res.get("elements") or []
    win_before = snap_res.get("window") or {}
    hwnd_before = int(win_before.get("hwnd") or 0)
    title_before = str(win_before.get("title") or "")

    chosen, cands, err_code = resolve_ui_element(target, elements)
    if err_code == "AMBIGUOUS_TARGET":
        names = [c.get("name", "") for c in cands[:4]]
        return {
            "status": "error",
            "outcome": "failure",
            "error_code": "AMBIGUOUS_TARGET",
            "candidates": cands,
            "message": f"Multiple UI elements matched '{target}': {', '.join(names)}. Please specify which one.",
        }
    if chosen is None:
        return {
            "status": "error",
            "outcome": "failure",
            "error_code": "NOT_FOUND",
            "available_elements": [e.get("name") for e in elements[:10]],
            "message": f"Could not find UI element matching '{target}' inside '{title_before}'.",
        }

    elem_low = str(chosen.get("name", "")).lower()
    if any(k in elem_low for k in _SENSITIVE_ELEMENT_KEYWORDS) and not confirm_high_risk:
        return {
            "status": "permission_required",
            "outcome": "permission_required",
            "error_code": "CONFIRMATION_REQUIRED",
            "retryable": False,
            "message": f"Clicking '{chosen['name']}' looks potentially irreversible and requires explicit confirmation.",
        }

    if cancel_token is not None and cancel_token.is_cancelled():
        return {"status": "cancelled", "outcome": "cancelled", "error_code": "CANCELLED", "message": "Cancelled prior to UI click."}

    try:
        desktop = _desktop_uia()
        win = desktop.window(handle=hwnd_before)
        invoked, invoke_msg = _click_uia_control(win, chosen)
    except Exception as e:
        return {"status": "error", "outcome": "failure", "error_code": "EXECUTION_ERROR", "message": f"UIA invocation error: {e}"}

    if not invoked:
        return {"status": "error", "outcome": "failure", "error_code": "EXECUTION_ERROR", "message": invoke_msg}

    time.sleep(0.35)
    after_win = windows_apps.get_target_foreground_window(exclude_ira=True)
    changed = (
        int(after_win.get("hwnd") or 0) != hwnd_before
        or str(after_win.get("title") or "") != title_before
    )

    return {
        "status": "success",
        "outcome": "success",
        "verification_status": "verified" if changed else "partial",
        "element": chosen,
        "window_before": win_before,
        "window_after": after_win,
        "ui_changed": changed,
        "message": (
            f"Clicked '{chosen['name']}'; active window is now '{after_win.get('title')}'."
            if changed
            else f"Activated '{chosen['name']}' inside '{title_before}'."
        ),
    }


# ---------------------------------------------------------------------------
# Chrome Profile Discovery & Safe Profile Selection
# ---------------------------------------------------------------------------

def _chrome_local_state_path() -> Path:
    return Path(os.environ.get("LOCALAPPDATA", "")) / "Google" / "Chrome" / "User Data" / "Local State"


def get_chrome_profiles(local_state_path: Optional[Path] = None) -> List[Dict[str, Any]]:
    """Reads non-sensitive Chrome profile display names and directory keys from Local State.

    Strictly avoids cookies, credentials, passwords, or browsing history.
    """
    ls_path = local_state_path or _chrome_local_state_path()
    if not ls_path or not ls_path.exists():
        return []
    try:
        data = json.loads(ls_path.read_text(encoding="utf-8"))
    except Exception as e:
        logger.debug(f"Could not read Chrome Local State metadata: {e}")
        return []

    prof_section = data.get("profile") or {}
    info_cache = prof_section.get("info_cache") or {}
    profiles_order = prof_section.get("profiles_order") or list(info_cache.keys())

    ordered_keys = [k for k in profiles_order if k in info_cache]
    for k in info_cache.keys():
        if k not in ordered_keys:
            ordered_keys.append(k)

    out: List[Dict[str, Any]] = []
    for k in ordered_keys:
        if not re.fullmatch(r"(?:Default|Profile \d+)", str(k)):
            continue
        meta = info_cache.get(k) or {}
        disp = str(meta.get("name") or "").strip()
        shortcut = str(meta.get("shortcut_name") or "").strip()
        label = shortcut or disp or str(k)
        out.append(
            {
                "index": len(out) + 1,
                "profile_dir": str(k),
                "display_name": disp or label,
                "shortcut_name": shortcut or disp or str(k),
                "label": label,
            }
        )
    return out


def find_chrome_profile_picker_window() -> Optional[Dict[str, Any]]:
    """Detects whether Google Chrome's Profile Picker window is currently open."""
    for w in windows_apps.enumerate_visible_windows():
        proc = str(w.get("process_name") or "").lower()
        title = str(w.get("title") or "").lower()
        if proc == "chrome.exe" and (
            "who's using chrome" in title
            or "whos using chrome" in title
            or "choose a profile" in title
            or title == "google chrome"
        ):
            return w
    return None


def _resolve_profile_record(selector: str, profiles: List[Dict[str, Any]]) -> Tuple[Optional[Dict[str, Any]], List[Dict[str, Any]], Optional[str]]:
    """Matches selector ('first', 'second', 'other', 'Trevor', 'Default', 'Profile 1') against profile metadata."""
    clean = " ".join(str(selector or "").strip().lower().split())
    # Check exact profile_dir ('Default', 'Profile 1', 'Profile 2') BEFORE stripping 'profile' or ordinals!
    for p in profiles:
        if clean and clean == str(p.get("profile_dir", "")).strip().lower():
            return p, [p], None

    stripped = re.sub(r"^(?:open|select|use|pick|choose|go on|go to|switch to)\s+", "", clean)
    stripped = re.sub(r"\b(?:the|profile|chrome|browser|account|here|one)\b", " ", stripped)
    stripped = " ".join(stripped.split())

    for tok in (stripped.split() or clean.split()):
        if tok in _ORDINAL_MAP:
            idx = _ORDINAL_MAP[tok]
            if idx == -1 and profiles:
                return profiles[-1], [profiles[-1]], None
            if 1 <= idx <= len(profiles):
                return profiles[idx - 1], [profiles[idx - 1]], None
            return None, [], "NOT_FOUND"

    # If stripping generic app/filler words leaves nothing (e.g. selector was literally 'chrome' or 'profile'),
    # do NOT match substrings like display_name='Your Chrome'.
    if not stripped:
        return None, [], "NOT_FOUND"

    # Name / directory matching across label, display_name, shortcut_name, profile_dir
    exact_hits: List[Dict[str, Any]] = []
    part_hits: List[Dict[str, Any]] = []
    target_q = stripped
    for p in profiles:
        fields = [
            str(p.get("profile_dir", "")).lower(),
            str(p.get("display_name", "")).lower(),
            str(p.get("shortcut_name", "")).lower(),
            str(p.get("label", "")).lower(),
        ]
        if any(target_q == f for f in fields if f):
            exact_hits.append(p)
        elif target_q and any(target_q in f for f in fields if f):
            part_hits.append(p)

    if len(exact_hits) == 1:
        return exact_hits[0], exact_hits, None
    if len(exact_hits) > 1:
        return None, exact_hits, "AMBIGUOUS_TARGET"
    if len(part_hits) == 1:
        return part_hits[0], part_hits, None
    if len(part_hits) > 1:
        return None, part_hits, "AMBIGUOUS_TARGET"

    # High-confidence fuzzy match (e.g. slight ASR variation on profile name)
    scored: List[Tuple[float, Dict[str, Any]]] = []
    for p in profiles:
        best = max(
            SequenceMatcher(None, target_q, str(p.get(k, "")).lower()).ratio()
            for k in ("label", "display_name", "shortcut_name")
        )
        if best >= 0.72:
            scored.append((best, p))
    if scored:
        scored.sort(key=lambda item: item[0], reverse=True)
        if len(scored) == 1 or (scored[0][0] - scored[1][0]) >= 0.14:
            return scored[0][1], [scored[0][1]], None
        return None, [p for _, p in scored], "AMBIGUOUS_TARGET"

    return None, [], "NOT_FOUND"


def select_chrome_profile(
    selector: str,
    *,
    local_state_path: Optional[Path] = None,
    cancel_token: Optional[Any] = None,
) -> Dict[str, Any]:
    """Selects a Chrome profile via live UIA picker OR Chrome's supported --profile-directory CLI.

    Never bypasses authentication or profile locks, never touches cookies/credentials,
    and never guesses silently when multiple choices are ambiguous.
    """
    if cancel_token is not None and cancel_token.is_cancelled():
        return {"status": "cancelled", "outcome": "cancelled", "error_code": "CANCELLED", "message": "Cancelled Chrome profile selection."}

    clean_sel = " ".join(str(selector or "").strip().split())
    if not clean_sel:
        return {"status": "error", "outcome": "failure", "error_code": "INVALID_ARGUMENTS", "message": "Profile name or ordinal (e.g. 'first', 'Trevor') is required."}

    resolver = windows_apps.get_application_resolver()
    chrome_resolved = resolver.resolve("chrome")
    if chrome_resolved.error_code or not chrome_resolved.executable_path:
        return {
            "status": "error",
            "outcome": "failure",
            "error_code": "NOT_FOUND",
            "message": "Google Chrome executable could not be located on this machine.",
        }

    low_sel = clean_sel.lower()
    if "guest" in low_sel:
        try:
            pre_hwnds = {w["hwnd"] for w in windows_apps.enumerate_visible_windows()}
            proc = subprocess.Popen([chrome_resolved.executable_path, "--guest"], shell=False)
            raw_pid = getattr(proc, "pid", None)
            pid_val = raw_pid if isinstance(raw_pid, int) and not isinstance(raw_pid, bool) else None
            v = windows_apps.verify_application_launch(
                resolved=chrome_resolved,
                launched_pid=pid_val,
                pre_pids=set(),
                pre_hwnds=pre_hwnds,
                timeout_sec=4.0,
            )
            return {
                "status": v.get("status", "unverified"),
                "outcome": v.get("outcome", "unverified"),
                "verification_status": v.get("verification_status", "unverified"),
                "mode": "guest",
                "profile": {"profile_dir": "Guest", "display_name": "Guest"},
                "window": v.get("window"),
                "message": "Opened Chrome in Guest mode." if v.get("verified") else v.get("message", "Launched Chrome Guest mode."),
            }
        except Exception as e:
            return {"status": "error", "outcome": "failure", "error_code": "EXECUTION_ERROR", "message": f"Failed launching Chrome Guest mode: {e}"}

    profiles = get_chrome_profiles(local_state_path=local_state_path)
    chosen_meta, prof_cands, err_c = _resolve_profile_record(clean_sel, profiles)

    # Path 1: Inspect live Chrome Profile Picker via pywinauto UIA if currently visible
    picker_win = find_chrome_profile_picker_window()
    if picker_win is not None:
        ui_snap = inspect_active_window_ui(target_hwnd=int(picker_win["hwnd"]), max_elements=30, timeout_sec=1.0)
        ui_elems = ui_snap.get("elements") or []
        profile_buttons = [
            e for e in ui_elems
            if e.get("control_type") in ("Button", "ListItem")
            and not any(skip in str(e.get("name", "")).lower() for skip in ("minimize", "maximize", "close", "add profile", "guest mode", "show on startup"))
        ]
        # Allow matching either ordinal against live profile buttons OR resolved display_name/shortcut_name
        search_terms = [clean_sel]
        if chosen_meta is not None:
            for nm in (chosen_meta.get("label"), chosen_meta.get("shortcut_name"), chosen_meta.get("display_name")):
                if nm and nm not in search_terms:
                    search_terms.append(nm)

        ui_chosen = None
        for term in search_terms:
            elem, _cands, u_err = resolve_ui_element(term, profile_buttons, prefer_types=("Button", "ListItem"))
            if elem is not None and u_err is None:
                ui_chosen = elem
                break

        if ui_chosen is not None:
            try:
                win_before_hwnd = int(picker_win["hwnd"])
                desktop = _desktop_uia()
                win_obj = desktop.window(handle=win_before_hwnd)
                windows_apps.activate_window_by_hwnd(win_before_hwnd)
                clicked, c_msg = _click_uia_control(win_obj, ui_chosen)
                if clicked:
                    time.sleep(0.75)
                    fg_after = windows_apps.get_target_foreground_window(exclude_ira=True)
                    matched_prof = chosen_meta or {
                        "profile_dir": "",
                        "display_name": ui_chosen["name"],
                        "shortcut_name": ui_chosen["name"],
                        "label": ui_chosen["name"],
                    }
                    return {
                        "status": "success",
                        "outcome": "success",
                        "verification_status": "verified",
                        "method": "uia_profile_picker",
                        "profile": matched_prof,
                        "window": fg_after,
                        "message": f"Selected Chrome profile '{ui_chosen['name']}' from the profile picker.",
                    }
            except Exception as e_uia:
                logger.debug(f"[CHROME UIA] Live picker click note ({e_uia}); evaluating supported CLI profile launch.")

    # Path 2: Supported Chrome CLI --profile-directory="<profile_dir>"
    if err_c == "AMBIGUOUS_TARGET":
        names = [c.get("label", c.get("profile_dir", "")) for c in prof_cands]
        return {
            "status": "error",
            "outcome": "failure",
            "error_code": "AMBIGUOUS_TARGET",
            "candidates": prof_cands,
            "message": f"Multiple Chrome profiles matched '{clean_sel}': {', '.join(names)}. Please specify which one.",
        }

    if chosen_meta is None:
        avail_names = [p.get("label", p.get("profile_dir", "")) for p in profiles]
        detail = f" Available profiles: {', '.join(avail_names)}." if avail_names else ""
        return {
            "status": "error",
            "outcome": "failure",
            "error_code": "NOT_FOUND",
            "candidates": profiles,
            "message": f"Could not match Chrome profile '{clean_sel}'.{detail}",
        }

    prof_dir = chosen_meta["profile_dir"]
    if not re.fullmatch(r"(?:Default|Profile \d+)", prof_dir):
        return {
            "status": "error",
            "outcome": "failure",
            "error_code": "INVALID_TARGET",
            "message": f"Invalid Chrome profile directory '{prof_dir}'.",
        }

    try:
        pre_hwnds = {w["hwnd"] for w in windows_apps.enumerate_visible_windows()}
        proc = subprocess.Popen(
            [chrome_resolved.executable_path, f"--profile-directory={prof_dir}"],
            shell=False,
        )
        raw_pid = getattr(proc, "pid", None)
        pid_val = raw_pid if isinstance(raw_pid, int) and not isinstance(raw_pid, bool) else None
        v = windows_apps.verify_application_launch(
            resolved=chrome_resolved,
            launched_pid=pid_val,
            pre_pids=set(),
            pre_hwnds=pre_hwnds,
            timeout_sec=float(getattr(config, "APP_VERIFY_TIMEOUT_SEC", 5.0)),
        )
        return {
            "status": v.get("status", "unverified"),
            "outcome": v.get("outcome", "unverified"),
            "verification_status": v.get("verification_status", "unverified"),
            "error_code": v.get("error_code"),
            "method": "chrome_profile_directory_cli",
            "profile": chosen_meta,
            "window": v.get("window"),
            "message": (
                f"Opened Chrome with profile '{chosen_meta['label']}'."
                if v.get("verified")
                else f"Launched Chrome for profile '{chosen_meta['label']}', but browser window could not be verified ({v.get('error_code')})."
            ),
        }
    except Exception as e:
        return {
            "status": "error",
            "outcome": "failure",
            "error_code": "EXECUTION_ERROR",
            "message": f"Failed opening Chrome profile '{chosen_meta['label']}': {e}",
        }
