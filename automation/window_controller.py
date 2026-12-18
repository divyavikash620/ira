"""Multi-monitor window placement, tiling, and preference-backed workspace templates (IRA 2.0 Phase 2)."""
from __future__ import annotations

import json
import logging
import time
from typing import Any, Dict, List, Optional, Tuple

from automation import environment
import memory
import tools
import windows_apps

logger = logging.getLogger("VoiceAssistantWindowCtrl")


def _compute_slot_rect(work_area: List[int], slot: str) -> Optional[Tuple[int, int, int, int]]:
    """Computes (x, y, width, height) inside a monitor work area for standard slots."""
    if len(work_area) != 4:
        return None
    left, top, right, bottom = work_area
    total_w = max(200, right - left)
    total_h = max(200, bottom - top)
    half_w = total_w // 2
    half_h = total_h // 2
    s = (slot or "").strip().lower()
    mapping = {
        "left": (left, top, half_w, total_h),
        "right": (left + half_w, top, total_w - half_w, total_h),
        "top": (left, top, total_w, half_h),
        "bottom": (left, top + half_h, total_w, total_h - half_h),
        "top_left": (left, top, half_w, half_h),
        "top_right": (left + half_w, top, total_w - half_w, half_h),
        "bottom_left": (left, top + half_h, half_w, total_h - half_h),
        "bottom_right": (left + half_w, top + half_h, total_w - half_w, total_h - half_h),
        "full": (left, top, total_w, total_h),
        "maximize": (left, top, total_w, total_h),
        "center": (left + total_w // 8, top + total_h // 8, (total_w * 3) // 4, (total_h * 3) // 4),
    }
    return mapping.get(s)


def place_window_rect(hwnd: int, x: int, y: int, width: int, height: int) -> Tuple[bool, List[int], str]:
    """Moves and resizes a Win32 window to (x, y, width, height) and verifies resulting rect."""
    user32 = windows_apps._get_user32()
    if not user32 or not hwnd:
        return False, [], "Win32 user32 or window HWND unavailable."
    try:
        SW_RESTORE = 9
        if user32.IsZoomed(hwnd) or user32.IsIconic(hwnd):
            user32.ShowWindow(hwnd, SW_RESTORE)
            time.sleep(0.08)
        SWP_NOZORDER = 0x0004
        SWP_NOACTIVATE = 0x0010
        ok_call = bool(
            user32.SetWindowPos(
                int(hwnd),
                0,
                int(x),
                int(y),
                max(120, int(width)),
                max(100, int(height)),
                SWP_NOZORDER | SWP_NOACTIVATE,
            )
        )
        time.sleep(0.10)
        after = environment.get_window_rect(hwnd)
        if len(after) == 4:
            # Windows 10/11 apps often have a ~7px invisible DWM shadow margin, so allow <=32px tolerance
            dx = abs(after[0] - x)
            dy = abs(after[1] - y)
            dw = abs((after[2] - after[0]) - width)
            verified = ok_call and dx <= 32 and dy <= 32 and dw <= 48
            return verified, after, "Window positioned and verified." if verified else f"SetWindowPos ran, got rect {after}."
        return ok_call, after, "SetWindowPos called; window rect unavailable."
    except Exception as e:
        return False, [], f"Failed moving/resizing window: {e}"


def _ensure_app_window(target_app: str) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Finds an open matching window or launches the requested app and returns its window dict."""
    matches = windows_apps.find_matching_windows(target_app)
    if matches:
        return matches[0], None
    launch_res = tools.open_application(target_app, verify=True)
    if launch_res.get("status") == "success" and isinstance(launch_res.get("window"), dict):
        return launch_res["window"], None
    matches_after = windows_apps.find_matching_windows(target_app)
    if matches_after:
        return matches_after[0], None
    return None, launch_res.get("message") or f"Could not find or open window for '{target_app}'."


def arrange_windows(
    left_app: str = "",
    right_app: str = "",
    slot: str = "",
    target: str = "",
    monitor_index: int = 0,
) -> Dict[str, Any]:
    """Arranges one window in a named screen region OR tiles two windows side by side."""
    monitors = environment.enumerate_monitors()
    idx = max(0, min(int(monitor_index or 0), len(monitors) - 1))
    mon = monitors[idx]

    # Single-window region placement
    if slot and not (left_app and right_app):
        rect = _compute_slot_rect(mon.work_area, slot)
        if rect is None:
            return {"status": "error", "outcome": "failure", "error_code": "INVALID_ARGUMENTS", "message": f"Unknown screen slot '{slot}'."}
        if target:
            win, err = _ensure_app_window(target)
        else:
            fg = windows_apps.get_target_foreground_window(exclude_ira=True)
            win = fg if fg.get("hwnd") else None
            err = None if win else "No active user window found to arrange."
        if not win:
            return {"status": "error", "outcome": "failure", "error_code": "WINDOW_NOT_FOUND", "message": err}
        ok, after_rect, msg = place_window_rect(int(win["hwnd"]), *rect)
        return {
            "status": "success" if ok else "unverified",
            "outcome": "success" if ok else "unverified",
            "verification_status": "verified" if ok else "failed",
            "arranged": [{"target": win.get("title"), "hwnd": win["hwnd"], "slot": slot, "rect": after_rect, "verified": ok}],
            "monitor_index": idx,
            "message": f"Placed '{win.get('title')}' on the {slot}." if ok else msg,
        }

    # Two-window side-by-side arrangement
    if not left_app or not right_app:
        return {
            "status": "error",
            "outcome": "failure",
            "error_code": "MISSING_REQUIRED_PARAM",
            "message": "Provide both 'left_app' and 'right_app', or a 'slot' (left/right/top/bottom).",
        }

    left_rect = _compute_slot_rect(mon.work_area, "left")
    right_rect = _compute_slot_rect(mon.work_area, "right")
    assert left_rect and right_rect

    win_l, err_l = _ensure_app_window(left_app)
    if not win_l:
        return {"status": "error", "outcome": "failure", "error_code": "WINDOW_NOT_FOUND", "message": err_l or f"Could not open '{left_app}'."}
    win_r, err_r = _ensure_app_window(right_app)
    if not win_r:
        return {"status": "partial", "outcome": "partial", "error_code": "WINDOW_NOT_FOUND", "message": f"Found left window '{left_app}', but failed on right window: {err_r}"}

    ok_l, rect_l, _ = place_window_rect(int(win_l["hwnd"]), *left_rect)
    ok_r, rect_r, _ = place_window_rect(int(win_r["hwnd"]), *right_rect)
    windows_apps.activate_window_by_hwnd(int(win_l["hwnd"]))

    both_ok = ok_l and ok_r
    any_ok = ok_l or ok_r
    status = "success" if both_ok else ("partial" if any_ok else "unverified")
    return {
        "status": status,
        "outcome": status,
        "verification_status": "verified" if both_ok else ("partial" if any_ok else "failed"),
        "monitor_index": idx,
        "arranged": [
            {"app": left_app, "process": win_l.get("process_name"), "hwnd": win_l["hwnd"], "slot": "left", "rect": rect_l, "verified": ok_l},
            {"app": right_app, "process": win_r.get("process_name"), "hwnd": win_r["hwnd"], "slot": "right", "rect": rect_r, "verified": ok_r},
        ],
        "message": (
            f"Arranged '{win_l.get('title')}' on the left and '{win_r.get('title')}' on the right."
            if both_ok
            else f"Partially arranged windows (left_verified={ok_l}, right_verified={ok_r})."
        ),
    }


def manage_workspace_setup(
    action: str,
    name: str,
    apps_spec: Optional[List[Dict[str, str]]] = None,
) -> Dict[str, Any]:
    """Saves, restores, lists, or deletes reusable monitor-relative workspace layouts in SQLite preferences."""
    act = (action or "").strip().lower()
    clean_name = " ".join((name or "").strip().lower().split())
    clean_name = clean_name.removeprefix("my ").removesuffix(" setup").removesuffix(" environment").removesuffix(" layout").strip()

    if act == "list":
        all_prefs = memory.list_preferences(category="workspace_setup").get("preferences", [])
        names = [p["key"].removeprefix("workspace_setup:") for p in all_prefs]
        return {"status": "success", "outcome": "success", "setups": names, "message": f"Saved workspace setups: {', '.join(names) or 'none'}."}

    if not clean_name:
        return {"status": "error", "outcome": "failure", "error_code": "INVALID_ARGUMENTS", "message": "Workspace setup name cannot be empty."}

    pref_key = f"workspace_setup:{clean_name}"
    if act == "delete":
        return memory.delete_preference(pref_key)

    if act == "save":
        monitors = environment.enumerate_monitors()
        entries: List[Dict[str, Any]] = []
        if apps_spec:
            for item in apps_spec[:6]:
                app_q = str(item.get("app") or "").strip()
                slot_q = str(item.get("slot") or "left").strip().lower()
                if app_q:
                    entries.append({"app": app_q, "slot": slot_q})
        else:
            snap = environment.get_environment_observer().observe(include_ui=False, include_browser=False)
            for w in snap.visible_windows:
                if w.is_minimized or len(w.rect) != 4:
                    continue
                mon = monitors[min(w.monitor_index, len(monitors) - 1)]
                wk = mon.work_area
                wk_w = max(1, wk[2] - wk[0])
                wk_h = max(1, wk[3] - wk[1])
                rx = round((w.rect[0] - wk[0]) / wk_w, 3)
                ry = round((w.rect[1] - wk[1]) / wk_h, 3)
                rw = round((w.rect[2] - w.rect[0]) / wk_w, 3)
                rh = round((w.rect[3] - w.rect[1]) / wk_h, 3)
                proc_app = w.process_name.removesuffix(".exe").lower()
                # Store non-sensitive app/process & monitor-relative geometry ONLY (never document titles/URLs/cookies)
                entries.append({
                    "app": proc_app,
                    "monitor_index": w.monitor_index,
                    "rel_rect": [rx, ry, rw, rh],
                    "is_maximized": w.is_maximized,
                })
                if len(entries) >= 4:
                    break

        if not entries:
            return {"status": "error", "outcome": "failure", "error_code": "NOT_FOUND", "message": "No visible windows or layout entries available to save."}

        payload = json.dumps({"name": clean_name, "items": entries})
        res = memory.set_preference(pref_key, payload, category="workspace_setup", source="user_explicit")
        if res.get("status") != "success":
            return res
        return {
            "status": "success",
            "outcome": "success",
            "verification_status": "verified",
            "setup_name": clean_name,
            "items": entries,
            "message": f"Saved '{clean_name}' workspace setup with {len(entries)} window(s).",
        }

    if act in ("restore", "apply", "load", "open"):
        raw_pref = memory.get_preference(pref_key)
        if not raw_pref:
            return {"status": "error", "outcome": "failure", "error_code": "NOT_FOUND", "message": f"No saved workspace setup found for '{clean_name}'."}
        try:
            data = json.loads(raw_pref)
            items = data.get("items") or []
        except Exception:
            return {"status": "error", "outcome": "failure", "error_code": "INVALID_STATE", "message": f"Saved setup '{clean_name}' is malformed."}

        monitors = environment.enumerate_monitors()
        applied: List[Dict[str, Any]] = []
        ok_count = 0
        for item in items[:6]:
            app_q = str(item.get("app") or "").strip()
            if not app_q:
                continue
            mon_idx = max(0, min(int(item.get("monitor_index") or 0), len(monitors) - 1))
            wk = monitors[mon_idx].work_area
            win, err = _ensure_app_window(app_q)
            if not win:
                applied.append({"app": app_q, "verified": False, "error": err})
                continue
            if item.get("slot"):
                rect = _compute_slot_rect(wk, str(item["slot"]))
            else:
                rr = item.get("rel_rect") or [0.0, 0.0, 0.5, 1.0]
                wk_w = max(200, wk[2] - wk[0])
                wk_h = max(200, wk[3] - wk[1])
                rect = (
                    int(wk[0] + float(rr[0]) * wk_w),
                    int(wk[1] + float(rr[1]) * wk_h),
                    max(200, int(float(rr[2]) * wk_w)),
                    max(200, int(float(rr[3]) * wk_h)),
                )
            ok, after_rect, _ = place_window_rect(int(win["hwnd"]), *rect) if rect else (False, [], "")
            if ok:
                ok_count += 1
            applied.append({"app": app_q, "hwnd": win["hwnd"], "rect": after_rect, "verified": ok})

        status = "success" if ok_count == len(items) and ok_count > 0 else ("partial" if ok_count > 0 else "unverified")
        return {
            "status": status,
            "outcome": status,
            "verification_status": "verified" if status == "success" else ("partial" if ok_count > 0 else "failed"),
            "setup_name": clean_name,
            "applied": applied,
            "message": f"Restored {ok_count}/{len(items)} window(s) for workspace setup '{clean_name}'.",
        }

    return {"status": "error", "outcome": "failure", "error_code": "INVALID_ARGUMENTS", "message": f"Unsupported workspace setup action '{action}'."}
