"""Full Windows UI Automation (UIA) accessibility controller (IRA 2.0 Phase 2).

Extends Phase 1.5 ui_perception into a reusable, live-revalidated UIA controller
supporting buttons, menus, text fields, checkboxes, radios, lists, combo boxes,
tabs, toolbars, dialogs, tree views, scrollable containers, cards, waiting,
pattern-aware operations, and stale-element rejection.
"""
from __future__ import annotations

import hashlib
import logging
import time
from typing import Any, Dict, List, Optional, Tuple
import uuid

import config
import safety_policy
import ui_perception
import windows_apps

logger = logging.getLogger("VoiceAssistantUICtrl")

INTERACTIVE_AND_DIALOG_TYPES = {
    "Button", "Menu", "MenuItem", "Edit", "Document", "CheckBox",
    "RadioButton", "List", "ListItem", "ComboBox", "Tab", "TabItem",
    "ToolBar", "Window", "Pane", "Tree", "TreeItem", "ScrollBar",
    "Hyperlink", "Text", "Custom", "Group", "Slider", "SplitButton",
}

SENSITIVE_UIA_KEYWORDS = (
    "delete", "remove account", "erase", "format", "uninstall", "sign out",
    "log out", "purchase", "buy now", "checkout", "pay now", "send email",
    "send message", "submit payment", "publish", "install", "turn off defender",
    "disable firewall", "shutdown", "restart",
)

# Short-lived metadata index keyed by observation_id; NEVER used to skip live revalidation!
_OBS_STORE: Dict[str, Dict[str, Any]] = {}


def _desktop_uia():
    return ui_perception._desktop_uia()


def _make_element_id(hwnd: int, ctype: str, auto_id: str, name: str, rect: List[int]) -> str:
    raw = f"{hwnd}|{ctype}|{auto_id}|{name}|{rect}"
    return "uia_" + hashlib.sha1(raw.encode("utf-8")).hexdigest()[:12]


def _detect_patterns(ctrl: Any, ctype: str) -> List[str]:
    """Detects supported UIA interaction patterns safely without triggering side effects."""
    patterns: List[str] = []
    if hasattr(ctrl, "invoke") or ctype in ("Button", "MenuItem", "Hyperlink", "SplitButton"):
        patterns.append("invoke")
    if hasattr(ctrl, "select") or ctype in ("TabItem", "ListItem", "RadioButton", "TreeItem"):
        patterns.append("select")
    if hasattr(ctrl, "toggle") or ctype in ("CheckBox", "RadioButton"):
        patterns.append("toggle")
    if hasattr(ctrl, "expand") or hasattr(ctrl, "collapse") or ctype in ("ComboBox", "TreeItem", "MenuItem"):
        patterns.append("expand_collapse")
    if hasattr(ctrl, "set_edit_text") or ctype in ("Edit", "Document", "ComboBox"):
        patterns.append("value")
    if hasattr(ctrl, "scroll") or ctype in ("List", "Tree", "Pane", "Document"):
        patterns.append("scroll")
    patterns.append("focus")
    return patterns


def _read_ctrl_flags(ctrl: Any, ctype: str) -> Dict[str, Any]:
    """Extracts visibility, enabled state, selected/toggle state, rect, and brief text safely."""
    info = ctrl.element_info
    rect_obj = getattr(info, "rectangle", None)
    rect = (
        [int(rect_obj.left), int(rect_obj.top), int(rect_obj.right), int(rect_obj.bottom)]
        if rect_obj is not None
        else []
    )
    is_visible = True
    is_enabled = True
    is_selected = False
    value_preview = ""
    try:
        is_visible = bool(ctrl.is_visible())
    except Exception:
        pass
    try:
        is_enabled = bool(ctrl.is_enabled())
    except Exception:
        pass
    try:
        sel_fn = getattr(ctrl, "is_selected", None)
        if callable(sel_fn):
            is_selected = bool(sel_fn())
        else:
            tog_fn = getattr(ctrl, "get_toggle_state", None)
            if callable(tog_fn):
                is_selected = bool(tog_fn())
    except Exception:
        pass
    if ctype in ("Edit", "ComboBox", "Document", "Text"):
        try:
            txt_fn = getattr(ctrl, "window_text", None)
            if callable(txt_fn):
                val = str(txt_fn() or "").strip()
                if val:
                    value_preview, _ = safety_policy.sanitize_untrusted_text(val[:140], source_name="uia_text")
        except Exception:
            pass
    return {
        "rect": rect,
        "is_visible": is_visible,
        "is_enabled": is_enabled,
        "is_selected": is_selected,
        "value_preview": value_preview,
    }


def _collect_live_tree(
    win: Any,
    parent_hwnd: int,
    *,
    obs_id: str,
    max_elements: int = 60,
    timeout_sec: float = 1.0,
    include_non_interactive_text: bool = True,
) -> Tuple[List[Dict[str, Any]], List[Any]]:
    """Breadth-first UIA traversal returning metadata dicts aligned 1-to-1 with live wrapper objects."""
    elements: List[Dict[str, Any]] = []
    wrappers: List[Any] = []
    seen_sigs = set()
    deadline = time.perf_counter() + max(0.3, float(timeout_sec))

    try:
        queue = list(win.children())
    except Exception:
        return elements, wrappers

    visited = 0
    while queue and len(elements) < max_elements and time.perf_counter() < deadline:
        ctrl = queue.pop(0)
        visited += 1
        if visited > 350:
            break
        try:
            info = ctrl.element_info
            ctype = str(getattr(info, "control_type", "") or "").strip()
            name = str(getattr(info, "name", "") or "").strip()
            auto_id = str(getattr(info, "automation_id", "") or "").strip()
            flags = _read_ctrl_flags(ctrl, ctype)
            rect = flags["rect"]

            if flags["is_visible"] and (
                (name or auto_id)
                and (ctype in INTERACTIVE_AND_DIALOG_TYPES)
                and (include_non_interactive_text or ctype != "Text")
            ):
                sig = (ctype, name.lower(), auto_id.lower(), tuple(rect))
                if sig not in seen_sigs:
                    seen_sigs.add(sig)
                    safe_name, _ = safety_policy.sanitize_untrusted_text(name[:120], source_name="uia_name")
                    elem_id = _make_element_id(parent_hwnd, ctype, auto_id, safe_name, rect)
                    elements.append({
                        "observation_id": obs_id,
                        "element_id": elem_id,
                        "index": len(elements) + 1,
                        "parent_hwnd": parent_hwnd,
                        "hwnd": int(getattr(info, "handle", 0) or 0),
                        "name": safe_name,
                        "auto_id": auto_id,
                        "control_type": ctype,
                        "rect": rect,
                        "is_visible": flags["is_visible"],
                        "is_enabled": flags["is_enabled"],
                        "is_selected": flags["is_selected"],
                        "patterns": _detect_patterns(ctrl, ctype),
                        "value": flags["value_preview"],
                    })
                    wrappers.append(ctrl)

            if len(elements) < max_elements and visited < 220:
                try:
                    queue.extend(ctrl.children()[:25])
                except Exception:
                    pass
        except Exception:
            continue

    return elements, wrappers


def inspect_window(
    *,
    target_hwnd: int = 0,
    target_window: str = "",
    max_elements: int = 50,
    timeout_sec: float = 1.0,
) -> Dict[str, Any]:
    """Inspects visible accessible controls of a target or active foreground window via UIA."""
    if not getattr(config, "ENABLE_UIA_PERCEPTION", True):
        return {
            "status": "error",
            "outcome": "failure",
            "error_code": "DISABLED_BY_POLICY",
            "verification_status": "not_applicable",
            "elements": [],
            "message": "UI perception is disabled in configuration.",
        }

    snap: Dict[str, Any] = {}
    if target_hwnd > 0:
        snap = {"hwnd": int(target_hwnd), "title": "", "pid": 0, "process_name": "", "available": True}
    elif target_window.strip():
        matches = windows_apps.find_matching_windows(target_window.strip())
        if not matches:
            return {"status": "error", "outcome": "failure", "error_code": "WINDOW_NOT_FOUND", "elements": [], "message": f"No open window matched '{target_window}'."}
        snap = dict(matches[0])
    else:
        snap = windows_apps.get_target_foreground_window(exclude_ira=True)

    hwnd = int(snap.get("hwnd") or 0)
    if not hwnd:
        return {
            "status": "unverified",
            "outcome": "unverified",
            "error_code": "NO_FOREGROUND_WINDOW",
            "verification_status": "failed",
            "window": snap,
            "elements": [],
            "message": "No accessible foreground desktop window detected (headless or locked session).",
        }

    obs_id = f"uiobs_{uuid.uuid4().hex[:8]}"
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
            "message": f"UI Automation could not attach to HWND {hwnd}: {e}",
        }

    elements, _ = _collect_live_tree(win, hwnd, obs_id=obs_id, max_elements=max(5, min(80, int(max_elements or 50))), timeout_sec=timeout_sec)

    focused_elem = None
    try:
        for el in elements:
            if el.get("control_type") in ("Edit", "Document", "ComboBox") and el.get("is_enabled"):
                focused_elem = el
                break
    except Exception:
        pass

    record = {
        "observation_id": obs_id,
        "hwnd": hwnd,
        "title": snap.get("title", ""),
        "observed_at": time.time(),
        "elements": elements,
    }
    _OBS_STORE[obs_id] = record
    if len(_OBS_STORE) > 25:
        oldest_key = sorted(_OBS_STORE.keys(), key=lambda k: _OBS_STORE[k]["observed_at"])[0]
        _OBS_STORE.pop(oldest_key, None)

    return {
        "status": "success",
        "outcome": "success",
        "verification_status": "verified",
        "observation_id": obs_id,
        "window": snap,
        "count": len(elements),
        "elements": elements,
        "focused_element": focused_elem,
        "observed_at": record["observed_at"],
        "message": f"Inspected {len(elements)} UI element(s) in '{snap.get('title') or 'Active Window'}'.",
    }


def inspect_active_interface(*, max_elements: int = 50, timeout_sec: float = 1.0) -> Dict[str, Any]:
    """Convenience alias inspecting the active non-IRA foreground interface."""
    return inspect_window(max_elements=max_elements, timeout_sec=timeout_sec)


def find_ui_element(
    query: str,
    *,
    target_window: str = "",
    control_type: str = "",
    observation_id: str = "",
) -> Dict[str, Any]:
    """Finds an accessible element live (or rejects stale observation_id when window/tree changed)."""
    from automation import element_resolver

    live = inspect_window(target_window=target_window)
    if live.get("status") != "success":
        return live

    elements = live.get("elements") or []
    if observation_id and observation_id in _OBS_STORE:
        prev = _OBS_STORE[observation_id]
        if prev["hwnd"] != live["window"].get("hwnd"):
            return {
                "status": "error",
                "outcome": "failure",
                "error_code": "STALE_ELEMENT",
                "verification_status": "failed",
                "message": "Target window changed since previous observation; re-inspecting required.",
            }

    if control_type:
        ct_low = control_type.strip().lower()
        filtered = [e for e in elements if str(e.get("control_type", "")).lower() == ct_low]
        if filtered:
            elements = filtered

    res = element_resolver.resolve_element_reference(query, elements, source_type="uia")
    if not res.get("resolved"):
        return {
            "status": "error",
            "outcome": "failure",
            "error_code": res.get("error_code") or "NOT_FOUND",
            "candidates": res.get("candidates") or [],
            "message": res.get("message") or f"Could not resolve UI element matching '{query}'.",
        }
    return {
        "status": "success",
        "outcome": "success",
        "verification_status": "verified",
        "observation_id": live["observation_id"],
        "window": live["window"],
        "element": res["element"],
        "message": f"Found '{res['element'].get('name')}' ({res['element'].get('control_type')}).",
    }


def _revalidate_and_locate_wrapper(
    target: str,
    *,
    target_window: str = "",
    observation_id: str = "",
    prefer_types: Optional[Tuple[str, ...]] = None,
) -> Tuple[Optional[Dict[str, Any]], Optional[Any], Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """Always observes live UIA state right before mutation and pairs element metadata to its live wrapper."""
    from automation import element_resolver

    target_hwnd = 0
    if target_window.strip():
        matches = windows_apps.find_matching_windows(target_window.strip())
        if not matches:
            return None, None, None, {"status": "error", "outcome": "failure", "error_code": "WINDOW_NOT_FOUND", "message": f"No visible window matched '{target_window}'."}
        ok, msg = windows_apps.activate_window_by_hwnd(matches[0]["hwnd"])
        if not ok:
            return None, None, None, {"status": "unverified", "outcome": "unverified", "error_code": "VERIFICATION_FAILED", "message": msg}
        target_hwnd = int(matches[0]["hwnd"])

    fg_snap = (
        {"hwnd": target_hwnd, "title": target_window, "pid": 0, "process_name": "", "available": True}
        if target_hwnd > 0
        else windows_apps.get_target_foreground_window(exclude_ira=True)
    )
    hwnd = int(fg_snap.get("hwnd") or 0)
    if not hwnd:
        return None, None, None, {"status": "unverified", "outcome": "unverified", "error_code": "NO_FOREGROUND_WINDOW", "verification_status": "failed", "message": "No accessible foreground desktop window."}

    # Check if caller supplied an element_id/observation_id whose window changed -> STALE_ELEMENT
    if observation_id and observation_id in _OBS_STORE:
        old_rec = _OBS_STORE[observation_id]
        if int(old_rec.get("hwnd") or 0) != hwnd:
            return None, None, None, {"status": "error", "outcome": "failure", "error_code": "STALE_ELEMENT", "message": "Previous UI observation refers to a window that is no longer active."}

    try:
        desktop = _desktop_uia()
        win = desktop.window(handle=hwnd)
        title = str(win.window_text() or fg_snap.get("title") or "")
        fg_snap["title"] = title
    except Exception as e:
        return None, None, None, {"status": "unverified", "outcome": "unverified", "error_code": "UIA_UNAVAILABLE", "message": f"UI Automation unavailable for HWND {hwnd}: {e}"}

    new_obs = f"uiobs_{uuid.uuid4().hex[:8]}"
    elements, wrappers = _collect_live_tree(win, hwnd, obs_id=new_obs, max_elements=60, timeout_sec=1.0)
    if not elements:
        return None, None, fg_snap, {"status": "unverified", "outcome": "unverified", "error_code": "NO_UIA_ELEMENTS", "message": f"No accessible UI controls exposed by '{title}'."}

    # If target looks like an exact element_id from an earlier observation, check staleness!
    if str(target).startswith("uia_"):
        idx_exact = next((i for i, el in enumerate(elements) if el["element_id"] == target), None)
        if idx_exact is None:
            return None, None, fg_snap, {"status": "error", "outcome": "failure", "error_code": "STALE_ELEMENT", "message": f"Referenced element '{target}' is no longer present in '{title}'."}
        chosen = elements[idx_exact]
        wrapper = wrappers[idx_exact]
    else:
        pool = elements
        if prefer_types:
            sub = [e for e in elements if e.get("control_type") in prefer_types]
            if sub:
                pool = sub
        res = element_resolver.resolve_element_reference(target, pool, source_type="uia")
        if not res.get("resolved"):
            return None, None, fg_snap, {
                "status": "error",
                "outcome": "failure",
                "error_code": res.get("error_code") or "NOT_FOUND",
                "candidates": res.get("candidates") or [],
                "available_elements": [e.get("name") for e in elements[:12]],
                "message": res.get("message") or f"Could not find UI element matching '{target}' inside '{title}'.",
            }
        chosen = res["element"]
        idx = elements.index(chosen) if chosen in elements else 0
        wrapper = wrappers[idx]

    if not chosen.get("is_visible", True):
        return None, None, fg_snap, {"status": "error", "outcome": "failure", "error_code": "ELEMENT_NOT_VISIBLE", "message": f"UI element '{chosen.get('name')}' is not visible."}
    if not chosen.get("is_enabled", True):
        return None, None, fg_snap, {"status": "error", "outcome": "failure", "error_code": "ELEMENT_DISABLED", "message": f"UI element '{chosen.get('name')}' is currently disabled."}

    return chosen, wrapper, fg_snap, None


def _check_sensitive_target(chosen: Dict[str, Any], confirm_high_risk: bool) -> Optional[Dict[str, Any]]:
    name_low = str(chosen.get("name") or "").lower()
    if any(k in name_low for k in SENSITIVE_UIA_KEYWORDS) and not confirm_high_risk:
        return {
            "status": "permission_required",
            "outcome": "permission_required",
            "error_code": "CONFIRMATION_REQUIRED",
            "retryable": False,
            "element": chosen,
            "message": f"Interacting with '{chosen.get('name')}' may cause an irreversible change and requires confirmation.",
        }
    return None


def _execute_uia_action(
    target: str,
    *,
    action: str = "invoke",
    value: str = "",
    target_window: str = "",
    observation_id: str = "",
    cancel_token: Optional[Any] = None,
    confirm_high_risk: bool = False,
) -> Dict[str, Any]:
    """Unified pattern-dispatched executor for invoke/select/expand/collapse/toggle/focus/set_value."""
    if cancel_token is not None and cancel_token.is_cancelled():
        return {"status": "cancelled", "outcome": "cancelled", "error_code": "CANCELLED", "message": f"Cancelled UI {action}."}
    if not target or not str(target).strip():
        return {"status": "error", "outcome": "failure", "error_code": "INVALID_ARGUMENTS", "message": "Target UI element cannot be empty."}

    prefer_map = {
        "set_value": ("Edit", "Document", "ComboBox"),
        "toggle": ("CheckBox", "RadioButton", "Button"),
        "select": ("TabItem", "ListItem", "RadioButton", "TreeItem", "Button"),
        "expand": ("ComboBox", "TreeItem", "MenuItem", "Button"),
        "collapse": ("ComboBox", "TreeItem", "MenuItem"),
    }
    chosen, wrapper, win_before, err_payload = _revalidate_and_locate_wrapper(
        target,
        target_window=target_window,
        observation_id=observation_id,
        prefer_types=prefer_map.get(action),
    )
    if err_payload is not None or chosen is None or wrapper is None:
        return err_payload or {"status": "error", "outcome": "failure", "error_code": "NOT_FOUND", "message": "Target UI element not found."}

    gate = _check_sensitive_target(chosen, confirm_high_risk)
    if gate is not None:
        return gate

    if cancel_token is not None and cancel_token.is_cancelled():
        return {"status": "cancelled", "outcome": "cancelled", "error_code": "CANCELLED", "message": f"Cancelled UI {action} prior to actuation."}

    before_fp = (int(win_before.get("hwnd") or 0), str(win_before.get("title") or ""), chosen.get("is_selected"), chosen.get("value"))
    method_used = ""
    try:
        if action == "invoke":
            for m in ("invoke", "select", "click_input"):
                fn = getattr(wrapper, m, None)
                if callable(fn):
                    try:
                        fn()
                        method_used = m
                        break
                    except Exception:
                        continue
        elif action == "select":
            for m in ("select", "invoke", "click_input"):
                fn = getattr(wrapper, m, None)
                if callable(fn):
                    try:
                        fn()
                        method_used = m
                        break
                    except Exception:
                        continue
        elif action == "toggle":
            for m in ("toggle", "invoke", "click_input"):
                fn = getattr(wrapper, m, None)
                if callable(fn):
                    try:
                        fn()
                        method_used = m
                        break
                    except Exception:
                        continue
        elif action == "expand":
            for m in ("expand", "invoke", "click_input"):
                fn = getattr(wrapper, m, None)
                if callable(fn):
                    try:
                        fn()
                        method_used = m
                        break
                    except Exception:
                        continue
        elif action == "collapse":
            for m in ("collapse", "invoke", "click_input"):
                fn = getattr(wrapper, m, None)
                if callable(fn):
                    try:
                        fn()
                        method_used = m
                        break
                    except Exception:
                        continue
        elif action == "focus":
            fn = getattr(wrapper, "set_focus", None)
            if callable(fn):
                fn()
                method_used = "set_focus"
        elif action == "set_value":
            if hasattr(wrapper, "set_edit_text"):
                wrapper.set_edit_text(value)
                method_used = "set_edit_text"
            elif hasattr(wrapper, "select") and value:
                wrapper.select(value)
                method_used = "select"
            else:
                fn = getattr(wrapper, "set_focus", None)
                if callable(fn):
                    fn()
                from automation import input_controller
                t_res = input_controller.type_unicode_text(value, cancel_token=cancel_token)
                if t_res.get("status") != "success":
                    return t_res
                method_used = "focus_and_unicode_input"
    except Exception as e:
        return {"status": "error", "outcome": "failure", "error_code": "EXECUTION_ERROR", "message": f"UIA {action} failed on '{chosen.get('name')}': {e}"}

    if not method_used:
        return {"status": "error", "outcome": "failure", "error_code": "UNSUPPORTED_OPERATION", "message": f"Control '{chosen.get('name')}' does not support {action}."}

    time.sleep(0.25)
    after_win = windows_apps.get_target_foreground_window(exclude_ira=True)
    changed = (
        int(after_win.get("hwnd") or 0) != before_fp[0]
        or str(after_win.get("title") or "") != before_fp[1]
    )
    return {
        "status": "success",
        "outcome": "success",
        "verification_status": "verified",
        "action": action,
        "method": method_used,
        "element": chosen,
        "window_before": win_before,
        "window_after": after_win,
        "ui_changed": changed,
        "message": f"Executed {action} on '{chosen.get('name')}' ({chosen.get('control_type')}) via {method_used}.",
    }


def invoke_element(target: str, target_window: str = "", observation_id: str = "", cancel_token: Optional[Any] = None, confirm_high_risk: bool = False) -> Dict[str, Any]:
    return _execute_uia_action(target, action="invoke", target_window=target_window, observation_id=observation_id, cancel_token=cancel_token, confirm_high_risk=confirm_high_risk)


def select_element(target: str, target_window: str = "", observation_id: str = "", cancel_token: Optional[Any] = None, confirm_high_risk: bool = False) -> Dict[str, Any]:
    return _execute_uia_action(target, action="select", target_window=target_window, observation_id=observation_id, cancel_token=cancel_token, confirm_high_risk=confirm_high_risk)


def expand_element(target: str, target_window: str = "", observation_id: str = "", cancel_token: Optional[Any] = None) -> Dict[str, Any]:
    return _execute_uia_action(target, action="expand", target_window=target_window, observation_id=observation_id, cancel_token=cancel_token)


def collapse_element(target: str, target_window: str = "", observation_id: str = "", cancel_token: Optional[Any] = None) -> Dict[str, Any]:
    return _execute_uia_action(target, action="collapse", target_window=target_window, observation_id=observation_id, cancel_token=cancel_token)


def toggle_element(target: str, target_window: str = "", observation_id: str = "", cancel_token: Optional[Any] = None, confirm_high_risk: bool = False) -> Dict[str, Any]:
    return _execute_uia_action(target, action="toggle", target_window=target_window, observation_id=observation_id, cancel_token=cancel_token, confirm_high_risk=confirm_high_risk)


def focus_element(target: str, target_window: str = "", observation_id: str = "", cancel_token: Optional[Any] = None) -> Dict[str, Any]:
    return _execute_uia_action(target, action="focus", target_window=target_window, observation_id=observation_id, cancel_token=cancel_token)


def set_element_value(target: str, value: str, target_window: str = "", observation_id: str = "", cancel_token: Optional[Any] = None, confirm_high_risk: bool = False) -> Dict[str, Any]:
    return _execute_uia_action(target, action="set_value", value=value, target_window=target_window, observation_id=observation_id, cancel_token=cancel_token, confirm_high_risk=confirm_high_risk)


def scroll_container(
    direction: str = "down",
    amount: int = 3,
    *,
    target: str = "",
    target_window: str = "",
    cancel_token: Optional[Any] = None,
) -> Dict[str, Any]:
    """Scrolls a specific accessible container via UIA ScrollPattern or cursor-positioned bounded wheel."""
    if cancel_token is not None and cancel_token.is_cancelled():
        return {"status": "cancelled", "outcome": "cancelled", "error_code": "CANCELLED", "message": "Scroll container cancelled."}

    dir_low = (direction or "down").strip().lower()
    if target.strip():
        chosen, wrapper, _win, err = _revalidate_and_locate_wrapper(target, target_window=target_window, prefer_types=("List", "Tree", "Pane", "Document"))
        if err is not None or chosen is None or wrapper is None:
            return err or {"status": "error", "outcome": "failure", "error_code": "NOT_FOUND", "message": f"Container '{target}' not found."}
        scroll_fn = getattr(wrapper, "scroll", None)
        if callable(scroll_fn):
            try:
                vert = "down" if dir_low == "down" else ("up" if dir_low == "up" else "none")
                horiz = "left" if dir_low == "left" else ("right" if dir_low == "right" else "none")
                for _ in range(max(1, min(int(amount or 3), 10))):
                    scroll_fn(horiz, vert)
                return {"status": "success", "outcome": "success", "verification_status": "verified", "method": "uia_scroll_pattern", "element": chosen, "message": f"Scrolled '{chosen.get('name')}' {dir_low}."}
            except Exception:
                pass
        rect = chosen.get("rect") or []
        cx = (rect[0] + rect[2]) // 2 if len(rect) == 4 else None
        cy = (rect[1] + rect[3]) // 2 if len(rect) == 4 else None
        from automation import input_controller
        return input_controller.scroll_input(dir_low, amount=amount, x=cx, y=cy, expected_window=target_window, cancel_token=cancel_token)

    from automation import input_controller
    return input_controller.scroll_input(dir_low, amount=amount, expected_window=target_window, cancel_token=cancel_token)


def read_element_text(target: str = "", target_window: str = "") -> Dict[str, Any]:
    """Reads text cleanly from an accessible control or aggregates visible dialog/window text safely."""
    live = inspect_window(target_window=target_window, max_elements=60, timeout_sec=1.0)
    if live.get("status") != "success":
        return live
    elements = live.get("elements") or []
    if target.strip():
        found = find_ui_element(target, target_window=target_window)
        if found.get("status") != "success":
            return found
        el = found["element"]
        txt = el.get("value") or el.get("name") or ""
        safe_txt, inj = safety_policy.sanitize_untrusted_text(str(txt), source_name="uia_read")
        return {"status": "success", "outcome": "success", "untrusted": True, "injection_neutralized": inj, "element": el, "text": safe_txt, "message": safe_txt}

    lines = []
    for el in elements:
        t = el.get("value") or el.get("name")
        if t and el.get("control_type") in ("Text", "Edit", "Document", "Button", "TabItem", "ListItem"):
            lines.append(f"[{el.get('control_type')}] {t}")
    joined = "\n".join(lines[:35])
    safe_joined, inj = safety_policy.sanitize_untrusted_text(joined, source_name="uia_dialog_read")
    return {
        "status": "success",
        "outcome": "success",
        "verification_status": "verified",
        "untrusted": True,
        "injection_neutralized": inj,
        "window": live.get("window"),
        "text": safe_joined,
        "elements_count": len(elements),
        "message": f"Read {len(lines[:35])} text/control item(s) from '{(live.get('window') or {}).get('title', 'Active Window')}'.",
    }


def wait_for_element(
    query: str,
    *,
    target_window: str = "",
    timeout_sec: float = 5.0,
    poll_interval: float = 0.25,
    cancel_token: Optional[Any] = None,
) -> Dict[str, Any]:
    """Waits cleanly until an accessible UI element appears or timeout/cancellation triggers."""
    deadline = time.perf_counter() + max(0.3, min(float(timeout_sec), 20.0))
    while time.perf_counter() <= deadline:
        if cancel_token is not None and cancel_token.is_cancelled():
            return {"status": "cancelled", "outcome": "cancelled", "error_code": "CANCELLED", "message": "Cancelled waiting for UI element."}
        res = find_ui_element(query, target_window=target_window)
        if res.get("status") == "success":
            return res
        time.sleep(max(0.05, float(poll_interval)))
    return {"status": "error", "outcome": "failure", "error_code": "TIMEOUT", "verification_status": "failed", "message": f"Element '{query}' did not appear within {timeout_sec:.1f}s."}


def wait_for_ui_change(
    *,
    target_window: str = "",
    timeout_sec: float = 5.0,
    cancel_token: Optional[Any] = None,
) -> Dict[str, Any]:
    """Waits until active HWND, title, or UI element signatures change cleanly."""
    before = inspect_window(target_window=target_window)
    if before.get("status") != "success":
        return before
    before_sig = (
        int((before.get("window") or {}).get("hwnd") or 0),
        str((before.get("window") or {}).get("title") or ""),
        tuple(e.get("element_id") for e in (before.get("elements") or [])[:20]),
    )
    deadline = time.perf_counter() + max(0.3, min(float(timeout_sec), 20.0))
    while time.perf_counter() <= deadline:
        if cancel_token is not None and cancel_token.is_cancelled():
            return {"status": "cancelled", "outcome": "cancelled", "error_code": "CANCELLED", "message": "Cancelled waiting for UI change."}
        time.sleep(0.25)
        now = inspect_window(target_window=target_window)
        if now.get("status") != "success":
            continue
        now_sig = (
            int((now.get("window") or {}).get("hwnd") or 0),
            str((now.get("window") or {}).get("title") or ""),
            tuple(e.get("element_id") for e in (now.get("elements") or [])[:20]),
        )
        if now_sig != before_sig:
            return {
                "status": "success",
                "outcome": "success",
                "verification_status": "verified",
                "window": now.get("window"),
                "count": now.get("count", 0),
                "elements": now.get("elements", []),
                "message": f"Detected UI change in '{(now.get('window') or {}).get('title', 'window')}'.",
            }
    return {"status": "unverified", "outcome": "unverified", "error_code": "TIMEOUT", "verification_status": "failed", "message": f"No UI change observed within {timeout_sec:.1f}s."}
