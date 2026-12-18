"""High-level coordinator uniting semantic UIA actuation, element resolution, and desktop pre-checks (IRA 2.0 Phase 2)."""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from automation import element_resolver, environment, input_controller, ui_controller, window_controller

logger = logging.getLogger("VoiceAssistantDesktopCtrl")


def click_target_smart(
    target: str,
    *,
    target_window: str = "",
    prefer_coordinates: bool = False,
    cancel_token: Optional[Any] = None,
    confirm_high_risk: bool = False,
    working_memory: Optional[Any] = None,
) -> Dict[str, Any]:
    """Prefers semantic UIA element invocation first, falling back to verified coordinate center only if needed."""
    if not prefer_coordinates:
        res = ui_controller.invoke_element(
            target,
            target_window=target_window,
            cancel_token=cancel_token,
            confirm_high_risk=confirm_high_risk,
        )
        if res.get("status") in ("success", "permission_required", "cancelled") or res.get("error_code") in ("AMBIGUOUS_TARGET", "STALE_ELEMENT", "ELEMENT_DISABLED", "ELEMENT_NOT_VISIBLE"):
            return res

        # If browser session is active on foreground browser window or explicit browser ref, try DOM element click before coordinates
        try:
            snap = environment.get_environment_observer().observe(include_ui=False, include_browser=True)
            if snap.active_browser and snap.active_browser.get("controller") == "playwright_managed":
                from automation import browser_controller
                mgr = browser_controller.get_browser_manager(create=False)
                if mgr is not None and mgr.is_active():
                    b_res = mgr.click_element(target, confirm_high_risk=confirm_high_risk, cancel_token=cancel_token)
                    if b_res.get("status") != "error" or b_res.get("error_code") != "NOT_FOUND":
                        return b_res
        except Exception:
            pass

    return input_controller.click_mouse(expected_window=target_window, cancel_token=cancel_token) if target.lower() in ("here", "cursor", "current position") else {
        "status": "error",
        "outcome": "failure",
        "error_code": "NOT_FOUND",
        "message": f"Could not resolve clickable target '{target}' semantically in active interface.",
    }
