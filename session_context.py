"""Session working memory and conversational context tracking for IRA 2.0 (Phase 1.5).

Maintains short-lived, thread-safe conversational state across turns without conflating
stale UI/window observations with live truth:
- Last active application and window
- Previously active window
- Last successfully opened file or folder
- Current task / goal and pending clarification prompts
- Recently observed UI elements (invalidated if foreground HWND changes or ages out)
- Recently referenced entities and Chrome profile picker state
"""
from __future__ import annotations

from dataclasses import dataclass, field
import threading
import time
from typing import Any, Dict, List, Optional


@dataclass
class ClarificationState:
    """Represents a pending question or ambiguity awaiting user resolution."""

    kind: str  # "chrome_profile", "app_disambiguation", "folder_disambiguation", "story_topic", "general"
    question: str
    options: List[Dict[str, Any]] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    ttl_sec: float = 90.0

    def is_expired(self) -> bool:
        return (time.time() - self.created_at) > self.ttl_sec


@dataclass
class UIObservation:
    """Cached accessible UI snapshot bound strictly to its window HWND and capture time."""

    window_hwnd: int
    window_title: str
    elements: List[Dict[str, Any]] = field(default_factory=list)
    observed_at: float = field(default_factory=time.time)
    ttl_sec: float = 25.0

    def is_valid_for(self, current_hwnd: int) -> bool:
        if not current_hwnd or self.window_hwnd != current_hwnd:
            return False
        return (time.time() - self.observed_at) <= self.ttl_sec


class WorkingMemory:
    """Thread-safe short-term working memory for conversational grounding and follow-ups."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.last_active_app: Optional[str] = None
        self.last_active_window: Optional[Dict[str, Any]] = None
        self.previous_window: Optional[Dict[str, Any]] = None
        self.last_opened_folder: Optional[str] = None
        self.last_opened_file: Optional[str] = None
        self.last_chrome_profile: Optional[Dict[str, Any]] = None
        self.chrome_profiles_visible: bool = False
        self.active_browser_state: Optional[Dict[str, Any]] = None
        self.last_arrangement: Optional[Dict[str, Any]] = None
        self.current_goal: Optional[str] = None
        self.last_action: Optional[Dict[str, Any]] = None
        self.last_failed_action: Optional[Dict[str, Any]] = None
        self.pending_clarification: Optional[ClarificationState] = None
        self.recent_ui: Optional[UIObservation] = None
        self.recent_entities: List[Dict[str, Any]] = []
        self.last_user_command: str = ""
        self.last_assistant_reply: str = ""
        self.last_intent_kind: Optional[str] = None

    def clear_stale_clarification(self) -> None:
        with self._lock:
            if self.pending_clarification and self.pending_clarification.is_expired():
                self.pending_clarification = None

    def set_pending_clarification(
        self,
        kind: str,
        question: str,
        options: Optional[List[Dict[str, Any]]] = None,
        ttl_sec: float = 90.0,
    ) -> None:
        with self._lock:
            self.pending_clarification = ClarificationState(
                kind=kind,
                question=question,
                options=list(options or []),
                ttl_sec=ttl_sec,
            )

    def pop_pending_clarification(self) -> Optional[ClarificationState]:
        with self._lock:
            self.clear_stale_clarification()
            cl = self.pending_clarification
            self.pending_clarification = None
            return cl

    def record_entity(self, entity_type: str, value: Any, label: str = "") -> None:
        with self._lock:
            entry = {
                "type": entity_type,
                "value": value,
                "label": label or str(value),
                "ts": time.time(),
            }
            self.recent_entities = [
                e for e in self.recent_entities
                if not (e["type"] == entity_type and e["value"] == value)
            ]
            self.recent_entities.insert(0, entry)
            self.recent_entities = self.recent_entities[:12]

    def record_ui_observation(
        self,
        window_hwnd: int,
        window_title: str,
        elements: List[Dict[str, Any]],
        ttl_sec: float = 25.0,
    ) -> None:
        with self._lock:
            self.recent_ui = UIObservation(
                window_hwnd=int(window_hwnd or 0),
                window_title=window_title or "",
                elements=list(elements),
                ttl_sec=ttl_sec,
            )

    def get_valid_ui_elements(self, current_hwnd: int) -> Optional[List[Dict[str, Any]]]:
        """Returns cached UI elements ONLY if still valid for current HWND and not expired."""
        with self._lock:
            if self.recent_ui is None:
                return None
            if not self.recent_ui.is_valid_for(current_hwnd):
                self.recent_ui = None
                return None
            return list(self.recent_ui.elements)

    def invalidate_ui(self) -> None:
        with self._lock:
            self.recent_ui = None

    def update_window_state(self, current_snap: Optional[Dict[str, Any]]) -> None:
        """Tracks current vs previous non-IRA window and invalidates UI cache on HWND change."""
        if not current_snap or not current_snap.get("hwnd"):
            return
        with self._lock:
            cur_hwnd = int(current_snap.get("hwnd") or 0)
            prev_cur = self.last_active_window
            if prev_cur and int(prev_cur.get("hwnd") or 0) != cur_hwnd:
                self.previous_window = dict(prev_cur)
                if self.recent_ui and self.recent_ui.window_hwnd != cur_hwnd:
                    self.recent_ui = None
            self.last_active_window = dict(current_snap)
            proc = str(current_snap.get("process_name") or "").lower()
            if proc and proc not in ("none", "unknown", "error"):
                self.last_active_app = proc.removesuffix(".exe")

    def update_from_tool_result(self, tool_name: str, args: Dict[str, Any], result: Dict[str, Any]) -> None:
        """Synchronizes working memory cleanly from a verified/executed tool call."""
        if not isinstance(result, dict):
            return
        status = str(result.get("status", "")).lower()
        outcome = str(result.get("outcome", "")).lower()
        ok = status == "success" or outcome == "success"

        with self._lock:
            self.last_action = {
                "tool_name": tool_name,
                "args": dict(args or {}),
                "status": status,
                "outcome": outcome,
                "verification_status": result.get("verification_status"),
                "message": result.get("message", ""),
                "ts": time.time(),
            }
            if not ok and status != "cancelled":
                self.last_failed_action = dict(self.last_action)

            if ok:
                if tool_name == "open_application":
                    app_name = result.get("app_name") or args.get("app_name")
                    if app_name:
                        self.last_active_app = str(app_name)
                        self.record_entity("app", app_name)
                    win = result.get("window")
                    if isinstance(win, dict) and win.get("hwnd"):
                        self.update_window_state(win)
                    if result.get("chrome_profile_picker_visible"):
                        self.chrome_profiles_visible = True
                        profiles = result.get("chrome_profiles") or []
                        self.record_entity("chrome_profiles", profiles, "Chrome profile picker")
                        self.set_pending_clarification(
                            "chrome_profile",
                            "Multiple Chrome profiles are available.",
                            options=profiles,
                        )
                    elif result.get("chrome_profile"):
                        self.chrome_profiles_visible = False
                        self.last_chrome_profile = dict(result["chrome_profile"])
                        self.record_entity("chrome_profile", self.last_chrome_profile)

                elif tool_name == "select_chrome_profile":
                    prof = result.get("profile")
                    if isinstance(prof, dict):
                        self.last_chrome_profile = dict(prof)
                        self.chrome_profiles_visible = False
                        self.pending_clarification = None
                        self.last_active_app = "chrome"
                        self.record_entity("chrome_profile", prof, prof.get("display_name") or prof.get("profile_dir", ""))
                    win = result.get("window")
                    if isinstance(win, dict) and win.get("hwnd"):
                        self.update_window_state(win)

                elif tool_name in ("open_user_folder", "open_file_or_folder"):
                    path_val = result.get("path")
                    if path_val:
                        if result.get("is_directory") or tool_name == "open_user_folder":
                            self.last_opened_folder = str(path_val)
                            self.record_entity("folder", str(path_val))
                        else:
                            self.last_opened_file = str(path_val)
                            self.record_entity("file", str(path_val))

                elif tool_name in ("list_directory", "search_local_files"):
                    p = result.get("path") or (result.get("search_roots") or [None])[0]
                    if p:
                        self.last_opened_folder = str(p)
                    latest = result.get("latest")
                    if isinstance(latest, dict) and latest.get("path"):
                        self.last_opened_file = str(latest["path"])
                        self.record_entity("file", str(latest["path"]), latest.get("name", ""))

                elif tool_name in ("window_control", "arrange_windows", "manage_workspace_setup"):
                    win = result.get("window")
                    if isinstance(win, dict) and win.get("hwnd"):
                        self.update_window_state(win)
                    elif result.get("title"):
                        self.record_entity("window", result.get("title"))
                    if isinstance(result.get("arranged"), list):
                        self.last_arrangement = {"arranged": list(result["arranged"]), "ts": time.time()}
                        self.record_entity("arrangement", result.get("arranged"))

                elif tool_name in ("ui_inspect", "understand_screen"):
                    win = result.get("window") or result.get("foreground")
                    elems = result.get("elements") or result.get("ui_elements") or []
                    if isinstance(win, dict) and win.get("hwnd"):
                        self.update_window_state(win)
                        if elems:
                            self.record_ui_observation(int(win["hwnd"]), str(win.get("title") or ""), elems)

                elif tool_name == "browser_control":
                    self.active_browser_state = {
                        "url": result.get("url") or result.get("url_after") or "",
                        "title": result.get("title") or result.get("title_after") or "",
                        "controller": result.get("controller") or "playwright_managed",
                        "ts": time.time(),
                    }
                    if result.get("elements"):
                        self.record_ui_observation(0, self.active_browser_state["title"], result["elements"])

    def resolve_pronoun_target(self, kind: str = "window") -> Optional[str]:
        """Resolves conversational references like 'it', 'that', or 'the folder' to grounded state."""
        with self._lock:
            if kind == "folder":
                return self.last_opened_folder
            if kind == "app":
                return self.last_active_app
            if kind == "file":
                return self.last_opened_file
            if kind == "window":
                if self.last_active_window and self.last_active_window.get("title"):
                    return str(self.last_active_window["title"])
                return self.last_active_app
            return None

    def get_prompt_summary(self) -> str:
        """Builds a compact grounding summary for the LLM system/context message."""
        with self._lock:
            self.clear_stale_clarification()
            parts: List[str] = []
            if self.last_active_app:
                parts.append(f"last_app={self.last_active_app}")
            if self.last_active_window and self.last_active_window.get("title"):
                parts.append(f"last_window='{self.last_active_window['title'][:50]}'")
            if self.last_opened_folder:
                parts.append(f"last_folder='{self.last_opened_folder}'")
            if self.last_chrome_profile:
                parts.append(
                    f"last_chrome_profile='{self.last_chrome_profile.get('display_name') or self.last_chrome_profile.get('profile_dir')}'"
                )
            if self.pending_clarification:
                parts.append(f"pending_question='{self.pending_clarification.kind}: {self.pending_clarification.question}'")
            return "; ".join(parts)
