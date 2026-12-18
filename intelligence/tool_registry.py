"""Hierarchical 10-group ToolRegistry for generalized computer use & dynamic selection (IRA 2.0 Phase 2).

Registers all core Phase 1/1.5 tools alongside new Phase 2 environment, window tiling,
full UIA control, physical mouse/keyboard, perception cascade, and Playwright browser tools
with explicit permission tiers, timeouts, side-effect metadata, and multi-group discovery.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from automation import browser_controller, desktop_controller, environment, input_controller, perception, ui_controller, window_controller
import config
import jarvis_features
import safety_policy
import tools


@dataclass
class ToolSpec:
    name: str
    group: str
    schema: Dict[str, Any]
    callable_fn: Callable[..., Any]
    permission_level: safety_policy.PermissionLevel
    side_effect_class: str  # "none", "desktop_input", "window_state", "browser_dom", "filesystem_read", "persistent_prefs", "system_or_shell"
    timeout_sec: float = 15.0
    cancellable: bool = True
    verification_required: bool = True
    output_contract: str = "ToolResult envelope (status, outcome, verification_status, error_code, message, data)"


_GROUP_NAMES = (
    "application_control",
    "window_management",
    "ui_observation",
    "ui_interaction",
    "mouse_keyboard",
    "browser_control",
    "files_documents",
    "memory_preferences",
    "system_utilities",
    "conversation",
)

# Tool schemas defined ONLY in Phase 2 modules (never bloating tools.py's 20-tool schema contract!)
_PHASE2_SCHEMAS: Dict[str, Dict[str, Any]] = {
    "get_environment_state": {
        "type": "function",
        "function": {
            "name": "get_environment_state",
            "description": "Observes live Windows environment: foreground/previous windows, visible windows, monitors/DPI, cursor, dialogs, browser URL, and UI elements.",
            "parameters": {
                "type": "object",
                "properties": {
                    "include_ui": {"type": "boolean", "description": "Include active window accessible UI controls."},
                    "include_browser": {"type": "boolean", "description": "Include managed browser tab status."},
                },
                "required": [],
            },
        },
    },
    "understand_screen": {
        "type": "function",
        "function": {
            "name": "understand_screen",
            "description": "Cascaded screen understanding: reads Win32/UIA/Browser DOM first, falls back to Windows OCR with boxes, and invokes Moondream only when visual semantics are needed.",
            "parameters": {
                "type": "object",
                "properties": {
                    "question": {"type": "string", "description": "What to determine about the screen or dialog."},
                    "mode": {"type": "string", "enum": ["auto", "structured", "ocr", "vision"], "description": "Perception level mode (defaults to 'auto')."},
                    "target_window": {"type": "string", "description": "Optional window title substring."},
                },
                "required": [],
            },
        },
    },
    "read_screen_ocr": {
        "type": "function",
        "function": {
            "name": "read_screen_ocr",
            "description": "Runs CPU-efficient Windows OCR on the current screen or target window and returns text with screen bounding coordinates.",
            "parameters": {
                "type": "object",
                "properties": {
                    "target_window": {"type": "string", "description": "Optional window title to capture."},
                },
                "required": [],
            },
        },
    },
    "arrange_windows": {
        "type": "function",
        "function": {
            "name": "arrange_windows",
            "description": "Arranges two windows side-by-side (left_app and right_app) or places one window in a screen slot (left/right/top/bottom/maximize/center) across monitors.",
            "parameters": {
                "type": "object",
                "properties": {
                    "left_app": {"type": "string", "description": "App or window title for left half."},
                    "right_app": {"type": "string", "description": "App or window title for right half."},
                    "slot": {"type": "string", "description": "Single-window slot: left, right, top, bottom, center, full."},
                    "target": {"type": "string", "description": "Target app/window when positioning a single window."},
                    "monitor_index": {"type": "integer", "description": "Target monitor index (0 = primary)."},
                },
                "required": [],
            },
        },
    },
    "manage_workspace_setup": {
        "type": "function",
        "function": {
            "name": "manage_workspace_setup",
            "description": "Saves, restores, lists, or deletes user-authorized multi-window workspace arrangements (monitor-relative templates, never storing credentials or private content).",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["save", "restore", "list", "delete"], "description": "Workspace setup operation."},
                    "name": {"type": "string", "description": "Setup name such as 'coding' or 'research'."},
                },
                "required": ["action"],
            },
        },
    },
    "ui_find": {
        "type": "function",
        "function": {
            "name": "ui_find",
            "description": "Finds a specific UI control in the active or named window by name, ordinal, spatial cue ('button on the left', 'option at the bottom'), or automation ID.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Control label or spatial/ordinal reference."},
                    "target_window": {"type": "string", "description": "Optional target window title."},
                    "control_type": {"type": "string", "description": "Optional UIA type (Button, Edit, TabItem, CheckBox, ListItem)."},
                },
                "required": ["query"],
            },
        },
    },
    "ui_select": {
        "type": "function",
        "function": {
            "name": "ui_select",
            "description": "Selects a tab, list item, radio button, or selectable card via Windows UI Automation.",
            "parameters": {
                "type": "object",
                "properties": {
                    "target": {"type": "string", "description": "Target item label or ordinal."},
                    "target_window": {"type": "string", "description": "Optional target window title."},
                },
                "required": ["target"],
            },
        },
    },
    "ui_set_value": {
        "type": "function",
        "function": {
            "name": "ui_set_value",
            "description": "Enters text cleanly into an accessible text field or combo box control via UIA.",
            "parameters": {
                "type": "object",
                "properties": {
                    "target": {"type": "string", "description": "Text field label or reference."},
                    "value": {"type": "string", "description": "Text value to enter."},
                    "target_window": {"type": "string", "description": "Optional target window."},
                },
                "required": ["target", "value"],
            },
        },
    },
    "ui_toggle": {
        "type": "function",
        "function": {
            "name": "ui_toggle",
            "description": "Toggles a checkbox or toggle switch control via Windows UI Automation.",
            "parameters": {
                "type": "object",
                "properties": {
                    "target": {"type": "string", "description": "Checkbox/switch label."},
                    "target_window": {"type": "string", "description": "Optional window title."},
                },
                "required": ["target"],
            },
        },
    },
    "ui_expand": {
        "type": "function",
        "function": {
            "name": "ui_expand",
            "description": "Expands a dropdown, combo box, menu, or tree item via UIA.",
            "parameters": {
                "type": "object",
                "properties": {
                    "target": {"type": "string", "description": "Control label."},
                    "target_window": {"type": "string", "description": "Optional window title."},
                },
                "required": ["target"],
            },
        },
    },
    "ui_collapse": {
        "type": "function",
        "function": {
            "name": "ui_collapse",
            "description": "Collapses an expanded menu, dropdown, or tree node via UIA.",
            "parameters": {
                "type": "object",
                "properties": {
                    "target": {"type": "string", "description": "Control label."},
                    "target_window": {"type": "string", "description": "Optional window title."},
                },
                "required": ["target"],
            },
        },
    },
    "ui_scroll": {
        "type": "function",
        "function": {
            "name": "ui_scroll",
            "description": "Scrolls the active window or a specific scrollable container up, down, left, or right.",
            "parameters": {
                "type": "object",
                "properties": {
                    "direction": {"type": "string", "enum": ["up", "down", "left", "right"], "description": "Scroll direction."},
                    "amount": {"type": "integer", "description": "Number of scroll steps (1-30, default 3)."},
                    "target": {"type": "string", "description": "Optional scrollable container label."},
                    "target_window": {"type": "string", "description": "Optional window title."},
                },
                "required": ["direction"],
            },
        },
    },
    "ui_read_text": {
        "type": "function",
        "function": {
            "name": "ui_read_text",
            "description": "Reads visible accessible text from a control or dialog window via Windows UI Automation.",
            "parameters": {
                "type": "object",
                "properties": {
                    "target": {"type": "string", "description": "Optional control label; leave empty to read dialog text."},
                    "target_window": {"type": "string", "description": "Optional window title."},
                },
                "required": [],
            },
        },
    },
    "ui_wait": {
        "type": "function",
        "function": {
            "name": "ui_wait",
            "description": "Waits for a UI element to appear or for the UI interface to change within timeout.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Element label to wait for (leave empty to wait for any UI change)."},
                    "target_window": {"type": "string", "description": "Optional window title."},
                    "timeout_sec": {"type": "number", "description": "Timeout seconds (default 5)."},
                },
                "required": [],
            },
        },
    },
    "mouse_move": {
        "type": "function",
        "function": {
            "name": "mouse_move",
            "description": "Moves cursor to absolute screen (x, y) or relative offset (dx, dy).",
            "parameters": {
                "type": "object",
                "properties": {
                    "x": {"type": "integer", "description": "Absolute X coordinate."},
                    "y": {"type": "integer", "description": "Absolute Y coordinate."},
                    "dx": {"type": "integer", "description": "Relative horizontal offset in pixels (negative = left)."},
                    "dy": {"type": "integer", "description": "Relative vertical offset in pixels (negative = up)."},
                    "relative": {"type": "boolean", "description": "Move relative to current cursor position."},
                },
                "required": [],
            },
        },
    },
    "mouse_click": {
        "type": "function",
        "function": {
            "name": "mouse_click",
            "description": "Clicks mouse left, right, or middle button (or double-clicks) at current cursor or given (x, y).",
            "parameters": {
                "type": "object",
                "properties": {
                    "x": {"type": "integer", "description": "Optional X coordinate."},
                    "y": {"type": "integer", "description": "Optional Y coordinate."},
                    "button": {"type": "string", "enum": ["left", "right", "middle"], "description": "Mouse button (default 'left')."},
                    "clicks": {"type": "integer", "description": "Number of clicks (1 or 2 for double-click)."},
                    "expected_window": {"type": "string", "description": "Optional window title/app to verify before clicking."},
                },
                "required": [],
            },
        },
    },
    "mouse_drag": {
        "type": "function",
        "function": {
            "name": "mouse_drag",
            "description": "Drags from (start_x, start_y) to (end_x, end_y) with guaranteed button release.",
            "parameters": {
                "type": "object",
                "properties": {
                    "start_x": {"type": "integer"},
                    "start_y": {"type": "integer"},
                    "end_x": {"type": "integer"},
                    "end_y": {"type": "integer"},
                },
                "required": ["start_x", "start_y", "end_x", "end_y"],
            },
        },
    },
    "get_cursor_position": {
        "type": "function",
        "function": {
            "name": "get_cursor_position",
            "description": "Returns current mouse cursor coordinates and active monitor index.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    "type_unicode_text": {
        "type": "function",
        "function": {
            "name": "type_unicode_text",
            "description": "Types full Unicode text (accented characters, symbols, multilingual scripts, newlines) after foreground verification.",
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {"type": "string", "description": "Unicode text to type."},
                    "expected_window": {"type": "string", "description": "Expected foreground window before typing."},
                },
                "required": ["text"],
            },
        },
    },
    "keyboard_action": {
        "type": "function",
        "function": {
            "name": "keyboard_action",
            "description": "Presses, holds, or releases individual keys or shortcuts (e.g. ['enter'], ['ctrl', 'a']) after foreground verification.",
            "parameters": {
                "type": "object",
                "properties": {
                    "keys": {"type": "array", "items": {"type": "string"}, "description": "Keys to act on."},
                    "mode": {"type": "string", "enum": ["press", "hold", "release", "release_all"], "description": "Key action mode."},
                    "expected_window": {"type": "string", "description": "Optional target window check."},
                },
                "required": ["keys"],
            },
        },
    },
    "browser_control": {
        "type": "function",
        "function": {
            "name": "browser_control",
            "description": (
                "Controls IRA's persistent Playwright browser session: open/navigate URL, search (google/youtube/duckduckgo), "
                "new_tab, list_tabs, switch_tab ('previous'/index/title), close_tab, back, forward, refresh, inspect (DOM elements), "
                "read (page text), scroll (up/down), click ('the second result', label, ref_id), fill text field, select_option, wait, "
                "and pause_media/play_media."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": [
                            "open", "navigate", "search", "new_tab", "list_tabs", "switch_tab", "close_tab",
                            "back", "forward", "refresh", "inspect", "read", "scroll", "click", "fill",
                            "select_option", "wait", "pause_media", "play_media", "toggle_media",
                        ],
                    },
                    "url": {"type": "string", "description": "Target URL when opening/navigating/opening tab."},
                    "query": {"type": "string", "description": "Search query when action='search' or waiting."},
                    "target": {"type": "string", "description": "Element ref/label/ordinal ('the second result', 'search', 'submit'), or tab target ('previous', '2')."},
                    "text": {"type": "string", "description": "Text to enter when action='fill' or option when action='select_option'."},
                    "site": {"type": "string", "description": "Search site for action='search': 'google', 'youtube', 'duckduckgo', 'bing'."},
                    "direction": {"type": "string", "enum": ["up", "down"], "description": "Scroll direction."},
                    "amount": {"type": "integer", "description": "Scroll pixels (default 450)."},
                    "submit": {"type": "boolean", "description": "Press Enter after filling input (default true)."},
                },
                "required": ["action"],
            },
        },
    },
}


class HierarchicalToolRegistry:
    """Manages hierarchical, group-discoverable tools with full typed policies."""

    def __init__(self):
        self._specs: Dict[str, ToolSpec] = {}
        self._groups: Dict[str, List[str]] = {g: [] for g in _GROUP_NAMES}
        self._register_defaults()

    def register(self, spec: ToolSpec, *, priority: bool = False) -> None:
        self._specs[spec.name] = spec
        if spec.group not in self._groups:
            self._groups[spec.group] = []
        if spec.name in self._groups[spec.group]:
            self._groups[spec.group].remove(spec.name)
        if priority:
            self._groups[spec.group].insert(0, spec.name)
        else:
            self._groups[spec.group].append(spec.name)

    def has_tool(self, name: str) -> bool:
        return name in self._specs

    def get_spec(self, name: str) -> Optional[ToolSpec]:
        return self._specs.get(name)

    def get_callable(self, name: str) -> Optional[Callable[..., Any]]:
        sp = self._specs.get(name)
        return sp.callable_fn if sp else None

    def all_schemas(self) -> List[Dict[str, Any]]:
        return [s.schema for s in self._specs.values()]

    def list_groups_summary(self) -> Dict[str, List[str]]:
        return {g: list(names) for g, names in self._groups.items()}

    def _register_defaults(self) -> None:
        core_schemas = {t["function"]["name"]: t for t in (list(tools.TOOLS_SCHEMA) + list(jarvis_features.JARVIS_TOOLS_SCHEMA))}
        core_funcs = {**tools.AVAILABLE_FUNCTIONS, **jarvis_features.JARVIS_FUNCTIONS}
        policy = safety_policy.PermissionPolicy()

        group_assign: Dict[str, Tuple[str, str, float]] = {
            # (group, side_effect_class, timeout)
            "open_application": ("application_control", "window_state", 15.0),
            "close_application": ("application_control", "destructive_or_shell", 15.0),
            "window_control": ("window_management", "window_state", 15.0),
            "get_active_window_info": ("window_management", "none", 8.0),
            "ui_inspect": ("ui_observation", "none", 10.0),
            "analyze_screen": ("ui_observation", "none", float(getattr(config, "VISION_TIMEOUT_SEC", 25.0))),
            "ui_click": ("ui_interaction", "desktop_input", 15.0),
            "select_chrome_profile": ("browser_control", "window_state", 15.0),
            "type_text": ("mouse_keyboard", "desktop_input", 15.0),
            "press_hotkey": ("mouse_keyboard", "desktop_input", 15.0),
            "google_search": ("browser_control", "browser_dom", 12.0),
            "play_youtube_video": ("browser_control", "browser_dom", 15.0),
            "web_research": ("browser_control", "none", 18.0),
            "read_webpage": ("browser_control", "none", 18.0),
            "open_user_folder": ("files_documents", "window_state", 12.0),
            "open_file_or_folder": ("files_documents", "window_state", 12.0),
            "list_directory": ("files_documents", "filesystem_read", 10.0),
            "search_local_files": ("files_documents", "filesystem_read", 12.0),
            "read_file_contents": ("files_documents", "filesystem_read", 10.0),
            "read_clipboard": ("files_documents", "none", 8.0),
            "write_clipboard": ("files_documents", "desktop_input", 8.0),
            "manage_preferences": ("memory_preferences", "persistent_prefs", 10.0),
            "save_memory": ("memory_preferences", "persistent_prefs", 10.0),
            "recall_memory": ("memory_preferences", "none", 10.0),
            "manage_todo": ("memory_preferences", "persistent_prefs", 10.0),
            "set_timer_or_reminder": ("memory_preferences", "persistent_prefs", 10.0),
            "list_reminders": ("memory_preferences", "none", 10.0),
            "cancel_reminder": ("memory_preferences", "persistent_prefs", 10.0),
            "get_system_status": ("system_utilities", "none", 8.0),
            "system_control": ("system_utilities", "window_state", 10.0),
            "calculate_expression": ("system_utilities", "none", 6.0),
            "get_weather": ("system_utilities", "none", 12.0),
            "get_daily_briefing": ("system_utilities", "none", 15.0),
            "run_terminal_command": ("system_utilities", "destructive_or_shell", 20.0),
        }

        for name, schema in core_schemas.items():
            fn = core_funcs.get(name)
            if not fn:
                continue
            grp, se, to = group_assign.get(name, ("system_utilities", "none", 15.0))
            self.register(
                ToolSpec(
                    name=name,
                    group=grp,
                    schema=schema,
                    callable_fn=fn,
                    permission_level=policy.classify_tool(name, {}),
                    side_effect_class=se,
                    timeout_sec=to,
                    verification_required=(se != "none"),
                )
            )

        # Register modular Phase 2 functions cleanly
        def _ui_wait_fn(query: str = "", target_window: str = "", timeout_sec: float = 5.0, cancel_token: Optional[Any] = None) -> Dict[str, Any]:
            if query and query.strip():
                return ui_controller.wait_for_element(query, target_window=target_window, timeout_sec=timeout_sec, cancel_token=cancel_token)
            return ui_controller.wait_for_ui_change(target_window=target_window, timeout_sec=timeout_sec, cancel_token=cancel_token)

        phase2_bindings: List[Tuple[str, str, Callable[..., Any], safety_policy.PermissionLevel, str, float]] = [
            ("get_environment_state", "ui_observation", environment.get_environment_state, safety_policy.PermissionLevel.READ_ONLY, "none", 8.0),
            ("understand_screen", "ui_observation", perception.understand_screen, safety_policy.PermissionLevel.READ_ONLY, "none", 26.0),
            ("read_screen_ocr", "ui_observation", perception.read_screen_ocr, safety_policy.PermissionLevel.READ_ONLY, "none", 12.0),
            ("arrange_windows", "window_management", window_controller.arrange_windows, safety_policy.PermissionLevel.REVERSIBLE_DESKTOP, "window_state", 18.0),
            ("manage_workspace_setup", "window_management", window_controller.manage_workspace_setup, safety_policy.PermissionLevel.REVERSIBLE_DESKTOP, "window_state", 20.0),
            ("ui_find", "ui_observation", ui_controller.find_ui_element, safety_policy.PermissionLevel.READ_ONLY, "none", 10.0),
            ("ui_select", "ui_interaction", ui_controller.select_element, safety_policy.PermissionLevel.REVERSIBLE_DESKTOP, "desktop_input", 15.0),
            ("ui_set_value", "ui_interaction", ui_controller.set_element_value, safety_policy.PermissionLevel.REVERSIBLE_DESKTOP, "desktop_input", 15.0),
            ("ui_toggle", "ui_interaction", ui_controller.toggle_element, safety_policy.PermissionLevel.REVERSIBLE_DESKTOP, "desktop_input", 15.0),
            ("ui_expand", "ui_interaction", ui_controller.expand_element, safety_policy.PermissionLevel.REVERSIBLE_DESKTOP, "desktop_input", 15.0),
            ("ui_collapse", "ui_interaction", ui_controller.collapse_element, safety_policy.PermissionLevel.REVERSIBLE_DESKTOP, "desktop_input", 15.0),
            ("ui_scroll", "ui_interaction", ui_controller.scroll_container, safety_policy.PermissionLevel.REVERSIBLE_DESKTOP, "desktop_input", 12.0),
            ("ui_read_text", "ui_observation", ui_controller.read_element_text, safety_policy.PermissionLevel.READ_ONLY, "none", 10.0),
            ("ui_wait", "ui_observation", _ui_wait_fn, safety_policy.PermissionLevel.READ_ONLY, "none", 22.0),
            ("mouse_move", "mouse_keyboard", input_controller.move_cursor, safety_policy.PermissionLevel.REVERSIBLE_DESKTOP, "desktop_input", 10.0),
            ("mouse_click", "mouse_keyboard", input_controller.click_mouse, safety_policy.PermissionLevel.REVERSIBLE_DESKTOP, "desktop_input", 12.0),
            ("mouse_drag", "mouse_keyboard", input_controller.drag_and_drop, safety_policy.PermissionLevel.REVERSIBLE_DESKTOP, "desktop_input", 15.0),
            ("get_cursor_position", "mouse_keyboard", input_controller.get_cursor_position, safety_policy.PermissionLevel.READ_ONLY, "none", 6.0),
            ("type_unicode_text", "mouse_keyboard", input_controller.type_unicode_text, safety_policy.PermissionLevel.REVERSIBLE_DESKTOP, "desktop_input", 15.0),
            ("keyboard_action", "mouse_keyboard", input_controller.keyboard_action, safety_policy.PermissionLevel.REVERSIBLE_DESKTOP, "desktop_input", 12.0),
            ("browser_control", "browser_control", browser_controller.browser_control, safety_policy.PermissionLevel.REVERSIBLE_DESKTOP, "browser_dom", 24.0),
        ]
        _PRIORITY_UNIFIED = {
            "browser_control", "arrange_windows", "manage_workspace_setup",
            "get_environment_state", "understand_screen", "read_screen_ocr",
            "ui_find", "ui_select", "mouse_click", "type_unicode_text", "keyboard_action",
        }
        for nm, grp, fn, perm, se, to in phase2_bindings:
            self.register(
                ToolSpec(
                    name=nm,
                    group=grp,
                    schema=_PHASE2_SCHEMAS[nm],
                    callable_fn=fn,
                    permission_level=perm,
                    side_effect_class=se,
                    timeout_sec=to,
                    verification_required=(se != "none"),
                ),
                priority=(nm in _PRIORITY_UNIFIED),
            )

    def select_tools_for_objective(
        self,
        query_text: str,
        *,
        primary_nlu_group: Optional[str] = None,
        extra_groups: Optional[List[str]] = None,
        active_browser: bool = False,
        max_tools: int = 18,
    ) -> List[Dict[str, Any]]:
        """Dynamically selects candidate tools across one or more capability groups for 3B models."""
        low = f" {(query_text or '').lower()} "
        selected_groups: List[str] = []

        # Map Phase 1.5 coarse NLU group to Phase 2 fine groups cleanly
        coarse_map = {
            "window_app": ["application_control", "window_management", "mouse_keyboard", "ui_observation"],
            "files": ["files_documents", "application_control", "window_management"],
            "ui_chrome": ["ui_observation", "ui_interaction", "browser_control", "window_management"],
            "memory_prefs": ["memory_preferences", "window_management"],
            "web_media": ["browser_control", "ui_observation"],
            "system": ["ui_observation", "system_utilities", "window_management"],
        }
        if primary_nlu_group in coarse_map:
            selected_groups.extend(coarse_map[primary_nlu_group])

        keyword_groups = [
            (("youtube", "tab", "website", "url", "browser", "search", "google", "back", "forward", "refresh", "reload", "video", "media", "result", "dropdown", "link", "pause", "resume", "webpage"), "browser_control"),
            (("arrange", "side by side", "left", "right", "half", "layout", "setup", "maximize", "minimize", "workspace", "restore", "switch", "window", "monitor", "tile", "snap"), "window_management"),
            (("open ", "launch ", "start ", "close ", "notepad", "edge", "chrome", "firefox", "settings", "explorer", "code"), "application_control"),
            (("click", "hit ", "submit", "dismiss", "cancel", "button", "checkbox", "radio", "select", "toggle", "expand", "collapse", "dialog", "popup", "alert", "tab", "option", "available", "control", "dropdown", "bottom"), "ui_interaction"),
            (("what am i looking at", "looking at", "on my screen", "error message", "ocr", "read text", "dialog", "popup", "alert", "settings button", "where is", "what options", "what application", "observe"), "ui_observation"),
            (("mouse", "cursor", "scroll", "drag", "double-click", "double click", "right-click", "right click", "unicode", "type ", "press ", "enter", "hotkey", "alt+f4", "win+r", "key"), "mouse_keyboard"),
            (("folder", "file", "pdf", "downloads", "desktop", "documents", "clipboard", "read ", "notes"), "files_documents"),
            (("remember", "preference", "coding setup", "remind", "timer", "todo", "forget", "workspace"), "memory_preferences"),
            (("cpu", "ram", "battery", "volume", "mute", "weather", "calculate", "briefing", "system", "shell", "terminal", "command"), "system_utilities"),
        ]
        for kws, grp in keyword_groups:
            if any(k in low for k in kws) and grp not in selected_groups:
                selected_groups.append(grp)

        if active_browser and "browser_control" not in selected_groups:
            selected_groups.insert(0, "browser_control")

        for eg in (extra_groups or []):
            if eg not in selected_groups:
                selected_groups.append(eg)

        if not selected_groups:
            selected_groups = ["application_control", "window_management", "ui_observation", "browser_control", "files_documents"]

        # Round-robin across selected capability groups so unified cross-domain tools
        # (browser_control, arrange_windows, mouse_click, etc.) are never crowded out of max_tools.
        chosen_names: List[str] = ["get_environment_state", "understand_screen"]
        chosen_names = [nm for nm in chosen_names if nm in self._specs]
        group_lists = [list(self._groups.get(g, [])) for g in selected_groups if self._groups.get(g)]
        idx = 0
        while len(chosen_names) < max_tools:
            progressed = False
            for gl in group_lists:
                if idx < len(gl):
                    nm = gl[idx]
                    if nm not in chosen_names:
                        chosen_names.append(nm)
                    progressed = True
                    if len(chosen_names) >= max_tools:
                        break
            if not progressed:
                break
            idx += 1

        return [self._specs[nm].schema for nm in chosen_names[:max_tools]]


_DEFAULT_REGISTRY: Optional[HierarchicalToolRegistry] = None


def get_tool_registry() -> HierarchicalToolRegistry:
    global _DEFAULT_REGISTRY
    if _DEFAULT_REGISTRY is None:
        _DEFAULT_REGISTRY = HierarchicalToolRegistry()
    return _DEFAULT_REGISTRY
