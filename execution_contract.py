"""Structured tool execution contract, argument validation, and concurrency classification.

Eliminates ad-hoc return dicts and brittle string-matching ("error" in output) by
normalizing every tool outcome to a typed schema and separating read-only concurrent
tools from state-mutating desktop tools that must run strictly sequentially.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import json
import threading
from typing import Any, Dict, List, Optional, Tuple


class ToolOutcome(str, Enum):
    """Canonical semantic execution outcomes across all IRA tools."""

    SUCCESS = "success"
    FAILURE = "failure"
    CANCELLED = "cancelled"
    PARTIAL = "partial"
    UNVERIFIED = "unverified"
    PERMISSION_REQUIRED = "permission_required"


class VerificationStatus(str, Enum):
    """Verification state of a tool's environmental postconditions."""

    VERIFIED = "verified"
    UNVERIFIED = "unverified"
    PARTIAL = "partial"
    FAILED = "failed"
    NOT_APPLICABLE = "not_applicable"


# Mapping from legacy tool `status` values to canonical ToolOutcome.
_STATUS_TO_OUTCOME: Dict[str, ToolOutcome] = {
    "success": ToolOutcome.SUCCESS,
    "ok": ToolOutcome.SUCCESS,
    "error": ToolOutcome.FAILURE,
    "failure": ToolOutcome.FAILURE,
    "cancelled": ToolOutcome.CANCELLED,
    "canceled": ToolOutcome.CANCELLED,
    "partial": ToolOutcome.PARTIAL,
    "unverified": ToolOutcome.UNVERIFIED,
    "denied": ToolOutcome.PERMISSION_REQUIRED,
    "permission_required": ToolOutcome.PERMISSION_REQUIRED,
}

# Mapping from canonical ToolOutcome back to backward-compatible dict `status`.
_OUTCOME_TO_STATUS: Dict[ToolOutcome, str] = {
    ToolOutcome.SUCCESS: "success",
    ToolOutcome.FAILURE: "error",
    ToolOutcome.CANCELLED: "cancelled",
    ToolOutcome.PARTIAL: "partial",
    ToolOutcome.UNVERIFIED: "unverified",
    ToolOutcome.PERMISSION_REQUIRED: "denied",
}

# Error codes considered potentially recoverable via revised arguments / retries.
_RETRYABLE_ERROR_CODES = {
    "INVALID_ARGUMENTS",
    "MISSING_REQUIRED_PARAM",
    "VALIDATION_ERROR",
    "NOT_FOUND",
    "TARGET_NOT_FOUND",
    "AMBIGUOUS_TARGET",
    "WINDOW_NOT_FOUND",
    "VERIFICATION_FAILED",
    "TIMEOUT",
    "NETWORK_ERROR",
}

# Error codes that must never trigger automatic blind retries.
_NON_RETRYABLE_ERROR_CODES = {
    "UNKNOWN_TOOL",
    "CANCELLED",
    "PERMISSION_DENIED",
    "CONFIRMATION_REQUIRED",
    "DISABLED_BY_POLICY",
    "UNSAFE_COMMAND",
    "UNSUPPORTED_OPERATION",
}

# Keys treated as contract envelope metadata rather than domain payload `data`.
_ENVELOPE_KEYS = {
    "tool_name",
    "status",
    "outcome",
    "data",
    "error_code",
    "message",
    "verification_status",
    "retryable",
    "duration_ms",
    "task_id",
    "untrusted",
}

# Read-only tools that do not mutate desktop, focus, keyboard, clipboard, or browser state.
READ_ONLY_CONCURRENT_TOOLS = {
    "get_system_status",
    "get_active_window_info",
    "search_local_files",
    "find_files",
    "find_latest_file",
    "list_directory",
    "read_file_contents",
    "read_clipboard",
    "recall_memory",
    "list_reminders",
    "get_weather",
    "get_daily_briefing",
    "calculate_expression",
    "web_research",
    "read_webpage",
    "resolve_application",
    "verify_window",
    "ui_inspect",
    "get_environment_state",
    "understand_screen",
    "read_screen_ocr",
    "ui_find",
    "ui_read_text",
    "ui_wait",
    "get_cursor_position",
}

# Global re-entrant lock protecting serialized desktop/keyboard/clipboard/window mutations.
_DESKTOP_STATE_LOCK = threading.RLock()


def get_desktop_state_lock() -> threading.RLock:
    """Returns the shared lock for state-mutating desktop automation tools."""
    return _DESKTOP_STATE_LOCK


def is_tool_stateful(tool_name: str, args: Optional[Dict[str, Any]] = None) -> bool:
    """Determines whether a tool call mutates desktop/window/keyboard/OS/persistent state."""
    a = args or {}
    if tool_name == "window_control":
        action = str(a.get("action", "")).strip().lower()
        return action != "list"
    if tool_name == "manage_preferences":
        action = str(a.get("action", "")).strip().lower()
        return action not in ("", "list", "get", "summary")
    if tool_name == "manage_workspace_setup":
        action = str(a.get("action", "")).strip().lower()
        return action not in ("", "list")
    if tool_name == "browser_control":
        action = str(a.get("action", "")).strip().lower()
        return action not in ("list_tabs", "tabs", "inspect", "inspect_dom", "read", "read_text", "extract_text", "wait")
    return tool_name not in READ_ONLY_CONCURRENT_TOOLS


def batch_requires_serialization(parsed_calls: List[Tuple[str, Dict[str, Any]]]) -> bool:
    """Returns True if any call in a model batch shares mutable desktop/OS state.

    Per Phase 1 Task 3, independent read-only operations may run concurrently, whereas
    any state-changing desktop/keyboard/window/clipboard/browser operation forces serialized execution.
    """
    if len(parsed_calls) <= 1:
        return True
    return any(is_tool_stateful(name, args) for name, args in parsed_calls)


@dataclass
class ToolResult:
    """Validated structured execution envelope for every IRA tool invocation."""

    tool_name: str
    status: str
    outcome: ToolOutcome
    data: Dict[str, Any] = field(default_factory=dict)
    error_code: Optional[str] = None
    message: str = ""
    verification_status: str = VerificationStatus.NOT_APPLICABLE.value
    retryable: bool = False
    duration_ms: float = 0.0
    task_id: Optional[str] = None
    untrusted: bool = False

    def to_dict(self, extra_legacy: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Serializes the structured contract while preserving legacy payload keys cleanly."""
        out: Dict[str, Any] = {}
        if isinstance(extra_legacy, dict):
            for k, v in extra_legacy.items():
                if k not in _ENVELOPE_KEYS:
                    out[k] = v
        out.update(
            {
                "tool_name": self.tool_name,
                "status": self.status,
                "outcome": self.outcome.value,
                "data": dict(self.data),
                "error_code": self.error_code,
                "message": self.message,
                "verification_status": self.verification_status,
                "retryable": self.retryable,
                "duration_ms": round(float(self.duration_ms), 2),
                "task_id": self.task_id,
                "untrusted": bool(self.untrusted),
            }
        )
        return out


def make_tool_result(
    tool_name: str,
    *,
    outcome: ToolOutcome,
    message: str,
    data: Optional[Dict[str, Any]] = None,
    error_code: Optional[str] = None,
    verification_status: VerificationStatus | str = VerificationStatus.NOT_APPLICABLE,
    retryable: Optional[bool] = None,
    duration_ms: float = 0.0,
    task_id: Optional[str] = None,
    status_override: Optional[str] = None,
    untrusted: bool = False,
    legacy_fields: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Constructs a validated ToolResult dict conforming to the Phase-1 execution contract."""
    v_str = (
        verification_status.value
        if isinstance(verification_status, VerificationStatus)
        else str(verification_status)
    )
    if retryable is None:
        if outcome in (ToolOutcome.SUCCESS, ToolOutcome.CANCELLED, ToolOutcome.PERMISSION_REQUIRED):
            retryable = False
        elif error_code in _NON_RETRYABLE_ERROR_CODES:
            retryable = False
        elif error_code in _RETRYABLE_ERROR_CODES:
            retryable = True
        else:
            retryable = outcome in (ToolOutcome.FAILURE, ToolOutcome.UNVERIFIED)

    compat_status = status_override or _OUTCOME_TO_STATUS[outcome]
    tr = ToolResult(
        tool_name=tool_name,
        status=compat_status,
        outcome=outcome,
        data=dict(data or {}),
        error_code=error_code,
        message=message,
        verification_status=v_str,
        retryable=bool(retryable),
        duration_ms=float(duration_ms),
        task_id=task_id,
        untrusted=untrusted,
    )
    return tr.to_dict(extra_legacy=legacy_fields)


def normalize_tool_result(
    tool_name: str,
    raw_result: Any,
    *,
    duration_ms: float = 0.0,
    task_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Normalizes legacy or raw tool outputs into a compliant structured contract dict."""
    if not isinstance(raw_result, dict):
        return make_tool_result(
            tool_name,
            outcome=ToolOutcome.SUCCESS,
            message=str(raw_result) if raw_result is not None else "Completed.",
            data={"value": raw_result},
            verification_status=VerificationStatus.NOT_APPLICABLE,
            duration_ms=duration_ms,
            task_id=task_id,
        )

    raw_status = str(raw_result.get("status", "")).strip().lower()
    raw_outcome = str(raw_result.get("outcome", "")).strip().lower()

    if raw_outcome in _STATUS_TO_OUTCOME:
        outcome = _STATUS_TO_OUTCOME[raw_outcome]
    elif raw_status in _STATUS_TO_OUTCOME:
        outcome = _STATUS_TO_OUTCOME[raw_status]
    else:
        outcome = ToolOutcome.SUCCESS

    error_code = raw_result.get("error_code")
    if outcome == ToolOutcome.PERMISSION_REQUIRED and not error_code:
        error_code = "CONFIRMATION_REQUIRED" if raw_status == "permission_required" else "PERMISSION_DENIED"
    elif outcome == ToolOutcome.CANCELLED and not error_code:
        error_code = "CANCELLED"
    elif outcome == ToolOutcome.UNVERIFIED and not error_code:
        error_code = "VERIFICATION_FAILED"
    elif outcome == ToolOutcome.FAILURE and not error_code:
        error_code = "EXECUTION_ERROR"

    v_status = raw_result.get("verification_status")
    if not v_status:
        if outcome == ToolOutcome.SUCCESS:
            v_status = VerificationStatus.VERIFIED.value
        elif outcome == ToolOutcome.PARTIAL:
            v_status = VerificationStatus.PARTIAL.value
        elif outcome == ToolOutcome.UNVERIFIED:
            v_status = VerificationStatus.FAILED.value
        else:
            v_status = VerificationStatus.NOT_APPLICABLE.value

    payload_data = dict(raw_result.get("data")) if isinstance(raw_result.get("data"), dict) else {}
    for k, v in raw_result.items():
        if k not in _ENVELOPE_KEYS and k not in payload_data:
            payload_data[k] = v

    message = str(raw_result.get("message") or raw_result.get("summary") or "")
    if not message:
        message = f"{tool_name} {outcome.value}."

    retryable_val = raw_result.get("retryable")
    retryable = bool(retryable_val) if isinstance(retryable_val, bool) else None

    compat_status = raw_status if raw_status in _STATUS_TO_OUTCOME else _OUTCOME_TO_STATUS[outcome]

    return make_tool_result(
        tool_name,
        outcome=outcome,
        message=message,
        data=payload_data,
        error_code=error_code,
        verification_status=v_status,
        retryable=retryable,
        duration_ms=duration_ms or float(raw_result.get("duration_ms", 0.0) or 0.0),
        task_id=task_id or raw_result.get("task_id"),
        status_override=compat_status,
        untrusted=bool(raw_result.get("untrusted", False)),
        legacy_fields=raw_result,
    )


def is_retry_eligible(result: Any) -> bool:
    """Structured retry predicate. Never relies on `'error' in text.lower()`."""
    if not isinstance(result, dict):
        return False

    outcome_raw = str(result.get("outcome") or "").strip().lower()
    status_raw = str(result.get("status") or "").strip().lower()
    if outcome_raw in ("cancelled", "permission_required", "success"):
        return False
    if status_raw in ("cancelled", "denied", "permission_required"):
        return False

    is_fail_state = outcome_raw in ("failure", "unverified") or status_raw in ("error", "failure", "unverified")
    if not is_fail_state:
        return False

    if "retryable" in result:
        return bool(result["retryable"])

    err_code = result.get("error_code")
    if err_code in _NON_RETRYABLE_ERROR_CODES:
        return False
    return True


def validate_tool_arguments(
    tool_name: str,
    raw_arguments: Any,
    tool_def: Optional[Dict[str, Any]] = None,
) -> Tuple[bool, Dict[str, Any], Optional[str], Optional[str]]:
    """Parses and schema-validates tool arguments before execution.

    Returns:
        (is_valid, parsed_args, error_code, error_message)
    """
    if isinstance(raw_arguments, str):
        stripped = raw_arguments.strip()
        if not stripped:
            args_dict: Dict[str, Any] = {}
        else:
            try:
                loaded = json.loads(stripped)
            except Exception as e:
                return (
                    False,
                    {},
                    "INVALID_ARGUMENTS",
                    f"Failed to parse arguments JSON string '{raw_arguments}' for tool '{tool_name}': {e}",
                )
            if not isinstance(loaded, dict):
                return (
                    False,
                    {},
                    "INVALID_ARGUMENTS",
                    f"Tool '{tool_name}' arguments JSON must decode to an object/dict.",
                )
            args_dict = loaded
    elif isinstance(raw_arguments, dict):
        args_dict = dict(raw_arguments)
    elif raw_arguments is None:
        args_dict = {}
    else:
        return (
            False,
            {},
            "INVALID_ARGUMENTS",
            f"Unsupported arguments type '{type(raw_arguments).__name__}' for tool '{tool_name}'.",
        )

    if not tool_def:
        return True, args_dict, None, None

    params_schema = tool_def.get("parameters", {}) or {}
    required = params_schema.get("required", []) or []
    missing = [param for param in required if param not in args_dict or args_dict[param] is None]
    if missing:
        return (
            False,
            args_dict,
            "MISSING_REQUIRED_PARAM",
            f"Missing required parameter(s) for tool '{tool_name}': {', '.join(missing)}",
        )

    properties = params_schema.get("properties", {}) or {}
    for key, value in list(args_dict.items()):
        if value is None and key not in required:
            args_dict.pop(key, None)
            continue
        if key not in properties:
            continue
        prop = properties[key]
        expected_type = prop.get("type")
        if expected_type == "string" and not isinstance(value, str):
            return False, args_dict, "VALIDATION_ERROR", f"Parameter '{key}' for '{tool_name}' must be a string."
        if expected_type == "integer":
            if isinstance(value, bool) or not isinstance(value, int):
                if isinstance(value, str) and value.lstrip("-").isdigit():
                    args_dict[key] = int(value)
                else:
                    return False, args_dict, "VALIDATION_ERROR", f"Parameter '{key}' for '{tool_name}' must be an integer."
        if expected_type == "number":
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                return False, args_dict, "VALIDATION_ERROR", f"Parameter '{key}' for '{tool_name}' must be a number."
        if expected_type == "boolean" and not isinstance(value, bool):
            return False, args_dict, "VALIDATION_ERROR", f"Parameter '{key}' for '{tool_name}' must be a boolean."
        if expected_type == "array" and not isinstance(value, list):
            return False, args_dict, "VALIDATION_ERROR", f"Parameter '{key}' for '{tool_name}' must be an array/list."

        allowed_enum = prop.get("enum")
        if allowed_enum is not None and isinstance(args_dict[key], str):
            if args_dict[key] not in allowed_enum and args_dict[key].lower() not in {str(e).lower() for e in allowed_enum}:
                return (
                    False,
                    args_dict,
                    "VALIDATION_ERROR",
                    f"Parameter '{key}' value '{args_dict[key]}' for '{tool_name}' is not in allowed options {allowed_enum}.",
                )

    return True, args_dict, None, None
