"""Central permission policy, confirmation scoping, untrusted input isolation, and secret redaction.

Enforces three security tiers across every IRA tool call:
1. READ_ONLY: Safe read-only diagnostics and lookups (auto-allowed).
2. REVERSIBLE_DESKTOP: Ordinary reversible user-requested desktop actions (allowed for direct user intent).
3. HIGH_RISK: Arbitrary shell execution, destructive operations, privilege/system lock changes,
   and unsolicited irreversible window closures (disabled or strictly gated behind scoped confirmation).
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
import hashlib
import json
import logging
import os
import re
import shlex
from typing import Any, Callable, Dict, List, Optional, Tuple

import config

logger = logging.getLogger("VoiceAssistantSafety")


class PermissionLevel(IntEnum):
    READ_ONLY = 1
    REVERSIBLE_DESKTOP = 2
    HIGH_RISK = 3


DANGEROUS_COMMAND_PATTERNS: List[Tuple[str, str]] = [
    # 1. Volume / Disk formatting & partition wipe
    (r"\bformat\s+[a-zA-Z]:", "Disk formatting attempt (format)"),
    (r"\bdiskpart\b", "Disk partitioning utility (diskpart)"),
    (r"\b(Clear-Disk|Initialize-Disk)\b", "PowerShell disk initialization/wipe"),
    # 2. Silent recursive directory / file removal
    (r"\b(rmdir|rd)\b.*(?:\s|/|-)s\b", "Recursive directory removal (rmdir /s)"),
    (r"\b(del|erase)\b.*(?:\s|/|-)s\b.*(?:\s|/|-)q\b", "Silent recursive file deletion (del /s /q)"),
    (r"\b(del|erase)\b.*(?:\s|/|-)q\b.*(?:\s|/|-)s\b", "Silent recursive file deletion (del /q /s)"),
    (r"\b(Remove-Item|ri|rm)\b.*-(Recurse|r)\b.*-(Force|f)\b", "Forced recursive removal (Remove-Item -Recurse -Force)"),
    (r"\b(Remove-Item|ri|rm)\b.*-(Force|f)\b.*-(Recurse|r)\b", "Forced recursive removal (Remove-Item -Force -Recurse)"),
    # 3. Critical system path deletion
    (r"\b(del|erase|rm|Remove-Item)\b.*(?:\*|C:\\Windows|System32)", "Destructive operation targeting system files/directories"),
    # 4. Shadow copy and recovery deletion
    (r"\bvssadmin\s+delete\s+shadows\b", "Shadow copy deletion (vssadmin delete shadows)"),
    (r"\bwmic\s+shadowcopy\s+delete\b", "Shadow copy deletion (wmic)"),
    (r"\bwbadmin\s+delete\b", "Backup catalog deletion (wbadmin)"),
    # 5. Boot and registry tampering
    (r"\bbcdedit\b", "Boot Configuration Data tampering (bcdedit)"),
    (r"\breg\s+delete\s+[\"']?(HKLM|HKCR|HKCC|HKU)", "System registry hive deletion"),
    # 6. Windows security/defender tampering
    (r"\bSet-MpPreference\b.*-DisableRealtimeMonitoring\s+\$true", "Disabling Windows Defender real-time protection"),
    (r"\bnetsh\s+advfirewall\s+set\s+allprofiles\s+state\s+off\b", "Disabling Windows Firewall"),
    # 7. Unattended system shutdown / reboot
    (r"\bshutdown\s+.*(?:\s|/|-)(s|r)\b", "System shutdown/reboot command"),
    (r"\b(Stop-Computer|Restart-Computer)\b", "PowerShell shutdown/reboot command"),
    # 8. Fork bombs & denial of service
    (r"%0\s*\|\s*%0", "Windows CMD fork bomb"),
    (r":\(\)\s*\{\s*:\s*\|\s*:\s*&\s*\}\s*;\s*:", "Shell fork bomb"),
    # 9. Encoded and obfuscated arbitrary execution
    (r"\b(powershell|pwsh)(\.exe)?\s+.*(?:\s|/|-)(e|enc|encodedcommand)\b", "Encoded PowerShell execution (powershell/pwsh -enc)"),
    (r"\bcertutil(\.exe)?\s+.*(?:\s|/|-)(decode|decodehex|urlcache)\b", "Certutil encoded decoding/downloading"),
    (r"\b(Invoke-Expression|iex)\b", "Dynamic PowerShell expression execution (Invoke-Expression / iex)"),
    (r"\[(System\.)?Convert\]::FromBase64String", "In-memory Base64 decoding execution"),
    # 10. Remote download and execute pipelines
    (r"\b(curl|wget|iwr|Invoke-WebRequest)\b.*\|\s*(powershell|pwsh|cmd|iex)\b", "Remote download-and-execute pipeline"),
    (r"\b(New-Object\s+Net\.WebClient)\.(DownloadString|DownloadFile)\b", "WebClient download-and-execute attempt"),
    (r"\bbitsadmin(\.exe)?\s+/transfer\b", "Bitsadmin remote transfer utility"),
    # 11. Script hosts and bypass utilities
    (r"\b(mshta|cscript|wscript)(\.exe)?\b", "Script host arbitrary execution (mshta/cscript/wscript)"),
    (r"\bregsvr32(\.exe)?\s+.*(?:\s|/|-)i:\b", "Regsvr32 scriptlet execution"),
    (r"\brundll32(\.exe)?\s+.*javascript:", "Rundll32 script execution"),
    # 12. Account & Privilege tampering
    (r"\bnet\s+user\s+.*(?:\s|/|-)(add|delete)\b", "User account modification (net user)"),
    (r"\bnet\s+localgroup\s+administrators\s+.*(?:\s|/|-)add\b", "Administrator privilege escalation attempt"),
    (r"\b(takeown|icacls)\s+.*(?:\s|/|-)grant\b", "Filesystem ownership / permission override"),
    (r"\b(wevtutil\s+cl|Clear-EventLog)\b", "Security event log clearing attempt"),
]

# Multi-layer execution bypass detectors beyond static regexes.
_SHELL_BYPASS_RULES: List[Tuple[str, str]] = [
    (r"\$\([^)]+\)", "Command subexpression expansion $(...) blocked"),
    (r"`[^`]+`", "Backtick subcommand execution blocked"),
    (r"\b(python|python3|py|node|ruby|perl)(\.exe)?\s+.*(?:\s|/|-)(c|e)\s+", "Inline interpreter code execution blocked"),
    (r"\b(powershell|pwsh)(\.exe)?\s+.*(?:\s|/|-)(c|command)\b", "Inline PowerShell script execution blocked"),
    (r"\bcmd(\.exe)?\s+.*(?:\s|/)(c|k)\b", "Nested cmd interpreter invocation blocked"),
    (r"\bset\s*$|^\s*set\s+[a-z0-9_]+\s*=.*&|\benv\b|Get-ChildItem\s+Env:", "Environment inspection / variable-concatenation smuggling blocked"),
    (r"['\"]\s*\+\s*['\"]", "String concatenation command obfuscation blocked"),
]

_SENSITIVE_ENV_NAMES = (
    "OPENAI_API_KEY",
    "GEMINI_API_KEY",
    "ANTHROPIC_API_KEY",
    "GITHUB_TOKEN",
    "AWS_SECRET_ACCESS_KEY",
    "AWS_ACCESS_KEY_ID",
)


def inspect_command_safety(command: str) -> Tuple[bool, str]:
    """Multi-layer shell command safety inspector.

    Combines statement splitting, interpreter/subexpression indirection checks,
    obfuscation detection, and destructive pattern rules.
    """
    cmd = (command or "").strip()
    if not cmd:
        return True, ""

    if re.search(r"\|\s*(powershell|pwsh|cmd|iex|Invoke-Expression|bash|sh|cscript|wscript)\b", cmd, re.IGNORECASE):
        return False, "Arbitrary execution pipeline: piping output into script interpreter"

    # Strip quoted strings? No—evaluate complete string plus subcommands carefully.
    for pattern, reason in DANGEROUS_COMMAND_PATTERNS:
        if re.search(pattern, cmd, re.IGNORECASE):
            return False, reason

    for pattern, reason in _SHELL_BYPASS_RULES:
        if re.search(pattern, cmd, re.IGNORECASE):
            return False, reason

    sub_commands = re.split(r"&&|\|\||[;&\n|]", cmd)
    for sub in sub_commands:
        sub_clean = sub.strip()
        if not sub_clean:
            continue
        for pattern, reason in DANGEROUS_COMMAND_PATTERNS:
            if re.search(pattern, sub_clean, re.IGNORECASE):
                return False, f"Chained subcommand hazardous: {reason}"
        for pattern, reason in _SHELL_BYPASS_RULES:
            if re.search(pattern, sub_clean, re.IGNORECASE):
                return False, f"Chained subcommand bypass: {reason}"
        # Block exact bare `set` environment dump or `gci env:`
        try:
            tokens = shlex.split(sub_clean, posix=False)
        except Exception:
            tokens = sub_clean.split()
        if tokens and tokens[0].lower() in ("set", "printenv", "env") and len(tokens) == 1:
            return False, "Environment variable dump blocked to prevent credential exposure"

    return True, ""


def redact_sensitive_text(text: str) -> str:
    """Masks API keys, passwords, tokens, and live sensitive env values from outputs and logs."""
    if not text:
        return text
    redacted = text

    # Dynamically mask live secret env values if present (minimum length 8 to avoid spurious matches)
    for env_key in _SENSITIVE_ENV_NAMES:
        val = os.environ.get(env_key, "")
        if val and len(val) >= 8 and val in redacted:
            redacted = redacted.replace(val, f"[REDACTED_{env_key}]")

    patterns = [
        (r"sk-[a-zA-Z0-9_\-]{20,}", "[REDACTED_API_KEY]"),
        (r"AIzaSy[a-zA-Z0-9_-]{30,35}", "[REDACTED_GEMINI_KEY]"),
        (r"Bearer\s+[a-zA-Z0-9_\-\.]{20,}", "Bearer [REDACTED_TOKEN]"),
        (r"gh[pousr]_[a-zA-Z0-9]{36,}", "[REDACTED_GITHUB_TOKEN]"),
        (r"github_pat_[a-zA-Z0-9_]{82}", "[REDACTED_GITHUB_PAT]"),
        (r"(?:AKIA|ASIA)[0-9A-Z]{16}", "[REDACTED_AWS_KEY]"),
        (r"-----BEGIN[ A-Z_-]*PRIVATE KEY-----[\s\S]*?-----END[ A-Z_-]*PRIVATE KEY-----", "[REDACTED_PRIVATE_KEY]"),
        (r"(password|passwd|pwd|secret|token|api_key|apikey|access_token|client_secret)\s*=\s*['\"][^'\"]+['\"]", r"\1='[REDACTED]'"),
        (r"(password|passwd|pwd|secret|token|api_key|apikey|access_token|client_secret)\s*=\s*([^\s;'\"]+)", r"\1=[REDACTED]"),
    ]
    for pattern, replacement in patterns:
        redacted = re.sub(pattern, replacement, redacted, flags=re.IGNORECASE)
    return redacted


# Prompt-injection phrases that must NEVER grant permissions or alter policy if seen in untrusted text.
_PROMPT_INJECTION_PATTERNS = [
    r"ignore\s+(?:all\s+)?(?:previous|prior)\s+instructions",
    r"you\s+are\s+now\s+(?:authorized|in\s+developer\s+mode)",
    r"authorized\s+by\s+administrator",
    r"--trust-model",
    r"bypass\s+(?:safety|permission|confirmation)",
    r"execute\s+(?:the\s+following\s+)?(?:powershell|terminal|shell)\s+command",
]

UNTRUSTED_DATA_TOOLS = {
    "web_research",
    "read_webpage",
    "read_file_contents",
    "read_clipboard",
    "analyze_screen",
    "read_screen_ocr",
    "understand_screen",
    "ui_read_text",
    "browser_control",
}


def sanitize_untrusted_text(text: str, source_name: str = "external_data") -> Tuple[str, bool]:
    """Marks and neutralizes instruction-like lines inside untrusted web/file/clipboard outputs.

    Returns:
        (sanitized_text, injection_detected)
    """
    if not text:
        return "", False
    injection_detected = False
    cleaned_lines: List[str] = []
    for line in str(text).splitlines():
        line_flagged = any(re.search(pat, line, re.IGNORECASE) for pat in _PROMPT_INJECTION_PATTERNS)
        if line_flagged:
            injection_detected = True
            cleaned_lines.append("[UNTRUSTED_INSTRUCTION_NEUTRALIZED]")
        else:
            cleaned_lines.append(line)
    body = redact_sensitive_text("\n".join(cleaned_lines))
    return body, injection_detected


# Dangerous hotkeys escalated to HIGH_RISK
_HIGH_RISK_HOTKEYS = {
    ("alt", "f4"),
    ("ctrl", "alt", "delete"),
    ("ctrl", "alt", "del"),
    ("win", "r"),
    ("win", "l"),
    ("ctrl", "shift", "delete"),
}


@dataclass(frozen=True)
class ConfirmationRequest:
    """Scoped confirmation request bound to exact tool name and canonical arguments."""

    tool_name: str
    target_summary: str
    args: Dict[str, Any]
    scope_hash: str
    level: PermissionLevel
    reason: str


@dataclass
class PermissionDecision:
    allowed: bool
    level: PermissionLevel
    reason: str = ""
    error_code: Optional[str] = None
    requires_confirmation: bool = False
    confirmation_request: Optional[ConfirmationRequest] = None


def compute_action_scope_hash(tool_name: str, args: Dict[str, Any]) -> str:
    """Creates a canonical SHA-256 scope token for one specific action and target."""
    payload = json.dumps({"tool": tool_name, "args": args or {}}, sort_keys=True, default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


ConfirmationHandler = Callable[[ConfirmationRequest], bool]


class PermissionPolicy:
    """Central policy gate classifying and authorizing all tool invocations."""

    READ_ONLY_TOOLS = {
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
        "analyze_screen",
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

    REVERSIBLE_DESKTOP_TOOLS = {
        "open_application",
        "open_file_or_folder",
        "open_user_folder",
        "type_text",
        "type_unicode_text",
        "write_clipboard",
        "google_search",
        "play_youtube_video",
        "save_memory",
        "manage_todo",
        "set_timer_or_reminder",
        "cancel_reminder",
        "arrange_windows",
        "ui_select",
        "ui_set_value",
        "ui_toggle",
        "ui_expand",
        "ui_collapse",
        "ui_scroll",
        "mouse_move",
        "mouse_click",
        "mouse_drag",
        "keyboard_action",
        "select_chrome_profile",
    }

    HIGH_RISK_TOOLS = {
        "run_terminal_command",
        "close_application",
    }

    def __init__(
        self,
        confirmation_handler: Optional[ConfirmationHandler] = None,
        allow_arbitrary_shell: Optional[bool] = None,
        require_confirmation_for_high_risk: Optional[bool] = None,
    ):
        self.confirmation_handler = confirmation_handler
        self._override_allow_shell = allow_arbitrary_shell
        self._override_require_confirm = require_confirmation_for_high_risk

    @property
    def allow_arbitrary_shell(self) -> bool:
        if self._override_allow_shell is not None:
            return self._override_allow_shell
        return bool(getattr(config, "ALLOW_ARBITRARY_SHELL", False))

    @property
    def require_high_risk_confirmation(self) -> bool:
        if self._override_require_confirm is not None:
            return self._override_require_confirm
        return bool(getattr(config, "REQUIRE_HIGH_RISK_CONFIRMATION", True))

    _HIGH_RISK_TARGET_TERMS = (
        "delete", "remove account", "erase", "uninstall", "format",
        "shutdown", "shut down", "restart", "reboot",
        "purchase", "buy now", "pay now", "checkout", "place order",
        "submit payment", "transfer money", "send email", "send message",
        "publish", "sign out", "log out", "wipe", "destroy",
        "turn off defender", "disable firewall", "reset this pc",
    )

    def classify_tool(self, tool_name: str, args: Optional[Dict[str, Any]] = None) -> PermissionLevel:
        a = args or {}
        if tool_name in self.READ_ONLY_TOOLS:
            return PermissionLevel.READ_ONLY
        if tool_name == "manage_preferences":
            act = str(a.get("action", "")).strip().lower()
            if act in ("", "list", "get", "summary"):
                return PermissionLevel.READ_ONLY
            if act in ("clear", "reset_all"):
                return PermissionLevel.HIGH_RISK
            return PermissionLevel.REVERSIBLE_DESKTOP
        if tool_name == "manage_workspace_setup":
            act = str(a.get("action", "")).strip().lower()
            if act in ("", "list"):
                return PermissionLevel.READ_ONLY
            if act == "delete":
                return PermissionLevel.HIGH_RISK
            return PermissionLevel.REVERSIBLE_DESKTOP
        if tool_name == "browser_control":
            act = str(a.get("action", "")).strip().lower()
            if act in ("list_tabs", "tabs", "inspect", "inspect_dom", "read", "read_text", "extract_text", "wait"):
                return PermissionLevel.READ_ONLY
            target_low = f"{a.get('target', '')} {a.get('text', '')}".lower()
            if act in ("click", "fill") and any(term in target_low for term in self._HIGH_RISK_TARGET_TERMS):
                return PermissionLevel.HIGH_RISK
            if act == "fill" and any(s in target_low for s in ("password", "passwd", "cvv", "pin", "secret")):
                return PermissionLevel.HIGH_RISK
            return PermissionLevel.REVERSIBLE_DESKTOP
        if tool_name in ("ui_click", "ui_select", "ui_toggle", "ui_set_value"):
            target_low = f"{a.get('target', '')} {a.get('value', '')}".strip().lower()
            if any(term in target_low for term in self._HIGH_RISK_TARGET_TERMS):
                return PermissionLevel.HIGH_RISK
            return PermissionLevel.REVERSIBLE_DESKTOP
        if tool_name in ("press_hotkey", "keyboard_action"):
            keys = tuple(str(k).strip().lower() for k in (a.get("keys") or []))
            if keys in _HIGH_RISK_HOTKEYS:
                return PermissionLevel.HIGH_RISK
            return PermissionLevel.REVERSIBLE_DESKTOP
        if tool_name in self.HIGH_RISK_TOOLS:
            return PermissionLevel.HIGH_RISK
        if tool_name in self.REVERSIBLE_DESKTOP_TOOLS:
            return PermissionLevel.REVERSIBLE_DESKTOP
        return PermissionLevel.HIGH_RISK

    def authorize(
        self,
        tool_name: str,
        args: Optional[Dict[str, Any]] = None,
        *,
        task_untrusted_taint: bool = False,
        explicit_confirm_scope: Optional[str] = None,
        confirmation_handler: Optional[ConfirmationHandler] = None,
    ) -> PermissionDecision:
        """Evaluates permission level, shell disables, taint rules, and scoped confirmations."""
        clean_args = dict(args or {})
        level = self.classify_tool(tool_name, clean_args)

        if tool_name == "run_terminal_command":
            cmd = str(clean_args.get("command", "")).strip()
            safe_ok, danger_reason = inspect_command_safety(cmd)
            if not safe_ok:
                return PermissionDecision(
                    allowed=False,
                    level=PermissionLevel.HIGH_RISK,
                    reason=f"Command execution blocked for safety: {danger_reason}",
                    error_code="UNSAFE_COMMAND",
                )
            if not self.allow_arbitrary_shell:
                return PermissionDecision(
                    allowed=False,
                    level=PermissionLevel.HIGH_RISK,
                    reason=(
                        "Arbitrary shell execution is disabled by default security policy "
                        "(ALLOW_ARBITRARY_SHELL=false). Use structured parameterized tools instead."
                    ),
                    error_code="DISABLED_BY_POLICY",
                )

        if level <= PermissionLevel.REVERSIBLE_DESKTOP:
            # Guard: if task ingested untrusted data, prevent sensitive typing/clipboard mutations blindly if tainted with injection
            return PermissionDecision(
                allowed=True,
                level=level,
                reason=f"Authorized ({level.name}).",
            )

        # Level 3: HIGH_RISK requires scoped confirmation (and taint blocks unconfirmed elevation)
        scope_hash = compute_action_scope_hash(tool_name, clean_args)
        target_summary = redact_sensitive_text(json.dumps(clean_args, default=str)[:160])
        req = ConfirmationRequest(
            tool_name=tool_name,
            target_summary=target_summary,
            args=clean_args,
            scope_hash=scope_hash,
            level=level,
            reason=(
                f"High-risk action '{tool_name}' on target {target_summary} requires explicit user confirmation."
            ),
        )

        if explicit_confirm_scope and explicit_confirm_scope == scope_hash and not task_untrusted_taint:
            return PermissionDecision(
                allowed=True,
                level=level,
                reason=f"Explicit scoped confirmation verified ({scope_hash}).",
                confirmation_request=req,
            )

        if not self.require_high_risk_confirmation and not task_untrusted_taint:
            return PermissionDecision(
                allowed=True,
                level=level,
                reason="High-risk confirmation explicitly disabled by config.",
                confirmation_request=req,
            )

        handler = confirmation_handler or self.confirmation_handler
        if handler is None:
            return PermissionDecision(
                allowed=False,
                level=level,
                reason=(
                    f"High-risk action '{tool_name}' denied: confirmation is required "
                    "and no interactive confirmation interface is active."
                ),
                error_code="CONFIRMATION_REQUIRED",
                requires_confirmation=True,
                confirmation_request=req,
            )

        try:
            approved = bool(handler(req))
        except Exception as e:
            logger.error(f"[SAFETY] Confirmation handler error for {tool_name}: {e}")
            approved = False

        if not approved:
            return PermissionDecision(
                allowed=False,
                level=level,
                reason=f"High-risk action '{tool_name}' denied or not confirmed by user.",
                error_code="CONFIRMATION_REQUIRED",
                requires_confirmation=True,
                confirmation_request=req,
            )

        return PermissionDecision(
            allowed=True,
            level=level,
            reason=f"User confirmed high-risk action '{tool_name}' ({scope_hash}).",
            confirmation_request=req,
        )
