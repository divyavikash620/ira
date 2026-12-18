"""Unit tests for Phase 6: HUD Hardening, Thread Safety, and Desktop Automation Safety.

Tests run deterministically without requiring a visible display or live system changes,
mocking Tkinter, subprocesses, and filesystem boundaries where appropriate.
"""
import time
from unittest.mock import MagicMock, patch, call
import pytest

from hud import StatusHUD
import tools


class TestEventDrivenHUDLifecycle:
    """Verifies scheduled Tkinter queue processing, timer management, and stale update protection."""

    def test_queue_based_dispatch_and_state_updates(self):
        hud = StatusHUD(enabled=False)
        hud._root = MagicMock()
        hud._label = MagicMock()

        # Enqueue state transitions
        hud.listening()
        hud.thinking("What is the weather?")
        hud.running_tool("web_research")
        hud.speaking("It is sunny.")

        # Simulate GUI thread executing _poll_queue
        hud._poll_queue()

        # Final state should be speaking
        assert hud.current_state == "speaking"
        assert "sunny" in hud.displayed_text
        assert hud._label.config.called

    def test_stale_update_suppression(self):
        """Verifies that an idle completion callback from an old interaction

        does not overwrite an active listening or thinking interaction.
        """
        hud = StatusHUD(enabled=False)
        hud._root = MagicMock()
        hud._label = MagicMock()

        # User starts new interaction
        hud.listening()
        assert hud.current_state == "listening"

        # Stale 'idle' callback arrives from previous turn's TTS
        hud.queue.put(("idle", ""))

        # Poll GUI updates
        hud._poll_queue()

        # Stale idle MUST be dropped; state remains listening
        assert hud.current_state == "listening"
        assert "Listening" in hud.displayed_text

    def test_auto_hide_timer_scheduling_on_idle(self):
        hud = StatusHUD(enabled=False)
        hud._root = MagicMock()
        hud._label = MagicMock()
        hud._root.after.return_value = "timer_123"

        hud.current_state = "speaking"
        hud.idle()
        hud._poll_queue()

        # Should schedule auto-hide after 2000ms
        hud._root.after.assert_any_call(2000, hud._auto_hide)
        assert hud._hide_timer_id == "timer_123"

    def test_auto_hide_timer_scheduling_on_stopped(self):
        hud = StatusHUD(enabled=False)
        hud._root = MagicMock()
        hud._label = MagicMock()
        hud._root.after.return_value = "timer_456"

        hud.stopped("🛑 Ira Stopped")
        hud._poll_queue()

        # Should schedule auto-hide after 1500ms
        hud._root.after.assert_any_call(1500, hud._auto_hide)
        assert hud._hide_timer_id == "timer_456"

    def test_auto_hide_cancellation_when_new_state_arrives(self):
        hud = StatusHUD(enabled=False)
        hud._root = MagicMock()
        hud._label = MagicMock()
        hud._hide_timer_id = "pending_hide_timer"

        hud.listening()
        hud._poll_queue()

        # Pending auto-hide timer must be cancelled when a new active state arrives
        hud._root.after_cancel.assert_called_with("pending_hide_timer")
        assert hud._hide_timer_id is None

    def test_poll_rescheduling_when_active(self):
        hud = StatusHUD(enabled=False)
        hud._root = MagicMock()
        hud._label = MagicMock()

        hud._poll_queue()

        # Must reschedule next 25ms poll
        hud._root.after.assert_called_with(25, hud._poll_queue)

    def test_clean_shutdown_cancels_callbacks(self):
        hud = StatusHUD(enabled=False)
        hud._root = MagicMock()
        hud._label = MagicMock()
        hud._poll_timer_id = "poll_timer_99"
        hud._hide_timer_id = "hide_timer_99"

        hud.stop()
        assert hud._stop_event.is_set()

        # When stopped, poll does not reschedule
        hud._poll_queue()
        assert hud._root.quit.called


class TestCommandSafety:
    """Verifies safe terminal command validation, destructive pattern rejection, and token redaction."""

    @pytest.mark.parametrize("safe_cmd", [
        "echo Hello World",
        "dir C:\\Users",
        "ls -la",
        "python --version",
        "git status",
        "ping 127.0.0.1",
        "ipconfig",
        "Get-Process",
        "mkdir temp_folder",
        "del my_temp_file.txt",
    ])
    def test_safe_commands_allowed(self, safe_cmd):
        is_safe, reason = tools.is_command_safe(safe_cmd)
        assert is_safe is True
        assert reason == ""

    @pytest.mark.parametrize("dangerous_cmd,expected_keyword", [
        ("format D: /fs:ntfs", "format"),
        ("diskpart /s script.txt", "diskpart"),
        ("Clear-Disk -Number 1 -RemoveData", "disk"),
        ("rmdir /s /q C:\\Users\\Desktop", "recursive"),
        ("rd /s C:\\Data", "recursive"),
        ("del /s /q C:\\*", "deletion"),
        ("erase /q /s *.*", "deletion"),
        ("Remove-Item -Recurse -Force C:\\test", "recursive"),
        ("rm -r -f C:\\critical", "recursive"),
        ("vssadmin delete shadows /all", "shadow"),
        ("wmic shadowcopy delete", "shadow"),
        ("bcdedit /delete {current}", "bcdedit"),
        ("reg delete HKLM\\Software\\Test /f", "registry"),
        ("Set-MpPreference -DisableRealtimeMonitoring $true", "defender"),
        ("netsh advfirewall set allprofiles state off", "firewall"),
        ("shutdown /s /t 0", "shutdown"),
        ("Stop-Computer -Force", "shutdown"),
        ("%0|%0", "fork bomb"),
    ])
    def test_dangerous_commands_blocked(self, dangerous_cmd, expected_keyword):
        is_safe, reason = tools.is_command_safe(dangerous_cmd)
        assert is_safe is False
        assert expected_keyword.lower() in reason.lower()

    def test_run_terminal_command_denies_destructive_action(self):
        res = tools.run_terminal_command("rmdir /s /q C:\\ImportantProject")
        assert res["status"] == "denied"
        assert "blocked for safety" in res["message"].lower()
        assert "reason" in res

    def test_run_terminal_command_bounds_timeout(self):
        import safety_policy
        scope = safety_policy.compute_action_scope_hash("run_terminal_command", {"command": "echo bounded"})
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(returncode=0, stdout="OK", stderr="")
            # Request 9999 seconds; must be clamped to 60s
            tools.run_terminal_command(
                "echo bounded",
                timeout=9999,
                allow_arbitrary_shell=True,
                explicit_confirm_scope=scope,
            )
            kwargs = mock_run.call_args[1]
            assert kwargs["timeout"] == 60

    def test_secret_redaction(self):
        raw_text = "Error connecting with sk-1234567890abcdef1234567890 and Bearer eyJhbGciOiJIUzI1NiJ9.test"
        redacted = tools.redact_sensitive_text(raw_text)
        assert "sk-1234567890abcdef1234567890" not in redacted
        assert "[REDACTED_API_KEY]" in redacted
        assert "Bearer [REDACTED_TOKEN]" in redacted

    def test_run_terminal_command_redacts_output_secrets(self):
        import safety_policy
        scope = safety_policy.compute_action_scope_hash("run_terminal_command", {"command": "echo key"})
        with patch("subprocess.run") as mock_run:
            mock_run.return_value = MagicMock(
                returncode=0,
                stdout="Secret key: sk-abcdefghijklmnopqrstuvwxyz123456",
                stderr=""
            )
            res = tools.run_terminal_command(
                "echo key",
                allow_arbitrary_shell=True,
                explicit_confirm_scope=scope,
            )
            assert "sk-abcdefghijklmnopqrstuvwxyz123456" not in res["stdout"]
            assert "[REDACTED_API_KEY]" in res["stdout"]


class TestPathValidationSafety:
    """Verifies file size limits and path traversal validation."""

    def test_read_file_contents_size_limit(self, tmp_path):
        large_file = tmp_path / "oversized.txt"
        large_file.write_text("Hello World")

        with patch("os.path.getsize", return_value=30 * 1024 * 1024):  # 30 MB (exceeds 25MB limit)
            res = tools.read_file_contents(str(large_file))
            assert res["status"] == "error"
            assert "safety limit" in res["message"].lower()
