"""Comprehensive regression & acceptance tests for IRA 2.0 Phase 1.5.

Covers every root cause identified in live desktop logs alongside NLU,
Whisper telemetry/filtering, WorkingMemory, SQLite personalization,
UI Automation / Chrome profile selection, HUD WS_EX_NOACTIVATE exclusion,
story streaming, loop breaking, and post-cancellation TTS recovery.
All tests run deterministically in isolation without modifying ira_memory.db
or requiring a live microphone/Ollama server.
"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

import agent as ira_agent
import audio
import config
import execution_contract
import jarvis_features
import memory
import nlu
import safety_policy
import session_context
import tools
import ui_perception
import windows_apps


@pytest.fixture
def isolated_db(tmp_path):
    """Isolates SQLite DB state in tmp_path so production ira_memory.db stays untouched."""
    orig_db = config.MEMORY_DB_PATH
    test_db = str(tmp_path / "phase1_5_test.db")
    config.MEMORY_DB_PATH = test_db
    _c = memory.get_connection()
    _c.close()
    yield Path(test_db)
    config.MEMORY_DB_PATH = orig_db


@pytest.fixture
def sample_chrome_local_state(tmp_path) -> Path:
    """Creates a synthetic Chrome Local State JSON containing two local profiles."""
    ls_path = tmp_path / "Local State"
    ls_path.write_text(
        json.dumps(
            {
                "profile": {
                    "info_cache": {
                        "Default": {
                            "name": "Your Chrome",
                            "shortcut_name": "Divya Vikash",
                            "user_name": "divya@example.com",
                        },
                        "Profile 1": {
                            "name": "Trevor",
                            "shortcut_name": "Trevor",
                            "user_name": "trevor@example.com",
                        },
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    return ls_path


class TestPreferencesAndSafety:
    """Preference storage, CRUD, and secret/credential rejection."""

    def test_preference_crud_and_summary(self, isolated_db):
        res_set = jarvis_features.manage_preferences("set", key="preferred_browser", value="chrome", category="app_alias")
        assert res_set["status"] == "success"
        assert memory.get_preference("preferred_browser") == "chrome"

        res_get = jarvis_features.manage_preferences("get", key="preferred_browser")
        assert res_get["status"] == "success"
        assert res_get["value"] == "chrome"

        res_list = jarvis_features.manage_preferences("list")
        assert res_list["count"] >= 1
        assert "chrome" in res_list["summary"].lower()

        res_del = jarvis_features.manage_preferences("delete", key="preferred_browser")
        assert res_del["status"] == "success"
        assert memory.get_preference("preferred_browser") is None

    @pytest.mark.parametrize(
        "bad_key,bad_val",
        [
            ("wifi_password", "hunter2"),
            ("openai_api_key", "sk-proj-secretvalue1234567890"),
            ("chrome_cookies", "session=abcd1234"),
            ("banking_pin", "9941"),
            ("auth_token", "ghp_1234567890abcdefghij"),
        ],
    )
    def test_sensitive_credentials_and_cookies_refused(self, isolated_db, bad_key, bad_val):
        res = memory.set_preference(bad_key, bad_val)
        assert res["status"] == "denied"
        assert res["error_code"] == "PERMISSION_DENIED"
        assert memory.get_preference(bad_key) is None

    def test_policy_classifies_new_phase15_tools_appropriately(self):
        policy = safety_policy.PermissionPolicy()
        assert policy.classify_tool("ui_inspect", {}) == safety_policy.PermissionLevel.READ_ONLY
        assert policy.classify_tool("manage_preferences", {"action": "list"}) == safety_policy.PermissionLevel.READ_ONLY
        assert policy.classify_tool("manage_preferences", {"action": "set", "key": "preferred_browser", "value": "chrome"}) == safety_policy.PermissionLevel.REVERSIBLE_DESKTOP
        assert policy.classify_tool("manage_preferences", {"action": "clear"}) == safety_policy.PermissionLevel.HIGH_RISK
        assert policy.classify_tool("select_chrome_profile", {"selector": "Trevor"}) == safety_policy.PermissionLevel.REVERSIBLE_DESKTOP
        assert policy.classify_tool("ui_click", {"target": "Save"}) == safety_policy.PermissionLevel.REVERSIBLE_DESKTOP
        assert policy.classify_tool("ui_click", {"target": "Delete permanently"}) == safety_policy.PermissionLevel.HIGH_RISK


class TestFolderAndWindowFixes:
    """Fixes for Desktop subfolders ('the file handling folder on my desktop'), HUD exclusion, and window states."""

    def test_file_handling_folder_on_desktop_resolution(self, tmp_path, isolated_db):
        fake_desktop = tmp_path / "Desktop"
        fake_fh = fake_desktop / "FileHandling"
        fake_fh.mkdir(parents=True)
        fake_dl = tmp_path / "Downloads"
        fake_dl.mkdir(parents=True)

        patched_roots = {
            **windows_apps.KNOWN_USER_FOLDERS,
            "desktop": fake_desktop,
            "downloads": fake_dl,
        }
        with patch.dict(windows_apps.KNOWN_USER_FOLDERS, patched_roots, clear=False):
            det1 = windows_apps.resolve_user_folder_detailed("the file handling folder on my desktop")
            assert det1["resolved"] is True
            assert Path(det1["path"]) == fake_fh

            det2 = windows_apps.resolve_user_folder_detailed("filehandling")
            assert det2["resolved"] is True
            assert Path(det2["path"]) == fake_fh

            with patch("os.startfile") as mock_start:
                res = jarvis_features.open_user_folder("the file handling folder on my desktop")
                assert res["status"] == "success"
                assert Path(res["path"]) == fake_fh
                mock_start.assert_called_once()

    def test_ambiguous_subfolder_returns_candidates_without_guessing(self, tmp_path, isolated_db):
        fake_desktop = tmp_path / "Desktop"
        (fake_desktop / "Project Alpha").mkdir(parents=True)
        (fake_desktop / "Project Beta").mkdir(parents=True)
        patched_roots = {**windows_apps.KNOWN_USER_FOLDERS, "desktop": fake_desktop}
        with patch.dict(windows_apps.KNOWN_USER_FOLDERS, patched_roots, clear=False):
            det = windows_apps.resolve_user_folder_detailed("project on desktop")
            assert det["resolved"] is False
            assert det["error_code"] == "AMBIGUOUS_TARGET"
            assert len(det["candidates"]) >= 2

    def test_hud_hwnd_excluded_when_resolving_target_foreground_window(self):
        hud_snap = {"hwnd": 99001, "title": "IRA HUD", "pid": 1001, "process_name": "python.exe", "is_minimized": False}
        notepad_snap = {"hwnd": 88002, "title": "Untitled - Notepad", "pid": 2002, "process_name": "notepad.exe", "is_minimized": False}
        windows_apps.register_assistant_hwnd(99001)
        assert windows_apps.is_assistant_hwnd(99001, "IRA HUD") is True
        with patch("windows_apps.get_foreground_window_snapshot", return_value=hud_snap), \
             patch("windows_apps.enumerate_visible_windows", return_value=[notepad_snap]):
            fg = windows_apps.get_target_foreground_window(exclude_ira=True)
            assert fg is not None
            assert fg["hwnd"] == 88002
            assert fg["process_name"] == "notepad.exe"

    def test_current_window_maximize_and_minimize_verified(self):
        fg_win = {"hwnd": 77001, "title": "Untitled - Notepad", "process_name": "notepad.exe"}
        fake_user32 = MagicMock()
        # First check IsZoomed == 0 before ShowWindow, then 1 after ShowWindow
        fake_user32.IsZoomed.side_effect = [0, 1]
        fake_user32.IsIconic.side_effect = [0, 1]

        with patch("windows_apps.get_target_foreground_window", return_value=fg_win), \
             patch("ctypes.windll", create=True) as mock_windll:
            mock_windll.user32 = fake_user32
            res_max = jarvis_features.window_control("maximize", "")
            assert res_max["status"] == "success"
            assert res_max["verification_status"] == "verified"

            res_min = jarvis_features.window_control("minimize", "")
            assert res_min["status"] == "success"
            assert res_min["verification_status"] == "verified"

    def test_window_maximize_failure_never_claims_success(self):
        fg_win = {"hwnd": 77002, "title": "Locked Window", "process_name": "locked.exe"}
        fake_user32 = MagicMock()
        fake_user32.IsZoomed.return_value = 0  # Remains unzoomed even after ShowWindow & WM_SYSCOMMAND

        with patch("windows_apps.get_target_foreground_window", return_value=fg_win), \
             patch("ctypes.windll", create=True) as mock_windll:
            mock_windll.user32 = fake_user32
            res = jarvis_features.window_control("maximize", "")
            assert res["status"] == "unverified"
            assert res["outcome"] == "unverified"
            assert res["verification_status"] == "failed"


class TestNLUResolutionAndContextMemory:
    """NLU normalization, literal protection, ASR repairs, WorkingMemory, and Chrome follow-ups."""

    def test_literal_spans_preserved_when_normalizing_commands(self, isolated_db):
        engine = nlu.NaturalLanguageUnderstander()
        interp = engine.interpret('Open Notepad and type "oppan hodpad"')
        assert interp.defer_to_llm is True
        assert "oppan hodpad" in interp.normalized_command

        interp_asr = engine.interpret("Oppan my downloads folder")
        assert interp_asr.tool_name == "open_user_folder"
        assert "open my downloads folder" in interp_asr.normalized_command.lower()

        interp_close = engine.interpret("icker closegooglechrome")
        assert interp_close.tool_name == "close_application"
        assert "google chrome" in interp_close.tool_args.get("app_name", "").lower()

    def test_conversational_longform_skips_tools(self, isolated_db):
        engine = nlu.NaturalLanguageUnderstander()
        res = engine.interpret("Tell me a long story about space explorers")
        assert res.intent_kind == "conversation_longform"
        assert res.skip_tools is True
        assert res.defer_to_llm is True

    def test_working_memory_tracks_state_and_invalidates_stale_ui_cache(self):
        wm = session_context.WorkingMemory()
        wm.update_window_state({"hwnd": 100, "title": "Notepad", "process_name": "notepad.exe"})
        wm.record_ui_observation(100, "Notepad", [{"name": "File", "control_type": "MenuItem"}], ttl_sec=30.0)
        assert wm.get_valid_ui_elements(100) is not None

        # Switching to different HWND invalidates prior HWND's UI cache
        wm.update_window_state({"hwnd": 200, "title": "Chrome", "process_name": "chrome.exe"})
        assert wm.get_valid_ui_elements(100) is None
        assert wm.previous_window["hwnd"] == 100
        assert wm.last_active_app == "chrome"

    def test_contextual_followups_and_preference_aliases(self, isolated_db, sample_chrome_local_state):
        wm = session_context.WorkingMemory()
        engine = nlu.NaturalLanguageUnderstander(working_memory=wm)

        # Save preferred browser alias -> "Open my browser" resolves cleanly to chrome
        memory.set_preference("preferred_browser", "chrome", category="app_alias")
        interp_b = engine.interpret("Open my usual browser")
        assert interp_b.tool_name == "open_application"
        assert interp_b.tool_args.get("app_name") == "chrome"

        # Seed open_user_folder result -> "Remember that this is my coding folder"
        wm.update_from_tool_result(
            "open_user_folder",
            {"folder": "downloads"},
            {"status": "success", "path": "C:\\Users\\divya\\Desktop\\Coding", "is_directory": True},
        )
        interp_pref = engine.interpret("Remember that this is my coding folder")
        assert interp_pref.tool_name == "manage_preferences"
        assert interp_pref.tool_args["key"] == "folder_alias:coding folder"
        assert interp_pref.tool_args["value"] == "C:\\Users\\divya\\Desktop\\Coding"

        # Seed Chrome profile picker -> "Open the first one" & "Open the other one"
        with patch("ui_perception.get_chrome_profiles", return_value=ui_perception.get_chrome_profiles(sample_chrome_local_state)):
            wm.update_from_tool_result(
                "open_application",
                {"app_name": "chrome"},
                {
                    "status": "success",
                    "app_name": "chrome",
                    "chrome_profile_picker_visible": True,
                    "chrome_profiles": ui_perception.get_chrome_profiles(sample_chrome_local_state),
                },
            )
            f1 = engine.interpret("Open the first one")
            assert f1.tool_name == "select_chrome_profile"
            assert f1.tool_args["selector"] == "first"

            # After selecting Default, "Open the other one" switches to Profile 1 (Trevor)
            wm.last_chrome_profile = {"profile_dir": "Default", "label": "Divya Vikash"}
            f2 = engine.interpret("Open the other one")
            assert f2.tool_name == "select_chrome_profile"
            assert f2.tool_args["selector"] in ("Trevor", "Profile 1")

            # "No, I meant Chrome" correction resolves cleanly
            wm.last_action = {"tool_name": "open_application", "args": {"app_name": "edge"}}
            corr = engine.interpret("No, I meant chrome")
            assert corr.tool_name == "open_application"
            assert corr.tool_args["app_name"] == "chrome"


class TestChromeProfilesAndUIAutomation:
    """Chrome Local State parsing, UIA picker invocation, CLI --profile-directory, and default profile."""

    def test_chrome_profiles_parsed_cleanly_without_secrets(self, sample_chrome_local_state):
        profiles = ui_perception.get_chrome_profiles(local_state_path=sample_chrome_local_state)
        assert len(profiles) == 2
        assert profiles[0]["profile_dir"] == "Default"
        assert profiles[1]["display_name"] == "Trevor"
        # Emails/user_name should NOT be copied into public metadata unnecessarily
        assert "user_name" not in profiles[0]

    def test_select_chrome_profile_via_uia_picker_and_cli_fallback(self, sample_chrome_local_state):
        resolved_chrome = windows_apps.ResolvedApplication(
            query="chrome",
            canonical_name="chrome",
            executable_path="C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe",
            command=["C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe"],
            source="mock",
            process_names=("chrome.exe",),
            title_hints=("chrome",),
        )
        resolver_mock = MagicMock()
        resolver_mock.resolve.return_value = resolved_chrome

        # 1. Live UIA picker click path
        fake_picker = {"hwnd": 4444, "title": "Who's using Chrome?", "process_name": "chrome.exe"}
        fake_ui = {
            "status": "success",
            "window": fake_picker,
            "elements": [
                {"name": "Divya Vikash", "control_type": "Button", "rect": [100, 100, 200, 200]},
                {"name": "Trevor", "control_type": "Button", "rect": [220, 100, 320, 200]},
            ],
        }
        with patch("windows_apps.get_application_resolver", return_value=resolver_mock), \
             patch("ui_perception.find_chrome_profile_picker_window", return_value=fake_picker), \
             patch("ui_perception.inspect_active_window_ui", return_value=fake_ui), \
             patch("ui_perception._desktop_uia") as mock_desk, \
             patch("windows_apps.activate_window_by_hwnd", return_value=(True, "ok")), \
             patch("ui_perception._click_uia_control", return_value=(True, "Clicked Trevor")), \
             patch("windows_apps.get_target_foreground_window", return_value={"hwnd": 4445, "title": "New Tab - Google Chrome", "process_name": "chrome.exe"}):
            res_uia = ui_perception.select_chrome_profile("Trevor", local_state_path=sample_chrome_local_state)
            assert res_uia["status"] == "success"
            assert res_uia["verification_status"] == "verified"
            assert res_uia["method"] == "uia_profile_picker"
            assert res_uia["profile"]["profile_dir"] == "Profile 1"
            mock_desk.assert_called_once()

        # 2. CLI --profile-directory fallback when picker isn't open
        with patch("windows_apps.get_application_resolver", return_value=resolver_mock), \
             patch("ui_perception.find_chrome_profile_picker_window", return_value=None), \
             patch("windows_apps.enumerate_visible_windows", return_value=[]), \
             patch("subprocess.Popen") as mock_popen, \
             patch("windows_apps.verify_application_launch", return_value={"status": "success", "outcome": "success", "verification_status": "verified", "verified": True, "window": {"hwnd": 4446, "title": "New Tab - Google Chrome"}}):
            mock_popen.return_value = SimpleNamespace(pid=9123)
            res_cli = ui_perception.select_chrome_profile("second", local_state_path=sample_chrome_local_state)
            assert res_cli["status"] == "success"
            assert res_cli["method"] == "chrome_profile_directory_cli"
            mock_popen.assert_called_once_with(
                ["C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe", "--profile-directory=Profile 1"],
                shell=False,
            )

    def test_open_chrome_applies_saved_default_profile(self, isolated_db, sample_chrome_local_state):
        memory.set_preference("preferred_chrome_profile", "Profile 1", category="browser_profile")
        resolved_chrome = windows_apps.ResolvedApplication(
            query="chrome",
            canonical_name="chrome",
            executable_path="C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe",
            command=["C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe"],
            source="mock",
            process_names=("chrome.exe",),
            title_hints=("chrome",),
        )
        resolver_mock = MagicMock()
        resolver_mock.resolve.return_value = resolved_chrome

        with patch("windows_apps.get_application_resolver", return_value=resolver_mock), \
             patch("ui_perception.get_chrome_profiles", return_value=ui_perception.get_chrome_profiles(sample_chrome_local_state)), \
             patch("windows_apps.enumerate_visible_windows", return_value=[]), \
             patch("psutil.process_iter", return_value=[]), \
             patch("subprocess.Popen") as mock_popen, \
             patch("tools.verify_application_launch", return_value={"status": "success", "outcome": "success", "verification_status": "verified", "window": {"hwnd": 5001, "title": "New Tab - Google Chrome"}}):
            mock_popen.return_value = SimpleNamespace(pid=7111)
            res = tools.open_application("chrome")
            assert res["status"] == "success"
            mock_popen.assert_called_once_with(
                ["C:\\Program Files\\Google\\Chrome\\Application\\chrome.exe", "--profile-directory=Profile 1"],
                shell=False,
            )


class TestWhisperAndSpeechRecovery:
    """Whisper English default, noise rejection, dynamic vocab prompt, and post-cancel TTS recovery."""

    def test_whisper_default_english_vocab_and_noise_rejection(self):
        assert config.WHISPER_LANGUAGE == "en" or config.WHISPER_LANGUAGE is None  # default is 'en' unless env overrides
        wt = audio.WhisperTranscriber.__new__(audio.WhisperTranscriber)
        wt.model_size = "small"
        wt.device = "cpu"
        wt.compute_type = "int8"
        wt.model = MagicMock()
        wt._dynamic_vocab = []
        wt._last_transcription_meta = {}

        wt.set_dynamic_vocab(["Trevor", "FileHandling"])
        prompt = wt._build_initial_prompt()
        assert "Trevor" in prompt and "FileHandling" in prompt

        # Short ultra-low-confidence noise burst must be rejected cleanly
        noise_seg = SimpleNamespace(text="Hmm...", avg_logprob=-2.1, no_speech_prob=0.88)
        wt.model.transcribe.return_value = ([noise_seg], SimpleNamespace(language="en", language_probability=0.40))
        arr = np.ones(8000, dtype=np.float32) * 0.05  # 0.5s
        meta_noise = wt.transcribe_detailed(arr)
        assert meta_noise["rejected_noise"] is True
        assert meta_noise["raw_text"] == ""

        # Genuine speech passes cleanly
        good_seg = SimpleNamespace(text="Open my downloads folder", avg_logprob=-0.35, no_speech_prob=0.05)
        wt.model.transcribe.return_value = ([good_seg], SimpleNamespace(language="en", language_probability=0.98))
        meta_good = wt.transcribe_detailed(arr)
        assert meta_good["rejected_noise"] is False
        assert meta_good["raw_text"] == "Open my downloads folder"

    def test_tts_recovers_after_stop_speaking_cancellation(self):
        mock_pyttsx3 = MagicMock()
        with patch("pyttsx3.init", return_value=mock_pyttsx3):
            tts = audio.TextToSpeechService(engine_type="pyttsx3")
            try:
                tts.stop_speaking()
                assert tts._cancel_speech.is_set()

                tts.speak("What time is it?")
                assert not tts._cancel_speech.is_set()
                tts.wait_until_done(timeout=2.0)
                mock_pyttsx3.say.assert_called_once_with("What time is it?")
            finally:
                tts.stop()


class TestAgentLoopBreakerAndStreaming:
    """Duplicate read-only loop breaker, longform story streaming, and cancellation recovery."""

    def test_duplicate_readonly_list_directory_loop_breaks_early(self, isolated_db):
        ag = ira_agent.VoiceAssistantAgent(init_whisper=False, init_tts=False, fast_commands_first=False)
        dup_resp = {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"function": {"name": "list_directory", "arguments": {"folder": "downloads", "extension": ".pdf"}}}],
        }
        summary_resp = {"role": "assistant", "content": "The latest PDF in Downloads is report.pdf.", "tool_calls": []}

        exec_calls = []

        def fake_list_dir(**kwargs):
            exec_calls.append(kwargs)
            return {
                "status": "success",
                "path": "C:\\Users\\divya\\Downloads",
                "latest": {"name": "report.pdf", "path": "C:\\Users\\divya\\Downloads\\report.pdf"},
                "message": "Latest PDF is report.pdf.",
            }

        with patch.dict(jarvis_features.JARVIS_FUNCTIONS, {"list_directory": fake_list_dir}), \
             patch.object(ag, "_chat_completion", side_effect=[dup_resp, dup_resp, summary_resp]) as mock_chat:
            reply = ag.process_user_query("Find the latest PDF in my downloads folder", max_tool_turns=6)
            assert "report.pdf" in reply
            # Static read-only lookup ran ONLY ONCE even though model tried repeating it!
            assert len(exec_calls) == 1
            assert mock_chat.call_count == 3
        ag.stop()

    def test_longform_story_streams_with_no_tools_and_recovers_after_cancel(self, isolated_db):
        ag = ira_agent.VoiceAssistantAgent(init_whisper=False, init_tts=False, fast_commands_first=True)
        seen_tools_arg = []

        def fake_chat(messages, tools_schema=None, stream=True, on_content_chunk=None, **kwargs):
            seen_tools_arg.append(tools_schema)
            if on_content_chunk:
                on_content_chunk("Once upon a time, a curious rover crossed the red dunes. ")
                on_content_chunk("It discovered a hidden crystal cave beneath Olympus Mons.")
            return {
                "role": "assistant",
                "content": "Once upon a time, a curious rover crossed the red dunes. It discovered a hidden crystal cave beneath Olympus Mons.",
                "tool_calls": [],
            }

        mock_tts = MagicMock()
        mock_tts.is_speaking = False
        ag.tts = mock_tts

        with patch.object(ag, "_chat_completion", side_effect=fake_chat):
            story = ag.process_user_query("Tell me a long story about Mars")
            assert "rover" in story.lower()
            assert seen_tools_arg[0] is None  # Tools skipped so model tells story cleanly
            assert mock_tts.speak.call_count >= 2  # Streamed sentence-by-sentence

            # Simulate cancel followed by normal follow-up query
            ag.on_cancel_hotkey_pressed()
            follow = ag.process_user_query("What time is it?")
            assert "It is " in follow
        ag.stop()
