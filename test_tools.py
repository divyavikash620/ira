"""Automated pytest suite for voice assistant OS tools and Ollama schemas.

Runs deterministically without requiring live microphone or hardware audio.
"""
import os
import sys
import tempfile
import urllib.parse
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch, MagicMock

import pytest
import tools


class TestToolSchemas:
    """Verifies Ollama JSON tool calling schemas and dispatch dictionary."""

    def test_registered_functions_match_schema(self):
        expected_tools = {
            "open_application",
            "google_search",
            "search_local_files",
            "open_file_or_folder",
            "read_file_contents",
            "get_system_status",
            "system_control",
            "web_research",
            "read_webpage",
            "play_youtube_video",
            "read_clipboard",
            "write_clipboard",
            "get_active_window_info",
            "save_memory",
            "recall_memory",
            "manage_todo",
            "analyze_screen",
            "type_text",
            "press_hotkey",
            "run_terminal_command",
        }
        assert set(tools.AVAILABLE_FUNCTIONS.keys()) == expected_tools

        schema_names = {t["function"]["name"] for t in tools.TOOLS_SCHEMA}
        assert schema_names == expected_tools

    def test_schema_structure_validity(self):
        for tool_def in tools.TOOLS_SCHEMA:
            assert tool_def.get("type") == "function"
            fn = tool_def.get("function", {})
            assert "name" in fn
            assert "description" in fn
            assert len(fn["description"]) > 10

            params = fn.get("parameters", {})
            assert params.get("type") == "object"
            assert "properties" in params
            assert "required" in params
            assert isinstance(params["required"], list)

            for req in params["required"]:
                assert req in params["properties"]


class TestGoogleSearch:
    """Tests URL encoding and browser opening logic."""

    @patch("webbrowser.open", return_value=True)
    def test_google_search_url_encoding(self, mock_web_open):
        query = "Python 3.11 faster whisper & sounddevice test? 100%"
        result = tools.google_search(query)

        assert result["status"] == "success"
        expected_encoded = urllib.parse.quote_plus(query.strip())
        assert expected_encoded in result["url"]
        assert result["url"] == f"https://www.google.com/search?q={expected_encoded}"
        mock_web_open.assert_called_once_with(result["url"])

    def test_google_search_empty_query(self):
        result = tools.google_search("   ")
        assert result["status"] == "error"
        assert "empty" in result["message"].lower()

    @patch("webbrowser.open", side_effect=Exception("Browser launch error"))
    @patch("subprocess.Popen")
    def test_google_search_fallback(self, mock_popen, mock_web_open):
        result = tools.google_search("OpenAI whisper")
        assert result["status"] == "success"
        mock_popen.assert_called_once()


class TestOpenApplication:
    """Tests application mapping and subprocess execution."""

    @pytest.mark.parametrize("app_input,expected_part", [
        ("chrome", "chrome.exe"),
        ("notepad", "notepad.exe"),
        ("calc", "calc.exe"),
        ("explorer", "explorer.exe"),
        ("code", "code.cmd"),
        ("terminal", "wt.exe"),
    ])
    @patch("subprocess.Popen")
    def test_open_common_applications(self, mock_popen, app_input, expected_part):
        verified_stub = {
            "verified": True,
            "status": "success",
            "outcome": "success",
            "verification_status": "verified",
            "delegated": False,
            "message": f"Successfully launched {app_input}",
        }
        with patch("tools.verify_application_launch", return_value=verified_stub):
            result = tools.open_application(app_input)
        assert result["status"] == "success"
        assert f"launched {app_input}" in result["message"].lower() or "launched" in result["message"].lower()
        mock_popen.assert_called_once()
        cmd_args = mock_popen.call_args[0][0]
        assert any(expected_part in arg for arg in cmd_args)

    @patch("subprocess.Popen", side_effect=OSError("Access denied"))
    def test_open_application_error_handling(self, mock_popen):
        result = tools.open_application("non_existent_app_xyz_123")
        assert result["status"] == "error"
        assert "failed" in result["message"].lower()


class TestSearchLocalFiles:
    """Tests file search with temporary directories and queries."""

    def test_search_local_files_in_temp_dir(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            # Create sample files
            f1 = temp_path / "invoice_q3_report.pdf"
            f2 = temp_path / "INVOICE_summary.xlsx"
            f3 = temp_path / "random_notes.txt"
            sub = temp_path / "subfolder"
            sub.mkdir()
            f4 = sub / "archived_invoice.docx"

            for f in (f1, f2, f3, f4):
                f.write_text("sample data")

            # Search with case-insensitivity
            res = tools.search_local_files("invoice", search_dir=temp_dir)
            assert res["status"] == "success"
            matches = res["matches"]
            assert len(matches) == 3
            assert all("invoice" in m.lower() for m in matches)

    def test_search_local_files_limit_to_5(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            for i in range(8):
                (temp_path / f"test_item_{i}.txt").write_text("data")

            res = tools.search_local_files("test_item", search_dir=temp_dir)
            assert res["status"] == "success"
            assert len(res["matches"]) == 5
            assert res["count"] == 5

    def test_search_local_files_empty_query(self):
        res = tools.search_local_files("")
        assert res["status"] == "error"
        assert res["matches"] == []


class TestOpenFileOrFolder:
    """Tests opening paths via Windows startfile or fallback."""

    def test_open_non_existent_path(self):
        res = tools.open_file_or_folder("C:\\path_does_not_exist_xyz_9999.txt")
        assert res["status"] == "error"
        assert "does not exist" in res["message"].lower()

    def test_open_existing_temp_file(self):
        with tempfile.NamedTemporaryFile(delete=False) as tf:
            tf.write(b"Hello Windows Voice Assistant")
            temp_path = tf.name

        try:
            with patch("os.startfile", create=True) as mock_startfile:
                res = tools.open_file_or_folder(temp_path)
                assert res["status"] == "success"
                mock_startfile.assert_called_once_with(temp_path)
        finally:
            if os.path.exists(temp_path):
                os.remove(temp_path)


class TestAgentToolDispatch:
    """Tests the tool execution dispatch in the orchestrator agent."""

    def test_agent_tool_dispatch_dict_args(self):
        from agent import VoiceAssistantAgent
        agent = VoiceAssistantAgent(init_whisper=False, init_tts=False)

        with patch("webbrowser.open", return_value=True):
            res = agent.execute_tool("google_search", {"query": "python pytest"})
            assert res["status"] == "success"

    def test_agent_tool_dispatch_json_string_args(self):
        from agent import VoiceAssistantAgent
        agent = VoiceAssistantAgent(init_whisper=False, init_tts=False)

        with patch("webbrowser.open", return_value=True):
            res = agent.execute_tool("google_search", '{"query": "machine learning"}')
            assert res["status"] == "success"

    def test_agent_tool_dispatch_unknown_function(self):
        from agent import VoiceAssistantAgent
        agent = VoiceAssistantAgent(init_whisper=False, init_tts=False)

        res = agent.execute_tool("unknown_tool_xyz", {})
        assert res["status"] == "error"
        assert "unknown" in res["message"].lower()


class TestAudioServices:
    """Verifies Whisper model fallback and non-blocking TTS services."""

    def test_whisper_cuda_fallback_to_cpu(self):
        from audio import WhisperTranscriber

        with patch("faster_whisper.WhisperModel") as mock_whisper_cls:
            # First call (CUDA float16) fails, second call (CUDA int8) fails, third (CPU) succeeds
            mock_whisper_cls.side_effect = [
                RuntimeError("CUDA float16 error"),
                RuntimeError("CUDA int8 error"),
                MagicMock()
            ]

            transcriber = WhisperTranscriber()
            assert transcriber.device == "cpu"
            assert transcriber.compute_type == "int8"
            assert mock_whisper_cls.call_count == 3

    def test_tts_service_non_blocking(self):
        from audio import TextToSpeechService
        import time

        tts = TextToSpeechService()
        # Verify speak returns immediately (non-blocking)
        t0 = time.time()
        tts.speak("Testing non-blocking speech")
        elapsed = time.time() - t0
        assert elapsed < 0.2  # Should return virtually instantly

        tts.stop()


class TestReadFileContents:
    """Verifies safe text inspection and encoding handling for local files."""

    def test_read_valid_text_file(self):
        with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as tf:
            tf.write("Line 1: Local Voice Assistant\nLine 2: Multi-step tool chaining")
            path = tf.name

        try:
            res = tools.read_file_contents(path)
            assert res["status"] == "success"
            assert "Multi-step tool chaining" in res["content"]
            assert res["truncated"] is False
            assert res["chars_read"] > 0
        finally:
            if os.path.exists(path):
                os.remove(path)

    def test_read_file_truncation(self):
        with tempfile.NamedTemporaryFile("w", suffix=".md", delete=False, encoding="utf-8") as tf:
            tf.write("A" * 600)
            path = tf.name

        try:
            res = tools.read_file_contents(path, max_chars=100)
            assert res["status"] == "success"
            assert res["truncated"] is True
            assert "Truncated" in res["content"]
        finally:
            if os.path.exists(path):
                os.remove(path)

    def test_read_non_existent_file(self):
        res = tools.read_file_contents("C:\\non_existent_voice_file_9999.txt")
        assert res["status"] == "error"
        assert "does not exist" in res["message"].lower()

    def test_read_unsupported_file_extension(self):
        with tempfile.NamedTemporaryFile("wb", suffix=".bin", delete=False) as tf:
            tf.write(b"\x00\x01\x02\x03")
            path = tf.name

        try:
            res = tools.read_file_contents(path)
            assert res["status"] == "error"
            assert "unsupported" in res["message"].lower()
        finally:
            if os.path.exists(path):
                os.remove(path)

    def test_read_fallback_encoding(self):
        with tempfile.NamedTemporaryFile("wb", suffix=".log", delete=False) as tf:
            # Write bytes that fail standard UTF-8 (e.g. latin-1 accented bytes)
            tf.write(b"Status check: Caf\xe9 and Cr\xe8me log entry")
            path = tf.name

        try:
            res = tools.read_file_contents(path)
            assert res["status"] == "success"
            assert "Café" in res["content"] or "Caf" in res["content"]
        finally:
            if os.path.exists(path):
                os.remove(path)


class TestGetSystemStatus:
    """Verifies real-time system metrics retrieval via psutil."""

    def test_get_system_status_success(self):
        res = tools.get_system_status()
        assert res["status"] == "success"
        metrics = res["metrics"]
        assert "cpu_percent" in metrics
        assert "ram_used_gb" in metrics
        assert "ram_total_gb" in metrics
        assert "disk_free_gb" in metrics
        assert "battery" in metrics
        assert "summary" in res
        assert "CPU:" in res["summary"]

    @patch("psutil.cpu_percent", side_effect=RuntimeError("psutil hardware sensor failure"))
    def test_get_system_status_error_handling(self, mock_psutil):
        res = tools.get_system_status()
        assert res["status"] == "error"
        assert "psutil hardware sensor failure" in res["message"]


class TestSystemControl:
    """Verifies media and workstation control commands."""

    @pytest.mark.parametrize("action", [
        "volume_up",
        "volume_down",
        "mute",
        "play_pause",
        "next_track",
    ])
    @patch("keyboard.send")
    def test_media_control_actions(self, mock_key_send, action):
        res = tools.system_control(action)
        assert res["status"] == "success"
        assert res["action"] == action
        mock_key_send.assert_called_once()

    def test_lock_screen_action(self):
        with patch("ctypes.windll", create=True) as native:
            mock_lock = native.user32.LockWorkStation
            res = tools.system_control("lock_screen")
            assert res["status"] == "success"
            assert res["action"] == "lock_screen"
            mock_lock.assert_called_once()

    def test_screenshot_action(self):
        from PIL import Image
        mock_image = Image.new("RGB", (100, 100), color="blue")

        with patch("PIL.ImageGrab.grab", return_value=mock_image):
            res = tools.system_control("screenshot")
            assert res["status"] == "success"
            assert res["action"] == "screenshot"
            saved_path = res.get("file_path")
            assert saved_path and os.path.exists(saved_path)
            # Cleanup created screenshot file
            os.remove(saved_path)

    def test_unknown_system_action(self):
        res = tools.system_control("unknown_fake_action")
        assert res["status"] == "error"
        assert "unknown system action" in res["message"].lower()


class TestMultiStepToolChaining:
    """Verifies agent.py multi-step tool chaining, safety turn caps, and rolling history."""

    def test_multi_step_sequential_tool_calls(self):
        from agent import VoiceAssistantAgent

        agent = VoiceAssistantAgent(init_whisper=False, init_tts=False)

        # Step 1: LLM requests search_local_files
        resp_turn1 = MagicMock()
        resp_turn1.message = {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "function": {
                        "name": "search_local_files",
                        "arguments": {"filename_query": "config"}
                    }
                }
            ]
        }

        # Step 2: LLM requests get_system_status
        resp_turn2 = MagicMock()
        resp_turn2.message = {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "function": {
                        "name": "get_system_status",
                        "arguments": {}
                    }
                }
            ]
        }

        # Step 3: LLM returns final natural language summary
        resp_turn3 = MagicMock()
        resp_turn3.message = {
            "role": "assistant",
            "content": "I found the config file and system CPU is healthy at 15%.",
            "tool_calls": None
        }

        with patch("ollama.Client") as mock_client_cls:
            mock_client = mock_client_cls.return_value
            mock_client.chat.side_effect = [resp_turn1, resp_turn2, resp_turn3]

            final_reply = agent.process_user_query("Find config and check system status", max_tool_turns=4)

            assert "I found the config file" in final_reply
            assert mock_client.chat.call_count == 3
            # Check tool results were appended to conversation
            tool_msgs = [m for m in agent.messages if m.get("role") == "tool"]
            assert len(tool_msgs) == 2

    def test_agent_phase4_clipboard_and_active_window_workflow(self):
        from agent import VoiceAssistantAgent

        agent = VoiceAssistantAgent(init_whisper=False, init_tts=False, init_hud=False)

        # Step 1: LLM calls read_clipboard and get_active_window_info
        resp_turn1 = MagicMock()
        resp_turn1.message = {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "function": {
                        "name": "read_clipboard",
                        "arguments": {"max_chars": 2000}
                    }
                },
                {
                    "function": {
                        "name": "get_active_window_info",
                        "arguments": {}
                    }
                }
            ]
        }

        # Step 2: LLM calls write_clipboard
        resp_turn2 = MagicMock()
        resp_turn2.message = {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "function": {
                        "name": "write_clipboard",
                        "arguments": {"text": "Cleaned clipboard text"}
                    }
                }
            ]
        }

        # Step 3: LLM returns final response
        resp_turn3 = MagicMock()
        resp_turn3.message = {
            "role": "assistant",
            "content": "You are in VSCode, and I updated your clipboard.",
            "tool_calls": None
        }

        with patch("ollama.Client") as mock_client_cls, \
             patch("pyperclip.paste", return_value="raw code"), \
             patch("pyperclip.copy") as mock_copy, \
             patch("tools.get_active_window_info", return_value={"status": "success", "title": "test.py", "process_name": "Code.exe"}):

            mock_client = mock_client_cls.return_value
            mock_client.chat.side_effect = [resp_turn1, resp_turn2, resp_turn3]

            reply = agent.process_user_query("Check what I copied and where I am")

            assert "You are in VSCode" in reply
            mock_copy.assert_called_once_with("Cleaned clipboard text")
            assert mock_client.chat.call_count == 3
            # Verify HUD state transitions occurred
            assert agent.hud.current_state in ("speaking", "idle")

    def test_agent_phase5_memory_and_todo_workflow(self):
        from agent import VoiceAssistantAgent
        import memory

        with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tf:
            temp_db = tf.name
        old_path = memory.get_db_path()
        memory.set_db_path(temp_db)

        try:
            agent = VoiceAssistantAgent(init_whisper=False, init_tts=False, init_hud=False)

            # Turn 1: Save memory and add to-do task
            resp_turn1 = MagicMock()
            resp_turn1.message = {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "function": {
                            "name": "save_memory",
                            "arguments": {"topic": "project_deadline", "detail": "Deliver Phase 5 by Friday"}
                        }
                    },
                    {
                        "function": {
                            "name": "manage_todo",
                            "arguments": {"action": "add", "task_title": "Finish Phase 5 testing"}
                        }
                    }
                ]
            }

            # Turn 2: Recall memory and list tasks
            resp_turn2 = MagicMock()
            resp_turn2.message = {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "function": {
                            "name": "recall_memory",
                            "arguments": {"search_query": "deadline"}
                        }
                    },
                    {
                        "function": {
                            "name": "manage_todo",
                            "arguments": {"action": "list"}
                        }
                    }
                ]
            }

            # Turn 3: Final spoken answer
            resp_turn3 = MagicMock()
            resp_turn3.message = {
                "role": "assistant",
                "content": "I remembered your deadline and added the task to your list.",
                "tool_calls": None
            }

            with patch("ollama.Client") as mock_client_cls:
                mock_client = mock_client_cls.return_value
                mock_client.chat.side_effect = [resp_turn1, resp_turn2, resp_turn3]

                reply = agent.process_user_query("Remember my deadline is Friday and add to-do")
                assert "deadline" in reply
                assert mock_client.chat.call_count == 3

                # Verify records exist in SQLite DB
                mem_check = memory.recall_memory("deadline")
                assert mem_check["count"] == 1
                assert "Friday" in mem_check["memories"][0]["detail"]

                todo_check = memory.manage_todo("list")
                assert todo_check["count"] == 1
                assert "Finish Phase 5" in todo_check["tasks"][0]["title"]
        finally:
            memory.set_db_path(old_path)
            if os.path.exists(temp_db):
                try:
                    os.remove(temp_db)
                except Exception:
                    pass

    def test_four_turn_safety_cap(self):
        from agent import VoiceAssistantAgent

        agent = VoiceAssistantAgent(init_whisper=False, init_tts=False)

        # LLM indefinitely returns tool calls
        infinite_tool_resp = MagicMock()
        infinite_tool_resp.message = {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "function": {
                        "name": "get_system_status",
                        "arguments": {}
                    }
                }
            ]
        }

        final_summary_resp = MagicMock()
        final_summary_resp.message = {
            "role": "assistant",
            "content": "Terminated at 4-turn safety cap.",
            "tool_calls": None
        }

        with patch("ollama.Client") as mock_client_cls:
            mock_client = mock_client_cls.return_value
            # 4 loop calls returning tool_calls, plus 1 final summarization call
            mock_client.chat.side_effect = [
                infinite_tool_resp,
                infinite_tool_resp,
                infinite_tool_resp,
                infinite_tool_resp,
                final_summary_resp
            ]

            res = agent.process_user_query("Check status repeatedly", max_tool_turns=4)
            assert res == "Terminated at 4-turn safety cap."
            # Verified exactly 4 turns + 1 final summary call
            assert mock_client.chat.call_count == 5

    def test_rolling_conversation_history_retention(self):
        from agent import VoiceAssistantAgent

        agent = VoiceAssistantAgent(init_whisper=False, init_tts=False)
        # Populate history with 20 dummy messages
        for i in range(20):
            agent.messages.append({"role": "user" if i % 2 == 0 else "assistant", "content": f"msg {i}"})

        # Apply trim
        agent._trim_history(max_history_messages=10)

        # Must keep system prompt at index 0, followed by the latest 10 messages
        assert len(agent.messages) == 11
        assert agent.messages[0]["role"] == "system"
        assert agent.messages[-1]["content"] == "msg 19"
        assert agent.messages[1]["content"] == "msg 10"


class TestAudioFeedbackBeep:
    """Verifies audio beep feedback for silent background execution."""

    def test_play_feedback_beep_start_and_stop(self):
        from audio import play_feedback_beep

        with patch("winsound.Beep") as mock_beep:
            play_feedback_beep(start=True)
            mock_beep.assert_called_once_with(1000, 120)

            mock_beep.reset_mock()
            play_feedback_beep(start=False)
            mock_beep.assert_called_once_with(600, 120)


class TestWebResearch:
    """Verifies live and mocked web research functionality."""

    def test_web_research_empty_query(self):
        res = tools.web_research("   ")
        assert res["status"] == "error"
        assert "empty" in res["message"].lower()

    def test_web_research_mocked(self):
        mock_html = """
        <html>
            <body>
                <a class="result-link" href="https://www.python.org">Python Official Site</a>
                <td class="result-snippet">Python is a programming language that lets you work quickly.</td>
                <a class="result-link" href="https://docs.python.org">Python Documentation</a>
                <td class="result-snippet">Comprehensive guides and references for Python standard library.</td>
            </body>
        </html>
        """
        mock_resp = MagicMock()
        mock_resp.read.return_value = mock_html.encode("utf-8")
        mock_resp.__enter__.return_value = mock_resp

        with patch("urllib.request.urlopen", return_value=mock_resp):
            res = tools.web_research("python tutorials", max_results=2)
            assert res["status"] == "success"
            assert res["count"] == 2
            assert res["results"][0]["title"] == "Python Official Site"
            assert res["results"][0]["url"] == "https://www.python.org"
            assert "programming language" in res["results"][0]["snippet"]

    def test_web_research_live_sanity(self):
        res = tools.web_research("Python programming", max_results=2)
        assert res["status"] in ("success", "error")
        if res["status"] == "success":
            assert len(res["results"]) > 0
            assert "url" in res["results"][0]
            assert "title" in res["results"][0]
        else:
            assert "connectivity" in res["message"].lower() or "error" in res["message"].lower()


class TestReadWebpage:
    """Verifies webpage navigation, HTML cleaning with BeautifulSoup, and truncation."""

    def test_read_webpage_empty_url(self):
        res = tools.read_webpage("")
        assert res["status"] == "error"
        assert "empty" in res["message"].lower()

    def test_read_webpage_clean_extraction(self):
        dirty_html = """
        <html>
            <head>
                <title>Test Page Title</title>
                <style>body { color: red; }</style>
                <script>console.log("tracking code");</script>
            </head>
            <body>
                <header><nav><a href="/home">Home</a></nav></header>
                <main>
                    <h1>Article Header</h1>
                    <p>This is clean, valuable article body text that should be kept.</p>
                </main>
                <footer><p>Copyright 2026</p></footer>
            </body>
        </html>
        """
        mock_resp = MagicMock()
        mock_resp.read.return_value = dirty_html.encode("utf-8")
        mock_resp.__enter__.return_value = mock_resp

        with patch("playwright.sync_api.sync_playwright", side_effect=Exception("Playwright mock bypass")), \
             patch("urllib.request.urlopen", return_value=mock_resp):

            res = tools.read_webpage("https://example.com/test-article")
            assert res["status"] == "success"
            assert res["title"] == "Test Page Title"
            assert "clean, valuable article body text" in res["content"]
            assert "tracking code" not in res["content"]
            assert "color: red" not in res["content"]
            assert "Copyright" not in res["content"]

    def test_read_webpage_truncation(self):
        long_html = f"<html><head><title>Long</title></head><body><p>{'Word ' * 1000}</p></body></html>"
        mock_resp = MagicMock()
        mock_resp.read.return_value = long_html.encode("utf-8")
        mock_resp.__enter__.return_value = mock_resp

        with patch("playwright.sync_api.sync_playwright", side_effect=Exception("Bypass")), \
             patch("urllib.request.urlopen", return_value=mock_resp):

            res = tools.read_webpage("https://example.com/long", max_chars=150)
            assert res["status"] == "success"
            assert res["truncated"] is True
            assert "Truncated" in res["content"]

    def test_read_webpage_live_sanity(self):
        res = tools.read_webpage("https://example.com", max_chars=1000)
        assert res["status"] == "success"
        assert res["title"] == "Example Domain"
        assert "illustrative examples" in res["content"] or "Example Domain" in res["content"]


class TestPlayYoutubeVideo:
    """Verifies YouTube search, video ID extraction, and browser launching."""

    def test_play_youtube_video_empty_topic(self):
        res = tools.play_youtube_video("")
        assert res["status"] == "error"
        assert "empty" in res["message"].lower()

    def test_play_youtube_video_extraction(self):
        mock_html = """
        <html>
            <body>
                <a href="/watch?v=dQw4w9WgXcQ">Video Title</a>
            </body>
        </html>
        """
        mock_resp = MagicMock()
        mock_resp.read.return_value = mock_html.encode("utf-8")
        mock_resp.__enter__.return_value = mock_resp

        with patch("urllib.request.urlopen", return_value=mock_resp), \
             patch("webbrowser.open", return_value=True) as mock_web_open:

            res = tools.play_youtube_video("never gonna give you up")
            assert res["status"] == "success"
            assert res["video_url"] == "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
            mock_web_open.assert_called_once_with("https://www.youtube.com/watch?v=dQw4w9WgXcQ")

    def test_play_youtube_video_fallback(self):
        with patch("urllib.request.urlopen", side_effect=Exception("Network error")), \
             patch("webbrowser.open", return_value=True) as mock_web_open:

            res = tools.play_youtube_video("jazz music")
            assert res["status"] == "success"
            assert "https://www.youtube.com/results?search_query=" in res["video_url"]
            mock_web_open.assert_called_once()


class TestClipboardTools:
    """Verifies clipboard reading and writing tools."""

    @patch("pyperclip.paste", return_value="def hello_world():\n    return 'ira'")
    def test_read_clipboard_success(self, mock_paste):
        res = tools.read_clipboard()
        assert res["status"] == "success"
        assert "hello_world" in res["content"]
        assert res["chars_read"] > 0
        assert res["truncated"] is False
        mock_paste.assert_called_once()

    @patch("pyperclip.paste", return_value="")
    def test_read_clipboard_empty(self, mock_paste):
        res = tools.read_clipboard()
        assert res["status"] == "error"
        assert "empty" in res["message"].lower()

    @patch("pyperclip.paste", return_value="abcde" * 200)
    def test_read_clipboard_truncation(self, mock_paste):
        res = tools.read_clipboard(max_chars=50)
        assert res["status"] == "success"
        assert res["truncated"] is True
        assert res["original_length"] == 1000
        assert "Truncated" in res["content"]

    @patch("pyperclip.paste", side_effect=Exception("Clipboard unavailable"))
    def test_read_clipboard_exception(self, mock_paste):
        res = tools.read_clipboard()
        assert res["status"] == "error"
        assert "Clipboard unavailable" in res["message"]

    @patch("pyperclip.copy")
    def test_write_clipboard_success(self, mock_copy):
        sample_text = "git commit -m 'feat: Phase 4 upgrade'"
        res = tools.write_clipboard(sample_text)
        assert res["status"] == "success"
        assert res["chars_copied"] == len(sample_text)
        mock_copy.assert_called_once_with(sample_text)

    def test_write_clipboard_none(self):
        res = tools.write_clipboard(None)
        assert res["status"] == "error"
        assert "null" in res["message"].lower()

    @patch("pyperclip.copy", side_effect=Exception("Lock error"))
    def test_write_clipboard_exception(self, mock_copy):
        res = tools.write_clipboard("some text")
        assert res["status"] == "error"
        assert "Lock error" in res["message"]


class TestGetActiveWindowInfo:
    """Verifies active foreground window title and process detection."""

    def test_get_active_window_info_success(self):
        mock_user32 = MagicMock()
        mock_user32.GetForegroundWindow.return_value = 12345
        sample_title = "agent.py - VSCode"
        mock_user32.GetWindowTextLengthW.return_value = len(sample_title)

        def fake_get_text(hwnd, buf, length):
            buf.value = sample_title
            return len(sample_title)

        mock_user32.GetWindowTextW.side_effect = fake_get_text

        def fake_get_pid(hwnd, byref_pid):
            byref_pid._obj.value = 5432
            return 1

        mock_user32.GetWindowThreadProcessId.side_effect = fake_get_pid

        mock_proc = MagicMock()
        mock_proc.name.return_value = "Code.exe"

        with patch("ctypes.windll", SimpleNamespace(user32=mock_user32), create=True), \
             patch("psutil.Process", return_value=mock_proc):
            res = tools.get_active_window_info()
            assert res["status"] == "success"
            assert res["title"] == "agent.py - VSCode"
            assert res["process_name"] == "Code.exe"
            assert res["pid"] == 5432

    def test_get_active_window_info_no_foreground_window(self):
        mock_user32 = MagicMock()
        mock_user32.GetForegroundWindow.return_value = 0

        with patch("ctypes.windll", SimpleNamespace(user32=mock_user32), create=True):
            res = tools.get_active_window_info()
            assert res["status"] == "success"
            assert res["title"] == "None"
            assert res["pid"] == 0

    def test_get_active_window_info_process_lookup_error(self):
        import psutil
        mock_user32 = MagicMock()
        mock_user32.GetForegroundWindow.return_value = 9999
        mock_user32.GetWindowTextLengthW.return_value = 4

        def fake_get_text(hwnd, buf, length):
            buf.value = "Test"
            return 4

        mock_user32.GetWindowTextW.side_effect = fake_get_text

        def fake_get_pid(hwnd, byref_pid):
            byref_pid._obj.value = 8888
            return 1

        mock_user32.GetWindowThreadProcessId.side_effect = fake_get_pid

        with patch("ctypes.windll", SimpleNamespace(user32=mock_user32), create=True), \
             patch("psutil.Process", side_effect=psutil.NoSuchProcess(8888)):
            res = tools.get_active_window_info()
            assert res["status"] == "success"
            assert res["title"] == "Test"
            assert res["process_name"] == "Unknown"

    def test_get_active_window_info_exception(self):
        mock_user32 = MagicMock()
        mock_user32.GetForegroundWindow.side_effect = Exception("OS query failure")

        with patch("ctypes.windll", SimpleNamespace(user32=mock_user32), create=True):
            res = tools.get_active_window_info()
            assert res["status"] == "error"
            assert "OS query failure" in res["message"]


class TestStatusHUD:
    """Verifies floating StatusHUD overlay state transitions and thread safety."""

    def test_status_hud_disabled(self):
        from hud import StatusHUD

        hud = StatusHUD(enabled=False)
        assert hud.enabled is False
        assert hud.available is False

        # Verify state helpers don't crash when disabled
        hud.listening()
        hud.thinking("testing")
        hud.running_tool("read_clipboard")
        hud.speaking("sample response")
        hud.idle()
        hud.stop()

    def test_status_hud_queue_transitions(self):
        from hud import StatusHUD

        hud = StatusHUD(enabled=False)

        # 1. Listening
        hud.listening()
        assert hud.current_state == "listening"
        assert "Listening" in hud.displayed_text
        state, text = hud.queue.get_nowait()
        assert state == "listening"

        # 2. Thinking
        hud.thinking("Summarize what I copied to clipboard")
        assert hud.current_state == "thinking"
        assert "Thinking" in hud.displayed_text
        state, text = hud.queue.get_nowait()
        assert state == "thinking"
        assert "Summarize" in text

        # 3. Tool execution
        hud.running_tool("read_clipboard")
        assert hud.current_state == "tool"
        assert "Running" in hud.displayed_text
        assert "read_clipboard" in hud.displayed_text
        state, text = hud.queue.get_nowait()
        assert state == "tool"
        assert text == "read_clipboard"

        # 4. Speaking
        hud.speaking("Here is the summary of your clipboard code.")
        assert hud.current_state == "speaking"
        assert "summary" in hud.displayed_text
        state, text = hud.queue.get_nowait()
        assert state == "speaking"

        # 5. Idle
        hud.idle()
        assert hud.current_state == "idle"
        state, text = hud.queue.get_nowait()
        assert state == "idle"

    def test_status_hud_enabled_thread(self):
        from hud import StatusHUD
        import time

        hud = StatusHUD(enabled=True)
        time.sleep(0.1)
        assert hud.enabled is True

        hud.listening()
        hud.thinking("test query")
        hud.running_tool("get_active_window_info")
        hud.speaking("Done!")
        hud.idle()

        hud.stop()
        assert hud._stop_event.is_set()

    def test_status_hud_headless_graceful_failure(self):
        from hud import StatusHUD

        with patch("tkinter.Tk", side_effect=Exception("No display available")):
            hud = StatusHUD(enabled=True)
            assert hud.available is False
            # Ensure calling methods doesn't crash
            hud.listening()
            hud.thinking("test")
            hud.idle()
            hud.stop()


class TestMemoryDatabase:
    """Verifies SQLite long-term memory and to-do task management."""

    @pytest.fixture(autouse=True)
    def setup_temp_db(self):
        import memory
        with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tf:
            temp_db = tf.name
        old_path = memory.get_db_path()
        memory.set_db_path(temp_db)
        yield temp_db
        memory.set_db_path(old_path)
        if os.path.exists(temp_db):
            try:
                os.remove(temp_db)
            except Exception:
                pass

    def test_save_and_recall_memory_by_topic(self):
        # Save memory
        res_save = tools.save_memory("favorite_coffee", "Oat milk vanilla latte")
        assert res_save["status"] == "success"
        assert res_save["id"] > 0
        assert res_save["topic"] == "favorite_coffee"

        # Recall by topic query
        res_recall = tools.recall_memory("coffee")
        assert res_recall["status"] == "success"
        assert res_recall["count"] == 1
        assert res_recall["memories"][0]["topic"] == "favorite_coffee"
        assert "Oat milk" in res_recall["memories"][0]["detail"]

    def test_recall_memory_by_detail(self):
        tools.save_memory("home_wifi", "Password is SecretKey2026")
        res = tools.recall_memory("SecretKey")
        assert res["status"] == "success"
        assert res["count"] == 1
        assert res["memories"][0]["topic"] == "home_wifi"

    def test_recall_memory_empty_query_returns_recent(self):
        tools.save_memory("topic1", "detail 1")
        tools.save_memory("topic2", "detail 2")
        res = tools.recall_memory("")
        assert res["status"] == "success"
        assert res["count"] == 2

    def test_recall_memory_no_matches(self):
        res = tools.recall_memory("nonexistent_xyz")
        assert res["status"] == "success"
        assert res["count"] == 0
        assert res["memories"] == []

    def test_save_memory_empty_fields_error(self):
        res1 = tools.save_memory("", "some detail")
        assert res1["status"] == "error"
        assert "empty" in res1["message"].lower()

        res2 = tools.save_memory("topic", "")
        assert res2["status"] == "error"

    def test_manage_todo_add_and_list(self):
        res_add = tools.manage_todo("add", task_title="Prepare Phase 5 demo")
        assert res_add["status"] == "success"
        assert res_add["action"] == "add"
        assert res_add["task_id"] > 0
        assert res_add["task_status"] == "pending"

        res_list = tools.manage_todo("list")
        assert res_list["status"] == "success"
        assert res_list["count"] == 1
        assert res_list["tasks"][0]["title"] == "Prepare Phase 5 demo"
        assert res_list["tasks"][0]["status"] == "pending"

    def test_manage_todo_complete_by_id(self):
        res_add = tools.manage_todo("add", task_title="Review pull request")
        tid = res_add["task_id"]

        res_comp = tools.manage_todo("complete", task_id=tid)
        assert res_comp["status"] == "success"
        assert res_comp["task_id"] == tid

        res_list = tools.manage_todo("list")
        assert res_list["tasks"][0]["status"] == "completed"

    def test_manage_todo_complete_by_title(self):
        tools.manage_todo("add", task_title="Buy groceries")
        res_comp = tools.manage_todo("complete", task_title="groceries")
        assert res_comp["status"] == "success"

        res_list = tools.manage_todo("list")
        assert res_list["tasks"][0]["status"] == "completed"

    def test_manage_todo_delete(self):
        res_add = tools.manage_todo("add", task_title="Task to delete")
        tid = res_add["task_id"]

        res_del = tools.manage_todo("delete", task_id=tid)
        assert res_del["status"] == "success"

        res_list = tools.manage_todo("list")
        assert res_list["count"] == 0

    def test_manage_todo_errors(self):
        # Empty title on add
        res1 = tools.manage_todo("add", task_title="")
        assert res1["status"] == "error"

        # Missing ID on complete
        res2 = tools.manage_todo("complete", task_id=0)
        assert res2["status"] == "error"

        # Complete non-existent ID
        res3 = tools.manage_todo("complete", task_id=9999)
        assert res3["status"] == "error"

        # Invalid action
        res4 = tools.manage_todo("invalid_action")
        assert res4["status"] == "error"


class TestNeuralTTS:
    """Verifies edge-tts neural voice generation and seamless offline fallback."""

    def test_tts_neural_edge_tts_flow(self):
        from audio import TextToSpeechService
        import time

        on_done_mock = MagicMock()
        with patch.object(TextToSpeechService, "_speak_with_edge_tts", return_value=True) as mock_edge:
            tts = TextToSpeechService(engine_type="edge")
            tts.speak("Testing neural edge tts synthesis", on_done=on_done_mock)
            time.sleep(0.3)
            tts.stop()

            mock_edge.assert_called_once_with("Testing neural edge tts synthesis")
            on_done_mock.assert_called_once()

    def test_tts_fallback_to_pyttsx3_when_edge_fails(self):
        from audio import TextToSpeechService
        import time

        on_done_mock = MagicMock()
        mock_pyttsx3 = MagicMock()

        with patch.object(TextToSpeechService, "_speak_with_edge_tts", side_effect=Exception("ConnectionRefused")), \
             patch("pyttsx3.init", return_value=mock_pyttsx3):

            tts = TextToSpeechService(engine_type="edge")
            tts.speak("Testing offline fallback speech", on_done=on_done_mock)
            time.sleep(0.4)
            tts.stop()

            # Verify pyttsx3 fallback was executed
            mock_pyttsx3.say.assert_called_once_with("Testing offline fallback speech")
            mock_pyttsx3.runAndWait.assert_called_once()
            on_done_mock.assert_called_once()

    def test_tts_direct_pyttsx3_engine_option(self):
        from audio import TextToSpeechService
        import time

        mock_pyttsx3 = MagicMock()
        with patch.object(TextToSpeechService, "_speak_with_edge_tts") as mock_edge, \
             patch("pyttsx3.init", return_value=mock_pyttsx3):

            tts = TextToSpeechService(engine_type="pyttsx3")
            tts.speak("Direct offline speech")
            time.sleep(0.3)
            tts.stop()

            # edge-tts should NOT be called when configured to pyttsx3
            mock_edge.assert_not_called()
            mock_pyttsx3.say.assert_called_once_with("Direct offline speech")


class TestAnalyzeScreen:
    """Tests desktop screen vision capture, Ollama vision query, and active window fallback."""

    @patch("PIL.ImageGrab.grab")
    @patch("ollama.Client")
    def test_analyze_screen_vision_success(self, mock_ollama_client_cls, mock_grab):
        from PIL import Image
        mock_img = Image.new("RGB", (64, 64), color="white")
        mock_grab.return_value = mock_img

        mock_client_instance = MagicMock()
        mock_ollama_client_cls.return_value = mock_client_instance
        mock_response = MagicMock()
        mock_response.message = {"role": "assistant", "content": "I see VS Code open with Python code."}
        mock_client_instance.chat.return_value = mock_response

        result = tools.analyze_screen(question="What is on my screen?")
        assert result["status"] == "success"
        assert result["mode"] == "vision_model"
        assert result["model"] == "moondream"
        assert "VS Code open" in result["analysis"]
        mock_grab.assert_called_once()
        mock_client_instance.chat.assert_called_once()

    @patch("PIL.ImageGrab.grab")
    @patch("ollama.Client")
    @patch("tools.get_active_window_info")
    def test_analyze_screen_vision_failure_fallback(self, mock_active_win, mock_ollama_client_cls, mock_grab):
        from PIL import Image
        mock_img = Image.new("RGB", (64, 64), color="white")
        mock_grab.return_value = mock_img

        mock_client_instance = MagicMock()
        mock_ollama_client_cls.return_value = mock_client_instance
        mock_client_instance.chat.side_effect = Exception("model 'moondream' not found")

        mock_active_win.return_value = {
            "status": "success",
            "title": "Visual Studio Code - test_tools.py",
            "process_name": "Code.exe",
            "pid": 1234,
        }

        result = tools.analyze_screen(question="Look at my screen")
        assert result["status"] == "partial"
        assert result["is_visual"] is False
        assert result["mode"] == "fallback_window_context"
        assert "ollama pull moondream" in result["analysis"].lower()
        assert "Visual Studio Code" in result["analysis"]
        assert result["pull_instruction"] == "ollama pull moondream"

    @patch("PIL.ImageGrab.grab", side_effect=OSError("screen grab failed"))
    @patch("tools.get_active_window_info")
    def test_analyze_screen_grab_failure_fallback(self, mock_active_win, mock_grab):
        mock_active_win.return_value = {
            "status": "success",
            "title": "Calculator",
            "process_name": "calc.exe",
            "pid": 5678,
        }

        result = tools.analyze_screen()
        assert result["status"] == "partial"
        assert result["is_visual"] is False
        assert result["mode"] == "fallback_window_context"
        assert "Calculator" in result["analysis"]


class TestSystemTray:
    """Verifies Windows System Tray icon rendering, lifecycle, and menu handlers."""

    def test_create_tray_icon_image(self):
        from tray import create_tray_icon_image
        img = create_tray_icon_image(size=64)
        assert img is not None
        assert img.size == (64, 64)
        assert img.mode == "RGBA"

    def test_system_tray_disabled(self):
        from tray import SystemTrayIcon
        tray = SystemTrayIcon(enabled=False)
        assert tray.enabled is False
        assert tray._thread is None
        # Stop should be safe and idempotent
        tray.stop()

    def test_system_tray_callbacks(self):
        from tray import SystemTrayIcon

        listen_mock = MagicMock()
        hud_mock = MagicMock()
        history_mock = MagicMock()
        exit_mock = MagicMock()

        tray = SystemTrayIcon(
            enabled=False,
            on_trigger_listen=listen_mock,
            on_show_hud=hud_mock,
            on_clear_history=history_mock,
            on_exit=exit_mock,
        )

        tray._handle_trigger_listen()
        listen_mock.assert_called_once()

        tray._handle_show_hud()
        hud_mock.assert_called_once()

        tray._handle_clear_history()
        history_mock.assert_called_once()

        tray._handle_exit()
        exit_mock.assert_called_once()

    def test_system_tray_headless_pystray_error(self):
        import time
        from tray import SystemTrayIcon
        with patch("pystray.Icon.run", side_effect=Exception("No graphics display")):
            tray = SystemTrayIcon(enabled=True)
            time.sleep(0.2)
            assert tray.available is False
            tray.stop()


class TestAgentTrayAndScreenIntegration:
    """Verifies agent integration with system tray and screen vision tools."""

    def test_agent_tray_initialization_and_clear_history(self):
        from agent import VoiceAssistantAgent
        agent = VoiceAssistantAgent(
            init_whisper=False,
            init_tts=False,
            init_hud=False,
            init_tray=False,
        )

        # Add dummy messages
        agent.messages.append({"role": "user", "content": "look at my screen"})
        agent.messages.append({"role": "assistant", "content": "You have a browser open."})
        assert len(agent.messages) == 3

        agent.clear_history()
        assert len(agent.messages) == 1
        assert agent.messages[0]["role"] == "system"

        agent.stop()

    def test_agent_analyze_screen_tool_dispatch(self):
        mock_analyze_fn = MagicMock(return_value={
            "status": "success",
            "mode": "vision_model",
            "analysis": "A Python terminal running pytest is visible on the monitor.",
        })

        with patch.dict("tools.AVAILABLE_FUNCTIONS", {"analyze_screen": mock_analyze_fn}):
            from agent import VoiceAssistantAgent
            agent = VoiceAssistantAgent(
                init_whisper=False,
                init_tts=False,
                init_hud=False,
                init_tray=False,
            )

            # Emulate agent dispatching analyze_screen tool
            res = agent.execute_tool("analyze_screen", {"question": "What error is on my screen?"})
            assert res["status"] == "success"
            assert "Python terminal" in res["analysis"]
            mock_analyze_fn.assert_called_once_with(question="What error is on my screen?")
            agent.stop()


class TestOllamaBootstrapper:
    """Verifies Ollama server checking, auto-launching, model pulling, and VRAM unloading."""

    @patch("bootstrap.OllamaBootstrapper.is_server_reachable", return_value=True)
    def test_ensure_server_already_running(self, mock_reachable):
        from bootstrap import OllamaBootstrapper
        bs = OllamaBootstrapper(host="http://127.0.0.1:11434")
        with patch("subprocess.Popen") as mock_popen:
            ready = bs.ensure_server_running()
            assert ready is True
            mock_popen.assert_not_called()

    @patch("subprocess.Popen")
    def test_ensure_server_auto_launch(self, mock_popen):
        from bootstrap import OllamaBootstrapper
        bs = OllamaBootstrapper(host="http://127.0.0.1:11434")
        # First call False (server not running), second call True (server ready)
        with patch.object(bs, "is_server_reachable", side_effect=[False, True]):
            ready = bs.ensure_server_running(timeout=3.0)
            assert ready is True
            args, kwargs = mock_popen.call_args
            assert args[0][1] == "serve"
            assert "ollama" in args[0][0].lower()

    @patch("ollama.Client")
    def test_ensure_models_pulled_when_missing(self, mock_client_cls):
        from bootstrap import OllamaBootstrapper
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client

        # Mock installed models list containing qwen2.5:7b, but missing moondream
        mock_model_item = MagicMock()
        mock_model_item.model = "qwen2.5:7b"
        mock_client.list.return_value = MagicMock(models=[mock_model_item])
        mock_client.pull.return_value = [MagicMock(status="success")]

        bs = OllamaBootstrapper()
        results = bs.ensure_models_pulled(["qwen2.5:7b", "moondream"])

        assert results["qwen2.5:7b"] is True
        assert results["moondream"] is True
        # pull should only be invoked for missing model
        mock_client.pull.assert_called_once_with("moondream", stream=True)

    @patch("ollama.Client")
    def test_unload_models_keep_alive_zero(self, mock_client_cls):
        from bootstrap import OllamaBootstrapper
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client

        bs = OllamaBootstrapper()
        bs.unload_models(["qwen2.5:7b", "moondream"])

        assert mock_client.generate.call_count == 2
        mock_client.generate.assert_any_call(model="qwen2.5:7b", prompt="", keep_alive=0)
        mock_client.generate.assert_any_call(model="moondream", prompt="", keep_alive=0)

    def test_get_ollama_executable(self):
        from bootstrap import get_ollama_executable
        exe = get_ollama_executable()
        assert isinstance(exe, str)
        assert len(exe) > 0
        assert "ollama" in exe.lower()

    def test_is_model_installed_normalization(self):
        from bootstrap import is_model_installed
        installed = ["qwen2.5:7b", "moondream:latest", "qwen3-vl:8b-instruct-q4_K_M"]

        # Exact and canonical :latest match
        assert is_model_installed("qwen2.5:7b", installed) is True
        assert is_model_installed("moondream", installed) is True
        assert is_model_installed("moondream:latest", installed) is True

        # Prefix matching
        assert is_model_installed("qwen2.5", installed) is True

        # Non-installed model
        assert is_model_installed("llama3:8b", installed) is False

    @patch("agent.VoiceAssistantAgent._chat_with_ollama")
    def test_chat_completion_auto_recovery(self, mock_chat_ollama):
        from agent import VoiceAssistantAgent
        agent = VoiceAssistantAgent(
            init_whisper=False,
            init_tts=False,
            init_hud=False,
            init_tray=False,
        )

        # First call fails with ConnectionError, second call succeeds after auto-recovery
        mock_chat_ollama.side_effect = [
            ConnectionError("Server offline"),
            {"role": "assistant", "content": "Recovered response", "tool_calls": []},
        ]

        with patch.object(agent.bootstrapper, "ensure_server_running", return_value=True) as mock_recover:
            resp = agent._chat_completion([{"role": "user", "content": "Ping"}])
            assert resp["content"] == "Recovered response"
            mock_recover.assert_called_once()
            assert mock_chat_ollama.call_count == 2


class TestToggleSession:
    """Verifies master toggle Alt+S state transitions, bootstrapping, and immediate stop/unload."""

    def test_toggle_start_session(self):
        from agent import VoiceAssistantAgent
        agent = VoiceAssistantAgent(
            init_whisper=False,
            init_tts=False,
            init_hud=False,
            init_tray=False,
        )

        with patch.object(agent.bootstrapper, "ensure_server_running", return_value=True) as mock_srv, \
             patch.object(agent.bootstrapper, "ensure_models_pulled", return_value={"qwen2.5:7b": True}) as mock_pull:

            # Initially inactive
            assert agent.session_active is False
            assert not agent.cancel_event.is_set()

            # First toggle -> START
            started = agent.toggle_session()
            assert started is True
            assert agent.session_active is True
            assert not agent.cancel_event.is_set()
            mock_srv.assert_called_once()
            mock_pull.assert_called_once()

            # Cleanup
            agent.stop()
            assert agent.session_active is False

    def test_toggle_stop_session_and_unload(self):
        import time
        from agent import VoiceAssistantAgent
        agent = VoiceAssistantAgent(
            init_whisper=False,
            init_tts=False,
            init_hud=False,
            init_tray=False,
        )

        with patch.object(agent.bootstrapper, "ensure_server_running", return_value=True), \
             patch.object(agent.bootstrapper, "ensure_models_pulled", return_value={"qwen2.5:7b": True}), \
             patch.object(agent.bootstrapper, "unload_models") as mock_unload:

            # Start session
            agent.start_session()
            assert agent.session_active is True

            # Stop session via toggle
            stopped = agent.toggle_session()
            assert stopped is False
            assert agent.session_active is False
            assert agent.cancel_event.is_set()

            # Wait briefly for background unload thread
            time.sleep(0.3)
            mock_unload.assert_called()

            agent.stop()


class TestInterruptibleAudioAndVAD:
    """Verifies AudioRecorder VAD silence detection and instant cancellation."""

    def test_record_until_silence_immediate_cancel(self):
        import threading
        from audio import AudioRecorder
        recorder = AudioRecorder()
        cancel_evt = threading.Event()
        cancel_evt.set()

        res = recorder.record_until_silence(cancel_event=cancel_evt)
        assert res is None

    def test_record_until_silence_with_mocked_stream(self):
        import numpy as np
        from audio import AudioRecorder
        recorder = AudioRecorder(sample_rate=16000)

        # 0.1s at 16000 is 1600 samples
        chunk_speech = np.full((1600, 1), 0.05, dtype=np.float32)  # energy ~ 1638 (> 350)
        chunk_silence = np.zeros((1600, 1), dtype=np.float32)      # energy 0 (< 350)

        # Stream returns 2 speech chunks, followed by 13 silence chunks (1.3s > 1.2s silence threshold)
        chunks_sequence = [chunk_speech, chunk_speech] + [chunk_silence] * 13

        mock_stream = MagicMock()
        mock_stream.read.side_effect = [(c, False) for c in chunks_sequence]
        mock_stream.__enter__.return_value = mock_stream
        mock_stream.__exit__.return_value = None

        with patch("sounddevice.InputStream", return_value=mock_stream):
            audio = recorder.record_until_silence(
                silence_threshold=350.0,
                silence_duration=1.2,
            )
            assert audio is not None
            assert len(audio) > 0
            assert audio.ndim == 1

    def test_tts_stop_speaking_halts_playback_and_clears_queue(self):
        from audio import TextToSpeechService
        tts = TextToSpeechService(engine_type="pyttsx3")

        # Put items in queue
        tts.speak("Sentence one to interrupt")
        tts.speak("Sentence two to interrupt")

        with patch("sounddevice.stop") as mock_sd_stop:
            tts.stop_speaking()
            mock_sd_stop.assert_called_once()
            assert tts._queue.empty()
            assert not tts.is_speaking

        tts.stop()


class TestAdvancedOSAutomation:
    """Verifies PyAutoGUI typing, hotkey combinations, and terminal command execution."""

    @patch("tools.verify_foreground_window", return_value={"verified": True, "window": {"hwnd": 101, "title": "Notepad"}})
    @patch("pyautogui.write")
    def test_type_text_success(self, mock_write, mock_fg):
        res = tools.type_text("Hello from Phase 7")
        assert res["status"] == "success"
        assert res["typed_length"] == 18
        mock_write.assert_called_once_with("Hello from Phase 7", interval=0.01)

    def test_type_text_empty(self):
        res = tools.type_text("")
        assert res["status"] == "error"

    @patch("pyautogui.hotkey")
    def test_press_hotkey_success(self, mock_hotkey):
        res = tools.press_hotkey(["ctrl", "shift", "p"])
        assert res["status"] == "success"
        assert res["keys"] == ["ctrl", "shift", "p"]
        mock_hotkey.assert_called_once_with("ctrl", "shift", "p")

    def test_press_hotkey_empty(self):
        res = tools.press_hotkey([])
        assert res["status"] == "error"

    def test_run_terminal_command_success(self):
        import safety_policy
        cmd = "echo Phase7Automation"
        scope = safety_policy.compute_action_scope_hash("run_terminal_command", {"command": cmd})
        res = tools.run_terminal_command(cmd, allow_arbitrary_shell=True, explicit_confirm_scope=scope)
        assert res["status"] == "success"
        assert res["returncode"] == 0
        assert "Phase7Automation" in res["stdout"]

    def test_run_terminal_command_empty(self):
        res = tools.run_terminal_command("")
        assert res["status"] == "error"

    @patch("subprocess.run", side_effect=Exception("Terminal process failed"))
    def test_run_terminal_command_error(self, mock_run):
        import safety_policy
        cmd = "invalid_cmd"
        scope = safety_policy.compute_action_scope_hash("run_terminal_command", {"command": cmd})
        res = tools.run_terminal_command(cmd, allow_arbitrary_shell=True, explicit_confirm_scope=scope)
        assert res["status"] == "error"
        assert "failed" in res["message"].lower()


class TestParallelToolExecutionAndReAct:
    """Verifies concurrent multi-tool execution and ReAct self-correction retry loop."""

    def test_parallel_tool_dispatch(self):
        from agent import VoiceAssistantAgent
        agent = VoiceAssistantAgent(
            init_whisper=False,
            init_tts=False,
            init_hud=False,
            init_tray=False,
        )

        mock_call1 = {
            "id": "call_1",
            "type": "function",
            "function": {"name": "google_search", "arguments": {"query": "python"}}
        }
        mock_call2 = {
            "id": "call_2",
            "type": "function",
            "function": {"name": "get_system_status", "arguments": {}}
        }

        # First chat response requests 2 tools in parallel; second returns final answer
        mock_turn1 = {
            "role": "assistant",
            "content": "",
            "tool_calls": [mock_call1, mock_call2]
        }
        mock_turn2 = {
            "role": "assistant",
            "content": "All tools completed successfully.",
            "tool_calls": []
        }

        with patch.object(agent, "_chat_completion", side_effect=[mock_turn1, mock_turn2]), \
             patch.object(agent, "execute_tool", side_effect=[{"status": "success", "url": "test"}, {"status": "success", "cpu_percent": 10}]) as mock_exec:

            resp = agent.process_user_query("Search and check system status")
            assert "completed successfully" in resp
            assert mock_exec.call_count == 2

        agent.stop()

    def test_react_reflection_loop_self_correction(self):
        from agent import VoiceAssistantAgent
        agent = VoiceAssistantAgent(
            init_whisper=False,
            init_tts=False,
            init_hud=False,
            init_tray=False,
        )

        failing_call = {
            "id": "call_fail",
            "type": "function",
            "function": {"name": "read_file_contents", "arguments": {"file_path": "missing.txt"}}
        }
        corrected_call = {
            "id": "call_ok",
            "type": "function",
            "function": {"name": "read_file_contents", "arguments": {"file_path": "found.txt"}}
        }

        # 1. First response requests failing tool
        # 2. ReAct reflection requests corrected tool
        # 3. Final response completes
        mock_resp1 = {"role": "assistant", "content": "", "tool_calls": [failing_call]}
        mock_resp2 = {"role": "assistant", "content": "", "tool_calls": [corrected_call]}
        mock_resp3 = {"role": "assistant", "content": "I found the file after correcting the path.", "tool_calls": []}

        tool_side_effects = [
            {"status": "error", "message": "FileNotFoundError: missing.txt"},
            {"status": "success", "content": "Hello file content"},
        ]

        with patch.object(agent, "_chat_completion", side_effect=[mock_resp1, mock_resp2, mock_resp3]), \
             patch.object(agent, "execute_tool", side_effect=tool_side_effects) as mock_exec:

            resp = agent.process_user_query("Read the configuration file")
            assert "correcting the path" in resp
            assert mock_exec.call_count == 2

            # Verify that reflection prompt was recorded in messages
            reflection_msgs = [m for m in agent.messages if "Reason about why it failed" in str(m.get("content", ""))]
            assert len(reflection_msgs) == 1

        agent.stop()


class TestHybridProviderRouting:
    """Verifies switching between Ollama and Google Gemini provider backends."""

    def test_provider_routing_ollama(self):
        from agent import VoiceAssistantAgent
        agent = VoiceAssistantAgent(
            init_whisper=False,
            init_tts=False,
            init_hud=False,
            init_tray=False,
        )

        with patch("config.LLM_PROVIDER", "ollama"), \
             patch.object(agent, "_chat_with_ollama", return_value={"role": "assistant", "content": "Ollama response", "tool_calls": []}) as mock_ollama:

            res = agent._chat_completion([{"role": "user", "content": "Hi"}])
            assert res["content"] == "Ollama response"
            mock_ollama.assert_called_once()

        agent.stop()

    def test_provider_routing_gemini(self):
        from agent import VoiceAssistantAgent
        agent = VoiceAssistantAgent(
            init_whisper=False,
            init_tts=False,
            init_hud=False,
            init_tray=False,
        )

        with patch("config.LLM_PROVIDER", "gemini"), \
             patch.object(agent, "_chat_with_gemini", return_value={"role": "assistant", "content": "Gemini response", "tool_calls": []}) as mock_gemini:

            res = agent._chat_completion([{"role": "user", "content": "Hi"}])
            assert res["content"] == "Gemini response"
            mock_gemini.assert_called_once()

        agent.stop()


class TestStreamingTTS:
    """Verifies low-latency sentence splitting and pipelined synthesis."""

    def test_split_into_sentences(self):
        from audio import split_into_sentences
        text = "Hello there! This is Ira. How can I help you today? Let's get started."
        sentences = split_into_sentences(text)
        assert len(sentences) == 4
        assert sentences[0] == "Hello there!"
        assert sentences[1] == "This is Ira."
        assert sentences[2] == "How can I help you today?"
        assert sentences[3] == "Let's get started."

    def test_streaming_tts_enqueues_sentences(self):
        from audio import TextToSpeechService
        tts = TextToSpeechService(engine_type="pyttsx3")

        tts.speak("First sentence here. Second sentence follows. Third sentence ends.", wait=False, streaming=True)

        # Queue should contain 3 separate sentence items
        assert tts._queue.qsize() == 3
        tts.stop_speaking()
        tts.stop()



