"""Deterministic unit tests for Jarvis features, repairs, multi-provider LLM routing,
streaming TTS pipelining, persistent reminders, wake-word handling, and fast intent routing.
"""
import io
import json
import os
import tempfile
import threading
import time
from datetime import datetime
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

import config
import jarvis_features
import memory
from agent import SingleInstanceLock, VoiceAssistantAgent
from audio import AudioRecorder, TextToSpeechService
from tray import SystemTrayIcon


@pytest.fixture
def isolated_memory_db():
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tf:
        temp_db = tf.name
    old_path = memory.get_db_path()
    memory.set_db_path(temp_db)
    try:
        yield temp_db
    finally:
        memory.set_db_path(old_path)
        if os.path.exists(temp_db):
            try:
                os.remove(temp_db)
            except Exception:
                pass


class TestSafeMathEvaluator:
    def test_basic_and_scientific_math(self):
        res1 = jarvis_features.calculate_expression("2^10 + sqrt(144)")
        assert res1["status"] == "success"
        assert res1["result"] == 1036

        res2 = jarvis_features.calculate_expression("15% of 240")
        assert res2["status"] == "success"
        assert res2["result"] == 36

        res3 = jarvis_features.calculate_expression("25 times 40")
        assert res3["status"] == "success"
        assert res3["result"] == 1000

    def test_rejects_code_injection(self):
        res = jarvis_features.calculate_expression("__import__('os').system('echo pwn')")
        assert res["status"] == "error"

    def test_empty_expression_error(self):
        res = jarvis_features.calculate_expression("   ")
        assert res["status"] == "error"


class TestDurationAndTimeParsing:
    def test_parse_duration_seconds(self):
        assert jarvis_features.parse_duration_seconds("5 minutes") == 300
        assert jarvis_features.parse_duration_seconds("1 hour 30 mins") == 5400
        assert jarvis_features.parse_duration_seconds("45 seconds") == 45
        assert jarvis_features.parse_duration_seconds("half an hour") == 1800
        assert jarvis_features.parse_duration_seconds("no duration here") is None

    def test_parse_clock_time_ts_rollover(self):
        ref = datetime(2026, 11, 29, 14, 0, 0)
        ts_evening = jarvis_features.parse_clock_time_ts("6:30 PM", now=ref)
        assert ts_evening is not None
        dt_evening = datetime.fromtimestamp(ts_evening)
        assert dt_evening.day == 29 and dt_evening.hour == 18 and dt_evening.minute == 30

        ts_morning = jarvis_features.parse_clock_time_ts("9:00 AM", now=ref)
        assert ts_morning is not None
        dt_morning = datetime.fromtimestamp(ts_morning)
        assert dt_morning.day == 30 and dt_morning.hour == 9 and dt_morning.minute == 0


class TestPersistentRemindersAndScheduler:
    def test_set_list_cancel_reminders(self, isolated_memory_db):
        res_add = jarvis_features.set_timer_or_reminder(duration_text="5 minutes", message="Check tea")
        assert res_add["status"] == "success"
        assert res_add["id"] > 0

        res_list = jarvis_features.list_reminders()
        assert res_list["status"] == "success"
        assert res_list["count"] == 1
        assert res_list["reminders"][0]["message"] == "Check tea"

        res_cancel = jarvis_features.cancel_reminder(query="tea")
        assert res_cancel["status"] == "success"
        assert jarvis_features.list_reminders()["count"] == 0

    def test_scheduler_fires_due_reminder_once(self, isolated_memory_db):
        # Add an already-due reminder
        memory.add_reminder("Standup meeting", due_at=time.time() - 5.0)
        fired = []
        sched = jarvis_features.ReminderScheduler(on_due=fired.append, poll_interval_sec=0.2)
        first_batch = sched.check_once()
        second_batch = sched.check_once()

        assert len(first_batch) == 1
        assert len(fired) == 1
        assert fired[0]["message"] == "Standup meeting"
        assert len(second_batch) == 0


class TestWakeWordExtraction:
    @pytest.mark.parametrize("transcript,expected_woken,expected_cmd", [
        ("Hey Ira, open notepad", True, "open notepad"),
        ("Ira what time is it?", True, "what time is it"),
        ("Okay Ira", True, ""),
        ("Hey Jarvis, take a screenshot", True, "take a screenshot"),
        ("Let us talk about python today", False, ""),
        ("", False, ""),
    ])
    def test_extract_wake_command(self, transcript, expected_woken, expected_cmd):
        woken, cmd = jarvis_features.extract_wake_command(transcript)
        assert woken is expected_woken
        assert cmd == expected_cmd


class TestFastIntentRouter:
    def test_routes_core_jarvis_commands(self, isolated_memory_db):
        mock_exec = MagicMock(side_effect=lambda name, args: {
            "status": "success",
            "message": f"ran {name}",
            "summary": f"summary {name}",
            "reminders": [],
            "tasks": [],
            "matches": ["C:\\test.txt"],
            "results": [{"title": "Python", "snippet": "Lang"}],
            "content": "hello clip",
            "result": 36,
        })
        router = jarvis_features.FastIntentRouter(execute_fn=mock_exec)

        assert "It is " in router.try_handle("What time is it?")
        assert "Today is " in router.try_handle("What's today's date?")
        assert "Ira" in router.try_handle("Who are you?")
        assert router.try_handle("Hey Ira, open vs code") == "ran open_application"
        assert router.try_handle("volume up") == "ran system_control"
        assert router.try_handle("take a screenshot") == "ran system_control"
        assert router.try_handle("minimize window") == "ran window_control"
        assert router.try_handle("play lofi beats on youtube") == "ran play_youtube_video"
        assert router.try_handle("search google for python 3.12") == "ran google_search"
        assert router.try_handle("set a timer for 5 minutes called tea") == "ran set_timer_or_reminder"
        assert router.try_handle("what's the weather in Tokyo") == "summary get_weather"
        assert router.try_handle("give me my daily briefing") == "summary get_daily_briefing"
        assert router.try_handle("what is 15% of 240") == "ran calculate_expression"
        assert router.try_handle("Explain quantum entanglement in simple terms") is None


class TestWeatherBriefingAndWindows:
    def test_get_weather_parses_wttr_json(self):
        fake_payload = {
            "current_condition": [{
                "temp_C": "24",
                "FeelsLikeC": "25",
                "humidity": "40",
                "windspeedKmph": "12",
                "weatherDesc": [{"value": "Sunny"}],
            }],
            "nearest_area": [{
                "areaName": [{"value": "Bengaluru"}],
                "country": [{"value": "India"}],
            }],
        }
        mock_resp = MagicMock()
        mock_resp.read.return_value = json.dumps(fake_payload).encode("utf-8")
        mock_resp.__enter__.return_value = mock_resp

        with patch("urllib.request.urlopen", return_value=mock_resp):
            res = jarvis_features.get_weather("Bengaluru")
            assert res["status"] == "success"
            assert "Bengaluru" in res["summary"]
            assert "24" in res["summary"]
            assert "Sunny" in res["summary"]

    def test_get_daily_briefing_combines_sections(self, isolated_memory_db):
        memory.manage_todo("add", task_title="Review PR")
        with patch("jarvis_features.get_weather", return_value={"status": "success", "summary": "Sunny 25C."}), \
             patch("tools.get_system_status", return_value={"status": "success", "metrics": {"cpu_percent": 12, "ram_percent": 50, "battery": {"description": "90%"}}}):
            res = jarvis_features.get_daily_briefing("Delhi")
            assert res["status"] == "success"
            assert res["pending_tasks_count"] == 1
            assert "Sunny 25C" in res["summary"]
            assert "Review PR" in res["summary"]

    def test_window_control_actions(self):
        mock_win = MagicMock()
        mock_win.title = "Notepad"
        with patch("pygetwindow.getActiveWindow", return_value=mock_win), \
             patch("pygetwindow.getAllWindows", return_value=[mock_win]), \
             patch("pyautogui.hotkey") as mock_hk:
            assert jarvis_features.window_control("minimize")["status"] == "success"
            mock_win.minimize.assert_called_once()

            res_list = jarvis_features.window_control("list")
            assert res_list["count"] == 1
            assert "Notepad" in res_list["windows"]

            assert jarvis_features.window_control("snap_left")["status"] == "success"
            mock_hk.assert_called_with("win", "left")

            assert jarvis_features.window_control("bad_action")["status"] == "error"


class TestMultiProviderAndStreamingTTS:
    def test_openai_streaming_and_tool_calls(self):
        agent = VoiceAssistantAgent(init_whisper=False, init_tts=False, init_hud=False, init_tray=False)
        sse_lines = [
            'data: {"choices":[{"delta":{"content":"Hello "}}]}',
            'data: {"choices":[{"delta":{"content":"from OpenAI!"}}]}',
            'data: [DONE]',
        ]
        mock_resp = MagicMock()
        mock_resp.iter_lines.return_value = iter(sse_lines)
        mock_resp.__enter__.return_value = mock_resp

        mock_client = MagicMock()
        mock_client.stream.return_value = mock_resp
        mock_client.__enter__.return_value = mock_client

        chunks_seen = []
        with patch("config.OPENAI_API_KEY", "sk-test-123"), \
             patch("httpx.Client", return_value=mock_client):
            res = agent._chat_with_openai(
                [{"role": "user", "content": "Hi"}],
                stream=True,
                on_content_chunk=chunks_seen.append,
            )
            assert res["content"] == "Hello from OpenAI!"
            assert chunks_seen == ["Hello ", "from OpenAI!"]
        agent.stop()

    def test_gemini_full_tool_call_parsing(self):
        agent = VoiceAssistantAgent(init_whisper=False, init_tts=False, init_hud=False, init_tray=False)
        gemini_json = {
            "candidates": [{
                "content": {
                    "parts": [{
                        "functionCall": {
                            "name": "get_weather",
                            "args": {"location": "Paris"},
                        }
                    }]
                }
            }]
        }
        mock_resp = MagicMock()
        mock_resp.read.return_value = json.dumps(gemini_json).encode("utf-8")
        mock_resp.__enter__.return_value = mock_resp

        with patch("config.GEMINI_API_KEY", "fake-gemini-key"), \
             patch("urllib.request.urlopen", return_value=mock_resp):
            res = agent._chat_with_gemini(
                [{"role": "system", "content": "You are Ira"}, {"role": "user", "content": "Weather in Paris?"}],
                tools_schema=agent._get_all_tools_schema(),
            )
            assert len(res["tool_calls"]) == 1
            assert res["tool_calls"][0]["function"]["name"] == "get_weather"
            assert res["tool_calls"][0]["function"]["arguments"] == {"location": "Paris"}
        agent.stop()

    def test_auto_provider_fallback_to_openai(self):
        agent = VoiceAssistantAgent(init_whisper=False, init_tts=False, init_hud=False, init_tray=False)
        with patch("config.LLM_PROVIDER", "auto"), \
             patch("config.GEMINI_API_KEY", ""), \
             patch("config.OPENAI_API_KEY", "sk-test"), \
             patch("agent.is_ollama_installed", return_value=False), \
             patch.object(agent.bootstrapper, "is_server_reachable", return_value=False), \
             patch.object(agent, "_chat_with_openai", return_value={"role": "assistant", "content": "Auto OK", "tool_calls": []}) as mock_oa:
            res = agent._chat_completion([{"role": "user", "content": "Hi"}])
            assert res["content"] == "Auto OK"
            mock_oa.assert_called_once()
        agent.stop()

    def test_pipelined_summary_streaming_to_tts(self):
        agent = VoiceAssistantAgent(init_whisper=False, init_tts=True, init_hud=False, init_tray=False)
        agent.tts = MagicMock()

        def mock_chat(messages, tools_schema=None, stream=True, on_content_chunk=None):
            if tools_schema is not None:
                return {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "function": {"name": "get_system_status", "arguments": {}}}]}
            # Final summary turn with streaming callback
            for tok in ["First sentence done. ", "Second sentence here."]:
                on_content_chunk(tok)
            return {"role": "assistant", "content": "First sentence done. Second sentence here.", "tool_calls": []}

        with patch.object(agent, "_chat_completion", side_effect=mock_chat), \
             patch.object(agent, "execute_tool", return_value={"status": "success", "summary": "OK"}):
            reply = agent.process_user_query("Check system", max_tool_turns=1)
            assert "First sentence done." in reply
            # Sentence 1 and Sentence 2 flushed separately via streaming parser
            spoken_args = [call.args[0] for call in agent.tts.speak.call_args_list]
            assert "First sentence done." in spoken_args
            assert "Second sentence here." in spoken_args
        agent.stop()

    def test_offline_fast_fallback_when_llm_unavailable(self):
        agent = VoiceAssistantAgent(init_whisper=False, init_tts=False, init_hud=False, init_tray=False)
        with patch.object(agent, "_chat_completion", side_effect=ConnectionError("Offline")):
            res = agent.process_user_query("What time is it?")
            assert "It is " in res
        agent.stop()


class TestTieredTTSWakeAndLock:
    def test_tiered_tts_falls_back_edge_to_piper(self):
        with patch.object(TextToSpeechService, "_speak_with_edge_tts", return_value=False) as mock_edge, \
             patch.object(TextToSpeechService, "_speak_with_piper", return_value=True) as mock_piper:
            tts = TextToSpeechService(engine_type="tiered")
            tts.speak("Testing tiered offline neural fallback.")
            assert tts.wait_until_done(timeout=2.0)
            tts.stop()
            mock_edge.assert_called_once()
            mock_piper.assert_called_once()

    def test_record_wake_phrase_captures_speech(self):
        recorder = AudioRecorder(sample_rate=16000)
        speech = np.full((1280, 1), 0.06, dtype=np.float32)
        silence = np.zeros((1280, 1), dtype=np.float32)
        seq = [silence, speech, speech] + [silence] * 10

        mock_stream = MagicMock()
        mock_stream.read.side_effect = [(c, False) for c in seq]
        mock_stream.__enter__.return_value = mock_stream
        mock_stream.__exit__.return_value = None

        with patch("sounddevice.InputStream", return_value=mock_stream):
            audio = recorder.record_wake_phrase(listen_window_sec=1.0, silence_duration=0.3)
            assert isinstance(audio, np.ndarray)
            assert len(audio) > 0

    def test_tray_extended_callbacks(self):
        wake_mock = MagicMock(return_value=True)
        brief_mock = MagicMock()
        logs_mock = MagicMock()
        tray = SystemTrayIcon(
            enabled=False,
            on_toggle_wake_word=wake_mock,
            on_daily_briefing=brief_mock,
            on_open_logs=logs_mock,
        )
        tray._handle_toggle_wake_word()
        assert tray.wake_word_active is True
        wake_mock.assert_called_once()

        tray._handle_daily_briefing()
        brief_mock.assert_called_once()

        tray._handle_open_logs()
        logs_mock.assert_called_once()

    def test_single_instance_lock_prevents_duplicate(self):
        name = f"Local\\IraTestMutex_{os.getpid()}_{int(time.time() * 1000)}"
        l1 = SingleInstanceLock(mutex_name=name)
        l2 = SingleInstanceLock(mutex_name=name)
        try:
            assert l1.acquire() is True
            assert l2.acquire() is False
        finally:
            l2.release()
            l1.release()
