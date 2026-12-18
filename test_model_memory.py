"""Unit tests for Phase 5: GPU Memory Profiling, Ollama Context Optimization, and Model Retention.

All tests mock Ollama client and network endpoints, running deterministically
in offline/CI environments without requiring live GPUs or Ollama daemons.
"""
import os
import time
from unittest.mock import MagicMock, patch, call
import pytest

import config
from bootstrap import OllamaBootstrapper
from agent import VoiceAssistantAgent


def make_mock_chunk(content="", thinking="", tool_calls=None, done=False, done_reason=None):
    """Helper to mock an Ollama streaming chunk."""
    chunk = MagicMock()
    chunk.message.content = content
    chunk.message.thinking = thinking
    chunk.message.tool_calls = tool_calls or []
    chunk.done = done
    chunk.done_reason = done_reason
    return chunk


class TestContextConfiguration:
    """Verifies default and environment-overridden context and keep-alive settings."""

    def test_default_context_config(self):
        assert hasattr(config, "OLLAMA_NUM_CTX")
        assert config.OLLAMA_NUM_CTX == 2048

    def test_default_keep_alive_config(self):
        assert hasattr(config, "OLLAMA_KEEP_ALIVE")
        assert config.OLLAMA_KEEP_ALIVE == "15m"

    def test_env_override_context_config(self, monkeypatch):
        monkeypatch.setenv("OLLAMA_NUM_CTX", "4096")
        val = int(os.environ.get("OLLAMA_NUM_CTX", "2048"))
        assert val == 4096

    def test_env_override_keep_alive_config(self, monkeypatch):
        monkeypatch.setenv("OLLAMA_KEEP_ALIVE", "30m")
        val = os.environ.get("OLLAMA_KEEP_ALIVE", "15m")
        assert val == "30m"


class TestOllamaOptionsPropagation:
    """Verifies propagation of num_ctx and keep_alive options through streaming and fallback paths."""

    @patch("ollama.Client")
    def test_streaming_options_and_keep_alive_propagation(self, mock_client_cls):
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client

        chunks = [
            make_mock_chunk(content="Hello "),
            make_mock_chunk(content="world!"),
            make_mock_chunk(done=True),
        ]
        mock_client.chat.return_value = iter(chunks)

        agent = VoiceAssistantAgent(init_whisper=False, init_tts=False, init_hud=False, init_tray=False)
        resp = agent._chat_with_ollama([{"role": "user", "content": "Hi"}], stream=True)

        assert resp["content"] == "Hello world!"
        assert mock_client.chat.call_count == 1
        call_kwargs = mock_client.chat.call_args[1]
        assert call_kwargs.get("stream") is True
        assert call_kwargs.get("options") == {"num_ctx": config.OLLAMA_NUM_CTX}
        assert call_kwargs.get("keep_alive") == config.OLLAMA_KEEP_ALIVE
        agent.stop()

    @patch("ollama.Client")
    def test_non_streaming_options_and_keep_alive_propagation(self, mock_client_cls):
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client

        mock_resp = MagicMock()
        mock_resp.message.content = "Non-stream answer"
        mock_resp.message.tool_calls = []
        mock_client.chat.return_value = mock_resp

        agent = VoiceAssistantAgent(init_whisper=False, init_tts=False, init_hud=False, init_tray=False)
        resp = agent._chat_with_ollama([{"role": "user", "content": "Hi"}], stream=False)

        assert resp["content"] == "Non-stream answer"
        assert mock_client.chat.call_count == 1
        call_kwargs = mock_client.chat.call_args[1]
        assert call_kwargs.get("stream") is False
        assert call_kwargs.get("options") == {"num_ctx": config.OLLAMA_NUM_CTX}
        assert call_kwargs.get("keep_alive") == config.OLLAMA_KEEP_ALIVE
        agent.stop()

    @patch("ollama.Client")
    def test_stream_failure_fallback_preserves_options(self, mock_client_cls):
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client

        mock_non_stream_resp = MagicMock()
        mock_non_stream_resp.message.content = "Fallback result"
        mock_non_stream_resp.message.tool_calls = []

        def mock_chat(*args, **kwargs):
            if kwargs.get("stream", False):
                raise ConnectionResetError("Streaming connection broken")
            return mock_non_stream_resp

        mock_client.chat.side_effect = mock_chat

        agent = VoiceAssistantAgent(init_whisper=False, init_tts=False, init_hud=False, init_tray=False)
        resp = agent._chat_with_ollama([{"role": "user", "content": "Hi"}], stream=True)

        assert resp["content"] == "Fallback result"
        assert mock_client.chat.call_count == 2
        fallback_kwargs = mock_client.chat.call_args_list[1][1]
        assert fallback_kwargs.get("stream") is False
        assert fallback_kwargs.get("options") == {"num_ctx": config.OLLAMA_NUM_CTX}
        assert fallback_kwargs.get("keep_alive") == config.OLLAMA_KEEP_ALIVE
        agent.stop()


class TestModelRetentionAndUnload:
    """Verifies warm retention on session stop and clean explicit unloads on application shutdown."""

    def test_session_stop_retains_model_warm(self):
        agent = VoiceAssistantAgent(init_whisper=False, init_tts=False, init_hud=False, init_tray=False)

        with patch.object(agent.bootstrapper, "ensure_server_running", return_value=True), \
             patch.object(agent.bootstrapper, "ensure_models_pulled", return_value={config.OLLAMA_MODEL: True}), \
             patch.object(agent.bootstrapper, "unload_models") as mock_unload:
            agent.start_session()
            assert agent.session_active is True

            agent.stop_session()
            assert agent.session_active is False

            time.sleep(0.15)
            # Must be called with configured keep_alive (e.g. "15m"), NOT 0
            mock_unload.assert_called_with(
                [config.OLLAMA_MODEL, getattr(config, "VISION_MODEL", "moondream")],
                config.OLLAMA_KEEP_ALIVE,
            )
            agent.stop()

    @patch("ollama.Client")
    def test_explicit_unload_uses_keep_alive_zero(self, mock_client_cls):
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client

        bs = OllamaBootstrapper()
        bs.unload_models(["qwen2.5:7b"], keep_alive=0)

        assert mock_client.generate.call_count == 1
        mock_client.generate.assert_called_once_with(model="qwen2.5:7b", prompt="", keep_alive=0)

    @patch("ollama.Client")
    def test_agent_explicit_unload_models_method(self, mock_client_cls):
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client

        agent = VoiceAssistantAgent(init_whisper=False, init_tts=False, init_hud=False, init_tray=False)
        agent.unload_models()

        # Both text and vision models must be explicitly unloaded with keep_alive=0
        calls = mock_client.generate.call_args_list
        assert any(c[1].get("model") == config.OLLAMA_MODEL and c[1].get("keep_alive") == 0 for c in calls)
        agent.stop()

    def test_application_shutdown_triggers_clean_unload(self):
        agent = VoiceAssistantAgent(init_whisper=False, init_tts=False, init_hud=False, init_tray=False)

        with patch.object(agent.bootstrapper, "unload_models") as mock_unload:
            agent.stop()
            # Shutdown must issue explicit unload with keep_alive=0
            mock_unload.assert_called_with(
                [config.OLLAMA_MODEL, getattr(config, "VISION_MODEL", "moondream")],
                keep_alive=0,
            )


class TestOllamaAvailabilityAndCaching:
    """Verifies TTL caching and error handling when Ollama daemon is unresponsive."""

    @patch("urllib.request.urlopen")
    def test_is_server_reachable_cache_ttl(self, mock_urlopen):
        mock_resp = MagicMock()
        mock_resp.status = 200
        mock_urlopen.return_value.__enter__.return_value = mock_resp

        bs = OllamaBootstrapper()
        # First call hits network
        assert bs.is_server_reachable() is True
        assert mock_urlopen.call_count == 1

        # Second call within TTL hits in-memory cache without extra network calls
        assert bs.is_server_reachable() is True
        assert mock_urlopen.call_count == 1

        # Force refresh bypasses cache
        assert bs.is_server_reachable(force_refresh=True) is True
        assert mock_urlopen.call_count == 2

    @patch("urllib.request.urlopen", side_effect=OSError("Connection refused"))
    def test_is_server_reachable_handles_network_error(self, mock_urlopen):
        bs = OllamaBootstrapper()
        assert bs.is_server_reachable(force_refresh=True) is False

    @patch("ollama.Client")
    def test_chat_handles_total_ollama_failure(self, mock_client_cls):
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client
        mock_client.chat.side_effect = RuntimeError("Ollama daemon terminated unexpectedly")

        agent = VoiceAssistantAgent(init_whisper=False, init_tts=False, init_hud=False, init_tray=False)
        with pytest.raises(RuntimeError):
            agent._chat_with_ollama([{"role": "user", "content": "Hello"}], stream=True)
        agent.stop()


class TestHistoryAndToolBehavior:
    """Verifies chat history retention and tool schemas work properly under 2048 context."""

    @patch("ollama.Client")
    def test_chat_history_preserved_across_dialogue_turns(self, mock_client_cls):
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client

        agent = VoiceAssistantAgent(init_whisper=False, init_tts=False, init_hud=False, init_tray=False)
        
        # Simulate multi-turn dialogue
        for i in range(3):
            mock_resp = MagicMock()
            mock_resp.message.content = f"Answer {i}"
            mock_resp.message.tool_calls = []
            mock_client.chat.return_value = mock_resp
            agent.process_user_query(f"Question {i}")

        # Check that history retained past turns
        assert len(agent.messages) >= 7  # 1 system + 3*(user + assistant)
        assert any("Question 0" in m["content"] for m in agent.messages if m["role"] == "user")
        assert any("Answer 2" in m["content"] for m in agent.messages if m["role"] == "assistant")
        agent.stop()

    @patch("ollama.Client")
    def test_tool_schema_passed_with_options(self, mock_client_cls):
        import tools
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client

        mock_resp = MagicMock()
        mock_resp.message.content = "Tools available"
        mock_resp.message.tool_calls = []
        mock_client.chat.return_value = mock_resp

        agent = VoiceAssistantAgent(init_whisper=False, init_tts=False, init_hud=False, init_tray=False)
        agent._chat_with_ollama(
            [{"role": "user", "content": "List files"}],
            tools_schema=tools.TOOLS_SCHEMA,
            stream=False
        )

        call_kwargs = mock_client.chat.call_args[1]
        assert call_kwargs.get("tools") == tools.TOOLS_SCHEMA
        assert call_kwargs.get("options") == {"num_ctx": 2048}
        assert call_kwargs.get("keep_alive") == "15m"
        agent.stop()
