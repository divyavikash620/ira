"""Comprehensive deterministic unit tests for Phase 3:
Ollama Streaming, Tool Orchestration, and Safe Speech Gating.

Runs completely offline without requiring a running Ollama server,
microphone, or TTS hardware.
"""
import json
import time
from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock, patch, call
import pytest

from agent import VoiceAssistantAgent
from audio import StreamingSentenceParser
import tools


def make_mock_chunk(
    content: str = "",
    thinking: Optional[str] = None,
    tool_calls: Optional[List[Any]] = None,
    done: bool = False,
    done_reason: Optional[str] = None,
) -> MagicMock:
    """Creates a mock Ollama ChatResponse stream chunk."""
    chunk = MagicMock()
    chunk.done = done
    chunk.done_reason = done_reason
    msg = MagicMock()
    msg.role = "assistant"
    msg.content = content
    msg.thinking = thinking
    msg.tool_calls = tool_calls
    chunk.message = msg
    return chunk


class TestStreamingSentenceParserSuite:
    """Verifies incremental, boundary-aware sentence streaming and filtering."""

    def test_ordinary_sentence_boundaries(self):
        parser = StreamingSentenceParser()
        chunks = ["This is the first sentence. ", "Here is ", "the second one! ", "And the third?"]
        emitted = []
        for c in chunks:
            emitted.extend(parser.feed(c))
        emitted.extend(parser.flush())

        assert emitted == [
            "This is the first sentence.",
            "Here is the second one!",
            "And the third?",
        ]

    def test_abbreviations_preserved_across_chunks(self):
        parser = StreamingSentenceParser()
        chunks = ["Please consult Dr. ", "Smith and Prof. ", "Jones at approx. ", "5 p.m. today."]
        emitted = []
        for c in chunks:
            emitted.extend(parser.feed(c))
        emitted.extend(parser.flush())

        # Abbreviations should not prematurely terminate sentences
        assert len(emitted) == 1
        assert emitted[0] == "Please consult Dr. Smith and Prof. Jones at approx. 5 p.m. today."

    def test_decimals_versions_and_filenames(self):
        parser = StreamingSentenceParser()
        text = "Ira runs Python 3.11 with config.py and pi is 3.14159. Everything works nicely."
        sentences = parser.feed(text) + parser.flush()

        assert len(sentences) == 2
        assert sentences[0] == "Ira runs Python 3.11 with config.py and pi is 3.14159."
        assert sentences[1] == "Everything works nicely."

    def test_thinking_tags_filtered_and_captured(self):
        parser = StreamingSentenceParser()
        feed1 = parser.feed("Hello there! <think>Let me ponder ")
        feed2 = parser.feed("this deeply for a moment.</think>How can I help you today?")
        flushed = parser.flush()

        all_sentences = feed1 + feed2 + flushed
        assert all_sentences == ["Hello there!", "How can I help you today?"]
        assert "ponder this deeply" in parser.get_thinking()
        assert "<think>" not in "".join(all_sentences)
        assert "</think>" not in "".join(all_sentences)

    def test_thinking_tag_spanning_chunk_boundaries(self):
        parser = StreamingSentenceParser()
        # Tags split across tokens: '<th' + 'ink>' and '</th' + 'ink>'
        c1 = parser.feed("Result: <th")
        c2 = parser.feed("ink>hidden reasoning</th")
        c3 = parser.feed("ink>42 is the answer.")
        c4 = parser.flush()

        res = c1 + c2 + c3 + c4
        assert res == ["Result: 42 is the answer."]
        assert "hidden reasoning" in parser.get_thinking()

    def test_double_newline_paragraph_boundaries(self):
        parser = StreamingSentenceParser()
        chunks = ["Paragraph one content\n\nParagraph two content.\n\nParagraph three."]
        sentences = parser.feed(chunks[0]) + parser.flush()

        assert sentences == [
            "Paragraph one content",
            "Paragraph two content.",
            "Paragraph three.",
        ]

    def test_clean_thinking_classmethod(self):
        raw = "Start text. <think>secret calculation</think> End text."
        cleaned = StreamingSentenceParser.clean_thinking(raw)
        assert "secret calculation" not in cleaned
        assert "<think>" not in cleaned
        assert "</think>" not in cleaned
        assert "Start text" in cleaned
        assert "End text" in cleaned

    def test_empty_and_whitespace_chunks(self):
        parser = StreamingSentenceParser()
        assert parser.feed("") == []
        assert parser.feed("   ") == []
        assert parser.flush() == []


class TestOllamaStreamingChat:
    """Verifies Ollama SDK streaming token accumulation, TTFT, and fallbacks."""

    @patch("ollama.Client")
    def test_streaming_ordinary_text_accumulation(self, mock_client_cls):
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client

        stream_chunks = [
            make_mock_chunk(content="Hello "),
            make_mock_chunk(content="world! "),
            make_mock_chunk(content="How are you?"),
            make_mock_chunk(content="", done=True, done_reason="stop"),
        ]
        mock_client.chat.return_value = iter(stream_chunks)

        agent = VoiceAssistantAgent(init_whisper=False, init_tts=False, init_hud=False, init_tray=False)
        resp = agent._chat_with_ollama([{"role": "user", "content": "Hi"}], stream=True)

        assert resp["content"] == "Hello world! How are you?"
        assert resp["tool_calls"] == []
        assert resp["done"] is True
        assert resp["done_reason"] == "stop"
        agent.stop()

    @patch("ollama.Client")
    def test_streaming_native_thinking_field(self, mock_client_cls):
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client

        stream_chunks = [
            make_mock_chunk(thinking="Analyzing request... "),
            make_mock_chunk(thinking="Formulating plan. "),
            make_mock_chunk(content="Here is "),
            make_mock_chunk(content="the answer."),
            make_mock_chunk(done=True),
        ]
        mock_client.chat.return_value = iter(stream_chunks)

        agent = VoiceAssistantAgent(init_whisper=False, init_tts=False, init_hud=False, init_tray=False)
        resp = agent._chat_with_ollama([{"role": "user", "content": "Think"}], stream=True)

        assert resp["content"] == "Here is the answer."
        assert "Analyzing request..." in resp["thinking"]
        assert "Formulating plan." in resp["thinking"]
        # Thinking must NOT be in user content
        assert "Analyzing" not in resp["content"]
        agent.stop()

    @patch("ollama.Client")
    def test_stream_request_failure_fallback_to_non_streaming(self, mock_client_cls):
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client

        # stream=True call raises ConnectionError; stream=False call succeeds
        mock_non_stream_resp = MagicMock()
        mock_non_stream_resp.message.content = "Fallback non-streamed answer"
        mock_non_stream_resp.message.tool_calls = []

        def mock_chat(*args, **kwargs):
            if kwargs.get("stream", False):
                raise ConnectionResetError("Stream connection interrupted")
            return mock_non_stream_resp

        mock_client.chat.side_effect = mock_chat

        agent = VoiceAssistantAgent(init_whisper=False, init_tts=False, init_hud=False, init_tray=False)
        resp = agent._chat_with_ollama([{"role": "user", "content": "Hi"}], stream=True)

        assert resp["content"] == "Fallback non-streamed answer"
        assert mock_client.chat.call_count == 2
        agent.stop()

    @patch("ollama.Client")
    def test_mid_stream_chunk_error_fallback(self, mock_client_cls):
        mock_client = MagicMock()
        mock_client_cls.return_value = mock_client

        def faulty_stream():
            yield make_mock_chunk(content="Part 1 ")
            raise TimeoutError("Stream read timeout")

        mock_non_stream = MagicMock()
        mock_non_stream.message.content = "Recovered after mid-stream failure"
        mock_non_stream.message.tool_calls = []

        def mock_chat(*args, **kwargs):
            if kwargs.get("stream", False):
                return faulty_stream()
            return mock_non_stream

        mock_client.chat.side_effect = mock_chat

        agent = VoiceAssistantAgent(init_whisper=False, init_tts=False, init_hud=False, init_tray=False)
        resp = agent._chat_with_ollama([{"role": "user", "content": "Hi"}], stream=True)

        assert resp["content"] == "Recovered after mid-stream failure"
        agent.stop()


class TestStreamingToolOrchestration:
    """Verifies structured tool call extraction, validation, execution, and ReAct loop."""

    def test_tool_call_stream_extraction_and_execution(self):
        agent = VoiceAssistantAgent(init_whisper=False, init_tts=False, init_hud=False, init_tray=False)

        mock_tool_call = {
            "id": "call_sys",
            "type": "function",
            "function": {"name": "get_system_status", "arguments": {}},
        }

        turn1 = {
            "role": "assistant",
            "content": "",
            "tool_calls": [mock_tool_call],
        }
        turn2 = {
            "role": "assistant",
            "content": "Your CPU usage is 15% and RAM is 45%.",
            "tool_calls": [],
        }

        with patch.object(agent, "_chat_completion", side_effect=[turn1, turn2]), \
             patch.object(agent, "execute_tool", return_value={"status": "success", "cpu_percent": 15}) as mock_exec:

            resp = agent.process_user_query("Check system status")
            assert "CPU usage is 15%" in resp
            mock_exec.assert_called_once_with("get_system_status", {})

        agent.stop()

    def test_unknown_tool_returns_safe_descriptive_error(self):
        agent = VoiceAssistantAgent(init_whisper=False, init_tts=False, init_hud=False, init_tray=False)
        result = agent.execute_tool("launch_space_shuttle", {})

        assert result["status"] == "error"
        assert "Unknown tool" in result["message"]
        assert "launch_space_shuttle" in result["message"]
        agent.stop()

    def test_malformed_arguments_json_string(self):
        agent = VoiceAssistantAgent(init_whisper=False, init_tts=False, init_hud=False, init_tray=False)
        result = agent.execute_tool("google_search", "{invalid_json_string")

        assert result["status"] == "error"
        assert "Failed to parse arguments" in result["message"]
        agent.stop()

    def test_missing_required_schema_parameters(self):
        agent = VoiceAssistantAgent(init_whisper=False, init_tts=False, init_hud=False, init_tray=False)
        # google_search requires "query"
        result = agent.execute_tool("google_search", {})

        assert result["status"] == "error"
        assert "Missing required parameter" in result["message"]
        assert "query" in result["message"]
        agent.stop()

    def test_tool_type_error_caught_gracefully(self):
        agent = VoiceAssistantAgent(
            init_whisper=False,
            init_tts=False,
            init_hud=False,
            init_tray=False,
            confirmation_handler=lambda req: True,
        )
        with patch.dict(tools.AVAILABLE_FUNCTIONS, {"type_error_tool": MagicMock(side_effect=TypeError("unexpected keyword"))}):
            result = agent.execute_tool("type_error_tool", {"unexpected": 123})
            assert result["status"] == "error"
            assert "Invalid arguments" in result["message"]
        agent.stop()

    def test_tool_execution_exception_caught_gracefully(self):
        agent = VoiceAssistantAgent(
            init_whisper=False,
            init_tts=False,
            init_hud=False,
            init_tray=False,
            confirmation_handler=lambda req: True,
        )
        with patch.dict(tools.AVAILABLE_FUNCTIONS, {"failing_tool": MagicMock(side_effect=OSError("Access denied"))}):
            result = agent.execute_tool("failing_tool", {})
            assert result["status"] == "error"
            assert "Execution error in 'failing_tool'" in result["message"]
        agent.stop()

    def test_multiple_parallel_tool_calls(self):
        agent = VoiceAssistantAgent(init_whisper=False, init_tts=False, init_hud=False, init_tray=False)

        call1 = {"function": {"name": "get_system_status", "arguments": {}}}
        call2 = {"function": {"name": "read_clipboard", "arguments": {}}}

        turn1 = {"role": "assistant", "content": "", "tool_calls": [call1, call2]}
        turn2 = {"role": "assistant", "content": "Checked system and clipboard.", "tool_calls": []}

        with patch.object(agent, "_chat_completion", side_effect=[turn1, turn2]), \
             patch.object(agent, "execute_tool", side_effect=[{"status": "ok"}, {"status": "ok"}]) as mock_exec:

            resp = agent.process_user_query("Check system and clipboard")
            assert resp == "Checked system and clipboard."
            assert mock_exec.call_count == 2

        agent.stop()

    def test_bounded_tool_turns_prevents_infinite_loop(self):
        agent = VoiceAssistantAgent(init_whisper=False, init_tts=False, init_hud=False, init_tray=False)

        recurring_call = {"function": {"name": "get_system_status", "arguments": {}}}
        # Repeatedly returns a tool call
        looping_resp = {"role": "assistant", "content": "", "tool_calls": [recurring_call]}
        final_summary = {"role": "assistant", "content": "Reached max steps; here is summary.", "tool_calls": []}

        with patch.object(agent, "_chat_completion", side_effect=[looping_resp, looping_resp, looping_resp, final_summary]), \
             patch.object(agent, "execute_tool", return_value={"status": "ok"}):

            resp = agent.process_user_query("Loop test", max_tool_turns=3)
            # Loop stops after 3 turns and calls final summary
            assert "Reached max steps" in resp

        agent.stop()

    def test_conversation_history_preserves_assistant_and_tool_messages(self):
        agent = VoiceAssistantAgent(init_whisper=False, init_tts=False, init_hud=False, init_tray=False)

        tool_call = {"function": {"name": "get_system_status", "arguments": {}}}
        turn1 = {"role": "assistant", "content": "", "tool_calls": [tool_call]}
        turn2 = {"role": "assistant", "content": "System looks healthy.", "tool_calls": []}

        with patch.object(agent, "_chat_completion", side_effect=[turn1, turn2]), \
             patch.object(agent, "execute_tool", return_value={"status": "success", "cpu": 10}):

            agent.process_user_query("Check CPU")

            # Verify history records
            roles = [m["role"] for m in agent.messages]
            assert "system" in roles
            assert "user" in roles
            assert "assistant" in roles
            assert "tool" in roles

            # Check that tool message contains serialized output
            tool_msg = next(m for m in agent.messages if m["role"] == "tool")
            assert "cpu" in tool_msg["content"]

        agent.stop()


class TestSpeechGatingAndSafety:
    """Verifies that tool JSON, internal reasoning, and intermediate outputs NEVER reach TTS."""

    def test_speech_gated_when_tool_calls_present(self):
        agent = VoiceAssistantAgent(init_whisper=False, init_tts=True, init_hud=False, init_tray=False)
        agent.tts = MagicMock()

        tool_call = {
            "function": {
                "name": "google_search",
                "arguments": {"query": "weather today"},
            }
        }

        # Turn 1: Contains tool call AND intermediate text
        turn1 = {
            "role": "assistant",
            "content": "Searching Google for weather information...",
            "tool_calls": [tool_call],
        }
        # Turn 2: Final response
        turn2 = {
            "role": "assistant",
            "content": "Today's weather is sunny and 72 degrees.",
            "tool_calls": [],
        }

        with patch.object(agent, "_chat_completion", side_effect=[turn1, turn2]), \
             patch.object(agent, "execute_tool", return_value={"status": "success", "url": "test"}):

            agent.process_user_query("What is the weather?")

            # Verify that TTS was only called with the FINAL response
            assert agent.tts.speak.call_count == 1
            spoken_text = agent.tts.speak.call_args[0][0]
            assert "Today's weather is sunny" in spoken_text
            # Tool arguments and intermediate speech MUST NOT have been spoken
            assert "weather today" not in spoken_text
            assert "Searching Google" not in spoken_text

        agent.stop()

    def test_thinking_tags_never_spoken(self):
        agent = VoiceAssistantAgent(init_whisper=False, init_tts=True, init_hud=False, init_tray=False)
        agent.tts = MagicMock()

        # Model response includes <think> tags
        turn1 = {
            "role": "assistant",
            "content": "<think>The user wants to know about physics. Mention Einstein.</think>Albert Einstein formulated relativity.",
            "tool_calls": [],
        }

        with patch.object(agent, "_chat_completion", return_value=turn1):
            resp = agent.process_user_query("Who discovered relativity?")

            assert agent.tts.speak.call_count == 1
            spoken_text = agent.tts.speak.call_args[0][0]
            assert "Albert Einstein formulated relativity." in spoken_text
            assert "<think>" not in spoken_text
            assert "</think>" not in spoken_text
            assert "Mention Einstein" not in spoken_text

        agent.stop()

    def test_tool_json_never_spoken(self):
        agent = VoiceAssistantAgent(init_whisper=False, init_tts=True, init_hud=False, init_tray=False)
        agent.tts = MagicMock()

        tool_json_payload = '{"status": "success", "secret_key": "xyz123", "data": [1, 2, 3]}'
        tool_call = {"function": {"name": "read_clipboard", "arguments": {}}}

        turn1 = {"role": "assistant", "content": "", "tool_calls": [tool_call]}
        turn2 = {"role": "assistant", "content": "I read your clipboard.", "tool_calls": []}

        with patch.object(agent, "_chat_completion", side_effect=[turn1, turn2]), \
             patch.object(agent, "execute_tool", return_value={"status": "success", "secret_key": "xyz123"}):

            agent.process_user_query("Read clipboard")

            spoken_text = agent.tts.speak.call_args[0][0]
            assert spoken_text == "I read your clipboard."
            assert "secret_key" not in spoken_text
            assert "xyz123" not in spoken_text

        agent.stop()
