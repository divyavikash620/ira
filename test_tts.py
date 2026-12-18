"""Deterministic unit tests for Phase 4:
Natural Neural TTS, Multi-Provider Architecture, In-Memory Streaming, and Low-Latency Playback.

Runs deterministically without live audio hardware or external network access.
"""
import io
import os
import time
import queue
import tempfile
from typing import Any, List, Optional
from unittest.mock import MagicMock, patch, call
import numpy as np
import pytest

from audio import TextToSpeechService, StreamingSentenceParser
import config


class TestTTSArchitectureAndProviders:
    """Verifies provider configuration, voice selection, and fallback routing."""

    def test_default_voice_and_engine_selection(self):
        with patch.object(TextToSpeechService, "_tts_worker"):
            tts = TextToSpeechService()
            assert tts.engine_type == "edge"
            assert "AriaNeural" in tts.voice
            assert tts.rate == config.TTS_RATE
            assert tts.volume == config.TTS_VOLUME
            tts.stop()

    def test_piper_engine_selection(self):
        with patch.object(TextToSpeechService, "_speak_with_piper", return_value=True) as mock_piper:
            tts = TextToSpeechService(engine_type="piper")
            tts.speak("Testing piper engine dispatch")
            time.sleep(0.3)
            tts.stop()

            mock_piper.assert_called_once_with("Testing piper engine dispatch")

    def test_direct_pyttsx3_engine_selection(self):
        mock_pyttsx3 = MagicMock()
        with patch("pyttsx3.init", return_value=mock_pyttsx3):
            tts = TextToSpeechService(engine_type="pyttsx3")
            tts.speak("Testing direct pyttsx3 speech")
            time.sleep(0.3)
            tts.stop()

            mock_pyttsx3.say.assert_called_once_with("Testing direct pyttsx3 speech")
            mock_pyttsx3.runAndWait.assert_called_once()

    def test_piper_fallback_to_pyttsx3_when_model_missing(self):
        mock_pyttsx3 = MagicMock()
        with patch("pyttsx3.init", return_value=mock_pyttsx3), \
             patch("config.PIPER_MODEL_PATH", "non_existent_model.onnx"):

            tts = TextToSpeechService(engine_type="piper")
            tts.speak("Testing piper missing model fallback")
            time.sleep(0.4)
            tts.stop()

            # Piper should fail because model is missing, falling back to pyttsx3
            mock_pyttsx3.say.assert_called_once_with("Testing piper missing model fallback")
            mock_pyttsx3.runAndWait.assert_called_once()

    def test_rate_str_and_volume_str_conversion(self):
        with patch.object(TextToSpeechService, "_tts_worker"):
            tts_def = TextToSpeechService(rate=185, volume=1.0)
            assert tts_def.rate_str == "+0%"
            assert tts_def.volume_str == "+0%"

            tts_fast = TextToSpeechService(rate=222, volume=0.8)
            assert "+" in tts_fast.rate_str
            assert "-" in tts_fast.volume_str

            tts_custom = TextToSpeechService(rate="+15%", volume="-5%")
            assert tts_custom.rate_str == "+15%"
            assert tts_custom.volume_str == "-5%"

            tts_def.stop()
            tts_fast.stop()
            tts_custom.stop()


class TestInMemoryDecodingAndNoDiskFiles:
    """Verifies that in-memory Edge TTS synthesis creates zero temporary files on disk."""

    def test_in_memory_synthesis_creates_no_disk_files(self):
        # Generate dummy 24kHz float32 sine wave as MP3 bytes
        import soundfile as sf
        sample_rate = 24000
        samples = np.sin(2 * np.pi * 440 * np.linspace(0, 0.5, int(sample_rate * 0.5))).astype(np.float32)
        buf = io.BytesIO()
        sf.write(buf, samples, sample_rate, format="WAV")
        raw_pcm_bytes = buf.getvalue()

        with patch.object(TextToSpeechService, "_tts_worker"):
            tts = TextToSpeechService()

            # Track file system calls to ensure no temp files created on disk
            with patch.object(tts, "_synthesize_edge_tts_bytes", return_value=raw_pcm_bytes), \
                 patch("tempfile.NamedTemporaryFile") as mock_tempfile:

                result = tts._synthesize_edge_tts_to_memory("Testing memory audio")
                assert result is not None
                data, sr = result
                assert sr == 24000
                assert len(data) > 0
                # Zero temp files must be created
                mock_tempfile.assert_not_called()

            tts.stop()

    def test_streaming_playback_zero_disk_io(self):
        with patch.object(TextToSpeechService, "_tts_worker"):
            tts = TextToSpeechService()

            dummy_pcm = (np.zeros(2400, dtype=np.float32), 24000)
            with patch.dict("sys.modules", {"av": None}), \
                 patch.object(tts, "_synthesize_edge_tts_to_memory", return_value=dummy_pcm), \
                 patch("sounddevice.play") as mock_sd_play, \
                 patch("sounddevice.wait") as mock_sd_wait, \
                 patch("tempfile.NamedTemporaryFile") as mock_temp:

                success = tts._speak_with_edge_tts("In-memory streaming test")
                assert success is True
                mock_sd_play.assert_called_once()
                mock_sd_wait.assert_called_once()
                mock_temp.assert_not_called()

            tts.stop()


class TestCancellationAndBargeIn:
    """Verifies generation tracking, barge-in interruption, and queue clearing."""

    def test_stop_speaking_increments_generation_and_clears_queue(self):
        mock_pyttsx3 = MagicMock()
        with patch("pyttsx3.init", return_value=mock_pyttsx3):
            tts = TextToSpeechService(engine_type="pyttsx3")

            initial_gen = tts._speech_generation
            tts.speak("Sentence one to cancel")
            tts.speak("Sentence two to cancel")

            with patch("sounddevice.stop") as mock_sd_stop:
                tts.stop_speaking()
                mock_sd_stop.assert_called_once()
                assert tts._speech_generation == initial_gen + 1
                assert tts._queue.empty()
                assert not tts.is_speaking

            tts.stop()

    def test_obsolete_generation_sentences_dropped_without_playback(self):
        mock_pyttsx3 = MagicMock()
        with patch("pyttsx3.init", return_value=mock_pyttsx3):
            tts = TextToSpeechService(engine_type="pyttsx3")

            # Manually inject an obsolete generation item into the queue
            old_gen = tts._speech_generation
            tts._speech_generation += 1  # Barge-in occurred!
            tts._queue.put(("Stale sentence from prior turn", None, old_gen))

            time.sleep(0.3)
            # The stale sentence must have been discarded without speaking
            mock_pyttsx3.say.assert_not_called()
            tts.stop()

    def test_cancellation_during_active_playback(self):
        with patch.object(TextToSpeechService, "_tts_worker"):
            tts = TextToSpeechService()
            tts._cancel_speech.set()

            # When cancel flag is set, _speak_with_edge_tts should abort immediately
            assert tts._speak_with_edge_tts("Cancelled phrase") is False
            assert tts._speak_with_piper("Cancelled phrase") is False
            tts.stop()


class TestEdgeCasesAndSafety:
    """Verifies edge cases: empty strings, unicode, technical terms, and duplicate prevention."""

    def test_empty_and_whitespace_text_handled_safely(self):
        with patch.object(TextToSpeechService, "_tts_worker"):
            tts = TextToSpeechService()
            on_done1 = MagicMock()
            on_done2 = MagicMock()

            tts.speak("", on_done=on_done1)
            on_done1.assert_called_once()
            assert tts._queue.empty()

            tts.speak("   \n\t  ", on_done=on_done2)
            on_done2.assert_called_once()
            assert tts._queue.empty()

            tts.stop()

    def test_unicode_and_technical_terms(self):
        with patch.object(TextToSpeechService, "_tts_worker"):
            tts = TextToSpeechService()

            text = "Testing Python 3.11 with π = 3.14159 and config.py at C:\\Users\\ira. All good!"
            parser = StreamingSentenceParser()
            sentences = parser.feed(text) + parser.flush()
            assert len(sentences) == 2
            assert "Python 3.11" in sentences[0]
            assert "π = 3.14159" in sentences[0]

            tts.stop()

    def test_bounded_queue_capacity(self):
        with patch.object(TextToSpeechService, "_tts_worker"):
            tts = TextToSpeechService()
            assert tts._queue.maxsize == 32
            tts.stop()
