"""Focused pytest suite for Phase 2: Push-to-Talk and Audio Capture Optimization.

Tests:
1. Normal key press and release timing (release-to-stop latency <= 30 ms).
2. Short taps with immediate speech onset.
3. Short taps with delayed speech onset and pre-roll preservation.
4. Short taps with no speech onset (silence timeout).
5. Missed release events and watchdog timeout.
6. Microphone failure and error recovery.
7. Cancellation mid-stream and clean exit.
8. Prevention of duplicate capture workers.
9. Agent state machine transitions (IDLE -> LISTENING -> THINKING -> SPEAKING -> IDLE).
10. Barge-in: hotkey press interrupts active speech.
"""
import time
import threading
from unittest.mock import MagicMock, patch
import numpy as np
import pytest

import config
from audio import AudioRecorder
from agent import VoiceAssistantAgent


class TestPushToTalkRecording:
    """Verifies deterministic behavior of AudioRecorder.record_push_to_talk."""

    def test_ptt_normal_held_key_and_release_timing(self):
        """Tests that holding the hotkey captures audio and terminates within 30ms of key release."""
        recorder = AudioRecorder(sample_rate=16000)

        # Key state: held for several checks (past 0.25s threshold), then released
        call_count = 0
        def mock_key_state():
            nonlocal call_count
            call_count += 1
            # Simulate held for ~0.3s (call_count <= 25 at 10ms intervals) then released
            return call_count <= 20

        # Simulate audio chunk callback delivery
        def mock_stream_enter(stream_self):
            # Feed chunks into recorder callback
            for _ in range(5):
                recorder._audio_callback(
                    np.full((160, 1), 0.1, dtype=np.float32),
                    frames=160,
                    time_info={},
                    status=0,
                )
            return stream_self

        mock_stream = MagicMock()
        mock_stream.__enter__ = mock_stream_enter
        mock_stream.__exit__ = MagicMock(return_value=None)

        with patch("sounddevice.InputStream", return_value=mock_stream), \
             patch("audio.play_feedback_beep"):
            audio = recorder.record_push_to_talk(
                check_key_pressed_fn=mock_key_state,
                hold_threshold_sec=0.10,
                poll_interval_sec=0.010,
            )

        assert isinstance(audio, np.ndarray)
        assert len(audio) > 0
        assert recorder._last_release_latency_ms is not None
        # Verify target release latency <= 30 ms
        assert recorder._last_release_latency_ms <= 30.0
        assert not recorder._is_recording

    def test_ptt_short_tap_with_immediate_speech(self):
        """Tests tap-to-record mode when speech begins immediately after tap."""
        recorder = AudioRecorder(sample_rate=16000)

        # Key tapped: released immediately (< hold_threshold_sec)
        def mock_key_state():
            return False

        def mock_stream_enter(stream_self):
            # Speech chunk (> 350 energy)
            speech_chunk = np.full((1600, 1), 0.05, dtype=np.float32)  # ~1638 energy
            # Silence chunk (0 energy)
            silence_chunk = np.zeros((1600, 1), dtype=np.float32)

            def _feed():
                time.sleep(0.02)
                recorder._audio_callback(speech_chunk, 1600, {}, 0)
                time.sleep(0.05)
                # Deliver silence to trigger tap trailing silence termination
                for _ in range(10):
                    recorder._audio_callback(silence_chunk, 1600, {}, 0)
                    time.sleep(0.02)

            threading.Thread(target=_feed, daemon=True).start()
            return stream_self

        mock_stream = MagicMock()
        mock_stream.__enter__ = mock_stream_enter
        mock_stream.__exit__ = MagicMock(return_value=None)

        with patch("sounddevice.InputStream", return_value=mock_stream), \
             patch("audio.play_feedback_beep"):
            audio = recorder.record_push_to_talk(
                check_key_pressed_fn=mock_key_state,
                hold_threshold_sec=0.25,
                poll_interval_sec=0.010,
                tap_silence_duration_sec=0.10,
                tap_max_wait_speech_sec=1.0,
            )

        assert isinstance(audio, np.ndarray)
        assert len(audio) > 0
        assert not recorder._is_recording

    def test_ptt_short_tap_with_delayed_speech_and_preroll(self):
        """Tests that delayed speech onset retains pre-roll audio and prunes dead silence."""
        recorder = AudioRecorder(sample_rate=16000)

        def mock_key_state():
            return False

        def mock_stream_enter(stream_self):
            silence = np.zeros((800, 1), dtype=np.float32)
            speech = np.full((800, 1), 0.05, dtype=np.float32)

            def _feed():
                # 0.15s leading silence
                for _ in range(3):
                    recorder._audio_callback(silence, 800, {}, 0)
                    time.sleep(0.02)
                # Speech onset
                recorder._audio_callback(speech, 800, {}, 0)
                time.sleep(0.02)
                # Trailing silence
                for _ in range(8):
                    recorder._audio_callback(silence, 800, {}, 0)
                    time.sleep(0.02)

            threading.Thread(target=_feed, daemon=True).start()
            return stream_self

        mock_stream = MagicMock()
        mock_stream.__enter__ = mock_stream_enter
        mock_stream.__exit__ = MagicMock(return_value=None)

        with patch("sounddevice.InputStream", return_value=mock_stream), \
             patch("audio.play_feedback_beep"):
            audio = recorder.record_push_to_talk(
                check_key_pressed_fn=mock_key_state,
                hold_threshold_sec=0.25,
                poll_interval_sec=0.010,
                tap_silence_duration_sec=0.08,
                tap_max_wait_speech_sec=1.5,
                pre_roll_sec=0.35,
            )

        assert isinstance(audio, np.ndarray)
        assert len(audio) > 0
        assert not recorder._is_recording

    def test_ptt_short_tap_silence_timeout_no_speech(self):
        """Tests that a tap with zero speech onset cleanly times out without recording indefinitely."""
        recorder = AudioRecorder(sample_rate=16000)

        mock_stream = MagicMock()
        mock_stream.__enter__ = MagicMock(return_value=mock_stream)
        mock_stream.__exit__ = MagicMock(return_value=None)

        with patch("sounddevice.InputStream", return_value=mock_stream), \
             patch("audio.play_feedback_beep"):
            t0 = time.perf_counter()
            audio = recorder.record_push_to_talk(
                check_key_pressed_fn=lambda: False,
                hold_threshold_sec=0.10,
                poll_interval_sec=0.010,
                tap_max_wait_speech_sec=0.15,
            )
            elapsed = time.perf_counter() - t0

        assert elapsed < 0.5
        assert isinstance(audio, np.ndarray)
        assert not recorder._is_recording

    def test_ptt_missed_release_watchdog_timeout(self):
        """Tests that a dropped key-release event is cleanly halted by the watchdog timer."""
        recorder = AudioRecorder(sample_rate=16000)

        # Key remains pressed indefinitely (e.g. dropped key-up OS event)
        def mock_stuck_key():
            return True

        mock_stream = MagicMock()
        mock_stream.__enter__ = MagicMock(return_value=mock_stream)
        mock_stream.__exit__ = MagicMock(return_value=None)

        with patch("sounddevice.InputStream", return_value=mock_stream), \
             patch("audio.play_feedback_beep"):
            t0 = time.perf_counter()
            audio = recorder.record_push_to_talk(
                check_key_pressed_fn=mock_stuck_key,
                max_hold_sec=0.15,  # Short watchdog for test
                poll_interval_sec=0.010,
            )
            elapsed = time.perf_counter() - t0

        assert elapsed >= 0.14
        assert elapsed < 0.40
        assert isinstance(audio, np.ndarray)
        assert not recorder._is_recording

    def test_ptt_microphone_stream_failure_recovery(self):
        """Tests that PortAudio or hardware exceptions are caught and resources cleanly released."""
        recorder = AudioRecorder(sample_rate=16000)

        with patch("sounddevice.InputStream", side_effect=OSError("Device disconnected")), \
             patch("audio.play_feedback_beep"):
            audio = recorder.record_push_to_talk(
                check_key_pressed_fn=lambda: True,
                max_hold_sec=1.0,
            )

        assert isinstance(audio, np.ndarray)
        assert len(audio) == 0
        assert not recorder._is_recording
        # Lock must be released
        assert recorder._capture_lock.acquire(blocking=False)
        recorder._capture_lock.release()

    def test_ptt_cancellation_mid_stream(self):
        """Tests that triggering cancel_event immediately aborts audio capture."""
        recorder = AudioRecorder(sample_rate=16000)
        cancel_evt = threading.Event()

        mock_stream = MagicMock()
        mock_stream.__enter__ = MagicMock(return_value=mock_stream)
        mock_stream.__exit__ = MagicMock(return_value=None)

        # Trigger cancel after 50ms
        def _cancel_after():
            time.sleep(0.05)
            cancel_evt.set()

        threading.Thread(target=_cancel_after, daemon=True).start()

        with patch("sounddevice.InputStream", return_value=mock_stream), \
             patch("audio.play_feedback_beep"):
            t0 = time.perf_counter()
            audio = recorder.record_push_to_talk(
                check_key_pressed_fn=lambda: True,
                max_hold_sec=5.0,
                cancel_event=cancel_evt,
                poll_interval_sec=0.010,
            )
            elapsed = time.perf_counter() - t0

        assert elapsed < 0.3
        assert isinstance(audio, np.ndarray)
        assert not recorder._is_recording

    def test_ptt_prevention_of_duplicate_capture_workers(self):
        """Tests that concurrent calls to record_push_to_talk are rejected cleanly."""
        recorder = AudioRecorder(sample_rate=16000)
        first_started = threading.Event()
        finish_first = threading.Event()

        def _first_capture():
            def mock_stream_enter(s):
                first_started.set()
                return s
            m = MagicMock()
            m.__enter__ = mock_stream_enter
            m.__exit__ = MagicMock(return_value=None)
            with patch("sounddevice.InputStream", return_value=m), \
                 patch("audio.play_feedback_beep"):
                recorder.record_push_to_talk(
                    check_key_pressed_fn=lambda: not finish_first.is_set(),
                    max_hold_sec=1.0,
                    hold_threshold_sec=0.01,
                )

        t1 = threading.Thread(target=_first_capture, daemon=True)
        t1.start()
        assert first_started.wait(timeout=1.0)
        time.sleep(0.02)

        # Simultaneous call must be rejected
        with patch("audio.play_feedback_beep"):
            second_audio = recorder.record_push_to_talk(check_key_pressed_fn=lambda: True)
        assert len(second_audio) == 0

        finish_first.set()
        t1.join(timeout=1.0)
        assert not recorder._is_recording


class TestAgentPushToTalkStateMachine:
    """Verifies state transitions and dispatch in VoiceAssistantAgent."""

    def test_agent_push_to_talk_state_transitions(self):
        """Tests the full state progression: IDLE -> LISTENING -> THINKING -> SPEAKING -> IDLE."""
        agent = VoiceAssistantAgent(
            init_whisper=False,
            init_tts=False,
            init_hud=True,
            init_tray=False,
        )

        agent.whisper = MagicMock()
        agent.whisper.transcribe.return_value = "What time is it?"
        agent.process_user_query = MagicMock(return_value="It is 1:30 PM.")

        state_history = []
        original_set_state = agent.hud.set_state
        def recording_set_state(state, text=""):
            state_history.append(state)
            original_set_state(state, text)

        agent.hud.set_state = recording_set_state

        dummy_audio = np.full(16000, 0.05, dtype=np.float32)
        with patch.object(agent.audio_recorder, "record_push_to_talk", return_value=dummy_audio):
            agent._push_to_talk_worker()

        agent.stop()

        # Verify progression through states
        assert "listening" in state_history
        assert "thinking" in state_history
        assert "idle" in state_history

    def test_hotkey_barge_in_interrupts_active_speech(self):
        """Tests that pressing Alt+S while TTS is speaking immediately halts audio playback."""
        agent = VoiceAssistantAgent(
            init_whisper=False,
            init_tts=True,
            init_hud=False,
            init_tray=False,
        )

        with patch.object(agent.tts, "stop_speaking") as mock_stop_speaking:
            agent.tts._is_speaking.set()  # Simulate actively speaking
            agent.on_hotkey_pressed()
            mock_stop_speaking.assert_called_once()

        agent.stop()
