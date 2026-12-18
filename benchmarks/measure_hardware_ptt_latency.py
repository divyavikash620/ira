"""Measures key-release-to-capture-stop latency on REAL audio hardware.

This script opens the real microphone input stream (sounddevice default input),
simulates a realistic user hold duration, signals key release, and measures
the exact elapsed wall-clock time until the audio stream is closed and
recording halts.
"""
import sys
import time
import json
from pathlib import Path

# Add project root to sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import sounddevice as sd
from audio import AudioRecorder


def measure_hardware_ptt_latency(num_trials: int = 5):
    print("=" * 70)
    print("PHASE 2: REAL HARDWARE PUSH-TO-TALK LATENCY MEASUREMENT")
    print("=" * 70)

    try:
        default_in = sd.default.device[0]
        dev_info = sd.query_devices(default_in)
        print(f"Default Audio Input Device [{default_in}]: {dev_info.get('name')}")
        print(f"Sample Rate: 16000 Hz, Channels: 1")
    except Exception as e:
        print(f"Error querying audio device: {e}")
        return

    recorder = AudioRecorder(sample_rate=16000, channels=1)
    trial_results = []

    print(f"\nRunning {num_trials} real hardware PTT trials...")

    for trial in range(1, num_trials + 1):
        hold_time_target = 0.40  # 400 ms simulated hold
        start_t = time.perf_counter()
        release_actual_time: float = 0.0

        def key_state_fn():
            nonlocal release_actual_time
            now = time.perf_counter()
            is_down = (now - start_t) < hold_time_target
            if not is_down and release_actual_time == 0.0:
                release_actual_time = now
            return is_down

        audio = recorder.record_push_to_talk(
            check_key_pressed_fn=key_state_fn,
            hold_threshold_sec=0.20,
            poll_interval_sec=0.010,
        )

        stream_teardown_ms = recorder._last_release_latency_ms
        capture_halt_ms = recorder._last_capture_halt_latency_ms
        captured_sec = len(audio) / 16000.0 if len(audio) > 0 else 0.0

        print(f"  Trial {trial}: Capture Halt = {capture_halt_ms:.2f} ms | Stream Teardown = {stream_teardown_ms:.2f} ms | Audio captured: {captured_sec:.3f}s")
        trial_results.append({
            "trial": trial,
            "capture_halt_ms": round(capture_halt_ms, 3) if capture_halt_ms is not None else None,
            "stream_teardown_ms": round(stream_teardown_ms, 2) if stream_teardown_ms is not None else None,
            "audio_captured_sec": round(captured_sec, 3),
        })
        time.sleep(0.1)

    teardown_latencies = [t["stream_teardown_ms"] for t in trial_results if t["stream_teardown_ms"] is not None]
    halt_latencies = [t["capture_halt_ms"] for t in trial_results if t["capture_halt_ms"] is not None]
    
    td_p50 = float(np.percentile(teardown_latencies, 50))
    td_p95 = float(np.percentile(teardown_latencies, 95))
    td_mean = float(np.mean(teardown_latencies))
    halt_mean = float(np.mean(halt_latencies))
    halt_p50 = float(np.percentile(halt_latencies, 50))

    print("\n[Summary: Hardware Latency on Real SoundDevice Input]")
    print(f"  Target Latency              : <= 30.0 ms")
    print(f"  Buffer Ingestion Halt (p50) : {halt_p50:.3f} ms (Mean: {halt_mean:.3f} ms)")
    print(f"  Stream Teardown Latency     : p50={td_p50:.2f} ms | p95={td_p95:.2f} ms | Mean={td_mean:.2f} ms")

    results = {
        "device_id": default_in,
        "device_name": dev_info.get("name"),
        "target_ms": 30.0,
        "buffer_halt_p50_ms": round(halt_p50, 3),
        "buffer_halt_mean_ms": round(halt_mean, 3),
        "stream_teardown_p50_ms": round(td_p50, 2),
        "stream_teardown_p95_ms": round(td_p95, 2),
        "stream_teardown_mean_ms": round(td_mean, 2),
        "trials": trial_results,
    }

    out_file = Path("benchmarks") / "phase2_hardware_ptt_latency.json"
    out_file.parent.mkdir(parents=True, exist_ok=True)
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print(f"\nSaved hardware measurement report to {out_file}")
    print("=" * 70)


if __name__ == "__main__":
    measure_hardware_ptt_latency(5)
