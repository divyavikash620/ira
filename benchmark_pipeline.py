"""Phase 0 Diagnostic Benchmark Harness for Ira Voice Assistant.

Measures baseline unoptimized component latencies, model execution timings,
and environment diagnostics without modifying application code or persistent settings.
"""
import os
import sys
import time
import json
import re
from pathlib import Path
from datetime import datetime, timezone
import numpy as np

BENCHMARKS_DIR = Path(__file__).parent / "benchmarks"
BENCHMARKS_DIR.mkdir(parents=True, exist_ok=True)
REPORT_PATH = BENCHMARKS_DIR / "baseline_report.json"

def measure_stt_baseline():
    """Measures STT baseline latency on CPU and tests CUDA availability."""
    import faster_whisper
    import config

    results = {}
    sample_rate = config.SAMPLE_RATE
    # 3.0-second dummy audio buffer
    dummy_audio = np.zeros(sample_rate * 3, dtype=np.float32)

    # 1. Baseline CPU int8 with current default beam_size=5
    t0 = time.perf_counter()
    m_cpu_beam5 = faster_whisper.WhisperModel("base.en", device="cpu", compute_type="int8")
    t_load_cpu = (time.perf_counter() - t0) * 1000

    t0 = time.perf_counter()
    segs, info = m_cpu_beam5.transcribe(dummy_audio, beam_size=5)
    _ = list(segs)  # Fully consume lazy generator
    t_transcribe_cpu_beam5 = (time.perf_counter() - t0) * 1000

    results["cpu_base_en_beam5"] = {
        "device": "cpu",
        "compute_type": "int8",
        "beam_size": 5,
        "load_latency_ms": round(t_load_cpu, 2),
        "transcribe_latency_ms": round(t_transcribe_cpu_beam5, 2),
        "status": "MEASURED"
    }

    # 2. Baseline CPU int8 with beam_size=1
    t0 = time.perf_counter()
    segs, info = m_cpu_beam5.transcribe(dummy_audio, beam_size=1)
    _ = list(segs)
    t_transcribe_cpu_beam1 = (time.perf_counter() - t0) * 1000

    results["cpu_base_en_beam1"] = {
        "device": "cpu",
        "compute_type": "int8",
        "beam_size": 1,
        "transcribe_latency_ms": round(t_transcribe_cpu_beam1, 2),
        "status": "MEASURED"
    }

    # 3. Test CUDA availability without altering application code
    # Check if cuBLAS/cuDNN DLLs can be found in Python environment
    cuda_found = False
    dll_dir = None
    candidates = [
        Path(sys.prefix) / "Lib" / "site-packages" / "torch" / "lib",
        Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Python" / "Python311" / "Lib" / "site-packages" / "torch" / "lib",
    ]
    for c in candidates:
        if c.is_dir() and (c / "cublas64_12.dll").exists() and (c / "cudnn64_9.dll").exists():
            dll_dir = str(c)
            break

    if dll_dir:
        try:
            os.add_dll_directory(dll_dir)
            os.environ["PATH"] = dll_dir + os.pathsep + os.environ.get("PATH", "")
            m_cuda = faster_whisper.WhisperModel("base.en", device="cuda", compute_type="float16")
            t0 = time.perf_counter()
            segs, _ = m_cuda.transcribe(dummy_audio, beam_size=1)
            _ = list(segs)
            t_cuda = (time.perf_counter() - t0) * 1000
            results["cuda_base_en_beam1"] = {
                "device": "cuda",
                "compute_type": "float16",
                "beam_size": 1,
                "dll_path": dll_dir,
                "transcribe_latency_ms": round(t_cuda, 2),
                "status": "MEASURED"
            }
            cuda_found = True
        except Exception as e:
            results["cuda_base_en_beam1"] = {
                "device": "cuda",
                "status": "FAILED",
                "error": str(e)
            }
    else:
        results["cuda_base_en_beam1"] = {
            "device": "cuda",
            "status": "NOT MEASURED",
            "reason": "Compatible cuBLAS/cuDNN libraries not found in standard virtualenv paths"
        }

    return results

def measure_llm_baseline():
    """Measures Ollama non-streaming and streaming baseline latencies."""
    import ollama
    import config

    results = {}
    model_name = getattr(config, "OLLAMA_MODEL", "qwen2.5:7b")
    test_prompt = "Tell me in exactly one sentence what the capital of France is."

    # 1. Non-streaming baseline (current implementation)
    try:
        t0 = time.perf_counter()
        resp = ollama.chat(
            model=model_name,
            messages=[{"role": "user", "content": test_prompt}],
            stream=False,
        )
        t_nonstream = (time.perf_counter() - t0) * 1000
        content = resp.message.content if hasattr(resp, "message") else str(resp)

        results["non_streaming"] = {
            "model": model_name,
            "stream": False,
            "total_latency_ms": round(t_nonstream, 2),
            "response_words": len(content.split()),
            "status": "MEASURED"
        }
    except Exception as e:
        results["non_streaming"] = {
            "model": model_name,
            "status": "FAILED",
            "error": str(e)
        }

    # 2. Streaming baseline (inspecting ChatResponse chunks)
    try:
        t0 = time.perf_counter()
        stream = ollama.chat(
            model=model_name,
            messages=[{"role": "user", "content": test_prompt}],
            stream=True,
        )
        ttft = None
        ttfs = None
        accumulated = ""
        total_chunks = 0

        for chunk in stream:
            total_chunks += 1
            now = (time.perf_counter() - t0) * 1000
            token = chunk.message.content or ""
            accumulated += token
            if ttft is None and token.strip():
                ttft = now
            if ttfs is None and any(p in token for p in ".!?"):
                ttfs = now

        t_stream_total = (time.perf_counter() - t0) * 1000
        results["streaming"] = {
            "model": model_name,
            "stream": True,
            "ttft_ms": round(ttft, 2) if ttft else None,
            "ttfs_ms": round(ttfs, 2) if ttfs else None,
            "total_latency_ms": round(t_stream_total, 2),
            "total_chunks": total_chunks,
            "response_words": len(accumulated.split()),
            "status": "MEASURED"
        }
    except Exception as e:
        results["streaming"] = {
            "model": model_name,
            "status": "FAILED",
            "error": str(e)
        }

    return results

def measure_tts_baseline():
    """Measures Edge-TTS and pyttsx3 synthesis baseline latencies."""
    import tempfile
    import config
    import pyttsx3

    results = {}
    sample_text = "The capital of France is Paris."

    # 1. pyttsx3 initialization and synthesis to file
    t0 = time.perf_counter()
    engine = pyttsx3.init()
    t_init_pyttsx3 = (time.perf_counter() - t0) * 1000

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
        wav_path = tf.name

    try:
        t0 = time.perf_counter()
        engine.save_to_file(sample_text, wav_path)
        engine.runAndWait()
        t_synth_pyttsx3 = (time.perf_counter() - t0) * 1000
        results["pyttsx3"] = {
            "init_latency_ms": round(t_init_pyttsx3, 2),
            "synthesis_latency_ms": round(t_synth_pyttsx3, 2),
            "status": "MEASURED"
        }
    finally:
        if os.path.exists(wav_path):
            os.remove(wav_path)

    # 2. Edge-TTS file-based synthesis (current implementation)
    try:
        import edge_tts
        import asyncio

        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tf:
            mp3_path = tf.name

        async def _synthesize():
            comm = edge_tts.Communicate(sample_text, getattr(config, "EDGE_TTS_VOICE", "en-US-AriaNeural"))
            await comm.save(mp3_path)

        t0 = time.perf_counter()
        asyncio.run(_synthesize())
        t_edge_file = (time.perf_counter() - t0) * 1000

        results["edge_tts_file_based"] = {
            "voice": getattr(config, "EDGE_TTS_VOICE", "en-US-AriaNeural"),
            "file_synthesis_latency_ms": round(t_edge_file, 2),
            "status": "MEASURED"
        }
    except Exception as e:
        results["edge_tts_file_based"] = {
            "status": "FAILED",
            "error": str(e)
        }
    finally:
        if os.path.exists(mp3_path):
            os.remove(mp3_path)

    # 3. Edge-TTS in-memory streaming synthesis
    try:
        import io
        import soundfile as sf

        async def _stream_edge():
            comm = edge_tts.Communicate(sample_text, getattr(config, "EDGE_TTS_VOICE", "en-US-AriaNeural"))
            buf = bytearray()
            async for chunk in comm.stream():
                if chunk["type"] == "audio":
                    buf.extend(chunk["data"])
            return bytes(buf)

        t0 = time.perf_counter()
        audio_bytes = asyncio.run(_stream_edge())
        t_edge_memory = (time.perf_counter() - t0) * 1000

        results["edge_tts_in_memory"] = {
            "bytes_received": len(audio_bytes),
            "memory_synthesis_latency_ms": round(t_edge_memory, 2),
            "status": "MEASURED"
        }
    except Exception as e:
        results["edge_tts_in_memory"] = {
            "status": "FAILED",
            "error": str(e)
        }

    # True audible playback latency cannot be loopback-measured without microphone feedback
    results["true_audible_playback"] = {
        "status": "NOT MEASURED",
        "reason": "Acoustic loopback measurement requires physical microphone input"
    }

    return results

def run_diagnostics():
    print("=" * 60)
    print(" IRA VOICE ASSISTANT - PHASE 0 DIAGNOSTIC BENCHMARK")
    print("=" * 60)

    report = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "platform": {
            "os": sys.platform,
            "python_executable": sys.executable,
            "python_version": sys.version,
        },
        "stt": {},
        "llm": {},
        "tts": {},
        "classes": {}
    }

    print("\n[1/3] Running STT Diagnostics...")
    report["stt"] = measure_stt_baseline()
    print(f"  CPU Base Beam=5: {report['stt']['cpu_base_en_beam5']['transcribe_latency_ms']} ms")
    print(f"  CPU Base Beam=1: {report['stt']['cpu_base_en_beam1']['transcribe_latency_ms']} ms")
    if report["stt"]["cuda_base_en_beam1"]["status"] == "MEASURED":
        print(f"  CUDA Base Beam=1: {report['stt']['cuda_base_en_beam1']['transcribe_latency_ms']} ms")

    print("\n[2/3] Running LLM Diagnostics...")
    report["llm"] = measure_llm_baseline()
    if report["llm"]["non_streaming"]["status"] == "MEASURED":
        print(f"  Ollama Non-streaming: {report['llm']['non_streaming']['total_latency_ms']} ms")
    if report["llm"]["streaming"]["status"] == "MEASURED":
        print(f"  Ollama Streaming TTFT: {report['llm']['streaming']['ttft_ms']} ms")
        print(f"  Ollama Streaming TTFS: {report['llm']['streaming']['ttfs_ms']} ms")

    print("\n[3/3] Running TTS Diagnostics...")
    report["tts"] = measure_tts_baseline()
    if report["tts"]["pyttsx3"]["status"] == "MEASURED":
        print(f"  pyttsx3 Synthesis: {report['tts']['pyttsx3']['synthesis_latency_ms']} ms")
    if report["tts"]["edge_tts_file_based"]["status"] == "MEASURED":
        print(f"  Edge TTS File Synthesis: {report['tts']['edge_tts_file_based']['file_synthesis_latency_ms']} ms")
    if report["tts"]["edge_tts_in_memory"]["status"] == "MEASURED":
        print(f"  Edge TTS In-Memory: {report['tts']['edge_tts_in_memory']['memory_synthesis_latency_ms']} ms")

    # Estimated Composite Request Classes (Phase 0 Baseline)
    # Class A: STT CPU (567ms) + Post-speech silence (1200ms) + Tool execution (~20ms) + TTS Synthesis (~1444ms) = ~3,231ms
    # Class B: STT CPU (567ms) + Post-speech silence (1200ms) + Non-streaming LLM (~3000ms) + TTS Synthesis (~1444ms) = ~6,211ms
    # Class C: STT CPU (567ms) + Silence (1200ms) + First LLM (3000ms) + Tool (Mocked 100ms) + Second LLM (3000ms) + TTS (1444ms) = ~9,311ms
    stt_ms = report["stt"]["cpu_base_en_beam5"]["transcribe_latency_ms"]
    llm_ms = report["llm"]["non_streaming"].get("total_latency_ms", 3000)
    tts_ms = report["tts"]["edge_tts_file_based"].get("file_synthesis_latency_ms", 1444)
    silence_wait_ms = 1200.0  # Current record_until_silence setting

    report["classes"] = {
        "class_a_direct_action": {
            "description": "Direct OS action (e.g. open notepad, mocked)",
            "estimated_baseline_ms": round(silence_wait_ms + stt_ms + 30.0 + tts_ms, 2),
            "engineering_target_ms": "< 850 ms",
            "status": "COMPUTED_BASELINE"
        },
        "class_b_conversational": {
            "description": "Short conversational QA without tools",
            "estimated_baseline_ms": round(silence_wait_ms + stt_ms + llm_ms + tts_ms, 2),
            "engineering_target_ttfw_ms": "< 1,100 ms",
            "status": "COMPUTED_BASELINE"
        },
        "class_c_multistep_tool": {
            "description": "Multi-step tool workflow (mocked tool)",
            "estimated_baseline_ms": round(silence_wait_ms + stt_ms + (llm_ms * 2) + 100.0 + tts_ms, 2),
            "engineering_target_summary_ms": "< 3,800 ms",
            "status": "COMPUTED_BASELINE"
        }
    }

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"\n[REPORT] Saved benchmark diagnostics to: {REPORT_PATH}")
    print("=" * 60)

if __name__ == "__main__":
    run_diagnostics()
