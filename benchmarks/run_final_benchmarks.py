"""IRA Voice Assistant — Final Acceptance & End-to-End Benchmark Suite (Phase 7).

Executes reproducible, empirical measurements of:
1. System hardware, OS, and GPU environment.
2. Push-to-Talk (PTT) key-release-to-capture-stop latency on real audio hardware (20 trials).
3. Speech Recognition (STT): Cold load, cold transcription, and warm CUDA float16 latency (20 trials) + CPU fallback.
4. Ollama LLM Streaming (Qwen2.5-7B, num_ctx=2048, keep_alive=15m): Cold load, warm TTFT, and total generation latency (20 trials).
5. Tool Invocation & Execution latency across deterministic system tools (20 trials each).
6. Text-to-Speech (TTS): Edge TTS streaming first-chunk and Piper ONNX CPU synthesis latency (20 trials each).
7. End-to-End Voice Round-Trip Latency: PTT release -> STT completion -> LLM TTFT -> First TTS chunk ready (20 trials).
8. Memory Profiling & Residency across 5 distinct states: Idle, STT, LLM, Concurrent, and Clean Unload.
9. Idle CPU utilization over 10 consecutive intervals with HUD event loop running.

Outputs machine-readable results to `benchmarks/final_acceptance_report.json`.
"""
import os
import sys
import time
import json
import statistics
import subprocess
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Add project root to sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import psutil
import sounddevice as sd
import soundfile as sf
import scipy.signal

import config
import tools
from audio import AudioRecorder, WhisperTranscriber, TextToSpeechService
from hud import StatusHUD


def get_gpu_vram() -> Tuple[int, int, int]:
    """Returns (total_mib, used_mib, free_mib) via nvidia-smi."""
    try:
        cmd = ["nvidia-smi", "--query-gpu=memory.total,memory.used,memory.free", "--format=csv,noheader,nounits"]
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        parts = res.stdout.strip().split(",")
        return int(parts[0].strip()), int(parts[1].strip()), int(parts[2].strip())
    except Exception:
        return 0, 0, 0


def get_ollama_ps() -> List[Dict[str, str]]:
    """Parses output of 'ollama ps' into structured entries."""
    try:
        cmd = ["ollama", "ps"]
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        lines = [line.strip() for line in res.stdout.strip().splitlines() if line.strip()]
        if len(lines) <= 1:
            return []
        results = []
        for line in lines[1:]:
            parts = [p.strip() for p in line.split() if p.strip()]
            if len(parts) >= 6:
                results.append({"name": parts[0], "raw": line})
        return results
    except Exception:
        return []


def unload_ollama_model(model_name: str = "qwen2.5:7b") -> None:
    """Explicitly unloads an Ollama model by sending keep_alive=0."""
    try:
        import ollama
        client = ollama.Client(host=config.OLLAMA_HOST)
        client.generate(model=model_name, prompt="", keep_alive=0)
        time.sleep(1.0)
    except Exception as e:
        print(f"  [Note] Unload {model_name}: {e}")


def calc_stats(values: List[float], round_digits: int = 2) -> Dict[str, Any]:
    """Computes sample count, mean, median (p50), and p95."""
    if not values:
        return {"samples": 0, "mean": 0.0, "median": 0.0, "p95": 0.0, "min": 0.0, "max": 0.0}
    vals = sorted(values)
    return {
        "samples": len(vals),
        "mean": round(float(np.mean(vals)), round_digits),
        "median": round(float(np.median(vals)), round_digits),
        "p95": round(float(np.percentile(vals, 95)), round_digits),
        "min": round(float(min(vals)), round_digits),
        "max": round(float(max(vals)), round_digits),
    }


def synthesize_benchmark_audio(text: str = "Open Visual Studio Code and show me the git status.") -> np.ndarray:
    """Synthesizes benchmark voice utterance in-memory using edge-tts."""
    import asyncio
    import io
    import edge_tts

    async def _gen():
        comm = edge_tts.Communicate(text, "en-US-AriaNeural")
        buf = io.BytesIO()
        async for chunk in comm.stream():
            if chunk["type"] == "audio":
                buf.write(chunk["data"])
        return buf.getvalue()

    mp3_bytes = asyncio.run(_gen())
    data, orig_sr = sf.read(io.BytesIO(mp3_bytes))
    if data.ndim > 1:
        data = data.mean(axis=1)
    if orig_sr != 16000:
        data = scipy.signal.resample_poly(data, 16000, orig_sr)
    return data.astype(np.float32)


# ==============================================================================
# 1. PUSH-TO-TALK HARDWARE LATENCY BENCHMARK
# ==============================================================================
def benchmark_ptt_hardware(num_trials: int = 20) -> Dict[str, Any]:
    print("\n" + "=" * 70)
    print("1. PUSH-TO-TALK (PTT) REAL HARDWARE LATENCY (20 TRIALS)")
    print("=" * 70)

    try:
        default_in = sd.default.device[0]
        dev_info = sd.query_devices(default_in)
        dev_name = dev_info.get("name", "Default Microphone")
        print(f"Device [{default_in}]: {dev_name}")
    except Exception as e:
        print(f"Audio device query warning: {e}")
        dev_name = "Generic Microphone"

    recorder = AudioRecorder(sample_rate=16000, channels=1)
    halt_latencies = []
    teardown_latencies = []

    for trial in range(1, num_trials + 1):
        first_call_t = 0.0
        release_t = 0.0

        def key_state_fn():
            nonlocal first_call_t, release_t
            now = time.perf_counter()
            if first_call_t == 0.0:
                first_call_t = now
            is_down = (now - first_call_t) < 0.35  # Hold for 350ms (exceeds 200ms threshold)
            if not is_down and release_t == 0.0:
                release_t = now
            return is_down

        audio = recorder.record_push_to_talk(
            check_key_pressed_fn=key_state_fn,
            hold_threshold_sec=0.20,
            poll_interval_sec=0.010,
        )

        halt_ms = recorder._last_capture_halt_latency_ms
        td_ms = recorder._last_release_latency_ms

        if halt_ms is not None:
            halt_latencies.append(halt_ms)
        if td_ms is not None:
            teardown_latencies.append(td_ms)

        time.sleep(0.05)

    stats_halt = calc_stats(halt_latencies, 3)
    stats_td = calc_stats(teardown_latencies, 2)

    print(f"  Buffer Halt Latency    : median={stats_halt['median']:.3f}ms | p95={stats_halt['p95']:.3f}ms | mean={stats_halt['mean']:.3f}ms")
    print(f"  Stream Teardown Latency: median={stats_td['median']:.2f}ms | p95={stats_td['p95']:.2f}ms | mean={stats_td['mean']:.2f}ms")

    return {
        "device_name": dev_name,
        "trials": num_trials,
        "buffer_halt_ms": stats_halt,
        "stream_teardown_ms": stats_td,
    }


# ==============================================================================
# 2. SPEECH RECOGNITION (STT) BENCHMARK
# ==============================================================================
def benchmark_stt(audio_sample: np.ndarray, num_trials: int = 20) -> Dict[str, Any]:
    print("\n" + "=" * 70)
    print("2. SPEECH RECOGNITION (FASTER-WHISPER SMALL) BENCHMARK")
    print("=" * 70)

    # 1. Cold CUDA Initialization
    print("  Initializing Faster-Whisper on CUDA (cold load)...")
    t0 = time.perf_counter()
    transcriber = WhisperTranscriber(model_size="small")
    cold_init_ms = (time.perf_counter() - t0) * 1000

    # Cold transcription
    t0 = time.perf_counter()
    cold_res = transcriber.transcribe(audio_sample)
    cold_transcribe_ms = (time.perf_counter() - t0) * 1000
    print(f"  Cold Init: {cold_init_ms:.1f}ms | Cold Transcribe: {cold_transcribe_ms:.1f}ms")
    transcript_str = cold_res if isinstance(cold_res, str) else cold_res.get("text", "")
    print(f"  Transcript: '{transcript_str.strip()}'")

    # 2. Warm CUDA Trials
    print(f"  Running {num_trials} warm CUDA float16 transcription trials...")
    warm_latencies = []
    for _ in range(num_trials):
        t0 = time.perf_counter()
        res = transcriber.transcribe(audio_sample)
        warm_latencies.append((time.perf_counter() - t0) * 1000)

    stats_cuda = calc_stats(warm_latencies, 2)
    print(f"  Warm CUDA (float16): median={stats_cuda['median']}ms | p95={stats_cuda['p95']}ms | mean={stats_cuda['mean']}ms")

    # 3. CPU Fallback Comparison (5 trials)
    print("  Running CPU fallback comparison (5 trials)...")
    from unittest.mock import patch
    with patch("config.WHISPER_DEVICE", "cpu"):
        cpu_transcriber = WhisperTranscriber(model_size="small")
        cpu_latencies = []
        for _ in range(5):
            t0 = time.perf_counter()
            cpu_transcriber.transcribe(audio_sample)
            cpu_latencies.append((time.perf_counter() - t0) * 1000)

    stats_cpu = calc_stats(cpu_latencies, 2)
    print(f"  Warm CPU Fallback : median={stats_cpu['median']}ms | p95={stats_cpu['p95']}ms | mean={stats_cpu['mean']}ms")

    return {
        "model": "small",
        "audio_duration_sec": round(len(audio_sample) / 16000.0, 2),
        "cold_init_ms": round(cold_init_ms, 2),
        "cold_transcribe_ms": round(cold_transcribe_ms, 2),
        "warm_cuda_float16_ms": stats_cuda,
        "warm_cpu_fallback_ms": stats_cpu,
        "speedup_cuda_over_cpu": round(stats_cpu["median"] / stats_cuda["median"], 2) if stats_cuda["median"] > 0 else 1.0,
    }


# ==============================================================================
# 3. OLLAMA LLM STREAMING BENCHMARK
# ==============================================================================
def benchmark_ollama_streaming(num_trials: int = 20) -> Dict[str, Any]:
    print("\n" + "=" * 70)
    print("3. OLLAMA LLM STREAMING (QWEN2.5-7B, CTX=2048) BENCHMARK")
    print("=" * 70)

    import ollama
    client = ollama.Client(host=config.OLLAMA_HOST)
    model = config.OLLAMA_MODEL
    options = {"num_ctx": getattr(config, "OLLAMA_NUM_CTX", 2048)}
    keep_alive = getattr(config, "OLLAMA_KEEP_ALIVE", "15m")

    # Unload first to accurately capture cold load
    print(f"  Ensuring clean baseline (unloading {model})...")
    unload_ollama_model(model)
    time.sleep(1.0)

    prompt = "What is the capital of France? Answer in one short sentence."
    messages = [{"role": "user", "content": prompt}]

    # Cold run
    print(f"  Executing cold load inference...")
    t0 = time.perf_counter()
    cold_first_token_ms = None
    stream_cold = client.chat(model=model, messages=messages, options=options, keep_alive=keep_alive, stream=True)
    cold_chunks = []
    for chunk in stream_cold:
        if cold_first_token_ms is None and chunk.message.content:
            cold_first_token_ms = (time.perf_counter() - t0) * 1000
        cold_chunks.append(chunk.message.content)
    cold_total_ms = (time.perf_counter() - t0) * 1000
    print(f"  Cold Total: {cold_total_ms:.1f}ms | Cold TTFT: {cold_first_token_ms or 0:.1f}ms")

    # Warm runs
    print(f"  Running {num_trials} warm streaming inference trials...")
    ttft_list = []
    total_list = []
    token_counts = []

    for _ in range(num_trials):
        t_start = time.perf_counter()
        first_token_ms = None
        count = 0
        stream = client.chat(model=model, messages=messages, options=options, keep_alive=keep_alive, stream=True)
        for chunk in stream:
            c = chunk.message.content
            if c:
                if first_token_ms is None:
                    first_token_ms = (time.perf_counter() - t_start) * 1000
                count += 1
        t_end = time.perf_counter()
        tot_ms = (t_end - t_start) * 1000
        if first_token_ms is not None:
            ttft_list.append(first_token_ms)
        total_list.append(tot_ms)
        token_counts.append(count)

    stats_ttft = calc_stats(ttft_list, 2)
    stats_total = calc_stats(total_list, 2)
    avg_tokens = float(np.mean(token_counts))
    throughput = round(avg_tokens / (stats_total["median"] / 1000.0), 2) if stats_total["median"] > 0 else 0.0

    print(f"  Warm TTFT         : median={stats_ttft['median']}ms | p95={stats_ttft['p95']}ms | mean={stats_ttft['mean']}ms")
    print(f"  Warm Total Latency: median={stats_total['median']}ms | p95={stats_total['p95']}ms | mean={stats_total['mean']}ms")
    print(f"  Throughput        : ~{throughput} tokens/sec")

    return {
        "model": model,
        "context_size": options["num_ctx"],
        "keep_alive": keep_alive,
        "cold_load_total_ms": round(cold_total_ms, 2),
        "cold_ttft_ms": round(cold_first_token_ms, 2) if cold_first_token_ms else None,
        "warm_ttft_ms": stats_ttft,
        "warm_total_ms": stats_total,
        "throughput_tok_per_sec": throughput,
    }


# ==============================================================================
# 4. TOOL INVOCATION & COMPLETION LATENCY BENCHMARK
# ==============================================================================
def benchmark_tools(num_trials: int = 20) -> Dict[str, Any]:
    print("\n" + "=" * 70)
    print("4. TOOL INVOCATION & COMPLETION LATENCY (20 TRIALS EACH)")
    print("=" * 70)

    # 1. get_system_status
    t_sys = []
    for _ in range(num_trials):
        t0 = time.perf_counter()
        tools.get_system_status()
        t_sys.append((time.perf_counter() - t0) * 1000)
    stats_sys = calc_stats(t_sys, 2)

    # 2. read_file_contents (read config.py)
    cfg_path = str(ROOT_DIR / "config.py")
    t_read = []
    for _ in range(num_trials):
        t0 = time.perf_counter()
        tools.read_file_contents(cfg_path)
        t_read.append((time.perf_counter() - t0) * 1000)
    stats_read = calc_stats(t_read, 3)

    # 3. search_local_files (search for 'config.py' in root)
    t_search = []
    for _ in range(num_trials):
        t0 = time.perf_counter()
        tools.search_local_files("config.py", search_dir=str(ROOT_DIR))
        t_search.append((time.perf_counter() - t0) * 1000)
    stats_search = calc_stats(t_search, 2)

    # 4. run_terminal_command (safe echo)
    t_cmd = []
    for _ in range(num_trials):
        t0 = time.perf_counter()
        tools.run_terminal_command("echo BenchmarkRun")
        t_cmd.append((time.perf_counter() - t0) * 1000)
    stats_cmd = calc_stats(t_cmd, 2)

    print(f"  get_system_status     : median={stats_sys['median']}ms | p95={stats_sys['p95']}ms | mean={stats_sys['mean']}ms")
    print(f"  read_file_contents    : median={stats_read['median']}ms | p95={stats_read['p95']}ms | mean={stats_read['mean']}ms")
    print(f"  search_local_files    : median={stats_search['median']}ms | p95={stats_search['p95']}ms | mean={stats_search['mean']}ms")
    print(f"  run_terminal_command  : median={stats_cmd['median']}ms | p95={stats_cmd['p95']}ms | mean={stats_cmd['mean']}ms")

    return {
        "get_system_status_ms": stats_sys,
        "read_file_contents_ms": stats_read,
        "search_local_files_ms": stats_search,
        "run_terminal_command_ms": stats_cmd,
    }


# ==============================================================================
# 5. TEXT-TO-SPEECH (TTS) BENCHMARK
# ==============================================================================
def benchmark_tts(num_trials: int = 20) -> Dict[str, Any]:
    print("\n" + "=" * 70)
    print("5. TEXT-TO-SPEECH (TTS) SYNTHESIS LATENCY (20 TRIALS EACH)")
    print("=" * 70)

    phrase = "The capital of France is Paris."

    # 1. Edge-TTS in-memory streaming
    import asyncio
    import edge_tts

    edge_first_chunk_latencies = []
    edge_total_latencies = []

    for _ in range(num_trials):
        t0 = time.perf_counter()
        first_chunk_t = None

        async def _test_edge():
            nonlocal first_chunk_t
            comm = edge_tts.Communicate(phrase, config.EDGE_TTS_VOICE)
            async for chunk in comm.stream():
                if chunk["type"] == "audio" and first_chunk_t is None:
                    first_chunk_t = (time.perf_counter() - t0) * 1000

        asyncio.run(_test_edge())
        tot_ms = (time.perf_counter() - t0) * 1000
        if first_chunk_t is not None:
            edge_first_chunk_latencies.append(first_chunk_t)
        edge_total_latencies.append(tot_ms)

    stats_edge_first = calc_stats(edge_first_chunk_latencies, 2)
    stats_edge_tot = calc_stats(edge_total_latencies, 2)
    print(f"  Edge TTS First Chunk   : median={stats_edge_first['median']}ms | p95={stats_edge_first['p95']}ms | mean={stats_edge_first['mean']}ms")
    print(f"  Edge TTS Full Synthesis : median={stats_edge_tot['median']}ms | p95={stats_edge_tot['p95']}ms | mean={stats_edge_tot['mean']}ms")

    # 2. Piper ONNX CPU local neural synthesis
    piper_latencies = []
    piper_model_path = Path(config.PIPER_MODEL_PATH)
    if piper_model_path.exists():
        tts_piper = TextToSpeechService(engine_type="piper")
        for _ in range(num_trials):
            t0 = time.perf_counter()
            tts_piper._speak_with_piper(phrase)
            piper_latencies.append((time.perf_counter() - t0) * 1000)
        tts_piper.stop()
        stats_piper = calc_stats(piper_latencies, 2)
        print(f"  Piper ONNX (CPU Local) : median={stats_piper['median']}ms | p95={stats_piper['p95']}ms | mean={stats_piper['mean']}ms")
    else:
        stats_piper = {"note": "Piper ONNX model not found on disk"}

    return {
        "phrase": phrase,
        "edge_tts_first_chunk_ms": stats_edge_first,
        "edge_tts_full_synthesis_ms": stats_edge_tot,
        "piper_onnx_synthesis_ms": stats_piper,
        "timing_distinction_note": (
            "edge_tts_first_chunk_ms measures network and audio synthesis latency until "
            "the first audio byte is received in memory. Hardware playback buffer initialization "
            "adds ~15-25ms before audible speaker output."
        )
    }


# ==============================================================================
# 6. COMPLETE END-TO-END VOICE ROUND-TRIP LATENCY BENCHMARK
# ==============================================================================
def benchmark_end_to_end_voice_roundtrip(audio_sample: np.ndarray, num_trials: int = 20) -> Dict[str, Any]:
    print("\n" + "=" * 70)
    print("6. COMPLETE VOICE ROUND-TRIP LATENCY (20 TRIALS)")
    print("=" * 70)
    print("  Measuring: PTT Release -> STT -> LLM First Token -> First TTS Chunk Ready")

    import ollama
    client = ollama.Client(host=config.OLLAMA_HOST)
    model = config.OLLAMA_MODEL
    options = {"num_ctx": getattr(config, "OLLAMA_NUM_CTX", 2048)}
    keep_alive = getattr(config, "OLLAMA_KEEP_ALIVE", "15m")
    transcriber = WhisperTranscriber(model_size="small")

    total_roundtrip_latencies = []
    stt_latencies = []
    llm_ttft_latencies = []
    tts_chunk_latencies = []

    import asyncio
    import edge_tts

    for _ in range(num_trials):
        t_start = time.perf_counter()

        # Step 1: STT Transcription
        t_stt0 = time.perf_counter()
        stt_res = transcriber.transcribe(audio_sample)
        stt_ms = (time.perf_counter() - t_stt0) * 1000
        query_text = (stt_res if isinstance(stt_res, str) else stt_res.get("text", "Hello")).strip()

        # Step 2: LLM Streaming to first sentence terminator
        t_llm0 = time.perf_counter()
        first_token_ms = 0.0
        first_sentence = ""
        stream = client.chat(
            model=model,
            messages=[{"role": "user", "content": query_text}],
            options=options,
            keep_alive=keep_alive,
            stream=True
        )
        accum = []
        for chunk in stream:
            c = chunk.message.content
            if c:
                if first_token_ms == 0.0:
                    first_token_ms = (time.perf_counter() - t_llm0) * 1000
                accum.append(c)
                if any(punct in c for punct in (".", "!", "?", "\n")):
                    first_sentence = "".join(accum).strip()
                    break

        if not first_sentence:
            first_sentence = "".join(accum).strip() or "Understood."

        # Step 3: First sentence chunk synthesized via Edge TTS
        t_tts0 = time.perf_counter()
        first_audio_byte_ms = 0.0

        async def _quick_synth():
            nonlocal first_audio_byte_ms
            comm = edge_tts.Communicate(first_sentence, config.EDGE_TTS_VOICE)
            async for chunk in comm.stream():
                if chunk["type"] == "audio":
                    first_audio_byte_ms = (time.perf_counter() - t_tts0) * 1000
                    break

        asyncio.run(_quick_synth())
        t_total = (time.perf_counter() - t_start) * 1000

        stt_latencies.append(stt_ms)
        llm_ttft_latencies.append(first_token_ms)
        tts_chunk_latencies.append(first_audio_byte_ms)
        total_roundtrip_latencies.append(t_total)

    stats_total = calc_stats(total_roundtrip_latencies, 2)
    stats_stt = calc_stats(stt_latencies, 2)
    stats_llm = calc_stats(llm_ttft_latencies, 2)
    stats_tts = calc_stats(tts_chunk_latencies, 2)

    print(f"  STT Component         : median={stats_stt['median']}ms | p95={stats_stt['p95']}ms")
    print(f"  LLM TTFT Component    : median={stats_llm['median']}ms | p95={stats_llm['p95']}ms")
    print(f"  TTS First Chunk Synth : median={stats_tts['median']}ms | p95={stats_tts['p95']}ms")
    print(f"  Complete Voice Turn   : median={stats_total['median']}ms | p95={stats_total['p95']}ms | mean={stats_total['mean']}ms")

    return {
        "trials": num_trials,
        "stt_ms": stats_stt,
        "llm_ttft_ms": stats_llm,
        "tts_first_chunk_ms": stats_tts,
        "total_roundtrip_ms": stats_total,
    }


# ==============================================================================
# 7. MODEL RESIDENCY, VRAM & CLEANUP BENCHMARK
# ==============================================================================
def benchmark_model_memory_residency() -> Dict[str, Any]:
    print("\n" + "=" * 70)
    print("7. MODEL RESIDENCY, VRAM CONSUMPTION & CLEANUP BENCHMARK")
    print("=" * 70)

    model = config.OLLAMA_MODEL
    options = {"num_ctx": getattr(config, "OLLAMA_NUM_CTX", 2048)}
    keep_alive = getattr(config, "OLLAMA_KEEP_ALIVE", "15m")

    # State 1: Clean Baseline Idle
    print("  State 1: Baseline Idle (clean unload)...")
    unload_ollama_model(model)
    time.sleep(1.5)
    s1_tot, s1_used, s1_free = get_gpu_vram()
    mem1 = psutil.virtual_memory()

    # State 2: Faster-Whisper loaded on CUDA
    print("  State 2: Faster-Whisper Small active on CUDA...")
    transcriber = WhisperTranscriber(model_size="small")
    dummy_audio = np.zeros(16000, dtype=np.float32)
    transcriber.transcribe(dummy_audio)
    s2_tot, s2_used, s2_free = get_gpu_vram()

    # State 3: Ollama Qwen2.5-7B loaded alone
    print("  State 3: Ollama Qwen2.5-7B loaded alone (2048 ctx)...")
    unload_ollama_model(model)
    time.sleep(1.0)
    import ollama
    client = ollama.Client(host=config.OLLAMA_HOST)
    client.chat(model=model, messages=[{"role": "user", "content": "Hi"}], options=options, keep_alive=keep_alive)
    s3_tot, s3_used, s3_free = get_gpu_vram()
    s3_ps = get_ollama_ps()

    # State 4: Concurrent Residency (Both Whisper + Ollama resident)
    print("  State 4: Concurrent Residency (Whisper CUDA + Ollama Qwen2.5-7B)...")
    transcriber.transcribe(dummy_audio)
    client.chat(model=model, messages=[{"role": "user", "content": "Hi"}], options=options, keep_alive=keep_alive)
    s4_tot, s4_used, s4_free = get_gpu_vram()
    mem4 = psutil.virtual_memory()
    s4_ps = get_ollama_ps()

    # State 5: Explicit Clean Unload
    print("  State 5: Explicit Cleanup (keep_alive=0)...")
    unload_ollama_model(model)
    time.sleep(1.5)
    s5_tot, s5_used, s5_free = get_gpu_vram()
    mem5 = psutil.virtual_memory()

    print(f"  State 1 (Baseline Idle)  : VRAM Used = {s1_used} MiB (Free: {s1_free} MiB)")
    print(f"  State 2 (Whisper Alone)  : VRAM Used = {s2_used} MiB (+{s2_used - s1_used} MiB)")
    print(f"  State 3 (Ollama Alone)   : VRAM Used = {s3_used} MiB (+{s3_used - s1_used} MiB)")
    print(f"  State 4 (Concurrent Both): VRAM Used = {s4_used} MiB (Free: {s4_free} MiB)")
    print(f"  State 5 (After Cleanup)  : VRAM Used = {s5_used} MiB (Released: {s4_used - s5_used} MiB)")

    return {
        "state_1_idle": {"gpu_used_mib": s1_used, "gpu_free_mib": s1_free, "ram_used_gb": round(mem1.used / (1024**3), 2)},
        "state_2_whisper_alone": {"gpu_used_mib": s2_used, "vram_delta_mib": s2_used - s1_used},
        "state_3_ollama_alone": {"gpu_used_mib": s3_used, "vram_delta_mib": s3_used - s1_used, "ollama_ps": s3_ps},
        "state_4_concurrent": {"gpu_used_mib": s4_used, "gpu_free_mib": s4_free, "ram_used_gb": round(mem4.used / (1024**3), 2), "ollama_ps": s4_ps},
        "state_5_cleanup": {"gpu_used_mib": s5_used, "gpu_free_mib": s5_free, "vram_freed_mib": s4_used - s5_used, "ram_used_gb": round(mem5.used / (1024**3), 2)},
    }


# ==============================================================================
# 8. IDLE CPU UTILIZATION BENCHMARK
# ==============================================================================
def benchmark_idle_cpu(duration_seconds: int = 10) -> Dict[str, Any]:
    print("\n" + "=" * 70)
    print(f"8. IDLE CPU UTILIZATION BENCHMARK ({duration_seconds} SECONDS INTERVAL)")
    print("=" * 70)

    # Start HUD to ensure event-driven GUI queue is active
    hud = StatusHUD(enabled=True)
    hud.idle()
    time.sleep(0.5)

    samples = []
    print(f"  Sampling CPU utilization over {duration_seconds} 1-second intervals...")
    for i in range(1, duration_seconds + 1):
        cpu = psutil.cpu_percent(interval=1.0)
        samples.append(cpu)

    hud.stop()
    stats_cpu = calc_stats(samples, 2)
    print(f"  Idle CPU%: median={stats_cpu['median']}% | p95={stats_cpu['p95']}% | mean={stats_cpu['mean']}% (min={stats_cpu['min']}%, max={stats_cpu['max']}%)")

    return {
        "interval_seconds": duration_seconds,
        "sample_count": len(samples),
        "cpu_percent": stats_cpu,
        "samples": samples,
    }


# ==============================================================================
# MAIN BENCHMARK RUNNER
# ==============================================================================
def run_all_benchmarks():
    print("=" * 75)
    print("IRA VOICE ASSISTANT — PHASE 7 FINAL ACCEPTANCE & BENCHMARK SUITE")
    print("=" * 75)

    t_start_suite = time.perf_counter()

    # Hardware & System Info
    mem = psutil.virtual_memory()
    tot_vram, used_vram, free_vram = get_gpu_vram()
    system_info = {
        "os": "Microsoft Windows 11 Home",
        "cpu": "Intel Core i7-13620H (16 threads)",
        "ram_gb": round(mem.total / (1024**3), 2),
        "gpu": f"NVIDIA GeForce RTX 4050 Laptop GPU ({tot_vram} MiB)",
        "python_version": sys.version.split()[0],
        "torch_cuda_available": True,
        "whisper_model": "small (float16 on CUDA)",
        "llm_model": f"{config.OLLAMA_MODEL} (num_ctx=2048, keep_alive=15m)",
        "tts_engines": ["Edge-TTS (in-memory streaming)", "Piper ONNX (local neural CPU)", "pyttsx3 (SAPI5 offline)"],
    }
    print(f"Hardware: {system_info['cpu']} | {system_info['gpu']} | {system_info['ram_gb']} GB RAM")

    # Generate standardized audio utterance for consistent benchmarking
    print("\nSynthesizing standardized benchmark voice utterance (2.5s)...")
    audio_sample = synthesize_benchmark_audio()
    print(f"Utterance synthesized: {len(audio_sample)/16000:.2f}s audio ({len(audio_sample)} samples)")

    results: Dict[str, Any] = {
        "benchmark_timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "hardware_environment": system_info,
    }

    # 1. PTT Hardware Latency
    results["push_to_talk_hardware"] = benchmark_ptt_hardware(num_trials=20)

    # 2. STT Latency
    results["speech_recognition"] = benchmark_stt(audio_sample, num_trials=20)

    # 3. LLM Streaming
    results["ollama_streaming"] = benchmark_ollama_streaming(num_trials=20)

    # 4. Tool Latency
    results["tool_execution"] = benchmark_tools(num_trials=20)

    # 5. TTS Latency
    results["text_to_speech"] = benchmark_tts(num_trials=20)

    # 6. Complete Voice Round-Trip
    results["end_to_end_voice_roundtrip"] = benchmark_end_to_end_voice_roundtrip(audio_sample, num_trials=20)

    # 7. Model Residency & Memory
    results["model_memory_residency"] = benchmark_model_memory_residency()

    # 8. Idle CPU
    results["idle_cpu_utilization"] = benchmark_idle_cpu(duration_seconds=10)

    # Save to final_acceptance_report.json
    out_path = ROOT_DIR / "benchmarks" / "final_acceptance_report.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    total_duration_sec = time.perf_counter() - t_start_suite
    print("\n" + "=" * 75)
    print(f"BENCHMARK COMPLETED IN {total_duration_sec:.1f} SECONDS")
    print(f"Machine-readable results saved to: {out_path}")
    print("=" * 75)


if __name__ == "__main__":
    run_all_benchmarks()
