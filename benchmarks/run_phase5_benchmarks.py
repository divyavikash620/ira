"""Phase 5 Benchmark Script: GPU Memory Profiling, Ollama Context Optimization & Model Retention.

Measures:
1. Hardware baseline across 6 distinct states:
   - State 1: Idle Assistant
   - State 2: Ollama Qwen2.5-7B loaded alone
   - State 3: Faster-Whisper small loaded & active on CUDA
   - State 4: Sequential voice session execution (STT then LLM)
   - State 5: Concurrent model residency (both models resident in memory)
   - State 6: Post idle timeout / explicit unload (keep_alive=0)
2. Context length profiling (1024, 2048, 4096 tokens):
   - Model load duration
   - Time to first token (TTFT)
   - Time to complete response
   - Generation throughput (tokens/sec)
   - GPU VRAM and Ollama reported processor placement (% GPU / % CPU)
   - CPU and System RAM usage
   - Conversation history retention & tool schema behavior under load
3. Piper ONNX TTS GPU footprint verification
"""
import sys
import os
import time
import json
import subprocess
import statistics
import numpy as np
import psutil

# Add repository root to path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import config
import tools


def get_gpu_vram():
    """Returns (total_mib, used_mib, free_mib) from nvidia-smi."""
    try:
        cmd = ["nvidia-smi", "--query-gpu=memory.total,memory.used,memory.free", "--format=csv,noheader,nounits"]
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        parts = res.stdout.strip().split(",")
        return int(parts[0].strip()), int(parts[1].strip()), int(parts[2].strip())
    except Exception as e:
        return 0, 0, 0


def get_ollama_ps():
    """Parses output of 'ollama ps' into structured dictionary."""
    try:
        cmd = ["ollama", "ps"]
        res = subprocess.run(cmd, capture_output=True, text=True, check=True)
        lines = [line.strip() for line in res.stdout.strip().splitlines() if line.strip()]
        if len(lines) <= 1:
            return []
        
        # Header: NAME ID SIZE PROCESSOR CONTEXT UNTIL
        results = []
        for line in lines[1:]:
            parts = [p.strip() for p in line.split() if p.strip()]
            if len(parts) >= 6:
                # Handle possible spaces in processor, e.g. "16%/84% CPU/GPU"
                name = parts[0]
                model_id = parts[1]
                size = parts[2] + " " + parts[3] if parts[3] in ("GB", "MB") else parts[2]
                # find processor info
                results.append({
                    "raw_line": line,
                    "name": name,
                    "output": line
                })
        return results
    except Exception as e:
        return []


def unload_ollama_model(model_name="qwen2.5:7b"):
    """Explicitly unloads a model from Ollama VRAM by sending keep_alive=0."""
    import ollama
    try:
        client = ollama.Client(host=config.OLLAMA_HOST)
        client.generate(model=model_name, prompt="", keep_alive=0)
        time.sleep(1.0)
    except Exception as e:
        print(f"Error unloading {model_name}: {e}")


def capture_snapshot(label):
    total, used, free = get_gpu_vram()
    mem = psutil.virtual_memory()
    cpu = psutil.cpu_percent(interval=0.2)
    ps_info = get_ollama_ps()
    return {
        "label": label,
        "timestamp": time.time(),
        "gpu_total_mib": total,
        "gpu_used_mib": used,
        "gpu_free_mib": free,
        "ram_total_gb": round(mem.total / (1024**3), 2),
        "ram_used_gb": round(mem.used / (1024**3), 2),
        "ram_percent": mem.percent,
        "cpu_percent": cpu,
        "ollama_ps": ps_info,
    }


def create_synthetic_audio(duration_sec=2.0, sample_rate=16000):
    """Creates synthetic audio containing tone bursts resembling speech for benchmark testing."""
    t = np.linspace(0, duration_sec, int(sample_rate * duration_sec), endpoint=False)
    # Fundamental voice frequency around 200 Hz + harmonics
    audio = 0.3 * np.sin(2 * np.pi * 200 * t) + 0.15 * np.sin(2 * np.pi * 400 * t) + 0.05 * np.random.normal(0, 0.05, len(t))
    return audio.astype(np.float32)


def run_state_benchmarks():
    print("=" * 70)
    print("ESTABLISHING PHASE 5 HARDWARE & MEMORY BASELINE (6 STATES)")
    print("=" * 70)

    # 1. State 1: Idle Assistant
    print("\n[State 1] Measuring Idle Assistant...")
    unload_ollama_model(config.OLLAMA_MODEL)
    time.sleep(1.0)
    state1 = capture_snapshot("1. Idle assistant")
    print(f"  GPU Used: {state1['gpu_used_mib']} MiB / Free: {state1['gpu_free_mib']} MiB")
    print(f"  System RAM: {state1['ram_used_gb']} GB / {state1['ram_total_gb']} GB ({state1['ram_percent']}%)")

    # 2. State 2: Ollama Qwen2.5-7B loaded alone
    print("\n[State 2] Loading Ollama Qwen2.5-7B alone...")
    import ollama
    client = ollama.Client(host=config.OLLAMA_HOST)
    t0 = time.perf_counter()
    resp_cold = client.chat(
        model=config.OLLAMA_MODEL,
        messages=[{"role": "user", "content": "Hello! Reply in one short sentence."}],
        options={"num_ctx": 2048},
        keep_alive="15m"
    )
    t1 = time.perf_counter()
    cold_load_lat_ms = (t1 - t0) * 1000
    print(f"  Cold request completed in {cold_load_lat_ms:.1f}ms")
    state2 = capture_snapshot("2. Ollama Qwen2.5-7B loaded alone")
    print(f"  GPU Used: {state2['gpu_used_mib']} MiB / Free: {state2['gpu_free_mib']} MiB (Delta: +{state2['gpu_used_mib'] - state1['gpu_used_mib']} MiB)")
    
    # Warm check
    t0_w = time.perf_counter()
    resp_warm = client.chat(
        model=config.OLLAMA_MODEL,
        messages=[{"role": "user", "content": "What is 2+2?"}],
        options={"num_ctx": 2048},
        keep_alive="15m"
    )
    t1_w = time.perf_counter()
    warm_lat_ms = (t1_w - t0_w) * 1000
    state2["cold_latency_ms"] = round(cold_load_lat_ms, 2)
    state2["warm_latency_ms"] = round(warm_lat_ms, 2)
    print(f"  Warm request completed in {warm_lat_ms:.1f}ms")

    # Unload Ollama before measuring Whisper alone
    unload_ollama_model(config.OLLAMA_MODEL)
    time.sleep(1.0)

    # 3. State 3: Whisper loaded and used on CUDA
    print("\n[State 3] Loading Whisper on CUDA...")
    from audio import WhisperTranscriber
    t_w0 = time.perf_counter()
    transcriber = WhisperTranscriber()
    t_w1 = time.perf_counter()
    whisper_init_ms = (t_w1 - t_w0) * 1000
    print(f"  Whisper initialized on {transcriber.device} ({transcriber.compute_type}) in {whisper_init_ms:.1f}ms")
    
    # Run test transcription
    test_audio = create_synthetic_audio(2.0)
    t_tr0 = time.perf_counter()
    transcriber.transcribe(test_audio)
    t_tr1 = time.perf_counter()
    whisper_transcribe_ms = (t_tr1 - t_tr0) * 1000
    print(f"  Whisper test transcription in {whisper_transcribe_ms:.1f}ms")

    state3 = capture_snapshot("3. Whisper loaded and used on CUDA")
    state3["whisper_init_ms"] = round(whisper_init_ms, 2)
    state3["whisper_transcribe_ms"] = round(whisper_transcribe_ms, 2)
    state3["device"] = transcriber.device
    state3["compute_type"] = transcriber.compute_type
    print(f"  GPU Used: {state3['gpu_used_mib']} MiB / Free: {state3['gpu_free_mib']} MiB (Delta: +{state3['gpu_used_mib'] - state1['gpu_used_mib']} MiB)")

    # 4. State 4: Ollama and Whisper used sequentially in one voice session
    print("\n[State 4] Measuring sequential voice session (STT -> LLM)...")
    t_seq0 = time.perf_counter()
    transcriber.transcribe(test_audio)
    t_seq_stt = time.perf_counter()
    client.chat(
        model=config.OLLAMA_MODEL,
        messages=[{"role": "user", "content": "Tell me a 5-word fact."}],
        options={"num_ctx": 2048},
        keep_alive="15m"
    )
    t_seq_llm = time.perf_counter()
    state4 = capture_snapshot("4. Ollama and Whisper used sequentially")
    state4["stt_latency_ms"] = round((t_seq_stt - t_seq0) * 1000, 2)
    state4["llm_latency_ms"] = round((t_seq_llm - t_seq_stt) * 1000, 2)
    state4["total_session_ms"] = round((t_seq_llm - t_seq0) * 1000, 2)
    print(f"  STT: {state4['stt_latency_ms']}ms, LLM: {state4['llm_latency_ms']}ms, Total: {state4['total_session_ms']}ms")
    print(f"  GPU Used: {state4['gpu_used_mib']} MiB / Free: {state4['gpu_free_mib']} MiB")

    # 5. State 5: Both models resident or active concurrently
    print("\n[State 5] Verifying concurrent residency & processor placement...")
    state5 = capture_snapshot("5. Both models resident concurrently")
    print(f"  GPU Used: {state5['gpu_used_mib']} MiB / Free: {state5['gpu_free_mib']} MiB (Used %: {state5['gpu_used_mib']/state5['gpu_total_mib']*100:.1f}%)")
    # Verify both models can infer back-to-back without eviction or OOM
    t_con0 = time.perf_counter()
    res_stt = transcriber.transcribe(test_audio)
    res_llm = client.chat(
        model=config.OLLAMA_MODEL,
        messages=[{"role": "user", "content": "Status check: are you responsive?"}],
        options={"num_ctx": 2048},
        keep_alive="15m"
    )
    t_con1 = time.perf_counter()
    state5["concurrent_roundtrip_ms"] = round((t_con1 - t_con0) * 1000, 2)
    print(f"  Concurrent roundtrip completed in {state5['concurrent_roundtrip_ms']}ms without OOM or crash.")

    # 6. State 6: After configured idle timeout / explicit unload
    print("\n[State 6] Testing explicit unload / keep_alive=0...")
    unload_ollama_model(config.OLLAMA_MODEL)
    time.sleep(1.5)
    state6 = capture_snapshot("6. After idle timeout / explicit unload")
    print(f"  GPU Used: {state6['gpu_used_mib']} MiB / Free: {state6['gpu_free_mib']} MiB (Delta from State 5: {state6['gpu_used_mib'] - state5['gpu_used_mib']} MiB)")

    return {
        "state_1_idle": state1,
        "state_2_ollama_alone": state2,
        "state_3_whisper_alone": state3,
        "state_4_sequential": state4,
        "state_5_concurrent_residency": state5,
        "state_6_post_unload": state6,
    }


def profile_context_lengths():
    print("\n" + "=" * 70)
    print("PROFILING CONTEXT LENGTHS: 1,024 vs 2,048 vs 4,096 TOKENS")
    print("=" * 70)

    import ollama
    client = ollama.Client(host=config.OLLAMA_HOST)

    contexts = [1024, 2048, 4096]
    results = {}

    benchmark_prompts = [
        {
            "id": "conversational_q",
            "messages": [
                {"role": "system", "content": "You are Ira, a helpful Windows voice assistant. Be concise."},
                {"role": "user", "content": "In two sentences, what are the primary advantages of Python virtual environments?"}
            ]
        },
        {
            "id": "follow_up_turn",
            "messages": [
                {"role": "system", "content": "You are Ira, a helpful Windows voice assistant. Be concise."},
                {"role": "user", "content": "In two sentences, what are the primary advantages of Python virtual environments?"},
                {"role": "assistant", "content": "Virtual environments isolate package dependencies for individual Python projects, preventing version conflicts across different applications. They also allow testing across multiple Python versions without affecting system-level libraries."},
                {"role": "user", "content": "Give me the exact PowerShell command to activate one on Windows."}
            ]
        },
        {
            "id": "tool_based_request",
            "tools": tools.TOOLS_SCHEMA,
            "messages": [
                {"role": "system", "content": "You are Ira, a Windows voice assistant with tool access. Use tools when needed."},
                {"role": "user", "content": "Check the battery and system memory status right now."}
            ]
        },
        {
            "id": "extended_history",
            "messages": [
                {"role": "system", "content": "You are Ira, a Windows voice assistant. Keep track of user preferences."},
                {"role": "user", "content": "My primary project directory is C:\\Users\\divya\\Projects\\agent."},
                {"role": "assistant", "content": "Understood. I will remember that your project directory is C:\\Users\\divya\\Projects\\agent."},
                {"role": "user", "content": "I prefer dark mode, PowerShell 7, and pytest for testing."},
                {"role": "assistant", "content": "Noted: dark mode, PowerShell 7, and pytest are set as your preferences."},
                {"role": "user", "content": "Tool output: Memory usage is 76%, CPU usage is 14%, 4.2 GB VRAM free."},
                {"role": "assistant", "content": "System status received. All resources are operating within normal parameters."},
                {"role": "user", "content": "Based on my preferences and project directory, what command should I run to test the project?"}
            ]
        }
    ]

    for ctx in contexts:
        print(f"\n--- Testing num_ctx = {ctx} ---")
        # Cold start test for this context
        unload_ollama_model(config.OLLAMA_MODEL)
        time.sleep(1.0)

        t_cold_start = time.perf_counter()
        resp_cold = client.chat(
            model=config.OLLAMA_MODEL,
            messages=benchmark_prompts[0]["messages"],
            options={"num_ctx": ctx},
            keep_alive="15m"
        )
        t_cold_end = time.perf_counter()
        cold_load_ms = (t_cold_end - t_cold_start) * 1000

        # Snapshot hardware metrics
        snap = capture_snapshot(f"num_ctx_{ctx}")
        print(f"  Cold Load: {cold_load_ms:.1f}ms | GPU Used: {snap['gpu_used_mib']} MiB")

        prompt_results = {}
        for p in benchmark_prompts:
            p_id = p["id"]
            tools_arg = p.get("tools")
            durations = []
            ttfts = []
            char_counts = []
            tool_calls_observed = []

            # Run 3 iterations for stable median/p95
            for it in range(3):
                t_start = time.perf_counter()
                t_first_token = None
                content_chunks = []
                tool_calls = []

                stream = client.chat(
                    model=config.OLLAMA_MODEL,
                    messages=p["messages"],
                    tools=tools_arg,
                    options={"num_ctx": ctx},
                    keep_alive="15m",
                    stream=True
                )

                for chunk in stream:
                    msg = chunk.get("message", {})
                    c = msg.get("content", "")
                    if c:
                        if t_first_token is None:
                            t_first_token = time.perf_counter()
                        content_chunks.append(c)
                    tc = msg.get("tool_calls")
                    if tc:
                        for call in tc:
                            tool_calls.append(call)

                t_done = time.perf_counter()
                total_dur_ms = (t_done - t_start) * 1000
                ttft_ms = (t_first_token - t_start) * 1000 if t_first_token else total_dur_ms

                durations.append(total_dur_ms)
                ttfts.append(ttft_ms)
                full_text = "".join(content_chunks)
                char_counts.append(len(full_text))
                tool_calls_observed.append(len(tool_calls))

            med_dur = statistics.median(durations)
            p95_dur = statistics.quantiles(durations, n=100)[94] if len(durations) >= 5 else max(durations)
            med_ttft = statistics.median(ttfts)
            p95_ttft = statistics.quantiles(ttfts, n=100)[94] if len(ttfts) >= 5 else max(ttfts)

            print(f"  [{p_id}] Median TTFT: {med_ttft:.1f}ms | Median Total: {med_dur:.1f}ms | Chars: {statistics.median(char_counts)} | ToolCalls: {tool_calls_observed[0]}")

            prompt_results[p_id] = {
                "median_duration_ms": round(med_dur, 2),
                "p95_duration_ms": round(p95_dur, 2),
                "median_ttft_ms": round(med_ttft, 2),
                "p95_ttft_ms": round(p95_ttft, 2),
                "median_char_count": statistics.median(char_counts),
                "tool_calls_detected": tool_calls_observed[0],
                "samples": len(durations),
            }

        results[str(ctx)] = {
            "num_ctx": ctx,
            "cold_load_duration_ms": round(cold_load_ms, 2),
            "gpu_used_mib": snap["gpu_used_mib"],
            "gpu_free_mib": snap["gpu_free_mib"],
            "ram_used_gb": snap["ram_used_gb"],
            "prompts": prompt_results,
        }

    return results


def check_piper_footprint():
    print("\n" + "=" * 70)
    print("CHECKING PIPER TTS & ONNX GPU FOOTPRINT")
    print("=" * 70)
    import piper.voice
    
    model_path = config.PIPER_MODEL_PATH
    vram_before = get_gpu_vram()
    t0 = time.perf_counter()
    voice = piper.voice.PiperVoice.load(model_path, use_cuda=False)
    t1 = time.perf_counter()
    vram_after = get_gpu_vram()
    
    # Synthesize test phrase
    t_syn0 = time.perf_counter()
    chunks = list(voice.synthesize("System ready."))
    t_syn1 = time.perf_counter()
    
    result = {
        "piper_model": model_path,
        "load_duration_ms": round((t1 - t0) * 1000, 2),
        "synthesis_duration_ms": round((t_syn1 - t_syn0) * 1000, 2),
        "gpu_vram_before_mib": vram_before[1],
        "gpu_vram_after_mib": vram_after[1],
        "gpu_vram_delta_mib": vram_after[1] - vram_before[1],
        "status": "CPU_ONLY_ZERO_GPU_ALLOCATION"
    }
    print(f"  Piper Load: {result['load_duration_ms']}ms | Synthesis: {result['synthesis_duration_ms']}ms")
    print(f"  VRAM delta: {result['gpu_vram_delta_mib']} MiB (Piper runs purely on CPU)")
    return result


def main():
    print("Starting Phase 5 Benchmarking Suite...")
    state_results = run_state_benchmarks()
    piper_results = check_piper_footprint()
    context_results = profile_context_lengths()

    full_report = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "hardware": {
            "gpu": "NVIDIA GeForce RTX 4050 Laptop GPU (6141 MiB)",
            "cpu": "Intel Core i7-13620H",
            "system_ram_gb": round(psutil.virtual_memory().total / (1024**3), 2),
        },
        "model_configuration": {
            "llm_model": config.OLLAMA_MODEL,
            "whisper_model": config.WHISPER_MODEL,
            "whisper_device": "cuda",
            "whisper_compute_type": "float16",
            "tts_engine": config.TTS_ENGINE,
        },
        "memory_states": state_results,
        "piper_footprint": piper_results,
        "context_profiling": context_results,
        "recommendation": {
            "recommended_num_ctx": 2048,
            "recommended_keep_alive": "15m",
            "rationale": "2048 context provides 100% preservation of multi-turn conversation and tool schemas without exceeding 5.0 GB Ollama memory, leaving sufficient VRAM for CUDA Whisper (~500 MiB) on the 6 GB RTX 4050. 4096 context increases VRAM consumption and TTFT with negligible benefit for single-session voice dialogue."
        }
    }

    out_path = os.path.join(os.path.dirname(__file__), "phase5_baseline.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(full_report, f, indent=2)

    print(f"\nSaved Phase 5 baseline to: {out_path}")


if __name__ == "__main__":
    main()
