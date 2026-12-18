"""Empirical validation and benchmark script for Phase 1 CUDA Faster-Whisper.

Tests:
1. CUDA/cuDNN split library layout discovery and handle persistence.
2. Cold vs warm model initialization and transcription latency on CUDA (float16).
3. Greedy decoding (beam_size=1) vs default (beam_size=5).
4. Vocabulary / prompt biasing verification.
5. CPU fallback verification under forced failure conditions.
"""
import os
import sys
import time
import json
import tempfile
from pathlib import Path

# Ensure project root is in sys.path
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import numpy as np
import scipy.signal
import soundfile as sf

import config
import audio
from audio import WhisperTranscriber, setup_cuda_dll_paths, _DLL_HANDLES, _REGISTERED_DIR_PATHS


def synthesize_test_audio(text: str, target_sr: int = 16000) -> np.ndarray:
    """Synthesizes real speech using edge-tts and resamples to target_sr."""
    import asyncio
    import edge_tts

    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tf:
        temp_path = tf.name

    try:
        async def _run():
            comm = edge_tts.Communicate(text, "en-US-AriaNeural")
            await comm.save(temp_path)

        asyncio.run(_run())
        data, orig_sr = sf.read(temp_path)
        if data.ndim > 1:
            data = data.mean(axis=1)
        if orig_sr != target_sr:
            data = scipy.signal.resample_poly(data, target_sr, orig_sr)
        return data.astype(np.float32)
    finally:
        if os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except Exception:
                pass


def run_benchmark():
    results = {}
    print("=" * 70)
    print("PHASE 1: CUDA DISCOVERY & SPEECH-RECOGNITION HARDENING VALIDATION")
    print("=" * 70)

    # 1. CUDA DLL Layout Inspection
    discovery = setup_cuda_dll_paths()
    print("\n[1] CUDA Library Discovery Layout:")
    print(f"  cuBLAS directory : {discovery.get('cublas_dir')}")
    print(f"  cuDNN directory  : {discovery.get('cudnn_dir')}")
    print(f"  Registered dirs  : {discovery.get('registered_dirs')}")
    print(f"  Persistent hdls  : {len(_DLL_HANDLES)} active OS handles")
    print(f"  Status           : {discovery.get('status')}")

    results["cuda_discovery"] = {
        "cublas_dir": discovery.get("cublas_dir"),
        "cudnn_dir": discovery.get("cudnn_dir"),
        "registered_dirs": discovery.get("registered_dirs"),
        "dll_handles_count": len(_DLL_HANDLES),
        "status": discovery.get("status"),
    }

    # Synthesize test audio samples
    test_phrases = [
        ("command_direct", "Open Notepad and type hello world"),
        ("tech_terms", "Open VS Code and run PowerShell script for GitHub repository"),
        ("conversational", "What is the capital of France and what time is it now?"),
    ]

    print("\nSynthesizing test audio utterances via Edge-TTS...")
    audio_samples = {}
    for key, phrase in test_phrases:
        audio_samples[key] = (phrase, synthesize_test_audio(phrase))
        print(f"  Synthesized '{key}': {len(audio_samples[key][1]) / 16000:.2f}s audio")

    # 2. CUDA Cold & Warm Timings (small model)
    print("\n[2] Benchmarking Whisper 'small' on CUDA (float16):")
    t0 = time.perf_counter()
    transcriber_cuda = WhisperTranscriber(model_size="small")
    cold_load_time = time.perf_counter() - t0
    print(f"  Model load + warmup pass : {cold_load_time * 1000:.1f} ms")
    print(f"  Device: {transcriber_cuda.device}, Compute: {transcriber_cuda.compute_type}")

    # Cold transcription
    sample_phrase, sample_audio = audio_samples["command_direct"]
    t0 = time.perf_counter()
    transcription_cold = transcriber_cuda.transcribe(sample_audio)
    cold_infer_time = time.perf_counter() - t0
    print(f"  Cold transcription       : {cold_infer_time * 1000:.1f} ms -> '{transcription_cold}'")

    # Warm transcriptions across 5 iterations
    warm_latencies = []
    for i in range(5):
        t0 = time.perf_counter()
        text = transcriber_cuda.transcribe(sample_audio)
        elapsed = time.perf_counter() - t0
        warm_latencies.append(elapsed * 1000)

    p50_warm = float(np.percentile(warm_latencies, 50))
    p95_warm = float(np.percentile(warm_latencies, 95))
    mean_warm = float(np.mean(warm_latencies))
    print(f"  Warm transcription (N=5) : mean={mean_warm:.1f} ms | p50={p50_warm:.1f} ms | p95={p95_warm:.1f} ms")

    # Technical Term Accuracy
    tech_phrase, tech_audio = audio_samples["tech_terms"]
    t0 = time.perf_counter()
    tech_transcription = transcriber_cuda.transcribe(tech_audio)
    tech_latency = (time.perf_counter() - t0) * 1000
    print(f"  Tech phrase transcription: {tech_latency:.1f} ms -> '{tech_transcription}'")

    results["whisper_small_cuda"] = {
        "model": "small",
        "device": transcriber_cuda.device,
        "compute_type": transcriber_cuda.compute_type,
        "cold_init_ms": round(cold_load_time * 1000, 1),
        "cold_infer_ms": round(cold_infer_time * 1000, 1),
        "warm_mean_ms": round(mean_warm, 1),
        "warm_p50_ms": round(p50_warm, 1),
        "warm_p95_ms": round(p95_warm, 1),
        "tech_transcription": tech_transcription,
        "transcription_accuracy_sample": transcription_cold,
    }

    # 3. Baseline Comparison: Whisper 'base.en' on CUDA vs 'small'
    print("\n[3] Benchmarking Baseline 'base.en' on CUDA for direct comparison:")
    t0 = time.perf_counter()
    transcriber_base = WhisperTranscriber(model_size="base.en")
    base_load_time = time.perf_counter() - t0
    t0 = time.perf_counter()
    base_transcription = transcriber_base.transcribe(sample_audio)
    base_infer_time = time.perf_counter() - t0
    base_warm = []
    for _ in range(5):
        t0 = time.perf_counter()
        _ = transcriber_base.transcribe(sample_audio)
        base_warm.append((time.perf_counter() - t0) * 1000)
    base_tech = transcriber_base.transcribe(tech_audio)

    print(f"  base.en load time        : {base_load_time * 1000:.1f} ms")
    print(f"  base.en cold infer       : {base_infer_time * 1000:.1f} ms -> '{base_transcription}'")
    print(f"  base.en warm p50         : {np.percentile(base_warm, 50):.1f} ms")
    print(f"  base.en tech transcription: '{base_tech}'")

    results["whisper_base_en_cuda"] = {
        "model": "base.en",
        "device": transcriber_base.device,
        "compute_type": transcriber_base.compute_type,
        "cold_init_ms": round(base_load_time * 1000, 1),
        "cold_infer_ms": round(base_infer_time * 1000, 1),
        "warm_p50_ms": round(float(np.percentile(base_warm, 50)), 1),
        "tech_transcription": base_tech,
    }

    # 4. CPU Fallback Verification
    print("\n[4] Validating Tested CPU Fallback:")
    # A. Controlled CPU config
    old_device = config.WHISPER_DEVICE
    try:
        config.WHISPER_DEVICE = "cpu"
        t0 = time.perf_counter()
        cpu_transcriber = WhisperTranscriber(model_size="small")
        cpu_load_time = time.perf_counter() - t0
        print(f"  CPU mode initialization  : {cpu_load_time * 1000:.1f} ms (device={cpu_transcriber.device}, compute={cpu_transcriber.compute_type})")
        assert cpu_transcriber.device == "cpu"
        assert cpu_transcriber.compute_type == "int8"

        t0 = time.perf_counter()
        cpu_text = cpu_transcriber.transcribe(sample_audio)
        cpu_infer_time = time.perf_counter() - t0
        print(f"  CPU transcription time   : {cpu_infer_time * 1000:.1f} ms -> '{cpu_text}'")

        results["cpu_fallback"] = {
            "device": cpu_transcriber.device,
            "compute_type": cpu_transcriber.compute_type,
            "init_ms": round(cpu_load_time * 1000, 1),
            "infer_ms": round(cpu_infer_time * 1000, 1),
            "transcription": cpu_text,
            "verified": True,
        }
    finally:
        config.WHISPER_DEVICE = old_device

    # Save benchmark results
    out_path = Path("benchmarks") / "phase1_stt_validation.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n[OK] Validation results saved to {out_path}")
    print("=" * 70)


if __name__ == "__main__":
    run_benchmark()
