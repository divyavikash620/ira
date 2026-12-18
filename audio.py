"""Audio recording, Faster-Whisper transcription, and non-blocking TTS engine.
"""
import os
import sys
import site
import time
import queue
import logging
import tempfile
import asyncio
import threading
import io
import re
from pathlib import Path
from typing import Any, Optional, Tuple, Callable, List, Dict
import numpy as np
import config

try:
    import sounddevice as sd
except (ImportError, OSError) as exc:
    # Allow text mode and offline synthesis without a native PortAudio runtime.
    sd = None
    _audio_import_error = str(exc)


def require_portaudio() -> None:
    if sd is None:
        raise RuntimeError(f"Voice mode requires sounddevice and PortAudio ({_audio_import_error}). Use --text instead.")


logger = logging.getLogger("VoiceAssistantAudio")

# Retain persistent handles to prevent Windows from unregistering DLL directories upon GC
_DLL_HANDLES: List[Any] = []
_REGISTERED_DIR_PATHS: set = set()


def setup_cuda_dll_paths() -> Dict[str, Any]:
    """Discovers and injects CUDA cuBLAS and cuDNN DLL paths dynamically.

    Supports libraries located in separate compatible directories (e.g. cuBLAS
    in torch/lib and cuDNN in ctranslate2 or separate CUDA directories).
    Retains persistent handles in _DLL_HANDLES to prevent Windows DLL directory
    unregistration upon garbage collection.
    """
    if sys.platform != "win32":
        return {"status": "skipped_non_windows"}

    search_dirs: List[Path] = []

    # 1. Virtualenv and base Python site-packages
    for prefix in [sys.prefix, getattr(sys, "base_prefix", sys.prefix)]:
        p = Path(prefix)
        if (p / "Lib" / "site-packages").is_dir():
            search_dirs.append(p / "Lib" / "site-packages")
        if (p / "lib" / "site-packages").is_dir():
            search_dirs.append(p / "lib" / "site-packages")

    # 2. Python site-packages list
    try:
        for sp in site.getsitepackages():
            sp_path = Path(sp)
            if sp_path.is_dir() and sp_path not in search_dirs:
                search_dirs.append(sp_path)
        if hasattr(site, "getusersitepackages"):
            usp = Path(site.getusersitepackages())
            if usp.is_dir() and usp not in search_dirs:
                search_dirs.append(usp)
    except Exception as e_site:
        logger.debug(f"Site packages query note: {e_site}")

    # 3. Environment paths (CUDA_PATH, etc.)
    cuda_path = os.environ.get("CUDA_PATH")
    if cuda_path:
        cp = Path(cuda_path)
        if (cp / "bin").is_dir():
            search_dirs.append(cp / "bin")
        if cp.is_dir() and cp not in search_dirs:
            search_dirs.append(cp)

    cublas_dir: Optional[Path] = None
    cudnn_dir: Optional[Path] = None
    extra_cuda_dirs: List[Path] = []

    # Search for cuBLAS (cublas64_12.dll or cublas64_11.dll)
    for d in search_dirs:
        candidates = [d, d / "torch" / "lib", d / "ctranslate2", d / "nvidia" / "cublas" / "bin", d / "bin"]
        for cand in candidates:
            if cand.is_dir() and ((cand / "cublas64_12.dll").exists() or (cand / "cublas64_11.dll").exists()):
                cublas_dir = cand
                break
        if cublas_dir:
            break

    if not cublas_dir:
        for d in search_dirs:
            if d.is_dir():
                for p in d.rglob("cublas64_*.dll"):
                    cublas_dir = p.parent
                    break
            if cublas_dir:
                break

    # Search for cuDNN (cudnn64_9.dll or cudnn64_8.dll)
    for d in search_dirs:
        candidates = [d, d / "ctranslate2", d / "torch" / "lib", d / "nvidia" / "cudnn" / "bin", d / "bin"]
        for cand in candidates:
            if cand.is_dir() and ((cand / "cudnn64_9.dll").exists() or (cand / "cudnn64_8.dll").exists()):
                cudnn_dir = cand
                break
        if cudnn_dir:
            break

    if not cudnn_dir:
        for d in search_dirs:
            if d.is_dir():
                for p in d.rglob("cudnn64_*.dll"):
                    cudnn_dir = p.parent
                    break
            if cudnn_dir:
                break

    # Also search for cuDNN companion / sub-component libraries (e.g. cudnn_ops, cudnn_cnn)
    for d in search_dirs:
        cand = d / "torch" / "lib"
        if cand.is_dir() and (cand / "cudnn_ops64_9.dll").exists() and cand != cudnn_dir and cand != cublas_dir:
            extra_cuda_dirs.append(cand)

    # Collect all unique discovered directories to register
    all_dirs: List[Path] = []
    for candidate_dir in [cublas_dir, cudnn_dir, *extra_cuda_dirs]:
        if candidate_dir and candidate_dir not in all_dirs:
            all_dirs.append(candidate_dir)

    for directory in all_dirs:
        dir_str = str(directory)
        if dir_str not in _REGISTERED_DIR_PATHS:
            try:
                handle = os.add_dll_directory(dir_str)
                _DLL_HANDLES.append(handle)
                _REGISTERED_DIR_PATHS.add(dir_str)
                logger.info(f"Registered DLL directory: {dir_str}")
            except (AttributeError, OSError) as e_dll:
                logger.debug(f"os.add_dll_directory({dir_str}) note: {e_dll}")

        if dir_str not in os.environ.get("PATH", ""):
            os.environ["PATH"] = dir_str + os.pathsep + os.environ.get("PATH", "")

    return {
        "cublas_dir": str(cublas_dir) if cublas_dir else None,
        "cudnn_dir": str(cudnn_dir) if cudnn_dir else None,
        "registered_dirs": [str(p) for p in all_dirs],
        "status": "configured" if (cublas_dir and cudnn_dir) else "partial",
    }


# Initialize dynamic CUDA runtime discovery
setup_cuda_dll_paths()


class StreamingSentenceParser:
    """Incremental, boundary-aware streaming sentence parser.

    Buffers incoming text tokens, filters internal thinking (<think>...</think>),
    and splits on genuine sentence terminators (. ! ?) while preserving abbreviations,
    decimal numbers, version identifiers, and technical filenames.
    """

    ABBREVIATIONS = {
        "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "vs", "etc", "eg", "e.g",
        "ie", "i.e", "fig", "al", "inc", "ltd", "co", "corp", "no", "vol",
        "dept", "approx", "est", "min", "sec", "am", "a.m", "pm", "p.m"
    }

    def __init__(self):
        self._raw_buffer: str = ""
        self._clean_buffer: str = ""
        self._in_think: bool = False
        self._thinking_text: str = ""
        self._all_user_text: str = ""

    def reset(self) -> None:
        """Resets the parser state."""
        self._raw_buffer = ""
        self._clean_buffer = ""
        self._in_think = False
        self._thinking_text = ""
        self._all_user_text = ""

    def feed(self, chunk: str) -> List[str]:
        """Feeds a token chunk into the parser and returns newly completed sentences."""
        if not chunk:
            return []

        self._raw_buffer += chunk
        self._process_thinking()

        sentences: List[str] = []
        while True:
            sentence, remaining = self._extract_next_sentence(self._clean_buffer, is_final=False)
            if sentence is not None:
                cleaned = sentence.strip()
                if cleaned:
                    sentences.append(cleaned)
                    self._all_user_text += (" " if self._all_user_text else "") + cleaned
                self._clean_buffer = remaining
            else:
                break

        return sentences

    def flush(self) -> List[str]:
        """Flushes any remaining text in the buffer as the final sentence."""
        self._process_thinking()
        sentences: List[str] = []
        sentence, remaining = self._extract_next_sentence(self._clean_buffer, is_final=True)
        if sentence is not None:
            cleaned = sentence.strip()
            if cleaned:
                sentences.append(cleaned)
                self._all_user_text += (" " if self._all_user_text else "") + cleaned
        self._clean_buffer = ""
        self._raw_buffer = ""
        return sentences

    def get_thinking(self) -> str:
        """Returns all collected internal thinking text."""
        return self._thinking_text.strip()

    def get_full_user_text(self) -> str:
        """Returns all emitted user-facing text combined."""
        return self._all_user_text.strip()

    def _process_thinking(self) -> None:
        """Extracts and strips <think>...</think> tags incrementally from _raw_buffer."""
        while self._raw_buffer:
            if not self._in_think:
                think_start = self._raw_buffer.find("<think>")
                if think_start != -1:
                    # User text before <think>
                    self._clean_buffer += self._raw_buffer[:think_start]
                    self._raw_buffer = self._raw_buffer[think_start + len("<think>"):]
                    self._in_think = True
                else:
                    # Check if buffer ends with a partial opening tag, e.g. "<th", "<think"
                    partial_match = False
                    for i in range(1, len("<think>")):
                        if self._raw_buffer.endswith("<think>"[:i]):
                            self._clean_buffer += self._raw_buffer[:-i]
                            self._raw_buffer = self._raw_buffer[-i:]
                            partial_match = True
                            break
                    if partial_match:
                        break
                    self._clean_buffer += self._raw_buffer
                    self._raw_buffer = ""
            else:
                think_end = self._raw_buffer.find("</think>")
                if think_end != -1:
                    # Thinking content inside
                    self._thinking_text += self._raw_buffer[:think_end]
                    self._raw_buffer = self._raw_buffer[think_end + len("</think>"):]
                    self._in_think = False
                else:
                    # Partial closing tag check, e.g. "</th"
                    partial_match = False
                    for i in range(1, len("</think>")):
                        if self._raw_buffer.endswith("</think>"[:i]):
                            self._thinking_text += self._raw_buffer[:-i]
                            self._raw_buffer = self._raw_buffer[-i:]
                            partial_match = True
                            break
                    if partial_match:
                        break
                    self._thinking_text += self._raw_buffer
                    self._raw_buffer = ""

    @classmethod
    def clean_thinking(cls, text: str) -> str:
        """Removes all <think>...</think> content and tags from text."""
        if not text:
            return ""
        parser = cls()
        parser.feed(text)
        parser.flush()
        return parser.get_full_user_text()

    def _extract_next_sentence(self, text: str, is_final: bool = False) -> Tuple[Optional[str], str]:
        """Finds the first valid sentence boundary in text."""
        if not text:
            return None, ""

        i = 0
        n = len(text)
        while i < n:
            # Handle double newline paragraph boundaries
            if text[i:i+2] == "\n\n":
                sentence = text[:i].strip()
                remaining = text[i+2:].lstrip()
                if sentence:
                    return sentence, remaining
                text = remaining
                n = len(text)
                i = 0
                continue

            char = text[i]
            if char in ".!?":
                # Consume consecutive punctuation like '...', '?!', '!!'
                j = i
                while j < n and text[j] in ".!?":
                    j += 1
                punct_str = text[i:j]

                # Check if decimal number: e.g. "3.14" or "0.01"
                if punct_str == "." and i > 0 and j < n:
                    if text[i - 1].isdigit() and text[j].isdigit():
                        i = j
                        continue

                # Check if code/filename/extension: e.g. "config.py" or "model.transcribe"
                if punct_str == "." and i > 0 and j < n:
                    if text[i - 1].isalnum() and (text[j].isalnum() or text[j] == "_") and not text[j].isspace():
                        i = j
                        continue

                # Check abbreviation: extract preceding word
                preceding = text[:i].split()
                if preceding:
                    last_word = preceding[-1].lower().strip("()[]\"'").rstrip(".")
                    if last_word in self.ABBREVIATIONS or (len(last_word) == 1 and last_word.isalpha()):
                        i = j
                        continue

                # Check quotes/closing brackets following punctuation: e.g. 'He said, "No!"'
                k = j
                while k < n and text[k] in "\"'`)]}":
                    k += 1

                # If followed by whitespace or end of text
                if k == n:
                    if is_final:
                        return text[:k], ""
                    else:
                        # Wait for next token to confirm boundary
                        return None, text
                elif text[k].isspace():
                    # Valid sentence boundary found!
                    sentence = text[:k]
                    remaining = text[k:].lstrip()
                    return sentence, remaining

                i = k
            else:
                i += 1

        if is_final and text.strip():
            return text, ""
        return None, text


def split_into_sentences(text: str) -> List[str]:
    """Splits a body of text into natural spoken sentences using StreamingSentenceParser."""
    if not text or not text.strip():
        return []
    parser = StreamingSentenceParser()
    sentences = parser.feed(text) + parser.flush()
    return sentences if sentences else [text.strip()]


class TextToSpeechService:
    """Non-blocking text-to-speech worker supporting:
    - Edge TTS: High-quality hosted neural speech with in-memory streaming MP3 decoding (zero disk I/O).
    - Piper: Local ONNX neural synthesis and offline playback (zero external network requests).
    - pyttsx3: Windows SAPI5 emergency offline fallback.
    - Generation-tracked cancellation & barge-in: immediately halts playback and clears obsolete queues.
    - Streaming sentence-level pipelining: begins playback of sentence 1 immediately while sentence 2 pre-synthesizes in background.
    """

    def __init__(
        self,
        rate: int = config.TTS_RATE,
        volume: float = config.TTS_VOLUME,
        engine_type: Optional[str] = None,
        voice: Optional[str] = None,
    ):
        self.rate = rate
        self.volume = volume
        self.engine_type = (engine_type or getattr(config, "TTS_ENGINE", "edge")).lower()
        self.voice = voice or getattr(config, "EDGE_TTS_VOICE", "en-US-AriaNeural")
        self._speech_generation = 0
        self._queue: queue.Queue[Optional[Tuple[str, Optional[Callable[[], None]], int]]] = queue.Queue(maxsize=32)
        self._is_speaking = threading.Event()
        self._cancel_speech = threading.Event()
        self._stop_event = threading.Event()
        self._fallback_engine = None
        self._piper_voice = None
        self._active_edge_future: Optional[Any] = None
        self._preloaded_audio: Dict[str, Tuple[np.ndarray, int]] = {}
        self._preloaded_files: Dict[str, str] = {}  # Retained for backwards compatibility

        # Persistent asyncio event loop running on a dedicated daemon thread
        self._async_loop = asyncio.new_event_loop()
        self._async_thread = threading.Thread(
            target=self._run_async_loop,
            daemon=True,
            name="TTS-AsyncLoop",
        )
        self._async_thread.start()

        # Dedicated playback worker thread
        self._thread = threading.Thread(target=self._tts_worker, daemon=True, name="TTS-Worker")
        self._thread.start()

    def _run_async_loop(self) -> None:
        """Runs the persistent asyncio loop forever in the background thread."""
        asyncio.set_event_loop(self._async_loop)
        self._async_loop.run_forever()

    @property
    def rate_str(self) -> str:
        """Converts numeric rate (words/min) to Edge TTS relative percentage string (e.g. +0%)."""
        if isinstance(self.rate, str):
            return self.rate if (self.rate.startswith("+") or self.rate.startswith("-")) else f"+{self.rate}"
        pct = int(((self.rate - 185) / 185) * 100)
        return f"{pct:+d}%"

    @property
    def volume_str(self) -> str:
        """Converts numeric volume (0.0 to 1.0) to Edge TTS relative percentage string."""
        if isinstance(self.volume, str):
            return self.volume
        pct = int((self.volume - 1.0) * 100)
        return f"{pct:+d}%"

    def _synthesize_edge_tts_bytes(self, text: str) -> Optional[bytes]:
        """Synthesizes text into raw MP3 bytes in memory using Edge TTS on the persistent async loop."""
        try:
            import edge_tts

            async def _stream_bytes():
                communicate = edge_tts.Communicate(
                    text,
                    self.voice,
                    rate=self.rate_str,
                    volume=self.volume_str,
                )
                chunks = []
                async for chunk in communicate.stream():
                    if chunk.get("type") == "audio":
                        chunks.append(chunk["data"])
                return b"".join(chunks)

            fut = asyncio.run_coroutine_threadsafe(_stream_bytes(), self._async_loop)
            return fut.result(timeout=12.0)
        except Exception as e:
            logger.debug(f"Edge TTS byte synthesis failed: {e}")
            return None

    def _synthesize_edge_tts_to_memory(self, text: str) -> Optional[Tuple[np.ndarray, int]]:
        """Synthesizes text and decodes MP3 to PCM (data, sample_rate) directly in memory without disk files."""
        raw_bytes = self._synthesize_edge_tts_bytes(text)
        if not raw_bytes:
            return None
        try:
            import soundfile as sf
            data, sr = sf.read(io.BytesIO(raw_bytes))
            return data, sr
        except Exception as e:
            logger.debug(f"soundfile in-memory decoding failed: {e}")
            return None

    def _synthesize_edge_tts_to_file(self, text: str) -> Optional[str]:
        """Synthesizes text to a temporary MP3 file on disk (retained for backward compatibility)."""
        temp_audio_path = None
        try:
            raw_bytes = self._synthesize_edge_tts_bytes(text)
            if not raw_bytes:
                return None
            with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tf:
                tf.write(raw_bytes)
                temp_audio_path = tf.name
            return temp_audio_path
        except Exception as e:
            logger.debug(f"edge-tts file synthesis failed: {e}")
            if temp_audio_path and os.path.exists(temp_audio_path):
                try:
                    os.remove(temp_audio_path)
                except Exception:
                    pass
            return None

    def _speak_with_edge_tts(self, text: str) -> bool:
        """Synthesizes text using edge-tts and plays it via sounddevice.

        Supports in-memory streaming MP3 decoding with PyAV directly to sounddevice.OutputStream,
        with zero-tempfile fallback to soundfile in-memory decoding.
        """
        if self._cancel_speech.is_set():
            return False

        current_gen = self._speech_generation
        t_req_start = time.perf_counter()

        # 1. Check in-memory preloaded cache from previous sentence playback
        preloaded = self._preloaded_audio.pop(text, None)
        if preloaded:
            try:
                data, sample_rate = preloaded
                if self._cancel_speech.is_set() or current_gen != self._speech_generation:
                    return False
                self._is_speaking.set()
                print(f"\n[ASSISTANT TTS (edge-tts cached)] >>> {text}", flush=True)
                sd.play(data, sample_rate)
                # Background pre-synthesize next queued sentence while this audio is playing
                self._trigger_background_presynthesis(current_gen)
                sd.wait()
                return True
            except Exception as e_play:
                logger.debug(f"Preloaded playback error: {e_play}")
            finally:
                self._is_speaking.clear()

        # 2. Incremental streaming decoding directly from WebSocket chunks to sounddevice
        started_playback = False
        t_first_audio = None
        t_first_playback = None

        try:
            import edge_tts
            try:
                import av
                has_av = True
            except ImportError:
                has_av = False

            if has_av:
                try:
                    async def _stream_and_play():
                        nonlocal started_playback, t_first_audio, t_first_playback
                        c = edge_tts.Communicate(
                            text,
                            self.voice,
                            rate=self.rate_str,
                            volume=self.volume_str,
                        )
                        codec = av.CodecContext.create("mp3", "r")
                        stream = sd.OutputStream(samplerate=24000, channels=1, dtype="float32")
                        stream.start()

                        try:
                            self._is_speaking.set()
                            print(f"\n[ASSISTANT TTS (edge-tts streaming)] >>> {text}", flush=True)
                            async for chunk in c.stream():
                                if self._cancel_speech.is_set() or current_gen != self._speech_generation:
                                    break
                                if chunk.get("type") == "audio":
                                    if t_first_audio is None:
                                        t_first_audio = time.perf_counter()
                                        logger.info(
                                            f"[TTS EDGE] First audio bytes received in "
                                            f"{(t_first_audio - t_req_start)*1000:.1f}ms"
                                        )

                                    packets = codec.parse(chunk["data"])
                                    for packet in packets:
                                        if self._cancel_speech.is_set() or current_gen != self._speech_generation:
                                            break
                                        frames = codec.decode(packet)
                                        for frame in frames:
                                            if self._cancel_speech.is_set() or current_gen != self._speech_generation:
                                                break
                                            if t_first_playback is None:
                                                t_first_playback = time.perf_counter()
                                                started_playback = True
                                                logger.info(
                                                    f"[TTS EDGE] First decoded audio playback start: "
                                                    f"{(t_first_playback - t_req_start)*1000:.1f}ms"
                                                )
                                                self._trigger_background_presynthesis(current_gen)

                                            arr = frame.to_ndarray().astype(np.float32) / 32768.0
                                            if arr.ndim > 1:
                                                arr = arr.reshape(-1, 1)
                                            stream.write(arr)
                        finally:
                            try:
                                stream.stop()
                                stream.close()
                            except Exception:
                                pass

                    fut = asyncio.run_coroutine_threadsafe(_stream_and_play(), self._async_loop)
                    self._active_edge_future = fut
                    try:
                        fut.result(timeout=15.0)
                    finally:
                        self._active_edge_future = None

                    if self._cancel_speech.is_set() or current_gen != self._speech_generation:
                        return False
                    return True

                except Exception as e_stream:
                    logger.debug(f"PyAV incremental streaming note ({e_stream}); checking in-memory fallback.")
                    if started_playback:
                        # Already started playback; do not repeat on fallback
                        return True

            # 3. Soundfile in-memory decoding fallback (zero temp files)
            audio = self._synthesize_edge_tts_to_memory(text)
            if not audio:
                raise RuntimeError("Edge TTS returned no audio data.")

            if self._cancel_speech.is_set() or current_gen != self._speech_generation:
                return False

            data, sample_rate = audio
            self._is_speaking.set()
            started_playback = True
            print(f"\n[ASSISTANT TTS (edge-tts in-memory)] >>> {text}", flush=True)
            sd.play(data, sample_rate)
            self._trigger_background_presynthesis(current_gen)
            sd.wait()
            return True

        except Exception as e:
            logger.warning(
                f"[TTS EDGE] Edge TTS synthesis/playback failed: {type(e).__name__} - {e}. "
                "Falling back."
            )
            return False
        finally:
            self._is_speaking.clear()

    def warmup_piper(self) -> bool:
        """Pre-loads the local Piper ONNX model into memory for ~45ms first-chunk offline TTS."""
        if self._piper_voice is not None:
            return True
        try:
            import piper.voice
            model_path = getattr(
                config,
                "PIPER_MODEL_PATH",
                str(Path(__file__).parent / "models" / "piper" / "en_US-lessac-medium.onnx")
            )
            if not os.path.exists(model_path):
                return False
            use_cuda = getattr(config, "PIPER_USE_CUDA", False)
            self._piper_voice = piper.voice.PiperVoice.load(model_path, use_cuda=use_cuda)
            logger.info(f"[TTS PIPER] Pre-warmed Piper voice from '{model_path}'.")
            return True
        except Exception as e:
            logger.debug(f"[TTS PIPER] Warmup skipped: {e}")
            return False

    def _speak_with_piper(self, text: str) -> bool:
        """Synthesizes text locally using Piper ONNX neural models and streams seamlessly via sounddevice."""
        if self._cancel_speech.is_set():
            return False

        current_gen = self._speech_generation
        t_start = time.perf_counter()
        started_playback = False

        try:
            if self._piper_voice is None:
                import piper.voice
                model_path = getattr(
                    config,
                    "PIPER_MODEL_PATH",
                    str(Path(__file__).parent / "models" / "piper" / "en_US-lessac-medium.onnx")
                )
                if not os.path.exists(model_path):
                    logger.warning(f"[TTS PIPER] Model not found at '{model_path}'.")
                    return False
                use_cuda = getattr(config, "PIPER_USE_CUDA", False)
                logger.info(f"[TTS PIPER] Loading Piper voice from '{model_path}' (CUDA={use_cuda})...")
                self._piper_voice = piper.voice.PiperVoice.load(model_path, use_cuda=use_cuda)

            self._is_speaking.set()
            print(f"\n[ASSISTANT TTS (piper local neural)] >>> {text}", flush=True)

            chunks = list(self._piper_voice.synthesize(text))
            if not chunks:
                return False

            if self._cancel_speech.is_set() or current_gen != self._speech_generation:
                return False

            t_first_audio = time.perf_counter()
            logger.info(f"[TTS PIPER] Synthesized {len(chunks)} chunk(s) in {(t_first_audio - t_start)*1000:.1f}ms")

            sample_rate = chunks[0].sample_rate
            arrays = [np.asarray(c.audio_float_array, dtype=np.float32).flatten() for c in chunks]
            full_audio = np.concatenate(arrays) if len(arrays) > 1 else arrays[0]

            if len(full_audio) == 0:
                return False

            sd.play(full_audio, sample_rate)
            sd.wait()
            return True

        except Exception as e:
            logger.warning(f"[TTS PIPER] Synthesis/playback error: {e}")
            return False
        finally:
            self._is_speaking.clear()

    def _trigger_background_presynthesis(self, generation: int) -> None:
        """Pre-synthesizes the next queued sentence into memory in the background."""
        if self._queue.empty() or self._cancel_speech.is_set():
            return
        try:
            next_item = self._queue.queue[0]
            if next_item:
                next_text = next_item[0] if isinstance(next_item, tuple) else next_item
                if (
                    next_text
                    and next_text.strip()
                    and next_text not in self._preloaded_audio
                    and not self._cancel_speech.is_set()
                ):
                    def _presynthesize_worker():
                        if generation != self._speech_generation or self._cancel_speech.is_set():
                            return
                        audio = self._synthesize_edge_tts_to_memory(next_text)
                        if audio and generation == self._speech_generation and not self._cancel_speech.is_set():
                            self._preloaded_audio[next_text] = audio
                            logger.debug(f"[TTS PRELOAD] Pre-synthesized '{next_text[:30]}...' into memory.")

                    threading.Thread(
                        target=_presynthesize_worker,
                        daemon=True,
                        name="TTS-PreloadWorker",
                    ).start()
        except Exception as e:
            logger.debug(f"Pre-synthesis trigger exception: {e}")

    def _get_fallback_engine(self) -> Optional[Any]:
        """Lazily initializes the offline pyttsx3 SAPI5 engine on first fallback use."""
        if self._fallback_engine is not None:
            return self._fallback_engine
        try:
            try:
                import pythoncom
                pythoncom.CoInitialize()
            except ImportError:
                pass

            import pyttsx3
            fallback_engine = pyttsx3.init()
            fallback_engine.setProperty("rate", self.rate)
            fallback_engine.setProperty("volume", self.volume)
            self._fallback_engine = fallback_engine
            logger.info("pyttsx3 offline fallback TTS engine initialized.")
            return fallback_engine
        except Exception as e:
            logger.warning(f"Failed to initialize pyttsx3 fallback TTS engine: {e}")
            return None

    def _tts_worker(self) -> None:
        """Dedicated worker thread handling neural TTS with multi-tier fallback:
        Edge TTS (hosted) / Piper (local neural) / pyttsx3 (offline SAPI5).
        """
        while not self._stop_event.is_set():
            try:
                item = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue

            if item is None:  # Sentinel value to exit
                break

            # Handle cancellation: drain stale items
            if self._cancel_speech.is_set():
                if self._queue.empty():
                    self._cancel_speech.clear()
                self._queue.task_done()
                continue

            if isinstance(item, tuple):
                if len(item) == 3:
                    text, on_done, item_gen = item
                else:
                    text, on_done = item[0], item[1]
                    item_gen = self._speech_generation
            else:
                text, on_done, item_gen = item, None, self._speech_generation

            # Check if this item is from an obsolete generation (cancelled barge-in)
            if item_gen != self._speech_generation or self._cancel_speech.is_set():
                if self._queue.empty():
                    self._cancel_speech.clear()
                self._queue.task_done()
                continue

            if text == "__CALLBACK__":
                if on_done and not self._cancel_speech.is_set() and item_gen == self._speech_generation:
                    try:
                        on_done()
                    except Exception as e_done:
                        logger.error(f"TTS queued callback error: {e_done}")
                self._queue.task_done()
                continue

            if not text or not text.strip():
                if on_done:
                    try:
                        on_done()
                    except Exception as e_done:
                        logger.error(f"TTS on_done callback error: {e_done}")
                self._queue.task_done()
                continue

            spoken = False

            # Provider Routing:
            # 1. Tiered mode: Edge TTS -> Piper ONNX local neural -> pyttsx3 SAPI5
            if self.engine_type in ("tiered", "auto"):
                try:
                    spoken = self._speak_with_edge_tts(text)
                except Exception as e_edge:
                    logger.warning(f"Unexpected error in edge-tts dispatch: {e_edge}")
                    spoken = False
                if not spoken and not self._cancel_speech.is_set():
                    try:
                        spoken = self._speak_with_piper(text)
                    except Exception as e_pip:
                        logger.warning(f"Unexpected error in piper fallback: {e_pip}")
                        spoken = False

            # 2. Edge TTS (falls back directly to pyttsx3 unless Piper fallback is explicitly enabled)
            elif self.engine_type == "edge":
                try:
                    spoken = self._speak_with_edge_tts(text)
                except Exception as e_edge:
                    logger.warning(f"Unexpected error in edge-tts dispatch: {e_edge}")
                    spoken = False
                if not spoken and not self._cancel_speech.is_set() and getattr(config, "TTS_AUTO_FALLBACK_PIPER", False):
                    try:
                        spoken = self._speak_with_piper(text)
                    except Exception as e_pip:
                        logger.warning(f"Unexpected error in piper fallback: {e_pip}")
                        spoken = False

            # 3. Piper TTS
            elif self.engine_type == "piper":
                try:
                    spoken = self._speak_with_piper(text)
                except Exception as e_pip:
                    logger.warning(f"Unexpected error in piper dispatch: {e_pip}")
                    spoken = False

            # 4. pyttsx3 Offline SAPI5 Fallback
            if not spoken and not self._cancel_speech.is_set():
                fallback_engine = self._get_fallback_engine()
                if fallback_engine is not None:
                    try:
                        self._is_speaking.set()
                        print(f"\n[ASSISTANT TTS (pyttsx3)] >>> {text}", flush=True)
                        fallback_engine.say(text)
                        fallback_engine.runAndWait()
                        spoken = True
                    except Exception as e_pyttsx:
                        logger.error(f"pyttsx3 playback error: {e_pyttsx}")
                    finally:
                        self._is_speaking.clear()
                else:
                    print(f"[ASSISTANT (Muted)]: {text}")

            # Trigger on_done callback
            if on_done and not self._cancel_speech.is_set() and item_gen == self._speech_generation:
                try:
                    on_done()
                except Exception as e_cb:
                    logger.error(f"TTS on_done callback error: {e_cb}")

            self._queue.task_done()

        # Cleanup COM if initialized on this thread
        if self._fallback_engine is not None:
            try:
                import pythoncom
                pythoncom.CoUninitialize()
            except Exception:
                pass

    def speak(
        self,
        text: str,
        wait: bool = False,
        on_done: Optional[Callable[[], None]] = None,
        streaming: Optional[bool] = None,
    ) -> None:
        """Enqueue text for speech output. Non-blocking by default.

        Supports streaming sentence-level pipelining to start playback on sentence 1 immediately.
        """
        if not text or not text.strip():
            if on_done:
                try:
                    on_done()
                except Exception:
                    pass
            return

        is_streaming = streaming if streaming is not None else getattr(config, "STREAMING_TTS", True)
        # Recover cleanly from any prior emergency cancellation before enqueuing fresh speech
        self._cancel_speech.clear()
        current_gen = self._speech_generation

        if is_streaming:
            sentences = split_into_sentences(text)
            if len(sentences) > 1:
                for i, sentence in enumerate(sentences):
                    cb = on_done if (i == len(sentences) - 1) else None
                    self._queue.put((sentence, cb, current_gen))
                if wait:
                    self._queue.join()
                return

        self._queue.put((text.strip(), on_done, current_gen))
        if wait:
            self._queue.join()

    def enqueue_callback(self, on_done: Optional[Callable[[], None]]) -> None:
        """Queues a completion callback behind currently queued speech without speaking whitespace."""
        if on_done is None:
            return
        self._queue.put(("__CALLBACK__", on_done, self._speech_generation))

    @property
    def is_speaking(self) -> bool:
        return self._is_speaking.is_set()

    def wait_until_done(self, timeout: Optional[float] = None) -> bool:
        """Waits until all queued and currently playing TTS items finish (or timeout elapses)."""
        if self._stop_event.is_set():
            return True
        if timeout is None:
            self._queue.join()
            return True
        done_evt = threading.Event()

        def _joiner() -> None:
            self._queue.join()
            done_evt.set()

        threading.Thread(target=_joiner, daemon=True, name="TTS-WaitJoin").start()
        return done_evt.wait(timeout=timeout)

    def stop_speaking(self) -> None:
        """Immediately halts active audio output, clears pending speech queue, and resets speech flags."""
        self._speech_generation += 1
        self._cancel_speech.set()
        fut = self._active_edge_future
        if fut is not None:
            try:
                fut.cancel()
                if hasattr(self, "_async_loop") and self._async_loop.is_running():
                    self._async_loop.call_soon_threadsafe(fut.cancel)
                else:
                    fut.cancel()
            except Exception:
                pass
        try:
            sd.stop()
        except Exception:
            pass
        if self._fallback_engine is not None:
            try:
                self._fallback_engine.stop()
            except Exception:
                pass

        self._preloaded_audio.clear()
        self._preloaded_files.clear()

        while not self._queue.empty():
            try:
                self._queue.get_nowait()
                self._queue.task_done()
            except Exception:
                break
        self._is_speaking.clear()

    def stop(self) -> None:
        """Stop worker thread, halt active audio output, and wait for clean exit."""
        self._stop_event.set()
        self.stop_speaking()
        self._queue.put(None)
        if hasattr(self, "_async_loop") and self._async_loop.is_running():
            try:
                self._async_loop.call_soon_threadsafe(self._async_loop.stop)
            except Exception:
                pass
        if self._thread.is_alive():
            self._thread.join(timeout=1.0)
        if hasattr(self, "_async_thread") and self._async_thread.is_alive():
            self._async_thread.join(timeout=1.0)


class WhisperTranscriber:
    """Faster-Whisper speech-to-text with automatic CUDA int8/float16 fallback to CPU."""
    """Faster-Whisper speech-to-text with CUDA int8/float16, domain vocabulary prompts, and noise filtering."""

    def __init__(self, model_size: str = config.WHISPER_MODEL):
        self.model_size = model_size
        self.model = None
        self.device = "cpu"
        self.compute_type = "int8"
        self._dynamic_vocab: List[str] = []
        self._last_transcription_meta: Dict[str, Any] = {}
        self._load_model()

    def set_dynamic_vocab(self, terms: List[str]) -> None:
        """Sets personalized app, Chrome profile, and folder vocabulary hints for Whisper."""
        cleaned: List[str] = []
        seen = set()
        for t in (terms or []):
            tok = " ".join(str(t).split()).strip()
            if tok and len(tok) <= 40 and tok.lower() not in seen:
                seen.add(tok.lower())
                cleaned.append(tok)
        self._dynamic_vocab = cleaned[:30]

    def _build_initial_prompt(self) -> Optional[str]:
        base = str(getattr(config, "WHISPER_INITIAL_PROMPT", "") or "").strip()
        if not self._dynamic_vocab:
            return base or None
        extras = [t for t in self._dynamic_vocab if t.lower() not in base.lower()]
        if not extras:
            return base or None
        joined = f"{base} Custom names: {', '.join(extras)}.".strip()
        return joined[:650]

    def _warmup_forward_pass(self) -> None:
        """Executes a 0.1s dummy forward pass on zeros to initialize CUDA kernels and verify execution."""
        if self.model is None or self.device != "cuda":
            return
        dummy = np.zeros(1600, dtype=np.float32)  # 0.1s at 16000Hz
        # Fully consume the segment iterator to execute GPU computation
        raw_lang = getattr(config, "WHISPER_LANGUAGE", "en")
        lang = None if not raw_lang or str(raw_lang).strip().lower() in ("auto", "none") else str(raw_lang).strip()
        segments, _ = self.model.transcribe(
            dummy,
            beam_size=1,
            language=lang,
        )
        _ = list(segments)

    def _instantiate_whisper_model(self, WhisperModel: Any, device: str, compute_type: str) -> Any:
        """Loads WhisperModel preferring local cache first to avoid slow HuggingFace network checks."""
        try:
            return WhisperModel(
                self.model_size,
                device=device,
                compute_type=compute_type,
                local_files_only=True,
            )
        except Exception as e_local:
            msg = str(e_local).lower()
            is_missing_local = (
                isinstance(e_local, FileNotFoundError)
                or "local_files_only" in msg
                or "unable to locate" in msg
                or "cannot find" in msg
                or "snapshot" in msg
                or "offline" in msg
            )
            if is_missing_local:
                logger.info(f"Local Whisper cache miss for '{self.model_size}'; downloading...")
                return WhisperModel(
                    self.model_size,
                    device=device,
                    compute_type=compute_type,
                    local_files_only=False,
                )
            raise

    def _load_model(self) -> None:
        """Attempts CUDA first (honoring WHISPER_COMPUTE_TYPE) with active warmup, falling back to CPU."""
        from faster_whisper import WhisperModel

        preferred_ct = getattr(config, "WHISPER_COMPUTE_TYPE", "int8_float16")
        if preferred_ct == "float16":
            cuda_candidates = ["float16", "int8_float16"]
        else:
            cuda_candidates = ["int8_float16", "float16"]

        # Try CUDA first if requested or auto
        if getattr(config, "WHISPER_DEVICE", "auto") in ("auto", "cuda"):
            try:
                ct1 = cuda_candidates[0]
                logger.info(f"Attempting to load Faster-Whisper ({self.model_size}) on CUDA with {ct1}...")
                self.model = self._instantiate_whisper_model(WhisperModel, "cuda", ct1)
                self.device = "cuda"
                self.compute_type = ct1
                self._warmup_forward_pass()
                logger.info(f"Successfully loaded and warmed Faster-Whisper on CUDA ({ct1}).")
                return
            except Exception as e_cuda_1:
                ct2 = cuda_candidates[1]
                logger.warning(f"CUDA {ct1} failed: {e_cuda_1}. Trying CUDA {ct2}...")
                try:
                    self.model = self._instantiate_whisper_model(WhisperModel, "cuda", ct2)
                    self.device = "cuda"
                    self.compute_type = ct2
                    self._warmup_forward_pass()
                    logger.info(f"Successfully loaded and warmed Faster-Whisper on CUDA ({ct2}).")
                    return
                except Exception as e_cuda_2:
                    logger.warning(f"CUDA {ct2} failed: {e_cuda_2}. Falling back to CPU...")
                    self.model = None

        # Fallback to CPU with int8 quantization
        try:
            logger.info(f"Loading Faster-Whisper ({self.model_size}) on CPU with int8...")
            self.model = self._instantiate_whisper_model(WhisperModel, "cpu", "int8")
            self.device = "cpu"
            self.compute_type = "int8"
            logger.info("Successfully loaded Faster-Whisper on CPU (int8).")
        except Exception as e_cpu:
            logger.error(f"Failed to load Faster-Whisper on CPU: {e_cpu}")
            raise RuntimeError(f"Could not initialize Faster-Whisper: {e_cpu}")

    def transcribe_detailed(self, audio_data: np.ndarray, sample_rate: int = config.SAMPLE_RATE) -> Dict[str, Any]:
        """Transcribes audio and returns raw text along with language/confidence/noise telemetry."""
        empty_meta: Dict[str, Any] = {
            "raw_text": "",
            "language": None,
            "language_prob": 0.0,
            "avg_logprob": None,
            "no_speech_prob": None,
            "rejected_noise": False,
            "reject_reason": None,
        }
        if self.model is None or audio_data is None or len(audio_data) == 0:
            self._last_transcription_meta = empty_meta
            return empty_meta

        # Check minimum duration cleanly against real short noise bursts
        duration_sec = float(len(audio_data)) / max(int(sample_rate or 16000), 1)
        min_dur = float(getattr(config, "WHISPER_MIN_AUDIO_SEC", 0.25))
        if duration_sec < min_dur:
            meta_short = {**empty_meta, "duration_sec": round(duration_sec, 3), "rejected_noise": True, "reject_reason": f"short_audio({duration_sec:.2f}s)"}
            self._last_transcription_meta = meta_short
            return meta_short

        try:
            beam_size = getattr(config, "WHISPER_BEAM_SIZE", 1)
            raw_lang = getattr(config, "WHISPER_LANGUAGE", "en")
            language = None if not raw_lang or str(raw_lang).strip().lower() in ("auto", "none") else str(raw_lang).strip()
            initial_prompt = self._build_initial_prompt()

            transcribe_kwargs: Dict[str, Any] = {
                "beam_size": beam_size,
                "vad_filter": True,
                "vad_parameters": dict(min_silence_duration_ms=260),
                "condition_on_previous_text": False,
                "no_speech_threshold": 0.58,
            }
            if language:
                transcribe_kwargs["language"] = language
            if initial_prompt:
                transcribe_kwargs["initial_prompt"] = initial_prompt

            # faster-whisper accepts float32 numpy array directly
            segments, info = self.model.transcribe(audio_data, **transcribe_kwargs)
            seg_list = list(segments)
            text_parts = [str(getattr(s, "text", "") or "").strip() for s in seg_list]
            full_text = " ".join(filter(None, text_parts)).strip()

            lang_str = getattr(info, "language", language or "unknown")
            lang_prob = float(getattr(info, "language_probability", 0.0) or 0.0) if isinstance(getattr(info, "language_probability", None), (int, float)) else 0.0

            logprobs = [
                float(getattr(s, "avg_logprob"))
                for s in seg_list
                if isinstance(getattr(s, "avg_logprob", None), (int, float))
            ]
            no_speech_probs = [
                float(getattr(s, "no_speech_prob"))
                for s in seg_list
                if isinstance(getattr(s, "no_speech_prob", None), (int, float))
            ]
            avg_lp = (sum(logprobs) / len(logprobs)) if logprobs else None
            avg_ns = (sum(no_speech_probs) / len(no_speech_probs)) if no_speech_probs else None

            rejected_noise = False
            reject_reason = None
            min_lp = float(getattr(config, "WHISPER_MIN_AVG_LOGPROB", -1.65))
            max_ns = float(getattr(config, "WHISPER_NO_SPEECH_PROB_MAX", 0.75))
            if full_text:
                # Filter non-word punctuation bursts or extreme low-confidence noise hallucinations
                alpha_chars = sum(1 for ch in full_text if ch.isalnum())
                if alpha_chars == 0:
                    rejected_noise = True
                    reject_reason = "no_alphanumeric_tokens"
                elif avg_ns is not None and avg_lp is not None and avg_ns > max_ns and avg_lp < -1.1:
                    rejected_noise = True
                    reject_reason = f"high_no_speech_prob({avg_ns:.2f})_low_logprob({avg_lp:.2f})"
                elif avg_lp is not None and avg_lp < min_lp and len(full_text) <= 14:
                    rejected_noise = True
                    reject_reason = f"low_confidence_short_utterance({avg_lp:.2f})"

            meta = {
                "raw_text": "" if rejected_noise else full_text,
                "unfiltered_text": full_text,
                "language": lang_str,
                "language_prob": round(lang_prob, 3),
                "avg_logprob": round(avg_lp, 3) if avg_lp is not None else None,
                "no_speech_prob": round(avg_ns, 3) if avg_ns is not None else None,
                "duration_sec": round(duration_sec, 3),
                "rejected_noise": rejected_noise,
                "reject_reason": reject_reason,
            }
            self._last_transcription_meta = meta
            if rejected_noise:
                logger.info(
                    f"[STT NOISE REJECTED] reason={reject_reason}, raw='{full_text}' "
                    f"(lang={lang_str}, lp={avg_lp}, ns={avg_ns})"
                )
            else:
                logger.info(
                    f"Transcribed ({lang_str}, prob={lang_prob:.2f}, lp={meta['avg_logprob']}): '{full_text}'"
                )
            return meta
        except Exception as e:
            logger.error(f"Whisper transcription error: {e}")
            self._last_transcription_meta = empty_meta
            return empty_meta

    def transcribe(self, audio_data: np.ndarray, sample_rate: int = config.SAMPLE_RATE) -> str:
        """Transcribe float32 1D numpy audio array to clean string."""
        return self.transcribe_detailed(audio_data, sample_rate=sample_rate).get("raw_text", "")


def play_feedback_beep(start: bool = True, block: bool = True) -> None:
    """Plays an audio feedback tone using winsound for silent/background mode.

    start=True: Higher beep (1000 Hz, 120ms) indicating recording started.
    start=False: Lower tone (600 Hz, 120ms) indicating recording stopped.
    block=True: Runs synchronously (default for deterministic unit testing).
    block=False: Runs asynchronously in a daemon thread so it never blocks audio capture.
    """
    def _do_beep():
        try:
            import winsound
            freq = 1000 if start else 600
            winsound.Beep(freq, 120)
        except Exception as e:
            logger.debug(f"Audio beep feedback unavailable: {e}")

    if block:
        _do_beep()
    else:
        threading.Thread(target=_do_beep, daemon=True, name="FeedbackBeep").start()


def play_toggle_beep(start: bool = True, block: bool = True) -> None:
    """Plays startup ascending beep (800Hz -> 1200Hz) or shutdown descending beep (900Hz -> 500Hz).

    block=True: Runs synchronously (default for deterministic unit testing).
    block=False: Runs asynchronously in a daemon thread.
    """
    def _do_beep():
        try:
            import winsound
            if start:
                winsound.Beep(800, 100)
                winsound.Beep(1200, 120)
            else:
                winsound.Beep(900, 100)
                winsound.Beep(500, 140)
        except Exception as e:
            logger.debug(f"Toggle beep audio feedback unavailable: {e}")

    if block:
        _do_beep()
    else:
        threading.Thread(target=_do_beep, daemon=True, name="ToggleBeep").start()


def play_alert_chime(block: bool = False) -> None:
    """Plays a pleasant dual-tone reminder/alarm chime in a daemon thread."""
    def _do_chime():
        try:
            import winsound
            winsound.Beep(880, 90)
            winsound.Beep(1320, 140)
        except Exception as e:
            logger.debug(f"Alert chime unavailable: {e}")

    if block:
        _do_chime()
    else:
        threading.Thread(target=_do_chime, daemon=True, name="AlertChime").start()


class AudioRecorder:
    """Thread-safe audio recording supporting responsive push-to-talk (hold)
    and robust tap-to-record with speech-onset detection and pre-roll preservation.
    """

    def __init__(self, sample_rate: int = config.SAMPLE_RATE, channels: int = config.CHANNELS):
        self.sample_rate = sample_rate
        self.channels = channels
        self._audio_chunks: list[np.ndarray] = []
        self._lock = threading.Lock()
        self._capture_lock = threading.Lock()
        self._is_recording = False
        self._latest_chunk_energy: float = 0.0
        self._last_release_latency_ms: Optional[float] = None
        self._last_capture_halt_latency_ms: Optional[float] = None

    def _audio_callback(self, indata: np.ndarray, frames: int, time_info: Any, status: "sd.CallbackFlags") -> None:
        """Callback executed in real-time by sounddevice."""
        if status:
            logger.warning(f"SoundDevice status warning: {status}")
        with self._lock:
            if self._is_recording:
                chunk = indata.copy()
                self._audio_chunks.append(chunk)
                max_val = float(np.max(np.abs(chunk))) if len(chunk) > 0 else 0.0
                self._latest_chunk_energy = max_val * 32767.0

    def record_push_to_talk(
        self,
        check_key_pressed_fn: Callable[[], bool],
        max_hold_sec: Optional[float] = None,
        tap_duration_sec: Optional[float] = None,
        hold_threshold_sec: Optional[float] = None,
        poll_interval_sec: Optional[float] = None,
        cancel_event: Optional[threading.Event] = None,
        speech_threshold: Optional[float] = None,
        tap_silence_duration_sec: Optional[float] = None,
        tap_max_wait_speech_sec: Optional[float] = None,
        pre_roll_sec: float = 0.35,
    ) -> np.ndarray:
        """Records while hotkey is held, or handles tap-to-record with speech onset detection.

        - For held Alt+S: records promptly and terminates <= 30ms upon key release.
        - For tapped Alt+S: waits for speech onset, preserving a pre-roll buffer,
          and stops when trailing silence follows speech.
        - Watchdog timer terminates if key release is dropped.
        - Safe error handling and resource cleanup on hardware disconnects.

        Args:
            check_key_pressed_fn: Callable returning True if hotkey is currently down.
            max_hold_sec: Maximum safety duration before watchdog stops recording.
            tap_duration_sec: Legacy parameter preserved for backward compatibility.
            hold_threshold_sec: Hold duration distinguishing PTT hold vs tap.
            poll_interval_sec: Polling interval for hotkey state checks.
            cancel_event: Optional threading.Event to abort recording immediately.
            speech_threshold: RMS/max energy threshold to detect speech onset.
            tap_silence_duration_sec: Continuous silence duration after speech to end tap recording.
            tap_max_wait_speech_sec: Maximum wait time for speech onset before timing out tap mode.
            pre_roll_sec: Seconds of audio preserved before detected speech onset.

        Returns:
            1D float32 numpy array of recorded audio.
        """
        # Resolve config defaults
        max_hold = max_hold_sec if max_hold_sec is not None else getattr(config, "MAX_RECORD_SECONDS", 30.0)
        hold_threshold = hold_threshold_sec if hold_threshold_sec is not None else getattr(config, "PTT_HOLD_THRESHOLD_SEC", 0.25)
        poll_interval = poll_interval_sec if poll_interval_sec is not None else getattr(config, "PTT_POLL_INTERVAL_SEC", 0.010)
        vad_threshold = speech_threshold if speech_threshold is not None else getattr(config, "SILENCE_THRESHOLD", 350.0)
        tap_silence_dur = tap_silence_duration_sec if tap_silence_duration_sec is not None else getattr(config, "TAP_SILENCE_DURATION_SEC", 0.8)
        tap_max_wait = tap_max_wait_speech_sec if tap_max_wait_speech_sec is not None else getattr(config, "TAP_MAX_WAIT_SPEECH_SEC", 4.0)

        # Check early cancellation
        if cancel_event is not None and cancel_event.is_set():
            logger.info("[AUDIO] record_push_to_talk cancelled before start.")
            return np.array([], dtype=np.float32)

        # Prevent concurrent duplicate recorder instances
        if not self._capture_lock.acquire(blocking=False):
            logger.warning("[AUDIO] Capture already in progress; rejecting duplicate recorder instance.")
            return np.array([], dtype=np.float32)

        # Audible tone notifying user recording is starting
        play_feedback_beep(start=True, block=False)

        with self._lock:
            self._audio_chunks = []
            self._is_recording = True
            self._latest_chunk_energy = 0.0

        logger.info("[AUDIO] Starting audio recording stream (PTT mode)...")
        start_time = time.perf_counter()
        was_held_past_threshold = False
        is_tap_mode = False
        speech_detected = False
        speech_onset_time: Optional[float] = None
        silence_accumulated = 0.0
        release_detected_time: Optional[float] = None
        self._last_release_latency_ms = None

        try:
            with sd.InputStream(
                samplerate=self.sample_rate,
                channels=self.channels,
                dtype="float32",
                callback=self._audio_callback,
            ):
                while True:
                    # 1. Cancellation check
                    if cancel_event is not None and cancel_event.is_set():
                        logger.info("[AUDIO] Push-to-talk cancelled mid-stream.")
                        break

                    now = time.perf_counter()
                    elapsed = now - start_time

                    # 2. Watchdog timeout
                    if elapsed >= max_hold:
                        logger.warning(f"[AUDIO] Watchdog timeout reached ({max_hold:.1f}s). Stopping capture.")
                        break

                    # 3. Key state check
                    key_down = check_key_pressed_fn()

                    if key_down and elapsed >= hold_threshold:
                        was_held_past_threshold = True

                    # Branch A: Held mode - key was held and is now released
                    if was_held_past_threshold and not key_down:
                        release_detected_time = time.perf_counter()
                        with self._lock:
                            self._is_recording = False
                        halt_time = time.perf_counter()
                        self._last_capture_halt_latency_ms = (halt_time - release_detected_time) * 1000.0
                        logger.info(f"[AUDIO] Push-to-talk key released after {elapsed:.2f}s. Halting capture immediately.")
                        break

                    # Branch B: Tap mode - key released before hold threshold
                    if not was_held_past_threshold and not key_down:
                        if not is_tap_mode:
                            is_tap_mode = True
                            logger.info(f"[AUDIO] Short tap detected ({elapsed:.2f}s). Switching to tap-to-record VAD.")

                        # Tap mode logic:
                        with self._lock:
                            current_energy = self._latest_chunk_energy

                        if not speech_detected:
                            if current_energy >= vad_threshold:
                                speech_detected = True
                                speech_onset_time = time.perf_counter()
                                silence_accumulated = 0.0
                                logger.info(f"[AUDIO] Tap mode: Speech onset detected at {elapsed:.2f}s (energy={current_energy:.1f}).")
                            elif elapsed >= tap_max_wait:
                                logger.info(f"[AUDIO] Tap mode: No speech onset detected within {tap_max_wait:.1f}s. Ending capture.")
                                break
                        else:
                            # Speech already detected, track trailing silence
                            if current_energy < vad_threshold:
                                silence_accumulated += poll_interval
                                if silence_accumulated >= tap_silence_dur:
                                    logger.info(f"[AUDIO] Tap mode: End of speech ({silence_accumulated:.2f}s trailing silence).")
                                    break
                            else:
                                silence_accumulated = 0.0

                    time.sleep(poll_interval)

        except Exception as e_stream:
            logger.error(f"[AUDIO] Audio input stream error: {e_stream}")
        finally:
            with self._lock:
                self._is_recording = False
            # Record release-to-stop latency if this was a key release
            if release_detected_time is not None:
                stop_time = time.perf_counter()
                self._last_release_latency_ms = (stop_time - release_detected_time) * 1000.0
                logger.info(f"[AUDIO] Key-release-to-capture-stop latency: {self._last_release_latency_ms:.2f} ms")

            self._capture_lock.release()
            play_feedback_beep(start=False, block=False)

        # Assemble captured audio
        with self._lock:
            if not self._audio_chunks:
                logger.warning("[AUDIO] No audio chunks captured.")
                return np.array([], dtype=np.float32)

            audio = np.concatenate(self._audio_chunks, axis=0)
            if audio.ndim > 1:
                audio = audio.flatten()

            # For tap mode where speech onset had leading silence:
            # prune excess leading silence while preserving pre_roll_sec
            if is_tap_mode and speech_detected and speech_onset_time is not None:
                onset_offset_sec = max(0.0, speech_onset_time - start_time)
                keep_start_sec = max(0.0, onset_offset_sec - pre_roll_sec)
                start_frame = int(keep_start_sec * self.sample_rate)
                if start_frame > 0 and start_frame < len(audio):
                    audio = audio[start_frame:]

            logger.info(f"[AUDIO] Captured {len(audio) / self.sample_rate:.2f}s of audio ({len(audio)} samples).")
            return audio

    def record_until_silence(
        self,
        cancel_event: Optional[threading.Event] = None,
        max_duration: float = 10.0,
        silence_threshold: float = 350.0,
        silence_duration: float = 1.2,
    ) -> Optional[np.ndarray]:
        """Records in small chunks (0.1s), stopping when silence follows speech, or on cancel_event.

        Args:
            cancel_event: Optional threading.Event to abort recording immediately.
            max_duration: Maximum duration in seconds (defaults to 10.0).
            silence_threshold: RMS/max energy threshold to distinguish speech from silence.
            silence_duration: Continuous silence duration in seconds to treat as end of speech.

        Returns:
            1D float32 numpy array of speech, or None if cancelled before speech.
        """
        if cancel_event is not None and cancel_event.is_set():
            return None

        if not self._capture_lock.acquire(blocking=False):
            logger.warning("[AUDIO] Capture already in progress; rejecting duplicate recorder instance.")
            return None

        chunks: list[np.ndarray] = []
        speech_detected = False
        silence_accumulated = 0.0
        start_time = time.time()
        chunk_duration = 0.1
        chunk_frames = max(int(self.sample_rate * chunk_duration), 1)
        use_int16_scale = silence_threshold >= 1.0

        logger.info("[AUDIO] Listening for speech (VAD mode)...")
        try:
            with sd.InputStream(
                samplerate=self.sample_rate,
                channels=self.channels,
                dtype="float32",
            ) as stream:
                while True:
                    if cancel_event is not None and cancel_event.is_set():
                        logger.info("[AUDIO] record_until_silence cancelled.")
                        return None

                    chunk, overflowed = stream.read(chunk_frames)
                    if overflowed:
                        logger.warning("SoundDevice input stream overflowed.")

                    chunks.append(chunk.copy())

                    # Calculate amplitude/energy
                    max_val = float(np.max(np.abs(chunk))) if len(chunk) > 0 else 0.0
                    energy = (max_val * 32767.0) if use_int16_scale else max_val

                    if energy >= silence_threshold:
                        speech_detected = True
                        silence_accumulated = 0.0
                    elif speech_detected:
                        silence_accumulated += chunk_duration
                        if silence_accumulated >= silence_duration:
                            logger.info(
                                f"[AUDIO] Silence threshold reached ({silence_accumulated:.2f}s). End of speech."
                            )
                            break

                    elapsed = time.time() - start_time
                    if elapsed >= max_duration:
                        logger.info(f"[AUDIO] Max duration reached ({max_duration:.1f}s).")
                        break

        except Exception as e:
            logger.warning(f"[AUDIO] Error in record_until_silence stream: {e}")
            if not chunks:
                return None
        finally:
            self._capture_lock.release()

        if cancel_event is not None and cancel_event.is_set():
            return None

        if not chunks or not speech_detected:
            return np.array([], dtype=np.float32)

        audio = np.concatenate(chunks, axis=0)
        if audio.ndim > 1:
            audio = audio.flatten()
        logger.info(f"[AUDIO] Captured {len(audio) / self.sample_rate:.2f}s of speech.")
        return audio

    def record_wake_phrase(
        self,
        cancel_event: Optional[threading.Event] = None,
        listen_window_sec: float = 2.5,
        max_phrase_sec: float = 6.0,
        speech_threshold: Optional[float] = None,
        silence_duration: float = 0.55,
        pre_roll_sec: float = 0.35,
    ) -> np.ndarray:
        """Passively listens for a speech phrase without feedback beeps (for hands-free wake-word mode).

        Returns captured float32 audio if speech onset occurred, or an empty array on timeout/cancel.
        """
        if cancel_event is not None and cancel_event.is_set():
            return np.array([], dtype=np.float32)

        if not self._capture_lock.acquire(blocking=False):
            return np.array([], dtype=np.float32)

        vad_threshold = speech_threshold if speech_threshold is not None else getattr(config, "SILENCE_THRESHOLD", 350.0)
        chunk_duration = 0.08
        chunk_frames = max(int(self.sample_rate * chunk_duration), 1)
        pre_roll_chunks = max(1, int(pre_roll_sec / chunk_duration))
        ring_buffer: list[np.ndarray] = []
        speech_chunks: list[np.ndarray] = []
        speech_detected = False
        silence_accumulated = 0.0
        start_time = time.perf_counter()
        onset_time: Optional[float] = None

        try:
            with sd.InputStream(
                samplerate=self.sample_rate,
                channels=self.channels,
                dtype="float32",
            ) as stream:
                while True:
                    if cancel_event is not None and cancel_event.is_set():
                        return np.array([], dtype=np.float32)

                    chunk, _overflowed = stream.read(chunk_frames)
                    chunk_copy = chunk.copy()
                    max_val = float(np.max(np.abs(chunk_copy))) if len(chunk_copy) > 0 else 0.0
                    energy = max_val * 32767.0
                    now = time.perf_counter()

                    if not speech_detected:
                        ring_buffer.append(chunk_copy)
                        if len(ring_buffer) > pre_roll_chunks:
                            ring_buffer.pop(0)

                        if energy >= vad_threshold:
                            speech_detected = True
                            onset_time = now
                            speech_chunks.extend(ring_buffer)
                            silence_accumulated = 0.0
                        elif (now - start_time) >= listen_window_sec:
                            return np.array([], dtype=np.float32)
                    else:
                        speech_chunks.append(chunk_copy)
                        if energy < vad_threshold:
                            silence_accumulated += chunk_duration
                            if silence_accumulated >= silence_duration:
                                break
                        else:
                            silence_accumulated = 0.0

                        if onset_time is not None and (now - onset_time) >= max_phrase_sec:
                            break
        except Exception as e:
            logger.debug(f"[AUDIO] Wake-phrase listener stream note: {e}")
            return np.array([], dtype=np.float32)
        finally:
            self._capture_lock.release()

        if not speech_chunks:
            return np.array([], dtype=np.float32)

        audio = np.concatenate(speech_chunks, axis=0)
        if audio.ndim > 1:
            audio = audio.flatten()
        return audio
