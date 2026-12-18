"""Configuration settings for the local push-to-talk Windows voice assistant.
"""
import logging
import os
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger("VoiceAssistantConfig")

# Hotkey configuration
HOTKEY = os.environ.get("HOTKEY", "alt+s")
CANCEL_HOTKEY = os.environ.get("CANCEL_HOTKEY", "alt+esc")

# Provider & Model configurations
LLM_PROVIDER = os.environ.get("LLM_PROVIDER", "ollama")  # Options: "ollama", "openai", "gemini", "auto"
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-2.5-flash")
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
OPENAI_BASE_URL = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1")
OPENAI_MODEL = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:3b")
OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434")
OLLAMA_NUM_CTX = int(os.environ.get("OLLAMA_NUM_CTX", "2048"))
OLLAMA_KEEP_ALIVE = os.environ.get("OLLAMA_KEEP_ALIVE", "15m")
VISION_MODEL = os.environ.get("VISION_MODEL", "moondream")  # Configurable to llama3.2-vision, llava, etc.
VISION_TIMEOUT_SEC = float(os.environ.get("VISION_TIMEOUT_SEC", "25.0"))
STREAMING_TTS = True

# Agent execution, routing, and safety configurations (IRA 2.0 Phase 1)
# Agent execution, routing, and safety configurations (IRA 2.0 Phase 1 & 1.5)
FAST_INTENT_ROUTING_ENABLED = os.environ.get("FAST_INTENT_ROUTING_ENABLED", "true").lower() == "true"
DIAGNOSE_ROUTING = os.environ.get("DIAGNOSE_ROUTING", "false").lower() == "true"
ALLOW_ARBITRARY_SHELL = os.environ.get("ALLOW_ARBITRARY_SHELL", "false").lower() == "true"
REQUIRE_HIGH_RISK_CONFIRMATION = os.environ.get("REQUIRE_HIGH_RISK_CONFIRMATION", "true").lower() == "true"
MAX_TOOL_TURNS = int(os.environ.get("MAX_TOOL_TURNS", "6"))
ACTION_TIMEOUT_SEC = float(os.environ.get("ACTION_TIMEOUT_SEC", "15.0"))
TASK_BUDGET_SEC = float(os.environ.get("TASK_BUDGET_SEC", "45.0"))
APP_VERIFY_TIMEOUT_SEC = float(os.environ.get("APP_VERIFY_TIMEOUT_SEC", "5.0"))
ENABLE_UIA_PERCEPTION = os.environ.get("ENABLE_UIA_PERCEPTION", "true").lower() == "true"
BROWSER_HEADLESS = os.environ.get("BROWSER_HEADLESS", "false").lower() == "true"
BROWSER_CDP_URL = os.environ.get("BROWSER_CDP_URL", "")
AUTO_REPLAN_LIMIT = int(os.environ.get("AUTO_REPLAN_LIMIT", "3"))

# Persistent storage path
MEMORY_DB_PATH = os.environ.get("MEMORY_DB_PATH", str(Path(__file__).parent / "ira_memory.db"))

# Jarvis Wake-Word & Automation configuration
WAKE_WORD_ENABLED = os.environ.get("WAKE_WORD_ENABLED", "false").lower() == "true"
WAKE_WORDS = ("hey ira", "ira", "okay ira", "ok ira", "hey jarvis", "jarvis")
WAKE_WORD_LISTEN_SEC = float(os.environ.get("WAKE_WORD_LISTEN_SEC", "2.2"))
FAST_COMMAND_FALLBACK = os.environ.get("FAST_COMMAND_FALLBACK", "true").lower() == "true"
REMINDER_POLL_INTERVAL_SEC = float(os.environ.get("REMINDER_POLL_INTERVAL_SEC", "1.0"))

# Logging paths
LOG_DIR = Path(__file__).parent / "logs"
LOG_FILE = LOG_DIR / "ira.log"

# Whisper speech-to-text configuration
WHISPER_MODEL = os.environ.get("WHISPER_MODEL", "small")
WHISPER_DEVICE = os.environ.get("WHISPER_DEVICE", "auto")  # Will attempt CUDA first, fallback to CPU
WHISPER_COMPUTE_TYPE = os.environ.get("WHISPER_COMPUTE_TYPE", "int8_float16")  # Faster & lower VRAM on RTX 4050
WHISPER_BEAM_SIZE = int(os.environ.get("WHISPER_BEAM_SIZE", "1"))
WHISPER_LANGUAGE = os.environ.get("WHISPER_LANGUAGE", "en").strip().lower()
WHISPER_LANGUAGE = None if WHISPER_LANGUAGE in ("", "auto", "none") else WHISPER_LANGUAGE
WHISPER_MIN_AUDIO_SEC = float(os.environ.get("WHISPER_MIN_AUDIO_SEC", "0.25"))
WHISPER_MIN_AVG_LOGPROB = float(os.environ.get("WHISPER_MIN_AVG_LOGPROB", "-1.65"))
WHISPER_NO_SPEECH_PROB_MAX = float(os.environ.get("WHISPER_NO_SPEECH_PROB_MAX", "0.75"))
WHISPER_INITIAL_PROMPT = os.environ.get(
    "WHISPER_INITIAL_PROMPT",
    (
        "Ira, Windows, Chrome, Notepad, Downloads, Desktop, FileHandling, Explorer, "
        "VS Code, PowerShell, Terminal, maximize, minimize, focus, previous window, "
        "profile, guest mode, remember, preference, summary."
    ),
)

# Audio recording configuration
SAMPLE_RATE = 16000
CHANNELS = 1
MAX_RECORD_SECONDS = float(os.environ.get("MAX_RECORD_SECONDS", "30.0"))
SILENCE_THRESHOLD = float(os.environ.get("SILENCE_THRESHOLD", "350.0"))
PTT_HOLD_THRESHOLD_SEC = float(os.environ.get("PTT_HOLD_THRESHOLD_SEC", "0.25"))
PTT_POLL_INTERVAL_SEC = float(os.environ.get("PTT_POLL_INTERVAL_SEC", "0.010"))
TAP_SILENCE_DURATION_SEC = float(os.environ.get("TAP_SILENCE_DURATION_SEC", "0.8"))
TAP_MAX_WAIT_SPEECH_SEC = float(os.environ.get("TAP_MAX_WAIT_SPEECH_SEC", "4.0"))

# Text-to-speech configuration
TTS_ENGINE = os.environ.get("TTS_ENGINE", "edge")  # Options: "tiered", "edge", "piper", "pyttsx3"
EDGE_TTS_VOICE = os.environ.get("EDGE_TTS_VOICE", "en-US-AriaNeural")
PIPER_MODEL_PATH = os.environ.get(
    "PIPER_MODEL_PATH",
    str(Path(__file__).parent / "models" / "piper" / "en_US-lessac-medium.onnx"),
)
PIPER_USE_CUDA = os.environ.get("PIPER_USE_CUDA", "false").lower() == "true"
TTS_AUTO_FALLBACK_PIPER = os.environ.get("TTS_AUTO_FALLBACK_PIPER", "false").lower() == "true"
TTS_RATE = int(os.environ.get("TTS_RATE", "185"))
TTS_VOLUME = float(os.environ.get("TTS_VOLUME", "1.0"))

# Base user directory for file search
USER_HOME = Path.home()
DEFAULT_SEARCH_DIRS = [
    USER_HOME / "Desktop",
    USER_HOME / "Documents",
    USER_HOME / "Downloads",
]


def resolve_runtime_profile(
    *,
    live_cli: bool = False,
    provider_override: Optional[str] = None,
    tts_override: Optional[str] = None,
    ollama_installed_fn: Optional[Any] = None,
    ollama_reachable_fn: Optional[Any] = None,
) -> Dict[str, Any]:
    """Computes and applies explicit runtime configuration overrides cleanly.

    Preserves static module defaults for deterministic unit tests while ensuring
    live CLI runs record every runtime adaptation transparently (preventing silent config drift).
    """
    changes: Dict[str, Any] = {}

    if provider_override:
        LLM_PROVIDER_OLD = globals()["LLM_PROVIDER"]
        globals()["LLM_PROVIDER"] = provider_override
        changes["LLM_PROVIDER"] = {"from": LLM_PROVIDER_OLD, "to": provider_override, "reason": "cli_arg"}

    if tts_override:
        TTS_ENGINE_OLD = globals()["TTS_ENGINE"]
        globals()["TTS_ENGINE"] = tts_override
        changes["TTS_ENGINE"] = {"from": TTS_ENGINE_OLD, "to": tts_override, "reason": "cli_arg"}

    if live_cli:
        if not tts_override and not os.environ.get("TTS_ENGINE") and os.path.exists(globals()["PIPER_MODEL_PATH"]):
            old_tts = globals()["TTS_ENGINE"]
            if old_tts != "tiered":
                globals()["TTS_ENGINE"] = "tiered"
                globals()["TTS_AUTO_FALLBACK_PIPER"] = True
                changes["TTS_ENGINE"] = {"from": old_tts, "to": "tiered", "reason": "piper_model_present"}

        if not os.environ.get("OLLAMA_NUM_CTX") and "3b" in str(globals().get("OLLAMA_MODEL", "")).lower():
            old_ctx = globals()["OLLAMA_NUM_CTX"]
            if old_ctx != 4096:
                globals()["OLLAMA_NUM_CTX"] = 4096
                changes["OLLAMA_NUM_CTX"] = {"from": old_ctx, "to": 4096, "reason": "3b_27plus_tool_schemas"}

        if not provider_override and not os.environ.get("LLM_PROVIDER") and globals()["LLM_PROVIDER"] == "ollama":
            reachable = ollama_reachable_fn() if callable(ollama_reachable_fn) else True
            installed = ollama_installed_fn() if callable(ollama_installed_fn) else True
            if not reachable and not installed:
                has_cloud = bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("OPENAI_API_KEY"))
                if has_cloud:
                    globals()["LLM_PROVIDER"] = "auto"
                    changes["LLM_PROVIDER"] = {"from": "ollama", "to": "auto", "reason": "ollama_absent_cloud_key_set"}

    snapshot = {
        "LLM_PROVIDER": globals()["LLM_PROVIDER"],
        "OLLAMA_MODEL": globals()["OLLAMA_MODEL"],
        "OLLAMA_NUM_CTX": globals()["OLLAMA_NUM_CTX"],
        "TTS_ENGINE": globals()["TTS_ENGINE"],
        "TTS_AUTO_FALLBACK_PIPER": globals()["TTS_AUTO_FALLBACK_PIPER"],
        "FAST_INTENT_ROUTING_ENABLED": globals()["FAST_INTENT_ROUTING_ENABLED"],
        "ALLOW_ARBITRARY_SHELL": globals()["ALLOW_ARBITRARY_SHELL"],
        "REQUIRE_HIGH_RISK_CONFIRMATION": globals()["REQUIRE_HIGH_RISK_CONFIRMATION"],
        "changes": changes,
    }
    if changes:
        logger.info(f"[CONFIG] Runtime profile resolved with explicit overrides: {changes}")
    return snapshot
