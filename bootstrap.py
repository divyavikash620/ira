"""Ollama Server Lifecycle and Model Bootstrapper for Ira Voice Assistant.

Ensures the local Ollama server is running, pulls required LLM/vision models automatically,
and unloads models to release GPU VRAM when the assistant session is toggled off.
"""
import os
import sys
import time
import shutil
import logging
import urllib.request
import urllib.error
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional
import config

logger = logging.getLogger("VoiceAssistantBootstrap")


def get_ollama_executable() -> str:
    """Locates the Ollama executable on Windows using multiple fallback strategies.

    Checks:
    1. PATH via shutil.which("ollama")
    2. %LOCALAPPDATA%\\Programs\\Ollama\\ollama.exe
    3. %ProgramFiles%\\Ollama\\ollama.exe
    4. ~/AppData/Local/Programs/Ollama/ollama.exe
    """
    candidates = [
        shutil.which("ollama"),
        os.path.expandvars(r"%LOCALAPPDATA%\Programs\Ollama\ollama.exe"),
        os.path.expandvars(r"%ProgramFiles%\Ollama\ollama.exe"),
        str(Path.home() / "AppData" / "Local" / "Programs" / "Ollama" / "ollama.exe"),
    ]
    for candidate in candidates:
        if candidate and os.path.isfile(candidate):
            return candidate

    which_ollama = shutil.which("ollama")
    if which_ollama:
        return which_ollama

    return "ollama"


def is_ollama_installed() -> bool:
    """Returns True if the Ollama executable exists on PATH or standard install locations."""
    exe = get_ollama_executable()
    if os.path.isabs(exe) and os.path.isfile(exe):
        return True
    return shutil.which(exe) is not None


def is_model_installed(target_model: str, installed_models: List[str]) -> bool:
    """Normalizes and matches model names, treating 'model' and 'model:latest'

    equivalently, and matching prefix tags so already-downloaded models are recognized.
    """
    target_clean = target_model.strip().lower()
    target_base = target_clean.split(":")[0]
    target_tag = target_clean.split(":")[1] if ":" in target_clean else "latest"
    canonical_target = f"{target_base}:{target_tag}"

    for inst in installed_models:
        inst_clean = str(inst).strip().lower()
        inst_base = inst_clean.split(":")[0]
        inst_tag = inst_clean.split(":")[1] if ":" in inst_clean else "latest"
        canonical_inst = f"{inst_base}:{inst_tag}"

        # 1. Exact match or canonical (:latest) equivalence
        if target_clean == inst_clean or canonical_target == canonical_inst:
            return True

        # 2. Base model matching when either didn't specify a tag or tag is latest
        if target_base == inst_base:
            if target_tag == "latest" or inst_tag == "latest" or target_tag == inst_tag:
                return True
            if ":" not in target_clean:
                return True

        # 3. Prefix match (e.g. "qwen2.5" matching "qwen2.5:7b")
        if inst_clean.startswith(target_clean + ":") or inst_base == target_clean:
            return True

    return False


class OllamaBootstrapper:
    """Manages the Ollama background daemon, automatic model pulling, and VRAM unloading."""

    def __init__(self, host: Optional[str] = None):
        self.host = (host or getattr(config, "OLLAMA_HOST", "http://127.0.0.1:11434")).rstrip("/")
        self.server_process: Optional[subprocess.Popen] = None
        self._last_reachable_time: float = 0.0
        self._cache_ttl_sec: float = 60.0

    def is_server_reachable(self, timeout: float = 1.5, force_refresh: bool = False) -> bool:
        """Checks if the Ollama server HTTP endpoint is responding, with a 60s cached TTL."""
        now = time.time()
        if not force_refresh and (now - self._last_reachable_time) < self._cache_ttl_sec:
            return True

        check_urls = [
            f"{self.host}/api/tags",
            f"{self.host}/api/version",
            self.host,
        ]
        for url in check_urls:
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "Ira-Bootstrapper/1.0"})
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    if resp.status in (200, 204):
                        self._last_reachable_time = now
                        return True
            except (urllib.error.URLError, TimeoutError, OSError):
                continue
            except Exception as e:
                logger.debug(f"Server check error on {url}: {e}")
                continue
        return False

    def ensure_server_running(self, hud: Any = None, timeout: float = 25.0) -> bool:
        """Verifies Ollama server is running; starts 'ollama serve' in background if unreachable.

        Args:
            hud: Optional StatusHUD instance to display startup feedback.
            timeout: Maximum seconds to wait for Ollama to become responsive (defaults to 25.0s).

        Returns:
            True if server is running and ready, False if startup timed out or failed.
        """
        if self.is_server_reachable():
            logger.info(f"Ollama server is active and reachable at {self.host}.")
            return True

        logger.info(f"Ollama server unreachable at {self.host}. Launching 'ollama serve' silently...")
        if hud:
            try:
                hud.thinking("⚙️ Starting Ollama server...")
            except Exception as e:
                logger.debug(f"HUD update error: {e}")

        ollama_exe = get_ollama_executable()
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        env = os.environ.copy()
        env.setdefault("OLLAMA_FLASH_ATTENTION", "1")
        env.setdefault("OLLAMA_NUM_PARALLEL", "1")
        env.setdefault("OLLAMA_MAX_LOADED_MODELS", "2")
        try:
            self.server_process = subprocess.Popen(
                [ollama_exe, "serve"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=creationflags,
                env=env,
            )
            logger.info(f"Spawned '{ollama_exe} serve' background process.")
        except Exception as e:
            logger.error(f"Failed to execute '{ollama_exe} serve': {e}")
            return False

        # Poll http://127.0.0.1:11434/api/tags for up to 25 seconds until it responds with HTTP 200
        poll_url = f"{self.host}/api/tags"
        start_time = time.time()
        while time.time() - start_time < timeout:
            if self.is_server_reachable(timeout=1.0):
                logger.info(f"Ollama server started and ready after {time.time() - start_time:.2f}s.")
                return True
            try:
                req = urllib.request.Request(poll_url, headers={"User-Agent": "Ira-Bootstrapper/1.0"})
                with urllib.request.urlopen(req, timeout=1.5) as resp:
                    if resp.status == 200:
                        logger.info(f"Ollama server started and responding 200 on /api/tags after {time.time() - start_time:.2f}s.")
                        return True
            except Exception:
                pass
            time.sleep(0.5)

        logger.error(f"Ollama server startup timed out after {timeout} seconds polling {poll_url}.")
        return False

    def get_installed_models(self) -> List[str]:
        """Retrieves list of models currently present in local Ollama storage."""
        installed: List[str] = []
        try:
            import ollama
            client = ollama.Client(host=self.host)
            resp = client.list()
            models_list = getattr(resp, "models", None) or (resp.get("models", []) if isinstance(resp, dict) else [])
            for item in models_list:
                name = getattr(item, "model", None) or getattr(item, "name", None)
                if not name and isinstance(item, dict):
                    name = item.get("model") or item.get("name")
                if not name and isinstance(item, str):
                    name = item
                if name:
                    installed.append(str(name).strip())
        except Exception as e:
            logger.warning(f"Could not retrieve installed models via ollama.list(): {e}")

        return installed

    def ensure_models_pulled(self, models: Optional[List[str]] = None, hud: Any = None) -> Dict[str, bool]:
        """Verifies requested models are available; pulls any missing models from Ollama registry.

        Args:
            models: List of model tags to check (defaults to [config.OLLAMA_MODEL]).
            hud: Optional StatusHUD instance to display pull progress.

        Returns:
            Dict mapping each model name to boolean success status.
        """
        target_models = models or [getattr(config, "OLLAMA_MODEL", "qwen2.5:7b")]
        installed = self.get_installed_models()

        results: Dict[str, bool] = {}

        for model in target_models:
            if is_model_installed(model, installed):
                logger.info(f"Model '{model}' is already installed.")
                results[model] = True
                continue

            logger.info(f"Model '{model}' is missing. Initiating automatic pull...")
            if hud:
                try:
                    hud.thinking(f"📥 Pulling {model}...")
                except Exception as e:
                    logger.debug(f"HUD update error: {e}")

            try:
                import ollama
                client = ollama.Client(host=self.host)
                pull_stream = client.pull(model, stream=True)
                for chunk in pull_stream:
                    status = getattr(chunk, "status", None) or (chunk.get("status") if isinstance(chunk, dict) else "")
                    if status:
                        logger.debug(f"Pulling {model}: {status}")

                logger.info(f"Successfully pulled model '{model}'.")
                results[model] = True
            except Exception as e:
                logger.error(f"Failed to pull model '{model}': {e}")
                results[model] = False

        return results

    def unload_models(
        self,
        models: Optional[List[str]] = None,
        keep_alive: Optional[Any] = None,
    ) -> None:
        """Manages model memory residency in Ollama.

        Args:
            models: List of model names. Defaults to configured OLLAMA_MODEL and VISION_MODEL.
            keep_alive: Retention window (0 for immediate eviction, '15m' for warm retention).
                        Defaults to 0 (immediate unload).
        """
        target_keep_alive = 0 if keep_alive is None else keep_alive
        target_models = models or [
            getattr(config, "OLLAMA_MODEL", "qwen2.5:7b"),
            getattr(config, "VISION_MODEL", "moondream"),
        ]

        action_desc = "Unloading" if target_keep_alive == 0 else f"Retaining (keep_alive={target_keep_alive})"
        logger.info(f"{action_desc} models in VRAM: {target_models}...")
        for model in target_models:
            if not model:
                continue
            try:
                import ollama
                client = ollama.Client(host=self.host)
                client.generate(model=model, prompt="", keep_alive=target_keep_alive)
                logger.info(f"Successfully updated '{model}' retention (keep_alive={target_keep_alive}).")
            except Exception as e_sdk:
                err_lower = str(e_sdk).lower()
                if "failed to connect" in err_lower or "10061" in err_lower or "connection refused" in err_lower:
                    logger.debug(f"Ollama unreachable while updating '{model}' retention; skipping remaining models.")
                    break
                # Direct HTTP POST fallback to /api/generate
                try:
                    import json
                    req_data = json.dumps({"model": model, "prompt": "", "keep_alive": target_keep_alive}).encode("utf-8")
                    req = urllib.request.Request(
                        f"{self.host}/api/generate",
                        data=req_data,
                        headers={"Content-Type": "application/json"},
                    )
                    with urllib.request.urlopen(req, timeout=2.0) as resp:
                        pass
                    logger.info(f"Successfully updated '{model}' retention via HTTP POST (keep_alive={target_keep_alive}).")
                except Exception as e_http:
                    logger.debug(f"Could not update retention for '{model}': SDK error ({e_sdk}), HTTP error ({e_http})")

    def warmup_model(self, model: Optional[str] = None) -> bool:
        """Pre-loads the configured Ollama model into VRAM so first query has ~60ms TTFT."""
        target = model or getattr(config, "OLLAMA_MODEL", "qwen2.5:3b")
        keep_alive = getattr(config, "OLLAMA_KEEP_ALIVE", "15m")
        num_ctx = getattr(config, "OLLAMA_NUM_CTX", 2048)
        try:
            import ollama
            client = ollama.Client(host=self.host)
            client.chat(
                model=target,
                messages=[{"role": "user", "content": "ok"}],
                options={"num_ctx": num_ctx, "num_predict": 1},
                keep_alive=keep_alive,
                stream=False,
            )
            logger.info(f"Pre-warmed Ollama model '{target}' in GPU VRAM (ctx={num_ctx}, keep_alive={keep_alive}).")
            return True
        except Exception as e:
            logger.debug(f"Warmup skipped for '{target}': {e}")
            return False
