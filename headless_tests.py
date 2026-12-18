"""Opt-in Linux pytest plugin for the existing mocked desktop tests.

Only provides patch targets for missing native interfaces. Unpatched calls
raise immediately. Never load in IRA or for live device verification.
"""
import os
import sys
from types import ModuleType


def unavailable(*args, **kwargs):
    raise RuntimeError("No native desktop device in the headless test environment")


def provide(name, methods):
    module = ModuleType(name)
    for method in methods.split():
        setattr(module, method, unavailable)
    sys.modules[name] = module


def pytest_configure(config):
    if not sys.platform.startswith("linux"):
        raise RuntimeError("Use headless_tests only on Linux")
    if not hasattr(os, "startfile"):
        os.startfile = unavailable
    os.environ["PYSTRAY_BACKEND"] = "dummy"
    provide("winsound", "Beep")
    provide("pygetwindow", "getAllWindows getActiveWindow")
    provide("pyautogui", "write hotkey moveTo mouseDown mouseUp keyDown keyUp")
    try:
        import sounddevice  # noqa: F401
    except (ImportError, OSError):
        provide("sounddevice", "play wait stop InputStream OutputStream query_devices")
