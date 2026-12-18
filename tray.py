"""Windows System Tray Icon Controller for the Ira Voice Assistant.

Provides a non-blocking system tray icon running on a dedicated daemon thread
with programmatic icon rendering and right-click control menus.
"""
import logging
import threading
from typing import Any, Callable, Optional
from PIL import Image, ImageDraw

logger = logging.getLogger("VoiceAssistantTray")


def create_tray_icon_image(size: int = 64) -> Image.Image:
    """Generates a clean programmatic tray icon image.

    Features a dark circular pill with an Ira cyan (#00F5D4) microphone accent.
    """
    image = Image.new("RGBA", (size, size), color=(0, 0, 0, 0))
    draw = ImageDraw.Draw(image)

    # Outer dark circular boundary
    draw.ellipse((2, 2, size - 3, size - 3), fill="#111827", outline="#00F5D4", width=2)

    # Stylized cyan microphone
    mic_width = 12
    mic_height = 20
    left = (size - mic_width) // 2
    top = 16
    right = left + mic_width
    bottom = top + mic_height

    # Microphone capsule
    draw.rounded_rectangle((left, top, right, bottom), radius=5, fill="#00F5D4")

    # Microphone cradle arc
    cradle_padding = 6
    draw.arc(
        (left - cradle_padding, top + 6, right + cradle_padding, bottom + 8),
        start=0,
        end=180,
        fill="#00F5D4",
        width=2,
    )

    # Stand stem and base
    center_x = size // 2
    draw.line((center_x, bottom + 8, center_x, bottom + 16), fill="#00F5D4", width=2)
    draw.line((center_x - 7, bottom + 16, center_x + 7, bottom + 16), fill="#00F5D4", width=2)

    return image


class SystemTrayIcon:
    """Non-blocking Windows System Tray controller for Ira Voice Assistant."""

    def __init__(
        self,
        enabled: bool = True,
        on_trigger_listen: Optional[Callable[[], None]] = None,
        on_show_hud: Optional[Callable[[], None]] = None,
        on_clear_history: Optional[Callable[[], None]] = None,
        on_toggle_wake_word: Optional[Callable[[], bool]] = None,
        on_daily_briefing: Optional[Callable[[], None]] = None,
        on_open_logs: Optional[Callable[[], None]] = None,
        on_cancel_task: Optional[Callable[[], None]] = None,
        on_exit: Optional[Callable[[], None]] = None,
        wake_word_active: bool = False,
    ):
        self.enabled = enabled
        self.available = False
        self.on_trigger_listen = on_trigger_listen
        self.on_show_hud = on_show_hud
        self.on_clear_history = on_clear_history
        self.on_toggle_wake_word = on_toggle_wake_word
        self.on_daily_briefing = on_daily_briefing
        self.on_open_logs = on_open_logs
        self.on_cancel_task = on_cancel_task
        self.on_exit = on_exit
        self.wake_word_active = wake_word_active

        self._icon: Optional[Any] = None
        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()

        if self.enabled:
            self._start()

    def _start(self) -> None:
        """Starts the system tray background daemon thread."""
        self._thread = threading.Thread(target=self._run, daemon=True, name="Ira-Tray-Worker")
        self._thread.start()

    def _create_icon_image(self) -> Image.Image:
        """Generates the tray icon."""
        return create_tray_icon_image(64)

    def _run(self) -> None:
        """Worker thread initializing pystray and managing the Windows notification icon."""
        try:
            import pystray
        except (ImportError, Exception) as e:
            logger.warning(f"pystray is unavailable: {e}")
            self.available = False
            return

        try:
            icon_img = self._create_icon_image()
            menu_items = [
                pystray.MenuItem("Trigger Listen (Alt+S)", self._handle_trigger_listen),
                pystray.MenuItem(
                    "Hands-Free Mode (Hey Ira)",
                    self._handle_toggle_wake_word,
                    checked=lambda _item: self.wake_word_active,
                ),
                pystray.MenuItem("Daily Briefing", self._handle_daily_briefing),
                pystray.MenuItem("Cancel Current Task (Alt+Esc)", self._handle_cancel_task),
                pystray.MenuItem("Show Status HUD", self._handle_show_hud),
                pystray.MenuItem("Open Logs", self._handle_open_logs),
                pystray.MenuItem("Clear Chat History", self._handle_clear_history),
                pystray.Menu.SEPARATOR,
                pystray.MenuItem("Exit Ira", self._handle_exit),
            ]
            menu = pystray.Menu(*menu_items)
            self._icon = pystray.Icon(
                name="ira_assistant",
                icon=icon_img,
                title="Ira - Jarvis Windows Voice Assistant",
                menu=menu,
            )
            self.available = True
            logger.info("SystemTrayIcon initialized successfully.")
            self._icon.run()
        except Exception as e:
            logger.warning(f"Failed to initialize SystemTrayIcon: {e}")
            self.available = False

    def notify(self, title: str, message: str) -> None:
        """Shows a non-blocking Windows tray notification if supported."""
        if self._icon is not None and self.available:
            try:
                self._icon.notify(message, title)
            except Exception as e:
                logger.debug(f"Tray notification note: {e}")

    def _handle_trigger_listen(self, icon: Any = None, item: Any = None) -> None:
        """Handler for 'Trigger Listen (Alt+S)' menu item."""
        logger.info("[TRAY] Action: Trigger Listen")
        if self.on_trigger_listen:
            try:
                self.on_trigger_listen()
            except Exception as e:
                logger.error(f"Error in on_trigger_listen callback: {e}")
        else:
            try:
                import keyboard
                import config
                keyboard.send(config.HOTKEY)
            except Exception as e:
                logger.error(f"Error dispatching hotkey from tray: {e}")

    def _handle_toggle_wake_word(self, icon: Any = None, item: Any = None) -> None:
        """Handler for 'Hands-Free Mode (Hey Ira)' menu item."""
        logger.info("[TRAY] Action: Toggle Hands-Free Mode")
        if self.on_toggle_wake_word:
            try:
                new_state = self.on_toggle_wake_word()
                if isinstance(new_state, bool):
                    self.wake_word_active = new_state
            except Exception as e:
                logger.error(f"Error in on_toggle_wake_word callback: {e}")

    def _handle_daily_briefing(self, icon: Any = None, item: Any = None) -> None:
        """Handler for 'Daily Briefing' menu item."""
        logger.info("[TRAY] Action: Daily Briefing")
        if self.on_daily_briefing:
            try:
                self.on_daily_briefing()
            except Exception as e:
                logger.error(f"Error in on_daily_briefing callback: {e}")

    def _handle_open_logs(self, icon: Any = None, item: Any = None) -> None:
        """Handler for 'Open Logs' menu item."""
        logger.info("[TRAY] Action: Open Logs")
        if self.on_open_logs:
            try:
                self.on_open_logs()
            except Exception as e:
                logger.error(f"Error in on_open_logs callback: {e}")

    def _handle_cancel_task(self, icon: Any = None, item: Any = None) -> None:
        """Handler for 'Cancel Current Task' menu item."""
        logger.info("[TRAY] Action: Cancel Current Task")
        if self.on_cancel_task:
            try:
                self.on_cancel_task()
            except Exception as e:
                logger.error(f"Error in on_cancel_task callback: {e}")

    def _handle_show_hud(self, icon: Any = None, item: Any = None) -> None:
        """Handler for 'Show Status HUD' menu item."""
        logger.info("[TRAY] Action: Show Status HUD")
        if self.on_show_hud:
            try:
                self.on_show_hud()
            except Exception as e:
                logger.error(f"Error in on_show_hud callback: {e}")

    def _handle_clear_history(self, icon: Any = None, item: Any = None) -> None:
        """Handler for 'Clear Chat History' menu item."""
        logger.info("[TRAY] Action: Clear Chat History")
        if self.on_clear_history:
            try:
                self.on_clear_history()
            except Exception as e:
                logger.error(f"Error in on_clear_history callback: {e}")

    def _handle_exit(self, icon: Any = None, item: Any = None) -> None:
        """Handler for 'Exit Ira' menu item."""
        logger.info("[TRAY] Action: Exit Ira")
        try:
            self.stop()
        except Exception:
            pass
        if self.on_exit:
            try:
                self.on_exit()
            except Exception as e:
                logger.error(f"Error in on_exit callback: {e}")
        else:
            import os
            os._exit(0)

    def stop(self) -> None:
        """Stops the tray icon loop cleanly."""
        self._stop_event.set()
        if self._icon is not None:
            try:
                self._icon.stop()
            except Exception:
                pass
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.0)
