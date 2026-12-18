"""Floating Desktop HUD Overlay for the Ira Voice Assistant.

Provides a lightweight, non-blocking, borderless, always-on-top status pill
displaying real-time state (listening, thinking, tool running, speaking, idle)
using Python's built-in Tkinter on a dedicated background thread.
"""
import time
import queue
import logging
import threading
from typing import Optional, Tuple
from typing import Any, List, Optional, Tuple

logger = logging.getLogger("VoiceAssistantHUD")


def _format_preview(text: str, max_chars: int = 34) -> str:
    """Cleans whitespace and truncates string with an ellipsis if it exceeds max_chars."""
    if not text:
        return ""
    cleaned = " ".join(text.split())
    if len(cleaned) > max_chars:
        return cleaned[: max_chars - 3].rstrip() + "..."
    return cleaned


class StatusHUD:
    """Thread-safe floating status HUD overlay for the Ira voice assistant.

    Features:
    - Borderless (overrideredirect)
    - Always-on-top (-topmost)
    - Dark theme: #111827 background, crisp #00F5D4 / #F9FAFB typography
    - Positioned at top-center of primary monitor (420x56)
    - Hidden (withdraw) when idle
    - Automatically displays (deiconify) during listening, thinking, tool execution, speaking
    - Automatically auto-hides 2 seconds after speaking completes (idle state)
    - Thread-safe updates via queue.Queue
    - Fails gracefully in headless/pytest environments if display is unavailable
    """

    BG_COLOR = "#111827"
    TEAL_COLOR = "#00F5D4"
    TEXT_COLOR = "#F9FAFB"
    BORDER_COLOR = "#374151"

    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self.available = False
        self.queue: queue.Queue[Tuple[str, str]] = queue.Queue()
        self.current_state: str = "idle"
        self.current_text: str = ""
        self.displayed_text: str = "Idle"

        self._stop_event = threading.Event()
        self._ready_event = threading.Event()
        self._root = None
        self._label = None
        self._dot_label = None
        self._thread: Optional[threading.Thread] = None
        self._poll_timer_id: Optional[str] = None
        self._hide_timer_id: Optional[str] = None
        self._pulse_phase: int = 0
        self._interaction_count: int = 0
        self._last_active_time: float = 0.0

        if self.enabled:
            self._start()

    def _start(self) -> None:
        """Starts the background Tkinter HUD daemon thread."""
        self._thread = threading.Thread(target=self._run, daemon=True, name="Ira-HUD-Worker")
        self._thread.start()
        # Wait up to 2 seconds for complete initialization
        self._ready_event.wait(timeout=2.0)

    def _compute_displayed_text(self, state: str, text: str) -> str:
        """Formats the visual string corresponding to the state."""
        state_lower = state.lower()
        if state_lower == "listening":
            return "🎙️ Listening..."
        elif state_lower == "wake_word":
            preview = _format_preview(text, 28)
            return f"✨ {preview}" if preview else "✨ Hey Ira Ready (Hands-Free)"
        elif state_lower == "thinking":
            if any(text.startswith(prefix) for prefix in ("🚀", "⚙️", "📥", "🛑", "❌", "✨", "⏰", "⚠️")):
                return text
            preview = _format_preview(text, 28)
            return f"🧠 Thinking: {preview}" if preview else "🧠 Thinking..."
        elif state_lower == "tool":
            preview = _format_preview(text, 26)
            return f"⚙️ Running: {preview}" if preview else "⚙️ Running Tool..."
        elif state_lower == "verifying":
            preview = _format_preview(text, 26)
            return f"🔍 Verifying: {preview}" if preview else "🔍 Verifying..."
        elif state_lower == "speaking":
            preview = _format_preview(text, 34)
            return f"🔊 {preview}" if preview else "🔊 Speaking..."
        elif state_lower == "reminder":
            preview = _format_preview(text, 32)
            return f"⏰ {preview}" if preview else "⏰ Reminder!"
        elif state_lower == "error":
            preview = _format_preview(text, 32)
            return f"⚠️ {preview}" if preview else "⚠️ Error"
        elif state_lower in ("stopped", "cancelled"):
            return text or ("🛑 Task Cancelled" if state_lower == "cancelled" else "🛑 Ira Stopped")
        elif state_lower == "idle":
            return "Idle"
        return text or state

    def set_state(self, state: str, text: str = "") -> None:
        """Enqueue a thread-safe state update for the HUD overlay."""
        if state == "listening":
            self._interaction_count += 1
            self._last_active_time = time.time()

        self.current_state = state
        self.current_text = text
        self.displayed_text = self._compute_displayed_text(state, text)
        self.queue.put((state, text))

    def listening(self) -> None:
        """Transitions HUD to listening state."""
        self.set_state("listening", "")

    def thinking(self, query: str = "") -> None:
        """Transitions HUD to thinking state with the user query preview."""
        self.set_state("thinking", query)

    def running_tool(self, tool_name: str) -> None:
        """Transitions HUD to tool execution state with the tool name."""
        self.set_state("tool", tool_name)

    def verifying(self, detail: str = "") -> None:
        """Transitions HUD to verifying state."""
        self.set_state("verifying", detail)

    def speaking(self, response_text: str = "") -> None:
        """Transitions HUD to speaking state with speech preview."""
        self.set_state("speaking", response_text)

    def idle(self) -> None:
        """Transitions HUD to idle state, triggering 2-second auto-hide."""
        self.set_state("idle", "")

    def reminder(self, message: str = "") -> None:
        """Transitions HUD to reminder alert state."""
        self.set_state("reminder", message)

    def wake_ready(self, message: str = "Hey Ira Ready (Hands-Free)") -> None:
        """Displays brief wake-word standby banner."""
        self.set_state("wake_word", message)

    def error(self, message: str = "") -> None:
        """Displays brief warning/error banner."""
        self.set_state("error", message)

    def stopped(self, text: str = "🛑 Ira Stopped", duration: float = 1.5) -> None:
        """Transitions HUD to stopped state and automatically auto-hides after duration."""
        self.set_state("stopped", text)

    def withdraw(self) -> None:
        """Immediately withdraws/hides the HUD overlay."""
        self.set_state("hide", "")

    def _cancel_timers(self) -> None:
        """Cancels any scheduled poll or auto-hide Tkinter callbacks."""
        if not self._root:
            return
        if self._poll_timer_id:
            try:
                self._root.after_cancel(self._poll_timer_id)
            except Exception:
                pass
            self._poll_timer_id = None
        if self._hide_timer_id:
            try:
                self._root.after_cancel(self._hide_timer_id)
            except Exception:
                pass
            self._hide_timer_id = None

    def _poll_queue(self) -> None:
        """Scheduled Tkinter callback to process pending HUD state updates."""
        if self._stop_event.is_set() or not self._root:
            if self._root:
                self._cancel_timers()
                try:
                    self._root.quit()
                except Exception:
                    pass
            return

        try:
            while not self.queue.empty():
                state, text = self.queue.get_nowait()
                if state == "quit":
                    if self._root:
                        self._cancel_timers()
                        self._root.quit()
                    return
                if state == "confirm" and isinstance(text, tuple) and len(text) == 3:
                    self._open_confirmation_dialog(text[0], text[1], text[2])
                    continue

                self._apply_state(state, text)
        except queue.Empty:
            pass
        except Exception as e:
            logger.debug(f"Error processing HUD queue: {e}")

        # Pulse subtle Jarvis status dot during active states
        if self._dot_label is not None and self.current_state in ("listening", "thinking", "tool", "speaking", "reminder"):
            try:
                self._pulse_phase = (self._pulse_phase + 1) % 20
                dot_colors = {
                    "listening": ("#00F5D4", "#0D9488"),
                    "thinking": ("#38BDF8", "#0284C7"),
                    "tool": ("#FBBF24", "#D97706"),
                    "speaking": ("#34D399", "#059669"),
                    "reminder": ("#C084FC", "#7C3AED"),
                }
                c_pair = dot_colors.get(self.current_state, (self.TEAL_COLOR, self.TEAL_COLOR))
                self._dot_label.config(fg=c_pair[0] if self._pulse_phase < 10 else c_pair[1])
            except Exception:
                pass

        # Reschedule next poll if not stopped
        if not self._stop_event.is_set() and self._root:
            try:
                self._poll_timer_id = self._root.after(25, self._poll_queue)
            except Exception:
                pass

    def _open_confirmation_dialog(self, req: Any, decision_box: List[bool], done_ev: threading.Event) -> None:
        """Opens a dark, scoped confirmation modal cleanly inside the Tk GUI thread."""
        if not self._root:
            decision_box.append(False)
            done_ev.set()
            return
        try:
            import tkinter as tk
            dlg = tk.Toplevel(self._root)
            dlg.title("Ira Confirmation Required")
            dlg.attributes("-topmost", True)
            dlg.configure(bg=self.BG_COLOR)
            dlg.resizable(False, False)

            try:
                dlg.update_idletasks()
                import windows_apps
                windows_apps.register_assistant_hwnd(int(dlg.winfo_id() or 0))
            except Exception:
                pass

            w, h = 460, 220
            sw = dlg.winfo_screenwidth()
            sh = dlg.winfo_screenheight()
            dlg.geometry(f"{w}x{h}+{max(0, (sw - w)//2)}+{max(0, (sh - h)//3)}")

            tool_nm = getattr(req, "tool_name", "action")
            target_sum = getattr(req, "target_summary", "")
            reason_txt = getattr(req, "reason", "This sensitive action requires your approval.")
            scope_hash = getattr(req, "scope_hash", "")

            tk.Label(dlg, text=f"⚠️ Confirm Action: {tool_nm}", font=("Segoe UI", 11, "bold"), bg=self.BG_COLOR, fg="#FBBF24", anchor="w").pack(fill=tk.X, padx=16, pady=(14, 4))
            tk.Label(dlg, text=reason_txt, font=("Segoe UI", 9), bg=self.BG_COLOR, fg=self.TEXT_COLOR, wraplength=420, justify="left", anchor="w").pack(fill=tk.X, padx=16, pady=2)
            if target_sum:
                tk.Label(dlg, text=f"Target: {target_sum[:110]}", font=("Consolas", 8), bg=self.BG_COLOR, fg="#9CA3AF", wraplength=420, justify="left", anchor="w").pack(fill=tk.X, padx=16, pady=2)
            tk.Label(dlg, text=f"Scope token: {scope_hash} (expires in 30s)", font=("Segoe UI", 8), bg=self.BG_COLOR, fg="#6B7280", anchor="w").pack(fill=tk.X, padx=16, pady=(2, 10))

            def _finish(approved: bool) -> None:
                if not done_ev.is_set():
                    decision_box.append(approved)
                    done_ev.set()
                try:
                    dlg.destroy()
                except Exception:
                    pass

            btn_row = tk.Frame(dlg, bg=self.BG_COLOR)
            btn_row.pack(fill=tk.X, padx=16, pady=(4, 12))
            tk.Button(btn_row, text="Confirm", width=12, bg="#059669", fg="white", font=("Segoe UI", 9, "bold"), relief=tk.FLAT, command=lambda: _finish(True)).pack(side=tk.RIGHT, padx=(8, 0))
            tk.Button(btn_row, text="Deny / Cancel", width=14, bg="#DC2626", fg="white", font=("Segoe UI", 9, "bold"), relief=tk.FLAT, command=lambda: _finish(False)).pack(side=tk.RIGHT)

            dlg.bind("<Escape>", lambda _e: _finish(False))
            dlg.protocol("WM_DELETE_WINDOW", lambda: _finish(False))
            dlg.after(30000, lambda: _finish(False))
        except Exception:
            if not done_ev.is_set():
                decision_box.append(False)
                done_ev.set()

    def request_confirmation(self, req: Any, timeout_sec: float = 30.0) -> bool:
        """Requests explicit user confirmation via non-blocking HUD modal (fails closed if HUD unavailable)."""
        if not self.available or not self._root or self._stop_event.is_set():
            return False
        decision_box: List[bool] = []
        done_ev = threading.Event()
        self.queue.put(("confirm", (req, decision_box, done_ev)))
        done_ev.wait(timeout=max(1.0, float(timeout_sec)))
        return bool(decision_box[0]) if decision_box else False

    def _apply_state(self, state: str, text: str) -> None:
        """Applies a state transition safely on the Tkinter GUI thread."""
        if not self._root or not self._label:
            return

        # Stale update protection: ignore trailing idle events if user has entered an active turn
        if state == "idle" and self.current_state in ("listening", "thinking", "tool"):
            logger.debug("Discarding stale 'idle' update; active interaction is in progress.")
            return

        disp_text = self._compute_displayed_text(state, text)
        self.displayed_text = disp_text

        # Cancel any pending auto-hide timer
        if self._hide_timer_id:
            try:
                self._root.after_cancel(self._hide_timer_id)
            except Exception:
                pass
            self._hide_timer_id = None

        if state == "idle":
            # Schedule hide after 2.0 seconds
            try:
                self._hide_timer_id = self._root.after(2000, self._auto_hide)
            except Exception:
                pass
        elif state in ("stopped", "cancelled"):
            # Display stopped/cancelled banner in red, auto-hide after 1.5 seconds
            try:
                if self._dot_label is not None:
                    self._dot_label.config(fg="#EF4444")
                self._label.config(text=disp_text, fg="#EF4444")
                self._root.deiconify()
                self._root.lift()
                self._root.attributes("-topmost", True)
                self._hide_timer_id = self._root.after(1500, self._auto_hide)
            except Exception:
                pass
        elif state == "reminder":
            try:
                if self._dot_label is not None:
                    self._dot_label.config(fg="#C084FC")
                self._label.config(text=disp_text, fg="#E9D5FF")
                self._root.deiconify()
                self._root.lift()
                self._root.attributes("-topmost", True)
                self._hide_timer_id = self._root.after(4000, self._auto_hide)
            except Exception:
                pass
        elif state == "error":
            try:
                if self._dot_label is not None:
                    self._dot_label.config(fg="#F59E0B")
                self._label.config(text=disp_text, fg="#FDE68A")
                self._root.deiconify()
                self._root.lift()
                self._root.attributes("-topmost", True)
                self._hide_timer_id = self._root.after(3000, self._auto_hide)
            except Exception:
                pass
        elif state == "hide":
            try:
                self._root.withdraw()
            except Exception:
                pass
        else:
            # Active states: listening, thinking, tool, speaking, wake_word
            state_colors = {
                "speaking": self.TEXT_COLOR,
                "tool": "#FBBF24",
                "wake_word": "#34D399",
            }
            fg_color = state_colors.get(state, self.TEAL_COLOR)
            try:
                if self._dot_label is not None:
                    self._dot_label.config(fg=fg_color)
                self._label.config(text=disp_text, fg=fg_color)
                self._root.deiconify()
                self._root.lift()
                self._root.attributes("-topmost", True)
                if state == "wake_word":
                    self._hide_timer_id = self._root.after(2200, self._auto_hide)
            except Exception:
                pass

    def _auto_hide(self) -> None:
        """Scheduled callback to hide the overlay when idle/stopped duration expires."""
        self._hide_timer_id = None
        if self._root:
            try:
                self._root.withdraw()
            except Exception:
                pass

    def _run(self) -> None:
        """Worker thread running the event-driven Tkinter mainloop."""
        try:
            import tkinter as tk
        except (ImportError, Exception) as e:
            logger.warning(f"Tkinter module not available: {e}")
            self.available = False
            self._ready_event.set()
            return

        try:
            root = tk.Tk()
        except Exception as e:
            logger.warning(f"Failed to initialize Tk display: {e}")
            self.available = False
            self._ready_event.set()
            return

        self._root = root

        try:
            root.title("Ira HUD")
            root.overrideredirect(True)
            try:
                root.attributes("-topmost", True)
            except Exception:
                pass
            # Apply Win32 WS_EX_NOACTIVATE | WS_EX_TOOLWINDOW so the HUD never steals
            # foreground focus or interferes with target-window resolution (e.g. Maximize/Minimize).
            try:
                root.update_idletasks()
                hwnd = int(root.winfo_id() or 0)
                if hwnd:
                    import ctypes
                    user32 = getattr(getattr(ctypes, "windll", None), "user32", None)
                    if user32:
                        GWL_EXSTYLE = -20
                        WS_EX_TOOLWINDOW = 0x00000080
                        WS_EX_NOACTIVATE = 0x08000000
                        ex = int(user32.GetWindowLongW(hwnd, GWL_EXSTYLE) or 0)
                        user32.SetWindowLongW(hwnd, GWL_EXSTYLE, ex | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE)
                    import windows_apps
                    windows_apps.register_assistant_hwnd(hwnd)
            except Exception:
                pass

            root.configure(bg=self.BG_COLOR)

            width = 440
            height = 56
            try:
                screen_width = root.winfo_screenwidth()
                x = max(0, (screen_width - width) // 2)
                y = 20
            except Exception:
                x, y = 100, 20

            root.geometry(f"{width}x{height}+{x}+{y}")

            # Border container
            container = tk.Frame(
                root,
                bg=self.BG_COLOR,
                highlightthickness=1,
                highlightbackground=self.BORDER_COLOR,
            )
            container.pack(fill=tk.BOTH, expand=True, padx=1, pady=1)

            dot_label = tk.Label(
                container,
                text="●",
                font=("Segoe UI", 12, "bold"),
                bg=self.BG_COLOR,
                fg=self.TEAL_COLOR,
                padx=8,
            )
            dot_label.pack(side=tk.LEFT)
            self._dot_label = dot_label

            label = tk.Label(
                container,
                text="🎙️ Listening...",
                font=("Segoe UI", 11, "bold"),
                bg=self.BG_COLOR,
                fg=self.TEAL_COLOR,
                anchor="w",
                padx=6,
            )
            label.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
            self._label = label

            # Click HUD pill to dismiss cleanly
            for widget in (container, dot_label, label):
                try:
                    widget.bind("<Button-1>", lambda _evt: self.withdraw())
                except Exception:
                    pass

            # Hidden initially in idle state
            root.withdraw()

            # Schedule periodic event-driven queue processing via root.after (25ms)
            self._poll_timer_id = root.after(25, self._poll_queue)
            self.available = True
            self._ready_event.set()

            if not self._stop_event.is_set():
                # Native Tkinter mainloop - event-driven, zero busy-waiting
                root.mainloop()

        except Exception as e:
            logger.error(f"Error in StatusHUD loop: {e}")
        finally:
            self.available = False
            self._ready_event.set()
            try:
                if self._poll_timer_id and root:
                    root.after_cancel(self._poll_timer_id)
            except Exception:
                pass
            try:
                if self._hide_timer_id and root:
                    root.after_cancel(self._hide_timer_id)
            except Exception:
                pass
            try:
                root.destroy()
            except Exception:
                pass
            self._dot_label = None
            self._label = None
            self._root = None
            try:
                del root
            except Exception:
                pass

    def stop(self) -> None:
        """Stops the HUD background thread cleanly."""
        self._stop_event.set()
        self.queue.put(("quit", ""))
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=2.5)
        if not self._thread or not self._thread.is_alive():
            self.available = False
