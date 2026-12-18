"""Cancellable task execution engine for IRA 2.0 (Phase 1).

Provides:
- Explicit agent/task lifecycle states (IDLE .. ERROR)
- Thread-safe CancellationToken propagating to agent loops, streams, TTS, and owned subprocesses
- Per-action timeouts and overall task execution budgets
- Structured execution event logging scoped by unique task ID
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import Enum
import logging
import os
import subprocess
import threading
import time
from typing import Any, Callable, Deque, Dict, List, Optional
import uuid

logger = logging.getLogger("VoiceAssistantTaskEngine")


def terminate_process_tree(proc: Optional[subprocess.Popen[Any]]) -> None:
    """Forcefully terminates a subprocess and every descendant in its process tree."""
    if proc is None:
        return
    pid = getattr(proc, "pid", None)
    if not isinstance(pid, int) or isinstance(pid, bool):
        return

    # 1. Collect all descendants via psutil BEFORE killing parent so links stay intact
    all_targets = []
    try:
        import psutil
        parent = psutil.Process(pid)
        children = parent.children(recursive=True)
        all_targets = children + [parent]
        for child in reversed(children):
            try:
                child.kill()
            except Exception:
                pass
        try:
            parent.kill()
        except Exception:
            pass
    except Exception:
        pass

    # 2. Belt-and-suspenders Windows taskkill /F /T /PID for any indirect console/shell tree
    if os.name == "nt":
        taskkill_bin = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "taskkill.exe")
        exe = taskkill_bin if os.path.exists(taskkill_bin) else "taskkill"
        try:
            subprocess.run(
                [exe, "/F", "/T", "/PID", str(pid)],
                capture_output=True,
                timeout=3,
            )
        except Exception:
            pass

    try:
        proc.kill()
    except Exception:
        pass

    if all_targets:
        try:
            import psutil
            psutil.wait_procs(all_targets, timeout=2.0)
        except Exception:
            pass


class AgentState(str, Enum):
    """Explicit task/assistant lifecycle states."""

    IDLE = "IDLE"
    LISTENING = "LISTENING"
    THINKING = "THINKING"
    EXECUTING = "EXECUTING"
    VERIFYING = "VERIFYING"
    SPEAKING = "SPEAKING"
    CANCELLED = "CANCELLED"
    ERROR = "ERROR"


class TaskCancelledError(RuntimeError):
    """Raised when an active task is aborted via CancellationToken."""


class TaskTimeoutError(TimeoutError):
    """Raised when an active task exceeds its overall or per-action execution budget."""


class CancellationToken:
    """Thread-safe cooperative and process-tree cancellation primitive scoped to one task."""

    def __init__(self, task_id: str = ""):
        self.task_id = task_id
        self._event = threading.Event()
        self._lock = threading.Lock()
        self.reason: Optional[str] = None
        self._cancelled_at: Optional[float] = None
        self._callbacks: List[Callable[[], None]] = []
        self._owned_subprocesses: Dict[int, subprocess.Popen[Any]] = {}

    def is_cancelled(self) -> bool:
        return self._event.is_set()

    def wait(self, timeout: Optional[float] = None) -> bool:
        return self._event.wait(timeout=timeout)

    def check(self) -> None:
        if self._event.is_set():
            raise TaskCancelledError(self.reason or "Task cancelled.")

    def register_callback(self, callback: Callable[[], None]) -> None:
        """Registers an abort callback invoked immediately when cancel() triggers."""
        with self._lock:
            already = self._event.is_set()
            if not already:
                self._callbacks.append(callback)
                return
        # If already cancelled, invoke immediately outside lock
        try:
            callback()
        except Exception as e:
            logger.debug(f"[TASK {self.task_id}] Immediate cancel callback error: {e}")

    def register_subprocess(self, proc: subprocess.Popen[Any]) -> None:
        """Tracks a child subprocess spawned specifically by this task."""
        if proc is None or getattr(proc, "pid", None) is None:
            return
        with self._lock:
            already = self._event.is_set()
            if not already:
                self._owned_subprocesses[int(proc.pid)] = proc
                return
        self._terminate_owned_process_tree(proc)

    def unregister_subprocess(self, proc: Optional[subprocess.Popen[Any]]) -> None:
        if proc is None or getattr(proc, "pid", None) is None:
            return
        with self._lock:
            self._owned_subprocesses.pop(int(proc.pid), None)

    @staticmethod
    def _terminate_owned_process_tree(proc: subprocess.Popen[Any]) -> None:
        """Terminates ONLY the specific child process tree owned by this cancelled task."""
        try:
            if proc.poll() is not None:
                return
        except Exception:
            pass
        terminate_process_tree(proc)

    def cancel(self, reason: str = "Cancelled by user") -> bool:
        """Signals cancellation idempotently and aborts owned subprocesses and callbacks.

        Returns True if this call transitioned the token to cancelled, False if already cancelled.
        """
        with self._lock:
            if self._event.is_set():
                return False
            self.reason = reason
            self._cancelled_at = time.time()
            self._event.set()
            callbacks = list(self._callbacks)
            self._callbacks.clear()
            procs = list(self._owned_subprocesses.values())
            self._owned_subprocesses.clear()

        logger.warning(f"[TASK {self.task_id}] Cancellation triggered: {reason} (owned_procs={len(procs)})")
        for proc in procs:
            self._terminate_owned_process_tree(proc)
        for cb in reversed(callbacks):
            try:
                cb()
            except Exception as e:
                logger.debug(f"[TASK {self.task_id}] Cancel callback note: {e}")
        return True


@dataclass
class TaskContext:
    """Mutable runtime state, budget, security taint, and event log for one assistant task."""

    task_id: str
    instruction: str
    per_action_timeout_sec: float = 15.0
    budget_sec: float = 45.0
    state: AgentState = AgentState.IDLE
    started_monotonic: float = field(default_factory=time.perf_counter)
    ended_monotonic: Optional[float] = None
    token: CancellationToken = field(init=False)
    events: List[Dict[str, Any]] = field(default_factory=list)
    untrusted_taint: bool = False
    untrusted_sources: List[str] = field(default_factory=list)
    actions_attempted: int = 0
    actions_blocked_cancelled: int = 0
    error_code: Optional[str] = None
    failure_message: Optional[str] = None
    on_state_change: Optional[Callable[["TaskContext", AgentState, str], None]] = None
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    def __post_init__(self) -> None:
        self.token = CancellationToken(task_id=self.task_id)

    @property
    def is_cancelled(self) -> bool:
        return self.token.is_cancelled()

    @property
    def untrusted_data_seen(self) -> bool:
        return bool(self.untrusted_taint)

    def remaining_budget_sec(self) -> float:
        return max(0.0, self.budget_sec - (time.perf_counter() - self.started_monotonic))

    def is_timed_out(self) -> bool:
        return (time.perf_counter() - self.started_monotonic) > self.budget_sec

    def check_cancelled(self) -> None:
        if self.token.is_cancelled():
            raise TaskCancelledError(self.token.reason or "Task cancelled.")

    def check_budget(self) -> None:
        if self.is_timed_out():
            self.error_code = "TASK_BUDGET_EXCEEDED"
            self.failure_message = f"Task '{self.task_id}' exceeded total execution budget ({self.budget_sec:.1f}s)."
            raise TaskTimeoutError(self.failure_message)

    def effective_action_timeout(self, requested_timeout: Optional[float] = None) -> float:
        base = float(requested_timeout) if requested_timeout is not None else self.per_action_timeout_sec
        rem = self.remaining_budget_sec()
        if rem <= 0.0:
            return 0.1
        return max(0.2, min(base, rem))

    def mark_untrusted(self, source: str) -> None:
        with self._lock:
            self.untrusted_taint = True
            if source not in self.untrusted_sources:
                self.untrusted_sources.append(source)

    def record_event(self, event_type: str, **details: Any) -> None:
        entry = {
            "ts": round(time.time(), 3),
            "elapsed_ms": round((time.perf_counter() - self.started_monotonic) * 1000.0, 2),
            "task_id": self.task_id,
            "state": self.state.value,
            "event": event_type,
            **details,
        }
        with self._lock:
            self.events.append(entry)
        logger.info(f"[TASK {self.task_id}] [{self.state.value}] {event_type}: {details}" if details else f"[TASK {self.task_id}] [{self.state.value}] {event_type}")

    def transition(self, new_state: AgentState, detail: str = "") -> None:
        with self._lock:
            # Cancelled tasks cannot transition back into active execution/speaking states
            if self.token.is_cancelled() and new_state not in (AgentState.CANCELLED, AgentState.IDLE, AgentState.ERROR):
                return
            old_state = self.state
            self.state = new_state
            if new_state in (AgentState.CANCELLED, AgentState.ERROR, AgentState.IDLE):
                if new_state != AgentState.IDLE or self.ended_monotonic is None:
                    self.ended_monotonic = time.perf_counter()
        self.record_event("state_transition", from_state=old_state.value, to_state=new_state.value, detail=detail)
        if self.on_state_change:
            try:
                self.on_state_change(self, new_state, detail)
            except Exception as e:
                logger.debug(f"[TASK {self.task_id}] on_state_change hook error: {e}")

    def check_active(self) -> None:
        if self.token.is_cancelled():
            raise TaskCancelledError(self.token.reason or "Task cancelled.")
        if (time.perf_counter() - self.started_monotonic) > self.budget_sec:
            self.error_code = "TASK_BUDGET_EXCEEDED"
            self.failure_message = f"Task '{self.task_id}' exceeded total execution budget ({self.budget_sec:.1f}s)."
            raise TaskTimeoutError(self.failure_message)

    def cancel(self, reason: str = "Cancelled by user") -> bool:
        fired = self.token.cancel(reason=reason)
        if fired:
            self.error_code = "CANCELLED"
            self.failure_message = reason
            self.transition(AgentState.CANCELLED, detail=reason)
        return fired


class TaskManager:
    """Tracks active execution tasks and exposes non-blocking emergency cancellation."""

    def __init__(
        self,
        per_action_timeout_sec: float = 15.0,
        budget_sec: float = 45.0,
        on_state_change: Optional[Callable[[TaskContext, AgentState, str], None]] = None,
    ):
        self.per_action_timeout_sec = float(per_action_timeout_sec)
        self.budget_sec = float(budget_sec)
        self.on_state_change = on_state_change
        self._lock = threading.RLock()
        self._active_task: Optional[TaskContext] = None
        self._history: Deque[TaskContext] = deque(maxlen=50)

    def start_task(
        self,
        instruction: str,
        *,
        per_action_timeout_sec: Optional[float] = None,
        budget_sec: Optional[float] = None,
    ) -> TaskContext:
        task_id = f"tsk_{uuid.uuid4().hex[:8]}"
        ctx = TaskContext(
            task_id=task_id,
            instruction=instruction,
            per_action_timeout_sec=per_action_timeout_sec or self.per_action_timeout_sec,
            budget_sec=budget_sec or self.budget_sec,
            state=AgentState.THINKING,
            on_state_change=self.on_state_change,
        )
        with self._lock:
            self._active_task = ctx
            self._history.append(ctx)
        ctx.record_event("task_started", instruction_len=len(instruction or ""))
        return ctx

    def get_active_task(self) -> Optional[TaskContext]:
        with self._lock:
            return self._active_task

    def get_history(self) -> List[TaskContext]:
        with self._lock:
            return list(self._history)

    def transition(self, ctx: TaskContext, new_state: AgentState, detail: str = "") -> None:
        ctx.transition(new_state, detail=detail)

    def finish_task(self, ctx: TaskContext, final_state: AgentState = AgentState.IDLE, detail: str = "") -> None:
        if ctx.token.is_cancelled() and final_state != AgentState.IDLE:
            final_state = AgentState.CANCELLED
        ctx.transition(final_state, detail=detail)
        ctx.ended_monotonic = time.perf_counter()
        with self._lock:
            if self._active_task is ctx:
                self._active_task = None

    def cancel_active(self, reason: str = "Emergency cancellation requested") -> Optional[str]:
        """Cancels the currently active task immediately without blocking.

        Returns the cancelled task_id, or None if no task was active.
        """
        with self._lock:
            task = self._active_task
        if task is None:
            return None
        task.cancel(reason=reason)
        return task.task_id
