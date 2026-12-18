"""Observation-driven autonomous task state, completion tracking, and bounded replanner (IRA 2.0 Phase 2).

Implements structured tracking for the OBSERVE -> PLAN -> AUTHORIZE -> EXECUTE -> VERIFY -> REPLAN
execution cycle, detecting environmental changes, stale elements, and non-progress loops.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import time
from typing import Any, Dict, List, Optional


@dataclass
class TaskPlanState:
    original_objective: str
    resolved_intent: str = ""
    relevant_entities: Dict[str, Any] = field(default_factory=dict)
    current_observation: Optional[Dict[str, Any]] = None
    completed_steps: List[Dict[str, Any]] = field(default_factory=list)
    pending_steps: List[str] = field(default_factory=list)
    last_action_result: Optional[Dict[str, Any]] = None
    remaining_budget_sec: float = 45.0
    cancellation_state: str = "active"
    permission_state: str = "authorized"
    completion_criteria: str = "Verify final postcondition matches user objective."
    replan_count: int = 0
    stagnant_streak: int = 0
    _last_failure_sig: str = ""

    def to_prompt_summary(self) -> str:
        parts = [f"objective='{self.original_objective[:90]}'"]
        if self.resolved_intent:
            parts.append(f"intent={self.resolved_intent}")
        if self.completed_steps:
            done_names = [f"{s['tool']}({s['status']})" for s in self.completed_steps[-4:]]
            parts.append(f"completed={done_names}")
        if self.last_action_result:
            parts.append(
                f"last_result=({self.last_action_result.get('tool_name')}: {self.last_action_result.get('status')}/{self.last_action_result.get('error_code')})"
            )
        if self.current_observation:
            obs = self.current_observation
            fg = obs.get("foreground_window") or {}
            if fg.get("title"):
                parts.append(f"fg='{fg['title'][:40]}' ({fg.get('process_name', '')})")
            br = obs.get("active_browser") or {}
            if br.get("active") and br.get("url"):
                parts.append(f"browser_url='{str(br['url'])[:60]}'")
            dlgs = obs.get("open_dialogs") or []
            if dlgs:
                parts.append(f"dialogs={[d.get('title', '')[:25] for d in dlgs[:2]]}")
        parts.append(f"budget_rem={self.remaining_budget_sec:.1f}s")
        return "; ".join(parts)


class AutonomousPlanner:
    """Tracks execution state, detects non-progress stagnation, and generates grounded replan hints."""

    RECOVERABLE_ERRORS = {
        "NOT_FOUND", "WINDOW_NOT_FOUND", "WINDOW_NOT_VERIFIED", "STALE_ELEMENT",
        "VERIFICATION_FAILED", "TIMEOUT", "ELEMENT_DISABLED", "ELEMENT_NOT_VISIBLE",
        "NO_UIA_ELEMENTS", "EXECUTION_ERROR", "NONVISUAL_FALLBACK",
    }

    @staticmethod
    def create_state(
        objective: str,
        *,
        resolved_intent: str = "",
        entities: Optional[Dict[str, Any]] = None,
        budget_sec: float = 45.0,
    ) -> TaskPlanState:
        return TaskPlanState(
            original_objective=objective,
            resolved_intent=resolved_intent,
            relevant_entities=dict(entities or {}),
            remaining_budget_sec=float(budget_sec),
        )

    @staticmethod
    def update_observation(state: TaskPlanState, env_snapshot_dict: Optional[Dict[str, Any]]) -> None:
        if isinstance(env_snapshot_dict, dict):
            state.current_observation = env_snapshot_dict

    def record_step(
        self,
        state: TaskPlanState,
        *,
        tool_name: str,
        args: Dict[str, Any],
        result: Dict[str, Any],
        remaining_budget_sec: float,
    ) -> None:
        state.remaining_budget_sec = float(remaining_budget_sec)
        state.last_action_result = dict(result)
        status = str(result.get("status", "")).lower()
        outcome = str(result.get("outcome", "")).lower()
        err_code = str(result.get("error_code") or "")

        if status == "cancelled" or outcome == "cancelled":
            state.cancellation_state = "cancelled"
        elif status in ("denied", "permission_required") or outcome == "permission_required":
            state.permission_state = err_code or "blocked"

        state.completed_steps.append({
            "tool": tool_name,
            "args": dict(args),
            "status": status,
            "outcome": outcome,
            "error_code": err_code or None,
            "message": str(result.get("message") or "")[:140],
        })

        if outcome == "success" or (status in ("success", "ok") and not err_code):
            state.stagnant_streak = 0
            state._last_failure_sig = ""
        else:
            sig = f"{tool_name}|{err_code}|{json.dumps(args, sort_keys=True, default=str)[:120]}"
            if sig == state._last_failure_sig:
                state.stagnant_streak += 1
            else:
                state.stagnant_streak = 1
                state._last_failure_sig = sig

    def should_abort_stagnation(self, state: TaskPlanState, max_replans: int = 3) -> bool:
        return state.stagnant_streak >= 2 or state.replan_count > max_replans

    def build_replan_guidance(
        self,
        state: TaskPlanState,
        *,
        fresh_obs: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Builds observation-grounded replanning guidance after failure, dialog shift, or stale target."""
        if fresh_obs is not None:
            state.current_observation = fresh_obs
        state.replan_count += 1
        last = state.last_action_result or {}
        err = str(last.get("error_code") or last.get("status") or "UNKNOWN")
        msg = str(last.get("message") or "")

        hints: List[str] = [f"Previous step ({last.get('tool_name', 'tool')}) did not succeed ({err}): {msg}."]
        if err == "STALE_ELEMENT":
            hints.append("Re-inspect the current interface/DOM before selecting a new element ID.")
        elif err in ("NO_UIA_ELEMENTS", "ELEMENT_NOT_VISIBLE"):
            hints.append("UI Automation tree was incomplete; try `read_screen_ocr` or `understand_screen` (perception cascade) or browser DOM inspection if viewing a webpage.")
        elif err == "AMBIGUOUS_TARGET":
            hints.append("Multiple targets matched; ask the user concisely rather than guessing.")
        elif err in ("CONFIRMATION_REQUIRED", "DISABLED_BY_POLICY", "PERMISSION_DENIED"):
            hints.append("Policy/confirmation blocked this action; do not bypass it — report honestly to the user.")

        if fresh_obs:
            fg = fresh_obs.get("foreground_window") or {}
            dlgs = fresh_obs.get("open_dialogs") or []
            ui_cnt = len(fresh_obs.get("visible_ui_summary") or [])
            hints.append(
                f"Fresh desktop observation (obs_id={fresh_obs.get('observation_id')}): "
                f"active_window='{fg.get('title', 'None')}' ({fg.get('process_name', '')}), "
                f"open_dialogs={len(dlgs)}, visible_ui_elements={ui_cnt}."
            )
        hints.append("Reason about why it failed and try a grounded alternative approach or correct the arguments, or stop and report honestly.")
        return " ".join(hints)
