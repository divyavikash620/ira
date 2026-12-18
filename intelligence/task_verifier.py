"""Universal truthful action reporting & completion safeguard (IRA 2.0 Phase 2).

Ensures IRA never claims an action succeeded when zero verified tools executed,
never masks blocked/denied/cancelled operations as success, and reports partial
vs unverified completions accurately across both text and streamed TTS replies.
"""
from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional

logger = logging.getLogger("VoiceAssistantVerifier")

_ACTION_VERB_RE = re.compile(
    r"\b(?:open|launch|start|close|quit|exit|minimize|maximize|restore|arrange|tile|move|"
    r"switch|focus|click|tap|press|double[- ]?click|right[- ]?click|scroll|drag|drop|"
    r"type|write|enter|fill|select|choose|toggle|check|uncheck|expand|collapse|search|"
    r"find|navigate|go to|pause|play|remember|save|forget|delete|set a timer|set reminder|"
    r"run|execute|copy|read|inspect|show me|what's on my screen|what is on my screen|"
    r"what options|read the text|where is)\b",
    re.IGNORECASE,
)

_PURE_CONVERSATIONAL_RE = re.compile(
    r"^(?:tell me a (?:story|joke|poem|riddle)|write a (?:story|poem)|why is|how does|what is the meaning|"
    r"explain\s+(?:quantum|relativity|gravity|history|photosynthesis|how )|who are you|hello|hi|hey|thanks|thank you)\b",
    re.IGNORECASE,
)


def is_action_oriented_intent(query_text: str, interp: Optional[Any] = None) -> bool:
    """Determines whether an instruction expects real-world computer/tool verification."""
    q = (query_text or "").strip()
    if not q:
        return False
    if interp is not None:
        kind = str(getattr(interp, "intent_kind", "") or "")
        if kind in ("conversation_longform", "cancel", "clarification"):
            return False
        if bool(getattr(interp, "skip_tools", False)):
            return False
        if kind in ("preference", "chrome_profile", "window_control", "folder_open", "app_open", "compound", "browser_action", "input_action"):
            return True
    if _PURE_CONVERSATIONAL_RE.match(q) and not _ACTION_VERB_RE.search(q):
        return False
    return bool(_ACTION_VERB_RE.search(q))


def verify_completion(
    query_text: str,
    *,
    interp: Optional[Any],
    executed_records: List[Dict[str, Any]],
    candidate_reply: str,
    was_clarification: bool = False,
) -> Dict[str, Any]:
    """Audits executed tool records against the assistant's planned reply before speaking/returning."""
    reply = (candidate_reply or "").strip()
    action_expected = is_action_oriented_intent(query_text, interp=interp)

    if was_clarification:
        return {
            "truthful_status": "clarification",
            "verified": True,
            "safeguard_triggered": False,
            "final_reply": reply,
        }

    if not executed_records:
        if not action_expected:
            return {
                "truthful_status": "conversational",
                "verified": True,
                "safeguard_triggered": False,
                "final_reply": reply,
            }
        # Safeguard: action was requested, LLM produced text with ZERO verified tool executions!
        # Unless reply ALREADY clearly declines / explains an unsupported request / asks clarification:
        low_r = reply.lower()
        already_honest = (
            "?" in reply
            or any(
                phrase in low_r
                for phrase in (
                    "cannot ", "can't ", "could not ", "unable to ", "did not execute",
                    "not supported", "unsupported", "which one", "clarify", "no verified action",
                    "confirmation", "denied", "blocked",
                )
            )
        )
        if already_honest and not any(
            false_claim in low_r
            for false_claim in (
                "i have opened", "i opened", "opened your", "maximized", "minimized",
                "selected", "clicked", "completed", "done!", "text has been typed", "navigated to",
            )
        ):
            return {
                "truthful_status": "unverified",
                "verified": False,
                "safeguard_triggered": True,
                "final_reply": reply,
            }
        safe_msg = (
            "I could not verify completing that action because no computer-control tool ran successfully. "
            "Could you clarify or check the target window?"
        )
        logger.warning(f"[VERIFIER SAFEGUARD] Blocked ungrounded action claim for query='{query_text[:80]}' raw_reply='{reply[:80]}'")
        return {
            "truthful_status": "unverified",
            "verified": False,
            "safeguard_triggered": True,
            "final_reply": safe_msg,
        }

    # Summarize factual execution outcomes across steps
    cancelled = [r for r in executed_records if r.get("status") == "cancelled" or r.get("outcome") == "cancelled"]
    denied = [r for r in executed_records if r.get("status") in ("denied", "permission_required") or r.get("outcome") == "permission_required"]
    failed = [r for r in executed_records if r.get("status") == "error" or r.get("outcome") == "failure"]
    unverified = [r for r in executed_records if r.get("status") == "unverified" or r.get("outcome") == "unverified"]
    partial = [r for r in executed_records if r.get("status") == "partial" or r.get("outcome") == "partial"]
    succeeded = [
        r for r in executed_records
        if r.get("outcome") == "success" or (r.get("status") in ("success", "ok") and r.get("outcome") != "failure")
    ]
    last_rec = executed_records[-1]
    last_succeeded = bool(
        last_rec.get("outcome") == "success"
        or (last_rec.get("status") in ("success", "ok") and last_rec.get("outcome") != "failure")
    )

    if cancelled:
        return {
            "truthful_status": "cancelled",
            "verified": False,
            "safeguard_triggered": False,
            "final_reply": reply if "cancel" in reply.lower() or "stop" in reply.lower() else f"Task cancelled ({cancelled[-1].get('message', 'aborted')}).",
        }

    if denied and not succeeded:
        return {
            "truthful_status": "denied",
            "verified": False,
            "safeguard_triggered": False,
            "final_reply": reply if any(w in reply.lower() for w in ("confirm", "permission", "denied", "blocked", "policy")) else str(denied[-1].get("message") or "Action blocked because confirmation or permission is required."),
        }

    if failed and not succeeded and not partial:
        last_err = str(failed[-1].get("message") or failed[-1].get("error_code") or "Action failed.")
        if not reply or any(ok_w in reply.lower() for ok_w in ("successfully", "done!", "completed cleanly")):
            return {"truthful_status": "failed", "verified": False, "safeguard_triggered": True, "final_reply": last_err}
        return {"truthful_status": "failed", "verified": False, "safeguard_triggered": False, "final_reply": reply}

    if unverified and not succeeded:
        msg_u = str(unverified[-1].get("message") or "Attempted the action, but could not verify completion.")
        return {
            "truthful_status": "unverified",
            "verified": False,
            "safeguard_triggered": True if "verified" not in reply.lower() and "could not" not in reply.lower() else False,
            "final_reply": reply if any(w in reply.lower() for w in ("unverified", "could not verify", "headless", "attempted")) else msg_u,
        }

    # If ReAct recovered cleanly from an intermediate error and ended on a verified success (with no denied/partial steps),
    # report success honestly rather than flagging the recovered retry as partial completion.
    unrecovered_tail_failure = bool(succeeded and (failed or unverified) and not last_succeeded)
    if partial or (succeeded and denied) or unrecovered_tail_failure:
        notes = []
        if succeeded:
            notes.append(f"{len(succeeded)} step(s) succeeded")
        if denied:
            notes.append(f"blocked step: {denied[-1].get('message', 'permission required')}")
        elif failed:
            notes.append(f"failed step: {failed[-1].get('message', 'error')}")
        elif unverified:
            notes.append(f"unverified step: {unverified[-1].get('message', 'not verified')}")
        honest = "; ".join(notes) + "."
        if reply and ("partial" in reply.lower() or "could not" in reply.lower() or "blocked" in reply.lower() or "failed" in reply.lower()):
            return {"truthful_status": "partial", "verified": False, "safeguard_triggered": False, "final_reply": reply}
        return {"truthful_status": "partial", "verified": False, "safeguard_triggered": True, "final_reply": f"Partially completed: {honest}"}

    return {
        "truthful_status": "verified",
        "verified": True,
        "safeguard_triggered": False,
        "final_reply": reply or str(succeeded[-1].get("message") or "Completed."),
    }
