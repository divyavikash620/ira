"""Natural-Language Understanding (NLU) & Context-Aware Intent Resolution (IRA 2.0 Phase 1.5).

Bridges messy human speech/transcripts and deterministic/LLM tool dispatch WITHOUT
relying on hundreds of brittle phrase-specific regexes:
- Extracts & protects literal spans (dictation text, paths, filenames, URLs) BEFORE repair.
- Applies user-approved STT corrections & confidence-gated phonetic command normalization.
- Resolves contextual follow-ups ('maximize it', 'open the other one', 'no I meant Chrome')
  via WorkingMemory and personal SQLite preferences.
- Classifies domain tool groups cleanly so 3B local models see focused tool schemas,
  while pure conversational/story prompts stream smoothly with zero tool interference.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from difflib import SequenceMatcher
import logging
import re
from typing import Any, Dict, List, Optional, Tuple

import memory
import session_context
import windows_apps

logger = logging.getLogger("VoiceAssistantNLU")


# High-signal command-level Whisper ASR confusion repairs (ONLY outside protected literal spans!)
_COMMAND_ASR_REPAIRS: Tuple[Tuple[re.Pattern[str], str, str], ...] = (
    (re.compile(r"\b(?:oppan|opan|opn|o pen)\b", re.IGNORECASE), "open", "asr:oppan->open"),
    (re.compile(r"\b(?:hodpad|nodpad|note pad|not bad windows?|is not bad windows?)\b", re.IGNORECASE), "notepad", "asr:hodpad->notepad"),
    (re.compile(r"\b(?:down ?load(?:s)?)\b", re.IGNORECASE), "downloads", "asr:downloads"),
    (re.compile(r"\bclosegooglechrome\b", re.IGNORECASE), "close google chrome", "asr:split_closegooglechrome"),
    (re.compile(r"^\s*(?:icker|ok+|hey)\s+(close google chrome)\b", re.IGNORECASE), r"\1", "asr:strip_noise_prefix"),
    (re.compile(r"\bfile handling\b", re.IGNORECASE), "file handling", "norm:filehandling"),
    (re.compile(r"\bmake (?:this|the) window (?:bigger|larger|full ?screen)\b", re.IGNORECASE), "maximize this window", "nlu:bigger->maximize"),
    (re.compile(r"\b(?:enlarge|expand) (?:this|the) window\b", re.IGNORECASE), "maximize this window", "nlu:enlarge->maximize"),
    (re.compile(r"\b(?:shrink|hide) (?:this|the) window\b", re.IGNORECASE), "minimize this window", "nlu:shrink->minimize"),
    (re.compile(r"\bmake it bigger\b", re.IGNORECASE), "maximize it", "nlu:bigger_it->maximize_it"),
    (re.compile(r"\b(?:bring|pull|pop) up\b", re.IGNORECASE), "open", "nlu:bring_up->open"),
    (re.compile(r"\bget (.+?) open(?: for me)?\b", re.IGNORECASE), r"open \1", "nlu:get_open->open"),
    (re.compile(r"\bgo to (?:that |the )?(.+)\b", re.IGNORECASE), r"open \1", "nlu:go_to->open"),
)

_SCAFFOLD_PREFIXES = (
    "hey ira ", "ok ira ", "okay ira ", "ira ", "hey jarvis ", "jarvis ",
    "can you please ", "could you please ", "would you please ",
    "can you ", "could you ", "please ", "go ahead and ", "i want you to ",
)
_SCAFFOLD_SUFFIXES = (
    " for me please", " for me", " right now", " please", " thanks", " thank you",
)

_STOP_PHRASES = {
    "stop", "stop it", "stop now", "stop what you're doing", "stop what youre doing",
    "cancel", "cancel that", "abort", "never mind", "nevermind", "shut up",
    "quiet", "be quiet", "silence", "enough", "stop talking", "stop speaking",
}


@dataclass
class InterpretationResult:
    """Structured NLU interpretation bridging raw transcripts, WorkingMemory, preferences, and agent execution."""

    raw_transcript: str
    normalized_command: str
    intent_kind: str
    confidence: float = 0.0
    tool_name: Optional[str] = None
    tool_args: Dict[str, Any] = field(default_factory=dict)
    tool_group: str = "all"  # "window_app", "files", "ui_chrome", "web_media", "memory_prefs", "system", "conversation", "all"
    defer_to_llm: bool = True
    skip_tools: bool = False
    is_ambiguous: bool = False
    clarification_question: Optional[str] = None
    candidates: List[Any] = field(default_factory=list)
    correction_notes: List[str] = field(default_factory=list)
    reply_text: Optional[str] = None
    protected_literals: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "raw_transcript": self.raw_transcript,
            "normalized_command": self.normalized_command,
            "intent_kind": self.intent_kind,
            "confidence": round(self.confidence, 3),
            "tool_name": self.tool_name,
            "tool_args": dict(self.tool_args),
            "tool_group": self.tool_group,
            "defer_to_llm": self.defer_to_llm,
            "skip_tools": self.skip_tools,
            "is_ambiguous": self.is_ambiguous,
            "clarification_question": self.clarification_question,
            "correction_notes": list(self.correction_notes),
        }


def extract_protected_literal_spans(text: str) -> Tuple[str, List[str]]:
    """Masks quoted strings, typed payloads, URLs, and file paths so ASR repair never corrupts literal text."""
    spans: List[str] = []
    out = str(text or "")

    def _stash(match: re.Match[str]) -> str:
        idx = len(spans)
        spans.append(match.group(0))
        return f"__LIT_{idx}__"

    # 1. Quoted segments
    out = re.sub(r'"[^"]+"|\'[^\']+\'', _stash, out)
    # 2. Dictation payload after type/write/enter/say in compound or single commands
    m_type = re.search(r"\b(type|write|dictate|enter)\s+(.+)$", out, re.IGNORECASE)
    if m_type:
        payload = m_type.group(2).strip()
        if payload and not payload.startswith("__LIT_"):
            idx = len(spans)
            spans.append(payload)
            out = out[: m_type.start(2)] + f"__LIT_{idx}__"
    # 3. URLs and Windows paths
    out = re.sub(r"https?://\S+|[A-Za-z]:\\[^\s,;]+", _stash, out)
    return out, spans


def restore_protected_literal_spans(text: str, spans: List[str]) -> str:
    out = text
    for idx, val in enumerate(spans):
        out = out.replace(f"__LIT_{idx}__", val)
    return out


class NaturalLanguageUnderstander:
    """Hybrid NLU component combining phonetic repair, working memory, preferences, and entity confidence gates."""

    def __init__(self, working_memory: Optional[session_context.WorkingMemory] = None):
        self.working_memory = working_memory

    @staticmethod
    def _load_preferences_map() -> Dict[str, str]:
        try:
            return memory.list_preferences().get("as_dict", {})
        except Exception:
            return {}

    def normalize_command_text(
        self,
        raw_text: str,
        prefs: Optional[Dict[str, str]] = None,
    ) -> Tuple[str, List[str], List[str]]:
        """Normalizes conversational scaffolding and command ASR slips without touching literal payloads."""
        notes: List[str] = []
        masked, spans = extract_protected_literal_spans(raw_text)
        clean = " ".join(masked.strip().split())
        clean_nopunct = clean.rstrip(".!?")

        low = clean_nopunct.lower()
        stripped = True
        while stripped and low:
            stripped = False
            for pfx in _SCAFFOLD_PREFIXES:
                if low.startswith(pfx):
                    low = low[len(pfx):].strip()
                    clean_nopunct = clean_nopunct[len(pfx):].strip()
                    stripped = True
            for sfx in _SCAFFOLD_SUFFIXES:
                if low.endswith(sfx):
                    low = low[:-len(sfx)].strip()
                    clean_nopunct = clean_nopunct[:-len(sfx)].strip()
                    stripped = True

        # Apply user-configured explicit STT corrections on command frame (non-literal) only
        p_map = prefs if prefs is not None else self._load_preferences_map()
        for k, v in p_map.items():
            if k.startswith("stt_correction:"):
                wrong = k.removeprefix("stt_correction:").strip()
                if wrong and re.search(rf"\b{re.escape(wrong)}\b", clean_nopunct, re.IGNORECASE):
                    clean_nopunct = re.sub(rf"\b{re.escape(wrong)}\b", v, clean_nopunct, flags=re.IGNORECASE)
                    notes.append(f"pref_stt:{wrong}->{v}")

        # Apply phonetic command-zone repairs
        for pattern, repl, tag in _COMMAND_ASR_REPAIRS:
            new_text, count = pattern.subn(repl, clean_nopunct)
            if count > 0 and new_text != clean_nopunct:
                clean_nopunct = new_text
                notes.append(tag)

        # Strip noisy trailing punctuation artifacts inside Indic/garbled tails if English prefix clearly extracted
        clean_restored = restore_protected_literal_spans(" ".join(clean_nopunct.split()), spans)
        return clean_restored, notes, spans

    def interpret(
        self,
        raw_transcript: str,
        *,
        fast_enabled: bool = True,
    ) -> InterpretationResult:
        """Interprets raw user speech or text into a typed NLU plan."""
        raw = (raw_transcript or "").strip()
        if not raw:
            return InterpretationResult(raw, "", "empty", confidence=0.0, defer_to_llm=False)

        prefs = self._load_preferences_map()
        norm_cmd, notes, spans = self.normalize_command_text(raw, prefs=prefs)
        low = norm_cmd.strip(" .!?").lower()
        wm = self.working_memory

        # 1. Immediate Cancellation / Stop
        if low in _STOP_PHRASES or re.fullmatch(r"stop (?:talking|speaking|everything|this|now)", low):
            return InterpretationResult(
                raw_transcript=raw,
                normalized_command=norm_cmd,
                intent_kind="cancel",
                confidence=0.99,
                defer_to_llm=False,
                correction_notes=notes,
            )

        # 2. Check pending story/question short follow-up before guessing tools!
        if wm and wm.pending_clarification and not wm.pending_clarification.is_expired():
            pending = wm.pending_clarification
            if pending.kind == "story_topic" and len(low.split()) <= 4 and low in (
                "anything", "random", "you decide", "surprise me", "whatever", "any", "yes", "sure", "ok", "okay",
            ):
                return InterpretationResult(
                    raw_transcript=raw,
                    normalized_command=f"Tell me an engaging story ({norm_cmd}).",
                    intent_kind="conversation_longform",
                    confidence=0.92,
                    tool_group="conversation",
                    defer_to_llm=True,
                    skip_tools=True,
                    correction_notes=notes + ["context:story_topic_followup"],
                )

        # 3. Conversational longform (stories, jokes, creative writing) -> bypass tool schema overhead & stream cleanly
        if re.match(r"^(?:tell|write|narrate|read)\s+(?:me\s+)?(?:a\s+)?(?:(?:long|short|funny|scary|bedtime|quick|great|cool)\s+)*story\b", low) or re.match(
            r"^(?:tell|give)\s+me\s+(?:a\s+)?(?:(?:long|short|funny|quick)\s+)*(?:story|joke|poem|riddle)\b", low
        ):
            return InterpretationResult(
                raw_transcript=raw,
                normalized_command=norm_cmd,
                intent_kind="conversation_longform",
                confidence=0.95,
                tool_group="conversation",
                defer_to_llm=True,
                skip_tools=True,
                correction_notes=notes,
            )

        # 4. Personal Preference Commands ("remember that...", "when I say browser...", "use this profile...", "what do you remember...", "forget...")
        pref_res = self._try_preference_intent(raw, norm_cmd, low, notes)
        if pref_res is not None:
            return pref_res

        # 5. Conversational Correction ("no, I meant Chrome" / "I meant downloads")
        m_meant = re.match(r"^(?:no[,]?\s+)?i\s+meant\s+(.+)$", low)
        if m_meant:
            corrected_target = m_meant.group(1).strip()
            last_action = wm.last_action if wm else None
            last_kind = wm.last_intent_kind if wm else None
            # Infer verb cleanly from previous failed or recent action
            notes.append(f"correction:meant->{corrected_target}")
            if last_action and last_action.get("tool_name") in ("open_user_folder", "list_directory"):
                synthetic = f"open {corrected_target}"
            elif last_action and last_action.get("tool_name") == "open_application":
                synthetic = f"open {corrected_target}"
            elif last_kind == "chrome_profile" or (wm and wm.chrome_profiles_visible):
                synthetic = f"select {corrected_target} profile"
            else:
                synthetic = f"open {corrected_target}"
            re_interp = self.interpret(synthetic, fast_enabled=fast_enabled)
            re_interp.raw_transcript = raw
            re_interp.correction_notes = notes + re_interp.correction_notes
            return re_interp

        # 6. Chrome Profile Picker / UI Element Follow-Ups ("select the first profile", "open Trevor here", "open the other one", "click the first one")
        prof_or_ui = self._try_chrome_or_ui_intent(raw, norm_cmd, low, notes, prefs, fast_enabled=fast_enabled)
        if prof_or_ui is not None:
            return prof_or_ui

        # 7. Check for compound multi-step requests BEFORE single fast actions (preserve literal text!)
        is_compound = self._detect_compound(low, spans)
        if is_compound:
            tool_group = self._classify_tool_group(low)
            return InterpretationResult(
                raw_transcript=raw,
                normalized_command=norm_cmd,
                intent_kind="compound",
                confidence=0.85,
                tool_group=tool_group,
                defer_to_llm=True,
                correction_notes=notes + [f"compound:{is_compound}"],
                protected_literals=spans,
            )

        # 8. Fast-disabled mode -> classify tool group cleanly and hand off to LLM
        if not fast_enabled:
            return InterpretationResult(
                raw_transcript=raw,
                normalized_command=norm_cmd,
                intent_kind="llm_routed",
                confidence=0.70,
                tool_group=self._classify_tool_group(low),
                defer_to_llm=True,
                correction_notes=notes,
                protected_literals=spans,
            )

        # 9. Window Controls ("maximize this window", "maximize it", "minimize it", "switch back", "bring up notepad", "close notepad")
        win_res = self._try_window_intent(raw, norm_cmd, low, notes)
        if win_res is not None:
            return win_res

        # 10. System Controls, Screen Inspection, Clipboard, Timers, Folder & App Launches
        screen_res = self._try_screen_or_system_intent(raw, norm_cmd, low, notes)
        if screen_res is not None:
            return screen_res

        open_res = self._try_open_intent(raw, norm_cmd, low, notes, prefs)
        if open_res is not None:
            return open_res

        # 11. Pure casual conversational question -> skip heavy tool schemas when no OS/file/web intent exists
        tool_group = self._classify_tool_group(low)
        skip_tools = tool_group == "conversation"
        return InterpretationResult(
            raw_transcript=raw,
            normalized_command=norm_cmd,
            intent_kind="conversation" if skip_tools else "llm_routed",
            confidence=0.65,
            tool_group=tool_group,
            defer_to_llm=True,
            skip_tools=skip_tools,
            correction_notes=notes,
            protected_literals=spans,
        )

    def _try_preference_intent(
        self, raw: str, norm_cmd: str, low: str, notes: List[str]
    ) -> Optional[InterpretationResult]:
        wm = self.working_memory

        # "What do you remember about me" / "list my preferences"
        if re.fullmatch(r"(?:what do you remember(?: about me)?|show(?: my)? preferences|list(?: my)? preferences|my preferences)", low):
            return InterpretationResult(
                raw, norm_cmd, "preference", 0.96,
                tool_name="manage_preferences",
                tool_args={"action": "list"},
                tool_group="memory_prefs",
                defer_to_llm=False,
                correction_notes=notes,
            )

        # "Remember that this is my coding folder" / "Remember this folder as coding folder"
        m_fold = re.match(
            r"^(?:remember|save|set)\s+(?:that\s+)?(?:this|current)(?:\s+folder)?\s+(?:is|as)\s+(?:my\s+)?(.+?)$",
            low,
        )
        if m_fold and not any(w in low for w in ("profile", "setup", "layout", "arrangement", "workspace", "environment", "windows")) and (
            "folder" in low or "directory" in low or (wm and wm.last_opened_folder)
        ):
            alias_label = re.sub(r"^(?:my|the)\s+", "", m_fold.group(1).strip())
            if wm and wm.last_opened_folder:
                return InterpretationResult(
                    raw, norm_cmd, "preference", 0.93,
                    tool_name="manage_preferences",
                    tool_args={
                        "action": "set",
                        "key": f"folder_alias:{alias_label}",
                        "value": wm.last_opened_folder,
                        "category": "folder_alias",
                    },
                    tool_group="memory_prefs",
                    defer_to_llm=False,
                    correction_notes=notes + ["pref:bound_last_opened_folder"],
                )
            return InterpretationResult(
                raw, norm_cmd, "clarification", 0.70,
                defer_to_llm=False,
                is_ambiguous=True,
                clarification_question="Which folder would you like me to save for that alias? No recently opened folder is tracked yet.",
                correction_notes=notes,
            )

        # "Use this profile by default" / "Remember that profile" / "Remember this as my default profile"
        if re.fullmatch(
            r"(?:use|save|set|remember)\s+(?:this|that)(?:\s+chrome)?\s+profile(?:\s+(?:by default|as(?: my)? default(?: profile)?))?"
            r"|remember\s+(?:this|that)\s+as\s+(?:my\s+)?default\s+(?:chrome\s+)?profile",
            low,
        ):
            if wm and wm.last_chrome_profile:
                prof_dir = wm.last_chrome_profile.get("profile_dir") or ""
                prof_label = wm.last_chrome_profile.get("label") or wm.last_chrome_profile.get("display_name") or prof_dir
                val = prof_dir or prof_label
                return InterpretationResult(
                    raw, norm_cmd, "preference", 0.95,
                    tool_name="manage_preferences",
                    tool_args={
                        "action": "set",
                        "key": "preferred_chrome_profile",
                        "value": val,
                        "category": "browser_profile",
                    },
                    tool_group="memory_prefs",
                    defer_to_llm=False,
                    correction_notes=notes + [f"pref:profile->{prof_label}"],
                )
            return InterpretationResult(
                raw, norm_cmd, "clarification", 0.75,
                defer_to_llm=False,
                is_ambiguous=True,
                clarification_question="Which Chrome profile should I set as default? Open or select a profile first, then say use this profile by default.",
                correction_notes=notes,
            )

        # "When I say browser, I mean Chrome"
        m_alias = re.match(r"^(?:when i say|by)\s+([a-z0-9 _-]{2,30})[,]?\s+i mean\s+([a-z0-9 ._-]{2,40})$", low)
        if m_alias:
            alias_word = m_alias.group(1).strip()
            target_word = m_alias.group(2).strip()
            key = "preferred_browser" if alias_word in ("browser", "my browser", "usual browser") else (
                "preferred_coding_app" if alias_word in ("editor", "coding app", "ide") else f"app_alias:{alias_word}"
            )
            return InterpretationResult(
                raw, norm_cmd, "preference", 0.95,
                tool_name="manage_preferences",
                tool_args={
                    "action": "set",
                    "key": key,
                    "value": target_word,
                    "category": "app_alias",
                },
                tool_group="memory_prefs",
                defer_to_llm=False,
                correction_notes=notes,
            )

        # "Forget that preference" / "Forget my default browser preference"
        m_forget = re.match(r"^forget\s+(?:that|this|my)?\s*(?:preference|profile|alias)?(?:\s+(?:for|about)\s+(.+))?$", low)
        if m_forget and ("preference" in low or "profile" in low or "alias" in low or low == "forget that"):
            target_key = (m_forget.group(1) or "").strip()
            if not target_key and wm and wm.last_action and wm.last_action.get("tool_name") == "manage_preferences":
                target_key = str(wm.last_action.get("args", {}).get("key", ""))
            if not target_key and "profile" in low:
                target_key = "preferred_chrome_profile"
            if target_key:
                return InterpretationResult(
                    raw, norm_cmd, "preference", 0.90,
                    tool_name="manage_preferences",
                    tool_args={"action": "delete", "key": target_key},
                    tool_group="memory_prefs",
                    defer_to_llm=False,
                    correction_notes=notes,
                )
            return InterpretationResult(
                raw, norm_cmd, "clarification", 0.72,
                defer_to_llm=False,
                is_ambiguous=True,
                clarification_question="Which preference would you like me to forget?",
                correction_notes=notes,
            )

        return None

    def _try_chrome_or_ui_intent(
        self, raw: str, norm_cmd: str, low: str, notes: List[str], prefs: Dict[str, str], *, fast_enabled: bool = True
    ) -> Optional[InterpretationResult]:
        wm = self.working_memory

        # "Open Chrome in guest mode"
        if re.fullmatch(r"(?:open|launch|start)\s+(?:google\s+)?chrome\s+(?:in\s+)?guest(?:\s+mode)?", low):
            return InterpretationResult(
                raw, norm_cmd, "chrome_profile", 0.96,
                tool_name="select_chrome_profile",
                tool_args={"selector": "guest"},
                tool_group="ui_chrome",
                defer_to_llm=False,
                correction_notes=notes,
            )

        # Explicit profile selection phrases: "Select the first profile", "Go on profile 2", "Open the first profile"
        m_prof = re.match(
            r"^(?:select|pick|choose|open|use|go on|go to|switch to)\s+(?:the\s+)?(.+?)\s+(?:chrome\s+)?profile(?:\s+here)?$",
            low,
        )
        if m_prof:
            return InterpretationResult(
                raw, norm_cmd, "chrome_profile", 0.94,
                tool_name="select_chrome_profile",
                tool_args={"selector": m_prof.group(1).strip()},
                tool_group="ui_chrome",
                defer_to_llm=False,
                correction_notes=notes,
            )

        # "Do that again" / "Repeat"
        if re.fullmatch(r"(?:do that again|repeat(?: that)?|try that again)", low) and wm and wm.last_action:
            act = wm.last_action
            if act.get("tool_name"):
                return InterpretationResult(
                    raw, norm_cmd, "repeat_last", 0.90,
                    tool_name=str(act["tool_name"]),
                    tool_args=dict(act.get("args") or {}),
                    tool_group="window_app",
                    defer_to_llm=False,
                    correction_notes=notes + ["context:repeat_last_action"],
                )

        # Ambiguous ordinal/name UI follow-ups: "Open Trevor here", "Go on the first one", "Open the other one", "Click the first one"
        m_ordinal_one = re.fullmatch(
            r"(?:click|select|pick|choose|open|go on|use)\s+(?:the\s+)?(first|1st|second|2nd|third|3rd|other|last)(?:\s+one)?(?:\s+here)?",
            low,
        )
        if m_ordinal_one:
            ord_word = m_ordinal_one.group(1)
            picker_open = False
            try:
                import ui_perception
                picker_open = ui_perception.find_chrome_profile_picker_window() is not None
            except Exception:
                picker_open = False
            if picker_open or (
                wm and (
                    wm.chrome_profiles_visible
                    or (wm.pending_clarification and wm.pending_clarification.kind == "chrome_profile")
                )
            ):
                sel = ord_word
                if ord_word == "other":
                    # Pick the alternative profile compared to last_chrome_profile (or second profile by default)
                    opts = (wm.pending_clarification.options if wm and wm.pending_clarification else []) or []
                    last_dir = ((wm.last_chrome_profile or {}) if wm else {}).get("profile_dir")
                    alt = next((o for o in opts if o.get("profile_dir") and o.get("profile_dir") != last_dir), None)
                    sel = (alt.get("label") or alt.get("profile_dir")) if alt else "second"
                return InterpretationResult(
                    raw, norm_cmd, "chrome_profile", 0.93,
                    tool_name="select_chrome_profile",
                    tool_args={"selector": sel},
                    tool_group="ui_chrome",
                    defer_to_llm=False,
                    correction_notes=notes + [f"context:chrome_picker->{sel}"],
                )
            return InterpretationResult(
                raw, norm_cmd, "ui_click", 0.88,
                tool_name="ui_click",
                tool_args={"target": ord_word},
                tool_group="ui_chrome",
                defer_to_llm=False,
                correction_notes=notes,
            )

        # Match spoken Chrome profile name directly (e.g. "Open Trevor here", "Go to Trevor") when Chrome profiles exist!
        m_here = re.match(r"^(?:open|select|pick|use|go on|go to|switch to)\s+(.+?)(?:\s+here)?$", low)
        if m_here:
            cand = m_here.group(1).strip()
            if cand not in ("chrome", "google chrome", "browser", "edge", "firefox", "notepad", "terminal", "downloads", "desktop", "documents"):
                try:
                    import ui_perception
                    profiles = ui_perception.get_chrome_profiles()
                    if profiles:
                        prof_match, _, p_err = ui_perception._resolve_profile_record(cand, profiles)
                        # Route to Chrome profile selection ONLY if picker is open or 'here' / Chrome active context matches!
                        picker_open = ui_perception.find_chrome_profile_picker_window() is not None
                        is_explicit_here = (
                            low.endswith(" here")
                            or picker_open
                            or (wm and wm.chrome_profiles_visible)
                            or (wm and wm.last_active_app == "chrome")
                        )
                        if prof_match is not None and p_err is None and is_explicit_here:
                            return InterpretationResult(
                                raw, norm_cmd, "chrome_profile", 0.93,
                                tool_name="select_chrome_profile",
                                tool_args={"selector": cand},
                                tool_group="ui_chrome",
                                defer_to_llm=False,
                                correction_notes=notes + [f"chrome_profile_match:{prof_match.get('label')}"],
                            )
                except Exception:
                    pass

        # Generic UI click command ("click Sign in", "press Save") — only route directly when fast_enabled
        if fast_enabled:
            m_click = re.match(r"^(?:click|press|tap|invoke)\s+(?:on\s+)?(?:the\s+)?(.+)$", low)
            if m_click and not any(w in low for w in ("hotkey", "shortcut", "key ")):
                return InterpretationResult(
                    raw, norm_cmd, "ui_click", 0.86,
                    tool_name="ui_click",
                    tool_args={"target": m_click.group(1).strip()},
                    tool_group="ui_chrome",
                    defer_to_llm=False,
                    correction_notes=notes,
                )

        return None

    def _detect_compound(self, low: str, spans: List[str]) -> Optional[str]:
        cues = (
            " and ", " then ", " after ", " before ", " while ", " followed by ",
            " scroll ", " latest ", " newest ", " find the ", " tell me what", " on my screen",
        )
        for cue in cues:
            if cue in f" {low} ":
                return cue.strip()
        if any(f" {v} " in f" {low} " for v in ("type", "write", "enter")) and spans:
            return "contains_dictation_action"
        if "," in low and not low.startswith("no,"):
            return "clause_separator"
        return None

    def _classify_tool_group(self, low: str) -> str:
        padded = f" {low} "
        if any(k in padded for k in (" browser", " tab", " webpage", " website", " url", " scroll", " dropdown", " video", " media", " pause", " resume", " refresh", " reload", " forward", " go back", " second result", " second link", " youtube", " google", " search", " web", " weather", " clip")):
            return "ui_chrome"
        if any(k in padded for k in (" profile", " button", " click", " hit ", " menu", " element", " ui ", " dialog", " popup", " alert", " checkbox", " toggle", " expand", " collapse", " option", " left", " right", " bottom", " wait", " selected")):
            return "ui_chrome"
        if any(k in padded for k in (" setup", " workspace", " layout", " arrange", " tile", " snap", " monitor", " remember", " preference", " remind", " timer", " todo", " to-do")):
            return "memory_prefs"
        if any(k in padded for k in (" file", " folder", " directory", " downloads", " desktop", " documents", " pdf", " read ", " notes")):
            return "files"
        if any(k in padded for k in (" open ", " launch ", " start ", " notepad", " chrome", " edge", " firefox", " code", " window", " maximize", " minimize", " close ", " focus ", " switch ", " type ", " press ", " hotkey", " drag", " cursor", " mouse", " key", " double-click", " double click")):
            return "window_app"
        if any(k in padded for k in (" screen", " ocr", " cpu", " ram", " battery", " status", " volume", " mute", " screenshot", " shell", " terminal", " command")):
            return "system"
        return "conversation"

    def _try_window_intent(self, raw: str, norm_cmd: str, low: str, notes: List[str]) -> Optional[InterpretationResult]:
        wm = self.working_memory

        # Minimize current / "it" / named window
        m_min = re.fullmatch(r"(?:minimize|hide|shrink)(?:\s+(?:this|the|current|active))?(?:\s+([a-z0-9 ._-]{1,30}?))?(?:\s+window)?", low)
        if m_min:
            raw_t = (m_min.group(1) or "").strip()
            target = "" if raw_t in ("", "it", "this", "that", "window") else raw_t
            return InterpretationResult(
                raw, norm_cmd, "window_control", 0.94,
                tool_name="window_control",
                tool_args={"action": "minimize", "target": target},
                tool_group="window_app",
                defer_to_llm=False,
                correction_notes=notes,
            )

        # Maximize current / "it" / named window
        m_max = re.fullmatch(r"(?:maximize|enlarge|expand|full ?screen)(?:\s+(?:this|the|current|active))?(?:\s+([a-z0-9 ._-]{1,30}?))?(?:\s+window)?", low)
        if m_max:
            raw_t = (m_max.group(1) or "").strip()
            target = "" if raw_t in ("", "it", "this", "that", "window") else raw_t
            return InterpretationResult(
                raw, norm_cmd, "window_control", 0.94,
                tool_name="window_control",
                tool_args={"action": "maximize", "target": target},
                tool_group="window_app",
                defer_to_llm=False,
                correction_notes=notes,
            )

        if re.fullmatch(r"(?:restore|unmaximize)(?:\s+(?:this|the|it))?(?:\s+window)?", low):
            return InterpretationResult(
                raw, norm_cmd, "window_control", 0.93,
                tool_name="window_control",
                tool_args={"action": "restore"},
                tool_group="window_app",
                defer_to_llm=False,
                correction_notes=notes,
            )

        if re.fullmatch(
            r"(?:switch(?:\s+back)?(?:\s+to)?(?:\s+(?:the\s+)?(?:previous|other|last))?\s+window"
            r"|go back(?:\s+to(?:\s+(?:the\s+)?(?:previous|other|last))?\s+window)?"
            r"|previous window|switch window|alt tab|other window)",
            low,
        ):
            return InterpretationResult(
                raw, norm_cmd, "window_control", 0.95,
                tool_name="window_control",
                tool_args={"action": "switch_previous"},
                tool_group="window_app",
                defer_to_llm=False,
                correction_notes=notes,
            )

        # Explicit high-risk close command -> routes through PermissionPolicy (never bypasses safety!)
        m_close = re.match(r"^(?:close|quit|exit)\s+(?:the\s+|this\s+)?(.+?)(?:\s+window|\s+app)?$", low)
        if m_close:
            tgt = m_close.group(1).strip()
            if tgt in ("it", "this", "window", "current"):
                return InterpretationResult(
                    raw, norm_cmd, "window_control", 0.92,
                    tool_name="window_control",
                    tool_args={"action": "close"},
                    tool_group="window_app",
                    defer_to_llm=False,
                    correction_notes=notes,
                )
            return InterpretationResult(
                raw, norm_cmd, "window_control", 0.92,
                tool_name="close_application",
                tool_args={"app_name": tgt},
                tool_group="window_app",
                defer_to_llm=False,
                correction_notes=notes,
            )

        # Focus window: "switch to notepad", "focus chrome", "bring chrome to foreground"
        m_focus = re.match(
            r"^(?:switch to|focus|bring)\s+(?:an?\s+)?(?:existing\s+)?([a-z0-9 ._-]{2,35}?)(?:\s+window)?(?:\s+to\s+(?:the\s+)?foreground)?$",
            low,
        )
        if m_focus:
            tgt = m_focus.group(1).strip()
            if tgt not in ("previous", "the previous", "other", "the other", "it", "last"):
                return InterpretationResult(
                    raw, norm_cmd, "window_control", 0.91,
                    tool_name="window_control",
                    tool_args={"action": "focus", "target": tgt},
                    tool_group="window_app",
                    defer_to_llm=False,
                    correction_notes=notes,
                )

        return None

    def _try_screen_or_system_intent(
        self, raw: str, norm_cmd: str, low: str, notes: List[str]
    ) -> Optional[InterpretationResult]:
        if re.fullmatch(r"(?:what is (?:on )?my screen|tell me what(?:'s| is) on my screen|describe(?: my)? screen|inspect(?: my)? (?:ui|screen|window)|what buttons are on screen)", low):
            return InterpretationResult(
                raw, norm_cmd, "screen_inspect", 0.94,
                tool_name="analyze_screen",
                tool_args={"question": norm_cmd},
                tool_group="system",
                defer_to_llm=False,
                correction_notes=notes,
            )
        return None

    def _try_open_intent(
        self, raw: str, norm_cmd: str, low: str, notes: List[str], prefs: Dict[str, str]
    ) -> Optional[InterpretationResult]:
        m_open = re.match(r"^(?:open|launch|start)\s+(.+)$", low)
        if not m_open:
            return None

        target = m_open.group(1).strip()

        # Personal alias & preferred browser/editor substitution
        pref_browser = prefs.get("preferred_browser") or prefs.get("app_alias:browser")
        pref_coder = prefs.get("preferred_coding_app") or prefs.get("app_alias:editor")
        clean_t = re.sub(r"^(?:my|the|a|an)\s+", "", target).strip()
        if clean_t in ("usual browser", "browser", "default browser", "web browser"):
            target = pref_browser or "chrome"
            notes.append(f"pref:browser->{target}")
        elif clean_t in ("usual editor", "coding app", "code editor", "ide"):
            target = pref_coder or "vscode"
            notes.append(f"pref:coding_app->{target}")
        elif f"app_alias:{clean_t}" in prefs:
            target = prefs[f"app_alias:{clean_t}"]
            notes.append(f"pref:alias->{target}")

        # Strip conversational phrase noise like "an application called xyz123"
        m_called = re.match(r"^(?:an?\s+)?(?:application|app|program|folder)\s+(?:called|named)\s+(.+)$", target)
        if m_called:
            target = m_called.group(1).strip()

        # 1. Check folder resolution FIRST when phrase looks directory-like OR matches a real directory / folder alias!
        folder_det = windows_apps.resolve_user_folder_detailed(target)
        if folder_det.get("resolved"):
            return InterpretationResult(
                raw, norm_cmd, "folder_open", 0.95,
                tool_name="open_user_folder",
                tool_args={"folder": target},
                tool_group="files",
                defer_to_llm=False,
                correction_notes=notes + [f"folder_resolved:{folder_det['source']}"],
            )
        if folder_det.get("error_code") == "AMBIGUOUS_TARGET":
            cands = folder_det.get("candidates") or []
            names = ", ".join(c["name"] for c in cands[:4])
            return InterpretationResult(
                raw, norm_cmd, "clarification", 0.78,
                defer_to_llm=False,
                is_ambiguous=True,
                candidates=cands,
                clarification_question=f"Multiple folders matched '{target}': {names}. Which one did you mean?",
                correction_notes=notes,
            )

        # Website hints -> defer cleanly to LLM
        if target in {"youtube", "google", "gmail", "github", "reddit", "netflix"} or re.match(r"^[a-z0-9.-]+\.(com|org|net|io)$", target):
            return InterpretationResult(
                raw, norm_cmd, "web_open", 0.85,
                tool_group="web_media",
                defer_to_llm=True,
                correction_notes=notes,
            )

        # Check fuzzy app matching against installed apps only when high-confidence single match or unambiguous fail
        valid_app, _ = windows_apps.is_valid_app_query(target)
        if valid_app and len(target.split()) <= 3:
            resolver = windows_apps.get_application_resolver()
            res = resolver.resolve(target)
            if res.error_code == "AMBIGUOUS_TARGET":
                names = ", ".join(c["name"] for c in res.candidates[:4])
                return InterpretationResult(
                    raw, norm_cmd, "clarification", 0.78,
                    defer_to_llm=False,
                    is_ambiguous=True,
                    candidates=res.candidates,
                    clarification_question=f"Multiple apps matched '{target}': {names}. Which one should I open?",
                    correction_notes=notes,
                )
            # Launch Chrome using preferred_chrome_profile automatically when explicitly saved!
            args: Dict[str, Any] = {"app_name": res.canonical_name or target}
            return InterpretationResult(
                raw, norm_cmd, "app_open", 0.93 if not res.error_code else 0.88,
                tool_name="open_application",
                tool_args=args,
                tool_group="window_app",
                defer_to_llm=False,
                correction_notes=notes,
            )

        return None
