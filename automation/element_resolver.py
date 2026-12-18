"""Generalized contextual & spatial UI/DOM element reference resolution (IRA 2.0 Phase 2).

Resolves natural references ('first', 'the second result', 'the button on the left',
'option at the bottom', 'the other one', 'currently selected item') across both
Windows UIA trees and Playwright DOM snapshots by distinguishing true visual spatial
ordering from raw accessibility/DOM order and refusing silent tie guessing.
"""
from __future__ import annotations

from difflib import SequenceMatcher
import re
from typing import Any, Dict, List, Optional, Tuple

_ORDINAL_MAP: Dict[str, int] = {
    "first": 1, "1st": 1, "1": 1,
    "second": 2, "2nd": 2, "2": 2,
    "third": 3, "3rd": 3, "3": 3,
    "fourth": 4, "4th": 4, "4": 4,
    "fifth": 5, "5th": 5, "5": 5,
    "sixth": 6, "6th": 6, "6": 6,
    "last": -1,
}

_CHROME_LABEL_NOISE = {
    "skip navigation", "home", "shorts", "subscriptions", "library", "history",
    "sign in", "log in", "menu", "search", "settings", "privacy", "terms",
    "back", "forward", "reload", "minimize", "maximize", "close",
}


def _elem_label(el: Dict[str, Any]) -> str:
    return str(el.get("name") or el.get("text") or el.get("aria_label") or el.get("placeholder") or el.get("value") or "").strip()


def _elem_rect(el: Dict[str, Any]) -> List[int]:
    r = el.get("rect") or []
    return list(r) if isinstance(r, (list, tuple)) and len(r) == 4 else []


def sort_visually(elements: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Orders visible elements top-to-bottom in row bands (~18px tolerance), then left-to-right."""
    def _key(el: Dict[str, Any]) -> Tuple[int, int, int]:
        r = _elem_rect(el)
        if len(r) == 4:
            row_band = int(r[1]) // 18
            return (0, row_band, int(r[0]))
        return (1, int(el.get("index", 9999)), 0)
    return sorted(elements, key=_key)


def filter_relevant_results(elements: List[Dict[str, Any]], *, source_type: str = "uia") -> List[Dict[str, Any]]:
    """Extracts probable search results / primary content items rather than header/nav chrome."""
    results: List[Dict[str, Any]] = []
    # Explicit semantic hints first (e.g., browser DOM search cards or video results)
    tagged = [el for el in elements if el.get("is_result")]
    if tagged:
        return sort_visually(tagged)

    for el in elements:
        if not el.get("is_visible", True):
            continue
        lbl = _elem_label(el)
        low = lbl.lower()
        if not lbl or low in _CHROME_LABEL_NOISE:
            continue
        r = _elem_rect(el)
        if len(r) == 4:
            w = r[2] - r[0]
            h = r[3] - r[1]
            if w <= 8 or h <= 8:
                continue
            # Ignore top chrome band unless very clearly flagged
            if r[1] < 85 and source_type == "dom":
                continue
        ctype = str(el.get("control_type") or el.get("tag") or el.get("role") or "").lower()
        href = str(el.get("href") or "").lower()
        if source_type == "dom":
            if ctype in ("a", "link", "button", "article") and (len(lbl.split()) >= 2 or "watch?v=" in href or len(lbl) >= 12):
                results.append(el)
        else:
            if ctype in ("listitem", "hyperlink", "custom", "group", "button") and (len(lbl.split()) >= 2 or len(lbl) >= 12):
                results.append(el)

    return sort_visually(results)


def resolve_element_reference(
    query: str,
    elements: List[Dict[str, Any]],
    *,
    source_type: str = "uia",
    working_memory: Optional[Any] = None,
) -> Dict[str, Any]:
    """Resolves natural-language UI/DOM references with spatial ranking and strict tie rejection."""
    raw = (query or "").strip()
    if not raw or not elements:
        return {"resolved": False, "error_code": "NOT_FOUND", "candidates": [], "message": "No accessible UI elements available to match."}

    low = " ".join(raw.lower().split())
    visible_pool = [e for e in elements if e.get("is_visible", True) and (_elem_label(e) or e.get("auto_id") or e.get("ref_id"))]
    if not visible_pool:
        return {"resolved": False, "error_code": "NOT_FOUND", "candidates": [], "message": "No visible labeled UI elements available."}

    # 1. Exact element_id / ref_id / automation_id match
    for e in visible_pool:
        eid = str(e.get("element_id") or e.get("ref_id") or "")
        aid = str(e.get("auto_id") or "")
        if eid and low == eid.lower():
            return {"resolved": True, "element": e, "strategy": "id_exact"}
        if aid and low == aid.lower():
            return {"resolved": True, "element": e, "strategy": "auto_id_exact"}

    # 2. Currently selected / focused reference ("currently selected item", "selected tab")
    if re.search(r"\b(?:currently\s+)?selected\b", low):
        selected = [e for e in visible_pool if e.get("is_selected")]
        if len(selected) == 1:
            return {"resolved": True, "element": selected[0], "strategy": "selected_state"}
        if len(selected) > 1:
            return {"resolved": False, "error_code": "AMBIGUOUS_TARGET", "candidates": selected[:5], "message": "Multiple selected items exist; please specify which one."}
        return {"resolved": False, "error_code": "NOT_FOUND", "candidates": [], "message": "No currently selected UI item found."}

    # 3. Contextual "the other one" against WorkingMemory's previous choice
    if re.fullmatch(r"(?:the\s+)?other(?:\s+one)?", low) and working_memory is not None:
        last_act = getattr(working_memory, "last_action", None) or {}
        prev_tgt = str((last_act.get("args") or {}).get("target") or "").lower()
        alts = [e for e in visible_pool if prev_tgt and prev_tgt not in _elem_label(e).lower()]
        if len(alts) == 1:
            return {"resolved": True, "element": alts[0], "strategy": "context_other"}
        if len(alts) >= 2:
            # Filter to interactive choices like cards/buttons/links
            interactive = [e for e in alts if str(e.get("control_type") or e.get("tag") or "").lower() in ("button", "listitem", "tabitem", "a", "link")]
            if len(interactive) == 1:
                return {"resolved": True, "element": interactive[0], "strategy": "context_other"}
            return {"resolved": False, "error_code": "AMBIGUOUS_TARGET", "candidates": (interactive or alts)[:5], "message": "Multiple alternative options are visible; which one do you want?"}

    # 4. Search result / list item ordinals ("the second result", "open first video")
    is_result_query = any(w in low for w in ("result", "video", "link", "listing", "article", "search item"))
    ord_found: Optional[int] = None
    for tok in re.findall(r"[a-z0-9]+", low):
        if tok in _ORDINAL_MAP:
            ord_found = _ORDINAL_MAP[tok]
            break

    # Check requested control type constraint (e.g., "button", "tab", "input", "checkbox", "link")
    type_filter: Tuple[str, ...] = ()
    if "button" in low:
        type_filter = ("button", "splitbutton")
    elif "tab" in low:
        type_filter = ("tabitem", "tab")
    elif any(w in low for w in ("text field", "input", "search box", "search field", "textbox", "box")):
        type_filter = ("edit", "combobox", "document", "input", "textarea")
    elif "checkbox" in low:
        type_filter = ("checkbox",)
    elif "dropdown" in low or "combo" in low:
        type_filter = ("combobox", "select")
    elif "link" in low or "result" in low or "video" in low:
        type_filter = ("hyperlink", "a", "link", "listitem", "custom")

    pool = list(visible_pool)
    if type_filter:
        sub = [e for e in pool if str(e.get("control_type") or e.get("tag") or e.get("role") or "").lower() in type_filter]
        if sub:
            pool = sub

    # 5. Spatial position filtering ("on the left", "on the right", "at the bottom", "at the top")
    spatial_cues = [
        cue for cue in ("on the left", "leftmost", "left side", "on the right", "rightmost", "right side", "at the bottom", "bottom", "at the top", "top")
        if cue in low
    ]
    rected = [e for e in pool if len(_elem_rect(e)) == 4]
    if spatial_cues and rected:
        if any(c in low for c in ("on the left", "leftmost", "left side")):
            ranked = sorted(rected, key=lambda e: (_elem_rect(e)[0], _elem_rect(e)[1]))
            return {"resolved": True, "element": ranked[0], "strategy": "spatial_left"}
        if any(c in low for c in ("on the right", "rightmost", "right side")):
            ranked = sorted(rected, key=lambda e: (-_elem_rect(e)[2], _elem_rect(e)[1]))
            return {"resolved": True, "element": ranked[0], "strategy": "spatial_right"}
        if any(c in low for c in ("at the bottom", "bottommost", "bottom")):
            ranked = sorted(rected, key=lambda e: (-_elem_rect(e)[3], _elem_rect(e)[0]))
            return {"resolved": True, "element": ranked[0], "strategy": "spatial_bottom"}
        if any(c in low for c in ("at the top", "topmost")):
            ranked = sorted(rected, key=lambda e: (_elem_rect(e)[1], _elem_rect(e)[0]))
            return {"resolved": True, "element": ranked[0], "strategy": "spatial_top"}

    # 6. Visual-order ordinal resolution (distinguishing search results vs generic items!)
    if ord_found is not None:
        if is_result_query:
            ordered_results = filter_relevant_results(visible_pool, source_type=source_type)
            if not ordered_results:
                ordered_results = sort_visually(pool)
        else:
            ordered_results = sort_visually(pool)

        if not ordered_results:
            return {"resolved": False, "error_code": "NOT_FOUND", "candidates": [], "message": "No matching visual items available for ordinal selection."}
        if ord_found == -1:
            return {"resolved": True, "element": ordered_results[-1], "strategy": "visual_ordinal_last"}
        if 1 <= ord_found <= len(ordered_results):
            return {"resolved": True, "element": ordered_results[ord_found - 1], "strategy": f"visual_ordinal_{ord_found}"}
        return {"resolved": False, "error_code": "NOT_FOUND", "candidates": ordered_results[:5], "message": f"Only {len(ordered_results)} matching item(s) visible; ordinal #{ord_found} out of range."}

    # 7. Label cleaning + Exact -> Substring -> Fuzzy matching (never guessing ties!)
    cleaned_label = re.sub(r"^(?:click|select|press|open|choose|check|toggle|expand|focus|hit|tap)\s+", "", low)
    cleaned_label = re.sub(r"\b(?:the|button|item|option|field|box|tab|link|menu|card)\b", " ", cleaned_label)
    cleaned_label = " ".join(cleaned_label.split())
    q = cleaned_label or low

    exact = [e for e in pool if _elem_label(e).lower() == q]
    if len(exact) == 1:
        return {"resolved": True, "element": exact[0], "strategy": "label_exact"}
    if len(exact) > 1:
        return {"resolved": False, "error_code": "AMBIGUOUS_TARGET", "candidates": sort_visually(exact)[:5], "message": f"Multiple UI elements are named '{_elem_label(exact[0])}'. Which one did you mean?"}

    substr = [e for e in pool if q and q in _elem_label(e).lower()]
    if len(substr) == 1:
        return {"resolved": True, "element": substr[0], "strategy": "label_substring"}
    if len(substr) > 1:
        # Check if one starts cleanly with exact phrase vs others
        starts = [e for e in substr if _elem_label(e).lower().startswith(q)]
        if len(starts) == 1:
            return {"resolved": True, "element": starts[0], "strategy": "label_prefix"}
        return {"resolved": False, "error_code": "AMBIGUOUS_TARGET", "candidates": sort_visually(substr)[:5], "message": f"Multiple UI elements matched '{q}': {', '.join(_elem_label(c) for c in substr[:4])}. Which one?"}

    scored: List[Tuple[float, Dict[str, Any]]] = []
    for e in pool:
        lbl = _elem_label(e).lower()
        if not lbl:
            continue
        ratio = SequenceMatcher(None, q, lbl).ratio()
        if ratio >= 0.72:
            scored.append((ratio, e))
    if scored:
        scored.sort(key=lambda item: item[0], reverse=True)
        if len(scored) == 1 or (scored[0][0] - scored[1][0]) >= 0.14:
            return {"resolved": True, "element": scored[0][1], "strategy": "label_fuzzy"}
        cands = [e for _, e in scored[:4]]
        return {"resolved": False, "error_code": "AMBIGUOUS_TARGET", "candidates": cands, "message": f"Multiple UI controls closely matched '{q}': {', '.join(_elem_label(c) for c in cands)}. Which one?"}

    return {"resolved": False, "error_code": "NOT_FOUND", "candidates": [], "message": f"Could not find UI control matching '{raw}'."}
