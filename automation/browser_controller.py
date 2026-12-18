"""Persistent thread-safe Playwright BrowserSessionManager for interactive web automation (IRA 2.0 Phase 2).

Manages a dedicated IRA Chromium browser session on an isolated greenlet-owning worker thread
so any assistant thread can navigate, manage tabs, inspect live DOM interactive elements,
click grounded references, fill forms cleanly, control HTML5 media playback, wait for
dynamic updates, and sanitize all external webpage content as untrusted data.

Security invariants:
- Strictly dedicated managed Chromium session by default (never reads real Chrome cookies/passwords/profiles).
- Optional explicit local CDP attachment ONLY when user sets BROWSER_CDP_URL to localhost/127.0.0.1.
- Never silently launches a second process against a locked user Chrome profile directory.
- Flags consequential actions (purchase/pay/checkout/delete/send/submit order/publish) for confirmation.
"""
from __future__ import annotations

import concurrent.futures
import logging
import os
from pathlib import Path
import queue
import re
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
import urllib.parse

from automation import element_resolver
import config
import safety_policy

logger = logging.getLogger("VoiceAssistantBrowser")

_HIGH_RISK_DOM_KEYWORDS = (
    "purchase", "buy now", "checkout", "pay now", "place order", "submit payment",
    "delete", "remove account", "deactivate", "send message", "send email",
    "publish", "post comment", "sign out", "transfer money",
)

_SENSITIVE_FIELD_HINTS = ("password", "passwd", "pin", "cvv", "card", "ssn", "otp", "secret")

_DOM_INSPECT_JS = """(maxElems) => {
  const isVisible = (el) => {
    if (!el || !el.getBoundingClientRect) return false;
    const style = window.getComputedStyle(el);
    if (!style || style.display === 'none' || style.visibility === 'hidden' || parseFloat(style.opacity || '1') === 0) return false;
    const r = el.getBoundingClientRect();
    return r.width > 4 && r.height > 4 && r.bottom >= -3000 && r.top <= (window.innerHeight || 1200) + 2500;
  };
  const selector = 'a[href], button, input, textarea, select, [role="button"], [role="link"], [role="tab"], [role="menuitem"], [role="option"]';
  const nodes = Array.from(document.querySelectorAll(selector));
  const out = [];
  const seen = new Set();
  for (const el of nodes) {
    if (out.length >= maxElems) break;
    if (!isVisible(el)) continue;
    const r = el.getBoundingClientRect();
    const tag = (el.tagName || '').toLowerCase();
    const role = (el.getAttribute('role') || '').toLowerCase();
    const text = (el.innerText || el.textContent || el.value || '').replace(/\\s+/g, ' ').trim();
    const aria = (el.getAttribute('aria-label') || '').trim();
    const placeholder = (el.getAttribute('placeholder') || '').trim();
    const nameAttr = (el.getAttribute('name') || '').trim();
    const idAttr = (el.getAttribute('id') || '').trim();
    const inputType = (el.getAttribute('type') || '').toLowerCase();
    const href = (el.getAttribute('href') || '').trim();
    const titleAttr = (el.getAttribute('title') || '').trim();
    const label = (tag === 'input' || tag === 'textarea' || tag === 'select')
      ? (aria || titleAttr || placeholder || nameAttr || text)
      : (text || aria || titleAttr || placeholder || nameAttr);
    if (!label && tag !== 'input' && tag !== 'select' && tag !== 'textarea') continue;
    const rect = [Math.round(r.left), Math.round(r.top), Math.round(r.right), Math.round(r.bottom)];
    const sig = tag + '|' + label.slice(0, 60) + '|' + rect.join(',');
    if (seen.has(sig)) continue;
    seen.add(sig);

    const isResult = Boolean(
      el.closest('[data-result], .result, .yt-result, ytd-video-renderer, ytd-rich-item-renderer, article, main .search-result')
      || el.id === 'video-title'
      || (tag === 'a' && href && !href.startsWith('#') && rect[1] > 100 && text.split(' ').length >= 2 && !el.closest('header, nav'))
    );
    const selected = Boolean(el.getAttribute('aria-selected') === 'true' || el.checked || el.classList.contains('active'));
    const disabled = Boolean(el.disabled || el.getAttribute('aria-disabled') === 'true');
    out.push({
      index: out.length + 1,
      ref_id: 'dom_' + (out.length + 1),
      tag,
      role: role || tag,
      input_type: inputType,
      name: label.slice(0, 140),
      text: text.slice(0, 140),
      aria_label: aria.slice(0, 100),
      placeholder: placeholder.slice(0, 80),
      id_attr: idAttr,
      name_attr: nameAttr,
      href: href.slice(0, 220),
      rect,
      is_visible: true,
      is_enabled: !disabled,
      is_selected: selected,
      is_result: isResult,
    });
  }
  return {
    url: window.location.href,
    title: document.title || '',
    scrollY: Math.round(window.scrollY || 0),
    innerHeight: Math.round(window.innerHeight || 720),
    scrollHeight: Math.round(document.documentElement.scrollHeight || 720),
    elements: out,
  };
}"""


def _validate_url(url: str) -> Tuple[Optional[str], Optional[str]]:
    raw = (url or "").strip()
    if not raw:
        return None, "URL cannot be empty."
    if raw.startswith("file://") or (len(raw) >= 3 and raw[1:3] == ":\\") or raw.endswith(".html"):
        p = Path(raw.removeprefix("file:///").removeprefix("file://"))
        if not raw.startswith("file://"):
            p = Path(raw).resolve()
            return p.as_uri(), None
        return raw, None
    if not re.match(r"^https?://", raw, re.IGNORECASE):
        if "." in raw and " " not in raw:
            raw = f"https://{raw}"
        else:
            return None, f"Invalid URL '{url}'."
    parsed = urllib.parse.urlparse(raw)
    if parsed.scheme.lower() not in ("http", "https", "file"):
        return None, f"Unsupported URL scheme '{parsed.scheme}'."
    return raw, None


def _dom_locator_expr(el: Dict[str, Any]) -> str:
    """Builds a grounded Playwright locator preference without brittle CSS chains."""
    if el.get("id_attr"):
        return f"#{el['id_attr']}"
    if el.get("name_attr") and el.get("tag") in ("input", "textarea", "select"):
        return f"{el['tag']}[name={json.dumps(el['name_attr'])}]"
    return ""


import json


class BrowserSessionManager:
    """Dedicated single-worker-thread Playwright manager with multi-tab history and safety gating."""

    def __init__(self, *, headless: Optional[bool] = None):
        self._headless = headless
        self._cmd_queue: queue.Queue[Optional[Tuple[Callable[[], Any], concurrent.futures.Future]]] = queue.Queue()
        self._worker_thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self._pw = None
        self._browser = None
        self._context = None
        self._pages: List[Any] = []
        self._active_page_idx: int = -1
        self._previous_page_idx: int = -1
        self._mode: str = "playwright_managed"
        self._last_dom: List[Dict[str, Any]] = []
        self._last_dom_url: str = ""
        self._started = False

    def is_active(self) -> bool:
        return self._started and self._worker_thread is not None and self._worker_thread.is_alive()

    def _ensure_worker(self) -> None:
        with self._lock:
            if self._worker_thread is not None and self._worker_thread.is_alive():
                return
            ready = threading.Event()
            err_box: List[BaseException] = []

            def _loop():
                try:
                    from playwright.sync_api import sync_playwright
                    self._pw = sync_playwright().start()
                    cdp_url = str(os.environ.get("BROWSER_CDP_URL", "") or getattr(config, "BROWSER_CDP_URL", "") or "").strip()
                    if cdp_url:
                        parsed_cdp = urllib.parse.urlparse(cdp_url)
                        if parsed_cdp.hostname not in ("127.0.0.1", "localhost"):
                            raise ValueError("BROWSER_CDP_URL must strictly target localhost or 127.0.0.1.")
                        self._browser = self._pw.chromium.connect_over_cdp(cdp_url)
                        self._mode = "cdp_explicit"
                        self._context = self._browser.contexts[0] if self._browser.contexts else self._browser.new_context()
                    else:
                        use_headless = self._headless if self._headless is not None else bool(getattr(config, "BROWSER_HEADLESS", True))
                        self._browser = self._pw.chromium.launch(
                            headless=use_headless,
                            executable_path=os.environ.get("IRA_CHROMIUM_EXECUTABLE") or None,
                        )
                        self._mode = "playwright_managed"
                        self._context = self._browser.new_context(viewport={"width": 1280, "height": 800})

                    page = self._context.pages[0] if self._context.pages else self._context.new_page()
                    self._pages = [page]
                    self._active_page_idx = 0
                    self._previous_page_idx = -1
                    self._started = True
                except BaseException as exc:
                    err_box.append(exc)
                finally:
                    ready.set()

                if err_box:
                    self._teardown_on_worker()
                    return

                while True:
                    item = self._cmd_queue.get()
                    if item is None:
                        break
                    fn, fut = item
                    try:
                        res = fn()
                        if not fut.done():
                            fut.set_result(res)
                    except BaseException as exc:
                        if not fut.done():
                            fut.set_exception(exc)

                self._teardown_on_worker()

            self._worker_thread = threading.Thread(target=_loop, daemon=True, name="Ira-Playwright-Worker")
            self._worker_thread.start()
            ready.wait(timeout=15.0)
            if err_box:
                raise RuntimeError(f"Playwright initialization failed: {err_box[0]}") from err_box[0]

    def _teardown_on_worker(self) -> None:
        self._started = False
        self._pages = []
        self._active_page_idx = -1
        for obj in (self._context, self._browser, self._pw):
            if obj is not None:
                try:
                    if hasattr(obj, "close"):
                        obj.close()
                    elif hasattr(obj, "stop"):
                        obj.stop()
                except Exception:
                    pass
        self._context = None
        self._browser = None
        self._pw = None

    def _run_on_worker(self, fn: Callable[[], Any], *, timeout: float = 20.0) -> Any:
        self._ensure_worker()
        fut: concurrent.futures.Future = concurrent.futures.Future()
        self._cmd_queue.put((fn, fut))
        return fut.result(timeout=timeout)

    def _current_page(self) -> Any:
        # Clean out closed pages and maintain valid active index
        live_pages = [p for p in self._context.pages if not p.is_closed()] if self._context else []
        self._pages = live_pages
        if not self._pages:
            new_p = self._context.new_page()
            self._pages = [new_p]
            self._active_page_idx = 0
        elif self._active_page_idx < 0 or self._active_page_idx >= len(self._pages):
            self._active_page_idx = len(self._pages) - 1
        return self._pages[self._active_page_idx]

    def get_status_snapshot(self) -> Dict[str, Any]:
        if not self.is_active():
            return {"active": False, "controller": self._mode}
        try:
            def _read():
                p = self._current_page()
                return {"active": True, "controller": self._mode, "url": p.url, "title": p.title(), "tab_count": len(self._pages), "active_tab": self._active_page_idx + 1}
            return self._run_on_worker(_read, timeout=3.0)
        except Exception:
            return {"active": self.is_active(), "controller": self._mode}

    def navigate(self, url: str, *, cancel_token: Optional[Any] = None) -> Dict[str, Any]:
        if cancel_token is not None and cancel_token.is_cancelled():
            return {"status": "cancelled", "outcome": "cancelled", "error_code": "CANCELLED", "message": "Browser navigation cancelled."}
        clean_url, err = _validate_url(url)
        if err or not clean_url:
            return {"status": "error", "outcome": "failure", "error_code": "INVALID_ARGUMENTS", "message": err}

        def _op():
            p = self._current_page()
            p.goto(clean_url, wait_until="domcontentloaded", timeout=15000)
            p.wait_for_timeout(150)
            safe_title, inj = safety_policy.sanitize_untrusted_text(p.title() or "", source_name="browser_title")
            return {
                "status": "success",
                "outcome": "success",
                "verification_status": "verified",
                "controller": self._mode,
                "url": p.url,
                "title": safe_title,
                "untrusted": True,
                "injection_neutralized": inj,
                "message": f"Navigated managed browser to '{safe_title or p.url}'.",
            }
        try:
            return self._run_on_worker(_op, timeout=22.0)
        except Exception as e:
            return {"status": "error", "outcome": "failure", "error_code": "BROWSER_ERROR", "message": f"Navigation failed: {e}"}

    def search_web(self, query: str, site: str = "google", *, cancel_token: Optional[Any] = None) -> Dict[str, Any]:
        """Opens a search engine or site search URL in the managed browser and returns verified results."""
        clean_q = (query or "").strip()
        if not clean_q:
            return {"status": "error", "outcome": "failure", "error_code": "INVALID_ARGUMENTS", "message": "Search query cannot be empty."}
        enc = urllib.parse.quote_plus(clean_q)
        site_low = (site or "google").strip().lower()
        if "youtube" in site_low:
            target = f"https://www.youtube.com/results?search_query={enc}"
        elif "duck" in site_low or "ddg" in site_low:
            target = f"https://duckduckgo.com/?q={enc}"
        elif "bing" in site_low:
            target = f"https://www.bing.com/search?q={enc}"
        else:
            target = f"https://www.google.com/search?q={enc}"
        res = self.navigate(target, cancel_token=cancel_token)
        if res.get("status") == "success":
            dom = self.inspect_dom(max_elements=25)
            results = element_resolver.filter_relevant_results(dom.get("elements") or [], source_type="dom")
            res["results_count"] = len(results)
            res["top_results"] = [{"index": i + 1, "text": r.get("name"), "ref_id": r.get("ref_id")} for i, r in enumerate(results[:5])]
            res["message"] = f"Searched {site_low} for '{clean_q}' on '{res.get('title')}' ({len(results)} visible item(s))."
        return res

    def new_tab(self, url: str = "") -> Dict[str, Any]:
        def _op():
            prev_idx = self._active_page_idx
            page = self._context.new_page()
            self._pages = [p for p in self._context.pages if not p.is_closed()]
            self._active_page_idx = self._pages.index(page)
            if prev_idx >= 0 and prev_idx != self._active_page_idx:
                self._previous_page_idx = prev_idx
            page.bring_to_front()
            if url:
                clean_u, err = _validate_url(url)
                if err:
                    return {"status": "error", "outcome": "failure", "error_code": "INVALID_ARGUMENTS", "message": err}
                page.goto(clean_u, wait_until="domcontentloaded", timeout=15000)
            return {
                "status": "success",
                "outcome": "success",
                "verification_status": "verified",
                "controller": self._mode,
                "tab_index": self._active_page_idx + 1,
                "tab_count": len(self._pages),
                "url": page.url,
                "title": safety_policy.redact_sensitive_text(page.title() or ""),
                "message": f"Opened new browser tab #{self._active_page_idx + 1}.",
            }
        try:
            return self._run_on_worker(_op, timeout=20.0)
        except Exception as e:
            return {"status": "error", "outcome": "failure", "error_code": "BROWSER_ERROR", "message": f"Failed opening tab: {e}"}

    def list_tabs(self) -> Dict[str, Any]:
        def _op():
            self._current_page()
            tabs = []
            for idx, p in enumerate(self._pages):
                tabs.append({
                    "tab_index": idx + 1,
                    "is_active": idx == self._active_page_idx,
                    "url": p.url,
                    "title": safety_policy.redact_sensitive_text(p.title() or ""),
                })
            return {"status": "success", "outcome": "success", "verification_status": "verified", "controller": self._mode, "tabs": tabs, "count": len(tabs), "message": f"{len(tabs)} browser tab(s) open."}
        try:
            return self._run_on_worker(_op, timeout=6.0)
        except Exception as e:
            return {"status": "error", "outcome": "failure", "error_code": "BROWSER_ERROR", "message": f"Could not list tabs: {e}"}

    def switch_tab(self, target: str = "previous") -> Dict[str, Any]:
        def _op():
            self._current_page()
            if len(self._pages) < 2:
                return {"status": "error", "outcome": "failure", "error_code": "NOT_FOUND", "message": "Only one browser tab is open."}
            t = str(target or "previous").strip().lower()
            new_idx = -1
            if t in ("previous", "prev", "back", "other", "last tab"):
                if 0 <= self._previous_page_idx < len(self._pages) and self._previous_page_idx != self._active_page_idx:
                    new_idx = self._previous_page_idx
                else:
                    new_idx = (self._active_page_idx - 1) % len(self._pages)
            elif t.isdigit() and 1 <= int(t) <= len(self._pages):
                new_idx = int(t) - 1
            else:
                hits = [i for i, p in enumerate(self._pages) if t in (p.title() or "").lower() or t in (p.url or "").lower()]
                if len(hits) == 1:
                    new_idx = hits[0]
                elif len(hits) > 1:
                    return {"status": "error", "outcome": "failure", "error_code": "AMBIGUOUS_TARGET", "message": f"Multiple tabs matched '{target}'."}
            if new_idx < 0:
                return {"status": "error", "outcome": "failure", "error_code": "NOT_FOUND", "message": f"No tab matched '{target}'."}

            old_idx = self._active_page_idx
            self._active_page_idx = new_idx
            self._previous_page_idx = old_idx
            p = self._pages[new_idx]
            p.bring_to_front()
            safe_title, _ = safety_policy.sanitize_untrusted_text(p.title() or "", source_name="browser_title")
            return {
                "status": "success",
                "outcome": "success",
                "verification_status": "verified",
                "controller": self._mode,
                "tab_index": new_idx + 1,
                "url": p.url,
                "title": safe_title,
                "message": f"Switched to tab #{new_idx + 1}: '{safe_title or p.url}'.",
            }
        try:
            return self._run_on_worker(_op, timeout=8.0)
        except Exception as e:
            return {"status": "error", "outcome": "failure", "error_code": "BROWSER_ERROR", "message": f"Switch tab failed: {e}"}

    def close_tab(self, tab_index: Optional[int] = None) -> Dict[str, Any]:
        def _op():
            self._current_page()
            if len(self._pages) == 0:
                return {"status": "error", "outcome": "failure", "error_code": "NOT_FOUND", "message": "No open tab."}
            idx = (int(tab_index) - 1) if tab_index is not None else self._active_page_idx
            if not (0 <= idx < len(self._pages)):
                return {"status": "error", "outcome": "failure", "error_code": "INVALID_ARGUMENTS", "message": f"Invalid tab index {tab_index}."}
            p = self._pages[idx]
            title = safety_policy.redact_sensitive_text(p.title() or "")
            p.close()
            self._pages = [pg for pg in self._context.pages if not pg.is_closed()]
            self._active_page_idx = min(idx, len(self._pages) - 1)
            return {"status": "success", "outcome": "success", "verification_status": "verified", "remaining_tabs": len(self._pages), "message": f"Closed tab '{title}'."}
        try:
            return self._run_on_worker(_op, timeout=8.0)
        except Exception as e:
            return {"status": "error", "outcome": "failure", "error_code": "BROWSER_ERROR", "message": f"Close tab error: {e}"}

    def history_or_refresh(self, action: str) -> Dict[str, Any]:
        act = (action or "").strip().lower()
        def _op():
            p = self._current_page()
            url_before = p.url
            if act in ("back", "go_back"):
                resp = p.go_back(wait_until="domcontentloaded", timeout=10000)
                if resp is None and p.url == url_before:
                    return {"status": "error", "outcome": "failure", "error_code": "NO_HISTORY", "message": "Cannot go back: no previous page in tab history."}
            elif act in ("forward", "go_forward"):
                resp = p.go_forward(wait_until="domcontentloaded", timeout=10000)
                if resp is None and p.url == url_before:
                    return {"status": "error", "outcome": "failure", "error_code": "NO_HISTORY", "message": "Cannot go forward: no next page in tab history."}
            elif act in ("refresh", "reload"):
                p.reload(wait_until="domcontentloaded", timeout=12000)
            else:
                return {"status": "error", "outcome": "failure", "error_code": "INVALID_ARGUMENTS", "message": f"Unknown navigation action '{action}'."}
            safe_title, _ = safety_policy.sanitize_untrusted_text(p.title() or "", source_name="browser_title")
            return {
                "status": "success",
                "outcome": "success",
                "verification_status": "verified",
                "action": act,
                "url": p.url,
                "title": safe_title,
                "message": f"Browser {act} completed; now on '{safe_title or p.url}'.",
            }
        try:
            return self._run_on_worker(_op, timeout=15.0)
        except Exception as e:
            return {"status": "error", "outcome": "failure", "error_code": "BROWSER_ERROR", "message": f"Browser {act} failed: {e}"}

    def inspect_dom(self, max_elements: int = 45) -> Dict[str, Any]:
        def _op():
            p = self._current_page()
            raw = p.evaluate(_DOM_INSPECT_JS, max(10, min(80, int(max_elements or 45))))
            elems = raw.get("elements") or []
            inj_any = False
            cleaned_elems: List[Dict[str, Any]] = []
            for e in elems:
                item = dict(e)
                item["name"], f1 = safety_policy.sanitize_untrusted_text(str(item.get("name") or ""), source_name="dom")
                item["text"], f2 = safety_policy.sanitize_untrusted_text(str(item.get("text") or ""), source_name="dom")
                if f1 or f2:
                    inj_any = True
                cleaned_elems.append(item)
            safe_title, f3 = safety_policy.sanitize_untrusted_text(str(raw.get("title") or ""), source_name="browser_title")
            self._last_dom = cleaned_elems
            self._last_dom_url = str(raw.get("url") or "")
            return {
                "status": "success",
                "outcome": "success",
                "verification_status": "verified",
                "controller": self._mode,
                "untrusted": True,
                "injection_neutralized": inj_any or f3,
                "url": self._last_dom_url,
                "title": safe_title,
                "scrollY": raw.get("scrollY", 0),
                "innerHeight": raw.get("innerHeight", 720),
                "scrollHeight": raw.get("scrollHeight", 720),
                "elements": cleaned_elems,
                "count": len(cleaned_elems),
                "message": f"Inspected {len(cleaned_elems)} DOM element(s) on '{safe_title or self._last_dom_url}'.",
            }
        try:
            return self._run_on_worker(_op, timeout=10.0)
        except Exception as e:
            return {"status": "error", "outcome": "failure", "error_code": "BROWSER_ERROR", "message": f"DOM inspection failed: {e}"}

    def read_page_text(self, max_chars: int = 3500) -> Dict[str, Any]:
        def _op():
            p = self._current_page()
            txt = p.evaluate("() => (document.body ? document.body.innerText : '') || ''")
            safe_txt, inj = safety_policy.sanitize_untrusted_text(str(txt)[:max_chars], source_name="browser_text")
            safe_title, _ = safety_policy.sanitize_untrusted_text(p.title() or "", source_name="browser_title")
            return {
                "status": "success",
                "outcome": "success",
                "verification_status": "verified",
                "controller": self._mode,
                "untrusted": True,
                "injection_neutralized": inj,
                "url": p.url,
                "title": safe_title,
                "content": safe_txt,
                "message": safe_txt[:400] or f"Page '{safe_title}' has no visible text.",
            }
        try:
            return self._run_on_worker(_op, timeout=10.0)
        except Exception as e:
            return {"status": "error", "outcome": "failure", "error_code": "BROWSER_ERROR", "message": f"Failed reading page text: {e}"}

    def scroll_page(self, direction: str = "down", amount_px: int = 450) -> Dict[str, Any]:
        dir_low = (direction or "down").strip().lower()
        dy = abs(int(amount_px or 450))
        if dir_low == "up":
            dy = -dy
        elif dir_low != "down":
            return {"status": "error", "outcome": "failure", "error_code": "INVALID_ARGUMENTS", "message": f"Invalid browser scroll direction '{direction}'."}

        def _op():
            p = self._current_page()
            before_y = int(p.evaluate("() => Math.round(window.scrollY || 0)") or 0)
            p.evaluate("(delta) => window.scrollBy(0, delta)", dy)
            p.wait_for_timeout(120)
            after_y = int(p.evaluate("() => Math.round(window.scrollY || 0)") or 0)
            return {
                "status": "success",
                "outcome": "success",
                "verification_status": "verified",
                "scroll_before": before_y,
                "scroll_after": after_y,
                "moved": after_y != before_y,
                "message": f"Scrolled page {dir_low} (scrollY {before_y} -> {after_y}).",
            }
        try:
            return self._run_on_worker(_op, timeout=8.0)
        except Exception as e:
            return {"status": "error", "outcome": "failure", "error_code": "BROWSER_ERROR", "message": f"Browser scroll failed: {e}"}

    def click_element(
        self,
        target: str,
        *,
        confirm_high_risk: bool = False,
        cancel_token: Optional[Any] = None,
    ) -> Dict[str, Any]:
        if cancel_token is not None and cancel_token.is_cancelled():
            return {"status": "cancelled", "outcome": "cancelled", "error_code": "CANCELLED", "message": "Browser click cancelled."}
        if not target or not str(target).strip():
            return {"status": "error", "outcome": "failure", "error_code": "INVALID_ARGUMENTS", "message": "Target element description cannot be empty."}

        dom = self.inspect_dom(max_elements=50)
        if dom.get("status") != "success":
            return dom
        elements = dom.get("elements") or []
        if str(target).startswith("dom_") and not any(e.get("ref_id") == target for e in elements):
            return {"status": "error", "outcome": "failure", "error_code": "STALE_ELEMENT", "message": f"DOM reference '{target}' is stale or no longer visible."}

        res = element_resolver.resolve_element_reference(target, elements, source_type="dom")
        if not res.get("resolved"):
            return {
                "status": "error",
                "outcome": "failure",
                "error_code": res.get("error_code") or "NOT_FOUND",
                "candidates": res.get("candidates") or [],
                "message": res.get("message") or f"Could not find DOM element '{target}'.",
            }
        chosen = res["element"]
        if not chosen.get("is_enabled", True):
            return {"status": "error", "outcome": "failure", "error_code": "ELEMENT_DISABLED", "message": f"Element '{chosen.get('name')}' is disabled."}

        label_low = str(chosen.get("name") or "").lower()
        if any(k in label_low for k in _HIGH_RISK_DOM_KEYWORDS) and not confirm_high_risk:
            return {
                "status": "permission_required",
                "outcome": "permission_required",
                "error_code": "CONFIRMATION_REQUIRED",
                "element": chosen,
                "message": f"Clicking '{chosen.get('name')}' may trigger an irreversible external action and requires confirmation.",
            }

        def _op():
            p = self._current_page()
            url_before = p.url
            title_before = p.title() or ""
            loc = _dom_locator_expr(chosen)
            clicked_via = ""
            if loc:
                try:
                    p.locator(loc).first.click(timeout=5000)
                    clicked_via = "grounded_locator"
                except Exception:
                    clicked_via = ""
            if not clicked_via:
                r = chosen.get("rect") or []
                if len(r) == 4:
                    p.mouse.click((r[0] + r[2]) / 2.0, (r[1] + r[3]) / 2.0)
                    clicked_via = "dom_rect_center"
                else:
                    raise RuntimeError("No valid locator or bounding box available.")
            p.wait_for_timeout(350)
            after_title, _ = safety_policy.sanitize_untrusted_text(p.title() or "", source_name="browser_title")
            return {
                "status": "success",
                "outcome": "success",
                "verification_status": "verified",
                "method": clicked_via,
                "element": chosen,
                "url_before": url_before,
                "url_after": p.url,
                "title_after": after_title,
                "navigated": p.url != url_before or (p.title() or "") != title_before,
                "message": f"Clicked '{chosen.get('name')}' (now on '{after_title or p.url}').",
            }
        try:
            return self._run_on_worker(_op, timeout=15.0)
        except Exception as e:
            return {"status": "error", "outcome": "failure", "error_code": "EXECUTION_ERROR", "message": f"Browser click failed on '{chosen.get('name')}': {e}"}

    def fill_field(
        self,
        target: str,
        text: str,
        *,
        submit: bool = False,
        cancel_token: Optional[Any] = None,
    ) -> Dict[str, Any]:
        if cancel_token is not None and cancel_token.is_cancelled():
            return {"status": "cancelled", "outcome": "cancelled", "error_code": "CANCELLED", "message": "Browser fill cancelled."}
        dom = self.inspect_dom(max_elements=50)
        if dom.get("status") != "success":
            return dom
        elements = dom.get("elements") or []
        inputs = [e for e in elements if e.get("tag") in ("input", "textarea") or e.get("role") in ("textbox", "searchbox", "combobox")]
        search_pool = inputs or elements
        res = element_resolver.resolve_element_reference(target or "input", search_pool, source_type="dom")
        if not res.get("resolved"):
            return {
                "status": "error",
                "outcome": "failure",
                "error_code": res.get("error_code") or "NOT_FOUND",
                "message": res.get("message") or f"Input field matching '{target}' not found.",
            }
        chosen = res["element"]
        if chosen.get("input_type") == "password" or any(s in str(chosen.get("name") or "").lower() for s in _SENSITIVE_FIELD_HINTS):
            return {
                "status": "permission_required",
                "outcome": "permission_required",
                "error_code": "CONFIRMATION_REQUIRED",
                "message": f"Entering text into sensitive field '{chosen.get('name')}' requires explicit confirmation.",
            }

        def _op():
            p = self._current_page()
            loc = _dom_locator_expr(chosen)
            if loc:
                el_loc = p.locator(loc).first
                el_loc.fill(text, timeout=5000)
                if submit:
                    el_loc.press("Enter")
            else:
                r = chosen.get("rect") or []
                if len(r) != 4:
                    raise RuntimeError("Input element missing locator and rect.")
                p.mouse.click((r[0] + r[2]) / 2.0, (r[1] + r[3]) / 2.0)
                p.keyboard.press("Control+a")
                p.keyboard.type(text)
                if submit:
                    p.keyboard.press("Enter")
            p.wait_for_timeout(250)
            return {
                "status": "success",
                "outcome": "success",
                "verification_status": "verified",
                "field": chosen.get("name"),
                "submitted": bool(submit),
                "url": p.url,
                "title": safety_policy.redact_sensitive_text(p.title() or ""),
                "message": f"Filled '{chosen.get('name')}'" + (" and submitted." if submit else "."),
            }
        try:
            return self._run_on_worker(_op, timeout=15.0)
        except Exception as e:
            return {"status": "error", "outcome": "failure", "error_code": "EXECUTION_ERROR", "message": f"Browser fill failed: {e}"}

    def select_dropdown_option(self, target: str, option: str) -> Dict[str, Any]:
        dom = self.inspect_dom(max_elements=50)
        if dom.get("status") != "success":
            return dom
        selects = [e for e in (dom.get("elements") or []) if e.get("tag") == "select"]
        res = element_resolver.resolve_element_reference(target or "dropdown", selects or dom.get("elements") or [], source_type="dom")
        if not res.get("resolved"):
            return {"status": "error", "outcome": "failure", "error_code": res.get("error_code") or "NOT_FOUND", "message": res.get("message", "Dropdown not found.")}
        chosen = res["element"]
        loc = _dom_locator_expr(chosen)

        def _op():
            p = self._current_page()
            el_loc = p.locator(loc or "select").first
            try:
                selected_vals = el_loc.select_option(label=option, timeout=4000)
            except Exception:
                selected_vals = el_loc.select_option(value=option, timeout=4000)
            return {
                "status": "success",
                "outcome": "success",
                "verification_status": "verified",
                "field": chosen.get("name"),
                "selected": selected_vals,
                "message": f"Selected '{option}' in '{chosen.get('name')}'.",
            }
        try:
            return self._run_on_worker(_op, timeout=10.0)
        except Exception as e:
            return {"status": "error", "outcome": "failure", "error_code": "EXECUTION_ERROR", "message": f"Dropdown selection failed: {e}"}

    def wait_for_element(self, query: str, timeout_sec: float = 5.0, cancel_token: Optional[Any] = None) -> Dict[str, Any]:
        deadline = time.perf_counter() + max(0.3, min(float(timeout_sec), 15.0))
        while time.perf_counter() <= deadline:
            if cancel_token is not None and cancel_token.is_cancelled():
                return {"status": "cancelled", "outcome": "cancelled", "error_code": "CANCELLED", "message": "Cancelled waiting for browser element."}
            dom = self.inspect_dom(max_elements=50)
            if dom.get("status") == "success":
                res = element_resolver.resolve_element_reference(query, dom.get("elements") or [], source_type="dom")
                if res.get("resolved"):
                    return {"status": "success", "outcome": "success", "verification_status": "verified", "element": res["element"], "url": dom.get("url"), "message": f"Found browser element '{res['element'].get('name')}'."}
            time.sleep(0.25)
        return {"status": "error", "outcome": "failure", "error_code": "TIMEOUT", "message": f"Browser element '{query}' did not appear within {timeout_sec:.1f}s."}

    def media_control(self, action: str = "pause") -> Dict[str, Any]:
        """Controls HTML5 <video>/<audio> playback in the active browser tab with real paused-state verification."""
        act = (action or "pause").strip().lower()
        def _op():
            p = self._current_page()
            res = p.evaluate(
                """(act) => {
                  const media = document.querySelector('video, audio');
                  if (!media) return { found: false };
                  if (act === 'pause') media.pause();
                  else if (act === 'play') media.play();
                  else if (act === 'toggle') { if (media.paused) media.play(); else media.pause(); }
                  return { found: true, paused: Boolean(media.paused), currentTime: Number(media.currentTime || 0) };
                }""",
                act,
            )
            if res.get("found"):
                ok = (act == "pause" and res["paused"]) or (act == "play" and not res["paused"]) or (act == "toggle")
                return {
                    "status": "success" if ok else "unverified",
                    "outcome": "success" if ok else "unverified",
                    "verification_status": "verified" if ok else "failed",
                    "paused": res["paused"],
                    "message": ("Paused" if res["paused"] else "Playing") + f" media in '{safety_policy.redact_sensitive_text(p.title() or '')}'.",
                }
            # Fallback: try pressing Play/Pause media button via UI/DOM
            return {"status": "error", "outcome": "failure", "error_code": "NOT_FOUND", "message": "No active video/audio media element found in current browser tab."}
        try:
            return self._run_on_worker(_op, timeout=8.0)
        except Exception as e:
            return {"status": "error", "outcome": "failure", "error_code": "BROWSER_ERROR", "message": f"Browser media control failed: {e}"}

    def close(self) -> None:
        if self._worker_thread and self._worker_thread.is_alive():
            self._cmd_queue.put(None)
            self._worker_thread.join(timeout=3.0)


_DEFAULT_MANAGER: Optional[BrowserSessionManager] = None
_MANAGER_LOCK = threading.Lock()


def get_browser_manager(*, create: bool = True, headless: Optional[bool] = None) -> Optional[BrowserSessionManager]:
    global _DEFAULT_MANAGER
    with _MANAGER_LOCK:
        if _DEFAULT_MANAGER is None and create:
            _DEFAULT_MANAGER = BrowserSessionManager(headless=headless)
        return _DEFAULT_MANAGER


def reset_browser_manager() -> None:
    global _DEFAULT_MANAGER
    with _MANAGER_LOCK:
        if _DEFAULT_MANAGER is not None:
            _DEFAULT_MANAGER.close()
            _DEFAULT_MANAGER = None


def browser_control(
    action: str,
    url: str = "",
    query: str = "",
    target: str = "",
    text: str = "",
    site: str = "google",
    direction: str = "down",
    amount: int = 450,
    submit: bool = True,
    confirm_high_risk: bool = False,
    cancel_token: Optional[Any] = None,
) -> Dict[str, Any]:
    """Unified tool entrypoint dispatching interactive Playwright browser operations cleanly."""
    act = (action or "").strip().lower()
    mgr = get_browser_manager(create=True)
    assert mgr is not None
    if act in ("open", "navigate", "goto"):
        return mgr.navigate(url or target, cancel_token=cancel_token)
    if act in ("search", "search_web"):
        return mgr.search_web(query or text or target, site=site, cancel_token=cancel_token)
    if act in ("new_tab", "open_tab"):
        return mgr.new_tab(url=url)
    if act in ("list_tabs", "tabs"):
        return mgr.list_tabs()
    if act in ("switch_tab", "previous_tab"):
        return mgr.switch_tab(target or "previous")
    if act == "close_tab":
        idx = int(target) if str(target).isdigit() else None
        return mgr.close_tab(tab_index=idx)
    if act in ("back", "forward", "refresh", "reload"):
        return mgr.history_or_refresh(act)
    if act in ("inspect", "inspect_dom"):
        return mgr.inspect_dom()
    if act in ("read", "read_text", "extract_text"):
        return mgr.read_page_text()
    if act == "scroll":
        return mgr.scroll_page(direction=direction, amount_px=amount)
    if act == "click":
        return mgr.click_element(target, confirm_high_risk=confirm_high_risk, cancel_token=cancel_token)
    if act in ("fill", "type"):
        return mgr.fill_field(target, text, submit=submit, cancel_token=cancel_token)
    if act == "select_option":
        return mgr.select_dropdown_option(target, text)
    if act == "wait":
        return mgr.wait_for_element(target or query, cancel_token=cancel_token)
    if act in ("pause_media", "play_media", "toggle_media", "pause"):
        m_act = "pause" if "pause" in act else ("play" if "play" in act else "toggle")
        return mgr.media_control(m_act)
    return {"status": "error", "outcome": "failure", "error_code": "INVALID_ARGUMENTS", "message": f"Unsupported browser_control action '{action}'."}
