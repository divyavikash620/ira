"""Three-level Screen Understanding Cascade: Structured (UIA/DOM) -> CPU OCR -> Serialized Vision (IRA 2.0 Phase 2).

Uses Level 1 (Win32/UIA/Browser DOM) for ordinary tasks without calling Moondream,
falls back to CPU-efficient native Windows.Media.Ocr with bounding boxes when
accessibility trees are incomplete, and serializes Level 3 Moondream inference
under a strict mutex to prevent VRAM thrashing with Whisper + Qwen2.5:3b.
"""
from __future__ import annotations

import json
import logging
import os
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Dict, List, Optional

from PIL import Image, ImageGrab

from automation import environment, ui_controller
import config
import safety_policy
import windows_apps

logger = logging.getLogger("VoiceAssistantPerception")

# Prevents overlapping GPU VLM swaps alongside Faster-Whisper + Qwen2.5:3b (6 GB VRAM budget)
_VISION_INFERENCE_LOCK = threading.Lock()

_WINRT_OCR_SCRIPT = r"""
param([string]$ImgPath)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.Runtime.WindowsRuntime
$null = [Windows.Storage.StorageFile, Windows.Storage, ContentType=WindowsRuntime]
$null = [Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics.Imaging, ContentType=WindowsRuntime]
$null = [Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType=WindowsRuntime]
$asTaskGeneric = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
})[0]
function Await-WinRT($op, [Type]$t) {
    $m = $asTaskGeneric.MakeGenericMethod($t)
    $tObj = $m.Invoke($null, @($op))
    $tObj.Wait()
    return $tObj.Result
}
$file = Await-WinRT ([Windows.Storage.StorageFile]::GetFileFromPathAsync($ImgPath)) ([Windows.Storage.StorageFile])
$stream = Await-WinRT ($file.OpenAsync([Windows.Storage.FileAccessMode]::Read)) ([Windows.Storage.Streams.IRandomAccessStream])
$decoder = Await-WinRT ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
$bmp = Await-WinRT ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
$engine = [Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages()
if ($null -eq $engine) {
    throw "Windows.Media.Ocr recognizer not available for current user profile language."
}
$res = Await-WinRT ($engine.RecognizeAsync($bmp)) ([Windows.Media.Ocr.OcrResult])
$words = @()
foreach ($line in $res.Lines) {
    foreach ($w in $line.Words) {
        $words += [PSCustomObject]@{
            text = $w.Text
            x = [int]$w.BoundingRect.X
            y = [int]$w.BoundingRect.Y
            w = [int]$w.BoundingRect.Width
            h = [int]$w.BoundingRect.Height
        }
    }
}
@{ text = $res.Text; words = $words } | ConvertTo-Json -Compress
"""


def _capture_screen_or_window(target_window: str = "") -> Dict[str, Any]:
    """Captures active screen/window on demand (zero background recording)."""
    v_bounds = environment.get_virtual_screen_bounds()
    offset_x, offset_y = 0, 0
    bbox = None
    win_meta: Optional[Dict[str, Any]] = None

    if target_window.strip():
        matches = windows_apps.find_matching_windows(target_window.strip())
        if matches:
            win_meta = matches[0]
            rect = environment.get_window_rect(int(win_meta["hwnd"]))
            if len(rect) == 4 and (rect[2] - rect[0]) > 40 and (rect[3] - rect[1]) > 40:
                bbox = tuple(rect)
                offset_x, offset_y = rect[0], rect[1]

    try:
        if bbox is not None:
            img = ImageGrab.grab(bbox=bbox, all_screens=True)
        else:
            img = ImageGrab.grab(all_screens=True)
            offset_x, offset_y = v_bounds[0], v_bounds[1]
        return {"ok": True, "image": img, "offset": [offset_x, offset_y], "window": win_meta}
    except Exception as e_all:
        try:
            img = ImageGrab.grab()
            return {"ok": True, "image": img, "offset": [0, 0], "window": win_meta}
        except Exception as e2:
            return {"ok": False, "error": f"{type(e_all).__name__}: {e_all} / {e2}", "window": win_meta}


def run_ocr_on_image(
    img: Image.Image,
    *,
    offset_x: int = 0,
    offset_y: int = 0,
    upscale_small: bool = True,
    timeout_sec: float = 8.0,
) -> Dict[str, Any]:
    """Runs native Windows 11 WinRT OCR on an image and maps boxes to screen coordinates."""
    t0 = time.perf_counter()
    if sys.platform != "win32":
        return {"status": "error", "outcome": "failure", "error_code": "UNSUPPORTED_OPERATION", "text": "", "words": [], "message": "Windows OCR unavailable outside win32."}

    scale_factor = 1.0
    work_img = img.convert("RGB")
    if upscale_small and (work_img.width < 900 or work_img.height < 500):
        scale_factor = 2.0
        work_img = work_img.resize((work_img.width * 2, work_img.height * 2), Image.Resampling.BICUBIC)

    temp_img = None
    temp_ps1 = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf_img:
            temp_img = tf_img.name
        work_img.save(temp_img, format="PNG")

        with tempfile.NamedTemporaryFile(suffix=".ps1", mode="w", encoding="utf-8", delete=False) as tf_ps:
            tf_ps.write(_WINRT_OCR_SCRIPT)
            temp_ps1 = tf_ps.name

        proc = subprocess.run(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", temp_ps1, "-ImgPath", temp_img],
            capture_output=True,
            text=True,
            timeout=max(2.0, float(timeout_sec)),
        )
        duration_ms = round((time.perf_counter() - t0) * 1000, 1)
        if proc.returncode != 0:
            return {
                "status": "error",
                "outcome": "failure",
                "error_code": "OCR_FAILED",
                "text": "",
                "words": [],
                "duration_ms": duration_ms,
                "message": f"Windows OCR returned code {proc.returncode}: {(proc.stderr or '').strip()[:200]}",
            }

        raw_out = (proc.stdout or "").strip()
        parsed = json.loads(raw_out) if raw_out else {"text": "", "words": []}
        monitors = environment.enumerate_monitors()
        raw_words = parsed.get("words") or []
        if isinstance(raw_words, dict):
            raw_words = [raw_words]

        words_mapped: List[Dict[str, Any]] = []
        for w in raw_words:
            wx = int(round(float(w.get("x", 0)) / scale_factor)) + offset_x
            wy = int(round(float(w.get("y", 0)) / scale_factor)) + offset_y
            ww = max(1, int(round(float(w.get("w", 1)) / scale_factor)))
            wh = max(1, int(round(float(w.get("h", 1)) / scale_factor)))
            cx = wx + ww // 2
            cy = wy + wh // 2
            mon_idx = 0
            for m in monitors:
                if m.bounds[0] <= cx <= m.bounds[2] and m.bounds[1] <= cy <= m.bounds[3]:
                    mon_idx = m.index
                    break
            txt_clean, _ = safety_policy.sanitize_untrusted_text(str(w.get("text") or ""), source_name="screen_ocr")
            if txt_clean:
                words_mapped.append({
                    "text": txt_clean,
                    "rect": [wx, wy, wx + ww, wy + wh],
                    "center": [cx, cy],
                    "monitor_index": mon_idx,
                })

        full_text, inj_flag = safety_policy.sanitize_untrusted_text(str(parsed.get("text") or ""), source_name="screen_ocr")
        return {
            "status": "success",
            "outcome": "success",
            "verification_status": "verified",
            "observation_source": "windows_media_ocr",
            "untrusted": True,
            "injection_neutralized": inj_flag,
            "text": full_text,
            "words": words_mapped,
            "word_count": len(words_mapped),
            "duration_ms": duration_ms,
            "message": f"OCR extracted {len(words_mapped)} word(s) in {duration_ms:.0f}ms.",
        }
    except Exception as e:
        return {
            "status": "error",
            "outcome": "failure",
            "error_code": "OCR_ERROR",
            "text": "",
            "words": [],
            "duration_ms": round((time.perf_counter() - t0) * 1000, 1),
            "message": f"OCR error: {type(e).__name__}: {e}",
        }
    finally:
        for p in (temp_img, temp_ps1):
            if p and os.path.exists(p):
                try:
                    os.remove(p)
                except Exception:
                    pass


def read_screen_ocr(target_window: str = "", cancel_token: Optional[Any] = None) -> Dict[str, Any]:
    """Captures current screen or target window once and extracts OCR text + coordinates."""
    if cancel_token is not None and cancel_token.is_cancelled():
        return {"status": "cancelled", "outcome": "cancelled", "error_code": "CANCELLED", "message": "OCR cancelled."}
    cap = _capture_screen_or_window(target_window=target_window)
    if not cap.get("ok"):
        return {
            "status": "unverified",
            "outcome": "unverified",
            "error_code": "SCREEN_CAPTURE_UNAVAILABLE",
            "text": "",
            "words": [],
            "message": f"Screen capture unavailable: {cap.get('error')}",
        }
    return run_ocr_on_image(cap["image"], offset_x=cap["offset"][0], offset_y=cap["offset"][1])


def understand_screen(
    question: str = "Describe what is currently visible on the screen.",
    *,
    mode: str = "auto",
    target_window: str = "",
    cancel_token: Optional[Any] = None,
) -> Dict[str, Any]:
    """Cascaded Perception Pipeline: Structured (Level 1) -> OCR (Level 2) -> Vision VLM (Level 3).

    Uses UIA/Browser DOM directly for interface queries ('what options are available',
    'what app is open', 'read this dialog'), invokes CPU OCR when UIA lacks text,
    and reserves serialized Moondream inference strictly for visual/image tasks or explicit mode='vision'.
    """
    t0 = time.perf_counter()
    if cancel_token is not None and cancel_token.is_cancelled():
        return {"status": "cancelled", "outcome": "cancelled", "error_code": "CANCELLED", "message": "Screen inspection cancelled."}

    q = (question or "What is on my screen?").strip()
    q_low = q.lower()
    req_mode = (mode or "auto").strip().lower()

    # Level 1: Structured Win32 + UIA + Managed Browser DOM perception
    snap = environment.get_environment_observer().observe(include_ui=True, include_browser=True)
    fg = snap.foreground_window
    ui_elems = snap.visible_ui_summary or []
    browser = snap.active_browser

    is_visual_query = (
        req_mode == "vision"
        or any(k in q_low for k in ("picture", "photo", "image", "color", "colour", "drawing", "chart", "graph", "icon look like", "visually"))
    )
    is_ocr_query = (
        req_mode == "ocr"
        or any(k in q_low for k in ("ocr", "read the text", "read error", "error message", "where is "))
    )

    if req_mode in ("auto", "structured") and not is_visual_query:
        # Answer directly from Level 1 structured sources if UI/DOM/Foreground info is rich
        if any(k in q_low for k in ("what application", "which application", "what app", "currently open", "which window")):
            fg_desc = f"'{fg.title}' ({fg.process_name})" if fg and fg.hwnd else "No active user window (desktop/headless)"
            open_list = [f"{w.title[:35]} ({w.process_name})" for w in snap.visible_windows[:5]]
            return {
                "status": "success" if fg and fg.hwnd else "partial",
                "outcome": "success" if fg and fg.hwnd else "partial",
                "verification_status": "verified" if fg and fg.hwnd else "partial",
                "observation_source": "structured_win32",
                "is_visual": False,
                "untrusted": True,
                "foreground": fg.to_dict() if fg else None,
                "visible_windows": [w.to_dict() for w in snap.visible_windows[:8]],
                "duration_ms": round((time.perf_counter() - t0) * 1000, 1),
                "message": f"Currently focused window is {fg_desc}. Visible windows: {', '.join(open_list) or 'none'}.",
            }

        if browser and browser.get("controller") == "playwright_managed" and browser.get("active"):
            try:
                from automation import browser_controller
                mgr = browser_controller.get_browser_manager(create=False)
                if mgr and mgr.is_active():
                    dom = mgr.inspect_dom(max_elements=25)
                    if dom.get("status") == "success":
                        opts = [e.get("text") for e in (dom.get("elements") or [])[:12] if e.get("text")]
                        return {
                            "status": "success",
                            "outcome": "success",
                            "verification_status": "verified",
                            "observation_source": "structured_browser_dom",
                            "is_visual": False,
                            "untrusted": True,
                            "url": dom.get("url"),
                            "title": dom.get("title"),
                            "elements": dom.get("elements")[:20],
                            "duration_ms": round((time.perf_counter() - t0) * 1000, 1),
                            "message": f"Viewing managed browser '{dom.get('title')}' ({dom.get('url')}). Visible options: {', '.join(opts[:10]) or 'none'}.",
                        }
            except Exception:
                pass

        if len(ui_elems) >= 2:
            labels = [f"{e.get('control_type')}: {e.get('name')}" for e in ui_elems[:14] if e.get("name")]
            text_vals = [f"{e.get('name')}: {e.get('value')}" for e in ui_elems if e.get("value")]
            if not is_ocr_query or text_vals:
                summary_txt = "; ".join(labels[:10])
                extra_vals = f" Text fields: {'; '.join(text_vals[:4])}." if text_vals else ""
                return {
                    "status": "success",
                    "outcome": "success",
                    "verification_status": "verified",
                    "observation_source": "structured_uia",
                    "is_visual": False,
                    "untrusted": True,
                    "foreground": fg.to_dict() if fg else None,
                    "elements": ui_elems[:25],
                    "duration_ms": round((time.perf_counter() - t0) * 1000, 1),
                    "message": f"Active window is '{fg.title if fg else 'Unknown'}' ({fg.process_name if fg else ''}). Accessible controls: {summary_txt}.{extra_vals}",
                }

    # Level 2: CPU Native Windows OCR (either explicit OCR request or sparse UIA tree)
    ocr_res: Optional[Dict[str, Any]] = None
    if req_mode in ("auto", "ocr") and not is_visual_query:
        ocr_res = read_screen_ocr(target_window=target_window, cancel_token=cancel_token)
        if ocr_res.get("status") == "success" and ocr_res.get("word_count", 0) > 0:
            return {
                "status": "success",
                "outcome": "success",
                "verification_status": "verified",
                "observation_source": "ocr",
                "is_visual": False,
                "untrusted": True,
                "foreground": fg.to_dict() if fg else None,
                "text": ocr_res["text"],
                "words": ocr_res["words"][:50],
                "ui_elements": ui_elems[:12],
                "duration_ms": round((time.perf_counter() - t0) * 1000, 1),
                "message": f"Screen OCR text ({ocr_res['word_count']} words): {ocr_res['text'][:350]}",
            }
        if req_mode == "ocr":
            return ocr_res

    # Level 3: Serialized Moondream Visual Intelligence (never allow overlapping vision calls!)
    if not _VISION_INFERENCE_LOCK.acquire(timeout=2.0):
        return {
            "status": "error",
            "outcome": "failure",
            "error_code": "VISION_BUSY",
            "observation_source": "structured_fallback",
            "is_visual": False,
            "message": "Another visual screen analysis is currently running; skipped overlapping vision load to protect GPU VRAM.",
        }
    try:
        import tools
        vis_res = tools.analyze_screen(question=q)
        if isinstance(vis_res, dict):
            vis_res["observation_source"] = "vision_model" if vis_res.get("is_visual") else "structured_fallback"
            vis_res["duration_ms"] = round((time.perf_counter() - t0) * 1000, 1)
            if ocr_res and ocr_res.get("text"):
                vis_res["ocr_text"] = ocr_res["text"][:500]
        return vis_res
    finally:
        _VISION_INFERENCE_LOCK.release()
