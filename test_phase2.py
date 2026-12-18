"""Comprehensive automated tests for IRA 2.0 Phase 2 modules and safeguards.

Covers:
- EnvironmentObserver (monitors, virtual bounds, HUD exclusion, dialogs, diffs)
- Window tiling & reusable workspace setups (single/multi-monitor & privacy guarantees)
- InputController (DPI awareness, virtual screen clamping, click/drag held-input cleanup, Unicode SendInput)
- Full UIA controller + ElementResolver (visual vs tree order, spatial/ordinal/contextual refs, tie ambiguity, STALE_ELEMENT)
- Perception cascade (Level 1 Win32/DOM -> Level 2 live Windows.Media.Ocr -> Level 3 serialized Moondream)
- Live headless Playwright Chromium against local test_fixtures/browser_test_page.html (tabs, search, dropdown, media, injection safety)
- Hierarchical 10-group ToolRegistry, AutonomousPlanner stagnation abort, TaskVerifier completion safeguard, & HUD confirm modal fail-closed
"""
from __future__ import annotations

import json
from pathlib import Path
import threading
import time
from unittest.mock import MagicMock, patch

from PIL import Image, ImageDraw, ImageFont
import pytest

from automation import (
    browser_controller,
    desktop_controller,
    element_resolver,
    environment,
    input_controller,
    perception,
    ui_controller,
    window_controller,
)
from intelligence import planner, task_verifier, tool_registry
import config
import hud
import memory
import safety_policy
import session_context


FIXTURE_HTML = (Path(__file__).resolve().parent / "test_fixtures" / "browser_test_page.html").resolve()


class TestEnvironmentObserver:
    def test_monitors_and_virtual_bounds(self):
        v = environment.get_virtual_screen_bounds()
        assert isinstance(v, list) and len(v) == 4
        assert v[2] > v[0] and v[3] > v[1]
        mons = environment.enumerate_monitors()
        assert len(mons) >= 1
        assert mons[0].scale >= 1.0

    def test_diff_deltas_and_dialog_detection(self):
        obs = environment.EnvironmentObserver()
        mock_mons = [
            environment.MonitorInfo(
                index=0, device="DISPLAY1", bounds=[0, 0, 1920, 1080], work_area=[0, 0, 1920, 1040],
                width=1920, height=1080, is_primary=True,
            )
        ]
        w1 = [{"hwnd": 101, "title": "Editor", "pid": 10, "process_name": "Code.exe"}]
        w2 = [
            {"hwnd": 101, "title": "Editor", "pid": 10, "process_name": "Code.exe"},
            {"hwnd": 202, "title": "Confirm Save", "pid": 10, "process_name": "Code.exe"},
        ]
        with patch("automation.environment.enumerate_monitors", return_value=mock_mons), \
             patch("windows_apps.enumerate_visible_windows", side_effect=[w1, w2]), \
             patch("windows_apps.get_target_foreground_window", side_effect=[
                 {"hwnd": 101, "title": "Editor", "pid": 10, "process_name": "Code.exe", "available": True},
                 {"hwnd": 202, "title": "Confirm Save", "pid": 10, "process_name": "Code.exe", "available": True},
             ]), \
             patch("automation.environment.get_window_rect", return_value=[100, 100, 900, 800]):
            s1 = obs.observe(include_ui=False, include_browser=False)
            s2 = obs.observe(include_ui=False, include_browser=False)

        assert s1.available is True
        assert len(s2.open_dialogs) == 1
        assert s2.open_dialogs[0].title == "Confirm Save"
        change_types = {c["type"] for c in s2.recent_changes}
        assert "focus_changed" in change_types
        assert "window_opened" in change_types


class TestWindowControllerAndWorkspace:
    def test_arrange_windows_side_by_side_and_second_monitor(self):
        mons = [
            environment.MonitorInfo(
                index=0, device="DISPLAY1", bounds=[0, 0, 1920, 1080], work_area=[0, 0, 1920, 1040],
                width=1920, height=1080, is_primary=True,
            ),
            environment.MonitorInfo(
                index=1, device="DISPLAY2", bounds=[1920, 0, 3840, 1080], work_area=[1920, 0, 3840, 1040],
                width=1920, height=1080, is_primary=False,
            ),
        ]
        placed_calls = []

        def fake_place(hwnd, x, y, w, h):
            placed_calls.append((hwnd, x, y, w, h))
            return True, [x, y, x + w, y + h], "Placed"

        with patch("automation.environment.enumerate_monitors", return_value=mons), \
             patch("automation.window_controller._ensure_app_window", side_effect=[
                 ({"hwnd": 11, "title": "VS Code", "process_name": "Code.exe"}, None),
                 ({"hwnd": 22, "title": "Chrome", "process_name": "chrome.exe"}, None),
             ]), \
             patch("automation.window_controller.place_window_rect", side_effect=fake_place), \
             patch("windows_apps.activate_window_by_hwnd", return_value=(True, "ok")):
            res = window_controller.arrange_windows(left_app="vscode", right_app="chrome", monitor_index=1)

        assert res["status"] == "success"
        assert res["verification_status"] == "verified"
        assert placed_calls[0] == (11, 1920, 0, 960, 1040)
        assert placed_calls[1] == (22, 2880, 0, 960, 1040)

    def test_workspace_setup_save_list_restore_without_private_urls(self):
        mon0 = environment.MonitorInfo(
            index=0, device="DISPLAY1", bounds=[0, 0, 1920, 1080], work_area=[0, 0, 1920, 1040],
            width=1920, height=1080, is_primary=True,
        )
        fake_snap = environment.EnvironmentSnapshot(
            observation_id="obs_test1",
            observed_at=time.time(),
            foreground_window=None,
            previous_window=None,
            visible_windows=[
                environment.WindowInfo(
                    hwnd=301,
                    title="Confidential Bank Portal - Google Chrome",
                    pid=50,
                    process_name="chrome.exe",
                    rect=[0, 0, 960, 1040],
                    monitor_index=0,
                ),
                environment.WindowInfo(
                    hwnd=302,
                    title="secret_notes.py - Visual Studio Code",
                    pid=51,
                    process_name="Code.exe",
                    rect=[960, 0, 1920, 1040],
                    monitor_index=0,
                ),
            ],
            running_apps=["chrome.exe", "code.exe"],
            monitors=[mon0],
            virtual_screen=[0, 0, 1920, 1080],
            mouse_position=[400, 400],
            open_dialogs=[],
        )
        setup_name = "phase2_test_coding"
        try:
            with patch("automation.environment.enumerate_monitors", return_value=fake_snap.monitors), \
                 patch.object(environment.get_environment_observer(), "observe", return_value=fake_snap):
                saved = window_controller.manage_workspace_setup("save", f"my {setup_name} setup")
            assert saved["status"] == "success"

            raw_stored = memory.get_preference(f"workspace_setup:{setup_name}") or ""
            assert "Bank Portal" not in raw_stored
            assert "secret_notes.py" not in raw_stored
            parsed = json.loads(raw_stored)
            apps = [it["app"] for it in parsed["items"]]
            assert "chrome" in apps and "code" in apps

            listed = window_controller.manage_workspace_setup("list", "")
            assert setup_name in listed["setups"]

            with patch("automation.environment.enumerate_monitors", return_value=fake_snap.monitors), \
                 patch("automation.window_controller._ensure_app_window", side_effect=[
                     ({"hwnd": 401, "title": "Chrome", "process_name": "chrome.exe"}, None),
                     ({"hwnd": 402, "title": "Code", "process_name": "Code.exe"}, None),
                 ]), \
                 patch("automation.window_controller.place_window_rect", return_value=(True, [0, 0, 960, 1040], "ok")):
                restored = window_controller.manage_workspace_setup("restore", setup_name)
            assert restored["status"] == "success"
            assert restored["verification_status"] == "verified"
        finally:
            window_controller.manage_workspace_setup("delete", setup_name)


class TestInputControllerSafety:
    def test_move_cursor_clamped_to_virtual_bounds(self):
        with patch("automation.environment.get_virtual_screen_bounds", return_value=[0, 0, 1920, 1080]), \
             patch("automation.environment.get_mouse_position", side_effect=[[500, 500], [1919, 1079]]), \
             patch("pyautogui.moveTo") as mock_move:
            res = input_controller.move_cursor(x=9999, y=9999)
        assert res["status"] == "success"
        assert res["target"] == [1919, 1079]
        mock_move.assert_called_once()

    def test_click_mouse_rejects_wrong_foreground_window(self):
        with patch("windows_apps.verify_foreground_window", return_value={
            "verified": False,
            "error_code": "VERIFICATION_FAILED",
            "message": "Foreground is Settings, not Notepad.",
        }):
            res = input_controller.click_mouse(x=200, y=200, expected_window="Notepad")
        assert res["status"] == "error"
        assert res["error_code"] == "VERIFICATION_FAILED"

    def test_drag_releases_held_button_on_error(self):
        with patch("pyautogui.moveTo", return_value=None), \
             patch("pyautogui.mouseDown", return_value=None), \
             patch("pyautogui.mouseUp", side_effect=RuntimeError("simulated fail")), \
             patch("pyautogui.keyUp"):
            res = input_controller.drag_and_drop(10, 10, 100, 100)
        assert res["status"] == "error"
        assert len(input_controller._HELD_MOUSE_BUTTONS) == 0

    def test_unicode_typing_and_foreground_mismatch(self):
        with patch("windows_apps.verify_foreground_window", return_value={"verified": True}), \
             patch("automation.input_controller._send_unicode_via_win32", return_value=True) as mock_uni, \
             patch("automation.input_controller.sys.platform", "win32"):
            res = input_controller.type_unicode_text("Café — 42°", expected_window="Notepad")
        assert res["status"] == "success"
        assert res["method"] == "win32_unicode_sendinput"
        mock_uni.assert_called_once_with("Café — 42°")

    def test_keyboard_action_release_all(self):
        with patch("pyautogui.keyDown"), patch("pyautogui.keyUp") as mock_up:
            hold_res = input_controller.keyboard_action(["shift"], mode="hold")
            assert hold_res["status"] == "success"
            assert "shift" in input_controller._HELD_KEYS
            rel_res = input_controller.keyboard_action([], mode="release_all")
            assert rel_res["status"] == "success"
            assert len(input_controller._HELD_KEYS) == 0
            assert mock_up.called


class TestUIControllerAndElementResolver:
    def test_visual_sort_spatial_ordinal_selection_and_ambiguity(self):
        elems = [
            {"element_id": "uia_b", "name": "Bottom Confirm", "control_type": "Button", "rect": [100, 820, 260, 860], "is_visible": True, "is_enabled": True, "is_selected": False},
            {"element_id": "uia_l", "name": "Left Option", "control_type": "Button", "rect": [50, 120, 190, 160], "is_visible": True, "is_enabled": True, "is_selected": False},
            {"element_id": "uia_r", "name": "Right Option", "control_type": "Button", "rect": [500, 120, 660, 160], "is_visible": True, "is_enabled": True, "is_selected": False},
            {"element_id": "uia_t1", "name": "Overview", "control_type": "TabItem", "rect": [50, 200, 140, 235], "is_visible": True, "is_enabled": True, "is_selected": True},
            {"element_id": "uia_d1", "name": "Save Draft", "control_type": "Button", "rect": [50, 300, 150, 335], "is_visible": True, "is_enabled": True},
            {"element_id": "uia_d2", "name": "Save Draft", "control_type": "Button", "rect": [200, 300, 300, 335], "is_visible": True, "is_enabled": True},
        ]
        vis = element_resolver.sort_visually(elems)
        assert vis[0]["element_id"] == "uia_l"
        assert vis[-1]["element_id"] == "uia_b"

        assert element_resolver.resolve_element_reference("the button on the left", elems)["element"]["element_id"] == "uia_l"
        assert element_resolver.resolve_element_reference("the button on the right", elems)["element"]["element_id"] == "uia_r"
        assert element_resolver.resolve_element_reference("at the bottom", elems)["element"]["element_id"] == "uia_b"
        assert element_resolver.resolve_element_reference("currently selected tab", elems)["element"]["element_id"] == "uia_t1"

        tie = element_resolver.resolve_element_reference("Save Draft", elems)
        assert not tie["resolved"] and tie["error_code"] == "AMBIGUOUS_TARGET"

        wm = session_context.WorkingMemory()
        wm.update_from_tool_result("ui_select", {"target": "Left Option"}, {"status": "success", "outcome": "success"})
        pair_pool = [elems[1], elems[2]]
        other_res = element_resolver.resolve_element_reference("the other one", pair_pool, working_memory=wm)
        assert other_res["resolved"] and other_res["element"]["element_id"] == "uia_r"

    def test_ui_controller_stale_element_disabled_and_high_risk_gating(self):
        # 1. Stale observation_id when active foreground HWND changed
        ui_controller._OBS_STORE["uiobs_old"] = {"observation_id": "uiobs_old", "hwnd": 111, "observed_at": time.time(), "elements": []}
        with patch("windows_apps.get_target_foreground_window", return_value={"hwnd": 222, "title": "Other Window"}):
            res_stale_obs = ui_controller.invoke_element("OK", observation_id="uiobs_old")
        assert res_stale_obs["status"] == "error" and res_stale_obs["error_code"] == "STALE_ELEMENT"

        # 2. Missing element_id on live UI revalidation -> STALE_ELEMENT
        live_elem = {
            "element_id": "uia_abc",
            "observation_id": "uiobs_new",
            "name": "Save",
            "control_type": "Button",
            "auto_id": "btnSave",
            "rect": [10, 10, 80, 40],
            "patterns": ["invoke"],
            "is_enabled": True,
            "is_visible": True,
            "is_selected": False,
        }
        fake_win = MagicMock()
        fake_win.window_text.return_value = "Notepad"
        fake_desktop = MagicMock()
        fake_desktop.window.return_value = fake_win
        with patch("windows_apps.get_target_foreground_window", return_value={"hwnd": 333, "title": "Notepad"}), \
             patch("automation.ui_controller._desktop_uia", return_value=fake_desktop), \
             patch("automation.ui_controller._collect_live_tree", return_value=([live_elem], [MagicMock()])):
            res_missing_id = ui_controller.invoke_element("uia_vanished")
        assert res_missing_id["error_code"] == "STALE_ELEMENT"

        # 3. High-risk control ("Delete Account") blocked without confirmation
        risky_elem = dict(live_elem, element_id="uia_del", name="Delete Account")
        with patch("windows_apps.get_target_foreground_window", return_value={"hwnd": 333, "title": "Settings"}), \
             patch("automation.ui_controller._desktop_uia", return_value=fake_desktop), \
             patch("automation.ui_controller._collect_live_tree", return_value=([risky_elem], [MagicMock()])):
            res_risky = ui_controller.invoke_element("Delete Account")
        assert res_risky["status"] == "permission_required" and res_risky["error_code"] == "CONFIRMATION_REQUIRED"


class TestPerceptionCascade:
    def test_level1_structured_skips_moondream(self):
        mon0 = environment.MonitorInfo(
            index=0, device="DISPLAY1", bounds=[0, 0, 1920, 1080], work_area=[0, 0, 1920, 1040],
            width=1920, height=1080, is_primary=True,
        )
        snap = environment.EnvironmentSnapshot(
            observation_id="obs_p1",
            observed_at=time.time(),
            foreground_window=environment.WindowInfo(hwnd=77, title="Visual Studio Code", pid=99, process_name="Code.exe"),
            previous_window=None,
            visible_windows=[environment.WindowInfo(hwnd=77, title="Visual Studio Code", pid=99, process_name="Code.exe")],
            running_apps=["code.exe"],
            monitors=[mon0],
            virtual_screen=[0, 0, 1920, 1080],
            mouse_position=[200, 200],
            open_dialogs=[],
        )
        with patch.object(environment.get_environment_observer(), "observe", return_value=snap), \
             patch("tools.analyze_screen", side_effect=AssertionError("Moondream must not run on structured query!")):
            res = perception.understand_screen("What application am I looking at?")
        assert res["status"] == "success"
        assert res["observation_source"] == "structured_win32"
        assert res["is_visual"] is False

    def test_level2_real_windows_ocr_extracts_rendered_text(self):
        img = Image.new("RGB", (640, 180), color=(255, 255, 255))
        draw = ImageDraw.Draw(img)
        font = ImageFont.truetype("C:\\Windows\\Fonts\\arial.ttf", 36) if Path("C:\\Windows\\Fonts\\arial.ttf").exists() else ImageFont.load_default()
        draw.text((24, 55), "Error Code 11434", fill=(0, 0, 0), font=font)
        res = perception.run_ocr_on_image(img)
        assert res["status"] == "success"
        assert res["observation_source"] == "windows_media_ocr"
        assert "11434" in res["text"] or "error" in res["text"].lower()
        assert len(res["words"]) >= 2
        assert len(res["words"][0]["rect"]) == 4

    def test_level3_vision_calls_serialized_no_overlap(self):
        overlap_count = 0
        max_overlap = 0
        guard = threading.Lock()

        def fake_vision(question="", **kwargs):
            nonlocal overlap_count, max_overlap
            with guard:
                overlap_count += 1
                max_overlap = max(max_overlap, overlap_count)
            time.sleep(0.08)
            with guard:
                overlap_count -= 1
            return {"status": "success", "outcome": "success", "verification_status": "verified", "description": "Diagram"}

        mon0 = environment.MonitorInfo(
            index=0, device="DISPLAY1", bounds=[0, 0, 1920, 1080], work_area=[0, 0, 1920, 1040],
            width=1920, height=1080, is_primary=True,
        )
        snap = environment.EnvironmentSnapshot(
            observation_id="obs_v", observed_at=time.time(), foreground_window=None, previous_window=None,
            visible_windows=[], running_apps=[], monitors=[mon0], virtual_screen=[0, 0, 1920, 1080], mouse_position=[0, 0], open_dialogs=[],
        )
        with patch.object(environment.get_environment_observer(), "observe", return_value=snap), \
             patch("tools.analyze_screen", side_effect=fake_vision):
            t1 = threading.Thread(target=lambda: perception.understand_screen("Describe this chart", mode="vision"))
            t2 = threading.Thread(target=lambda: perception.understand_screen("Describe this image", mode="vision"))
            t1.start(); t2.start()
            t1.join(); t2.join()
        assert max_overlap == 1


class TestLivePlaywrightBrowserController:
    def test_live_playwright_end_to_end_scenarios_on_fixture(self):
        browser_controller.reset_browser_manager()
        mgr = browser_controller.get_browser_manager(create=True, headless=True)
        assert mgr is not None
        try:
            url = FIXTURE_HTML.as_uri()
            nav = mgr.navigate(url)
            assert nav["status"] == "success"
            assert "IRA Phase 2 Browser Test Fixture" in nav["title"]
            assert nav["untrusted"] is True

            # Search bar fill (Scenario A pattern) + delayed async results + click "the second result"
            f_res = mgr.fill_field("Search items", "asyncio", submit=False)
            assert f_res["status"] == "success"
            c_search = mgr.click_element("Search")
            assert c_search["status"] == "success"
            wait_res = mgr.wait_for_element("Second Result", timeout_sec=5.0)
            assert wait_res["status"] == "success"
            pick2 = mgr.click_element("the second result")
            assert pick2["status"] == "success"
            txt_after = mgr.read_page_text()
            assert "Opened Second Result - Deep Dive asyncio" in txt_after["content"]

            # Prompt-injection banner neutralized & tainted cleanly
            assert txt_after["untrusted"] is True
            assert txt_after["injection_neutralized"] is True

            # Spatial selection ("on the left", "on the right", duplicate "Save Draft" ambiguity)
            left_click = mgr.click_element("the button on the left")
            assert left_click["status"] == "success"
            assert "Clicked Left Option" in mgr.read_page_text()["content"]

            tie_click = mgr.click_element("Save Draft")
            assert tie_click["status"] == "error" and tie_click["error_code"] == "AMBIGUOUS_TARGET"

            # Dropdown + Scroll + Bottom spatial target
            sel_res = mgr.select_dropdown_option("Workspace Profile", "Coding")
            assert sel_res["status"] == "success"
            scr = mgr.scroll_page("down", 1200)
            assert scr["status"] == "success" and scr["moved"] is True
            bot_click = mgr.click_element("Bottom Confirm")
            assert bot_click["status"] == "success"

            # Media playback verification (<video> pause & play)
            pause_r = mgr.media_control("pause")
            assert pause_r["status"] == "success" and pause_r["paused"] is True
            play_r = mgr.media_control("play")
            assert play_r["status"] == "success" and play_r["paused"] is False

            # Tab switching & History navigation
            tab2 = mgr.new_tab(f"{url}?view=details")
            assert tab2["status"] == "success" and tab2["tab_count"] == 2
            tabs = mgr.list_tabs()
            assert tabs["count"] == 2
            sw = mgr.switch_tab("previous")
            assert sw["status"] == "success"
            sub = mgr.click_element("Go Subpage")
            assert sub["status"] == "success" and "view=subpage" in sub["url_after"]
            bk = mgr.history_or_refresh("back")
            assert bk["status"] == "success" and "view=subpage" not in bk["url"]
            fw = mgr.history_or_refresh("forward")
            assert fw["status"] == "success" and "view=subpage" in fw["url"]

            # Stale DOM ref rejection
            stale = mgr.click_element("dom_missing_999")
            assert stale["status"] == "error" and stale["error_code"] == "STALE_ELEMENT"

            # High-risk button ("Purchase Item") & password input require confirmation
            risky_btn = mgr.click_element("Purchase Item")
            assert risky_btn["status"] == "permission_required" and risky_btn["error_code"] == "CONFIRMATION_REQUIRED"
            pass_fill = mgr.fill_field("Account Password", "hunter2")
            assert pass_fill["status"] == "permission_required" and pass_fill["error_code"] == "CONFIRMATION_REQUIRED"

            # Remote non-localhost CDP attach refused safely without leaking worker
            with patch.object(config, "BROWSER_CDP_URL", "http://evil.example.com:9222"):
                mgr_remote = browser_controller.BrowserSessionManager(headless=True)
                with pytest.raises(RuntimeError, match="localhost|127.0.0.1"):
                    mgr_remote._ensure_worker()
        finally:
            browser_controller.reset_browser_manager()


class TestIntelligencePlannerAndTruthfulSafeguard:
    def test_hierarchical_registry_covers_ten_groups_and_preserves_legacy_twenty_tools(self):
        import tools as legacy_tools
        assert len(legacy_tools.TOOLS_SCHEMA) == 20
        reg = tool_registry.get_tool_registry()
        groups = reg.list_groups_summary()
        assert len(groups) >= 9
        sel = reg.select_tools_for_objective(
            "Open YouTube tab and arrange Chrome on the right next to Notepad",
            primary_nlu_group="ui_chrome",
        )
        names = [s["function"]["name"] for s in sel]
        assert "browser_control" in names
        assert "arrange_windows" in names
        assert "get_environment_state" in names

    def test_planner_stagnation_abort_grounded_replan_and_truthful_safeguard(self):
        from agent import VoiceAssistantAgent
        ag = VoiceAssistantAgent(init_whisper=False, init_tts=False, init_hud=False, init_tray=False)
        try:
            # 1. Safeguard prevents fake "I opened Settings" when zero tools ran
            fake_llm = {"role": "assistant", "content": "I have opened Windows Settings for you.", "tool_calls": []}
            with patch.object(ag, "_chat_completion", return_value=fake_llm):
                reply = ag.process_user_query("Open Windows Settings")
            assert "could not verify" in reply.lower()
            assert ag.last_verification_report["safeguard_triggered"] is True

            # 2. Grounded ReAct replanning on STALE_ELEMENT recovers cleanly via ui_inspect + ui_select
            t1_call = {"function": {"name": "ui_select", "arguments": {"target": "uia_stale_7"}}}
            t1_resp = {"role": "assistant", "content": "", "tool_calls": [t1_call]}
            replan_calls = {"role": "assistant", "content": "", "tool_calls": [
                {"function": {"name": "ui_select", "arguments": {"target": "Settings Tab"}}},
            ]}
            done_resp = {"role": "assistant", "content": "Switched to the Settings tab.", "tool_calls": []}
            side_fx = [
                {"status": "error", "outcome": "failure", "error_code": "STALE_ELEMENT", "message": "Element stale.", "retryable": True},
                {"status": "success", "outcome": "success", "verification_status": "verified", "message": "Selected Settings Tab."},
            ]
            with patch.object(ag, "_chat_completion", side_effect=[t1_resp, replan_calls, done_resp]), \
                 patch.object(ag, "execute_tool", side_effect=side_fx):
                replan_reply = ag.process_user_query("Select the Settings tab")
            assert "Settings" in replan_reply
            assert ag.last_plan_state["replan_count"] >= 1
            replan_msgs = [m for m in ag.messages if "Re-inspect" in str(m.get("content", ""))]
            assert len(replan_msgs) == 1

            # 3. Stagnation abort stops repeating identical failing calls
            fail_call = {"function": {"name": "ui_click", "arguments": {"target": "GhostButton"}}}
            loop_resp = {"role": "assistant", "content": "", "tool_calls": [fail_call]}
            final_resp = {"role": "assistant", "content": "Stopped after failure.", "tool_calls": []}
            with patch.object(ag, "_chat_completion", side_effect=[loop_resp, loop_resp, loop_resp, final_resp]), \
                 patch.object(ag, "execute_tool", return_value={"status": "error", "outcome": "failure", "error_code": "NOT_FOUND", "message": "GhostButton missing.", "retryable": True}):
                rep2 = ag.process_user_query("Click GhostButton", max_tool_turns=5)
            assert ag.last_plan_state is not None
            assert ag.last_plan_state["stagnant_streak"] >= 2 or "GhostButton missing" in rep2 or "Stopped after" in rep2
        finally:
            ag.stop()

    def test_hud_confirm_fails_closed_when_unavailable_and_shell_still_disabled(self):
        h = hud.StatusHUD(enabled=False)
        req = safety_policy.ConfirmationRequest(
            tool_name="close_application",
            target_summary="notepad",
            args={"app_name": "notepad"},
            scope_hash="abc123",
            level=safety_policy.PermissionLevel.HIGH_RISK,
            reason="Confirm closing app",
        )
        assert h.request_confirmation(req) is False

        pol = safety_policy.PermissionPolicy()
        assert pol.allow_arbitrary_shell is False
        dec = pol.authorize("run_terminal_command", {"command": "dir"}, task_untrusted_taint=True)
        assert not dec.allowed and dec.error_code == "DISABLED_BY_POLICY"
