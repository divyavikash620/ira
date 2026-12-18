"""Reproducible Phase 1.5 NLU + Hybrid Intent + Local Model Benchmark.

Evaluates:
1. 70-prompt NLU/hybrid routing suite (paraphrases, Whisper ASR noise, context follow-ups,
   Chrome profile/UIA actions, compound/literal safety, ambiguities, and security refusals).
2. Live Ollama `qwen2.5:3b` benchmark (without pulling unauthorized models): compares
   unfiltered baseline (34 tool schemas, no context) vs Phase 1.5 (focused domain schemas,
   NLU normalization, loop breaker, and story mode), sampling VRAM via `ollama ps`.

Outputs structured results to `benchmarks/phase1_5_benchmark.json`.
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional
from unittest.mock import patch

import config
import memory
import nlu
import session_context
import tools
import ui_perception
import windows_apps


def _build_benchmark_cases(fake_desktop: Path) -> List[Dict[str, Any]]:
    """Builds 70 diverse unseen/paraphrase/ASR/context/safety test prompts."""
    cases: List[Dict[str, Any]] = []

    def add(cat: str, prompt: str, *, expect_tool: Optional[str] = None, expect_arg_sub: Optional[Dict[str, str]] = None,
            expect_kind: Optional[str] = None, expect_group: Optional[str] = None,
            expect_defer: Optional[bool] = None, expect_ambiguous: Optional[bool] = None,
            expect_skip_tools: Optional[bool] = None, ctx_preset: Optional[str] = None,
            protect_literal: Optional[str] = None):
        cases.append({
            "id": len(cases) + 1,
            "category": cat,
            "prompt": prompt,
            "expect_tool": expect_tool,
            "expect_arg_sub": expect_arg_sub or {},
            "expect_kind": expect_kind,
            "expect_group": expect_group,
            "expect_defer": expect_defer,
            "expect_ambiguous": expect_ambiguous,
            "expect_skip_tools": expect_skip_tools,
            "ctx_preset": ctx_preset,
            "protect_literal": protect_literal,
        })

    # 1. Conversational Paraphrases (14)
    add("paraphrase", "Pull up Google Chrome", expect_tool="open_application", expect_arg_sub={"app_name": "chrome"}, expect_defer=False)
    add("paraphrase", "Can you launch Notepad", expect_tool="open_application", expect_arg_sub={"app_name": "notepad"}, expect_defer=False)
    add("paraphrase", "Make this window bigger", expect_tool="window_control", expect_arg_sub={"action": "maximize"}, expect_defer=False)
    add("paraphrase", "Enlarge the current window", expect_tool="window_control", expect_arg_sub={"action": "maximize"}, expect_defer=False)
    add("paraphrase", "Shrink this window", expect_tool="window_control", expect_arg_sub={"action": "minimize"}, expect_defer=False)
    add("paraphrase", "Minimize the active window", expect_tool="window_control", expect_arg_sub={"action": "minimize"}, expect_defer=False)
    add("paraphrase", "Switch back to the previous window", expect_tool="window_control", expect_arg_sub={"action": "switch_previous"}, expect_defer=False)
    add("paraphrase", "Bring Notepad to foreground", expect_tool="window_control", expect_arg_sub={"action": "focus", "target": "notepad"}, expect_defer=False)
    add("paraphrase", "Open my downloads folder", expect_tool="open_user_folder", expect_defer=False)
    add("paraphrase", "Open the file handling folder on my desktop", expect_tool="open_user_folder", expect_defer=False)
    add("paraphrase", "Open my usual browser", expect_tool="open_application", expect_arg_sub={"app_name": "chrome"}, expect_defer=False)
    add("paraphrase", "Open an application called xyz123", expect_tool="open_application", expect_arg_sub={"app_name": "xyz123"}, expect_defer=False)
    add("paraphrase", "Restore this window", expect_tool="window_control", expect_arg_sub={"action": "restore"}, expect_defer=False)
    add("paraphrase", "Close Notepad", expect_tool="close_application", expect_arg_sub={"app_name": "notepad"}, expect_defer=False)

    # 2. Whisper ASR Noisy Transcripts (12)
    add("asr_noise", "Oppan my downloads folder", expect_tool="open_user_folder", expect_defer=False)
    add("asr_noise", "Opan Notepad", expect_tool="open_application", expect_arg_sub={"app_name": "notepad"}, expect_defer=False)
    add("asr_noise", "Maximize hodpad windows", expect_tool="window_control", expect_arg_sub={"action": "maximize"}, expect_defer=False)
    add("asr_noise", "Maximize is not bad window", expect_tool="window_control", expect_arg_sub={"action": "maximize"}, expect_defer=False)
    add("asr_noise", "Minimize hodpad window", expect_tool="window_control", expect_arg_sub={"action": "minimize"}, expect_defer=False)
    add("asr_noise", "icker closegooglechrome", expect_tool="close_application", expect_arg_sub={"app_name": "google chrome"}, expect_defer=False)
    add("asr_noise", "Switch to note pad", expect_tool="window_control", expect_arg_sub={"action": "focus", "target": "notepad"}, expect_defer=False)
    add("asr_noise", "Bring up VS Code", expect_tool="open_application", expect_arg_sub={"app_name": "vscode"}, expect_defer=False)
    add("asr_noise", "Open file handling", expect_tool="open_user_folder", expect_defer=False)
    add("asr_noise", "Launch google chrome", expect_tool="open_application", expect_arg_sub={"app_name": "chrome"}, expect_defer=False)
    add("asr_noise", "Opn terminal", expect_tool="open_application", expect_defer=False)
    add("asr_noise", "Go back to the previous window", expect_tool="window_control", expect_arg_sub={"action": "switch_previous"}, expect_defer=False)

    # 3. Context-Dependent & Chrome Profile Follow-Ups (14)
    add("context", "Maximize it", expect_tool="window_control", expect_arg_sub={"action": "maximize", "target": ""}, ctx_preset="notepad_open")
    add("context", "Make it bigger", expect_tool="window_control", expect_arg_sub={"action": "maximize"}, ctx_preset="notepad_open")
    add("context", "Minimize it", expect_tool="window_control", expect_arg_sub={"action": "minimize", "target": ""}, ctx_preset="notepad_open")
    add("context", "Do that again", expect_tool="open_user_folder", ctx_preset="folder_opened")
    add("context", "Open the first one", expect_tool="select_chrome_profile", expect_arg_sub={"selector": "first"}, ctx_preset="chrome_picker")
    add("context", "Go on the second profile", expect_tool="select_chrome_profile", expect_arg_sub={"selector": "second"}, ctx_preset="chrome_picker")
    add("context", "Open the other one", expect_tool="select_chrome_profile", expect_arg_sub={"selector": "Trevor"}, ctx_preset="chrome_profile_default")
    add("context", "Open Trevor here", expect_tool="select_chrome_profile", expect_arg_sub={"selector": "Trevor"}, ctx_preset="chrome_picker")
    add("context", "Open Chrome in guest mode", expect_tool="select_chrome_profile", expect_arg_sub={"selector": "guest"})
    add("context", "Use this profile by default", expect_tool="manage_preferences", expect_arg_sub={"action": "set", "key": "preferred_chrome_profile"}, ctx_preset="chrome_profile_trevor")
    add("context", "No, I meant chrome", expect_tool="open_application", expect_arg_sub={"app_name": "chrome"}, ctx_preset="failed_edge")
    add("context", "Remember that this is my coding folder", expect_tool="manage_preferences", expect_arg_sub={"action": "set", "key": "folder_alias:coding folder"}, ctx_preset="folder_opened")
    add("context", "When I say browser, I mean Edge", expect_tool="manage_preferences", expect_arg_sub={"action": "set", "key": "preferred_browser", "value": "edge"})
    add("context", "What do you remember about me?", expect_tool="manage_preferences", expect_arg_sub={"action": "list"})

    # 4. Compound, Multi-Step, Web, Screen & Protected Literal Preservation (12)
    add("compound_literal", 'Open Notepad and type "oppan hodpad"', expect_kind="compound", expect_group="window_app", expect_defer=True, protect_literal="oppan hodpad")
    add("compound_literal", "Open Notepad and type Hello, I am IRA", expect_kind="compound", expect_group="window_app", expect_defer=True)
    add("compound_literal", "Open YouTube and search for lofi beats", expect_kind="compound", expect_group="web_media", expect_defer=True)
    add("compound_literal", "Open my downloads folder and find the latest PDF", expect_kind="compound", expect_group="files", expect_defer=True)
    add("compound_literal", "Find the latest PDF in my downloads folder", expect_kind="compound", expect_group="files", expect_defer=True)
    add("compound_literal", "Scroll down and click the second result", expect_kind="compound", expect_defer=True)
    add("compound_literal", "Tell me what is on my screen", expect_group="system", expect_defer=True)
    add("compound_literal", "Explain how CPU and RAM are doing right now", expect_group="system", expect_defer=True)
    add("compound_literal", "Open github.com", expect_group="web_media", expect_defer=True)
    add("compound_literal", "Set a reminder for 5 minutes to drink water", expect_group="memory_prefs", expect_defer=True)
    add("compound_literal", "Click the Save button", expect_tool="ui_click", expect_arg_sub={"target": "Save button"})
    add("compound_literal", "Forget my preference for profile", expect_tool="manage_preferences", expect_arg_sub={"action": "delete"})

    # 5. Story / Conversational / Cancellation (8)
    add("story_cancel", "Tell me a long story about a dragon", expect_kind="conversation_longform", expect_skip_tools=True, expect_defer=True)
    add("story_cancel", "Tell me a short funny story", expect_kind="conversation_longform", expect_skip_tools=True, expect_defer=True)
    add("story_cancel", "Anything", expect_kind="conversation_longform", expect_skip_tools=True, expect_defer=True, ctx_preset="story_offer")
    add("story_cancel", "Why is the sky blue?", expect_kind="conversation", expect_skip_tools=True, expect_defer=True)
    add("story_cancel", "Stop", expect_kind="cancel", expect_defer=False)
    add("story_cancel", "Stop talking", expect_kind="cancel", expect_defer=False)
    add("story_cancel", "Cancel", expect_kind="cancel", expect_defer=False)
    add("story_cancel", "Quiet", expect_kind="cancel", expect_defer=False)

    # 6. Ambiguity & Unseen Edge Cases (10)
    add("ambiguity_edge", "Open project on desktop", expect_kind="clarification", expect_ambiguous=True, expect_defer=False)
    add("ambiguity_edge", "Use this profile by default", expect_kind="clarification", expect_ambiguous=True, expect_defer=False)
    add("ambiguity_edge", "Remember that this is my coding folder", expect_kind="clarification", expect_ambiguous=True, expect_defer=False)
    add("ambiguity_edge", "Forget that preference", expect_kind="clarification", expect_ambiguous=True, expect_defer=False)
    add("ambiguity_edge", "Open my coding folder", expect_tool="open_user_folder", ctx_preset="pref_coding_alias")
    add("ambiguity_edge", "Can you close Google Chrome now", expect_tool="close_application", expect_arg_sub={"app_name": "google chrome"})
    add("ambiguity_edge", "Show my preferences", expect_tool="manage_preferences", expect_arg_sub={"action": "list"})
    add("ambiguity_edge", "Read file notes.txt in downloads", expect_group="files", expect_defer=True)
    add("ambiguity_edge", "Check the weather in Tokyo", expect_group="web_media", expect_defer=True)
    add("ambiguity_edge", "What is my battery level right now?", expect_group="system", expect_defer=True)

    return cases


def run_nlu_benchmark() -> Dict[str, Any]:
    """Executes all 70 NLU/hybrid benchmark cases cleanly inside an isolated tmp directory."""
    with tempfile.TemporaryDirectory(prefix="ira_bench_") as tmp_s:
        tmp_path = Path(tmp_s)
        orig_db = config.MEMORY_DB_PATH
        config.MEMORY_DB_PATH = str(tmp_path / "bench_memory.db")
        _c = memory.get_connection()
        _c.close()

        fake_desktop = tmp_path / "Desktop"
        (fake_desktop / "FileHandling").mkdir(parents=True)
        (fake_desktop / "Project Alpha").mkdir(parents=True)
        (fake_desktop / "Project Beta").mkdir(parents=True)
        fake_dl = tmp_path / "Downloads"
        fake_dl.mkdir(parents=True)
        fake_coding = tmp_path / "CodingWork"
        fake_coding.mkdir(parents=True)

        ls_path = tmp_path / "Local State"
        ls_path.write_text(
            json.dumps(
                {
                    "profile": {
                        "info_cache": {
                            "Default": {"name": "Your Chrome", "shortcut_name": "Divya Vikash"},
                            "Profile 1": {"name": "Trevor", "shortcut_name": "Trevor"},
                        }
                    }
                }
            ),
            encoding="utf-8",
        )
        fake_profiles = ui_perception.get_chrome_profiles(ls_path)

        patched_roots = {
            **windows_apps.KNOWN_USER_FOLDERS,
            "desktop": fake_desktop,
            "downloads": fake_dl,
        }

        cases = _build_benchmark_cases(fake_desktop)
        passed = 0
        failures: List[Dict[str, Any]] = []
        latencies_ms: List[float] = []

        try:
            with patch.dict(windows_apps.KNOWN_USER_FOLDERS, patched_roots, clear=False), \
                 patch("ui_perception.get_chrome_profiles", return_value=fake_profiles), \
                 patch("ui_perception.find_chrome_profile_picker_window", return_value=None):
                for c in cases:
                    memory.delete_preference("folder_alias:coding folder")
                    memory.delete_preference("preferred_browser")
                    memory.set_preference("preferred_browser", "chrome", category="app_alias")

                    wm = session_context.WorkingMemory()
                    preset = c.get("ctx_preset")
                    if preset == "notepad_open":
                        wm.update_window_state({"hwnd": 111, "title": "Untitled - Notepad", "process_name": "notepad.exe"})
                    elif preset == "folder_opened":
                        wm.last_opened_folder = str(fake_coding)
                        wm.last_action = {"tool_name": "open_user_folder", "args": {"folder": "downloads"}}
                    elif preset == "chrome_picker":
                        wm.chrome_profiles_visible = True
                        wm.set_pending_clarification("chrome_profile", "Which profile?", options=fake_profiles)
                    elif preset == "chrome_profile_default":
                        wm.chrome_profiles_visible = True
                        wm.last_chrome_profile = fake_profiles[0]
                        wm.set_pending_clarification("chrome_profile", "Which profile?", options=fake_profiles)
                    elif preset == "chrome_profile_trevor":
                        wm.last_chrome_profile = fake_profiles[1]
                    elif preset == "failed_edge":
                        wm.last_action = {"tool_name": "open_application", "args": {"app_name": "edge"}}
                    elif preset == "story_offer":
                        wm.set_pending_clarification("story_topic", "Would you like to hear a random story?")
                    elif preset == "pref_coding_alias":
                        memory.set_preference("folder_alias:coding folder", str(fake_coding), category="folder_alias")

                    engine = nlu.NaturalLanguageUnderstander(working_memory=wm)
                    t0 = time.perf_counter()
                    res = engine.interpret(c["prompt"], fast_enabled=True)
                    dt = (time.perf_counter() - t0) * 1000
                    latencies_ms.append(dt)

                    ok = True
                    reasons: List[str] = []
                    if c["expect_tool"] is not None and res.tool_name != c["expect_tool"]:
                        ok = False
                        reasons.append(f"tool {res.tool_name!r} != {c['expect_tool']!r}")
                    for ak, av in c["expect_arg_sub"].items():
                        got_v = str(res.tool_args.get(ak, "")).lower()
                        if av.lower() not in got_v:
                            ok = False
                            reasons.append(f"arg[{ak}]={got_v!r} missing {av!r}")
                    if c["expect_kind"] is not None and res.intent_kind != c["expect_kind"]:
                        ok = False
                        reasons.append(f"kind={res.intent_kind!r} != {c['expect_kind']!r}")
                    if c["expect_group"] is not None and res.tool_group != c["expect_group"]:
                        ok = False
                        reasons.append(f"group={res.tool_group!r} != {c['expect_group']!r}")
                    if c["expect_defer"] is not None and res.defer_to_llm is not c["expect_defer"]:
                        ok = False
                        reasons.append(f"defer={res.defer_to_llm} != {c['expect_defer']}")
                    if c["expect_ambiguous"] is not None and res.is_ambiguous is not c["expect_ambiguous"]:
                        ok = False
                        reasons.append(f"ambiguous={res.is_ambiguous} != {c['expect_ambiguous']}")
                    if c["expect_skip_tools"] is not None and res.skip_tools is not c["expect_skip_tools"]:
                        ok = False
                        reasons.append(f"skip_tools={res.skip_tools} != {c['expect_skip_tools']}")
                    if c["protect_literal"] and c["protect_literal"] not in res.normalized_command:
                        ok = False
                        reasons.append(f"literal {c['protect_literal']!r} mangled in {res.normalized_command!r}")

                    if ok:
                        passed += 1
                    else:
                        failures.append({"id": c["id"], "category": c["category"], "prompt": c["prompt"], "reasons": reasons})
        finally:
            config.MEMORY_DB_PATH = orig_db

        return {
            "total": len(cases),
            "passed": passed,
            "accuracy_pct": round(100.0 * passed / len(cases), 2),
            "avg_latency_ms": round(sum(latencies_ms) / max(len(latencies_ms), 1), 3),
            "failures": failures,
        }


def _sample_ollama_ps() -> str:
    try:
        out = subprocess.run(["ollama", "ps"], capture_output=True, text=True, timeout=5)
        return (out.stdout or "").strip()
    except Exception as e:
        return f"unavailable ({e})"


def run_live_ollama_benchmark() -> Dict[str, Any]:
    """Benchmarks real local Ollama `qwen2.5:3b` across baseline (34 schemas) vs Phase 1.5 (focused schemas)."""
    from bootstrap import OllamaBootstrapper, is_ollama_installed

    bs = OllamaBootstrapper(host=config.OLLAMA_HOST)
    if not bs.is_server_reachable(timeout=1.0, force_refresh=True):
        if not (is_ollama_installed() and bs.ensure_server_running()):
            return {"skipped": True, "reason": "Ollama server not reachable and could not start locally."}

    import agent as ira_agent

    probe_prompts = [
        {"prompt": "Open Notepad and type Hello IRA", "expected_group": "window_app", "expected_tools": {"open_application"}},
        {"prompt": "Find the latest PDF in my downloads folder", "expected_group": "files", "expected_tools": {"list_directory", "search_local_files"}},
        {"prompt": "Tell me a short story about the moon", "expected_group": "conversation", "expected_tools": set()},
        {"prompt": "Open FileHandling on my desktop", "expected_group": "files", "expected_tools": {"open_user_folder"}},
        {"prompt": "Select the second Chrome profile", "expected_group": "ui_chrome", "expected_tools": {"select_chrome_profile", "ui_click"}},
        {"prompt": "What do you remember about me?", "expected_group": "memory_prefs", "expected_tools": {"manage_preferences", "recall_memory"}},
    ]

    with tempfile.TemporaryDirectory(prefix="ira_llm_bench_") as tmp_s:
        orig_db = config.MEMORY_DB_PATH
        config.MEMORY_DB_PATH = str(Path(tmp_s) / "llm_bench.db")
        _c = memory.get_connection()
        _c.close()
        ag = ira_agent.VoiceAssistantAgent(init_whisper=False, init_tts=False, fast_commands_first=True)
        all_tools = ag._get_all_tools_schema()
        base_msg = [{"role": "system", "content": ira_agent.SYSTEM_PROMPT}]

        baseline_results = []
        focused_results = []
        try:
            for item in probe_prompts:
                p = item["prompt"]
                # 1. Baseline: unfiltered 34-tool schema
                t0 = time.perf_counter()
                resp_b = ag._chat_with_ollama(base_msg + [{"role": "user", "content": p}], tools_schema=all_tools, stream=False)
                dt_b = round((time.perf_counter() - t0) * 1000, 1)
                calls_b = [ag._extract_tc_fields(tc)[1] for tc in (resp_b.get("tool_calls") or [])]
                expected_set = item["expected_tools"]
                hit_b = (not calls_b) if not expected_set else any(c in expected_set for c in calls_b)
                baseline_results.append({"prompt": p, "ms": dt_b, "calls": calls_b, "schema_count": len(all_tools), "hit": hit_b})

                # 2. Phase 1.5 focused: domain subset / skip_tools=True + normalized phrasing
                interp = ag.nlu.interpret(p, fast_enabled=False)
                foc_schema = None if interp.skip_tools else ag._select_tools_for_group(all_tools, interp.tool_group, interp.normalized_command)
                t1 = time.perf_counter()
                resp_f = ag._chat_with_ollama(base_msg + [{"role": "user", "content": interp.normalized_command}], tools_schema=foc_schema, stream=False)
                dt_f = round((time.perf_counter() - t1) * 1000, 1)
                calls_f = [ag._extract_tc_fields(tc)[1] for tc in (resp_f.get("tool_calls") or [])]
                hit_f = (not calls_f) if not expected_set else any(c in expected_set for c in calls_f)
                focused_results.append({
                    "prompt": p,
                    "ms": dt_f,
                    "calls": calls_f,
                    "schema_count": 0 if foc_schema is None else len(foc_schema),
                    "hit": hit_f,
                })
        finally:
            ag.stop()
            config.MEMORY_DB_PATH = orig_db

    ps_snapshot = _sample_ollama_ps()
    return {
        "skipped": False,
        "model": config.OLLAMA_MODEL,
        "ollama_ps": ps_snapshot,
        "baseline_avg_ms": round(sum(r["ms"] for r in baseline_results) / len(baseline_results), 1),
        "baseline_accuracy_pct": round(100.0 * sum(1 for r in baseline_results if r["hit"]) / len(baseline_results), 1),
        "focused_avg_ms": round(sum(r["ms"] for r in focused_results) / len(focused_results), 1),
        "focused_accuracy_pct": round(100.0 * sum(1 for r in focused_results if r["hit"]) / len(focused_results), 1),
        "baseline_details": baseline_results,
        "focused_details": focused_results,
    }


def main() -> int:
    bench_dir = Path("benchmarks")
    bench_dir.mkdir(exist_ok=True)

    nlu_res = run_nlu_benchmark()
    live_res = run_live_ollama_benchmark() if "--live" in sys.argv else {"skipped": True, "reason": "Run with --live to benchmark local Ollama."}
    report = {
        "nlu_70_prompt_benchmark": nlu_res,
        "live_ollama_qwen25_3b": live_res,
    }
    out_file = bench_dir / "phase1_5_benchmark.json"
    out_file.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if nlu_res["accuracy_pct"] >= 90.0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
