"""Settings (v1.14.0).

Run from the repo root:  python -m unittest discover -s tests

Settings is one row per setting in four groups. Each row says what it is
set to, and each connection row says whether it works; a card on top says
what needs fixing first. Until then it was one long dialog of 12 sections
with Close at the bottom and every status in an OK/NOK pill. The page's own
JavaScript is run under Node (skipped where Node is missing).
"""
import json
import re
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _test_root import ROOT as _ROOT  # noqa: E402  (before dream_step, see there)

import dream_step as ds  # noqa: E402
import web_ui  # noqa: E402

SOURCE = Path(web_ui.__file__).read_text(encoding="utf-8")

# Every id the checks and autosave still fill in or read.
FORM_IDS = """cfg-comfyui-url cfg-ollama-url comfyui-h4-badge ollama-h4-badge gemini-h4-badge youtube-h4-badge
comfyui-download-wrap ollama-download-wrap cfg-models-status settings-models-status gemini-key-status
gemini-key-input-section gemini-key-input gemini-key-save-btn gemini-key-remove-btn gemini-key-replace-btn
gemini-models-status cfg-gemini-pay-guard-enabled cfg-gemini-pay-guard-limit gemini-usage-count
yt-client-secret-status yt-client-secret-file yt-client-secret-save-btn yt-client-secret-remove-btn
yt-client-secret-loaded cfg-creative-backend cfg-creative-model cfg-gemini-text-model creative-backend-ollama
creative-backend-gemini cfg-lock-creative-model cfg-spec-trend-mode cfg-spec-trend-excerpts
cfg-spec-trend-excerpts-row cfg-vision-backend cfg-vision-model cfg-gemini-vision-model vision-backend-ollama
vision-backend-gemini vision-backend-gemini-note cfg-kf-backend kf-gemini-model-wrap cfg-gemini-model
workflow-files-section cfg-reserve-limit cfg-stop-timeout cfg-projects-root""".split()
ROWS = "comfyui ollama gemini youtube writing vision pictures workflows reserve gpu theme folder".split()

CONFIG = {"comfyui_url": "http://gpu:8188", "ollama_url": "http://gpu:11434", "creative_backend": "ollama",
          "creative_model": "qwen3:14b", "vision_backend": "gemini", "vision_model": "", "gemini_vision_model": "g-v",
          "kf_backend": "first_local_rest_gemini", "gemini_model": "", "gemini_text_model": "",
          "gemini_pay_guard_enabled": True, "gemini_pay_guard_monthly_limit": 200, "reserve_limit": 3,
          "graceful_stop_timeout_s": 25, "projects_root": "", "pipeline_dir_parent": "/srv",
          "lock_creative_model": False, "spec_trend_mode_enabled": False, "spec_trend_include_script_excerpts": False}


def js_function(name):
    """One top-level function of the page, up to its closing brace."""
    m = re.search(rf"^(async )?function {name}\(", SOURCE, re.M)
    return SOURCE[m.start():SOURCE.index("\n}\n", m.start()) + 3]


def js_const(name):
    m = re.search(rf"^const {name} = ", SOURCE, re.M)
    return SOURCE[m.start():SOURCE.index(";\n", m.start()) + 2]


def run_js(functions, consts, setup, expr):
    code = ("const esc = s => String(s == null ? '' : s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/\"/g,'&quot;');\n"
            + "".join(js_const(c) for c in consts) + "".join(js_function(f) for f in functions)
            + setup + f"\nconsole.log(JSON.stringify({expr}));")
    out = subprocess.run(["node", "-e", code], capture_output=True, text=True, encoding="utf-8", timeout=30)
    if out.returncode:
        raise AssertionError(out.stderr)
    return json.loads(out.stdout)


FORM_FUNCS = ["stQ", "stTip", "stLabel", "stSwitch", "stSeg", "stRow", "stHelpLink", "settingsFormHtml"]
FORM_CONSTS = ["ST_TIPS", "ST_THEMES"]
LOCAL = "const localStorage = { getItem: () => 'forest' };\nconst location = { hostname: 'x.example', origin: 'https://x.example' };\n"


@unittest.skipUnless(shutil.which("node"), "needs Node")
class SettingsFormTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.html = run_js(FORM_FUNCS, FORM_CONSTS, LOCAL, f"settingsFormHtml({json.dumps(CONFIG)})")

    def test_every_id_the_checks_use_is_there_once(self):
        for id_ in FORM_IDS:
            self.assertEqual(self.html.count(f'id="{id_}"'), 1, id_)

    def test_one_row_per_setting_in_four_groups(self):
        self.assertEqual(re.findall(r'data-st-row="([a-z]+)"', self.html), ROWS)
        self.assertEqual(re.findall(r'<h3 class="cp-h" id="st-g-[a-z]+">([^<]+)</h3>', self.html),
                         ["Connections", "AI", "Videos", "This tool"])

    def test_every_question_mark_has_its_tip(self):
        asked = re.findall(r'aria-controls="st-tip-([a-z]+)"', self.html)
        self.assertTrue(asked)
        for key in asked:
            self.assertIn(f'id="st-tip-{key}"', self.html)
        tips = run_js([], ["ST_TIPS"], "", "ST_TIPS")
        self.assertEqual(sorted(set(asked)), sorted(tips))

    def test_values_come_from_the_config(self):
        self.assertIn('value="http://gpu:8188"', self.html)
        self.assertIn('<option value="first_local_rest_gemini" selected>', self.html)
        self.assertIn('<option value="gemini" selected>Gemini</option>', self.html)  # vision
        self.assertIn('id="cfg-gemini-pay-guard-enabled" checked', self.html)
        self.assertIn('data-st-theme="forest" aria-pressed="true"', self.html)
        self.assertIn('placeholder="Next to the tool (/srv)"', self.html)

    def test_text_in_the_page_is_escaped(self):
        html = run_js(FORM_FUNCS, FORM_CONSTS, LOCAL, 'settingsFormHtml({...%s, comfyui_url: \'"><b>x\'})' % json.dumps(CONFIG))
        self.assertNotIn('"><b>x', html)


def pill(cls, title=""):
    return {"cls": cls, "title": title}


def connections(pills, state, youtube_present=True):
    """stConnection for all four, with the pills and state given."""
    setup = (
        f"const PILLS = {json.dumps(pills)};\n"
        "const document = { getElementById: id => PILLS[id] ? { firstElementChild: {"
        " classList: { contains: c => c === PILLS[id].cls }, getAttribute: () => PILLS[id].title } } : { firstElementChild: null } };\n"
        f"const state = {json.dumps(state)};\nconst youtubeClientSecretPresent = {json.dumps(youtube_present)};\n"
        "const rows = {}; for (const k of ['comfyui', 'ollama', 'gemini', 'youtube']) rows[k] = stConnection(k);\n")
    return run_js(["stPill", "stConnection", "stStatusCard"], ["ST_NAMES"], setup,
                  "{rows, card: stStatusCard(rows, new Date(2026, 11, 22, 15, 2))}")


ALL_OK = {"comfyui-h4-badge": pill("badge-ok"), "ollama-h4-badge": pill("badge-ok"),
          "gemini-h4-badge": pill("badge-ok"), "youtube-h4-badge": pill("badge-ok")}
STATE_OK = {"stModelFiles": {"total": 9, "missing": 0}, "stOllamaModels": 4,
            "stGeminiKey": {"present": True, "enabled": True, "decryptable": True, "usage": 12}, "stYoutubeLoaded": True}


@unittest.skipUnless(shutil.which("node"), "needs Node")
class StatusTest(unittest.TestCase):
    def test_all_working(self):
        out = connections(ALL_OK, STATE_OK)
        self.assertEqual({k: r["summary"] for k, r in out["rows"].items()}, {
            "comfyui": "Answering · all 9 model files", "ollama": "Answering · 4 models",
            "gemini": "Key works · 12 pictures this month", "youtube": "Saved · used by every project"})
        self.assertEqual(out["card"]["state"], "ok")
        self.assertEqual(out["card"]["title"], "All connected")
        self.assertTrue(out["card"]["line"].startswith("Checked at "))

    def test_comfyui_answering_but_missing_files_needs_you(self):
        out = connections(ALL_OK, {**STATE_OK, "stModelFiles": {"total": 9, "missing": 2}})
        self.assertEqual(out["rows"]["comfyui"], {"state": "bad", "summary": "2 of 9 model files missing",
                                                  "title": "ComfyUI is missing model files"})
        self.assertEqual(out["card"]["first"], "comfyui")

    def test_one_down_names_it_and_says_why(self):
        pills = {**ALL_OK, "comfyui-h4-badge": pill("badge-danger", "Not answering: connection refused")}
        out = connections(pills, STATE_OK)
        self.assertEqual(out["card"], {"state": "bad", "title": "ComfyUI not answering",
                                       "line": "Not answering: connection refused", "first": "comfyui"})

    def test_two_down_are_counted_and_named(self):
        pills = {**ALL_OK, "comfyui-h4-badge": pill("badge-danger"), "ollama-h4-badge": pill("badge-danger")}
        out = connections(pills, STATE_OK)
        self.assertEqual(out["card"]["title"], "2 connections need you")
        self.assertIn("ComfyUI, Ollama", out["card"]["line"])

    def test_ollama_down_is_amber_while_gemini_covers(self):
        pills = {**ALL_OK, "ollama-h4-badge": pill("badge-warn", "Not answering: refused")}
        out = connections(pills, STATE_OK)
        self.assertEqual(out["rows"]["ollama"]["state"], "warn")
        self.assertEqual(out["rows"]["ollama"]["summary"], "Not answering · Gemini can stand in")
        self.assertEqual(out["card"]["state"], "ok")

    def test_no_gemini_key_is_amber_while_ollama_works(self):
        pills = {**ALL_OK, "gemini-h4-badge": pill("badge-warn")}
        state = {**STATE_OK, "stGeminiKey": {"present": False, "enabled": False}}
        out = connections(pills, state)
        self.assertEqual(out["rows"]["gemini"]["state"], "warn")
        self.assertEqual(out["rows"]["gemini"]["summary"], "No key saved")
        self.assertEqual(out["card"]["state"], "ok")

    def test_gemini_off_keeps_the_key(self):
        state = {**STATE_OK, "stGeminiKey": {"present": True, "enabled": False, "decryptable": True}}
        out = connections({**ALL_OK, "gemini-h4-badge": pill("badge-warn")}, state)
        self.assertEqual(out["rows"]["gemini"]["summary"], "Off · key kept")

    def test_no_youtube_file_is_optional(self):
        out = connections({**ALL_OK, "youtube-h4-badge": pill("badge-warn")}, STATE_OK, youtube_present=False)
        self.assertEqual(out["rows"]["youtube"], {"state": "warn", "summary": "No file saved", "detail": ""})
        self.assertEqual(out["card"]["state"], "ok")

    def test_a_saved_youtube_file_waits_for_the_sign_in(self):
        out = connections({**ALL_OK, "youtube-h4-badge": pill("badge-warn", "x")}, {**STATE_OK, "stYoutubeSignIn": True})
        self.assertEqual(out["rows"]["youtube"]["summary"], "Saved · sign in to finish")
        self.assertEqual(out["card"]["state"], "ok")

    def test_still_checking_says_so(self):
        out = connections({}, {**STATE_OK, "stGeminiKey": None, "stYoutubeLoaded": False})
        self.assertEqual({r["state"] for r in out["rows"].values()}, {"checking"})
        self.assertEqual(out["card"]["title"], "Checking connections...")


class DialogTest(unittest.TestCase):
    def test_title_and_close_at_the_top(self):
        modal = SOURCE[SOURCE.index('<div id="settings-modal"'):]
        modal = modal[:modal.index('<div id="settings-card-body">')]
        self.assertIn('role="dialog"', modal)
        self.assertIn('aria-labelledby="st-title"', modal)
        self.assertIn('aria-label="Close settings"', modal)
        self.assertIn("event.key === 'Escape'", modal)

    def test_theme_is_a_row_now(self):
        self.assertNotIn("theme-select", SOURCE)

    def test_test_all_connections_is_check_again_now(self):
        self.assertNotIn("testAllConnections", SOURCE)
        self.assertNotIn("settings-deps-status", SOURCE)

    def test_dialog_opens_at_what_is_broken_only_after_every_check(self):
        sync = js_function("stSync")
        self.assertIn("settled && !stUserTouched && !stAutoOpened", sync)


@unittest.skipUnless(shutil.which("node"), "needs Node")
class HelpLinkTest(unittest.TestCase):
    def test_help_opens_at_the_part_once(self):
        out = run_js(["helpSrc"], [], "const state = { helpPart: 'setup-gemini' };\n",
                     "[helpSrc(), helpSrc()]")
        self.assertEqual(out, ["/help#setup-gemini", "/help"])


class ConnectionErrorTest(unittest.TestCase):
    """What a row says when ComfyUI or Ollama doesn't answer. It used to be
    the raw error, e.g. "HTTP reachability check (config.json: ollama_url)
    -- <urlopen error [WinError 10061] No connection could be made...>"."""
    URL = "http://192.168.1.20:11434"

    def test_refused(self):
        import urllib.error
        e = urllib.error.URLError(ConnectionRefusedError(10061, "No connection could be made"))
        self.assertEqual(ds.plain_connection_error(self.URL, e),
                         "Nothing answers at http://192.168.1.20:11434. Check that it is running.")

    def test_timed_out(self):
        self.assertIn("took too long to answer", ds.plain_connection_error(self.URL, TimeoutError()))

    def test_unknown_host(self):
        import socket
        import urllib.error
        e = urllib.error.URLError(socket.gaierror(11001, "getaddrinfo failed"))
        self.assertEqual(ds.plain_connection_error("http://gpu-box:8188", e), "gpu-box can't be found. Check the address.")

    def test_http_error(self):
        import urllib.error
        e = urllib.error.HTTPError(self.URL, 502, "Bad Gateway", {}, None)
        self.assertEqual(ds.plain_connection_error(self.URL, e),
                         "http://192.168.1.20:11434 answered with error 502. Check the address.")

    def test_anything_else_keeps_its_text(self):
        self.assertEqual(ds.plain_connection_error(self.URL, ValueError("odd reply")),
                         "http://192.168.1.20:11434 didn't answer: odd reply")

    def test_the_check_uses_it(self):
        (_ROOT / "config").mkdir(parents=True, exist_ok=True)
        (_ROOT / "config" / "config.json").write_text(json.dumps({
            "projects_root": str(_ROOT / "projects"), "ollama_url": "http://127.0.0.1:9",
            "comfyui_url": "http://127.0.0.1:9"}), encoding="utf-8")
        rows = {r.get("service_key"): r for r in ds.check_dependencies({"ollama"}) if r.get("service_key")}
        self.assertFalse(rows["ollama"]["found"])
        self.assertNotIn("reachability", rows["ollama"]["note"])
        self.assertIn("http://127.0.0.1:9", rows["ollama"]["note"])


if __name__ == "__main__":
    unittest.main()
