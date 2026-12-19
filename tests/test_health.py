"""The connection light, and background jobs that always come to an end.

Run from the repo root:  python -m unittest discover -s tests

The cases behind it: the channel's numbers stood still for 66 days because
an expired YouTube sign-in read as "no channel connected"; and a ComfyUI
that had dropped out could only be noticed by a job that failed.
"""
import json
import shutil
import sys
import time
import types
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _test_root import ROOT as _ROOT  # noqa: E402  (before dream_step, see there)

import dream_step as ds  # noqa: E402
import generate_dream  # noqa: E402
import web_ui  # noqa: E402

try:
    import upload_dream
    from google.auth.exceptions import RefreshError, TransportError
except ImportError:  # Google's packages aren't installed here; they are on GitHub
    upload_dream = None


def tearDownModule():
    shutil.rmtree(_ROOT, ignore_errors=True)


class _Case(unittest.TestCase):
    def setUp(self):
        shutil.rmtree(_ROOT, ignore_errors=True)
        (_ROOT / "config").mkdir(parents=True)
        for name in ("A", "B"):
            (_ROOT / "projects" / name / "_data").mkdir(parents=True)
        (_ROOT / "config" / "config.json").write_text(json.dumps({
            "projects_root": str(_ROOT / "projects"), "ollama_url": "http://127.0.0.1:9",
            "comfyui_url": "http://127.0.0.1:9"}), encoding="utf-8")
        ds.resolve_project_globals("A")
        web_ui._HEALTH.clear()

    def patch(self, target, name, value):
        self.addCleanup(setattr, target, name, getattr(target, name))
        setattr(target, name, value)


class HealthTest(_Case):
    def setUp(self):
        super().setUp()
        self.comfyui, self.youtube, self.asked = True, "ok", []

        def probe():
            self.asked.append("comfyui")
            if not self.comfyui:
                raise ConnectionError("refused")
            return "http://gpu:8000"
        self.patch(generate_dream, "probe_comfyui", probe)
        stand_in = types.SimpleNamespace(sign_in_state=lambda folder: self.asked.append(folder) or self.youtube)
        previous = sys.modules.get("upload_dream")
        sys.modules["upload_dream"] = stand_in
        self.addCleanup(lambda: sys.modules.__setitem__("upload_dream", previous) if previous
                        else sys.modules.pop("upload_dream", None))
        self.patch(web_ui.time, "sleep", lambda _s: None)

    def ask(self, project="A", **more):
        return web_ui.h_health({"project": [project], **{k: [v] for k, v in more.items()}}, {})

    def test_both_are_asked_once_and_remembered(self):
        for _ in range(3):
            answer = self.ask()
        self.assertEqual((answer["comfyui"]["state"], answer["youtube"]["state"]), ("ok", "ok"))
        self.assertEqual(len(self.asked), 2)

    def test_check_again_really_asks_again(self):
        self.ask()
        self.comfyui = False
        self.assertEqual(self.ask()["comfyui"]["state"], "ok")
        down = self.ask(force="1")["comfyui"]
        self.assertEqual((down["state"], down["detail"]), ("down", "refused"))
        self.assertLess(abs(down["since"] - time.time()), 5)

    def test_one_missed_answer_is_not_an_outage(self):
        misses = [True]
        real = generate_dream.probe_comfyui
        self.patch(generate_dream, "probe_comfyui", lambda: (_ for _ in ()).throw(ConnectionError("busy"))
                   if misses and misses.pop() else real())
        self.assertEqual(self.ask()["comfyui"]["state"], "ok")

    def test_since_is_when_it_first_went_wrong(self):
        self.comfyui = False
        first = self.ask()["comfyui"]["since"]
        web_ui._HEALTH["comfyui"]["since"] = first - 600
        self.assertEqual(self.ask(force="1")["comfyui"]["since"], first - 600)

    def test_asking_for_one_project_does_not_switch_the_tool_to_it(self):
        # A page left open on B asks every minute while A may be rendering.
        self.ask(project="B")
        self.assertEqual(ds.PROJECT_DIR.name, "A")
        self.assertIn(_ROOT / "projects" / "B" / "_data" / "youtube", self.asked)

    def test_a_render_about_to_start_only_asks_comfyui(self):
        self.ask(only="comfyui", force="1")
        self.assertEqual(self.asked, ["comfyui"])


@unittest.skipIf(upload_dream is None, "needs the google packages")
class SignInTest(_Case):
    """upload_dream.sign_in_state with Google's answer replaced."""

    def setUp(self):
        super().setUp()
        self.folder = ds.DATA_DIR / "youtube"
        self.folder.mkdir()

    def state(self, refresh=None, valid=True, token=True):
        creds = types.SimpleNamespace(refresh_token="r", valid=valid, expired=not valid)

        def do_refresh(_request):
            if refresh:
                raise refresh
            creds.valid = True
        creds.refresh = do_refresh
        if token:
            (self.folder / "token.json.enc").write_bytes(b"{}")
        self.patch(upload_dream.secret_store, "decrypt_text", lambda _b: "{}")
        self.patch(upload_dream, "Credentials",
                   types.SimpleNamespace(from_authorized_user_info=lambda *_a: creds))
        return upload_dream.sign_in_state(self.folder)

    def test_a_sign_in_that_renews_is_ok(self):
        self.assertEqual(self.state(valid=False), "ok")

    def test_one_google_refuses_has_expired_even_if_todays_token_still_runs(self):
        self.assertEqual(self.state(refresh=RefreshError("invalid_grant"), valid=True), "expired")

    def test_no_network_is_not_an_expired_sign_in(self):
        self.assertEqual(self.state(refresh=TransportError("no route")), "unknown")

    def test_nobody_signed_in_yet(self):
        self.assertEqual(self.state(token=False), "not_connected")

    def test_the_upload_tab_says_expired_too(self):
        self.state(refresh=RefreshError("invalid_grant"))
        status = upload_dream.check_project_channel(self.folder, "chataimals")
        self.assertEqual((status["connected"], status["problem"]), (False, "expired"))


class JobsEndTest(_Case):
    def job(self, fn):
        job_id = web_ui._start_job("A", "test", [], fn)
        for _ in range(200):
            job = web_ui.JOBS[job_id]
            if job["status"] not in ("queued", "running"):
                return job
            time.sleep(0.01)
        self.fail("the job never ended")

    def test_a_job_that_exits_has_failed_with_its_reason(self):
        # It stayed "running" forever, and blocked the feedback queue with it.
        def refuse():
            raise SystemExit("[dream_step] #141: no script")
        job = self.job(refuse)
        self.assertEqual((job["status"], job["error"]), ("failed", "[dream_step] #141: no script"))

    def test_a_fault_in_the_tool_is_named_and_located_in_the_log(self):
        def broken():
            return {}["title"]
        job = self.job(broken)
        self.assertEqual(job["error"], "KeyError: 'title'")
        self.assertIn("in broken", "\n".join(job["log"]))

    def test_no_job_is_started_when_there_is_nothing_to_render(self):
        before = set(web_ui.JOBS)
        for rework in (False, True):
            self.assertEqual(web_ui.h_generate_or_rework({}, {"project": "A", "numbers": "5"}, rework), {"job_id": None})
        self.assertEqual(set(web_ui.JOBS), before)


if __name__ == "__main__":
    unittest.main()
