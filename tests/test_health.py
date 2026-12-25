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

    def borrowed(self, handle):
        """This project's sign-in has expired; another project's works."""
        self.state(refresh=RefreshError("invalid_grant"))
        folder = upload_dream._secrets_base_dir() / "youtube"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "client_secret.json.enc").write_bytes(b"{}")
        other = types.SimpleNamespace(to_json=lambda: "{}")
        self.patch(upload_dream, "_find_reusable_credentials", lambda _c: other)
        self.patch(upload_dream, "query_channel", lambda _c: {"channel_title": "T", "channel_handle": handle})
        self.saved = []
        self.patch(upload_dream.secret_store, "write_encrypted", lambda *a: self.saved.append(a))

    def test_another_projects_sign_in_does_not_turn_the_light_green(self):
        self.borrowed("@other")
        self.assertEqual(upload_dream.sign_in_state(self.folder), "expired")
        status = upload_dream.check_project_channel(self.folder, "@mine")
        self.assertEqual((status["connected"], status["problem"], self.saved), (False, "expired", []))

    def test_a_borrowed_sign_in_for_the_right_channel_is_kept(self):
        self.borrowed("@Mine")
        status = upload_dream.check_project_channel(self.folder, "mine")
        self.assertEqual((status["connected"], status["matches"], len(self.saved)), (True, True, 1))

    def test_an_upload_with_an_expired_sign_in_says_what_to_do(self):
        self.state(refresh=RefreshError("invalid_grant"), valid=False)
        with self.assertRaisesRegex(upload_dream.ChannelProblem, "for @mine has expired. Connect the channel again"):
            upload_dream.get_authenticated_service(self.folder, "mine")

    def test_an_upload_never_goes_to_another_channel(self):
        self.state()
        self.patch(upload_dream, "build", lambda *_a, **_k: "client")
        self.patch(upload_dream, "query_channel", lambda _c: {"channel_title": "T", "channel_handle": "@other"})
        with self.assertRaisesRegex(upload_dream.ChannelProblem, "is for @other, and this project needs @mine"):
            upload_dream.get_authenticated_service(self.folder, "@mine")
        self.assertEqual(upload_dream.get_authenticated_service(self.folder, "@Other"), "client")

    def test_connecting_the_wrong_channel_keeps_the_old_sign_in(self):
        self.borrowed("@other")
        self.patch(upload_dream, "finish_redirect_flow", lambda *_a: types.SimpleNamespace(to_json=lambda: "{}"))
        with self.assertRaises(upload_dream.ChannelProblem):
            upload_dream.finish_project_channel_connect(None, "c", self.folder, "@mine")
        self.assertEqual(self.saved, [])
        upload_dream.finish_project_channel_connect(None, "c", self.folder, "@other")
        self.assertEqual(len(self.saved), 1)


@unittest.skipIf(upload_dream is None, "needs the google packages")
class GoogleReturnsTest(_Case):
    """Google comes back to the tool after Allow, where the key lets it."""
    HERE = "https://dream.example/youtube-sign-in"

    def test_which_keys_return_here(self):
        back = upload_dream.return_address
        web = {"web": {"redirect_uris": [self.HERE]}}
        self.assertEqual(back(web, "https://dream.example"), self.HERE)
        for origin in ("http://10.0.0.5:8420", None, "javascript:x"):
            with self.assertRaisesRegex(upload_dream.ChannelProblem, "redirect URIs"):
                back(web, origin)
        self.assertEqual(back({"installed": {}}, "http://localhost:8424"), "http://localhost:8424/youtube-sign-in")
        self.assertIsNone(back({"installed": {}}, "https://dream.example"))

    def test_a_key_without_this_address_is_not_saved(self):
        web = {"web": {"client_id": "a", "redirect_uris": ["https://other.example/x"]}}
        with self.assertRaisesRegex(ValueError, self.HERE):
            web_ui.h_youtube_client_secret_save({}, {"content": json.dumps(web), "origin": "https://dream.example"})
        with self.assertRaisesRegex(ValueError, "not the file"):
            web_ui.h_youtube_client_secret_save({}, {"content": "{}"})
        self.assertFalse(web_ui._client_secret_enc_path().is_file())

    def sign_in(self, answer):
        folder = web_ui._client_secret_enc_path()
        folder.parent.mkdir(parents=True, exist_ok=True)
        folder.write_bytes(b"x")
        self.patch(upload_dream.secret_store, "decrypt_text", lambda _b: json.dumps({"web": {
            "client_id": "a", "client_secret": "b", "auth_uri": "https://g.example/a", "token_uri": "https://g.example/t",
            "redirect_uris": [self.HERE]}}))
        got = []
        self.patch(upload_dream, "finish_project_channel_connect",
                   lambda flow, code, _dir, handle: got.append((flow.redirect_uri, code)) or {"channel_title": "Mine"})
        job = web_ui.h_youtube_project_channel_connect({}, {"project": "A", "origin": "https://dream.example"})["job_id"]
        self.wait(lambda: web_ui.JOBS[job].get("auth_url"))
        self.assertTrue(web_ui.JOBS[job]["auth_returns"])
        state = [k for k, p in web_ui._PENDING_YT_OAUTH.items() if p["job_id"] == job][0]
        page = web_ui._sign_in_page({"state": [state], **answer})
        self.wait(lambda: web_ui.JOBS[job]["status"] in ("done", "failed"))
        self.assertIn(f"'{job}'", page)
        self.assertIn("has ended", web_ui._sign_in_page({"state": [state], **answer}))   # only once
        return web_ui.JOBS[job], got

    def wait(self, ready):
        for _ in range(300):
            if ready():
                return
            time.sleep(.01)
        self.fail("waited too long")

    def test_allow_is_enough(self):
        job, got = self.sign_in({"code": ["c"]})
        self.assertEqual((job["status"], got), ("done", [(self.HERE, "c")]))

    def test_saying_no_ends_it(self):
        job, got = self.sign_in({"error": ["access_denied"]})
        self.assertEqual((job["status"], got), ("failed", []))
        self.assertIn("not allowed", job["error"])

    def test_a_new_file_ends_a_sign_in_begun_with_the_old_one(self):
        self.patch(upload_dream.secret_store, "write_encrypted", lambda *a: None)
        old = {"installed": {"client_id": "a", "client_secret": "b", "auth_uri": "https://g.example/a", "token_uri": "https://g.example/t"}}
        path = web_ui._client_secret_enc_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x")
        self.patch(upload_dream.secret_store, "decrypt_text", lambda _b: json.dumps(old))
        connect = {"project": "A", "origin": "https://dream.example"}
        first = web_ui.h_youtube_project_channel_connect({}, connect)["job_id"]
        self.wait(lambda: web_ui.JOBS[first].get("auth_url"))
        self.assertFalse(web_ui.JOBS[first]["auth_returns"])
        new = {"web": {**old["installed"], "redirect_uris": [self.HERE]}}
        web_ui.h_youtube_client_secret_save({}, {"content": json.dumps(new), "origin": "https://dream.example"})
        self.patch(upload_dream.secret_store, "decrypt_text", lambda _b: json.dumps(new))
        second = web_ui.h_youtube_project_channel_connect({}, connect)["job_id"]
        self.assertNotEqual(first, second)
        self.wait(lambda: web_ui.JOBS[first]["status"] == "failed" and web_ui.JOBS[second].get("auth_url"))
        self.assertIn("file was changed", web_ui.JOBS[first]["error"])
        self.assertTrue(web_ui.JOBS[second]["auth_returns"])
        self.assertEqual(web_ui._YOUTUBE_AUTH_JOBS.get("A"), second)     # the old one's end left it alone
        web_ui._end_waiting_sign_ins()
        self.wait(lambda: web_ui.JOBS[second]["status"] == "failed")

    def test_not_signed_in_yet_is_not_a_failed_check(self):
        self.patch(web_ui, "_load_youtube_test_creds", lambda: None)
        self.patch(web_ui, "_find_any_stored_youtube_token", lambda: None)
        self.assertTrue(web_ui.h_youtube_client_secret_test({}, {})["needs_sign_in"])

    def test_an_answer_nobody_asked_for_is_refused(self):
        page = web_ui._sign_in_page({"state": ["<b>x"], "code": ["c"]})
        self.assertIn("Not connected", page)
        self.assertNotIn("<b>x", page)


class ConnectTwoTest(_Case):
    def test_each_project_gets_its_own_sign_in(self):
        started = []
        self.patch(web_ui, "_run_job", lambda job, _f, folder, *a: started.append((job, folder.parent.parent.name, a[1])))
        web_ui._YOUTUBE_AUTH_JOBS.clear()
        self.addCleanup(web_ui._YOUTUBE_AUTH_JOBS.clear)
        a, b, again = [web_ui.h_youtube_project_channel_connect({}, {"project": p})["job_id"] for p in ("A", "B", "A")]
        self.assertNotEqual(a, b)
        self.assertEqual(a, again)
        for _ in range(100):
            if len(started) == 2:
                break
            time.sleep(.01)
        self.assertEqual(sorted(started), sorted([(a, "A", "A"), (b, "B", "B")]))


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
