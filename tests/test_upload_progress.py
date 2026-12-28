"""An upload runs on the server, with a bar for each video and a log (v1.45.0).

Run from the repo root:  python -m unittest discover -s tests

Until then the page waited for one answer to the whole batch: nothing showed
how far it was, and closing the page lost the result.
"""
import contextlib
import io
import json
import shutil
import sys
import time
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _test_root import ROOT as _ROOT  # noqa: E402  (before dream_step, see there)

import dream_step as ds  # noqa: E402
import web_ui  # noqa: E402
from test_publish_page import run_js  # noqa: E402

try:
    import upload_dream
except ImportError:     # CI has no google packages
    upload_dream = None

PROJECT = "UploadProgressTest"
SCRIPT = """import sys
print("PROGRESS 0 4000000", flush=True)
sys.stderr.write("x" * 300000)
print("PROGRESS 3000000 4000000", flush=True)
print('{"ok": true, "url": "u"}')
"""


def tearDownModule():
    shutil.rmtree(_ROOT, ignore_errors=True)


@unittest.skipIf(upload_dream is None, "needs the google packages")
class SendTest(unittest.TestCase):
    def test_parts_are_what_youtube_takes(self):
        for size in (1, 9_000_000, 3_000_000_000):
            part = upload_dream.part_size(size)
            self.assertEqual(part % (256 * 1024), 0)
            self.assertLessEqual(size / part, 41)

    def test_it_says_how_far_it_is(self):
        answers = [(types.SimpleNamespace(resumable_progress=5), None), (None, {"id": "abc"})]
        request = types.SimpleNamespace(next_chunk=lambda num_retries: answers.pop(0))
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(upload_dream.send_file(request, 9), {"id": "abc"})
        self.assertEqual(out.getvalue().split("\n")[:2], ["PROGRESS 0 9", "PROGRESS 5 9"])


class ProgressTest(unittest.TestCase):
    def setUp(self):
        config = Path(_ROOT) / "config" / "config.json"
        config.parent.mkdir(parents=True, exist_ok=True)
        config.write_text(json.dumps({"projects_root": str(Path(_ROOT) / "projects"), "ollama_url": "http://127.0.0.1:9",
                                      "comfyui_url": "http://127.0.0.1:9", "creative_model": "none",
                                      "vision_model": "none"}), encoding="utf-8")
        self.data = ds.projects_root() / PROJECT / "_data"
        self.data.mkdir(parents=True, exist_ok=True)
        (self.data / "spec_004.json").write_text(json.dumps({"number": 4, "title": "The Frog"}), encoding="utf-8")
        ds.resolve_project_globals(PROJECT)
        self.addCleanup(web_ui.JOBS.clear)

    def test_the_subprocess_is_heard_while_it_runs(self):
        folder = Path(_ROOT) / "stand-in"
        folder.mkdir(exist_ok=True)
        (folder / "upload_dream.py").write_text(SCRIPT, encoding="utf-8")
        heard = []
        with mock.patch.object(ds, "PIPELINE_DIR", folder):
            code, parsed, out, err = ds._upload_dream_subprocess(on_sent=lambda *a: heard.append(a))
        self.assertEqual((code, parsed["url"], len(err)), (0, "u", 300000))
        self.assertEqual(heard, [(0, 4000000), (3000000, 4000000)])
        self.assertNotIn("PROGRESS", out)

    def job(self, numbers, results, answers=None):
        """One upload to its end. results: number -> (exit code, answer)."""
        def run(*args, on_sent=None):
            if "--find-conflicts" in args:
                return 0, {"ok": True, "conflicts": []}, "", ""
            if on_sent:
                on_sent(0, 4000000)
                on_sent(3000000, 4000000)
            code, parsed = results[int(args[1])]
            return code, parsed, "", ""
        with mock.patch.object(ds, "_upload_dream_subprocess", run), \
                mock.patch.object(ds, "diagnose_upload_video", lambda n: {"status": "ok"}):
            job_id = web_ui._start_upload(PROJECT, numbers, False, answers)
            for _ in range(200):
                job = web_ui.h_job({}, {}, job_id)
                if job["status"] not in ("queued", "running"):
                    return job
                time.sleep(0.02)
        self.fail("it never ended")

    def test_each_video_and_the_log(self):
        job = self.job([4, 5, 6], {4: (0, {"url": "u4"}), 5: (1, {"error": "no sign-in"})})
        self.assertEqual([(u["number"], u["state"]) for u in job["uploads"]], [(4, "done"), (5, "failed"), (6, "stopped")])
        self.assertEqual((job["uploads"][0]["title"], job["uploads"][0]["url"]), ("The Frog", "u4"))
        self.assertEqual(job["uploads"][1]["note"], "no sign-in")
        self.assertIn("#4: 75% of 4.0 MB sent", job["log"])
        self.assertIsNone(job["pending_confirmation"])
        json.dumps(job)

    def test_going_on_after_a_question_keeps_what_came_before(self):
        limit = {"error": "enough", "error_reason": "uploadLimitExceeded"}
        job = self.job([4, 5], {4: (0, {"url": "u4"}), 5: (1, limit)})
        self.assertEqual(job["pending_confirmation"]["remaining_numbers"], [5])
        self.assertEqual(job["uploads"][1]["state"], "limit")
        job = self.job([5], {5: (0, {"url": "u5"})})
        self.assertEqual([(u["number"], u["state"]) for u in job["uploads"]], [(4, "done"), (5, "done")])
        self.assertIn("u4", job["log"])
        self.assertIn("u5", job["log"])
        self.assertEqual(len(self.job([4], {4: (0, {"url": "u"})})["uploads"]), 1)

    def test_a_video_of_another_title_is_not_sent(self):
        folder = ds.projects_root() / PROJECT / "Reviewed" / f"{ds.get_episode_label()} #4 The Toad"
        folder.mkdir(parents=True, exist_ok=True)
        self.addCleanup(shutil.rmtree, folder)
        (folder / f"{folder.name}.mp4").write_bytes(b"x")
        heard = []
        with mock.patch.object(ds, "diagnose_upload_video", lambda n: {"status": "missing"}), \
                contextlib.redirect_stdout(io.StringIO()), \
                mock.patch.object(ds, "_upload_dream_subprocess", side_effect=AssertionError("nothing is sent")):
            ds.do_upload([4], False, progress=lambda n, **now: heard.append(now))
        self.assertEqual(heard[-1]["state"], "failed")
        self.assertIn('The video is "The Toad", but the title here is "The Frog"', heard[-1]["note"])

    def test_only_one_at_a_time(self):
        web_ui.JOBS["a"] = {"kind": "upload", "project": PROJECT, "status": "running", "numbers": [4]}
        with self.assertRaisesRegex(ValueError, "already running"):
            web_ui._start_upload(PROJECT, [5], False)
        self.assertEqual(web_ui.h_last_upload({"project": [PROJECT]}, {}), {"job_id": "a"})
        self.assertEqual(web_ui.h_last_upload({"project": ["Other"]}, {}), {"job_id": None})

    def test_an_error_leaves_no_bar_hanging(self):
        with mock.patch.object(ds, "do_upload", side_effect=lambda n, progress, **k: (progress(4, state="sending"), 1 / 0)):
            job_id = web_ui._start_upload(PROJECT, [4], False)
            for _ in range(200):
                if web_ui.JOBS[job_id]["status"] == "failed":
                    break
                time.sleep(0.02)
        self.assertEqual(web_ui.JOBS[job_id]["uploads"][0]["state"], "failed")
        self.assertIn("ZeroDivisionError", web_ui.JOBS[job_id]["error"])

    def test_another_project_opened_meanwhile_changes_nothing(self):
        (ds.projects_root() / "Other").mkdir(exist_ok=True)
        seen = []

        def run(*args, **kw):
            seen.append(ds.PROJECT_DIR.name)
            if "--find-conflicts" in args:
                return 0, {"ok": True, "conflicts": []}, "", ""
            ds.resolve_project_globals("Other")
            return 0, {"url": "u"}, "", ""
        with mock.patch.object(ds, "_upload_dream_subprocess", run), contextlib.redirect_stdout(io.StringIO()), \
                mock.patch.object(ds, "diagnose_upload_video", lambda n: {"status": "ok"}):
            ds.do_upload([4, 5], False)
        self.assertEqual(set(seen), {PROJECT})


@unittest.skipUnless(shutil.which("node"), "needs Node")
class PageTest(unittest.TestCase):
    def show(self, expr):   # Windows reads Node's dots in another encoding
        return json.loads(run_js(["uploadRuns", "uploadPart", "uploadPercent", "uploadState", "uploadHeading", "uploadDetail", "uploadLog"],
                                 ["UPLOAD_SAYS"], "const publishPage = {};", f"JSON.stringify({expr}).replaceAll('·', '|')"))

    def test_one_bar_for_the_whole_upload(self):
        job = '{status: "running", uploads: [{state: "done"}, {number: 4, state: "sending", sent: 3100000, total: 12400000}, {state: "waiting"}]}'
        self.assertEqual(self.show(f"[uploadHeading({job}), uploadPercent({job}), uploadState({job}.uploads[1]), uploadDetail({job})]"),
                         ["Uploading 2 of 3", 41, "25%", "#4, 3.1 of 12.4 MB. You can leave this page."])

    def test_how_it_ended(self):
        job = '{status: "done", uploads: [{state: "done"}, {number: 4, state: "%s", note: "No sign-in"}]}'
        for state, want in (("failed", "#4 was not uploaded. No sign-in"), ("ask", "#4 needs your answer.")):
            self.assertEqual(self.show("[uploadHeading(%s), uploadDetail(%s)]" % (job % state, job % state)),
                             ["Upload stopped | 1 of 2 uploaded", want])
        self.assertEqual(self.show('uploadHeading({status: "done", uploads: [{state: "done"}]})'), "Uploaded 1")

    def test_log_without_the_tools_own_names(self):
        self.assertEqual(self.show(r'uploadLog({log: "[10:00:00] [dream_step] >>> #4 stopped", error: "why"})'), "[10:00:00] #4 stopped\nwhy")


if __name__ == "__main__":
    unittest.main()
