"""Writing several scripts at once (v1.10.10).

Ticking five ideas and pressing Write scripts used to run five requests
one after another from the page, with only a line at the bottom of a long
page to say so: on a phone nothing seemed to happen, a closed page
stopped the rest, and #96's failure was never seen. Now it is one job on
the server, which the page follows with a status bar."""
import json
import shutil
import sys
import threading
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _test_root import ROOT as _ROOT  # noqa: E402  (before dream_step, see there)

import dream_step as ds  # noqa: E402
import web_ui  # noqa: E402

PROJECT = "WriteScriptsTest"
PAGE = web_ui.INDEX_HTML
CSS = (Path(web_ui.__file__).parent / "static" / "app.css").read_text(encoding="utf-8")


def tearDownModule():
    shutil.rmtree(_ROOT, ignore_errors=True)


class WriteJobTest(unittest.TestCase):
    def setUp(self):
        shutil.rmtree(_ROOT, ignore_errors=True)
        (_ROOT / "config").mkdir(parents=True)
        (_ROOT / "projects" / PROJECT / "_data").mkdir(parents=True)
        (_ROOT / "config" / "config.json").write_text(json.dumps({
            "projects_root": str(_ROOT / "projects"),
            "ollama_url": "http://127.0.0.1:9", "comfyui_url": "http://127.0.0.1:9",
            "creative_model": "none", "vision_model": "none"}), encoding="utf-8")
        ds.resolve_project_globals(PROJECT)
        self.written = []
        self.gate = threading.Event()
        self.gate.set()

        def fake(number, workflow, fields, note, verbose=False, **kw):
            self.gate.wait(5)
            if number == 96:
                raise SystemExit("[dream_step] the model gave no script.")
            self.written.append(number)
        self.real, ds.write_row_spec = ds.write_row_spec, fake

    def tearDown(self):
        self.gate.set()
        ds.write_row_spec = self.real
        with web_ui.JOBS_LOCK:
            web_ui.JOBS.clear()

    def start(self, numbers):
        return web_ui.h_write_scripts({}, {"project": PROJECT, "rows": [
            {"number": n, "type": "t2v", "fields": {}, "spec": True} for n in numbers]})

    def wait(self, job_id):
        for _ in range(200):
            job = web_ui.h_job({}, {}, job_id)
            if job["status"] not in ("queued", "running"):
                return job
            time.sleep(0.02)
        self.fail("the job never ended")

    def test_every_script_is_tried_and_each_result_is_kept(self):
        out = self.start([92, 96, 93])
        job = self.wait(out["job_id"])
        self.assertEqual(job["status"], "done")
        self.assertEqual(self.written, [92, 93])   # #96 failing didn't stop #93
        self.assertEqual([(r["number"], r["ok"]) for r in job["results"]], [(92, True), (96, False), (93, True)])
        self.assertEqual(job["results"][1]["error"], "the model gave no script.")
        self.assertIn("#96: FAILED", job["log"])
        self.assertIsNone(job["current_number"])

    def test_a_job_that_wrote_nothing_failed(self):
        # Review 2026-12-21: both ChatAiMals scripts failed, the job said "done".
        job = self.wait(self.start([96])["job_id"])
        self.assertEqual(job["status"], "failed")
        self.assertEqual(job["error"], "No script was written.")
        self.assertEqual([r["ok"] for r in job["results"]], [False])

    def test_it_shows_as_active_and_the_same_numbers_cant_start_twice(self):
        self.gate.clear()
        out = self.start([92, 93])
        active = web_ui.h_active_jobs({"project": [PROJECT]}, {})["jobs"]
        self.assertEqual([(j["kind"], j["numbers"]) for j in active], [("write", [92, 93])])
        with self.assertRaises(ValueError):
            self.start([93, 94])
        self.gate.set()
        self.wait(out["job_id"])
        self.start([93, 94])   # free again once it ended


class StatusBarTest(unittest.TestCase):
    def test_several_rows_go_to_the_job_and_the_bar_follows_it(self):
        self.assertIn("api('POST', '/api/manage/write-scripts'", PAGE)
        self.assertIn("if (selected.length > 1) {", PAGE)
        self.assertIn("Runs on the server, so you can leave this page.", PAGE)
        self.assertIn("`Writing scripts: ${results.length} of ${total} done`", PAGE)
        self.assertIn("resumeWriteJobs();", PAGE)

    def test_the_bar_sits_above_the_phone_bottom_bar(self):
        self.assertIn("#job-bars {", CSS)
        self.assertIn("bottom: calc(72px + env(safe-area-inset-bottom))", CSS)


if __name__ == "__main__":
    unittest.main()
