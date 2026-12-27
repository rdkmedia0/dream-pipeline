"""What ComfyUI is busy with shows on every video's page (v1.37.0).

Run from the repo root:  python -m unittest discover -s tests

The user (26 December 2026): "when comfyui is rendering a video you cannot
render an image on the same service but its not visible if navigated to a
different video", "if there is a queue of jobs that should be clear also".
"""
import json
import shutil
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _test_root import ROOT as _ROOT  # noqa: E402  (before dream_step, see there)

import dream_step as ds  # noqa: E402
import web_ui  # noqa: E402


def tearDownModule():
    shutil.rmtree(_ROOT, ignore_errors=True)


def job(numbers, status="running", kind="rework", project="P", **more):
    return {"status": status, "kind": kind, "project": project, "numbers": numbers, **more}


class WorkTest(unittest.TestCase):
    def setUp(self):
        self.jobs, self.drawing, self.queue = {}, {}, []
        for name, value in (("JOBS", self.jobs), ("DRAWING", self.drawing), ("FEEDBACK_QUEUE", self.queue),
                            ("_comfy_log_entries", list)):
            patch = mock.patch.object(web_ui, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def work(self):
        w = web_ui._comfyui_work()
        return w and (w["kind"], w["project"], w["number"], [(x["project"], x["number"]) for x in w["waiting"]])

    def test_nothing_running(self):
        self.jobs.update(a=job([1], "done"), b=job([2], kind="write"), c=job([3], cancelled=True))
        self.assertIsNone(self.work())

    def test_what_is_left_of_a_job_waits(self):
        self.jobs["a"] = job([1, 2, 3, 4], current_number=2)
        self.assertEqual(self.work(), ("video", "P", 2, [("P", 3), ("P", 4)]))

    def test_other_jobs_and_feedback_wait_behind_it(self):
        self.jobs.update(a=job([5], "queued"), b=job([1, 2], current_number=1), c=job([7], project="Other"))
        self.queue.append({"project": "P", "number": 9})
        self.assertEqual(self.work(), ("video", "P", 1, [("P", 5), ("P", 2), ("Other", 7), ("P", 9)]))

    def test_a_picture_was_there_first(self):
        self.drawing["k"] = {"project": "P", "number": 6, "slot": "first"}
        self.jobs["a"] = job([1])
        self.assertEqual(self.work(), ("picture", "P", 6, [("P", 1)]))

    def test_every_page_is_told(self):
        data = _ROOT / "projects" / "Other" / "_data"
        data.mkdir(parents=True, exist_ok=True)
        (data / "spec_007.json").write_text(json.dumps({"title": "Seven"}), encoding="utf-8")
        self.jobs["a"] = job([7], project="Other")
        with mock.patch.object(ds, "projects_root", return_value=_ROOT / "projects"), \
                mock.patch.object(web_ui, "_project_from_qs", return_value="P"):
            out = web_ui.h_active_jobs({}, None)
        self.assertEqual(out["jobs"], [])     # another project's job
        self.assertEqual((out["comfyui"]["project"], out["comfyui"]["title"]), ("Other", "Seven"))

    def draw(self, **more):
        body = {"project": "P", "number": 3, "slot": "first", "type": "fml", "prompt_text": "a cat", **more}
        with mock.patch.object(web_ui, "_project_from_body", return_value="P"), \
                mock.patch.object(web_ui, "_workflow_of", return_value=("fml2v", None)), \
                mock.patch.object(ds, "DATA_DIR", _ROOT), mock.patch.object(ds, "refuse_if_locked"), \
                mock.patch.object(ds, "picture_service", return_value="local"), \
                mock.patch.object(ds, "generate_keyframe_image_to_slot", side_effect=self.drawn):
            return web_ui.h_manage_generate_keyframe_image({}, body)

    def drawn(self, *args, **kwargs):
        self.seen = self.work()
        print("[generate_dream] stage: drawing the first picture")
        if self.fails:
            raise RuntimeError("no")
        return {"path": "x"}

    seen, fails = None, False

    def test_drawing_is_refused_while_comfyui_works(self):
        self.jobs["a"] = job([1, 2], current_number=1)
        with self.assertRaisesRegex(ValueError, "rendering the video for #1 in P. Waiting: #2. Draw this picture when they are all done"):
            self.draw()
        self.assertIsNone(self.seen)
        self.draw(draw_with="gemini")   # another service
        self.assertEqual(self.seen[0], "video")

    def test_a_drawing_shows_until_it_ends(self):
        self.draw()
        self.assertEqual(self.seen, ("picture", "P", 3, []))
        self.assertIsNone(self.work())
        self.fails = True
        with self.assertRaises(RuntimeError):
            self.draw()
        self.assertIsNone(self.work())

    def test_a_drawing_has_a_log_like_a_render(self):
        """ComfyUI's lines too, and read while it runs (v1.42.0)."""
        entries = [{"t": "2026-12-27T10:00:00.0", "m": "older\n"}]

        def look():
            now = list(entries)
            entries.append({"t": "2026-12-27T10:00:05.0", "m": "Requested to load Flux2\n"})
            return now
        with mock.patch.object(web_ui, "_comfy_log_entries", side_effect=look), \
                mock.patch.object(web_ui.threading, "Thread"):
            self.draw(job_id="abcdef123456")
        done = self.jobs["abcdef123456"]
        self.assertEqual((done["status"], done["kind"], done["numbers"]), ("done", "picture", [3]))
        log = "\n".join(done["log"])
        self.assertIn("[generate_dream] stage: drawing the first picture", log)
        self.assertIn("[comfyui] Requested to load Flux2", log)
        self.assertNotIn("older", log)
        self.assertEqual(done["stage"], "drawing the first picture")

    def test_a_failed_drawing_keeps_its_log_and_its_reason(self):
        self.fails = True
        with self.assertRaisesRegex(RuntimeError, "no"):
            self.draw(job_id="abcdef123457")
        failed = self.jobs["abcdef123457"]
        self.assertEqual((failed["status"], failed["error"]), ("failed", "no"))
        self.assertTrue(failed["log"])

    def test_a_drawing_that_is_refused_or_drawn_elsewhere_has_no_job(self):
        self.draw(job_id="abcdef123458", draw_with="gemini")
        for bad in ("../x", "short"):
            with self.assertRaisesRegex(ValueError, "bad job id"):
                self.draw(job_id=bad)
        self.assertEqual(self.jobs, {})
        self.draw(job_id="abcdef123459")
        with self.assertRaisesRegex(ValueError, "in use"):
            self.draw(job_id="abcdef123459")

    def test_a_feedback_video_stays_in_the_queue_until_its_turn(self):
        self.queue.append({"project": "P", "number": 9})
        seen = []

        def active():
            seen.append(len(self.queue))
            return len(seen) < 3

        def start(*args, job_id=None, **kwargs):
            self.jobs[job_id] = job([9], "done")
        with mock.patch.object(web_ui, "_any_other_job_active", side_effect=active), \
                mock.patch.object(web_ui, "_start_job", side_effect=start), \
                mock.patch.object(web_ui.time, "sleep"), mock.patch.object(ds, "resolve_project_globals"):
            web_ui._run_feedback_queue()
        self.assertEqual((seen, self.queue), ([1, 1, 1], []))


if __name__ == "__main__":
    unittest.main()
