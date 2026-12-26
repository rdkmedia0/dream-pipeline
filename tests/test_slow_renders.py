"""A slow or hanging render is pointed out, and approving a video while it
renders again is refused (v1.31.0).

Run from the repo root:  python -m unittest discover -s tests

December 2026: one render stood at 0% for 41 minutes and five took 10 to 30
minutes instead of 5, without a word. #148 was approved while it rendered
again: its folder was gone when the new video came, and that was lost.
"""
import json
import shutil
import sys
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _test_root import ROOT as _ROOT  # noqa: E402  (before dream_step, see there)

import dream_step as ds  # noqa: E402
import web_ui  # noqa: E402

SPEC = {"title": "Seven", "workflow": "fp8_t2v"}


def tearDownModule():
    shutil.rmtree(_ROOT, ignore_errors=True)


class SlowTest(unittest.TestCase):
    def setUp(self):
        self.data = _ROOT / "projects" / "Slow" / "_data"
        shutil.rmtree(self.data, ignore_errors=True)
        self.data.mkdir(parents=True)
        (self.data / "spec_007.json").write_text(json.dumps(SPEC), encoding="utf-8")
        for patch in (mock.patch.object(ds, "projects_root", return_value=_ROOT / "projects"),
                      mock.patch.dict(web_ui._COMFYUI_LAST_PROGRESS, {"moved_at": None})):
            patch.start()
            self.addCleanup(patch.stop)

    def note(self, minutes, moved=None, **more):
        web_ui._COMFYUI_LAST_PROGRESS["moved_at"] = moved and time.time() - moved * 60
        return web_ui._slow_note({"status": "running", "kind": "rework", "project": "Slow", "numbers": [7],
                                  "current_number": 7, "number_started_at": time.time() - minutes * 60, **more})

    def times(self, *minutes):
        for m in minutes:
            ds.note_render_seconds(self.data, SPEC, m * 60)

    def test_the_usual_time_needs_three_renders_and_a_bad_day_does_not_change_it(self):
        self.times(4, 5)
        self.assertIsNone(ds.usual_render_seconds(self.data, SPEC))
        self.times(4.5, 31, 19, 30)
        self.assertEqual(ds.usual_render_seconds(self.data, SPEC), 270)

    def test_only_the_last_ones_count(self):
        self.times(*[1] * 5, *[9] * ds.RENDER_TIMES_KEPT)
        self.assertEqual(ds.usual_render_seconds(self.data, SPEC), 540)

    def test_twice_the_usual_time_is_said(self):
        self.assertIsNone(self.note(30, moved=1))     # nothing to compare with
        self.times(4, 4.5, 5)
        self.assertIsNone(self.note(8, moved=1))
        said = self.note(12, moved=1)
        self.assertIn("Slower than usual: 12 min so far, usually 4.5 min.", said)
        self.assertIn("restart ComfyUI", said)

    def test_no_step_for_long_is_said_without_a_usual_time(self):
        self.assertIsNone(self.note(20, moved=9))
        self.assertIn("No progress for 12 min.", self.note(20, moved=12))
        # Left over from the render before this one.
        self.assertIsNone(self.note(5, moved=60))

    def test_waiting_for_comfyui_and_a_cancel_have_their_own_words(self):
        self.assertIsNone(self.note(40, moved=40, stage="waiting for ComfyUI"))
        self.assertIsNone(self.note(40, moved=40, cancelled=True))

    def test_the_job_carries_the_note(self):
        job = {"status": "running", "kind": "rework", "project": "Slow", "numbers": [7], "log": [], "started_at": 1,
               "current_number": 7, "number_started_at": 1}
        web_ui._COMFYUI_LAST_PROGRESS["moved_at"] = 1
        with mock.patch.dict(web_ui.JOBS, {"j": job}), mock.patch.object(web_ui, "_comfyui_progress", return_value={}):
            self.assertIn("No progress", web_ui.h_job({}, None, "j")["slow"])


class CancelTest(unittest.TestCase):
    def watch(self, answers, grace=0):
        seen, answers = [], iter(answers)

        def running():
            seen.append(web_ui._STILL_BUSY["since"])
            return next(answers)
        with mock.patch.object(web_ui, "_running_in_comfyui", running), mock.patch.object(web_ui, "_CANCEL_GRACE_S", grace), \
                mock.patch.object(web_ui, "_CANCEL_LOOK_EVERY_S", 0):
            web_ui._watch_cancelled({"a"})
        return [bool(s) for s in seen]

    def test_a_comfyui_that_goes_on_after_the_cancel_is_reported_until_it_stops(self):
        self.assertEqual(self.watch([{"a"}, {"a"}, None, {"b"}]), [False, True, True, True])
        self.assertIsNone(web_ui._STILL_BUSY["since"])

    def test_one_that_stops_in_time_is_not(self):
        self.assertEqual(self.watch([{"a"}, set()], grace=60), [False, False])


class FolderInUseTest(unittest.TestCase):
    def refuse(self, folder, **more):
        job = {"status": "running", "project": "Slow", "kind": "rework", "numbers": [7, 8, 9], **more}
        with mock.patch.dict(web_ui.JOBS, {"j": job}, clear=True):
            web_ui._refuse_folder_in_use("Slow", folder)

    def test_a_video_that_renders_or_will_render_stays(self):
        for folder in ("Tale #8 Eight", "Tale #9 Nine"):
            with self.assertRaisesRegex(ValueError, "is being rendered again"):
                self.refuse(folder, current_number=8)
        with self.assertRaises(ValueError):
            self.refuse("Tale #7 Seven", status="queued")

    def test_the_others_can_go(self):
        self.refuse("Tale #7 Seven", current_number=8)      # done in this batch
        self.refuse("Tale #10 Ten", current_number=8)
        self.refuse("Tale #8 Eight", status="done")
        self.refuse("Tale #8 Eight", kind="write")
        self.refuse("Tale #8 Eight", project="Other")


if __name__ == "__main__":
    unittest.main()
