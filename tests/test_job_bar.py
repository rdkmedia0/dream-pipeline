"""The message about a running job says what it makes and opens it (v1.17.1).

Run from the repo root:  python -m unittest discover -s tests

The user (23 December 2026): "Clicking the render message should take a user
to the jobs page it's running", "It could also include what it is rendering".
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

PAGE = Path(web_ui.__file__).read_text(encoding="utf-8")


def tearDownModule():
    shutil.rmtree(_ROOT, ignore_errors=True)


class SubjectTest(unittest.TestCase):
    def setUp(self):
        self.data = _ROOT / "projects" / "Other" / "_data"
        self.data.mkdir(parents=True, exist_ok=True)
        (self.data / "spec_007.json").write_text(json.dumps({"title": "Seven", "workflow": "fml2v"}), encoding="utf-8")
        patch = mock.patch.object(ds, "projects_root", return_value=_ROOT / "projects")
        patch.start()
        self.addCleanup(patch.stop)

    def job(self, **more):
        job = {"status": "running", "log": [], "started_at": None, "project": "Other", "kind": "generate", "numbers": [7, 8], **more}
        with mock.patch.dict(web_ui.JOBS, {"j": job}), mock.patch.object(web_ui, "_comfyui_progress", return_value={}):
            return web_ui.h_job({}, None, "j")["subject"]

    def test_a_render_names_its_video_and_workflow(self):
        self.assertEqual(self.job(current_number=7),
                         {"number": 7, "title": "Seven", "workflow": "LTX-2.3: First Middle Last Frame"})
        self.assertEqual(self.job(numbers=[7])["title"], "Seven")

    def test_nothing_to_name_is_no_error(self):
        self.assertIsNone(self.job())
        self.assertEqual(self.job(current_number=8), {"number": 8, "title": "", "workflow": ""})
        self.assertIsNone(self.job(kind="workflow_wiring_test", project=None, numbers=None))

    def test_a_job_that_brings_its_own_keeps_it(self):
        self.assertEqual(self.job(subject={"filename": "x.json"}), {"filename": "x.json"})


class PageTest(unittest.TestCase):
    def test_the_bar_opens_its_page(self):
        self.assertIn("if (bar.goTo) openJobPage(bar);", PAGE)
        self.assertIn("goTo = subject.filename ? { workflow: subject.filename } : null", PAGE)


if __name__ == "__main__":
    unittest.main()
