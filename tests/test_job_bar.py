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
                         {"number": 7, "title": "Seven", "workflow": "workflow_api_fml2v"})
        self.assertEqual(self.job(numbers=[7])["title"], "Seven")

    def test_nothing_to_name_is_no_error(self):
        self.assertIsNone(self.job())
        self.assertEqual(self.job(current_number=8), {"number": 8, "title": "", "workflow": ""})
        self.assertIsNone(self.job(project=None, numbers=None))


class PageTest(unittest.TestCase):
    def test_the_bar_opens_its_page(self):
        self.assertIn("if (bar.goTo) openJobPage(bar);", PAGE)
        # A render always belongs to a video: nothing is called a test (the user, 23 December 2026).
        self.assertNotIn("test video", PAGE.lower())

    def test_the_end_of_a_page_stays_reachable_on_a_phone(self):
        """The user (25 December 2026): "if I need to get to the end I cant because it's covered"."""
        css = (Path(web_ui.__file__).parent / "static" / "app.css").read_text(encoding="utf-8")
        self.assertIn("setProperty('--job-bars'", PAGE)
        self.assertIn("calc(var(--bar) + 1rem + var(--job-bars, 0px))", css)
        self.assertIn("env(safe-area-inset-bottom, 0px) + var(--job-bars, 0px))", css)
        self.assertIn("body:has(.tl-pickbar) #job-bars {", css)

    def test_a_running_bar_folds_into_a_disc(self):
        """The user (25 December 2026): an arrow that collapses it into a floating rotating disc, a click expands it again."""
        code = PAGE.replace("\r\n", "\n")
        show = code[code.index("function showJobBar("):code.index("// Opens the page of the video a job bar is about.")]
        # Folding must not also open the video, so it is looked at first.
        self.assertLess(show.index("foldJobBars(true, bar.id); return;"), show.index("if (bar.goTo) openJobPage(bar);"))
        self.assertLess(show.index("foldJobBars(false, bar.id); return;"), show.index("if (bar.goTo) openJobPage(bar);"))
        # Only running work: how it ended is never hidden.
        self.assertIn("if (st === 'running' && jobBarsFolded()) {", show)
        self.assertIn("${st === 'running' ? '<button type=\"button\" class=\"job-bar-fold\"", show)


if __name__ == "__main__":
    unittest.main()
