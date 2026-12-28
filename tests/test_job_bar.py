"""The message about a running job says what it makes and opens it (v1.17.1).

Run from the repo root:  python -m unittest discover -s tests

The user (23 December 2026): "Clicking the render message should take a user
to the jobs page it's running", "It could also include what it is rendering".
"""
import json
import shutil
import subprocess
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


@unittest.skipUnless(shutil.which("node"), "needs node")
class OneRenderAtATimeTest(unittest.TestCase):
    """The user (28 December 2026): "Rendering #221, 3:21" stood above the title
    of #204. #221 had ended, but was still first in the list."""
    ENDED = {"status": "done", "project": "P", "numbers": [221], "current_number": 221, "elapsed_s": 201,
             "subject": {"number": 221, "title": "Raccoon", "workflow": "W"}}
    RUNS = {"status": "running", "project": "P", "numbers": [204], "current_number": 204, "elapsed_s": 62,
            "comfyui": "rendering", "percent": 66, "subject": {"number": 204, "title": "Doug", "workflow": "W"}}

    def bar(self, jobs, comfy=None):
        code = PAGE.replace("\r\n", "\n")
        part = code[code.index("function jobAtWork("):code.index("// Follows renders started earlier or somewhere else")]
        script = ("let shown; const showJobBar = b => { shown = b; }, comfyWaitingText = () => '', fmtRanges = n => n.join(', ');"
                  f"const comfyWork = {json.dumps(comfy)};{part}renderBarFrom({json.dumps(jobs)});console.log(JSON.stringify(shown));")
        done = subprocess.run(["node", "-"], input=script, capture_output=True, text=True, encoding="utf-8", timeout=30)
        self.assertEqual(done.returncode, 0, done.stderr)
        return json.loads(done.stdout)

    def test_number_time_title_and_page_are_of_the_same_render(self):
        for jobs in ([self.ENDED, self.RUNS], [self.RUNS, self.ENDED]):
            bar = self.bar(jobs)
            self.assertEqual(bar["title"], "Rendering #204, 1:02")
            self.assertEqual(bar["about"][0], "Doug")
            self.assertEqual(bar["goTo"]["number"], 204)

    def test_of_two_that_run_it_is_the_one_comfyui_has(self):
        waits = {**self.ENDED, "status": "running"}
        bar = self.bar([waits, self.RUNS], {"project": "P", "number": 204})
        self.assertEqual((bar["title"], bar["about"][0]), ("Rendering #204, 1:02", "Doug"))

    def test_when_all_ended_it_names_them_all(self):
        bar = self.bar([self.ENDED, {**self.RUNS, "status": "done"}])
        self.assertEqual((bar["state"], bar["title"]), ("done", "#204, 221 rendered"))

    def test_one_that_has_not_started_has_no_time(self):
        bar = self.bar([{"status": "queued", "project": "P", "numbers": [5], "subject": {"number": 5, "title": "Five"}}])
        self.assertEqual(bar["title"], "Rendering #5")


class ConsoleTest(unittest.TestCase):
    """The user (25 December 2026): "should we not be intercepting the same console log from comfyui"."""
    def job(self, **more):
        return {"status": "running", "log": [], "comfy_since": "2026-12-25T10:00:00", **more}

    def lines(self, job):
        return [line[11:] for line in job["log"]]     # without the time

    def test_only_what_came_since_the_job_started(self):
        entries = [{"t": "2026-12-25T10:00:00", "m": "the render before\n"}, {"t": "2026-12-25T10:00:05", "m": "[INFO] Prompt "}]
        with mock.patch.dict(web_ui.JOBS, {"j": self.job()}), \
                mock.patch.object(web_ui, "_comfy_log_entries", side_effect=lambda: list(entries)):
            web_ui._update_comfy_log("j")
            entries.append({"t": "2026-12-25T10:00:06", "m": "executed\n"})
            web_ui._update_comfy_log("j")
            web_ui._update_comfy_log("j")   # nothing twice
            self.assertEqual(self.lines(web_ui.JOBS["j"]), ["[comfyui] [info] Prompt executed"])

    def test_one_log_says_whose_each_line_is(self):
        """The user (26 December 2026): the two logs "can appear as one log with correct headers"."""
        job = self.job(project=None, kind="generate", numbers=[1], started_at=None)
        with mock.patch.dict(web_ui.JOBS, {"j": job}), mock.patch.object(web_ui, "_comfyui_progress", return_value={}):
            out = web_ui._LiveLog("j")
            out.write("[generate_dream] stage: making the video\n")
            web_ui._add_comfy_text(job, "[INFO] got prompt\n[WARNING] slow\nplain\n")
            out.write("no name\n\n")
            result = web_ui.h_job({}, None, "j")
        self.assertEqual([line[11:] for line in result["log"].split("\n")],
                         ["[generate_dream] stage: making the video", "[comfyui] [info] got prompt",
                          "[comfyui] [warning] slow", "[comfyui] plain", "[tool] no name", ""])
        self.assertEqual(result["stage"], "making the video")
        self.assertFalse([k for k in result if k.startswith("comfy_")])

    def test_a_job_without_comfyui_keeps_its_lines_as_they_are(self):
        with mock.patch.dict(web_ui.JOBS, {"j": {"log": []}}):
            web_ui._LiveLog("j").write("Connected as channel: X\n")
            self.assertEqual(self.lines(web_ui.JOBS["j"]), ["Connected as channel: X"])

    def test_a_comfyui_without_it_is_no_error(self):
        with mock.patch.object(web_ui.urllib.request, "urlopen", side_effect=OSError("404")):
            self.assertEqual(web_ui._comfy_log_entries(), [])

    def test_a_progress_bar_is_one_line_that_moves(self):
        job = self.job()
        web_ui._add_comfy_text(job, "a\r\n\x1b[32m 33%|#\x1b[0m\r")
        self.assertEqual(self.lines(job), ["[comfyui] a", "[comfyui]  33%|#"])
        job["log"].append("[10:00:00] [dream_step] ours")
        web_ui._add_comfy_text(job, " 66%|##\r100%|###")
        self.assertEqual(self.lines(job), ["[comfyui] a", "[comfyui] 100%|###", "[dream_step] ours"])
        web_ui._add_comfy_text(job, "\nb\n")
        self.assertEqual(self.lines(job), ["[comfyui] a", "[comfyui] 100%|###", "[dream_step] ours", "[comfyui] b"])

    def test_it_is_read_without_a_page_open_and_stops_with_the_job(self):
        job = self.job()
        def look(job_id):
            job["status"] = "done"
        with mock.patch.dict(web_ui.JOBS, {"j": job}), mock.patch.object(web_ui, "_COMFY_LOG_EVERY_S", 0), \
                mock.patch.object(web_ui, "_update_comfy_log", side_effect=look) as update:
            web_ui._follow_comfy_log("j")
        update.assert_called_once_with("j")

    def test_the_node_that_runs_is_named(self):
        queue = {"queue_running": [[0, "id", {"5:1": {"class_type": "VAEDecodeTiled", "_meta": {"title": "Decode"}}}]]}
        reply = mock.MagicMock()
        reply.__enter__.return_value.read.return_value = json.dumps(queue).encode()
        with mock.patch.object(web_ui.urllib.request, "urlopen", return_value=reply), \
                mock.patch.dict(web_ui._COMFYUI_LAST_PROGRESS, {"percent": None, "node": "5:1"}):
            out = web_ui._comfyui_progress()
        self.assertEqual(out["node"], "Decode")
        self.assertNotIn("percent", out)


class OnlyTheNewVideoTest(unittest.TestCase):
    def test_a_finished_render_leaves_the_rest_alone(self):
        """The user (25 December 2026): "We only need to refresh the one new generated video not the whole page."""
        code = PAGE.replace("\r\n", "\n")
        follow = code[code.index("async function followRenderJobs("):code.index("function setRenderBusy(")]
        self.assertIn("await renderLanded(", follow)
        self.assertNotIn("reloadTalesRows", follow)
        # Declared inside the loop, the jobs were gone by the time it refreshed.
        self.assertLess(follow.index("let jobs;"), follow.index("for (;;)"))
        end = code[code.index("async function pollManageJobs("):code.index("function applyResultsHtmlFollowingLogTail(")]
        self.assertIn("await renderLanded(", end)
        self.assertIn("await loadManageTable({ quiet: true });", end)
        self.assertIn("if (old) { loaded.delete(v.getAttribute('src')); v.replaceWith(old); }", code)


class FullLogTest(unittest.TestCase):
    """The user (25 December 2026): the Detailed log box had to be ticked before
    anything went wrong. Now everything is recorded, and folded away."""
    def test_there_is_no_box_and_nothing_asks_for_it(self):
        self.assertNotIn("manage-verbose", PAGE)
        self.assertNotIn("Detailed log", PAGE)

    def test_a_render_records_its_command_and_script(self):
        with mock.patch.object(web_ui, "_start_job", return_value="j") as start, \
                mock.patch.object(web_ui, "_project_from_body", return_value="P"), \
                mock.patch.object(web_ui.ds, "parse_number_spec", return_value=[1]), \
                mock.patch.object(web_ui.ds, "compute_status", return_value={"specced": [1], "rendered": [1]}):
            web_ui.h_generate_or_rework({}, {"project": "P", "numbers": "1"}, "rework")
        self.assertIs(start.call_args.kwargs["verbose"], True)

    def test_a_save_says_how_it_went_and_folds_the_log(self):
        code = PAGE.replace("\r\n", "\n")
        part = code[code.index("function saveResultsHtml("):code.index("function logHtml(")]
        self.assertIn("renderFailureCallout(", part)
        self.assertIn("logHtml(log)", part)
        self.assertNotIn("ComfyUI log", PAGE)

    def test_the_log_stays_where_it_is_read(self):
        """The user (26 December 2026): "should scroll from the bottom and stick while selected then resume when clicked out"."""
        code = PAGE.replace("\r\n", "\n")
        part = code[code.index("function applyResultsHtmlFollowingLogTail("):code.index("function showResult(html)")]
        self.assertIn("if (n !== log) n.remove();", part)       # the box is kept, not built again
        self.assertLess(part.index("logHold.text = text; return;"), part.index("pre.textContent = text;"))
        self.assertIn("if (pre) holdLog(pre, true); else releaseLog();", code)


if __name__ == "__main__":
    unittest.main()
