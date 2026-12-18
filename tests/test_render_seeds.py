"""Which seeds a re-render uses.

Run from the repo root:  python -m unittest discover -s tests

The case behind it: every re-render from the web UI used the workflow
graph's saved seeds, the same pair for every Tale, so #144's takes 26-30
moved almost the same way whatever wording, weight or picture changed,
and there was no way to ask for different motion. Now a re-render reuses
the current video's own seeds (so a change is the only difference between
two takes) and New seed asks for fresh ones.
"""
import json
import shutil
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _test_root import ROOT as _ROOT  # noqa: E402  (before dream_step, see there)

import dream_step as ds  # noqa: E402
import web_ui  # noqa: E402

PROJECT = "SeedTest"
TITLE = "The Honey Badger's Anger Management"
FOLDER = f"Dream #144 {TITLE}"


def tearDownModule():
    shutil.rmtree(_ROOT, ignore_errors=True)


class RenderSeedsTest(unittest.TestCase):
    def setUp(self):
        shutil.rmtree(_ROOT, ignore_errors=True)
        (_ROOT / "config").mkdir(parents=True)
        self.project = _ROOT / "projects" / PROJECT
        self.data = self.project / "_data"
        self.data.mkdir(parents=True)
        (_ROOT / "config" / "config.json").write_text(json.dumps({
            "projects_root": str(_ROOT / "projects"),
            "ollama_url": "http://127.0.0.1:9", "comfyui_url": "http://127.0.0.1:9",
            "creative_model": "none", "vision_model": "none"}), encoding="utf-8")
        self.spec = {"number": 144, "title": TITLE, "premise": "p", "positive_prompt": "p",
                     "negative_prompt": "n", "description": "d", "tags": "t", "workflow": "fp8_t2v"}
        (self.data / "spec_144.json").write_text(json.dumps(self.spec), encoding="utf-8")
        (self.project / FOLDER).mkdir()
        (self.project / FOLDER / f"{FOLDER}.mp4").write_bytes(b"video")
        self.write_index([{"number": 144, "title": TITLE, "folder": FOLDER, "published": False, "seeds": [43, 42]}])
        ds.resolve_project_globals(PROJECT)

    def write_index(self, entries):
        (self.data / "index.json").write_text(json.dumps(entries), encoding="utf-8")

    def test_a_re_render_reuses_the_current_videos_seeds(self):
        args, note = ds.render_seed_args(144, self.spec, randomize_seeds=False)
        self.assertEqual(args, ["--seeds", "43,42"])
        self.assertIn("same seeds as the current video (43, 42)", note)

    def test_new_seed_asks_for_fresh_ones(self):
        args, note = ds.render_seed_args(144, self.spec, randomize_seeds=True)
        self.assertEqual(args, ["--randomize-seeds"])
        self.assertIn("new random seeds", note)

    def test_an_older_video_of_another_idea_lends_no_seeds(self):
        self.write_index([{"number": 144, "title": "Old", "folder": "Dream #144 Old", "seeds": [7, 8]}])
        args, note = ds.render_seed_args(144, self.spec, randomize_seeds=False)
        self.assertEqual(args, [])
        self.assertIn("workflow's saved seeds", note)

    def test_unusable_seeds_are_ignored(self):
        for seeds in ([], None, ["43", "42"], "43,42"):
            with self.subTest(seeds=seeds):
                self.write_index([{"number": 144, "title": TITLE, "folder": FOLDER, "seeds": seeds}])
                self.assertIsNone(ds.current_video_seeds(144, self.spec))

    def test_the_player_shows_each_videos_seeds(self):
        video = {v["folder"]: v for v in ds.list_media_folders(PROJECT)}[FOLDER]
        self.assertEqual(video["seeds"], [43, 42])

    def test_the_web_re_render_passes_the_choice_on(self):
        started = []
        real = web_ui._start_job
        web_ui._start_job = lambda *args, **kwargs: started.append(kwargs) or "job"
        try:
            for body, expected in (({}, False), ({"new_seed": True}, True), ({"new_seed": False}, False)):
                web_ui.h_generate_or_rework({}, dict({"project": PROJECT, "numbers": "144", "type": ""}, **body), True)
                self.assertIs(started[-1]["randomize_seeds"], expected)
        finally:
            web_ui._start_job = real


if __name__ == "__main__":
    unittest.main()
