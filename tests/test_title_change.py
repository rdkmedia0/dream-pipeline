"""A new title on a number that already has a video.

Run from the repo root:  python -m unittest discover -s tests

The case behind it: #152's title was changed, and the tool then refused to
render it until its old video was renamed in Videos. Now the save asks what
happens to that video, and does it.
"""
import json
import shutil
import unittest
from unittest import mock

from test_change_number import DEER, FROG, PROJECT, Fixture, _ROOT

import dream_step as ds  # noqa: E402
import web_ui  # noqa: E402

NEW = "The Reindeer's Sledge"
PROMPT = "Neon style. A reindeer pulls a sledge over the snow."


def tearDownModule():
    shutil.rmtree(_ROOT, ignore_errors=True)


class TitleChangeTest(Fixture):
    def setUp(self):
        super().setUp()
        (self.project / f"Tale #5 {DEER}" / "reserve" / "20300101T000000Z" / "video.mp4").write_bytes(b"earlier")
        self.addCleanup(mock.patch.stopall)
        self.ai = mock.patch.object(ds, "_creative_completion", side_effect=RuntimeError("no AI here")).start()

    def save_title(self, n=5, title=NEW, choice=None, **more):
        fields = {"title": title, "premise": "p2", "positive_prompt": PROMPT, "negative_prompt": "blurry",
                  "description": "d2", "tags": "t2", **more.pop("fields", {})}
        return web_ui.h_spec_row_save({}, {"project": PROJECT, "number": n, "type": "t2v", "fields": fields,
                                           "text_only": True, "title_choice": choice, **more})

    def ask(self, n, title):
        return web_ui.h_title_change({"project": [PROJECT], "number": [str(n)], "title": [title]}, {})["question"]

    def video_titles(self):
        return {v["number"]: v["title"] for v in ds.list_media_folders(PROJECT)}

    def kept(self):
        """Everything but the pictures waiting: any save may file those with their video."""
        return {k: v for k, v in self.everything().items() if not k.endswith(".png")}

    def test_asks_only_when_a_video_would_be_left_behind(self):
        self.assertIsNone(self.ask(5, DEER))
        self.assertIsNone(self.ask(4, "Another Owl"))      # a script, no video
        self.assertIsNone(self.ask(3, "Another Idea"))
        q = self.ask(5, NEW)
        self.assertEqual((q["old_title"], q["earlier"], q["end"], q["refused"]), (DEER, 1, 6, {}))
        self.assertEqual(self.ask(5, "")["title"], "")     # the AI writes one

    def test_without_a_choice_nothing_is_saved(self):
        before = self.everything()
        result = self.save_title()
        self.assertFalse(result["ok"])
        self.assertIn("rename, move or delete", result["log"])
        self.assertEqual(self.everything(), before)

    def test_the_same_title_saves_as_before(self):
        self.assertTrue(self.save_title(title=DEER)["ok"])
        self.assertEqual(self.load("spec_005.json")["description"], "d2")

    def test_rename_takes_the_earlier_versions_along(self):
        result = self.save_title(choice="rename")
        self.assertTrue(result["ok"], result["log"])
        folder = self.project / f"Tale #5 {NEW}"
        self.assertEqual((folder / f"Tale #5 {NEW}.mp4").read_bytes(), DEER.encode())
        self.assertTrue((folder / "reserve" / "20300101T000000Z").is_dir())
        self.assertFalse((self.project / f"Tale #5 {DEER}").exists())
        self.assertEqual(self.load("spec_005.json")["title"], NEW)
        self.assertEqual(self.lines()[5]["folder"], f"Tale #5 {NEW}")
        self.assertEqual(ds.render_blockers(5, self.load("spec_005.json")), [])

    def test_move_gives_the_old_video_a_new_number_with_its_script(self):
        result = self.save_title(choice="move")
        self.assertTrue(result["ok"], result["log"])
        self.assertEqual(self.video_titles(), {2: FROG, 6: DEER})
        self.assertTrue((self.project / f"Tale #6 {DEER}" / "reserve" / "20300101T000000Z").is_dir())
        old, new = self.load("spec_006.json"), self.load("spec_005.json")
        self.assertEqual((old["title"], old["positive_prompt"], old["number"]), (DEER, "p", 6))
        self.assertEqual((new["title"], new["positive_prompt"], new["number"]), (NEW, PROMPT, 5))
        self.assertNotIn("fml2v_first_image", new)
        self.assertEqual(old["fml2v_first_image"], f"Tale #6 {DEER}/1.png")
        listed = (self.data / "concepts.md").read_text(encoding="utf-8")
        self.assertIn(f"Tale #5: {NEW}", listed)
        self.assertIn(f"Tale #6: {DEER}", listed)
        self.assertEqual(listed.count("Tale #5:"), 1)
        self.assertEqual(ds.render_blockers(5, new), [])

    def test_delete_removes_the_video_and_its_earlier_versions(self):
        result = self.save_title(choice="delete")
        self.assertTrue(result["ok"], result["log"])
        self.assertEqual(self.video_titles(), {2: FROG})
        self.assertEqual(self.load("spec_005.json")["title"], NEW)
        self.assertNotIn(5, self.lines())
        self.assertFalse((self.data / "uploads" / "5").exists())
        # its pictures stay, as earlier ones
        self.assertEqual(sum(p.suffix == ".png" for p in (self.data / "earlier_pictures" / "5").rglob("*")), 2)

    def test_what_is_on_youtube_is_not_deleted(self):
        before = self.everything()
        self.assertIn("delete", self.ask(2, NEW)["refused"])
        result = self.save_title(n=2, choice="delete")
        self.assertFalse(result["ok"])
        self.assertIn("on YouTube", result["log"])
        self.assertEqual(self.everything(), before)
        # A title can be corrected there; another script can't be saved with it.
        self.assertFalse(self.save_title(n=2, choice="rename")["ok"])
        own = {"negative_prompt": "blurry", **{k: self.load("spec_002.json")[k] for k in ("positive_prompt",)}}
        self.assertTrue(self.save_title(n=2, choice="rename", fields=own)["ok"])
        self.assertTrue(self.lines()[2]["published"])

    def test_after_its_date_it_keeps_its_number(self):
        with mock.patch.object(ds, "date_passed", return_value=True):
            self.assertIn("move", self.ask(5, NEW)["refused"])
            self.assertFalse(self.save_title(choice="move")["ok"])
        self.assertEqual(self.video_titles()[5], DEER)

    def test_two_videos_can_only_be_deleted(self):
        self.video(5, DEER, "Reviewed")
        self.assertEqual(set(self.ask(5, NEW)["refused"]), {"rename", "move"})
        self.assertTrue(self.save_title(choice="delete")["ok"])
        self.assertEqual(self.video_titles(), {2: FROG})

    def test_a_script_that_fails_leaves_every_video_alone(self):
        before = self.kept()
        for choice in ds.TITLE_CHOICES:
            result = self.save_title(choice=choice, text_only=False, fields={"description": ""})
            self.assertFalse(result["ok"])
            self.assertEqual(self.kept(), before, choice)

    def test_a_failed_move_puts_the_script_back(self):
        before = self.kept()
        with mock.patch.object(ds, "swap_numbers", side_effect=SystemExit("no")):
            self.assertFalse(self.save_title(choice="move")["ok"])
        self.assertEqual(self.kept(), before)

    def test_not_while_it_is_rendering(self):
        job = {"status": "running", "project": PROJECT, "kind": "rework", "numbers": [5]}
        with mock.patch.dict(web_ui.JOBS, {"x": job}):
            result = self.save_title(choice="rename")
        self.assertFalse(result["ok"])
        self.assertIn("being rendered", result["log"])
        self.assertEqual(self.video_titles()[5], DEER)

    def test_ai_direction_keeps_the_title_of_a_video(self):
        asked = {}

        def payload(number, locked, *args, **kwargs):
            asked.update(locked)

        with mock.patch.object(ds, "build_row_spec_payload", side_effect=payload):
            spec = self.load("spec_005.json")
            ds.write_row_spec(5, "fml2v", {k: spec.get(k, "") for k in ds.ROW_SPEC_FIELDS}, "make it funnier")
        self.assertEqual(asked, {"title": DEER})

    def test_several_scripts_at_once_carry_the_choice(self):
        row = {"number": 5, "type": "t2v", "spec": True, "title_choice": "move", "fields": {
            "title": NEW, "premise": "p2", "positive_prompt": PROMPT, "negative_prompt": "blurry",
            "description": "d2", "tags": "t2"}}
        job = {"status": "running", "project": PROJECT, "kind": "write", "numbers": [5]}
        with mock.patch.dict(web_ui.JOBS, {"w": job}):
            web_ui._write_scripts_job("w", [row])
            self.assertEqual([r["ok"] for r in web_ui.JOBS["w"]["results"]], [True], json.dumps(job, default=str))
        self.assertEqual(self.video_titles(), {2: FROG, 6: DEER})


if __name__ == "__main__":
    unittest.main()
