"""An approved video keeps the script and pictures it was made with (F82).

Run from the repo root:  python -m unittest discover -s tests

The case behind it: #194 and #200 were approved while a newer script was
already saved, so their text belonged to a version nobody kept.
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

PROJECT = "LockTest"
TITLE = "The Opossum's Big Release"
FOLDER = f"Dream #7 {TITLE}"


def tearDownModule():
    shutil.rmtree(_ROOT, ignore_errors=True)


class ScriptLockTest(unittest.TestCase):
    def setUp(self):
        shutil.rmtree(_ROOT, ignore_errors=True)
        (_ROOT / "config").mkdir(parents=True)
        self.project = _ROOT / "projects" / PROJECT
        (self.project / "_data").mkdir(parents=True)
        (_ROOT / "config" / "config.json").write_text(json.dumps({"projects_root": str(_ROOT / "projects"), "ollama_url": "http://localhost:9"}), encoding="utf-8")
        ds.resolve_project_globals(PROJECT)
        self.spec_path = ds.DATA_DIR / "spec_007.json"
        self.folder = self.project / FOLDER
        self.folder.mkdir()
        (self.folder / f"{FOLDER}.mp4").write_bytes(b"video")
        (self.folder / "1.png").write_bytes(b"picture a")
        self.old = {"number": 7, "title": TITLE, "premise": "Old idea.", "positive_prompt": "Old script.",
                    "negative_prompt": "blurry, text", "description": "Old words.", "tags": "one,two",
                    "workflow": "i2v", "i2v_generate_image_prompt": "Old picture.", "image_path": f"{FOLDER}/1.png"}
        self.write(self.old)
        ds._record_made_with(self.folder, self.old, {"1.png": b"picture a"})
        self.line()

    def line(self, **more):
        ds._write_index([{"number": 7, "title": TITLE, "folder": FOLDER, "published": False, **more}])

    def write(self, spec):
        self.spec_path.write_text(json.dumps(spec), encoding="utf-8")

    def spec(self):
        return json.loads(self.spec_path.read_text(encoding="utf-8"))

    def move(self, a="active", b="reviewed"):
        return ds.move_media_folder(FOLDER, a, b)

    def save(self, **changes):
        fields = {k: v for k, v in {**self.spec(), **changes}.items() if k in ds.ROW_SPEC_FIELDS}
        ds.write_row_spec(7, "i2v", fields, None, text_only=True)

    def test_a_newer_script_and_its_text_go_when_the_old_video_is_approved(self):
        self.write({**self.old, "positive_prompt": "New script.", "premise": "New idea.", "description": "New words.",
                    "i2v_generate_image_prompt": "New picture."})
        (self.folder / "1.png").write_bytes(b"picture b")
        self.assertEqual(self.move()["script_back"], ["script", "pictures"])
        now = self.spec()
        for k in ("positive_prompt", "premise", "description", "tags", "i2v_generate_image_prompt"):
            self.assertEqual(now[k], self.old[k], k)
        self.assertEqual((self.project / "Reviewed" / FOLDER / "1.png").read_bytes(), b"picture a")
        self.assertEqual([p.read_bytes() for p in ds._earlier_files(7, "image")] or
                         [p.read_bytes() for p in ds._earlier_files(7, "first")], [b"picture b"])
        kept = [json.loads(p.read_text(encoding="utf-8")) for p in (ds.DATA_DIR / "replaced").glob("spec_007*")]
        self.assertIn("New script.", [k["positive_prompt"] for k in kept])

    def test_nothing_changes_when_the_script_is_the_videos_own(self):
        self.write({**self.old, "description": "Typo fixed.", "image_path": "somewhere/else/1.png"})
        self.assertIsNone(self.move()["script_back"])
        self.assertEqual(self.spec()["description"], "Typo fixed.")

    def test_only_a_newer_picture_leaves_the_text(self):
        self.write({**self.old, "description": "Typo fixed."})
        (self.folder / "1.png").write_bytes(b"picture b")
        self.assertEqual(self.move()["script_back"], ["pictures"])
        self.assertEqual(self.spec()["description"], "Typo fixed.")

    def test_a_picture_waiting_for_the_next_render_goes_to_the_earlier_ones(self):
        ds.save_uploaded_image(7, "image", b"picture c", ".png")
        self.assertEqual(self.move()["script_back"], ["pictures"])
        self.assertIsNone(ds.staged_upload_path(7, "image"))

    def test_an_older_video_without_a_record_uses_its_text_file(self):
        shutil.rmtree(self.folder / ds.MADE_WITH_DIR)
        (self.folder / f"{FOLDER}.txt").write_text(
            "POSITIVE PROMPT:\n\nOld script.\n\nNEGATIVE PROMPT:\n\nblurry, text\n\nDESCRIPTION:\n\nOld words.\n\nTAGS:\n\none,two\n", encoding="utf-8")
        self.write({**self.old, "positive_prompt": "New script.", "description": "New words."})
        self.assertEqual(self.move()["script_back"], ["script"])
        self.assertEqual((self.spec()["positive_prompt"], self.spec()["description"]), ("Old script.", "Old words."))

    def test_a_failure_leaves_the_video_unapproved(self):
        real, ds.own_script_back = ds.own_script_back, lambda folder: 1 / 0
        self.addCleanup(setattr, ds, "own_script_back", real)
        with self.assertRaises(ZeroDivisionError):
            self.move()
        self.assertTrue(self.folder.is_dir())

    def test_approved_refuses_every_change_and_moving_back_opens_it(self):
        self.save(positive_prompt="Before.")
        self.write(self.old)
        self.move()
        for change in (lambda: self.save(positive_prompt="New."), lambda: self.save(description="New."),
                       lambda: ds.write_row_keyframes(7, "i2v", {"i2v_generate_image_prompt": "New."}, text_only=True)):
            with self.assertRaisesRegex(SystemExit, "approved"):
                change()
        body = {"project": PROJECT, "number": 7, "slot": "image", "filename": "x.png", "data_base64": "AAAA", "id": "x",
                "prompt_text": "x", "strengths": {}, "workflow": "i2v", "from_slot": "image", "to_slot": "first",
                "workflow_id": "", "numbers": [7], "content": self.old}
        for handler in (web_ui.h_image_upload, web_ui.h_manage_generate_keyframe_image, web_ui.h_manage_use_earlier_picture,
                        web_ui.h_manage_delete_image, web_ui.h_manage_rename_image, web_ui.h_manage_guide_strengths_save,
                        web_ui.h_manage_workflow_settings_save, web_ui.h_manage_clear_content, web_ui.h_accept_feedback):
            with self.assertRaisesRegex(SystemExit, "approved", msg=handler.__name__):
                handler({}, dict(body))
        self.assertEqual(self.spec(), self.old)
        self.move("reviewed", "active")
        self.save(positive_prompt="New.")
        self.assertEqual(self.spec()["positive_prompt"], "New.")

    def test_unchanged_picture_words_are_no_change(self):
        self.move()
        ds.write_row_keyframes(7, "i2v", {"i2v_generate_image_prompt": "Old picture."}, text_only=True)

    def test_uploaded_keeps_its_script_but_its_youtube_text_can_change(self):
        self.move()
        self.line(published=True, youtube_video_id="abcdefghijk")
        self.save(description="Corrected.", tags="one,two,three")
        self.assertEqual((self.spec()["description"], self.spec()["positive_prompt"]), ("Corrected.", "Old script."))
        with self.assertRaisesRegex(SystemExit, "on YouTube"):
            self.save(positive_prompt="New.")

    def test_a_new_idea_may_take_the_number_when_the_video_goes(self):
        self.move()
        fields = {k: self.old[k] for k in ds.ROW_SPEC_FIELDS}
        fields.update(title="Another Tale", positive_prompt="Another script.")
        with self.assertRaisesRegex(SystemExit, "approved"):
            ds.write_row_with_title(7, "i2v", fields, None, title_choice="rename", text_only=True)
        ds.write_row_with_title(7, "i2v", fields, None, title_choice="delete", text_only=True)
        self.assertEqual(self.spec()["title"], "Another Tale")


if __name__ == "__main__":
    unittest.main()
