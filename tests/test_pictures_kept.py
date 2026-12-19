"""Nothing happens to a picture the human didn't ask for, and every picture
that is replaced can come back.

Run from the repo root:  python -m unittest discover -s tests

The cases behind it (18 December 2026): saving a new prompt for #143's
last picture deleted all three pictures, two of them approved that day.
For #144 the first good picture had to be chosen again from a copy on a PC
before every new try, because Generate now wrote over it. And a Gemini
call that failed looked like a slow one, then ComfyUI drew instead.
"""
import base64
import io
import json
import shutil
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _test_root import ROOT as _ROOT  # noqa: E402  (before dream_step, see there)

import dream_step as ds  # noqa: E402
import generate_dream as gd  # noqa: E402
import web_ui  # noqa: E402

PROJECT = "PicturesTest"
NUMBER = 143
FOLDER = "Dream #143 The Seahorse"
WORDS = {"first": "a seahorse", "middle": "it bursts", "last": "it rests"}


def tearDownModule():
    shutil.rmtree(_ROOT, ignore_errors=True)


class _Case(unittest.TestCase):
    def setUp(self):
        shutil.rmtree(_ROOT, ignore_errors=True)
        (_ROOT / "config").mkdir(parents=True)
        self.project = _ROOT / "projects" / PROJECT
        self.data = self.project / "_data"
        self.data.mkdir(parents=True)
        self.config()
        ds.resolve_project_globals(PROJECT)
        (self.data / "spec_143.json").write_text(json.dumps({
            "number": NUMBER, "title": "The Seahorse", "premise": "p", "positive_prompt": "p",
            "negative_prompt": "n", "description": "d", "tags": "t", "workflow": "fml2v",
            "fml2v_keyframe_prompts": WORDS}), encoding="utf-8")
        self.folder = self.project / FOLDER
        self.folder.mkdir()
        for slot, stem in (("first", 1), ("middle", 2), ("last", 3)):
            path = self.folder / f"{stem}.png"
            path.write_bytes(f"drawn {slot}".encode())
            ds.record_picture(path, by="gemini", prompt=WORDS[slot], model="m")
        self.log = io.StringIO()

    def config(self, **more):
        (_ROOT / "config" / "config.json").write_text(json.dumps({
            "projects_root": str(_ROOT / "projects"), "ollama_url": "http://127.0.0.1:9",
            "comfyui_url": "http://127.0.0.1:9", "creative_model": "none", "vision_model": "none", **more}),
            encoding="utf-8")

    def save_words(self, keep=(), **changed):
        return web_ui.h_keyframes_row_save({}, {
            "project": PROJECT, "number": NUMBER, "type": "fml", "fields": {**WORDS, **changed},
            "text_only": True, "keep_pictures": list(keep)})

    def shown(self, slot):
        path = ds.resolve_slot_image_lenient(NUMBER, "fml2v", slot)
        return path.read_bytes().decode() if path else None

    def all_shown(self):
        return [self.shown(s) for s in ("first", "middle", "last")]

    def earlier(self, slot):
        return web_ui.h_manage_earlier_pictures(
            {"project": [PROJECT], "number": [str(NUMBER)], "slot": [slot]}, {})["pictures"]

    def choose(self, slot, data):
        web_ui.h_image_upload({}, {"project": PROJECT, "number": NUMBER, "slot": slot, "filename": "x.png",
                                   "data_base64": base64.b64encode(data.encode()).decode()})

    def row(self):
        return web_ui.h_manage_rows({"project": [PROJECT], "numbers": [str(NUMBER)]}, {})["rows"][0]


class ChangedWordsTest(_Case):
    def test_only_the_slot_whose_words_changed_loses_its_picture(self):
        r = self.save_words(last="it sleeps")
        self.assertTrue(r["ok"], r)
        self.assertEqual(self.all_shown(), ["drawn first", "drawn middle", None])
        self.assertEqual([p["prompt"] for p in self.earlier("last")], ["it rests"])
        self.assertIn("the last frame (L) has a new description", r["log"])

    def test_a_picture_the_human_keeps_stays(self):
        self.save_words(keep=["last"], last="it sleeps")
        self.assertEqual(self.all_shown(), ["drawn first", "drawn middle", "drawn last"])
        spec = json.loads((self.data / "spec_143.json").read_text(encoding="utf-8"))
        self.assertEqual(spec["fml2v_keyframe_prompts"]["last"], "it sleeps")

    def test_a_chosen_file_stays_whatever_the_words_say(self):
        self.choose("last", "my own")
        self.save_words(last="it sleeps")
        self.assertEqual(self.shown("last"), "my own")

    def test_a_picture_already_drawn_from_the_new_words_stays(self):
        # Generate now works with words that are not saved yet.
        path = self.folder / "3.png"
        path.write_bytes(b"drawn anew")
        ds.record_picture(path, by="local", prompt="it sleeps")
        self.save_words(last="it sleeps")
        self.assertEqual(self.shown("last"), "drawn anew")

    def test_unchanged_words_change_nothing(self):
        self.save_words()
        self.assertEqual(self.all_shown(), ["drawn first", "drawn middle", "drawn last"])


class EarlierPicturesTest(_Case):
    def test_a_replaced_picture_can_be_put_back_and_taken_out_again(self):
        self.choose("middle", "my own")
        [old] = self.earlier("middle")
        self.assertEqual((old["by"], old["prompt"]), ("gemini", "it bursts"))
        use = {"project": PROJECT, "number": NUMBER, "slot": "middle"}
        web_ui.h_manage_use_earlier_picture({}, {**use, "id": old["id"]})
        self.assertEqual(self.shown("middle"), "drawn middle")
        self.assertEqual(self.row()["pictures"]["middle"]["info"]["by"], "gemini")
        [other] = self.earlier("middle")
        self.assertEqual(other["by"], "file")
        web_ui.h_manage_use_earlier_picture({}, {**use, "id": other["id"]})
        self.assertEqual(self.shown("middle"), "my own")

    def test_a_removed_picture_is_kept(self):
        web_ui.h_manage_delete_image({}, {"project": PROJECT, "number": NUMBER, "slot": "first"})
        self.assertIsNone(self.shown("first"))
        self.assertEqual(self.row()["pictures"]["first"]["earlier"], 1)

    def test_only_the_last_few_are_kept_and_the_same_one_only_once(self):
        for i in range(ds.EARLIER_PICTURES + 3):
            self.choose("first", f"try {i}")
        self.choose("first", "try 3")
        self.choose("first", "try 9")
        kept = self.earlier("first")
        self.assertEqual(len(kept), ds.EARLIER_PICTURES)
        path = [ds.earlier_picture_path(NUMBER, "first", p["id"]).read_bytes() for p in kept]
        self.assertEqual(len(set(path)), len(path))
        self.assertEqual(path[0], b"try 3")

    def test_an_id_from_outside_the_list_is_refused(self):
        self.choose("first", "mine")
        for bad in ("../../../index.json", "nothing.png", ""):
            with self.subTest(bad=bad), self.assertRaises(SystemExit):
                web_ui.h_manage_use_earlier_picture(
                    {}, {"project": PROJECT, "number": NUMBER, "slot": "first", "id": bad})

    def test_deleting_one_really_deletes_it(self):
        self.choose("first", "mine")
        [old] = self.earlier("first")
        web_ui.h_manage_delete_earlier_picture({}, {"project": PROJECT, "number": NUMBER, "slot": "first", "id": old["id"]})
        self.assertEqual(self.earlier("first"), [])
        self.assertEqual(self.shown("first"), "mine")


class WhoDrewItTest(_Case):
    def setUp(self):
        super().setUp()
        self.config(kf_backend="all_gemini")
        self.patch(gd.gemini_image, "is_enabled", lambda: True)
        self.patch(gd, "PATIENCE_S", 0)
        self.patch(gd.time, "sleep", lambda _s: None)

    def patch(self, target, name, value):
        self.addCleanup(setattr, target, name, getattr(target, name))
        setattr(target, name, value)

    def generate(self, slot="first"):
        with redirect_stdout(self.log):
            return web_ui.h_manage_generate_keyframe_image({}, {
                "project": PROJECT, "number": NUMBER, "type": "fml", "slot": slot, "prompt_text": "new words"})

    def test_the_row_says_who_drew_a_picture_and_who_would_draw_the_next(self):
        self.patch(gd.gemini_image, "edit_image", lambda words, refs, dest, **_k: dest.write_bytes(b"new"))
        self.generate("middle")
        picture = self.row()["pictures"]["middle"]
        self.assertEqual((picture["info"]["by"], picture["info"]["prompt"]), ("gemini", "new words"))
        self.assertEqual(picture["service"], "gemini")
        self.patch(gd.gemini_image, "is_enabled", lambda: False)
        self.assertEqual(self.row()["pictures"]["middle"]["service"], "local")

    def test_a_gemini_that_fails_says_why_and_nothing_is_drawn_instead(self):
        def refuse(*_args, **_kwargs):
            raise RuntimeError("Gemini API error 403: spending limit reached")
        self.patch(gd.gemini_image, "edit_image", refuse)
        self.patch(gd, "queue_prompt", lambda *_a: self.fail("ComfyUI was used instead"))
        with self.assertRaises(gd.PictureFailed) as failed:
            self.generate("middle")
        self.assertIn("spending limit reached", str(failed.exception))
        self.assertEqual(self.shown("middle"), "drawn middle")

    def test_gemini_declining_once_is_tried_again(self):
        calls = []

        def once(words, refs, dest, **_k):
            calls.append(words)
            if len(calls) == 1:
                raise gd.gemini_image.GeminiContentBlocked("no picture")
            dest.write_bytes(b"second try")
        self.patch(gd.gemini_image, "edit_image", once)
        self.generate("middle")
        self.assertEqual(self.shown("middle"), "second try")


class RenderDrawsTest(_Case):
    """generate_keyframes: what a render draws before it films."""

    def setUp(self):
        super().setUp()
        self.drawn = []
        self.verdicts = {}
        for name, value in (("draw_first_from_prompt", lambda spec, role, words, dest, *_a: self.draw(role, dest)),
                            ("draw_from_reference", lambda spec, role, words, dest, ref, *_a: self.draw(role, dest)),
                            ("review_image_against_description", lambda *_a: self.verdict("first")),
                            ("review_keyframe_pair", lambda _a, _b, _c, role, *_d, **_k: self.verdict(role))):
            self.addCleanup(setattr, gd, name, getattr(gd, name))
            setattr(gd, name, value)

    def draw(self, role, dest):
        self.drawn.append(role)
        dest.write_bytes(f"{role} {len(self.drawn)}".encode())
        ds.record_picture(dest, by="local", prompt=WORDS[role])

    def verdict(self, role):
        left = self.verdicts.get(role, [])
        return (left.pop(0), "three tails") if left else (True, "fine")

    def keyframes(self):
        spec = json.loads((self.data / "spec_143.json").read_text(encoding="utf-8"))
        with redirect_stdout(self.log):
            return gd.generate_keyframes(spec, WORDS, "http://x", None, self.folder)

    def test_only_missing_pictures_are_drawn(self):
        (self.folder / "2.png").unlink()
        self.keyframes()
        self.assertEqual(self.drawn, ["middle"])
        self.assertEqual([self.shown("first"), self.shown("last")], ["drawn first", "drawn last"])

    def test_a_picture_that_is_there_is_used_whatever_was_drawn_before(self):
        # It used to redraw M and L whenever F was not the one they came from.
        self.choose("first", "my own first")
        self.keyframes()
        self.assertEqual(self.drawn, [])

    def test_rejected_pictures_are_kept_and_doubts_are_noted(self):
        (self.folder / "3.png").unlink()
        self.verdicts["last"] = [False] * 3
        self.keyframes()
        self.assertEqual(self.drawn, ["last"] * 3)
        self.assertEqual(len(self.earlier("last")), 2)
        self.assertIn("three tails", self.row()["pictures"]["last"]["info"]["note"])



class DeadPathsTest(_Case):
    """A script that still names pictures in a deleted video's folder
    (Delete video, 19 December 2026) draws them again, instead of stopping
    the render with "does not exist"."""

    def setUp(self):
        super().setUp()
        spec_path = self.data / "spec_143.json"
        spec = json.loads(spec_path.read_text(encoding="utf-8"))
        for slot, stem in (("first", 1), ("middle", 2), ("last", 3)):
            spec[f"fml2v_{slot}_image"] = f"{FOLDER}/{stem}.png"  # as a render leaves it
        spec_path.write_text(json.dumps(spec), encoding="utf-8")

    def fields(self):
        spec = json.loads((self.data / "spec_143.json").read_text(encoding="utf-8"))
        return [spec.get(f"fml2v_{slot}_image") for slot in ("first", "middle", "last")]

    def test_a_render_after_delete_video_draws_the_pictures_again(self):
        (self.folder / f"{FOLDER}.mp4").write_bytes(b"video")
        with redirect_stdout(self.log):
            ds.delete_media_folder(FOLDER, "active")
        seen = []

        def render(cmd, cancel_check):
            seen.append(self.fields())
            return {"ok": False, "error": "stand-in render"}
        self.addCleanup(setattr, ds, "_run_render_command", ds._run_render_command)
        ds._run_render_command = render
        with redirect_stdout(self.log), self.assertRaises(ds.RenderFailed):
            ds.run_render(NUMBER, "rework")
        self.assertEqual(seen, [["", "", ""]])
        self.assertEqual(len(self.earlier("first")), 1)  # and the old one can still come back

    def test_only_the_missing_one_is_forgotten(self):
        (self.folder / "2.png").unlink()
        spec = json.loads((self.data / "spec_143.json").read_text(encoding="utf-8"))
        with redirect_stdout(self.log):
            ds.drop_dead_picture_paths(NUMBER, spec)
        self.assertEqual(self.fields(), [f"{FOLDER}/1.png", "", f"{FOLDER}/3.png"])

    def test_the_same_picture_as_a_jpg_still_counts(self):
        (self.folder / "1.png").rename(self.folder / "1.jpg")
        spec = json.loads((self.data / "spec_143.json").read_text(encoding="utf-8"))
        with redirect_stdout(self.log):
            ds.drop_dead_picture_paths(NUMBER, spec)
        self.assertEqual(self.fields()[0], f"{FOLDER}/1.png")


if __name__ == "__main__":
    unittest.main()
