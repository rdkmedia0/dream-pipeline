"""Which picture each Manage slot holds, and what Generate now draws from.

Run from the repo root:  python -m unittest discover -s tests

The rules (the human's, 18 December 2026): the picture Manage shows is the
one the next render uses; choosing or generating a picture replaces the
old one. Generate now draws a frame from its own picture if it has one,
else M and L from F, else F from its prompt alone; M and L need F.

Uses web_ui's own upload and row handlers against a throwaway project.
The image generator is replaced by a recorder, so nothing reaches
ComfyUI or Gemini.
"""
import base64
import json
import shutil
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _test_root import ROOT as _ROOT  # noqa: E402  (before dream_step, see there)

import dream_step as ds  # noqa: E402
import generate_dream  # noqa: E402
import web_ui  # noqa: E402

PROJECT = "ImageTest"
NUMBER = 9
FOLDER = f"Dream #{NUMBER} The Badger's Yoga"
SLOTS = ("first", "middle", "last")
STEM = {"first": "1", "middle": "2", "last": "3"}


def tearDownModule():
    shutil.rmtree(_ROOT, ignore_errors=True)


class SlotImageCase(unittest.TestCase):
    kf_backend = "all_local"

    def setUp(self):
        shutil.rmtree(_ROOT, ignore_errors=True)
        (_ROOT / "config").mkdir(parents=True)
        self.project = _ROOT / "projects" / PROJECT
        (self.project / "_data").mkdir(parents=True)
        (_ROOT / "config" / "config.json").write_text(json.dumps({
            "projects_root": str(_ROOT / "projects"), "kf_backend": self.kf_backend,
            "ollama_url": "http://127.0.0.1:9", "comfyui_url": "http://127.0.0.1:9"}), encoding="utf-8")
        self.spec_path = self.project / "_data" / f"spec_{NUMBER:03d}.json"
        self.spec_path.write_text(json.dumps({
            "number": NUMBER, "title": "The Badger's Yoga", "workflow": "fml2v"}), encoding="utf-8")
        ds.resolve_project_globals(PROJECT)
        self.folder = None

    def rendered_folder(self, keyframes=True):
        self.folder = self.project / FOLDER
        self.folder.mkdir()
        (self.folder / f"{FOLDER}.mp4").write_bytes(b"video")
        if keyframes:
            for slot in SLOTS:
                (self.folder / f"{STEM[slot]}.png").write_bytes(f"rendered {slot}".encode())

    def choose(self, slot):
        """A file chosen in Manage, through the real upload handler."""
        data = f"chosen {slot}".encode()
        web_ui.h_image_upload({}, {"project": PROJECT, "number": NUMBER, "slot": slot,
                                   "filename": "pick.png", "data_base64": base64.b64encode(data).decode()})
        return data

    def old_staged_upload(self, slot):
        """A file left in staging by the old upload code, next to a rendered one."""
        data = f"staged {slot}".encode()
        ds.save_uploaded_image(NUMBER, slot, data, ".png")
        return data

    def row(self):
        return web_ui.h_manage_rows({"project": [PROJECT], "numbers": [str(NUMBER)]}, {})["rows"][0]

    def shown(self, slot):
        path = ds.resolve_slot_image_lenient(NUMBER, "fml2v", slot)
        return path.read_bytes() if path else None


class ChosenPictureTest(SlotImageCase):
    def test_chosen_files_show_when_the_rendered_keyframes_were_deleted(self):
        # The 18 December case: a rendered Tale whose 1/2/3.png were
        # deleted, then three files chosen in Manage.
        self.rendered_folder(keyframes=False)
        chosen = {slot: self.choose(slot) for slot in SLOTS}
        self.assertEqual(self.row()["slot_has_image"], dict.fromkeys(SLOTS, True))
        for slot in SLOTS:
            self.assertEqual(self.shown(slot), chosen[slot])
            self.assertEqual((self.folder / f"{STEM[slot]}.png").read_bytes(), chosen[slot])

    def test_chosen_file_shows_before_the_first_render(self):
        chosen = self.choose("first")
        self.assertEqual(self.row()["slot_has_image"], {"first": True, "middle": False, "last": False})
        self.assertEqual(self.shown("first"), chosen)

    def test_choosing_replaces_the_rendered_picture_and_the_render_uses_it(self):
        self.rendered_folder()
        chosen = self.choose("middle")
        row = self.row()
        self.assertFalse(row["staged_slots"]["middle"])
        self.assertEqual(self.shown("middle"), chosen)
        self.assertEqual((self.folder / "2.png").read_bytes(), chosen)
        spec = json.loads(self.spec_path.read_text(encoding="utf-8"))
        self.assertEqual(spec["fml2v_middle_image"], f"{FOLDER}/2.png")
        self.assertEqual(self.shown("first"), b"rendered first")

    def test_an_old_staged_upload_is_the_one_shown_because_it_is_the_one_used(self):
        self.rendered_folder()
        staged = self.old_staged_upload("last")
        self.assertEqual(self.shown("last"), staged)
        ds.migrate_uploaded_images(NUMBER, json.loads(self.spec_path.read_text(encoding="utf-8")))
        self.assertEqual(self.shown("last"), staged)  # what the render then uses

    def test_deleting_removes_every_copy_of_the_picture(self):
        self.rendered_folder()
        self.old_staged_upload("middle")
        self.assertTrue(ds.delete_slot_image(NUMBER, "middle"))
        self.assertEqual(self.row()["slot_has_image"], {"first": True, "middle": False, "last": True})

    def test_use_as_swaps_with_an_old_staged_upload(self):
        self.rendered_folder()
        staged = self.old_staged_upload("first")
        self.assertTrue(ds.rename_slot_image(NUMBER, "fml2v", "first", "last"))
        self.assertEqual(self.shown("last"), staged)
        self.assertEqual(self.shown("first"), b"rendered last")
        self.assertEqual(sorted(p.name for p in self.folder.glob("*.png")), ["1.png", "2.png", "3.png"])

    def test_an_approved_video_still_shows_its_pictures(self):
        """The user (27 December 2026, #192): "when i accepted the all the
        images cleared". They had moved to Reviewed with the video."""
        self.rendered_folder()
        ds.move_media_folder(FOLDER, "active", "reviewed")
        row = self.row()
        self.assertEqual(row["slot_has_image"], dict.fromkeys(SLOTS, True))
        self.assertEqual(set(row["picture_stamps"]), {"image", *SLOTS})
        self.assertEqual([ds.shown_picture(NUMBER, s).read_bytes() for s in SLOTS], [f"rendered {s}".encode() for s in SLOTS])
        # Only to look at: they can't be changed, and nothing that renders takes them.
        with self.assertRaises(SystemExit):
            web_ui.h_manage_delete_image({}, {"project": PROJECT, "number": NUMBER, "slot": "first"})
        self.assertIsNone(ds.resolve_slot_image_lenient(NUMBER, "fml2v", "first"))
        ds.move_media_folder(FOLDER, "reviewed", "active")
        self.assertEqual(self.shown("first"), b"rendered first")

    def test_the_only_picture_of_an_approved_video_shows_whatever_it_is_called(self):
        self.rendered_folder(keyframes=False)
        (self.folder / "photo.jpg").write_bytes(b"photo")
        ds.move_media_folder(FOLDER, "active", "reviewed")
        self.assertTrue(self.row()["image_status"]["single"])
        self.assertIsNone(ds.shown_picture(NUMBER, "middle"))

    def test_f_can_be_copied_to_l_and_the_render_uses_it(self):
        self.rendered_folder()
        self.assertTrue(ds.copy_slot_image(NUMBER, "first", "last"))
        first, last = (ds.resolve_slot_image_lenient(NUMBER, "fml2v", s) for s in ("first", "last"))
        self.assertNotEqual(first, last)
        self.assertEqual(first.read_bytes(), last.read_bytes())
        self.assertEqual(len(ds.list_earlier_pictures(NUMBER, "last")), 1)
        self.assertFalse(ds.copy_slot_image(NUMBER, "first", "last"))       # again changes nothing
        self.assertEqual(len(ds.list_earlier_pictures(NUMBER, "last")), 1)
        ds.delete_slot_image(NUMBER, "middle")
        for wrong in (("middle", "last"), ("first", "first"), ("first", "image")):
            with self.assertRaises(ValueError):
                ds.copy_slot_image(NUMBER, *wrong)
        self.assertEqual(ds.resolve_slot_image_lenient(NUMBER, "fml2v", "last").read_bytes(), last.read_bytes())

    def test_a_swap_takes_the_previous_pictures_along(self):
        # v1.13.13: the arrows on a picture swap it with the frame beside
        # it, and Use on a previous picture should bring back what was in
        # that frame, so the previous pictures move with it.
        self.rendered_folder()
        old = self.folder / "old_first.png"
        old.write_bytes(b"older first")
        ds.keep_earlier_picture(NUMBER, "first", old)
        self.assertTrue(ds.rename_slot_image(NUMBER, "fml2v", "first", "middle"))
        self.assertEqual([p.read_bytes() for p in ds._earlier_files(NUMBER, "middle")], [b"older first"])
        self.assertEqual(ds._earlier_files(NUMBER, "first"), [])
        self.assertTrue(ds.rename_slot_image(NUMBER, "fml2v", "middle", "first"))
        self.assertEqual([p.read_bytes() for p in ds._earlier_files(NUMBER, "first")], [b"older first"])


class GenerateNowTest(SlotImageCase):
    def setUp(self):
        super().setUp()
        self.references = {}
        original = generate_dream.generate_one_keyframe_candidate
        self.addCleanup(setattr, generate_dream, "generate_one_keyframe_candidate", original)

        def record(spec, role, prompt_text, dest_path, reference_path=None, **kwargs):
            self.references[role] = reference_path.read_bytes() if reference_path else None
            dest_path.write_bytes(f"generated {role}".encode())
            return dest_path
        generate_dream.generate_one_keyframe_candidate = record

    def generate(self, slot, base=None):
        return web_ui.h_manage_generate_keyframe_image({}, {
            "project": PROJECT, "number": NUMBER, "type": "fml", "slot": slot, "prompt_text": f"{slot} prompt",
            "base": base})

    def test_first_frame_with_no_picture_comes_from_its_prompt_alone(self):
        self.generate("first")
        self.assertIsNone(self.references["first"])
        self.assertEqual(self.shown("first"), b"generated first")

    def test_a_frame_with_a_picture_is_drawn_from_that_picture(self):
        # F does this unasked; M and L when Start from says This picture
        # (v1.13.8: they start from F unless told otherwise).
        self.rendered_folder()
        for slot in SLOTS:
            self.generate(slot, None if slot == "first" else "own")
            self.assertEqual(self.references[slot], f"rendered {slot}".encode())
            self.assertEqual(self.shown(slot), f"generated {slot}".encode())

    def test_middle_and_last_with_a_picture_start_from_f_unless_told(self):
        # Tale #147 (22 December): an L that drifted from F once kept the
        # drift through every redraw, because each one started from it.
        self.rendered_folder()
        for slot in ("middle", "last"):
            self.generate(slot)
            self.assertEqual(self.references[slot], b"rendered first")

    def test_middle_and_last_with_no_picture_are_drawn_from_first(self):
        self.choose("first")
        for slot in ("middle", "last"):
            self.generate(slot)
            self.assertEqual(self.references[slot], b"chosen first")

    def test_a_run_of_all_three_with_no_pictures_draws_m_and_l_from_the_new_f(self):
        for slot in SLOTS:  # the order the web UI sends them in
            self.generate(slot)
        self.assertEqual(self.references, {"first": None, "middle": b"generated first", "last": b"generated first"})

    def test_middle_needs_a_first_frame(self):
        self.choose("middle")
        with self.assertRaises(SystemExit):
            self.generate("middle")
        self.assertEqual(self.shown("middle"), b"chosen middle")


class _FirstFrameCase(SlotImageCase):
    """generate_one_keyframe_candidate redrawing a first frame, with the
    ComfyUI and Gemini calls replaced by recorders."""

    def setUp(self):
        super().setUp()
        self.calls = []
        for target, name in ((generate_dream, "upload_image_to_comfyui"), (generate_dream, "generate_one_keyframe_attempt"),
                             (generate_dream.gemini_image, "generate_reference_image")):
            self.addCleanup(setattr, target, name, getattr(target, name))
            setattr(target, name, self._recorder(name))
        self.addCleanup(setattr, generate_dream.gemini_image, "is_enabled", generate_dream.gemini_image.is_enabled)
        generate_dream.gemini_image.is_enabled = lambda: True
        self.reference = _ROOT / "reference.png"
        self.reference.write_bytes(b"current first")

    def _recorder(self, name):
        def record(*args, **kwargs):
            self.calls.append((name, args, kwargs))
            if name == "generate_reference_image":
                args[1].write_bytes(b"from gemini")
        return record

    def draw_first(self, reference_path):
        generate_dream.generate_one_keyframe_candidate(
            {"number": NUMBER}, "first", "a badger", _ROOT / "out.png",
            reference_path=reference_path, comfyui_base="http://127.0.0.1:9")
        return [name for name, _, _ in self.calls]


class LocalFirstFrameTest(_FirstFrameCase):
    def test_redraw_starts_from_the_current_first_frame_not_a_blank(self):
        self.assertEqual(self.draw_first(self.reference), ["upload_image_to_comfyui", "generate_one_keyframe_attempt"])
        self.assertEqual(self.calls[0][1][1], self.reference)

    def test_no_picture_yet_starts_from_the_blank_placeholder(self):
        self.draw_first(None)
        self.assertIn("blank_placeholder", str(self.calls[0][1][1]))


class GeminiFirstFrameTest(_FirstFrameCase):
    kf_backend = "all_gemini"

    def test_redraw_is_a_gemini_edit_of_the_current_first_frame(self):
        self.assertEqual(self.draw_first(self.reference), ["generate_one_keyframe_attempt"])
        self.assertEqual(self.calls[0][2]["gemini_reference_image_path"], self.reference)

    def test_no_picture_yet_is_a_gemini_text_to_image(self):
        self.assertEqual(self.draw_first(None), ["generate_reference_image"])
        self.assertIn("a badger", self.calls[0][1][0])


class OnePictureFromThree(SlotImageCase):
    """A 3-picture video switched to 1 picture starts from its F, with M
    and L still in the folder."""

    def setUp(self):
        super().setUp()
        self.rendered_folder()

    def write_spec(self, **fields):
        self.spec_path.write_text(json.dumps({"number": NUMBER, "title": "The Badger's Yoga", "workflow": "i2v",
                                              **fields}), encoding="utf-8")

    def test_f_is_the_picture(self):
        self.write_spec()
        self.assertEqual(ds.resolve_slot_image_lenient(NUMBER, "i2v", "image"), self.folder / "1.png")
        row = web_ui.h_manage_rows({"project": [PROJECT], "numbers": [str(NUMBER)]}, None)["rows"][0]
        self.assertTrue(row["image_status"]["single"])

    def test_a_chosen_file_replaces_f_only(self):
        self.write_spec()
        data = self.choose("image")
        self.assertEqual((self.folder / "1.png").read_bytes(), data)
        self.assertEqual((self.folder / "2.png").read_bytes(), b"rendered middle")

    def test_a_render_starts_from_f(self):
        self.write_spec()
        ds.check_image_prerequisites(NUMBER, json.loads(self.spec_path.read_text(encoding="utf-8")))
        saved = json.loads(self.spec_path.read_text(encoding="utf-8"))
        self.assertEqual(saved["image_path"], f"{FOLDER}/1.png")

    def test_without_f_there_is_no_picture(self):
        self.write_spec()
        (self.folder / "1.png").unlink()
        self.assertIsNone(ds.single_picture(NUMBER))


if __name__ == "__main__":
    unittest.main()
