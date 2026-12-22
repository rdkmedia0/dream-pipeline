"""F, M and L pictures on a Tale not yet saved as fml, and picture prompts
written one at a time or all at once (v1.13.2).

Run from the repo root:  python -m unittest discover -s tests

The user (22 December 2026): on a Tale saved as Text only, Generate F, a
prompt, Generate now: it ran, but no picture showed. Auto-generate missing
content then wrote the picture prompts and the F picture appeared. The
picture was there all along; the row looked for F/M/L pictures only when
the saved script said fml. And: "There should be an option to generate
single prompts or all for the images".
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

PROJECT = "PicturePromptsTest"
NUMBER = 205
SCRIPT = ("[Scene Setup]: A hedgehog on a garden wall at dawn.\n\n"
          "[Timeline & Audio Sync]:\n"
          "00:00-00:06:\n- Video: The hedgehog's mouth opens as it shouts at the sun.\n"
          "- Audio: Voice A [Hedgehog]: \"Too bright!\"\n")
PAGE = Path(web_ui.__file__).read_text(encoding="utf-8")


def tearDownModule():
    shutil.rmtree(_ROOT, ignore_errors=True)


class _Case(unittest.TestCase):
    def setUp(self):
        shutil.rmtree(_ROOT, ignore_errors=True)
        (_ROOT / "config").mkdir(parents=True)
        self.data = _ROOT / "projects" / PROJECT / "_data"
        self.data.mkdir(parents=True)
        (_ROOT / "config" / "config.json").write_text(json.dumps({
            "projects_root": str(_ROOT / "projects"), "ollama_url": "http://127.0.0.1:9",
            "comfyui_url": "http://127.0.0.1:9", "creative_model": "none", "vision_model": "none"}),
            encoding="utf-8")
        ds.resolve_project_globals(PROJECT)
        self.spec_path = self.data / f"spec_{NUMBER}.json"
        self.spec_path.write_text(json.dumps({
            "number": NUMBER, "title": "Too Bright", "premise": "p", "positive_prompt": SCRIPT,
            "negative_prompt": "text overlay, subtitles", "description": "d", "tags": "t",
            "workflow": "fp8_t2v"}), encoding="utf-8")

    def row(self):
        return web_ui.h_manage_rows({"project": [PROJECT], "numbers": [str(NUMBER)]}, {})["rows"][0]


class PictureShowsTest(_Case):
    def test_a_new_f_picture_shows_on_a_tale_saved_as_text_only(self):
        ds.replace_slot_image(NUMBER, "first", b"new F", ".png")
        row = self.row()
        self.assertEqual(row["workflow"], "fp8_t2v")          # still saved as Text only
        self.assertEqual(row["slot_has_image"], {"first": True, "middle": False, "last": False})
        self.assertEqual(ds.resolve_slot_image_lenient(NUMBER, "fp8_t2v", "first").read_bytes(), b"new F")


class WritePromptsTest(_Case):
    def answer(self, kf):
        return mock.patch.object(ds, "_creative_completion",
                                 return_value=({"fml2v_keyframe_prompts": kf}, []))

    def draft(self, slots, fields=None, type_="fml"):
        return web_ui.h_draft_keyframe_prompts({}, {
            "project": PROJECT, "number": NUMBER, "type": type_, "slots": slots, "fields": fields or {}})

    def test_one_prompt_comes_back_and_the_others_are_kept(self):
        with self.answer({"first": "AI first"}) as call:
            r = self.draft(["first"], {"first": "", "middle": "it squints", "last": "it sleeps"})
        self.assertEqual(r, {"prompts": {"first": "AI first"}})
        sent = call.call_args[0][0]
        self.assertIn("already written: ['middle', 'last']", sent)

    def test_all_three_come_back(self):
        kf = {"first": "F", "middle": "M", "last": "L"}
        with self.answer(kf):
            r = self.draft(["first", "middle", "last"], {"first": "old", "middle": "", "last": ""})
        self.assertEqual(r["prompts"], kf)

    def test_nothing_is_saved(self):
        before = self.spec_path.read_text(encoding="utf-8")
        with self.answer({"first": "F", "middle": "M", "last": "L"}):
            self.draft(["middle"])
        self.assertEqual(self.spec_path.read_text(encoding="utf-8"), before)

    def test_needs_a_script_and_pictures(self):
        self.spec_path.unlink()
        with self.assertRaises(SystemExit) as e:
            self.draft(["first"])
        self.assertIn("write the script first", str(e.exception))
        with self.assertRaises(SystemExit):
            self.draft(["first"], type_="t2v")

    def test_the_page_offers_one_or_all(self):
        # The user (22 December): "Instead of the extra button for write all
        # prompts and Write prompt. Add another tick box next to Generate F,
        # M, L for Write Prompt." Generate now writes the ticked ones first.
        self.assertIn('("POST", "/api/manage/draft-keyframe-prompts"): h_draft_keyframe_prompts', PAGE)
        self.assertIn('<input type="checkbox" class="mf-write-tick" data-slot="${slot}"> Write prompt', PAGE)
        self.assertIn("async function writeSlotPrompts(number, slots)", PAGE)
        self.assertIn("const ok = await writeSlotPrompts(number, toWrite);", PAGE)
        self.assertIn("if (write && !await writeSlotPrompts(number, [slot])) return;", PAGE)
        self.assertNotIn("mf-write-all-prompts-btn", PAGE)
        self.assertNotIn("mf-write-prompt-btn", PAGE)
        self.assertNotIn("Write all prompts", PAGE)

    def test_previous_image(self):
        # The user: "Earlier (1) should be previous image".
        self.assertIn("${picture.earlier > 1 ? `Previous images (${picture.earlier})` : 'Previous image'}", PAGE)
        self.assertNotIn("under Earlier", PAGE)


class WorkflowHowTest(unittest.TestCase):
    """The user (22 December): "1 picture and 3 pictures are missing info
    about how they work in manage". Text only said what it does; the other
    two said nothing, and the ? was a tooltip a phone never shows."""

    def test_each_picture_type_says_how_it_works(self):
        self.assertIn("const WORKFLOW_HOW = {", PAGE)
        self.assertIn("'One key frame guides the video: it starts from this picture. '", PAGE)
        self.assertIn("'Three key frames guide the video: First (F), Middle (M) and Last (L). '", PAGE)
        self.assertIn("'Weight sets how closely the video matches each picture. '", PAGE)
        self.assertIn('<p class="mf-wf-none mf-wf-how muted">${WORKFLOW_HOW[type]}</p>', PAGE)
        self.assertIn('aria-label="Weight: how closely the video keeps to this picture, 0 to 1"', PAGE)


class OneGenerateTest(unittest.TestCase):
    """The user (22 December): "what is the point of having both of the
    generate buttons, i think the single generate now is enough since it
    generates the selected frame". Online photo drew F with Gemini; Generate
    now draws it with whatever draws F (Settings or the Tale), Gemini
    included, and says which before it starts."""

    def test_no_online_photo(self):
        self.assertNotIn("mf-online-photo-btn", PAGE)
        self.assertNotIn("fetchSlotReferencePhoto", PAGE)
        self.assertNotIn("/api/manage/reference-photo", PAGE)
        self.assertFalse(hasattr(ds, "generate_reference_image_to_slot"))
        self.assertIn('onclick="generateTickedKeyframes(${row.number})"', PAGE)


if __name__ == "__main__":
    unittest.main()
