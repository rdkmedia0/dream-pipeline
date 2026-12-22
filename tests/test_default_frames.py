"""Default frames on the Creative tab, and picture prompts written with the
script (v1.13.3).

Run from the repo root:  python -m unittest discover -s tests

The user (22 December 2026): the Creative tab always showed the 3-picture
weights, though a project may not use 3 pictures. "Users can choose the
default supported frame type ... Text, First frame, FML. Weight option
selectable accordingly per chosen type. When the user generates the script
via ai, it should automatically populate the chosen frame prompts also
where used. User can change them as needed under manage."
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

PROJECT = "DefaultFramesTest"
NUMBER = 207
SOURCE = Path(web_ui.__file__).read_text(encoding="utf-8")
SCRIPT = ("[Scene Setup]: A hedgehog on a garden wall at dawn.\n\n"
          "[Timeline & Audio Sync]:\n"
          "00:00-00:06:\n- Video: The hedgehog's mouth opens as it shouts at the sun.\n"
          "- Audio: Voice A [Hedgehog]: \"Too bright!\"\n\n"
          "00:06-00:12:\n- Video: The hedgehog's mouth snaps shut as it curls up.\n"
          "- Audio: Voice A [Hedgehog]: \"Wake me at noon.\"\n")
KF = {"first": "a hedgehog curled on a wall", "middle": "Maintain everything, but it uncurls",
      "last": "Maintain everything, but it squints at the sun"}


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
        ds.save_creative_fields(PROJECT, "Comedy", "Look one", "", 12, "512x896", "")

    def save(self, frames):
        fields = {"genre": "Comedy", "styles": ["Look one"], "concept_directive": "",
                  "resolution": "512x896", "default_workflow": frames, "duration_s": 12}
        return web_ui.h_creative_page_save({}, {"project": PROJECT, "fields": fields, "sections": {},
                                                "guide_strengths": {"first": 0.5, "middle": 0.6, "last": 0.9}})

    def row(self):
        return web_ui.h_manage_rows({"project": [PROJECT], "numbers": [str(NUMBER)]}, {})["rows"][0]

    def spec(self):
        return json.loads((self.data / f"spec_{NUMBER}.json").read_text(encoding="utf-8"))


class DefaultFramesTest(_Case):
    def test_text_only_until_a_project_chooses(self):
        self.assertEqual(ds.creative_fields()["default_workflow"], "fp8_t2v")
        self.assertEqual(self.row()["workflow"], "fp8_t2v")

    def test_saved_and_used_by_a_tale_with_no_script(self):
        for frames in ("fml2v", "i2v", "fp8_t2v"):
            self.assertEqual(self.save(frames)["default_workflow"], frames)
            self.assertEqual(self.row()["workflow"], frames)

    def test_the_weights_are_kept_whatever_the_choice(self):
        self.save("i2v")
        self.assertEqual(ds.creative_fields()["guide_strengths"], {"first": 0.5, "middle": 0.6, "last": 0.9})

    def test_a_tales_own_choice_wins(self):
        self.save("fml2v")
        (self.data / f"spec_{NUMBER}.json").write_text(json.dumps({
            "number": NUMBER, "title": "t", "premise": "p", "positive_prompt": SCRIPT, "negative_prompt": "text",
            "description": "d", "tags": "t", "workflow": "fp8_t2v"}), encoding="utf-8")
        self.assertEqual(self.row()["workflow"], "fp8_t2v")

    def test_an_unknown_choice_is_refused(self):
        with self.assertRaises(ValueError):
            self.save("sideways")


class PromptsWithTheScriptTest(_Case):
    def answer(self, **more):
        return {"title": "Too Bright", "premise": "p", "positive_prompt": SCRIPT, "negative_prompt": "text",
                "description": "d", "tags": "hedgehog", **more}

    def write(self, workflow, answer):
        blank = {k: "" for k in ("title", "premise", "positive_prompt", "negative_prompt", "description", "tags")}
        with mock.patch.object(ds, "_creative_completion", return_value=(answer, [])) as call:
            ds.write_row_spec(NUMBER, workflow, blank, None)
        return call

    def test_three_picture_prompts_come_with_the_script(self):
        call = self.write("fml2v", self.answer(fml2v_keyframe_prompts=KF))
        self.assertIn("fml2v_keyframe_prompts", call.call_args[0][0])
        self.assertEqual(self.spec()["fml2v_keyframe_prompts"], KF)
        self.assertEqual(self.row()["fml_prompts"], KF)

    def test_the_first_frame_prompt_comes_with_the_script(self):
        call = self.write("i2v", self.answer(i2v_generate_image_prompt="a hedgehog curled on a wall"))
        self.assertIn("i2v_generate_image_prompt", call.call_args[0][0])
        self.assertEqual(self.row()["i2v_prompt"], "a hedgehog curled on a wall")

    def test_text_only_asks_for_no_picture_prompt(self):
        call = self.write("fp8_t2v", self.answer())
        self.assertNotIn("i2v_generate_image_prompt", call.call_args[0][0])
        self.assertNotIn("fml2v_keyframe_prompts", call.call_args[0][0])

    def test_the_prompts_just_written_are_not_asked_for_again(self):
        # The page sends its boxes as they were before the script was
        # written: empty. Asking again would pay twice and replace them.
        self.write("fml2v", self.answer(fml2v_keyframe_prompts=KF))
        with mock.patch.object(ds, "_creative_completion") as call:
            ds.write_row_keyframes(NUMBER, "fml2v", {"first": "", "middle": "", "last": ""})
        call.assert_not_called()
        self.assertEqual(self.spec()["fml2v_keyframe_prompts"], KF)

    def test_a_changed_prompt_is_still_saved(self):
        self.write("fml2v", self.answer(fml2v_keyframe_prompts=KF))
        ds.write_row_keyframes(NUMBER, "fml2v", {**KF, "last": "it yawns"})
        self.assertEqual(self.spec()["fml2v_keyframe_prompts"]["last"], "it yawns")


class PageTest(unittest.TestCase):
    def test_three_choices_and_weights_only_for_three_pictures(self):
        self.assertIn("const CP_FRAMES = [['fp8_t2v', 'Text only'], ['i2v', 'First frame'], "
                      "['fml2v', 'First, middle, last']];", SOURCE)
        self.assertIn("""id="cp-weights"${d.default_workflow === 'fml2v' ? '' : ' hidden'}""", SOURCE)
        self.assertIn("document.getElementById('cp-weights').hidden = now.fields.default_workflow !== 'fml2v';",
                      SOURCE)
        self.assertIn("[f.default_workflow, g.default_workflow]", SOURCE)


if __name__ == "__main__":
    unittest.main()
