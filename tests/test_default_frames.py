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


class UseForAllTest(_Case):
    """One workflow for every video that isn't approved, to render them
    again together (the user, 23 December 2026)."""
    TEXT, ONE, THREE = "workflow_api_fp8_t2v.json", "workflow_api_i2v.json", "workflow_api_fml2v.json"

    def setUp(self):
        super().setUp()
        self.index = []
        # 1 idea with a script, 2 waits to be watched, 3 approved, 4 uploaded,
        # 5 approved and rendered again, 6 has it and its video hasn't.
        for n, folders in ((1, ()), (2, ("",)), (3, ("Reviewed",)), (4, ("",)), (5, ("", "Reviewed")), (6, ("",))):
            workflow_id = self.ONE if n == 6 else self.TEXT
            (self.data / f"spec_{n:03d}.json").write_text(json.dumps({
                "title": f"t{n}", "premise": "p", "positive_prompt": SCRIPT, "negative_prompt": "text", "description": "d",
                "tags": "t", "workflow": "i2v" if n == 6 else "fp8_t2v", "workflow_id": workflow_id,
                **({"i2v_generate_image_prompt": "a hedgehog"} if n == 2 else {})}), encoding="utf-8")
            name = ds.render_folder_name(ds.get_episode_label(), n, f"t{n}")
            for where in folders:
                folder = self.data.parent / where / name
                folder.mkdir(parents=True)
                (folder / f"{name}.mp4").write_bytes(b"v")
            if folders:
                self.index.append({"number": n, "title": f"t{n}", "folder": name, "published": n == 4,
                                   **({"workflow_id": self.TEXT} if n != 5 else {})})
        ds.INDEX_PATH.write_text(json.dumps(self.index), encoding="utf-8")

    def workflows(self):
        return {int(p.stem[5:]): json.loads(p.read_text(encoding="utf-8"))["workflow_id"] for p in self.data.glob("spec_*.json")}

    def ask(self, workflow_id):
        return web_ui.h_workflow_targets({"project": [PROJECT], "workflow_id": [workflow_id]}, {})

    def apply(self, workflow_id, numbers):
        return web_ui.h_workflow_apply({}, {"project": PROJECT, "workflow_id": workflow_id, "numbers": numbers})

    def test_approved_and_uploaded_ones_are_left_alone(self):
        self.assertEqual(self.ask(self.ONE), {"change": [1, 2, 5], "again": [2, 5, 6]})
        out = self.apply(self.ONE, [1, 2, 3, 4, 5])
        self.assertEqual((out["changed"], out["failed"], out["undescribed"], out["again"]), ([1, 2, 5], [], [1, 5], [2, 5, 6]))
        self.assertEqual(self.workflows(), {1: self.ONE, 2: self.ONE, 3: self.TEXT, 4: self.TEXT, 5: self.ONE, 6: self.ONE})
        self.assertEqual(self.ask(self.ONE)["change"], [])

    def test_only_the_workflow_changes_and_a_copy_is_kept(self):
        before = json.loads((self.data / "spec_002.json").read_text(encoding="utf-8"))
        self.apply(self.ONE, [2])
        after = json.loads((self.data / "spec_002.json").read_text(encoding="utf-8"))
        same = ("title", "premise", "positive_prompt", "negative_prompt", "description", "i2v_generate_image_prompt")
        self.assertEqual([after[k] for k in same], [before[k] for k in same])
        self.assertEqual(after["workflow"], "i2v")
        copies = list((self.data / "replaced").glob("spec_002_*.json"))
        self.assertEqual([json.loads(c.read_text(encoding="utf-8")) for c in copies], [before])
        self.assertEqual(len(list((self.data.parent).glob("*/*.mp4"))), 4)

    def test_one_being_rendered_is_not_changed(self):
        with mock.patch.dict(web_ui.JOBS, {"j": {"project": PROJECT, "status": "running", "numbers": [2]}}):
            out = self.apply(self.THREE, [1, 2])
        self.assertEqual((out["changed"], [f["number"] for f in out["failed"]]), ([1], [2]))
        self.assertEqual(self.workflows()[2], self.TEXT)

    def test_one_bad_script_does_not_stop_the_rest(self):
        real = ds.merge_and_write_spec

        def write(number, fields):
            if number == 1:
                raise SystemExit("[dream_step] tags are missing")
            real(number, fields)
        with mock.patch.object(ds, "merge_and_write_spec", write):
            out = self.apply(self.ONE, [1, 2])
        self.assertEqual((out["changed"], [f["number"] for f in out["failed"]]), ([2], [1]))
        self.assertEqual(out["failed"][0]["error"], "tags are missing")

    def test_a_workflow_that_is_gone_or_too_short_is_refused(self):
        with self.assertRaises(SystemExit):
            self.apply("gone.json", [1])
        with mock.patch.object(web_ui.ds, "workflow_choice", return_value={**ds.workflow_choice(self.ONE), "max_s": 5}):
            with self.assertRaisesRegex(ValueError, "up to 5 seconds"):
                self.apply(self.ONE, [1])
        self.assertEqual(self.workflows()[1], self.TEXT)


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
    def test_weights_only_for_a_workflow_that_has_them(self):
        self.assertIn("""id="cp-weights"${cpWorkflow(d.default_workflow_id).weights.length ? '' : ' hidden'}""", SOURCE)
        self.assertIn("document.getElementById('cp-weights').hidden = !wf.weights.length;", SOURCE)
        self.assertIn("[f.default_workflow_id, g.default_workflow_id]", SOURCE)


if __name__ == "__main__":
    unittest.main()
