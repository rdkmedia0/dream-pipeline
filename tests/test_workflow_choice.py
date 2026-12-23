"""The workflow decides the type (v1.17.0, F60).

Run from the repo root:  python -m unittest discover -s tests

The user (23 December 2026): "instead of choosing txt, 1 image, 2 image
manually, this is set by the template ... Then our tool layout changes
accordingly. It should be possible as it is currently to choose default as
global or set on each video."
"""
import base64
import json
import shutil
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _test_root import ROOT as _ROOT  # noqa: E402  (before dream_step, see there)

import dream_step as ds  # noqa: E402
import generate_dream as gd  # noqa: E402
import web_ui  # noqa: E402

PROJECT, N = "WorkflowChoiceTest", 41
TWO, TEXT = "workflow_api_template_two_fml.json", "workflow_api_template_words_t2v.json"
BUILTIN = ds.BUILTIN_WORKFLOW_FILES
KF = {"first": "a duck on a pond", "middle": "it dives", "last": "it surfaces"}
PIXEL = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==")
SCRIPT = ("[Scene Setup]: A duck on a pond.\n\n[Timeline & Audio Sync]:\n00:00-00:12:\n"
          "- Video: The duck's mouth opens as it dives.\n- Audio: Voice A [Duck]: \"Cold!\"\n")


def tearDownModule():
    shutil.rmtree(_ROOT, ignore_errors=True)


class _Case(unittest.TestCase):
    def setUp(self):
        shutil.rmtree(_ROOT, ignore_errors=True)
        self.dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.dir, True)
        self.data = _ROOT / "projects" / PROJECT / "_data"
        for folder in (_ROOT / "config", self.data):
            folder.mkdir(parents=True)
        (_ROOT / "config" / "config.json").write_text(json.dumps({
            "projects_root": str(_ROOT / "projects"), "ollama_url": "http://127.0.0.1:9",
            "comfyui_url": "http://127.0.0.1:9", "creative_model": "none", "vision_model": "none"}), encoding="utf-8")
        for name, value in (("WORKFLOWS_DIR", self.dir), ("CUSTOM_WORKFLOWS_PATH", self.dir / "custom_workflows.json")):
            patch = mock.patch.object(ds, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        for name in (TWO, TEXT):
            (self.dir / name).write_text("{}", encoding="utf-8")
        ds.save_custom_workflows({
            TWO: {"type": "fml", "title": "Two pictures", "fit": True, "image_nodes": {"first": "1", "last": "2"}},
            TEXT: {"type": "t2v", "title": "Words", "fit": True}})
        ds.resolve_project_globals(PROJECT)
        ds.save_creative_fields(PROJECT, "Comedy", "Look one", "", 12, "512x896", "")

    def spec(self, **values):
        path = self.data / f"spec_{N:03d}.json"
        if values:
            path.write_text(json.dumps({"number": N, "title": "Duck", "premise": "p", "positive_prompt": SCRIPT,
                                        "negative_prompt": "text", "description": "d", "tags": "t", **values}), encoding="utf-8")
        return json.loads(path.read_text(encoding="utf-8"))

    def picture(self, slot):
        ds.save_uploaded_image(N, slot, PIXEL, ".png")

    def row(self):
        return web_ui.h_manage_rows({"project": [PROJECT], "numbers": [str(N)]}, {})["rows"][0]

    def creative(self, **fields):
        return web_ui.h_creative_page_save({}, {"project": PROJECT, "sections": {}, "guide_strengths": {
            "first": 0.5, "middle": 0.6, "last": 0.9}, "fields": {"genre": "Comedy", "styles": ["Look one"],
            "concept_directive": "", "resolution": "512x896", "duration_s": 12, **fields}})


class ListTest(_Case):
    def test_each_workflow_says_which_pictures_it_takes(self):
        found = {w["id"]: (w["label"], w["slots"], w["weights"]) for w in ds.workflow_choices()}
        self.assertEqual(found[BUILTIN["t2v"]], ("Text only", [], []))
        self.assertEqual(found[BUILTIN["i2v"]], ("First picture", ["image"], []))
        self.assertEqual(found[BUILTIN["fml"]], ("First, middle, last", ["first", "middle", "last"], ["first", "middle", "last"]))
        self.assertEqual(found[TWO], ("First and last", ["first", "last"], []))

    def test_named_by_the_template_not_by_its_pictures(self):
        titles = {w["id"]: w["title"] for w in ds.workflow_choices()}
        self.assertEqual([titles[BUILTIN[t]] for t in ("t2v", "i2v", "fml")],
                         ["LTX-2.3: Text to Video", "LTX-2.3: Image to Video", "LTX-2.3: First Middle Last Frame"])
        self.assertEqual(titles[TWO], "Two pictures")
        registry = ds.load_custom_workflows()
        registry[TWO]["title"] = "LTX-2.3: Image to Video"
        ds.save_custom_workflows(registry)
        self.assertEqual(ds.workflow_choice(BUILTIN["i2v"])["title"], "LTX-2.3: Image to Video (built-in)")

    def test_the_models_name_from_its_file(self):
        for file, name in (("ltx-2-3-22b-dev_fp8.safetensors", "LTX-2.3"), ("ltx-2-19b-dev.safetensors", "LTX-2"),
                           ("wan2.2_i2v_14B.safetensors", "WAN-2.2"), ("sub\\hunyuan_video.gguf", "")):
            (self.dir / TEXT).write_text(json.dumps({"1": {"class_type": "UNETLoader", "inputs": {"unet_name": file}}}), encoding="utf-8")
            ds._MODEL_NAMES.clear()
            self.assertEqual(ds.workflow_model_name(TEXT), name)

    def test_removing_one_that_is_needed_is_refused_with_where(self):
        self.spec(workflow="fml2v", workflow_id=TWO)
        with self.assertRaisesRegex(ValueError, rf"#{N} in {PROJECT}"):
            web_ui.h_workflow_files_delete({}, {"filename": TWO})
        (self.data / "index.json").write_text(json.dumps([{"number": N, "published": True}]), encoding="utf-8")
        web_ui.h_workflow_files_delete({}, {"filename": TWO})
        self.assertIsNone(ds.workflow_choice(TWO))


class DefaultTest(_Case):
    def test_settings_then_project_then_video(self):
        self.assertEqual(self.row()["workflow_id"], BUILTIN["t2v"])
        with mock.patch.object(web_ui, "_check_template_files"):
            web_ui.h_workflow_files_default({}, {"filename": TWO})
        self.assertEqual((self.row()["workflow_id"], self.row()["workflow"]), (TWO, "fml2v"))
        self.creative(default_workflow_id=BUILTIN["i2v"])
        self.assertEqual(self.row()["workflow_id"], BUILTIN["i2v"])
        self.spec(workflow="fp8_t2v", workflow_id=TEXT)
        self.assertEqual(self.row()["workflow_id"], TEXT)
        self.creative(default_workflow_id="")
        self.assertEqual(ds.creative_fields()["default_workflow_id"], "")
        self.assertEqual(ds.project_default_choice()["id"], TWO)

    def test_a_project_saved_before_keeps_its_own_choice(self):
        (self.data / "video_defaults.json").write_text(json.dumps({"default_workflow": "fml2v"}), encoding="utf-8")
        ds.save_config({"default_workflow_id": TEXT})
        self.assertEqual(ds.creative_fields()["default_workflow_id"], BUILTIN["fml"])


class RenderTest(_Case):
    def load(self, *args):
        with mock.patch.object(ds, "project_render_settings", return_value=(512, 896, 12)):
            return gd.load_workflow_template(*args)[0]

    def test_a_video_from_before_renders_as_it_did(self):
        self.assertEqual(self.load("fml2v")["path"].name, BUILTIN["fml"])
        registry = ds.load_custom_workflows()
        registry[TEXT]["active"] = True
        ds.save_custom_workflows(registry)
        self.assertEqual(self.load("fp8_t2v")["path"].name, TEXT)
        self.assertEqual(self.load("fp8_t2v", BUILTIN["t2v"])["path"].name, BUILTIN["t2v"])

    def test_a_removed_one_is_said_and_nothing_else_is_used(self):
        with self.assertRaisesRegex(SystemExit, "no longer in this tool"):
            self.load("fp8_t2v", "workflow_api_gone_t2v.json")
        self.spec(workflow="fp8_t2v", workflow_id="workflow_api_gone_t2v.json")
        with self.assertRaisesRegex(ds.RenderFailed, "Pick another one"):
            ds.run_render(N, "render")
        self.assertEqual(self.row()["workflow_id"], "workflow_api_gone_t2v.json")

    def test_its_words_are_only_for_the_family_it_is_of(self):
        spec = {"workflow": "i2v", "workflow_id": TWO}
        self.assertEqual(ds.chosen_workflow(spec)["id"], BUILTIN["i2v"])


class FirstAndLastTest(_Case):
    def test_saving_keeps_the_workflow_and_the_middle_prompt(self):
        self.spec(workflow="fml2v", fml2v_keyframe_prompts=KF)
        web_ui.h_keyframes_row_save({}, {"project": PROJECT, "number": N, "workflow_id": TWO, "text_only": True,
                                         "fields": {"first": "a duck asleep", "last": "it wakes"}})
        saved = self.spec()
        self.assertEqual((saved["workflow"], saved["workflow_id"]), ("fml2v", TWO))
        self.assertEqual(saved["fml2v_keyframe_prompts"], {"first": "a duck asleep", "middle": "it dives", "last": "it wakes"})

    def test_two_pictures_are_enough_and_a_middle_one_is_left_alone(self):
        spec = self.spec(workflow="fml2v", workflow_id=TWO)
        self.picture("first")
        with self.assertRaises(ds.RenderFailed):
            ds.check_image_prerequisites(N, spec)
        self.picture("last")
        self.picture("middle")
        ds.check_image_prerequisites(N, spec)
        ds._use_pictures_there(N, spec)
        saved = self.spec()
        self.assertTrue(saved["fml2v_first_image"] and saved["fml2v_last_image"])
        self.assertNotIn("fml2v_middle_image", saved)
        self.assertEqual(ds._put_away_stems(saved), {"2"})

    def test_a_missing_picture_is_drawn_from_its_words(self):
        spec = self.spec(workflow="fml2v", workflow_id=TWO, fml2v_keyframe_prompts={"first": "a duck", "last": "it wakes"})
        ds.check_image_prerequisites(N, spec)

    def test_the_ai_is_asked_for_two(self):
        self.spec(workflow="fml2v", workflow_id=TWO)
        payload = ds.build_keyframes_request_payload(N, ("first", "last"))
        self.assertNotIn("middle", json.dumps(payload["output_schema"] if "output_schema" in payload else payload))
        hint = ds._frame_prompts_hint("fml2v", ("first", "last"), "it.")
        self.assertNotIn("middle", hint)

    def test_one_answer_short_is_asked_again(self):
        self.spec(workflow="fml2v", workflow_id=TWO)
        answers = [({"fml2v_keyframe_prompts": {"first": "a"}}, []),
                   ({"fml2v_keyframe_prompts": {"first": "a", "last": "b"}}, [])]
        with mock.patch.object(ds, "_creative_completion", side_effect=answers) as call:
            merged, _ = ds._generate_keyframes_content(N, "x", slots=("first", "last"))
        self.assertEqual((call.call_count, merged["fml2v_keyframe_prompts"]), (2, {"first": "a", "last": "b"}))


class TestVideoTest(_Case):
    def run_test(self, **body):
        with mock.patch.object(web_ui, "_run_workflow_test_render") as render, \
                mock.patch.object(web_ui, "_check_template_files"):
            web_ui.h_workflow_files_test({"project": [PROJECT]}, {
                "project": PROJECT, "type": "fml", "filename": TWO, "wiring": {"image_nodes": {"first": "1", "last": "2"}}, **body})
            for _ in range(200):
                if render.called:
                    break
                time.sleep(0.01)
        web_ui._WORKFLOW_TESTS.clear()
        return render.call_args[0]

    def test_a_real_videos_own_script_and_pictures(self):
        self.spec(workflow="fml2v")
        self.picture("first")
        self.assertEqual(web_ui.h_workflow_test_videos({"project": [PROJECT], "slots": ["first,last"]}, {})["videos"], [])
        self.picture("last")
        self.assertEqual(web_ui.h_workflow_test_videos({"project": [PROJECT], "slots": ["first,last"]}, {})["videos"],
                         [{"number": N, "title": "Duck"}])
        args = self.run_test(number=N)
        self.assertEqual(args[4], (SCRIPT, "text"))
        self.assertEqual(sorted(args[3]), ["first", "last"])
        # Copies: the test deletes the pictures it was given.
        ours = {str(p) for p in ds.find_reference_images(N)}
        self.assertFalse(ours & {str(p) for p in args[3].values()})

    def test_the_script_is_what_is_sent(self):
        class Sent(Exception):
            pass
        with mock.patch.object(gd, "build_prompt", side_effect=Sent) as build, \
                mock.patch.object(gd, "find_comfyui_base_url", return_value="http://x"):
            with self.assertRaises(Sent):
                gd.run_test_render(self.dir / TEXT, {}, None, None, ("my words", "no text"))
        self.assertEqual(build.call_args[0][2:4], ("my words", "no text"))


if __name__ == "__main__":
    unittest.main()
