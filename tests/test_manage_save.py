"""What the Manage tab's saves write, and when they are allowed to call the AI.

Run from the repo root:  python -m unittest discover -s tests

Goes through web_ui's own request handlers against a throwaway project.
The functions that call Gemini/Ollama are replaced by recorders, so a test
fails if a save that should be plain text reaches the AI at all.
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

PROJECT = "SaveTest"
NUMBER = 7
TITLE = "The Hippo's Bubble Bath"
FOLDER = f"Dream #{NUMBER} {TITLE}"
PROMPTS = {"first": "a hippo in mud", "middle": "a bubble rises", "last": "mud on an egret"}
TEXT = {
    "title": TITLE,
    "premise": "A polite hippo blames the egret.",
    "positive_prompt": ("[Scene Setup]: A hippo in a mud hole.\n[Timeline & Audio Sync]:\n"
                        "0:00-0:12 Video: The hippo soaks. Audio: \"Lovely day.\"\n"
                        "0:12-0:24 Video: A bubble pops. Audio: \"Not me.\""),
    "negative_prompt": "blurry, text",
    "description": "An old description of another story.",
    "tags": "hippo,submarine",
}


def tearDownModule():
    shutil.rmtree(_ROOT, ignore_errors=True)


class ManageSaveTest(unittest.TestCase):
    def setUp(self):
        shutil.rmtree(_ROOT, ignore_errors=True)
        (_ROOT / "config").mkdir(parents=True)
        self.project = _ROOT / "projects" / PROJECT
        (self.project / "_data").mkdir(parents=True)
        (self.project / "Reviewed").mkdir()
        # Closed ports: nothing here can reach a real Ollama or ComfyUI.
        (_ROOT / "config" / "config.json").write_text(json.dumps({
            "projects_root": str(_ROOT / "projects"),
            "ollama_url": "http://127.0.0.1:9", "comfyui_url": "http://127.0.0.1:9",
            "creative_model": "none", "vision_model": "none"}), encoding="utf-8")
        self.ai_calls = []
        for name in ("_generate_and_write_spec", "_generate_and_write_keyframes"):
            original = getattr(ds, name)
            self.addCleanup(setattr, ds, name, original)
            setattr(ds, name, self._recorder(name))

    def _recorder(self, name):
        def record(*args, **kwargs):
            self.ai_calls.append(name)
            return True
        return record

    def make_row(self, location=None, prompts=None, workflow="fml2v"):
        """location: None (never rendered), "active" or "reviewed"."""
        spec = dict(TEXT, number=NUMBER, workflow=workflow)
        if prompts:
            spec["fml2v_keyframe_prompts"] = dict(prompts)
        if location:
            folder = self.project / ("Reviewed" if location == "reviewed" else "") / FOLDER
            folder.mkdir()
            for stem in "123":
                (folder / f"{stem}.png").write_bytes(b"image")
            self.folder = folder
        self.spec_path = self.project / "_data" / f"spec_{NUMBER:03d}.json"
        self.spec_path.write_text(json.dumps(spec), encoding="utf-8")

    def spec(self):
        return json.loads(self.spec_path.read_text(encoding="utf-8"))

    def save(self, note="", workflow_type="fml", text_only=False, **changes):
        return web_ui.h_spec_row_save({}, {
            "project": PROJECT, "number": NUMBER, "type": workflow_type,
            "fields": dict(TEXT, **changes), "note": note, "text_only": text_only})

    def save_keyframes(self, fields, text_only=False):
        return web_ui.h_keyframes_row_save({}, {
            "project": PROJECT, "number": NUMBER, "type": "fml",
            "fields": fields, "text_only": text_only})

    def assertTextSaved(self, before, result):
        self.assertTrue(result["ok"], result["log"])
        self.assertEqual(self.ai_calls, [])
        after = self.spec()
        self.assertEqual(after["description"], "He heard nothing.")
        self.assertEqual(after["tags"], "hippo,egret")
        self.assertEqual(after.get("fml2v_keyframe_prompts"), before.get("fml2v_keyframe_prompts"))
        for field in ("title", "premise", "positive_prompt", "negative_prompt", "workflow"):
            self.assertEqual(after[field], before[field])

    def test_text_fix_never_calls_ai_wherever_the_video_is(self):
        for location in (None, "active", "reviewed"):
            for prompts in (PROMPTS, None):
                for text_only in (True, False):
                    with self.subTest(location=location, prompts=bool(prompts), text_only=text_only):
                        self.setUp()
                        self.make_row(location, prompts)
                        before = self.spec()
                        self.assertTextSaved(before, self.save(
                            text_only=text_only, description="He heard nothing.", tags="hippo,egret"))

    def test_new_script_composes_keyframe_prompts_once_not_twice(self):
        self.make_row()
        self.assertTrue(self.save(premise="Edited by hand.")["ok"])
        self.assertTrue(self.save_keyframes({"first": "", "middle": "", "last": ""})["ok"])
        self.assertEqual(self.ai_calls, ["_generate_and_write_keyframes"])

    def test_switching_a_complete_row_to_fml_saves_the_type_without_ai(self):
        self.make_row(workflow="fp8_t2v")
        self.assertTrue(self.save(text_only=True)["ok"])
        self.assertEqual(self.spec()["workflow"], "fml2v")
        self.assertEqual(self.ai_calls, [])

    def test_blank_field_is_still_composed_by_auto_generate(self):
        self.make_row("reviewed", PROMPTS)
        self.assertTrue(self.save(description="")["ok"])
        self.assertEqual(self.ai_calls, ["_generate_and_write_spec"])

    def test_ai_direction_still_reaches_the_ai(self):
        self.make_row("reviewed", PROMPTS)
        self.assertTrue(self.save(note="make it funnier")["ok"])
        self.assertEqual(self.ai_calls, ["_generate_and_write_spec"])

    def test_text_only_ignores_ai_direction(self):
        self.make_row("reviewed", PROMPTS)
        before = self.spec()
        self.assertTextSaved(before, self.save(
            note="make it funnier", text_only=True, description="He heard nothing.", tags="hippo,egret"))

    def test_text_only_refuses_a_blank_field_and_names_it(self):
        self.make_row("reviewed", PROMPTS)
        before = self.spec()
        result = self.save(text_only=True, description="  ", title="Another title")
        self.assertFalse(result["ok"])
        self.assertIn("description", result["log"])
        self.assertEqual(self.ai_calls, [])
        self.assertEqual(self.spec(), before)

    def test_text_only_keyframes_need_all_three_and_keep_the_images(self):
        self.make_row("active", PROMPTS)
        before = self.spec()
        for fields in (dict(PROMPTS, middle=""), {"first": "", "middle": "", "last": ""}):
            with self.subTest(fields=fields):
                result = self.save_keyframes(fields, text_only=True)
                self.assertFalse(result["ok"])
                self.assertIn("middle", result["log"])
                self.assertEqual(self.ai_calls, [])
                self.assertEqual(self.spec(), before)
                self.assertEqual(len(list(self.folder.glob("*.png"))), 3)

    def test_text_only_keyframes_saves_three_prompts_verbatim(self):
        self.make_row("reviewed", PROMPTS)
        new = dict(PROMPTS, last="the egret leaves")
        self.assertTrue(self.save_keyframes(new, text_only=True)["ok"])
        self.assertEqual(self.ai_calls, [])
        self.assertEqual(self.spec()["fml2v_keyframe_prompts"], new)


if __name__ == "__main__":
    unittest.main()
