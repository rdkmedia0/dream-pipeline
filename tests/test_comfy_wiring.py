"""Any ComfyUI template filled in with this tool's script, pictures, size
and length, and picked from Settings (F59).

Run from the repo root:  python -m unittest discover -s tests
"""
import json
import sys
import tempfile
import time
import threading
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
__import__("_test_root")  # its own folders, before dream_step: see there

import comfy_catalog as cc  # noqa: E402
import comfy_wiring as cw  # noqa: E402
import dream_step as ds  # noqa: E402
import generate_dream as gd  # noqa: E402
import web_ui  # noqa: E402
import workflow_introspect  # noqa: E402

TEXT, INT = ["STRING", {"multiline": True}], ["INT", {}]


def kind(required, output, **more):
    return {"input": {"required": required}, "output": output, **more}


TYPES = {
    "Text": kind({"value": TEXT}, ["STRING"]),
    "Int": kind({"value": ["INT", {"min": -2 ** 63, "max": 2 ** 63}]}, ["INT"]),
    "Yes": kind({"value": ["BOOLEAN", {}]}, ["BOOLEAN"]),
    "Switch": kind({"switch": ["BOOLEAN", {}], "on_true": ["*", {}], "on_false": ["*", {}]}, ["*"]),
    "Rewrite": kind({"prompt": TEXT, "max_length": INT, "model": [["writer.safetensors"], {}]}, ["STRING"]),
    "Encode": kind({"text": TEXT}, ["CONDITIONING"]),
    "Math": kind({"expression": ["STRING", {}], "values": ["COMFY_AUTOGROW_V3", {}]}, ["FLOAT", "INT"]),
    "Shape": kind({"aspect_ratio": [["16:9 (Wide)", "9:16 (Tall)"], {}], "megapixels": ["FLOAT", {}]}, ["INT", "INT"]),
    "Empty": kind({"width": ["INT", {"min": 64, "max": 4096, "step": 32}], "height": ["INT", {"min": 64, "max": 4096, "step": 32}],
                   "length": ["INT", {"min": 1, "max": 5000, "step": 8}]}, ["LATENT"]),
    "Noise": kind({"noise_seed": ["INT", {"max": 99}]}, ["NOISE"]),
    "Sample": kind({"positive": ["CONDITIONING"], "negative": ["CONDITIONING"], "latent": ["LATENT"], "noise": ["NOISE"]}, ["LATENT"]),
    "Create": kind({"samples": ["LATENT"], "fps": ["FLOAT", {}]}, ["VIDEO"]),
    "Save": kind({"video": ["VIDEO"]}, [], output_node=True),
    "LoadImage": kind({"image": [["a.png"], {"image_upload": True}]}, ["IMAGE", "MASK"]),
    "LoadVideo": kind({"file": [["a.mp4"], {"video_upload": True}]}, ["VIDEO"]),
    "Paid": kind({"prompt": TEXT, "duration": [["5", "10"], {}], "ratio": [["1:1", "9:16"], {}], "seed": INT},
                 ["VIDEO"], api_node=True),
    "Frames": kind({"prompt": TEXT, "first_frame": ["IMAGE"], "last_frame": ["IMAGE"], "length": INT}, ["VIDEO"]),
    "Resize": kind({"image": ["IMAGE"], "width": INT}, ["IMAGE", "INT"]),
    "Guides": kind({"prompt": TEXT, "g": ["COMFY_AUTOGROW_V3", {}]}, ["VIDEO"]),
    "Show": kind({"text": TEXT}, ["STRING"], output_node=True),
    "Two": kind({"prompt": TEXT, "a": ["IMAGE"], "b": ["IMAGE"]}, ["VIDEO"]),
}


def node(kind_, title=None, **inputs):
    return {"class_type": kind_, "_meta": {"title": title or kind_}, "inputs": inputs}


# Made of the parts real templates have: a switched-on step that rewrites the
# script, seconds turned into frames, and a shape picked from a list.
LONG = {
    "1": node("Text", "Prompt", value="a machine"), "2": node("Yes", "Enhance", value=True),
    "3": node("Rewrite", prompt=["1", 0], max_length=600, model="writer.safetensors"),
    "4": node("Switch", switch=["2", 0], on_true=["3", 0], on_false=["1", 0]),
    "5": node("Encode", text=["4", 0]), "6": node("Encode", text="blurry"),
    "7": node("Shape", aspect_ratio="16:9 (Wide)", megapixels=0.9),
    "8": node("Int", "Width", value=["7", 0]), "9": node("Int", "Height", value=["7", 1]),
    "10": node("Int", "Duration", value=5), "11": node("Int", "Frame Rate", value=24),
    "12": node("Math", expression="a*b+1", **{"values.a": ["10", 0], "values.b": ["11", 0]}),
    "13": node("Empty", width=["8", 0], height=["9", 0], length=["12", 1]), "14": node("Noise", noise_seed=5),
    "15": node("Sample", positive=["5", 0], negative=["6", 0], latent=["13", 0], noise=["14", 0]),
    "16": node("Create", samples=["15", 0], fps=["11", 0]), "17": node("Save", video=["16", 0]),
}


class FitTest(unittest.TestCase):
    def filled(self, prompt, seconds=24):
        prompt, found = cw.fit(prompt, TYPES)
        cw.apply(prompt, found["wiring"], 512, 896, seconds)
        return prompt, found

    def test_the_script_goes_in_word_for_word(self):
        prompt, found = self.filled(LONG)
        self.assertEqual((found["kind"], found["wiring"]["positive"], found["wiring"]["negative"]), ("t2v", "1", "6"))
        self.assertEqual(prompt["5"]["inputs"]["text"], ["1", 0])
        self.assertNotIn("3", prompt)       # nor is its model needed any more
        self.assertIn("3", LONG)            # the template itself is left alone

    def test_size_is_set_where_the_shape_came_in(self):
        prompt, _ = self.filled(LONG)
        self.assertEqual((prompt["8"]["inputs"]["value"], prompt["9"]["inputs"]["value"]), (512, 896))

    def test_seconds_stay_seconds_and_the_rate_is_left_alone(self):
        prompt, _ = self.filled(LONG)
        self.assertEqual((prompt["10"]["inputs"]["value"], prompt["11"]["inputs"]["value"]), (24, 24))

    def test_frames_follow_the_models_own_steps(self):
        plain = json.loads(json.dumps(LONG))
        plain["13"]["inputs"].update(width=768, height=512, length=97)
        prompt, _ = self.filled(plain)
        self.assertEqual(prompt["13"]["inputs"], {"width": 512, "height": 896, "length": 577})

    def test_a_list_of_lengths_and_shapes(self):
        paid = {"1": node("Paid", prompt="x", duration="5", ratio="1:1", seed=1), "2": node("Save", video=["1", 0])}
        prompt, found = self.filled(paid)
        self.assertEqual((prompt["1"]["inputs"]["duration"], prompt["1"]["inputs"]["ratio"]), ("10", "9:16"))
        self.assertEqual(cw.longest(found["wiring"]), 10)

    def test_no_limit_is_not_a_limit(self):
        self.assertIsNone(cw.longest(cw.fit(LONG, TYPES)[1]["wiring"]))

    def pictures(self, kind_, *names, titles=()):
        loads = {str(i): node("LoadImage", (titles or names)[i], image="a.png") for i in range(len(names))}
        more = {"length": 97} if kind_ == "Frames" else {}
        return {**loads, "8": node(kind_, prompt="x", **more, **{n: [str(i), 0] for i, n in enumerate(names)}),
                "9": node("Save", video=["8", 0])}

    def test_first_and_last_by_what_they_are_called(self):
        prompt = self.pictures("Frames", "last_frame", "first_frame", titles=("Load", "Load"))
        found = cw.fit(prompt, TYPES)[1]
        self.assertEqual((found["kind"], found["wiring"]["image_nodes"]), ("fml", {"last": "0", "first": "1"}))

    def test_reference_pictures_are_refused_not_used_as_moments(self):
        with self.assertRaisesRegex(cc.ComfyError, "reference pictures"):
            cw.fit(self.pictures("Two", "a", "b", titles=("Reference 1", "Reference 2")), TYPES)

    def test_unnamed_pictures_go_in_order_and_it_says_so(self):
        found = cw.fit(self.pictures("Two", "a", "b"), TYPES)[1]
        self.assertEqual(found["wiring"]["image_nodes"], {"first": "0", "last": "1"})
        self.assertIn("check the test video", " ".join(found["notes"]))

    def test_each_picture_s_weight_is_found(self):
        prompt = {"1": node("LoadImage", "FIRST FRAME", image="a.png"), "2": node("LoadImage", "LAST FRAME", image="a.png"),
                  "3": node("Resize", image=["1", 0], width=512), "4": node("Resize", image=["2", 0], width=["3", 1]),
                  "5": node("Int", "Strong", value=1), "6": node("Int", "Weak", value=1),
                  "7": node("Guides", prompt="x", **{"g.image_1": ["3", 0], "g.strength_1": ["5", 0],
                                                     "g.image_2": ["4", 0], "g.strength_2": ["6", 0]}),
                  "8": node("Save", video=["7", 0])}
        found = cw.fit(prompt, TYPES)[1]["wiring"]
        self.assertEqual({r: k["node"] for r, k in found["strengths"].items()}, {"first": "5", "last": "6"})
        cw.apply(prompt, found, 512, 896, 24, {"first": 1, "middle": 0.5})
        self.assertEqual(prompt["5"]["inputs"]["value"], 1)     # and M, which it lacks, is no fault

    def test_what_a_rewriter_is_told_is_not_the_script(self):
        prompt = json.loads(json.dumps(LONG))
        prompt["20"] = node("Text", "PROMPT INSTRUCT", value="You write prompts.")
        prompt["21"] = node("Rewrite", prompt=["20", 0], max_length=9, model="writer.safetensors")
        prompt["4"]["inputs"]["on_true"], prompt["2"]["inputs"]["value"] = ["21", 0], False
        self.assertEqual(self.filled(prompt)[1]["wiring"]["positive"], "1")

    def test_steps_that_only_show_something_are_left_out(self):
        prompt = {**json.loads(json.dumps(LONG)), "30": node("Show", text=["3", 0])}
        self.assertNotIn("30", self.filled(prompt)[0])

    def test_an_add_on_s_own_video_loader_is_seen_by_its_file(self):
        prompt = {**json.loads(json.dumps(LONG)), "6": node("Encode", text="gad.mp4")}
        with self.assertRaisesRegex(cc.ComfyError, "gad.mp4"):
            cw.fit(prompt, TYPES)

    def test_one_that_starts_from_a_video_is_refused(self):
        with self.assertRaisesRegex(cc.ComfyError, "a video"):
            cw.fit({"1": node("LoadVideo", file="a.mp4"), "2": node("Save", video=["1", 0])}, TYPES)

    def test_two_scripts_are_asked_about(self):
        two = {"1": node("Paid", "One", prompt="x", duration="5", ratio="1:1", seed=1),
               "2": node("Paid", "Two", prompt="y", duration="5", ratio="1:1", seed=1),
               "3": node("Save", video=["1", 0]), "4": node("Save", video=["2", 0])}
        found = cw.fit(two, TYPES)[1]
        self.assertIsNone(found["wiring"])
        self.assertEqual([t["id"] for t in found["texts"]], ["1|prompt", "2|prompt"])
        self.assertEqual(cw.fit(two, TYPES, "2|prompt")[1]["wiring"]["positive"], "2")


class RenderTest(unittest.TestCase):
    def build(self, prompt, **more):
        prompt, found = cw.fit(prompt, TYPES)
        with mock.patch.object(ds, "project_render_settings", return_value=(512, 896, 24)):
            return gd.build_prompt(prompt, found["wiring"], "my script", "nothing", **more)

    def test_a_template_is_filled_in_at_the_usual_size_too(self):
        prompt, seeds = self.build(LONG, randomize_seeds=True)
        self.assertEqual((prompt["1"]["inputs"]["value"], prompt["6"]["inputs"]["text"]), ("my script", "nothing"))
        self.assertEqual((prompt["8"]["inputs"]["value"], prompt["10"]["inputs"]["value"]), (512, 24))
        self.assertLessEqual(seeds[0], 99)

    def test_the_middle_picture_is_left_out(self):
        prompt = FitTest().pictures("Frames", "first_frame", "last_frame")
        out, _ = self.build(prompt, image_filenames={"first": "f", "middle": "m", "last": "l"}, guide_strengths={"middle": 1})
        self.assertEqual((out["0"]["inputs"]["image"], out["1"]["inputs"]["image"]), ("f", "l"))


class NoProjectTest(unittest.TestCase):
    def test_a_test_video_works_before_a_project_is_opened(self):
        with mock.patch.object(ds, "DATA_DIR", None):
            self.assertEqual(ds.project_render_settings(), (512, 896, 24))


class PickTest(unittest.TestCase):
    """From Settings: checked, kept, tested, confirmed."""

    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.types = json.loads(json.dumps(TYPES))
        self.needs = {"name": "x_i2v", "paid": False, "pictures": 0, "missing_nodes": [], "models": [], "ready": True}
        for target, name, value in (
                (ds, "WORKFLOWS_DIR", self.dir), (ds, "CUSTOM_WORKFLOWS_PATH", self.dir / "custom_workflows.json"),
                (ds, "load_config", lambda: {"comfyui_url": "http://x"}), (cc, "needs", lambda *a, **k: json.loads(json.dumps(self.needs))),
                (cc, "node_types", lambda *a, **k: self.types), (cc, "template", lambda *a, **k: {}),
                (cc, "convert", lambda *a: (json.loads(json.dumps(LONG)), [])),
                (cc, "templates", lambda *a, **k: [{"name": "x_i2v", "title": "My template", "kind": "video"}])):
            patch = mock.patch.object(target, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def use(self):
        return web_ui.h_comfy_template_use({}, {"name": "x_i2v"})

    def test_missing_models_are_named_and_nothing_is_kept(self):
        self.needs.update(ready=False, models=[{"name": "big.safetensors", "folder": "vae", "url": None, "there": False}])
        with mock.patch.dict(LONG["6"]["inputs"], {"text": "big.safetensors"}):
            out = self.use()
        self.assertEqual((out["ok"], out["needs"]["models"][0]["name"]), (False, "big.safetensors"))
        self.assertEqual(list(self.dir.iterdir()), [])

    def test_a_model_for_a_step_that_is_skipped_is_not_needed(self):
        self.needs["models"] = [{"name": "writer.safetensors", "folder": "text_encoders", "url": None, "there": False}]
        self.types["Rewrite"]["input"]["required"]["model"] = [["other.safetensors"], {}]
        self.assertTrue(self.use()["ok"])

    def test_it_needs_a_test_video_before_it_is_used(self):
        out = self.use()
        self.assertEqual((out["type"], out["filename"]), ("t2v", "workflow_api_template_x__t2v.json"))
        files = web_ui.h_workflow_files_list({}, None)
        mine = next(w for w in files["workflows"] if w["id"] == out["filename"])
        self.assertEqual((mine["title"], mine["label"], mine["ready"]), ("My template", "Text only", False))
        self.assertNotIn(out["filename"], [w["id"] for w in ds.workflow_choices()])
        with self.assertRaisesRegex(ValueError, "test video"):
            web_ui.h_workflow_files_default({}, {"filename": out["filename"]})
        self.assertTrue(web_ui.h_workflow_files_detect({}, {"type": "t2v", "filename": out["filename"]})["confident"])

    def test_a_test_video_shows_in_every_project_until_it_is_answered(self):
        out, go = self.use(), threading.Event()
        body = {"type": "t2v", "filename": out["filename"], "wiring": out["wiring"]}
        def render(test_id, *args):
            go.wait(5)
            web_ui._TEST_RENDER_RESULTS[test_id] = {"ok": True}
        waiting = lambda: web_ui.h_workflow_files_list({}, None)["tests"].get(out["filename"])
        with mock.patch.object(web_ui, "_run_workflow_test_render", render), \
                mock.patch.object(web_ui, "_project_from_qs", return_value="Any"):
            job = web_ui.h_workflow_files_test({}, body)["job_id"]
            self.assertIn(job, [j["job_id"] for j in web_ui.h_active_jobs({}, None)["jobs"]])
            self.assertIsNone(waiting()["ok"])
            go.set()
            for _ in range(100):
                if waiting()["ok"]:
                    break
                time.sleep(0.02)
            self.assertEqual((waiting()["ok"], waiting()["type"]), (True, "t2v"))
        web_ui.h_workflow_files_confirm({}, {**body, "accept": False})
        self.assertIsNone(waiting())

    def confirmed(self):
        out = self.use()
        web_ui.h_workflow_files_confirm({}, {"accept": True, "type": "t2v", "filename": out["filename"], "wiring": out["wiring"]})
        return out["filename"]

    def test_confirmed_it_makes_the_videos_that_pick_it(self):
        filename = self.confirmed()
        with mock.patch.object(ds, "project_render_settings", return_value=(512, 896, 24)):
            self.assertEqual(gd.load_workflow_template("fp8_t2v")[0]["path"].name, "workflow_api_fp8_t2v.json")
            cfg, template = gd.load_workflow_template("fp8_t2v", filename)
        self.assertEqual((cfg["path"], cfg["positive"], template["1"]["class_type"]), (self.dir / filename, "1", "Text"))

    def test_picked_again_the_one_in_use_is_left_alone(self):
        filename = self.confirmed()
        again = self.use()
        self.assertNotEqual(again["filename"], filename)
        self.assertEqual([w["id"] for w in ds.workflow_choices() if not w["builtin"]], [filename])
        titles = [w["title"] for w in web_ui.h_workflow_files_list({}, None)["workflows"] if not w["builtin"]]
        self.assertEqual(sorted(titles), ["My template", "My template (2)"])

    def test_picking_it_later_looks_whether_its_models_are_still_there(self):
        filename = self.confirmed()
        self.types.pop("Noise")
        with self.assertRaisesRegex(ValueError, "no longer has Noise"):
            web_ui.h_workflow_files_default({}, {"filename": filename})

    def test_too_short_for_the_project_is_said_before_rendering(self):
        filename = self.confirmed()
        registry = ds.load_custom_workflows()
        registry[filename]["lengths"][0].update(max=10)
        ds.save_custom_workflows(registry)
        with mock.patch.object(ds, "project_render_settings", return_value=(512, 896, 24)), \
                self.assertRaisesRegex(SystemExit, "up to 10 s"):
            gd.load_workflow_template("fp8_t2v", filename)

    def test_both_folders_are_looked_in(self):
        (self.dir / "workflow_api_mine_i2v.json").write_text("{}", encoding="utf-8")
        found = workflow_introspect.categorize_workflow_files()["i2v"]
        self.assertIn("workflow_api_mine_i2v.json", found)
        self.assertIn("workflow_api_i2v.json", found)


if __name__ == "__main__":
    unittest.main()
