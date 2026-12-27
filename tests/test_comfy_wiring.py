"""Any ComfyUI template filled in with this tool's script, pictures, size
and length, and picked from Settings (F59).

Run from the repo root:  python -m unittest discover -s tests
"""
import json
import sys
import tempfile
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
    "Slider": kind({"Xi": INT, "Xf": ["FLOAT", {}], "isfloatX": INT}, ["INT"]),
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

    def test_a_slider_that_keeps_its_number_twice(self):
        prompt = json.loads(json.dumps(LONG))
        prompt["10"] = node("Slider", "Clip Length ( in seconds )", Xi=5, Xf=5, isfloatX=0)
        prompt, found = cw.fit(prompt, TYPES)
        cw.apply(prompt, found["wiring"], 512, 896, 12)
        self.assertEqual(prompt["10"]["inputs"], {"Xi": 12, "Xf": 12.0, "isfloatX": 0})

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
        self.assertIn("check the first video", " ".join(found["notes"]))

    def test_numbered_pictures_go_by_their_number(self):
        def placed(index_1, index_2, *titles):
            return cw.fit({
                "1": node("LoadImage", titles[0], image="a.png"), "2": node("LoadImage", titles[1], image="a.png"),
                "3": node("Resize", image=["2", 0], width=512), "7": node("Guides", prompt="x", **{
                    "g.image_1": ["3", 0], "g.strength_1": 1.0, "g.index_1": index_1,
                    "g.image_2": ["1", 0], "g.strength_2": 1.0, "g.index_2": index_2}),
                "8": node("Save", video=["7", 0])}, TYPES)[1]
        for at, first in (((0, -1), "2"), ((-1, 0), "1"), ((0, ["9", 0]), "2")):
            found = placed(*at, "Load", "Load")
            self.assertEqual((found["wiring"]["image_nodes"]["first"], found["notes"]), (first, ["Its length can't be set from here."]))
        found = cw.fit(self.pictures("Two", "a", "b", titles=("Load Image2", "Load Image1")), TYPES)[1]
        self.assertEqual(found["wiring"]["image_nodes"], {"first": "1", "last": "0"})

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

    def test_a_step_that_is_switched_off_has_no_weight(self):
        # The all-in-one's F also went to a bypassed step, and lost its weight.
        for off, found in ((True, {"first": "7", "last": "7"}), (False, {"last": "7"})):
            prompt = {"1": node("LoadImage", "FIRST FRAME", image="a.png"), "2": node("LoadImage", "LAST FRAME", image="a.png"),
                      "6": node("Guides", prompt="x", image=["1", 0], strength=0.8, bypass=off),
                      "7": node("Guides", prompt=["6", 0], **{"g.image_1": ["1", 0], "g.strength_1": 1.0,
                                                               "g.image_2": ["2", 0], "g.strength_2": 1.0}),
                      "8": node("Save", video=["7", 0])}
            view = cw._View(prompt, TYPES)
            got = cw._strengths(view, {"first": ("1", "image"), "last": ("2", "image")})
            self.assertEqual({r: k["node"] for r, k in got.items()}, found)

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


class SettingsTest(unittest.TestCase):
    """The settings worth offering are found by what ComfyUI calls them."""
    TYPES = {**TYPES,
             "Unet": kind({"unet_name": [["ltx-2.5-a.gguf", "ltx-2.5-b.gguf", "wan2.2-a.gguf"], {}]}, ["MODEL"]),
             "Lora": kind({"model": ["MODEL"], "lora_name": [["x.safetensors"], {}], "strength_model": ["FLOAT", {"min": -100, "max": 100}],
                           "strength_clip": ["FLOAT", {}]}, ["MODEL"]),
             "Rows": kind({"model": ["MODEL"]}, ["MODEL"]),
             "Squeeze": kind({"image": ["IMAGE"], "img_compression": ["INT", {"min": 0, "max": 100}]}, ["IMAGE"]),
             "Pass": kind({"model": ["MODEL"], "latent": ["LATENT"], "text": TEXT, "a": ["IMAGE"], "b": ["IMAGE"],
                           "steps": ["INT", {"min": 1, "max": 100}], "cfg": ["FLOAT", {"min": 0, "max": 100, "step": 0.1}],
                           "sampler_name": [["euler", "dpm"], {}]}, ["LATENT"]),
             "Decode": kind({"samples": ["LATENT"], "tile_size": ["INT", {"min": 64, "max": 4096, "step": 32}], "overlap": ["INT", {"min": 0}],
                             "temporal_size": ["INT", {"min": 8, "max": 4096, "step": 4}],
                             "temporal_overlap": ["INT", {"min": 4, "max": 4096, "step": 4}]}, ["IMAGE"]),
             "Combine": kind({"images": ["IMAGE"], "video": ["BOOLEAN", {}]}, [], output_node=True)}

    def setUp(self):
        row = {"on": True, "lora": "sub/flow.safetensors", "strength": 0.8, "strengthTwo": None}
        self.prompt = {
            "1": node("Unet", unet_name="ltx-2.5-a.gguf"), "2": node("Lora", model=["1", 0], lora_name="x.safetensors", strength_model=0.3, strength_clip=0.3),
            "3": node("Rows", model=["2", 0], lora_1=row, lora_2={**row, "on": False, "lora": "off.safetensors"}),
            "20": node("LoadImage", image="a.png"), "21": node("LoadImage", image="b.png"),
            "22": node("Squeeze", image=["20", 0], img_compression=18), "23": node("Squeeze", image=["21", 0], img_compression=18),
            # The second pass is listed first: the order is the one they run in.
            "5": node("Pass", model=["3", 0], latent=["4", 0], text=["9", 0], a=["22", 0], b=["23", 0], steps=4, cfg=2.0, sampler_name="dpm"),
            "4": node("Pass", model=["3", 0], text=["9", 0], a=["22", 0], b=["23", 0], steps=["8", 0], cfg=1.0, sampler_name="euler"),
            "6": node("Decode", samples=["5", 0], tile_size=512, overlap=64, temporal_size=2048, temporal_overlap=8),
            "7": node("Combine", images=["6", 0], video=True), "8": node("Int", value=20), "9": node("Text", value="A cat")}
        found = {"seed_fields": {}}
        found["controls"] = cw.controls(self.prompt, self.TYPES, found)
        self.wiring, self.by = found, {c["label"]: c for c in found["controls"]}

    def applied(self, **by_label):
        prompt = json.loads(json.dumps(self.prompt))
        said = cw.apply_controls(prompt, self.wiring, {self.by[k.replace("_", " ")]["key"]: v for k, v in by_label.items()})
        return prompt, said

    def test_what_is_offered(self):
        self.assertEqual({k: c["value"] for k, c in self.by.items()}, {
            "Tile size": 512, "Tile overlap": 64, "Frames at a time": 2048, "Frames shared with the next": 8,
            "x": 0.3, "flow": 0.8, "Model file": "ltx-2.5-a.gguf", "Steps 1": 20, "Steps 2": 4, "Guidance 1": 1.0, "Guidance 2": 2.0,
            "Sampler 1": "euler", "Sampler 2": "dpm", "Picture compression": 18})
        self.assertEqual(self.by["Model file"]["choices"], ["ltx-2.5-a.gguf", "ltx-2.5-b.gguf"])    # never another model

    def test_values_go_where_they_belong(self):
        prompt, said = self.applied(Steps_1=30, flow=0, x=0, Model_file="ltx-2.5-b.gguf", Picture_compression=30, Guidance_2=2.0)
        at = {i: n["inputs"] for i, n in prompt.items()}
        self.assertEqual((at["8"]["value"], at["5"]["steps"], at["1"]["unet_name"]), (30, 4, "ltx-2.5-b.gguf"))
        self.assertEqual((at["3"]["lora_1"]["on"], at["3"]["lora_2"]), (False, self.prompt["3"]["inputs"]["lora_2"]))
        self.assertEqual((at["2"]["strength_model"], at["2"]["strength_clip"]), (0, 0))
        self.assertEqual((at["22"]["img_compression"], at["23"]["img_compression"]), (30, 30))
        self.assertNotIn("Guidance 2", said)        # its own value is no change

    def test_a_value_it_can_not_take(self):
        with self.assertRaisesRegex(ValueError, "Tile size must be between 64 and 4096"):
            cw.clean_setting(self.by["Tile size"], 9)
        self.assertEqual(cw.clean_setting(self.by["Tile size"], 500), 512)
        self.assertEqual(self.applied(Model_file="gone.gguf")[1], {})

    def test_what_the_tool_fills_in_itself_is_not_offered(self):
        found = cw.controls(self.prompt, self.TYPES, {"lengths": [{"node": "8", "field": "value"}]})
        self.assertNotIn("Steps 1", [c["label"] for c in found])

    def test_out_of_memory_names_the_settings_that_may_help(self):
        key = self.by["Frames at a time"]["key"]
        self.assertEqual(cw.memory_advice(self.wiring, {key: 64}, "6"), "Frames at a time (now 64) or Tile size (now 512)")
        self.assertEqual(cw.memory_advice(self.wiring, {}, "5"), "")      # not the step that decodes


class SecondPassTest(unittest.TestCase):
    """The user (27 December 2026): one middle picture is loaded, so which
    pass gets it is only how the JSON is connected, "a setting you can send
    when running a render"."""
    TYPES = {**TYPES,
             "Squeeze": kind({"image": ["IMAGE"], "img_compression": ["INT", {"min": 0, "max": 100}]}, ["IMAGE"]),
             "Place": kind({"latent": ["LATENT"], "num_guides": [["1", "2", "3"], {}]}, ["LATENT"])}

    def setUp(self):
        def guides(latent, *pictures):
            out = {"latent": latent, "num_guides": str(len(pictures))}
            for n, (image, at, strength) in enumerate(pictures, 1):
                out.update({f"num_guides.image_{n}": image, f"num_guides.frame_idx_{n}": at, f"num_guides.strength_{n}": strength})
            return node("Place", **out)
        self.prompt = {
            "1": node("LoadImage", image="a.png"), "2": node("LoadImage", image="b.png"), "3": node("LoadImage", image="c.png"),
            "11": node("Squeeze", image=["1", 0], img_compression=18), "12": node("Squeeze", image=["2", 0], img_compression=18),
            "13": node("Squeeze", image=["3", 0], img_compression=18), "5": node("Int", value=288),
            "20": guides(["19", 0], (["11", 0], 0, 0.8), (["12", 0], ["5", 0], 0.9), (["13", 0], -1, 0.6)),
            "30": guides(["20", 0], (["1", 0], 0, 0.8), (["3", 0], -1, 0.6)),
            "19": node("Empty", width=512, height=896, length=577)}
        self.wiring = {"image_nodes": {"first": "1", "middle": "2", "last": "3"}}

    def offered(self):
        self.wiring["controls"] = cw.controls(self.prompt, self.TYPES, self.wiring)
        return [c for c in self.wiring["controls"] if c["name"] == "guide"]

    def test_a_picture_the_second_pass_lacks_can_be_given_to_it(self):
        [found] = self.offered()
        self.assertEqual((found["label"], found["value"]), ("Middle picture in second pass", "Off"))
        first = json.loads(json.dumps(self.prompt["20"]))
        self.prompt["20"]["inputs"]["num_guides.strength_2"] = 0.7      # its weight, set for this render before the settings
        self.assertEqual(cw.apply_controls(self.prompt, self.wiring, {found["key"]: "On"}), {found["label"]: "On"})
        got = self.prompt["30"]["inputs"]
        self.assertEqual(got["num_guides"], "3")
        self.assertEqual([[got[f"num_guides.{p}_{n}"] for p in ("image", "frame_idx", "strength")] for n in (1, 2, 3)],
                         [[["1", 0], 0, 0.8], [["2", 0], ["5", 0], 0.7], [["3", 0], -1, 0.6]])     # M not roughened, as F and L here
        self.assertEqual({**first["inputs"], "num_guides.strength_2": 0.7}, self.prompt["20"]["inputs"])

    def test_off_is_the_workflow_as_it_is(self):
        [found] = self.offered()
        before = json.dumps(self.prompt)
        self.assertEqual(cw.apply_controls(self.prompt, self.wiring, {found["key"]: "Off"}), {})
        self.assertEqual(json.dumps(self.prompt), before)

    def test_it_is_only_offered_where_a_picture_is_left_out(self):
        [found] = self.offered()
        cw.apply_controls(self.prompt, self.wiring, {found["key"]: "On"})
        self.assertEqual(self.offered(), [])
        self.setUp()
        self.prompt["30"]["inputs"]["latent"] = ["19", 0]      # two videos beside each other are no two passes
        self.assertEqual(self.offered(), [])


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
    """From Settings: the workflows saved in ComfyUI, the complete ones kept."""

    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.types = json.loads(json.dumps(TYPES))
        self.config = {"comfyui_url": "http://x"}
        self.needs = {"paid": False, "clips": False, "pictures": 0, "missing_nodes": [], "models": [], "ready": True}
        self.missing = {}       # workflow name -> model files it lacks
        self.listed = [self.saved("x_i2v")]
        self.prompt = json.loads(json.dumps(LONG))
        def needs(base, name, *a, **k):
            return {"name": name, **json.loads(json.dumps(self.needs)), **(
                {"ready": False, "models": self.missing[name]} if name in self.missing else {})}
        for target, name, value in (
                (ds, "WORKFLOWS_DIR", self.dir), (ds, "CUSTOM_WORKFLOWS_PATH", self.dir / "custom_workflows.json"),
                (ds, "load_config", lambda: self.config), (ds, "save_config", lambda new: self.config.update(new)),
                (cc, "needs", needs), (cc, "forget", lambda: None),
                (cc, "node_types", lambda *a, **k: self.types), (cc, "template", lambda *a, **k: {}),
                (cc, "convert", lambda *a: (json.loads(json.dumps(self.prompt)), [])),
                (cc, "workflows", lambda *a, **k: self.listed)):
            patch = mock.patch.object(target, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def saved(self, title):
        return {"name": f"saved/{title}", "title": title, "model": "LTX-2.3", "problem": None}

    def lacks(self, name, *files):
        self.missing[name] = [{"name": f, "folder": "vae", "url": f"https://x/{f}", "there": False} for f in files]
        self.prompt["6"]["inputs"]["text"] = files[0]      # used by the prompt

    def look(self, **body):
        return web_ui.h_video_workflows({}, body)["workflows"]

    def use(self):
        self.assertTrue(self.look()[0]["file"])
        filename = self.config["video_workflows"][0]
        return {"type": "t2v", "filename": filename, "wiring": ds.load_custom_workflows()[filename]}

    def test_missing_files_are_listed_with_links_and_nothing_changes(self):
        self.lacks("saved/x_i2v", "big.safetensors")
        row = self.look()[0]
        self.assertEqual((row["title"], row["ready"], row["file"], row["missing"]), (
            "x_i2v", False, None, [{"name": "big.safetensors", "folder": "vae", "url": "https://x/big.safetensors"}]))
        self.assertEqual((list(self.dir.iterdir()), self.config), ([], {"comfyui_url": "http://x"}))

    def test_a_model_for_a_step_that_is_skipped_is_not_needed(self):
        self.needs["models"] = [{"name": "writer.safetensors", "folder": "text_encoders", "url": None, "there": False}]
        self.types["Rewrite"]["input"]["required"]["model"] = [["other.safetensors"], {}]
        self.assertTrue(self.look()[0]["ready"])

    def test_the_complete_ones_are_offered_and_one_is_the_default(self):
        self.listed += [self.saved("b_c"), self.saved("short")]
        self.lacks("saved/short", "big.safetensors")
        with mock.patch.object(cc, "absent_files", return_value=[]):
            rows = self.look()
        self.assertEqual([(r["title"], bool(r["file"])) for r in rows], [("x_i2v", True), ("b_c", True), ("short", False)])
        self.assertEqual(self.config["video_workflows"][0], "workflow_api_template_saved_x__t2v.json")
        self.assertEqual([w["title"] for w in ds.workflow_choices() if w["offered"]], ["b_c", "x_i2v"])
        self.assertIn(self.config["default_workflow_id"], self.config["video_workflows"])

    def test_no_longer_saved_it_is_no_longer_offered(self):
        filename = self.use()["filename"]
        self.listed = [self.saved("b")]
        self.look()
        self.assertEqual([w["title"] for w in ds.workflow_choices() if w["offered"]], ["b"])
        self.assertTrue(ds.workflow_choice(filename))       # videos that have it keep it
        self.assertEqual(self.config["default_workflow_id"], self.config["video_workflows"][0])

    def test_one_that_can_not_be_used_says_why(self):
        self.needs["paid"] = True
        row = self.look()[0]
        self.assertIn("Comfy key", row["problem"])
        self.assertFalse(row["ready"])
        self.needs["paid"] = False
        with mock.patch.object(web_ui, "_comfy_workflow_state", side_effect=KeyError("x")):
            self.assertIn("couldn't read", self.look()[0]["problem"])

    def confirmed(self):
        return self.use()["filename"]

    def test_confirmed_it_makes_the_videos_that_pick_it(self):
        filename = self.confirmed()
        with mock.patch.object(ds, "project_render_settings", return_value=(512, 896, 24)):
            self.assertEqual(gd.load_workflow_template("fp8_t2v")[0]["path"].name, "workflow_api_fp8_t2v.json")
            cfg, template = gd.load_workflow_template("fp8_t2v", filename)
        self.assertEqual((cfg["path"], cfg["positive"], template["1"]["class_type"]), (self.dir / filename, "1", "Text"))

    def test_changed_in_comfyui_the_one_in_use_is_left_alone(self):
        filename = self.confirmed()
        self.listed.insert(0, self.saved("a"))
        self.look()
        self.assertEqual((self.config["video_workflows"][1], self.config["default_workflow_id"]), (filename, filename))
        self.prompt["6"]["inputs"]["text"] = "changed"
        self.look()
        self.assertNotIn(filename, self.config["video_workflows"])
        # The default follows the same workflow, not another one like it.
        self.assertEqual(self.config["default_workflow_id"], self.config["video_workflows"][1])
        self.assertTrue(ds.workflow_choice(filename))

    def test_the_default_stays_in_its_file_when_that_gets_options(self):
        self.listed.append(self.saved("all"))
        self.look()
        self.config["default_workflow_id"] = self.config["video_workflows"][1]
        self.listed[1:] = [{**self.saved(f"all: {o}"), "name": f"saved/all#option={o}"} for o in ("1 Words / a", "2 Words")]
        rows = self.look()
        self.assertEqual(self.config["default_workflow_id"], rows[1]["file"])
        self.assertEqual(len({r["file"] for r in rows}), 3)
        self.assertEqual(ds.workflow_choice(rows[1]["file"])["title"], "all: 1 Words / a")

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


class ModelFilesTest(unittest.TestCase):
    def test_only_what_makes_the_video_is_named(self):
        steps = {"1": {"unet_name": "wan\\high.safetensors"}, "2": {"unet_name": "low.gguf"}, "3": {"ckpt_name": "all.ckpt"},
                 "4": {"vae_name": "vae.safetensors"}, "5": {"lora_name": "l.safetensors", "model": ["1", 0]},
                 "6": {"clip_name": "clip.safetensors"}, "7": {"model_name": "upscaler.safetensors"}, "8": {"model": "kj.safetensors"},
                 "9": {"unet_name": "low.gguf"}, "10": {"model": "seedance-pro"}}
        self.assertEqual(cw.model_files({k: {"inputs": v} for k, v in steps.items()}), ["high", "low", "all", "kj"])


if __name__ == "__main__":
    unittest.main()
