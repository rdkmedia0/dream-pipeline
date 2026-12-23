"""What the connected ComfyUI has, and workflows made ready to run (F59).

Run from the repo root:  python -m unittest discover -s tests

A stand-in ComfyUI answers here with a free workflow (its nodes in a
subgraph, as ComfyUI's own templates have them) and a paid one.
"""
import json
import sys
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
__import__("_test_root")  # its own folders, before dream_step: see there

import comfy_catalog as cc  # noqa: E402
import dream_step as ds  # noqa: E402
import web_ui  # noqa: E402

TYPES = {
    "UNETLoader": {"input": {"required": {"unet_name": [["old.safetensors"], {}], "weight_dtype": [["default"], {}]}}},
    "CLIPTextEncode": {"input": {"required": {"text": ["STRING", {"multiline": True}], "clip": ["CLIP"]}}},
    "CLIPLoader": {"input": {"required": {"clip_name": ["COMBO", {"options": ["t5.safetensors"]}]}}},
    "KSampler": {"input": {"required": {"model": ["MODEL"], "seed": ["INT", {}], "steps": ["INT", {}],
                                        "positive": ["CONDITIONING"]}}},
    "SaveVideo": {"output_node": True, "input": {"required": {"video": ["VIDEO"], "filename_prefix": ["STRING", {}]}}},
    "LoadImage": {"input": {"required": {"image": [["a.png"], {"image_upload": True}]}}},
    "Magi2ImageToVideoApi": {"api_node": True, "input": {
        "required": {"prompt": ["STRING", {}], "duration": ["INT", {}], "first_frame": ["IMAGE"]},
        "optional": {"last_frame": ["IMAGE"], "seed": ["INT", {}]}}},
}

for _name, _makes in {"UNETLoader": "MODEL", "CLIPLoader": "CLIP", "CLIPTextEncode": "CONDITIONING", "KSampler": "VIDEO",
                      "LoadImage": "IMAGE", "Magi2ImageToVideoApi": "VIDEO"}.items():
    TYPES[_name]["output"] = [_makes]

SUBGRAPH = "0b9c-video"
FREE = {
    "nodes": [
        {"id": 1, "type": "MarkdownNote", "widgets_values": ["Read me"]},
        {"id": 5, "type": SUBGRAPH, "inputs": [
            {"name": "text", "type": "STRING", "widget": {"name": "text"}, "link": None},
            {"name": "seed", "type": "INT", "link": 9}],
         "outputs": [{"name": "VIDEO", "type": "VIDEO"}], "widgets_values": ["a cat"]},
        {"id": 6, "type": "SaveVideo", "inputs": [
            {"name": "video", "type": "VIDEO", "link": 8},
            {"name": "filename_prefix", "type": "STRING", "widget": {"name": "filename_prefix"}, "link": None}],
         "widgets_values": ["video/x"]},
        {"id": 7, "type": "PrimitiveNode", "widgets_values": [42, "randomize"]},
    ],
    "links": [[8, 5, 0, 6, 0, "VIDEO"], [9, 7, 0, 5, 1, "INT"]],
    "definitions": {"subgraphs": [{
        "id": SUBGRAPH,
        "inputs": [{"name": "text", "linkIds": [20]}, {"name": "seed", "linkIds": [21]}],
        "outputs": [{"name": "VIDEO", "linkIds": [25]}],
        "nodes": [
            {"id": 1, "type": "UNETLoader", "inputs": [
                {"name": "unet_name", "widget": {"name": "unet_name"}, "link": None},
                {"name": "weight_dtype", "widget": {"name": "weight_dtype"}, "link": None}],
             "widgets_values": ["new.safetensors", "default"], "properties": {"models": [
                 {"name": "new.safetensors", "url": "https://huggingface.co/x/new.safetensors", "directory": "diffusion_models"}]}},
            {"id": 2, "type": "CLIPLoader", "inputs": [{"name": "clip_name", "widget": {"name": "clip_name"}, "link": None}],
             "widgets_values": ["t5.safetensors"], "properties": {"models": [
                 {"name": "t5.safetensors", "url": "javascript:alert(1)", "directory": "text_encoders"}]}},
            {"id": 3, "type": "CLIPTextEncode", "inputs": [
                {"name": "clip", "link": 22}, {"name": "text", "widget": {"name": "text"}, "link": 20}],
             "widgets_values": ["inside text"]},
            {"id": 4, "type": "KSampler", "inputs": [
                {"name": "model", "link": 26}, {"name": "positive", "link": 23},
                {"name": "seed", "widget": {"name": "seed"}, "link": 21},
                {"name": "steps", "widget": {"name": "steps"}, "link": None}],
             "widgets_values": [7, "fixed", 30]},
            {"id": 8, "type": "LoraLoader", "mode": 4, "inputs": [{"name": "model", "type": "MODEL", "link": 24}],
             "outputs": [{"name": "MODEL", "type": "MODEL"}]},
        ],
        "links": [
            {"id": 20, "origin_id": -10, "origin_slot": 0, "target_id": 3, "target_slot": 1, "type": "STRING"},
            {"id": 21, "origin_id": -10, "origin_slot": 1, "target_id": 4, "target_slot": 2, "type": "INT"},
            {"id": 22, "origin_id": 2, "origin_slot": 0, "target_id": 3, "target_slot": 0, "type": "CLIP"},
            {"id": 23, "origin_id": 3, "origin_slot": 0, "target_id": 4, "target_slot": 1, "type": "CONDITIONING"},
            {"id": 24, "origin_id": 1, "origin_slot": 0, "target_id": 8, "target_slot": 0, "type": "MODEL"},
            {"id": 26, "origin_id": 8, "origin_slot": 0, "target_id": 4, "target_slot": 0, "type": "MODEL"},
            {"id": 25, "origin_id": 4, "origin_slot": 0, "target_id": -20, "target_slot": 0, "type": "VIDEO"},
        ]}]},
}
PAID = {
    "nodes": [
        {"id": 1, "type": "LoadImage", "widgets_values": ["a.png", "image"]},
        {"id": 2, "type": "Magi2ImageToVideoApi", "inputs": [{"name": "first_frame", "link": 1}],
         "widgets_values": ["a dog", 24, 5, "fixed"]},
        {"id": 3, "type": "SaveVideo", "inputs": [{"name": "video", "link": 2}], "widgets_values": ["video/p"]},
    ],
    "links": [[1, 1, 0, 2, 0, "IMAGE"], [2, 2, 0, 3, 0, "VIDEO"]],
}
SAVED = "/userdata?dir=workflows&recurse=true"
STATS = {"system": {"comfyui_version": "0.49.3"},
         "devices": [{"name": "cuda:0 NVIDIA GeForce RTX 5070 Ti : cudaMallocAsync", "vram_total": 17094475776}]}
PAGES = {"/system_stats": STATS, "/object_info": TYPES, SAVED: ["video_free.json", "api_paid.json"],
         "/userdata/workflows%2Fvideo_free.json": FREE, "/userdata/workflows%2Fapi_paid.json": PAID,
         "/models": ["diffusion_models", "loras", "text_encoders"], "/models/loras": [],
         "/models/diffusion_models": ["old.safetensors"], "/models/text_encoders": ["ltx\\t5.safetensors"]}


class _ComfyUI(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        page = self.server.pages.get(self.path)
        body = json.dumps(page).encode()
        self.send_response(404 if page is None else 200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class LibraryTest(unittest.TestCase):
    def setUp(self):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), _ComfyUI)
        self.server.pages = dict(PAGES)
        threading.Thread(target=self.server.serve_forever, args=(0.01,), daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)
        self.base = f"http://127.0.0.1:{self.server.server_port}"
        cc.forget()
        patch = mock.patch.object(ds, "load_config", return_value={"comfyui_url": self.base})
        patch.start()
        self.addCleanup(patch.stop)

    def library(self, **qs):
        return web_ui.h_comfy_library({k: [v] for k, v in qs.items()}, None)

    def test_version_and_card(self):
        self.assertEqual(cc.about(self.base), {"version": "0.49.3", "card": "NVIDIA GeForce RTX 5070 Ti", "vram_gb": 16})

    def test_only_saved_workflows_that_make_a_video_are_listed(self):
        self.server.pages.update({
            # What ComfyUI and its add-ons bring is not asked for.
            "/templates/index.json": [{"type": "video", "templates": [{"name": "theirs", "title": "Theirs", "models": ["New"]}]}],
            "/workflow_templates": {"My-Pack": ["theirs too"]},
            SAVED: ["video_free.json", "mine\\old one.json", "picture.json", "notes.txt"],
            "/userdata/workflows%2Fmine%2Fold%20one.json": PAID, 
            "/userdata/workflows%2Fpicture.json": {"nodes": [{"id": 1, "type": "LoadImage"}], "links": []},
        })
        self.assertEqual(self.library()["workflows"], [{"name": "saved/mine/old one", "title": "old one", "model": "Other", "problem": None},
                                                       {"name": "saved/video_free", "title": "video_free", "model": "New", "problem": None}])

    def test_one_that_can_not_be_read_is_listed_with_the_reason(self):
        self.server.pages.update({SAVED: ["broken.json", "export.json"],
                                  "/userdata/workflows%2Fexport.json": {"1": {"class_type": "SaveVideo", "inputs": {}}}})
        found = self.library()["workflows"]
        self.assertEqual([w["title"] for w in found], ["broken", "export"])
        self.assertIn("404", found[0]["problem"])
        self.assertIn("format", found[1]["problem"])

    def all_in_one(self, sound_on=False):
        """Two ways to a video in one file, with a loader for a sound that
        only the second uses, as people build them."""
        flow = json.loads(json.dumps(PAID))
        flow["nodes"] += [{"id": 20, "type": "LoadAudio", "widgets_values": ["a.mp3"]},
                          {"id": 21, "type": "LipSync", "mode": 0 if sound_on else 4, "inputs": [{"name": "audio", "link": 60}]},
                          {"id": 22, "type": "SaveVideo", "mode": 0 if sound_on else 4, "inputs": [{"name": "video", "link": 61}],
                           "widgets_values": ["video/q"]}]
        flow["links"] += [[60, 20, 0, 21, 0, "AUDIO"], [61, 21, 0, 22, 0, "VIDEO"]]
        self.server.pages.update({SAVED: ["all.json"], "/userdata/workflows%2Fall.json": flow, "/object_info": {
            **TYPES, "LoadAudio": {"input": {"required": {"audio": [["a.mp3"], {"audio_upload": True}]}}, "output": ["AUDIO"]}}})
        cc.forget()
        return cc.needs(self.base, "saved/all")

    def test_only_what_the_video_uses_counts(self):
        out = self.all_in_one()
        self.assertEqual([w["title"] for w in self.library()["workflows"]], ["all"])
        self.assertEqual((out["clips"], out["missing_nodes"], out["pictures"]), (False, [], 1))
        out = self.all_in_one(sound_on=True)
        self.assertEqual((out["clips"], out["missing_nodes"]), (True, ["LipSync"]))
        self.assertIn("sound", web_ui._comfy_workflow_info(self.base, cc.workflows(self.base)[0])["problem"])

    def several(self, switch=None):
        """One file with a panel that turns on one group at a time: from a
        picture (on), from words, and with a sound of one's own."""
        flow = json.loads(json.dumps(PAID))
        types = {**json.loads(json.dumps(TYPES)), "Words": {"input": {"required": {"prompt": ["STRING", {}]}}, "output": ["VIDEO"]},
                 "LipSync": {"input": {"optional": {"audio": ["AUDIO"]}}, "output": ["VIDEO"]},
                 "LoadAudio": {"input": {"required": {"audio": [["a.mp3"], {"audio_upload": True}]}}, "output": ["AUDIO"]},
                 "Any": {"input": {"optional": {"a": ["VIDEO"], "b": ["VIDEO"], "c": ["VIDEO"]}}, "output": ["VIDEO"]},
                 "Switch": {"input": {"required": {"switch": ["BOOLEAN", {}]}, "optional": {"on_false": ["*"], "on_true": ["*"]}}, "output": ["*"]}}
        flow["nodes"][1].update(pos=[10, 10], size=[50, 50], outputs=[{"name": "VIDEO", "type": "VIDEO"}])
        flow["nodes"][1]["inputs"][0]["type"] = "IMAGE"
        flow["nodes"][2]["inputs"][0]["link"] = 84
        flow["nodes"] += [
            {"id": 20, "type": "Words", "mode": 4, "pos": {"0": 110, "1": 10}, "size": [50, 50], "widgets_values": ["a bee"]},
            {"id": 21, "type": "LipSync", "mode": 4, "pos": [210, 10], "size": [50, 50], "inputs": [{"name": "audio", "type": "AUDIO", "link": 83}],
             "outputs": [{"name": "VIDEO", "type": "VIDEO"}]},
            {"id": 22, "type": "LoadAudio", "widgets_values": ["a.mp3"]},
            {"id": 23, "type": "Any", "inputs": [{"name": "a", "link": 80}, {"name": "b", "link": 81}, {"name": "c", "link": 82}]},
            {"id": 24, "type": "Fast Groups Bypasser (rgthree)", "properties": {"matchColors": "yellow", "matchTitle": "", "toggleRestriction": "always one"}}]
        flow["links"] += [[80, 2, 0, 23, 0, "VIDEO"], [81, 20, 0, 23, 1, "VIDEO"], [82, 21, 0, 23, 2, "VIDEO"],
                          [83, 22, 0, 21, 0, "AUDIO"], [84, 23, 0, 3, 0, "VIDEO"]]
        if switch is not None:
            types["Quiet"] = {"input": {"required": {}}, "output": ["AUDIO"]}
            flow["nodes"] += [{"id": 25, "type": "Quiet"}, {"id": 26, "type": "Switch", "title": "Own sound off", "widgets_values": [switch], "inputs": [
                {"name": "on_false", "link": 85}, {"name": "on_true", "link": 86}]}]
            flow["links"] = [x for x in flow["links"] if x[0] != 83] + [[83, 26, 0, 21, 0, "AUDIO"], [85, 22, 0, 26, 0, "AUDIO"], [86, 25, 0, 26, 1, "AUDIO"]]
        flow["groups"] = [{"title": t, "color": c, "bounding": [x, 0, 90, 90]} for t, c, x in (
            ("2 From words", "#b58b2a", 100), ("1 Picture", "#B58B2A", 0), ("3 Lipsync", "#b58b2a", 200), ("Models", "#3f789e", 0))]
        self.server.pages.update({SAVED: ["all.json"], "/userdata/workflows%2Fall.json": flow, "/object_info": types})
        cc.forget()
        return flow

    def test_each_option_in_a_file_is_listed(self):
        self.several()
        listed = cc.workflows(self.base)
        self.assertEqual([w["title"] for w in listed], ["all: 1 Picture", "all: 2 From words"])
        rows = [web_ui._comfy_workflow_info(self.base, w) for w in listed]
        self.assertIn("paid service", rows[0]["problem"])
        self.assertEqual((rows[1]["takes"], rows[1]["problem"]), ([], None))
        used = [{n["type"] for n in cc.used_nodes(cc.template(self.base, w["name"]), cc.node_types(self.base))} for w in listed]
        self.assertEqual(["Words" in u for u in used], [False, True])
        self.assertEqual(["LoadImage" in u for u in used], [True, False])

    def test_an_option_does_without_a_sound_where_it_has_a_switch(self):
        self.several(switch=False)
        listed = cc.workflows(self.base)
        self.assertEqual([w["title"] for w in listed][2:], ["all: 3 Lipsync"])
        out = cc.needs(self.base, listed[2]["name"])
        self.assertEqual(out["clips"], False)
        self.assertIn('"Own sound off" is set to True', out["notes"][0])
        self.several(switch=True)
        self.assertEqual(cc.needs(self.base, listed[2]["name"])["notes"], [])

    def test_an_option_that_is_gone_is_said(self):
        self.several()
        with self.assertRaisesRegex(cc.ComfyError, "no longer in this workflow"):
            cc.template(self.base, "saved/all#option=9 Other")

    def test_a_panel_that_allows_several_at_once_is_no_choice(self):
        flow = self.several()
        flow["nodes"][-1]["properties"]["toggleRestriction"] = "default"
        self.assertEqual(cc.options(flow), [])

    def test_missing_files_are_named_beside_a_missing_add_on(self):
        types = {k: v for k, v in TYPES.items() if k != "CLIPTextEncode"}
        flow = json.loads(json.dumps(FREE))
        for n in flow["definitions"]["subgraphs"][0]["nodes"]:
            n["properties"] = {"models": [{"name": "once.safetensors", "directory": "loras"}]} if n["type"] == "UNETLoader" else {
                "cnr_id": "Text-Pack"} if n["type"] == "CLIPTextEncode" else {}
        self.server.pages.update({"/object_info": types, "/userdata/workflows%2Fvideo_free.json": flow})
        out = cc.needs(self.base, "saved/video_free")
        self.assertEqual((out["missing_nodes"], [(m["name"], m["there"]) for m in out["models"]]),
                         (["CLIPTextEncode"], [("new.safetensors", False)]))
        info = web_ui._comfy_workflow_info(self.base, next(w for w in cc.workflows(self.base) if w["title"] == "video_free"))
        self.assertEqual(info["addons"], [{"name": "Text-Pack", "nodes": ["CLIPTextEncode"]}])

    def test_nodes_only_the_page_knows_are_followed_not_missing(self):
        flow = json.loads(json.dumps(PAID))
        flow["nodes"] += [
            {"id": 10, "type": "SetNode", "widgets_values": ["clip"], "inputs": [{"name": "VIDEO", "link": 50}]},
            {"id": 11, "type": "GetNode", "widgets_values": ["clip"], "outputs": [{"name": "VIDEO", "links": [51]}]},
            {"id": 12, "type": "Fast Groups Bypasser (rgthree)", "outputs": [{"name": "OPT", "links": None}]}]
        flow["links"] += [[50, 2, 0, 10, 0, "VIDEO"], [51, 11, 0, 3, 0, "VIDEO"]]
        next(n for n in flow["nodes"] if n["id"] == 3)["inputs"][0]["link"] = 51
        prompt, _ = cc.convert(flow, TYPES)
        self.assertEqual(prompt["3"]["inputs"]["video"], ["2", 0])
        self.assertEqual(set(prompt), {"1", "2", "3"})
        self.server.pages["/userdata/workflows%2Fapi_paid.json"] = flow
        self.assertEqual(cc.needs(self.base, "saved/api_paid")["missing_nodes"], [])

    def test_the_model_a_workflow_is_for(self):
        known = {"LTX-2", "LTX-2.3", "Wan2.2", "MiniMax H3", "Wan", "wan2.2 Animate", "wan2.2"}
        for files, title, model in (
                (["ltx-2-3-22b-dev_fp8.safetensors", "gemma_3_12B.safetensors"], "x", "LTX-2.3"),
                (["ltx-2-19b-dev.safetensors"], "x", "LTX-2"), (["sub\\wan2.2_t2v_14B.gguf"], "x", "Wan2.2"),
                (["minimax_h3_dit.safetensors"], "x", "MiniMax H3"), ([], "LTX2.3 T2V GGUF", "LTX-2.3"), (["a.safetensors"], "b", "Other")):
            self.assertEqual(cc.model_of(files, title, known), model)
        self.assertEqual(cc._model_tag(["Wan", "Wan2.2"]), "Wan2.2")

    def test_a_name_can_not_leave_its_place(self):
        for name in ("saved/../../x", "saved/..\\x", "saved/", "addon/a/b", "video_free", ""):
            with self.assertRaisesRegex(cc.ComfyError, "No such workflow"):
                cc.template(self.base, name)

    def test_models_without_empty_folders(self):
        self.assertEqual(self.library()["models"],
                         {"diffusion_models": ["old.safetensors"], "text_encoders": ["ltx\\t5.safetensors"]})

    def test_a_comfyui_that_keeps_no_workflows_still_shows_its_models(self):
        del self.server.pages[SAVED]
        out = self.library()
        self.assertEqual(out["workflows"], [])
        self.assertTrue(out["models"])
        self.assertEqual(len(out["problems"]), 1)

    def test_refresh_asks_again(self):
        self.library()
        self.server.pages["/system_stats"] = {**STATS, "system": {"comfyui_version": "0.50.0"}}
        self.assertEqual(self.library()["about"]["version"], "0.49.3")
        self.assertEqual(self.library(fresh="1")["about"]["version"], "0.50.0")

    def test_a_template_says_what_is_missing(self):
        out = web_ui.h_comfy_template({"name": ["saved/video_free"]}, None)
        self.assertEqual([(m["name"], m["there"]) for m in out["models"]],
                         [("new.safetensors", False), ("t5.safetensors", True)])
        self.assertEqual((out["missing_nodes"], out["ready"], out["paid"], out["problem"]), ([], False, False, None))

    def test_what_comfyui_gave_can_be_looked_at(self):
        out = web_ui.h_comfy_template({"name": ["saved/api_paid"], "raw": ["1"]}, None)
        self.assertEqual((out["template"], sorted(out["types"])), (PAID, ["LoadImage", "Magi2ImageToVideoApi", "SaveVideo"]))

    def test_only_https_links_are_handed_on(self):
        links = {m["name"]: m["url"] for m in cc.needs(self.base, "saved/video_free")["models"]}
        self.assertTrue(links["new.safetensors"].startswith("https://"))
        self.assertIsNone(links["t5.safetensors"])

    def test_a_missing_add_on_is_named(self):
        self.server.pages["/object_info"] = {k: v for k, v in TYPES.items() if k != "KSampler"}
        self.assertEqual(web_ui.h_comfy_template({"name": ["saved/video_free"]}, None)["missing_nodes"], ["KSampler"])

    def test_a_paid_template_is_known_by_its_node(self):
        out = cc.needs(self.base, "saved/api_paid")
        self.assertEqual((out["paid"], out["pictures"], out["ready"]), (True, 1, True))

    def test_only_a_template_name_is_asked_for(self):
        for name in ("", "../system_stats", "a/b", "x?y"):
            with self.assertRaises(cc.ComfyError):
                cc.template(self.base, name)

    def test_no_answer_is_said_in_words(self):
        with self.assertRaisesRegex(ValueError, "isn't answering"):
            cc.about("http://127.0.0.1:9")


class ToApiTest(unittest.TestCase):
    def test_a_subgraph_is_opened_up(self):
        api = cc.to_api(FREE, TYPES)
        self.assertEqual(sorted(api), ["5:1", "5:2", "5:3", "5:4", "6"])
        self.assertEqual(api["6"]["inputs"], {"filename_prefix": "video/x", "video": ["5:4", 0]})

    def test_values_from_outside_the_subgraph_win(self):
        api = cc.to_api(FREE, TYPES)
        self.assertEqual(api["5:3"]["inputs"], {"text": "a cat", "clip": ["5:2", 0]})
        self.assertEqual(api["5:4"]["inputs"]["seed"], 42)

    def test_what_follows_a_seed_is_no_input(self):
        self.assertEqual(cc.to_api(FREE, TYPES)["5:4"]["inputs"]["steps"], 30)
        self.assertEqual(cc.to_api(PAID, TYPES)["2"]["inputs"]["seed"], 5)

    def test_a_bypassed_node_hands_its_input_on(self):
        self.assertEqual(cc.to_api(FREE, TYPES)["5:4"]["inputs"]["model"], ["5:1", 0])

    def test_names_come_from_the_node_type_when_the_file_has_none(self):
        self.assertEqual(cc.to_api(PAID, TYPES)["2"]["inputs"],
                         {"prompt": "a dog", "duration": 24, "seed": 5, "first_frame": ["1", 0]})

    def test_a_gap_is_refused_and_named(self):
        broken = json.loads(json.dumps(PAID))
        broken["nodes"][1]["inputs"] = []
        with self.assertRaisesRegex(cc.ComfyError, "first_frame"):
            cc.to_api(broken, TYPES)

    # One node of each newer kind, by itself with a SaveVideo after it.
    def one(self, spec, node, **info):
        types = {**TYPES, "X": {"input": {"required": spec}, "output": ["VIDEO"], **info}}
        workflow = {"nodes": [{"id": 1, "type": "X", **node}, {"id": 2, "type": "SaveVideo", "widgets_values": ["v"],
                                                              "inputs": [{"name": "video", "link": 1}]}],
                    "links": [[1, 1, 0, 2, 0, "VIDEO"]]}
        return cc.to_api(workflow, types)["1"]["inputs"]

    def test_a_file_that_lists_only_some_inputs(self):
        self.assertEqual(self.one({"name": [["a", "b"]], "kind": [["x", "y"]], "strength": ["FLOAT", {}]},
                                  {"inputs": [{"name": "name", "widget": {"name": "name"}}], "widgets_values": ["b", "y", 0.5]}),
                         {"name": "b", "kind": "y", "strength": 0.5})

    def test_what_was_never_saved_gets_the_default(self):
        self.assertEqual(self.one({"a": ["INT", {"default": 4}], "b": [["x", "y"]], "c": ["BOOLEAN", {}]},
                                  {"widgets_values": [9]}), {"a": 9, "b": "x", "c": False})

    CHOICE = {"model": ["COMFY_DYNAMICCOMBO_V3", {"options": [
        {"key": "Lite", "inputs": {"required": {"prompt": ["STRING", {}]}}},
        {"key": "Pro", "inputs": {"required": {"prompt": ["STRING", {}], "duration": ["INT", {}]}}}]}],
        "seed": ["INT", {}]}

    def test_a_choice_brings_its_own_inputs(self):
        self.assertEqual(self.one(self.CHOICE, {"widgets_values": ["Pro", "a cat", 24, 7, "randomize"]}),
                         {"model": "Pro", "model.prompt": "a cat", "model.duration": 24, "seed": 7})

    def test_a_choice_that_is_gone_is_refused(self):
        with self.assertRaisesRegex(cc.ComfyError, "Old"):
            self.one(self.CHOICE, {"widgets_values": ["Old", 7]})

    def test_a_group_that_grows_needs_only_its_minimum(self):
        grow = {"images": ["COMFY_AUTOGROW_V3", {"template": {"min": 1}}]}
        shown = {"values": ["COMFY_AUTOGROW_V3", {"template": {"min": 2, "input": {"required": {}, "optional": {"v": ["INT", {}]}}}}]}
        self.assertEqual(self.one(shown, {}), {})  # two are shown, none is needed
        with self.assertRaisesRegex(cc.ComfyError, "images"):
            self.one(grow, {})
        grow["images"][1]["template"]["min"] = 0
        self.assertEqual(self.one(grow, {}), {})

    def test_a_value_in_the_wrong_place_is_refused(self):
        with self.assertRaisesRegex(cc.ComfyError, "steps"):
            self.one({"steps": ["INT", {}]}, {"widgets_values": ["euler"]})

    def test_a_colour_is_set_on_the_node(self):
        self.assertEqual(self.one({"color": ["COLOR", {}]}, {"widgets_values": ["#fff"]}), {"color": "#fff"})

    def test_a_seed_in_a_choice_has_its_control_twice(self):
        choice = {"model": ["COMFY_DYNAMICCOMBO_V3", {"options": [{"key": "Pro", "inputs": {
            "required": {"seed": ["INT", {}]}, "optional": {"audio": [["native", "off"], {}]}}}]}]}
        self.assertEqual(self.one(choice, {"widgets_values": ["Pro", 42, "fixed", "randomize", "off"]}),
                         {"model": "Pro", "model.seed": 42, "model.audio": "off"})

    def test_a_list_is_not_taken_for_a_link(self):
        self.assertEqual(self.one({"seed": ["INT", {}], "boxes": ["BOXES", {}]}, {"widgets_values": [1, ["1", 0]]})["boxes"][0], "1")
        self.assertEqual(self.one({"seed": ["INT", {}], "boxes": ["BOXES", {}]}, {"widgets_values": [1, [{"x": 1}]]}),
                         {"seed": 1, "boxes": {"__value__": [{"x": 1}]}})

    def test_a_bypassed_node_that_takes_two_types(self):
        both = json.loads(json.dumps(FREE))
        both["definitions"]["subgraphs"][0]["nodes"][4]["inputs"][0]["type"] = "MODEL,CLIP"
        self.assertEqual(cc.to_api(both, TYPES)["5:4"]["inputs"]["model"], ["5:1", 0])

    def test_a_value_shared_in_a_subgraph(self):
        types = {**TYPES, "PreviewAny": {"output_node": True, "input": {"required": {"source": ["*", {}]}}}}
        shared = json.loads(json.dumps(FREE))
        shared["nodes"][1]["widgets_values"] = []
        inside = shared["definitions"]["subgraphs"][0]
        inside["inputs"][0]["linkIds"].append(30)
        inside["nodes"].append({"id": 9, "type": "PreviewAny", "inputs": [{"name": "source", "link": 30}]})
        inside["links"].append({"id": 30, "origin_id": -10, "origin_slot": 0, "target_id": 9, "target_slot": 0})
        self.assertEqual(cc.to_api(shared, types)["5:9"]["inputs"], {"source": "inside text"})
        shared["nodes"][1]["inputs"].pop(0)      # not even named outside
        self.assertEqual(cc.to_api(shared, types)["5:9"]["inputs"], {"source": "inside text"})

    def test_what_no_output_needs_is_not_run(self):
        loose = {**PAID, "nodes": PAID["nodes"] + [{"id": 9, "type": "KSampler", "widgets_values": []}]}
        self.assertNotIn("9", cc.to_api(loose, TYPES))

    def test_an_unfinished_output_is_left_out_and_named(self):
        more = {**PAID, "nodes": PAID["nodes"] + [{"id": 9, "type": "SaveVideo", "title": "Second", "widgets_values": ["b"]}]}
        prompt, left_out = cc.convert(more, TYPES)
        self.assertEqual((sorted(prompt), left_out), (["1", "2", "3"], ["Second"]))

    def test_a_viewer_is_left_out(self):
        types = {**TYPES, "Compare": {"output_node": True, "input": {"required": {"view": ["IMAGECOMPARE", {}]}}}}
        more = {**PAID, "nodes": PAID["nodes"] + [{"id": 9, "type": "Compare", "widgets_values": []}]}
        self.assertNotIn("9", cc.to_api(more, types))

    def test_a_file_in_a_folder_of_its_own_is_found(self):
        self.assertEqual(self.one({"f": [["ltx\\a.safetensors"]]}, {"widgets_values": ["a.safetensors"]}),
                         {"f": "ltx\\a.safetensors"})

    def test_a_file_no_template_named_is_still_missed(self):
        types = {"L": {"input": {"required": {"f": [["b.pth"], {}], "pic": [[], {"image_upload": True}]}}}}
        self.assertEqual(cc.absent_files({"1": {"class_type": "L", "inputs": {"f": "a.pth", "pic": "me.png"}}}, types), ["a.pth"])

    def test_values_named_by_the_subgraph_itself(self):
        newer = json.loads(json.dumps(FREE))
        node = newer["nodes"][1]
        node["inputs"][0].pop("link")
        node["properties"] = {"proxyWidgets": [["4", "steps"], ["-1", "text"]]}
        node["widgets_values"] = [12, "a fox"]
        self.assertEqual(cc.to_api(newer, TYPES)["5:3"]["inputs"]["text"], "a fox")

    def test_a_muted_node_is_left_out(self):
        muted = json.loads(json.dumps(PAID))
        muted["nodes"].append({"id": 9, "type": "SaveVideo", "mode": 2, "inputs": []})
        self.assertNotIn("9", cc.to_api(muted, TYPES))

    def test_loras_added_on_the_page_are_sent(self):
        types = {**TYPES, "Rows": {"input": {"optional": {"model": ["MODEL"]}}, "output": ["MODEL"]},
                 "LoraLoader": {"input": {"required": {"lora_name": [["sub\\here.safetensors"], {}]}}, "output": ["MODEL"]}}
        rows = [{"on": True, "lora": "here.safetensors", "strength": 0.4}, {"on": True, "lora": "gone.safetensors", "strength": 1},
                {"on": False, "lora": "off.safetensors", "strength": 1}]
        flow = json.loads(json.dumps(FREE))
        lora = next(n for n in flow["definitions"]["subgraphs"][0]["nodes"] if n["id"] == 8)
        lora.update(type="Rows", mode=0, widgets_values=[{}, {"type": "Header"}, *rows, {}, ""])
        api = cc.to_api(flow, types)
        self.assertEqual([api["5:8"]["inputs"].get(f"lora_{i}") for i in (1, 2, 3)], rows)
        self.assertEqual([f for f in cc.absent_files(api, types) if f not in ("new.safetensors",)], ["gone.safetensors"])

    def test_the_other_side_of_a_switch_is_not_used(self):
        types = {**TYPES, "Switch": {"input": {"required": {"switch": ["BOOLEAN", {}]}, "optional": {"on_false": ["*"], "on_true": ["*"]}},
                                     "output": ["*"]}}
        for side in (True, False):
            flow = json.loads(json.dumps(PAID))
            flow["nodes"] += [{"id": 8, "type": "LipSync", "widgets_values": ["a.mp3"], "outputs": [{"name": "*", "links": [70]}]},
                              {"id": 9, "type": "Switch", "widgets_values": [side],
                               "inputs": [{"name": "on_false", "link": 70}, {"name": "on_true", "link": 71}]}]
            flow["links"] += [[70, 8, 0, 9, 0, "*"], [71, 2, 0, 9, 1, "*"], [72, 9, 0, 3, 0, "VIDEO"]]
            next(n for n in flow["nodes"] if n["id"] == 3)["inputs"][0]["link"] = 72
            used = {n["type"] for n in cc.used_nodes(flow, types)}
            self.assertEqual("LipSync" in used, not side)
            self.assertNotIn("Switch", used)
            if side:
                self.assertEqual(set(cc.to_api(flow, types)), {"1", "2", "3"})


if __name__ == "__main__":
    unittest.main()
