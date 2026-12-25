"""Keeping the video list (index.json) in step with the videos on disk.

Run from the repo root:  python -m unittest discover -s tests

The case behind it: #141 was re-specced with a new idea after its old
idea had already been rendered, so two videos carried #141, the old one
with no line in the list, and only the new one could ever be uploaded.
Renumber moves the old one, with its own script, onto a row with no video
(replacing that row's script) or onto a new row at the end of the plan,
without opening a gap or touching anything on YouTube.
Check/sync, Rename, Delete and the render guard keep it from happening
again.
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

PROJECT = "RenumberTest"
OLD = "Dream #141 The Pangolin's Armor Polish"
NEW_OWNER = "The Blue-Footed Booby's First Date"
SIDECAR = (
    "POSITIVE PROMPT:\n\n[Scene Setup]: A pangolin on a forest floor.\n\n"
    "[Timeline & Audio Sync]:\n00:00-00:24:\n- Video: It rolls.\n- Audio: \"Heavy armor.\"\n\n"
    "NEGATIVE PROMPT:\n\nblurry,text\n\n"
    "DESCRIPTION:\n\nA pangolin shows off its armor.\n\n"
    "TAGS:\n\npangolin,comedy\n")


def tearDownModule():
    shutil.rmtree(_ROOT, ignore_errors=True)


class ProjectFixture(unittest.TestCase):
    """#141 has an old video (Pangolin, Active) and its own (Booby,
    Reviewed); #145 has a line in the video list but no video; #146 has a
    script and no line."""

    def setUp(self):
        shutil.rmtree(_ROOT, ignore_errors=True)
        (_ROOT / "config").mkdir(parents=True)
        self.project = _ROOT / "projects" / PROJECT
        self.data = self.project / "_data"
        self.data.mkdir(parents=True)
        (self.project / "Reviewed").mkdir()
        (_ROOT / "config" / "config.json").write_text(json.dumps({
            "projects_root": str(_ROOT / "projects"),
            "ollama_url": "http://127.0.0.1:9", "comfyui_url": "http://127.0.0.1:9",
            "creative_model": "none", "vision_model": "none"}), encoding="utf-8")
        self.write_spec(141, NEW_OWNER)
        self.write_spec(145, "The Guinea Fowl's HOA Newsletter")
        self.write_spec(146, "The Horse's Weather Complaint")
        self.folder(OLD)
        self.folder(f"Dream #141 {NEW_OWNER}", "reviewed")
        self.write_index([
            {"number": 141, "title": NEW_OWNER, "folder": f"Dream #141 {NEW_OWNER}", "published": False},
            {"number": 145, "title": "The Guinea Fowl's HOA Newsletter",
             "folder": "Dream #145 The Guinea Fowl's HOA Newsletter", "published": False},
        ])
        (self.data / "rework_history.json").write_text(json.dumps([
            {"number": 141, "title": "The Pangolin's Armor Polish", "premise": "A pangolin rolls into a ball.",
             "event": "origin"},
            {"number": 141, "title": NEW_OWNER, "premise": "A booby dances.", "event": "origin"},
        ]), encoding="utf-8")
        (self.data / "concepts.md").write_text(
            "Tale #141: The Blue-Footed Booby's First Date — A booby dances.\n"
            "Tale #145: The Guinea Fowl's HOA Newsletter — A guinea fowl reads rules.\n", encoding="utf-8")
        ds.resolve_project_globals(PROJECT)

    def write_spec(self, number, title):
        (self.data / f"spec_{number:03d}.json").write_text(json.dumps({
            "number": number, "title": title, "premise": f"{title} premise.",
            "positive_prompt": "p", "negative_prompt": "n", "description": "d", "tags": "t",
            "workflow": "fp8_t2v"}), encoding="utf-8")

    def write_index(self, entries):
        (self.data / "index.json").write_text(json.dumps(entries), encoding="utf-8")

    def folder(self, name, location="active"):
        path = (self.project / "Reviewed" if location == "reviewed" else self.project) / name
        path.mkdir()
        (path / f"{name}.mp4").write_bytes(b"video")
        (path / f"{name}.txt").write_text(SIDECAR, encoding="utf-8")
        return path

    def spec(self, number):
        return json.loads((self.data / f"spec_{number:03d}.json").read_text(encoding="utf-8"))

    def renumber(self, number, folder=OLD, location="active"):
        return web_ui.h_renumber_video({}, {"project": PROJECT, "folder": folder,
                                            "location": location, "number": number})


class RenumberVideoTest(ProjectFixture):
    def test_list_says_whose_number_it_is(self):
        videos = {v["folder"]: v for v in ds.list_media_folders(PROJECT)}
        self.assertEqual(videos[OLD]["number_owner"], NEW_OWNER)
        self.assertIsNone(videos[f"Dream #141 {NEW_OWNER}"]["number_owner"])

    def test_moves_the_video_and_its_own_script_onto_the_free_number(self):
        result = self.renumber(145)
        new = "Dream #145 The Pangolin's Armor Polish"
        self.assertEqual(result["folder"], new)
        self.assertEqual(result["replaced_title"], "The Guinea Fowl's HOA Newsletter")
        self.assertEqual(result["next_free"], 146)
        self.assertFalse((self.project / OLD).exists())
        self.assertEqual(sorted(p.name for p in (self.project / new).iterdir()), [f"{new}.mp4", f"{new}.txt"])

        spec = self.spec(145)
        self.assertEqual(spec["title"], "The Pangolin's Armor Polish")
        self.assertEqual(spec["premise"], "A pangolin rolls into a ball.")
        self.assertTrue(spec["positive_prompt"].startswith("[Scene Setup]: A pangolin"))
        self.assertEqual((spec["negative_prompt"], spec["description"], spec["tags"]),
                         ("blurry,text", "A pangolin shows off its armor.", "pangolin,comedy"))
        self.assertEqual(spec["workflow"], "fp8_t2v")
        self.assertEqual(self.spec(141)["title"], NEW_OWNER)

        kept = list((self.data / "replaced").glob("spec_145_*.json"))
        self.assertEqual(len(kept), 1)
        self.assertEqual(json.loads(kept[0].read_text(encoding="utf-8"))["title"], "The Guinea Fowl's HOA Newsletter")

        index = {e["number"]: e for e in json.loads((self.data / "index.json").read_text(encoding="utf-8"))}
        self.assertEqual(index[145]["folder"], new)
        self.assertFalse(index[145]["published"])
        self.assertEqual(index[141]["folder"], f"Dream #141 {NEW_OWNER}")
        concepts = (self.data / "concepts.md").read_text(encoding="utf-8")
        self.assertIn("Tale #145: The Pangolin's Armor Polish — A pangolin rolls into a ball.", concepts)
        self.assertIn("Tale #141: The Blue-Footed Booby's First Date", concepts)

        moved = {v["folder"]: v for v in ds.list_media_folders(PROJECT)}[new]
        self.assertEqual(moved["number"], 145)
        self.assertIsNone(moved["number_owner"])
        # Upload looks for the folder upload_dream._expected_folder_name
        # builds from the spec's title (that module needs Google's client
        # libraries to import, so the same rule is checked here).
        import generate_dream
        self.assertEqual(generate_dream.sanitize_filename(f"Dream #145 {spec['title']}"), new)

    def test_folder_name_rule_matches_the_renders_own(self):
        import generate_dream
        for title in ("The Pangolin's Armor Polish", 'What? A "Cat": 1/2', "Dots...", "  ?  "):
            with self.subTest(title=title):
                self.assertEqual(ds.render_folder_name("Tale", 9, title),
                                 generate_dream.sanitize_filename(f"Tale #9 {title}"))

    def test_keyframe_prompts_and_pictures_come_along(self):
        folder = self.project / OLD
        (folder / f"{OLD}.txt").write_text(SIDECAR.replace(
            "DESCRIPTION:", "KEYFRAME IMAGE PROMPTS (first/middle/last stills):\n\n"
            "First: a ball\n\nMiddle: a roll\n\nLast: a bow\n\nDESCRIPTION:"), encoding="utf-8")
        for stem in "123":
            (folder / f"{stem}.png").write_bytes(b"image")
        self.renumber(145)
        spec = self.spec(145)
        self.assertEqual(spec["workflow"], "fml2v")
        self.assertEqual(spec["fml2v_keyframe_prompts"], {"first": "a ball", "middle": "a roll", "last": "a bow"})
        self.assertEqual(spec["description"], "A pangolin shows off its armor.")
        self.assertTrue((self.project / "Dream #145 The Pangolin's Armor Polish" / "2.png").exists())

    def assertRefused(self, number, words, **kwargs):
        before = sorted(p.name for p in self.data.iterdir())
        with self.assertRaises(SystemExit) as caught:
            self.renumber(number, **kwargs)
        self.assertIn(words, str(caught.exception))
        self.assertEqual(sorted(p.name for p in self.data.iterdir()), before)
        self.assertEqual(self.spec(145)["title"], "The Guinea Fowl's HOA Newsletter")

    def test_offers_rows_without_a_video_and_the_end(self):
        self.write_index([{"number": 146, "title": "x", "folder": "y", "published": True}])
        pos = web_ui.h_renumber_positions({"project": [PROJECT], "folder": [OLD], "location": ["active"]}, None)
        self.assertEqual(pos["end"], 147)
        self.assertEqual(pos["rows"], [
            {"number": 145, "title": "The Guinea Fowl's HOA Newsletter", "blocked": None},
            {"number": 146, "title": "The Horse's Weather Complaint", "blocked": "already on YouTube"}])
        self.assertEqual(pos["suggested"], 145)
        self.folder("Dream #145 The Guinea Fowl's HOA Newsletter")
        pos = ds.renumber_positions(OLD, "active")
        self.assertEqual([r["number"] for r in pos["rows"]], [146])
        self.assertEqual(pos["suggested"], 147)

    def test_adding_at_the_end_replaces_no_script(self):
        result = self.renumber(147)
        self.assertTrue(result["added_at_end"])
        self.assertIsNone(result["replaced_spec"])
        self.assertEqual(self.spec(147)["title"], "The Pangolin's Armor Polish")
        self.assertEqual(self.spec(145)["title"], "The Guinea Fowl's HOA Newsletter")
        self.assertEqual(self.spec(146)["title"], "The Horse's Weather Complaint")
        self.assertEqual(list((self.data / "replaced").glob("spec_*")), [])
        concepts = (self.data / "concepts.md").read_text(encoding="utf-8")
        self.assertIn("Tale #145: The Guinea Fowl's HOA Newsletter", concepts)
        self.assertTrue(concepts.rstrip().endswith("Tale #147: The Pangolin's Armor Polish — A pangolin rolls into a ball."))
        self.assertTrue((self.project / "Dream #147 The Pangolin's Armor Polish").is_dir())
        self.assertEqual(ds.plan_end_number(), 148)

    def test_replacing_a_row_keeps_its_concept_line(self):
        self.renumber(145)
        kept = list((self.data / "replaced").glob("concepts_*.md"))
        self.assertEqual(len(kept), 1)
        self.assertIn("Tale #145: The Guinea Fowl's HOA Newsletter", kept[0].read_text(encoding="utf-8"))

    def test_refuses_a_number_past_the_end(self):
        self.assertRefused(148, "past the end of the plan")

    def test_refuses_a_number_that_has_a_video(self):
        self.folder("Dream #145 The Guinea Fowl's HOA Newsletter", "reviewed")
        self.assertRefused(145, "already has a video")
        self.assertTrue((self.project / OLD).exists())

    def test_refuses_a_number_already_on_youtube(self):
        self.write_index([{"number": 145, "title": "x", "folder": "y", "published": True}])
        self.assertRefused(145, "already on YouTube")

    def test_refuses_a_video_that_still_owns_its_number(self):
        self.assertRefused(146, "would leave a gap", folder=f"Dream #141 {NEW_OWNER}", location="reviewed")

    def test_refuses_its_own_number_and_nonsense(self):
        self.assertRefused(141, "not a different")
        self.assertRefused("abc", "whole number")

    def test_refuses_without_a_readable_script(self):
        (self.project / OLD / f"{OLD}.txt").unlink()
        self.assertRefused(145, "can't be rebuilt")
        self.assertTrue((self.project / OLD / f"{OLD}.mp4").exists())


class VideoListTest(ProjectFixture):
    """The controls that keep the video list (index.json) in step with
    the videos on disk."""

    def index(self):
        return {e["number"]: e for e in json.loads((self.data / "index.json").read_text(encoding="utf-8"))}

    def test_check_names_every_kind_of_drift(self):
        self.folder("Dream #146 The Horse's Weather Complaint", "reviewed")
        self.folder("Dream #146 The Horse's Weather Complaint")
        r = ds.check_video_list()
        self.assertEqual([x["number"] for x in r["listed_no_video"]], [145])
        self.assertEqual([x["number"] for x in r["video_no_line"]], [146])
        self.assertEqual([(x["folder"], x["owner"]) for x in r["number_taken"]], [(OLD, NEW_OWNER)])
        self.assertEqual([x["number"] for x in r["same_name_twice"]], [146])
        self.assertEqual(r["fixable"], 2)

    def test_sync_fixes_lines_but_never_an_uploaded_one(self):
        self.folder("Dream #146 The Horse's Weather Complaint")
        index = list(self.index().values()) + [{"number": 150, "title": "Gone", "folder": "x", "published": True}]
        self.write_index(index)
        result = ds.sync_video_list()
        self.assertEqual(result["changed"], 2)
        lines = self.index()
        self.assertNotIn(145, lines)
        self.assertEqual(lines[146]["folder"], "Dream #146 The Horse's Weather Complaint")
        self.assertEqual(lines[146]["title"], "The Horse's Weather Complaint")
        self.assertTrue(lines[150]["published"])
        self.assertEqual(result["report"]["fixable"], 0)
        self.assertEqual([x["number"] for x in result["report"]["uploaded_no_video"]], [150])
        self.assertEqual(len(list((self.data / "replaced").glob("index_*.json"))), 1)

    def test_delete_removes_its_line_unless_uploaded(self):
        ds.delete_media_folder(f"Dream #141 {NEW_OWNER}", "reviewed")
        self.assertNotIn(141, self.index())
        self.folder("Dream #146 The Horse's Weather Complaint")
        self.write_index([{"number": 146, "title": "x", "folder": "Dream #146 The Horse's Weather Complaint",
                           "published": True}])
        ds.delete_media_folder("Dream #146 The Horse's Weather Complaint", "active")
        self.assertTrue(self.index()[146]["published"])

    def test_render_stops_while_another_video_holds_the_number(self):
        spec = self.spec(141)
        reasons = " ".join(ds.render_blockers(141, spec))
        self.assertIn(f"{OLD!r} in Active", reasons)
        self.assertIn("Renumber", reasons)
        self.assertIn("Move it back to Active", reasons)
        with self.assertRaises(ds.RenderFailed) as failed:
            ds.run_render(141, "rework")
        self.assertIn("Renumber", str(failed.exception))
        self.assertEqual(ds.render_blockers(146, self.spec(146)), [])
        self.folder("Dream #146 The Horse's Weather Complaint")
        self.assertEqual(ds.render_blockers(146, self.spec(146)), [])

    def test_rename_follows_a_corrected_title(self):
        self.folder("Dream #146 The Horse's Weather Complaint")
        self.write_index([{"number": 146, "title": "The Horse's Weather Complaint",
                           "folder": "Dream #146 The Horse's Weather Complaint", "published": False}])
        spec = self.spec(146)
        spec["title"] = "The Horse's Weather Report"
        (self.data / "spec_146.json").write_text(json.dumps(spec), encoding="utf-8")
        moved = {v["folder"]: v for v in ds.list_media_folders(PROJECT)}["Dream #146 The Horse's Weather Complaint"]
        self.assertEqual(moved["number_owner"], "The Horse's Weather Report")
        r = web_ui.h_retitle_video({}, {"project": PROJECT, "folder": "Dream #146 The Horse's Weather Complaint",
                                        "location": "active"})
        new = "Dream #146 The Horse's Weather Report"
        self.assertEqual(r["folder"], new)
        self.assertTrue((self.project / new / f"{new}.mp4").exists())
        self.assertEqual(self.index()[146]["folder"], new)
        self.assertEqual(ds.render_blockers(146, self.spec(146)), [])
        with self.assertRaises(SystemExit):
            ds.retitle_media_folder(new, "active")

    def test_rename_never_merges_two_videos(self):
        with self.assertRaises(SystemExit) as caught:
            ds.retitle_media_folder(OLD, "active")
        self.assertIn("already exists", str(caught.exception))
        self.assertTrue((self.project / OLD).exists())

    def test_a_title_change_says_the_video_is_left_behind(self):
        import contextlib
        import io
        spec = dict(self.spec(141), title="The Booby's Second Date")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            ds.do_write_spec(141, json.dumps(spec), allow_custom_beats=True)
        self.assertIn("renamed, renumbered or deleted", out.getvalue())


class SidecarTest(unittest.TestCase):
    def test_a_header_word_inside_a_prompt_does_not_cut_it(self):
        text = SIDECAR.replace("It rolls.", "It rolls. TAGS: none here.")
        self.assertIn("TAGS: none here.", ds.parse_render_sidecar(text)["positive_prompt"])
        self.assertEqual(ds.parse_render_sidecar(text)["tags"], "pangolin,comedy")


if __name__ == "__main__":
    unittest.main()
