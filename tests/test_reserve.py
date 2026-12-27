"""Keeping the current video when a re-render replaces it, and restoring it.

Run from the repo root:  python -m unittest discover -s tests

The case behind it: #144 took 37 takes, an earlier one was wanted back
more than once, and a re-render overwrites the video, so the only way
back was to put the old script in again by hand and render once more.
"""
import json
import os
import shutil
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _test_root import ROOT as _ROOT  # noqa: E402  (before dream_step, see there)

import dream_step as ds  # noqa: E402
import web_ui  # noqa: E402

PROJECT = "ReserveTest"
TITLE = "The Honey Badger's Anger Management"
FOLDER = f"Dream #144 {TITLE}"


def tearDownModule():
    shutil.rmtree(_ROOT, ignore_errors=True)


class FakeRender:
    """Stands in for the render_dream.py process: on success it does to
    the folder and the video list what generate_dream does."""
    fails = False
    dies_halfway = False
    take = 0
    made = {}       # what the video list says it was made with

    def __init__(self, cmd, **_kwargs):
        cls = type(self)
        self.returncode = 1 if cls.fails or cls.dies_halfway else 0
        self.stdout = ["rendering\n", json.dumps(
            {"ok": not self.returncode, "error": "both tries failed: out of memory" if self.returncode else None}) + "\n"]
        if cls.fails:
            return
        cls.take += 1
        spec = json.loads(Path(cmd[cmd.index("--spec") + 1]).read_text(encoding="utf-8"))
        name = ds.render_folder_name("Dream", spec["number"], spec["title"])
        folder = ds.DREAMS_ROOT / name
        folder.mkdir(exist_ok=True)
        (folder / f"{name}.mp4").write_bytes(f"video {cls.take}".encode())
        os.utime(folder / f"{name}.mp4", (1_800_000_000 + cls.take * 3600,) * 2)
        if cls.dies_halfway:
            return
        (folder / f"{name}.txt").write_text(
            f"POSITIVE PROMPT:\n\n{spec['positive_prompt']}\n\nNEGATIVE PROMPT:\n\n{spec['negative_prompt']}\n\n"
            f"DESCRIPTION:\n\n{spec['description']}\n\nTAGS:\n\n{spec['tags']}\n", encoding="utf-8")
        index = [e for e in ds._index_lines() if e["number"] != spec["number"]]
        ds._write_index(index + [{"number": spec["number"], "title": spec["title"], "folder": name,
                                  "published": False, "premise": spec["premise"], "workflow": spec["workflow"],
                                  "seeds": [cls.take, cls.take * 10], **cls.made, "created_at": f"2026-12-19T{cls.take:02d}:00:00"}])

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False


class ReserveTest(unittest.TestCase):
    def setUp(self):
        shutil.rmtree(_ROOT, ignore_errors=True)
        (_ROOT / "config").mkdir(parents=True)
        self.project = _ROOT / "projects" / PROJECT
        self.data = self.project / "_data"
        self.data.mkdir(parents=True)
        self.config(reserve_limit=2)
        ds.resolve_project_globals(PROJECT)
        self.folder = self.project / FOLDER
        self.folder.mkdir()
        for n in "123":
            (self.folder / f"{n}.png").write_bytes(f"picture {n} a".encode())
        self.save(script="script 1", weights=[0.9, 0.4, 1.0])
        FakeRender.fails, FakeRender.dies_halfway, FakeRender.take = False, False, 0
        self.real_popen, ds.subprocess.Popen = ds.subprocess.Popen, FakeRender
        self.addCleanup(setattr, ds.subprocess, "Popen", self.real_popen)

    def config(self, **more):
        (_ROOT / "config" / "config.json").write_text(json.dumps(dict({
            "projects_root": str(_ROOT / "projects"),
            "ollama_url": "http://127.0.0.1:9", "comfyui_url": "http://127.0.0.1:9",
            "creative_model": "none", "vision_model": "none"}, **more)), encoding="utf-8")

    def save(self, script, weights, title=TITLE, description="d"):
        (self.data / "spec_144.json").write_text(json.dumps({
            "number": 144, "title": title, "premise": "p", "positive_prompt": script, "negative_prompt": "n",
            "description": description, "tags": "t", "workflow": "fml2v", "fml2v_guide_strengths": dict(zip(("first", "middle", "last"), weights)),
            "fml2v_keyframe_prompts": {"first": "f", "middle": "m", "last": "l"},
            "fml2v_first_image": f"{FOLDER}/1.png", "fml2v_middle_image": f"{FOLDER}/2.png",
            "fml2v_last_image": f"{FOLDER}/3.png"}), encoding="utf-8")

    def spec(self):
        return json.loads((self.data / "spec_144.json").read_text(encoding="utf-8"))

    def render(self, keep=True):
        try:
            return ds.do_rework([144], keep_reserve=keep)
        except ds.RenderFailed as e:
            self.assertIn("out of memory", str(e))
            return False

    def video(self, folder=None):
        folder = folder or self.folder
        return (folder / f"{folder.name}.mp4").read_bytes().decode()

    def kept(self, folder=None):
        return [(t / "video.mp4").read_bytes().decode() for t in ds._reserve_takes(folder or self.folder)]

    def test_restore_brings_back_everything_the_video_was_made_from(self):
        self.render()
        # The next take: script, weight and middle picture all change.
        self.save(script="script 2", weights=[0.5, 0.5, 0.5], description="better description")
        ds.replace_slot_image(144, "middle", b"picture 2 b", ".jpg")
        self.render()
        self.assertEqual((self.video(), self.kept()), ("video 2", ["video 1"]))

        take = ds.list_reserve(self.folder)[0]
        self.assertTrue(take["has_pictures"])
        self.assertEqual(take["seeds"], [1, 10])
        result = ds.restore_reserve(FOLDER, "active", take["id"])
        self.assertEqual(result["seeds"], [1, 10])
        self.assertEqual((self.video(), self.kept()), ("video 1", ["video 2"]))
        spec = self.spec()
        self.assertEqual(spec["positive_prompt"], "script 1")
        self.assertEqual(spec["fml2v_guide_strengths"], {"first": 0.9, "middle": 0.4, "last": 1.0})
        self.assertEqual(spec["description"], "better description", "text corrected since must stay")
        self.assertEqual(spec["fml2v_middle_image"], f"{FOLDER}/2.png")
        self.assertEqual((self.folder / "2.png").read_bytes(), b"picture 2 a")
        self.assertFalse((self.folder / "2.jpg").exists(), "one picture per slot")
        self.assertEqual(ds.current_video_seeds(144, spec), [1, 10])
        self.assertIn("script 1", (self.folder / f"{FOLDER}.txt").read_text(encoding="utf-8"))

        # And back again: a restore can be undone.
        ds.restore_reserve(FOLDER, "active", ds.list_reserve(self.folder)[0]["id"])
        self.assertEqual((self.video(), self.kept()), ("video 2", ["video 1"]))
        self.assertEqual(self.spec()["positive_prompt"], "script 2")
        self.assertEqual((self.folder / "2.jpg").read_bytes(), b"picture 2 b")
        self.assertEqual(self.spec()["fml2v_middle_image"], f"{FOLDER}/2.jpg")

    def test_each_video_says_what_it_was_made_with(self):
        """Two renders of #147 by different workflows looked the same in the list."""
        self.addCleanup(setattr, FakeRender, "made", {})
        FakeRender.made = {"workflow_id": "a.json", "workflow_title": "A", "models": ["model-a"], "workflow_settings": {"Steps": 9}}
        self.render()
        FakeRender.made = {"workflow_id": "b.json", "workflow_title": "B", "models": ["b-high", "b-low"]}
        self.render()
        FakeRender.made = {}        # a video from before the tool wrote this down
        self.render()
        now = next(v for v in ds.list_media_folders(PROJECT) if v["folder"] == FOLDER)
        self.assertEqual(now["made_by"], {"workflow": None, "models": []})
        self.assertEqual([t["made_by"] for t in now["reserve"]],
                         [{"workflow": "B", "models": ["b-high", "b-low"]}, {"workflow": "A", "models": ["model-a"]}])
        # It comes back with its video, and leaves with it.
        ds.restore_reserve(FOLDER, "active", now["reserve"][1]["id"])
        line = ds._index_lines()[0]
        self.assertEqual((line["workflow_title"], line["models"], line["workflow_settings"]), ("A", ["model-a"], {"Steps": 9}))
        b = next(t for t in ds.list_reserve(self.folder) if t["made_by"]["workflow"] == "B")
        ds.restore_reserve(FOLDER, "active", b["id"])
        self.assertNotIn("workflow_settings", ds._index_lines()[0])

    def test_the_oldest_goes_when_the_reserve_is_full(self):
        for _ in range(4):
            self.render()
        self.assertEqual((self.video(), sorted(self.kept())), ("video 4", ["video 2", "video 3"]))

    def test_not_kept_when_the_answer_is_no_or_the_reserve_is_off(self):
        self.render()
        self.render(keep=False)
        self.assertEqual((self.video(), self.kept()), ("video 2", []))
        self.config(reserve_limit=0)
        self.render(keep=True)
        self.assertEqual((self.video(), self.kept()), ("video 3", []))

    def test_without_an_answer_it_is_kept_but_never_pushes_one_out(self):
        for _ in range(4):
            self.render(keep=None)
        self.assertEqual((self.video(), sorted(self.kept())), ("video 4", ["video 1", "video 2"]))

    def test_a_failed_render_changes_nothing(self):
        self.render()
        FakeRender.fails = True
        self.render()
        self.assertEqual((self.video(), self.kept()), ("video 1", []))
        self.assertFalse((self.folder / "reserve" / ".new").exists())

    def test_a_render_that_dies_after_replacing_the_video_keeps_the_old_one(self):
        self.render()
        FakeRender.dies_halfway = True
        self.render()
        self.assertEqual((self.video(), self.kept()), ("video 2", ["video 1"]))
        ds.restore_reserve(FOLDER, "active", ds.list_reserve(self.folder)[0]["id"])
        self.assertEqual(self.video(), "video 1")

    def test_a_video_from_before_the_reserve_gives_back_its_script(self):
        self.render()
        shutil.rmtree(self.folder / "made_with")
        self.save(script="script 2", weights=[0.5, 0.5, 0.5])
        self.render()
        take = ds.list_reserve(self.folder)[0]
        self.assertFalse(take["has_pictures"])
        ds.restore_reserve(FOLDER, "active", take["id"])
        spec = self.spec()
        self.assertEqual((self.video(), spec["positive_prompt"]), ("video 1", "script 1"))
        self.assertEqual(spec["workflow"], "fml2v")
        self.assertEqual((self.folder / "2.png").read_bytes(), b"picture 2 a")

    def test_a_new_title_keeps_the_old_video_and_its_reserve(self):
        self.render()
        self.render()
        new = "The Honey Badger Counts To Ten"
        self.save(script="script 3", weights=[1, 1, 1], title=new)
        FakeRender.fails = True
        self.render()
        renamed = self.project / f"Dream #144 {new}"
        self.assertEqual((self.video(renamed), self.kept(renamed)), ("video 2", ["video 1"]))
        FakeRender.fails = False
        self.render()
        self.assertEqual((self.video(renamed), self.kept(renamed)), ("video 3", ["video 2", "video 1"]))
        ds.restore_reserve(renamed.name, "active", ds.list_reserve(renamed)[0]["id"])
        spec = self.spec()
        self.assertEqual((spec["title"], spec["positive_prompt"]), (new, "script 1"))
        self.assertEqual(spec["fml2v_first_image"], f"{renamed.name}/1.png")

    def test_restore_refuses_what_would_leave_things_out_of_step(self):
        self.render()
        self.render()
        take = ds.list_reserve(self.folder)[0]["id"]
        line = ds._index_lines()[0]
        ds._write_index([dict(line, published=True)])
        with self.assertRaisesRegex(SystemExit, "already on YouTube"):
            ds.restore_reserve(FOLDER, "active", take)
        ds._write_index([line])
        self.save(script="s", weights=[1, 1, 1], title="Another Idea")
        with self.assertRaisesRegex(SystemExit, "Rename or Renumber"):
            ds.restore_reserve(FOLDER, "active", take)
        self.assertEqual((self.video(), self.kept()), ("video 2", ["video 1"]))

    def test_only_a_take_id_is_accepted(self):
        self.render()
        self.render()
        for bad in ("..", "../made_with", "", "20260101T000000Z", ".new", None):
            with self.subTest(bad=bad), self.assertRaises(SystemExit):
                ds.delete_reserve(FOLDER, "active", bad)
        ds.delete_reserve(FOLDER, "active", ds.list_reserve(self.folder)[0]["id"])
        self.assertEqual((self.video(), self.kept()), ("video 2", []))

    def test_move_and_delete_carry_the_reserve_along(self):
        self.render()
        self.render()
        ds.move_media_folder(FOLDER, "active", "reviewed")
        entry = next(v for v in ds.list_media_folders(PROJECT) if v["folder"] == FOLDER)
        self.assertEqual((entry["location"], len(entry["reserve"])), ("reviewed", 1))
        ds.delete_media_folder(FOLDER, "reviewed")
        self.assertFalse((self.project / "Reviewed" / FOLDER).exists())

    def current(self):
        return next(v for v in ds.list_media_folders(PROJECT) if v["folder"] == FOLDER)

    def test_deleting_this_version_brings_back_the_one_before(self):
        self.render()
        self.save(script="script 2", weights=[0.5, 0.5, 0.5])
        self.render()
        self.save(script="script 3", weights=[0.1, 0.1, 0.1])
        self.render()
        ds.delete_current_video(FOLDER, "active", self.current()["rendered_at"])
        self.assertEqual((self.video(), self.kept()), ("video 2", ["video 1"]))
        self.assertEqual(self.spec()["positive_prompt"], "script 2")
        self.assertEqual(next(e for e in ds._index_lines() if e["number"] == 144)["seeds"], [2, 20])
        ds.delete_current_video(FOLDER, "active", self.current()["rendered_at"])
        self.assertEqual((self.video(), self.kept()), ("video 1", []))

    def test_deleting_this_version_needs_an_earlier_one(self):
        self.render()
        with self.assertRaisesRegex(SystemExit, "no earlier video"):
            ds.delete_current_video(FOLDER, "active", self.current()["rendered_at"])
        self.assertEqual(self.video(), "video 1")

    def test_a_video_rendered_meanwhile_is_not_deleted(self):
        self.render()
        self.render()
        watched = self.current()["rendered_at"]
        self.render()
        with self.assertRaisesRegex(SystemExit, "Nothing was deleted"):
            ds.delete_current_video(FOLDER, "active", watched)
        self.assertEqual((self.video(), self.kept()), ("video 3", ["video 2", "video 1"]))

    def test_nothing_is_deleted_when_the_restore_refuses(self):
        self.render()
        self.render()
        index = [dict(e, published=True) for e in ds._index_lines()]
        ds._write_index(index)
        with self.assertRaisesRegex(SystemExit, "already on YouTube"):
            ds.delete_current_video(FOLDER, "active", self.current()["rendered_at"])
        self.assertEqual((self.video(), self.kept()), ("video 2", ["video 1"]))

    def test_deleting_this_version_waits_for_a_render(self):
        self.render()
        self.render()
        body = {"project": PROJECT, "folder": FOLDER, "location": "active", "rendered_at": self.current()["rendered_at"]}
        web_ui.JOBS["busy"] = {"status": "queued", "project": PROJECT, "numbers": [144]}
        try:
            with self.assertRaisesRegex(ValueError, "being rendered"):
                web_ui.h_delete_current_video({}, body)
        finally:
            del web_ui.JOBS["busy"]
        self.assertEqual(web_ui.h_delete_current_video({}, body)["number"], 144)
        self.assertEqual((self.video(), self.kept()), ("video 1", []))

    def test_the_limit_setting(self):
        for value, expected in ((5, 5), (0, 0), (-1, 0), (99, 20), ("x", 3), (None, 3)):
            with self.subTest(value=value):
                self.config(reserve_limit=value)
                self.assertEqual(ds.reserve_limit(), expected)

    def test_the_web_handlers(self):
        self.render()
        self.render()
        started = []
        real = web_ui._start_job
        web_ui._start_job = lambda *args, **kwargs: started.append(kwargs) or "job"
        try:
            for body, expected in (({}, None), ({"keep_reserve": True}, True), ({"keep_reserve": False}, False)):
                web_ui.h_generate_or_rework({}, dict({"project": PROJECT, "numbers": "144", "type": ""}, **body), True)
                self.assertIs(started[-1]["keep_reserve"], expected)
        finally:
            web_ui._start_job = real
        listed = web_ui.h_videos({"project": [PROJECT]}, None)
        self.assertEqual(listed["reserve_limit"], 2)
        take = listed["videos"][0]["reserve"][0]["id"]
        self.assertEqual(ds.resolve_reserve_file(FOLDER, "active", take).read_bytes(), b"video 1")
        body = {"project": PROJECT, "folder": FOLDER, "location": "active", "id": take}
        web_ui.JOBS["busy"] = {"status": "running", "project": PROJECT, "numbers": [144]}
        try:
            with self.assertRaisesRegex(ValueError, "being rendered"):
                web_ui.h_restore_reserve({}, body)
        finally:
            del web_ui.JOBS["busy"]
        self.assertEqual(web_ui.h_restore_reserve({}, body)["number"], 144)
        self.assertEqual(self.video(), "video 1")


if __name__ == "__main__":
    unittest.main()
