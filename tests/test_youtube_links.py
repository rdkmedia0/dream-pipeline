"""Uploaded Tales: their YouTube link, and removing the local video.

Run from the repo root:  python -m unittest discover -s tests

index.json is the one record of where an upload is. Uploads write it; a
person can paste or correct it; a backfill copies missing ones from the
analytics cache by the "#n" in each title, never over a link already
there. Remove local video deletes only the .mp4s, and only once the Tale
is uploaded and has a link to play from instead.
"""
import json
import shutil
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _test_root import ROOT as _ROOT  # noqa: E402  (before dream_step, see there)

import dream_step as ds  # noqa: E402

PROJECT = "LinkTest"
ID_A, ID_B, ID_C = "AAAAAAAAAAA", "BBBBBBBBBBB", "CCCCCCCCCCC"


def tearDownModule():
    shutil.rmtree(_ROOT, ignore_errors=True)


class YouTubeLinksTest(unittest.TestCase):
    def setUp(self):
        shutil.rmtree(_ROOT, ignore_errors=True)
        (_ROOT / "config").mkdir(parents=True)
        self.project = _ROOT / "projects" / PROJECT
        self.data = self.project / "_data"
        (self.data / "youtube").mkdir(parents=True)
        (_ROOT / "config" / "config.json").write_text(json.dumps({
            "projects_root": str(_ROOT / "projects"),
            "ollama_url": "http://127.0.0.1:9", "comfyui_url": "http://127.0.0.1:9",
            "creative_model": "none", "vision_model": "none"}), encoding="utf-8")
        self.write_index([
            {"number": 1, "title": "One", "folder": "Dream #1 One", "published": True},
            {"number": 2, "title": "Two", "folder": "Dream #2 Two", "published": True,
             "youtube_video_id": ID_B, "youtube_url": f"https://youtu.be/{ID_B}"},
            {"number": 3, "title": "Three", "folder": "Dream #3 Three", "published": True},
            {"number": 4, "title": "Four", "folder": "Dream #4 Four", "published": False},
        ])
        (self.data / "youtube" / "analytics_cache.json").write_text(json.dumps({"videos": [
            {"title": "Dream #1 One", "video_id": ID_A},
            {"title": "Dream #2 Two", "video_id": ID_C},      # differs from the recorded one
            {"title": "Dream #12 Not one", "video_id": ID_C},  # #12 is not #1
        ]}), encoding="utf-8")
        for n, title in ((1, "One"), (4, "Four")):
            (self.data / f"spec_{n:03d}.json").write_text(json.dumps({"number": n, "title": title}), encoding="utf-8")
        ds.resolve_project_globals(PROJECT)

    def write_index(self, entries):
        (self.data / "index.json").write_text(json.dumps(entries), encoding="utf-8")

    def index(self):
        return {e["number"]: e for e in json.loads((self.data / "index.json").read_text(encoding="utf-8"))}

    def test_links_people_paste_are_understood(self):
        for text in (ID_A, f"https://youtu.be/{ID_A}", f"https://www.youtube.com/shorts/{ID_A}?feature=share",
                     f"https://www.youtube.com/watch?v={ID_A}&t=3", f"https://studio.youtube.com/video/{ID_A}/edit",
                     f"  https://youtube.com/embed/{ID_A}  "):
            self.assertEqual(ds.parse_youtube_link(text), ID_A, text)
        for text in ("", "hello", "https://youtu.be/short", f"https://youtu.be/{ID_A}X"):
            self.assertIsNone(ds.parse_youtube_link(text), text)

    def test_backfill_fills_only_missing_links(self):
        res = ds.backfill_youtube_links()
        self.assertEqual(res, {"filled": [1], "missing": [3]})
        idx = self.index()
        self.assertEqual(idx[1]["youtube_video_id"], ID_A)
        self.assertEqual(idx[1]["youtube_url"], f"https://youtu.be/{ID_A}")
        self.assertEqual(idx[2]["youtube_video_id"], ID_B)   # recorded link kept
        self.assertNotIn("youtube_video_id", idx[4])        # not uploaded
        self.assertTrue(list((self.data / "replaced").glob("index_*.json")), "old index kept")

    def test_a_link_can_be_set_corrected_and_cleared(self):
        self.assertEqual(ds.set_youtube_link(3, f"https://youtube.com/shorts/{ID_C}"), ID_C)
        self.assertEqual(ds.youtube_ids()[3], ID_C)
        ds.set_youtube_link(3, "")
        self.assertNotIn(3, ds.youtube_ids())
        with self.assertRaises(SystemExit):
            ds.set_youtube_link(3, "not a link")
        with self.assertRaises(SystemExit):
            ds.set_youtube_link(4, ID_A)   # not uploaded

    def test_remove_local_video_keeps_everything_but_the_videos(self):
        folder = self.project / "Reviewed" / "Dream #1 One"
        take = folder / ds.RESERVE_DIR / "20261201T120000Z"
        (take / ds.MADE_WITH_DIR).mkdir(parents=True)
        (folder / "Dream #1 One.mp4").write_bytes(b"x" * 10)
        (folder / "Dream #1 One.txt").write_text("POSITIVE PROMPT:\n\nscript", encoding="utf-8")
        (take / "video.mp4").write_bytes(b"y" * 5)
        (take / ds.MADE_WITH_DIR / "spec.json").write_text("{}", encoding="utf-8")
        with self.assertRaises(SystemExit):
            ds.remove_local_video(1)   # no link recorded yet: nothing to play from
        self.assertTrue((folder / "Dream #1 One.mp4").exists())
        ds.backfill_youtube_links()
        self.assertEqual(ds.remove_local_video(1), {"files": 2, "bytes": 15})
        self.assertFalse((folder / "Dream #1 One.mp4").exists())
        self.assertFalse((take / "video.mp4").exists())
        self.assertTrue((folder / "Dream #1 One.txt").exists())
        self.assertTrue((take / ds.MADE_WITH_DIR / "spec.json").exists())
        self.assertTrue(self.index()[1]["published"])
        entry = next(e for e in ds.list_media_folders(None) if e["number"] == 1)
        self.assertIsNone(entry["video_file"])

    def test_a_tale_not_uploaded_keeps_its_video(self):
        folder = self.project / "Dream #4 Four"
        folder.mkdir()
        (folder / "Dream #4 Four.mp4").write_bytes(b"x")
        with self.assertRaises(SystemExit):
            ds.remove_local_video(4)
        self.assertTrue((folder / "Dream #4 Four.mp4").exists())

class UploadedTalePageTest(unittest.TestCase):
    """An uploaded Tale's page offers one delete, of the server copy only, and
    says which copy is playing."""

    def test_one_clear_delete_on_an_uploaded_tale(self):
        page = (Path(__file__).resolve().parent.parent / "_pipeline" / "web_ui.py").read_text(encoding="utf-8")
        self.assertIn('data-action="remove-local" class="btn-danger"', page)   # under the video, as Delete always is
        self.assertIn(">Delete server copy</button>", page)
        start = page.index("function renderPlayerCard()")
        body = page[start:start + 800]
        self.assertIn("sel && selectedTaleUploaded()", body)
        self.assertIn("Playing the copy on the server.", body)
        self.assertIn("From YouTube; no copy on the server.", page)


if __name__ == "__main__":
    unittest.main()
