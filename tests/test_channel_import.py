"""Projects that manage a YouTube channel, and importing its videos.

Run from the repo root:  python -m unittest discover -s tests

A project can start from a channel link. Import from YouTube adds each
video the project doesn't have yet as a row marked uploaded, oldest first,
numbered after the highest number already used, and never touches YouTube.
Update YouTube sends an imported video's text exactly as written: no
label, footer or credit, and never its visibility or schedule.
"""
import argparse
import json
import shutil
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _test_root import ROOT as _ROOT  # noqa: E402  (before dream_step, see there)

import dream_step as ds  # noqa: E402
try:
    import upload_dream  # noqa: E402
except ImportError:   # the google packages aren't installed here
    upload_dream = None

PROJECT = "ImportTest"
PAGE = (Path(__file__).resolve().parent.parent / "_pipeline" / "web_ui.py").read_text(encoding="utf-8")


def tearDownModule():
    shutil.rmtree(_ROOT, ignore_errors=True)


def video(vid, title, published, scheduled=None, tags=("a", "b")):
    status = {"privacyStatus": "private" if scheduled else "public"}
    if scheduled:
        status["publishAt"] = scheduled
    return {"id": vid, "status": status, "snippet": {
        "title": title, "description": f"About {title}", "tags": list(tags),
        "categoryId": "23", "defaultLanguage": "de", "publishedAt": published}}


CHANNEL = [
    video("VIDEO000003", "Third", "2026-03-01T10:00:00Z"),
    video("VIDEO000001", "First", "2026-01-01T10:00:00Z"),
    video("VIDEO000004", "Coming", "2026-04-01T10:00:00Z", scheduled="2027-01-05T14:00:00Z"),
    video("VIDEO000002", "Second", "2026-02-01T10:00:00Z"),
]


class ChannelLinkTest(unittest.TestCase):
    def test_links_and_handles_become_a_handle(self):
        for text in ("@chan", "chan", "https://www.youtube.com/@chan", "youtube.com/@chan/shorts",
                     "  https://m.youtube.com/@chan?si=x  "):
            self.assertEqual(ds.channel_handle_from(text), "@chan", text)

    def test_a_link_without_a_handle_is_refused(self):
        with self.assertRaises(ValueError):
            ds.channel_handle_from("https://www.youtube.com/channel/UCabcdefghijklmnop")
        with self.assertRaises(ValueError):
            ds.channel_handle_from("not a channel at all")


class ManageProjectTest(unittest.TestCase):
    def setUp(self):
        shutil.rmtree(_ROOT, ignore_errors=True)
        (_ROOT / "config").mkdir(parents=True)
        (_ROOT / "projects").mkdir()
        (_ROOT / "config" / "config.json").write_text(json.dumps({
            "projects_root": str(_ROOT / "projects"),
            "ollama_url": "http://127.0.0.1:9", "comfyui_url": "http://127.0.0.1:9",
            "creative_model": "none", "vision_model": "none"}), encoding="utf-8")

    def args(self, **kw):
        base = {"category_id": "24", "privacy_status": "private", "made_for_kids": "false",
                "default_language": "en", "contains_synthetic_media": "false",
                "description_footer": "", "default_tags": "", "schedule_anchor_number": 1,
                "timezone": "Europe/Zurich", "time_of_day": "00:00:00"}
        base.update(kw)
        return argparse.Namespace(**base)

    def test_a_manage_project_needs_no_schedule(self):
        ds.do_new_project(PROJECT, self.args(kind="manage", channel_handle="https://youtube.com/@chan",
                                             episode_label="Video"))
        t = json.loads((_ROOT / "projects" / PROJECT / "_data" / "youtube" / "upload_template.json").read_text(encoding="utf-8"))
        self.assertEqual(t["kind"], "manage")
        self.assertEqual(t["channel_handle"], "@chan")
        self.assertFalse(t["schedule"]["enabled"])
        self.assertFalse(t["credit_dream_pipeline"])   # not made here

    def test_a_make_project_still_needs_its_schedule(self):
        ds.do_new_project(PROJECT, self.args(kind="make", channel_handle="@chan", episode_label="Tale"))
        self.assertFalse((_ROOT / "projects" / PROJECT).exists())


class ImportTest(unittest.TestCase):
    def setUp(self):
        shutil.rmtree(_ROOT, ignore_errors=True)
        (_ROOT / "config").mkdir(parents=True)
        self.data = _ROOT / "projects" / PROJECT / "_data"
        (self.data / "youtube").mkdir(parents=True)
        (_ROOT / "config" / "config.json").write_text(json.dumps({
            "projects_root": str(_ROOT / "projects"),
            "ollama_url": "http://127.0.0.1:9", "comfyui_url": "http://127.0.0.1:9",
            "creative_model": "none", "vision_model": "none"}), encoding="utf-8")
        (self.data / "youtube" / "upload_template.json").write_text(json.dumps({
            "channel_handle": "@chan", "episode_label": "Video", "kind": "manage"}), encoding="utf-8")
        (self.data / "index.json").write_text("[]", encoding="utf-8")
        ds.resolve_project_globals(PROJECT)

    def index(self):
        return {e["number"]: e for e in json.loads((self.data / "index.json").read_text(encoding="utf-8"))}

    def test_the_preview_writes_nothing(self):
        plan = ds.import_channel_videos(write=False, fetch=lambda: CHANNEL)
        self.assertEqual([p["title"] for p in plan["new"]], ["First", "Second", "Third", "Coming"])
        self.assertEqual([p["number"] for p in plan["new"]], [1, 2, 3, 4])
        self.assertTrue(plan["new"][3]["scheduled"])
        self.assertEqual(list(self.data.glob("spec_*.json")), [])
        self.assertEqual(self.index(), {})

    def test_import_adds_uploaded_rows_with_the_text_as_on_youtube(self):
        ds.import_channel_videos(write=True, fetch=lambda: CHANNEL)
        idx = self.index()
        self.assertEqual(sorted(idx), [1, 2, 3, 4])
        self.assertTrue(all(e["published"] and e["imported"] for e in idx.values()))
        self.assertEqual(idx[1]["youtube_video_id"], "VIDEO000001")
        self.assertEqual(idx[1]["folder"], "Video #1 First")
        spec = json.loads((self.data / "spec_002.json").read_text(encoding="utf-8"))
        self.assertEqual((spec["title"], spec["description"], spec["tags"], spec["source"]),
                         ("Second", "About Second", "a,b", "youtube"))
        self.assertEqual(spec["youtube"], {"category_id": "23", "default_language": "de"})
        self.assertEqual(ds.get_manage_row(2)["title"], "Second")

    def test_running_it_again_adds_only_new_videos_after_the_highest_number(self):
        ds.import_channel_videos(write=True, fetch=lambda: CHANNEL[:2])   # Third, First
        later = CHANNEL + [video("VIDEO000005", "Newest", "2026-05-01T10:00:00Z")]
        plan = ds.import_channel_videos(write=True, fetch=lambda: later)
        self.assertEqual(plan["already_here"], 2)
        self.assertEqual([(p["number"], p["title"]) for p in plan["new"]],
                         [(3, "Second"), (4, "Newest"), (5, "Coming")])   # by when each goes out
        self.assertEqual(self.index()[1]["title"], "First")   # nothing renumbered

    def test_numbers_already_used_by_ideas_are_skipped(self):
        concept_list = ds.find_concept_list_path()
        concept_list.parent.mkdir(parents=True, exist_ok=True)
        concept_list.write_text("Tale #7: An idea — A cat. \"Hi.\"\n", encoding="utf-8")
        plan = ds.import_channel_videos(write=False, fetch=lambda: CHANNEL[:1])
        self.assertEqual(plan["new"][0]["number"], 8)


@unittest.skipIf(upload_dream is None, "needs the google packages")
class ImportedUpdateTest(unittest.TestCase):
    SPEC = {"number": 3, "title": "My own title", "description": "Mine.", "tags": "x, y",
            "source": "youtube", "youtube": {"category_id": "23", "default_language": "de"}}
    TEMPLATE = {"episode_label": "Video", "description_footer": "FOOTER", "credit_dream_pipeline": True,
                "default_tags": ["extra"], "category_id": "24"}

    def test_text_goes_as_written_without_label_footer_credit_or_status(self):
        body = upload_dream.build_metadata(self.SPEC, self.TEMPLATE, 3)
        self.assertEqual(body, {"snippet": {"title": "My own title", "description": "Mine.", "tags": ["x", "y"],
                                            "categoryId": "23", "defaultLanguage": "de"}})

    def test_a_made_video_still_gets_its_label_and_credit(self):
        body = upload_dream.build_metadata({**self.SPEC, "source": None, "workflow": "none"}, self.TEMPLATE, 3)
        self.assertEqual(body["snippet"]["title"], "Video #3 My own title")
        self.assertIn("FOOTER", body["snippet"]["description"])
        self.assertIn("status", body)

    def test_a_text_only_update_is_checked_on_its_text(self):
        body = upload_dream.build_metadata(self.SPEC, self.TEMPLATE, 3)
        live = {"snippet": dict(body["snippet"]), "status": {"privacyStatus": "public"}}
        self.assertTrue(upload_dream.diff_video_resource(live, body)[0])
        live["snippet"]["description"] = "Changed in Studio"
        ok, mismatches, _ = upload_dream.diff_video_resource(live, body)
        self.assertFalse(ok)
        self.assertTrue(mismatches[0].startswith("description"))

    def test_the_update_sends_only_the_snippet_and_uploads_are_refused(self):
        src = (Path(upload_dream.__file__)).read_text(encoding="utf-8")
        self.assertIn('parts = "snippet"', src)
        self.assertIn('was imported from the channel; only its text can be', src)
        # The refusal comes before --force could delete the video on YouTube.
        self.assertLess(src.index('was imported from the channel'), src.index('old_video_id = entry.get("youtube_video_id") if args.force'))


class ManagePageTest(unittest.TestCase):
    def test_the_page_uses_the_projects_own_name_for_its_videos(self):
        self.assertIn("${place('tales', esc(videoLabel(true)))}", PAGE)
        self.assertIn('<h2>${esc(videoLabel(true))}</h2>', PAGE)

    def test_imported_videos_show_their_own_date(self):
        self.assertIn('row["published_at"] = imported[row["number"]]', PAGE)
        start = PAGE.index("function talePublishDate(n)")
        self.assertIn(".published_at;", PAGE[start:start + 300])

    def test_import_shows_its_plan_and_asks_before_writing(self):
        start = PAGE.index("async function importFromChannel(btn)")
        body = PAGE[start:PAGE.index("\nasync function renderTalesView()", start)]
        self.assertLess(body.index("api('GET', `/api/youtube/import"), body.index("confirmModal("))
        self.assertLess(body.index("confirmModal("), body.index("api('POST', '/api/youtube/import'"))


if __name__ == "__main__":
    unittest.main()
