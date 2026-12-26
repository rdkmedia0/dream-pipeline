"""Ideas from a YouTube video, and the top videos search (v1.34.0).

Run from the repo root:  python -m unittest discover -s tests
"""
import json
import shutil
import sys
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _test_root import ROOT as _ROOT  # noqa: E402  (before dream_step, see there)

import clip_ideas  # noqa: E402
import dream_step as ds  # noqa: E402
import gemini_image  # noqa: E402
import gemini_text  # noqa: E402
import web_ui  # noqa: E402
import youtube_analytics  # noqa: E402

PROJECT = "ClipsTest"
VID = "abcdefghij1"


def tearDownModule():
    shutil.rmtree(_ROOT, ignore_errors=True)


def clip(start, action="falls over"):
    return {"start": start, "who": "a chair", "action": action, "camera": "wide", "place": "kitchen", "sound": "a bang"}


def gemini_says(clips, **candidate):
    return {"candidates": [{"content": {"parts": [{"text": json.dumps(clips)}]}, "finishReason": "STOP", **candidate}]}


class ProjectCase(unittest.TestCase):
    def setUp(self):
        shutil.rmtree(_ROOT, ignore_errors=True)
        (_ROOT / "config").mkdir(parents=True)
        (_ROOT / "config" / "config.json").write_text(json.dumps({
            "projects_root": str(_ROOT / "projects"), "ollama_url": "http://127.0.0.1:9", "comfyui_url": "http://127.0.0.1:9",
            "creative_model": "none", "vision_model": "none"}), encoding="utf-8")
        (_ROOT / "projects" / PROJECT / "_data" / "clips").mkdir(parents=True)
        ds.resolve_project_globals(PROJECT)
        self.folder = ds.DATA_DIR / "clips"
        ds.find_concept_list_path().write_text(
            "Tale #1: First — A man sits. \"Hm.\"\nTale #2:\nTale #3: Third — A cup stands. \"Ho.\"\n", encoding="utf-8")

    def keep(self, clips, vid=VID, when="2026-12-26T10:00:00"):
        (self.folder / f"{vid}.json").write_text(json.dumps({"video_id": vid, "watched_at": when, "clips": clips}), encoding="utf-8")


class LinkTest(unittest.TestCase):
    def test_every_usual_link(self):
        for link in (f"https://youtu.be/{VID}?si=x", f"https://www.youtube.com/watch?v={VID}&t=3", f"https://m.youtube.com/watch?app=m&v={VID}",
                     f"youtube.com/shorts/{VID}", f"https://www.youtube.com/live/{VID}", VID):
            self.assertEqual(clip_ideas.video_id(link), VID, link)
        for link in ("", None, "https://example.com/watch?v=" + VID, "https://www.youtube.com/@someone", VID + "x"):
            self.assertIsNone(clip_ideas.video_id(link), link)

    def test_a_clip_links_to_its_second(self):
        self.assertEqual(clip_ideas.clip_url(VID, "10:21"), f"https://youtu.be/{VID}?t=621")
        self.assertEqual(clip_ideas.seconds("1:00:05"), 3605)


class WatchTest(ProjectCase):
    def watch(self, answer):
        with mock.patch.object(gemini_text, "_post", return_value=answer) as post, \
                mock.patch.object(gemini_image, "load_api_key", return_value="k"):
            try:
                return clip_ideas.watch(VID)
            finally:
                self.assertEqual(post.call_count, 1)    # billed: never tried again by itself

    def test_the_clips_come_back_in_words(self):
        self.assertEqual(self.watch(gemini_says([clip("0:04"), {"start": "0:09"}])), [clip("0:04")])

    def test_what_went_wrong_is_said(self):
        for answer in (gemini_says([]), {"candidates": []}, gemini_says([clip("0:04")], finishReason="MAX_TOKENS"),
                       {"promptFeedback": {"blockReason": "OTHER"}}):
            with self.assertRaises(RuntimeError):
                self.watch(answer)

    def wait(self):
        for _ in range(200):
            now = clip_ideas.watching(self.folder)
            if not now or now.get("error"):
                return now
            time.sleep(0.01)
        self.fail("still watching")

    def test_the_list_is_kept_and_the_oldest_goes(self):
        for i in range(clip_ideas.KEEP_LISTS):
            self.keep([clip("0:01")], vid=f"oldvideo_0{i}x"[:11], when=f"2026-01-{i + 1:02d}T00:00:00")
        with mock.patch.object(clip_ideas, "watch", return_value=[clip("0:04")]):
            clip_ideas.start(self.folder, VID)
            self.assertIsNone(self.wait())
        kept = clip_ideas.lists(self.folder)
        self.assertEqual(len(kept), clip_ideas.KEEP_LISTS)
        self.assertEqual(kept[0]["video_id"], VID)
        self.assertNotIn("2026-01-01T00:00:00", [x["watched_at"] for x in kept])

    def test_a_failure_is_shown_and_does_not_block_the_next(self):
        with mock.patch.object(clip_ideas, "watch", side_effect=RuntimeError("private video")):
            clip_ideas.start(self.folder, VID)
            self.assertEqual(self.wait()["error"], "private video")
            clip_ideas.start(self.folder, VID)
            self.wait()

    def test_watching_needs_gemini_and_nothing_else(self):
        # No switch of its own, and an old saved "off" no longer counts.
        self.assertNotIn("clips_backend", ds.DEFAULT_CONFIG)
        body = {"project": PROJECT, "link": VID}
        with mock.patch.object(clip_ideas, "start") as start, mock.patch.object(web_ui, "_project_from_body", return_value=PROJECT), \
                mock.patch.object(ds, "load_config", return_value={**ds.DEFAULT_CONFIG, "clips_backend": "off"}):
            with mock.patch.object(gemini_image, "is_enabled", return_value=False):
                with self.assertRaisesRegex(ValueError, "needs Gemini"):
                    web_ui.h_clips_watch({}, body)
            start.assert_not_called()
            with mock.patch.object(gemini_image, "is_enabled", return_value=True):
                web_ui.h_clips_watch({}, body)
            start.assert_called_once()


class IdeasTest(ProjectCase):
    def add(self, picked, answer):
        asked = []
        with mock.patch.object(ds, "_creative_completion", side_effect=lambda p, **k: (asked.append(p), (answer, []))[1]):
            return ds.add_clip_ideas(PROJECT, VID, picked), asked[0]

    def test_ideas_fill_the_empty_slot_first_and_remember_their_clip(self):
        self.keep([clip("0:04", "rolls"), clip("0:30", "breaks"), clip("1:05", "sings")])
        numbers, prompt = self.add([2, 0], [{"clip": 2, "title": "Song", "idea": "A lamp sings", "line": "La"},
                                            {"clip": 1, "title": "Roll", "idea": "A lamp rolls", "line": "Wee"}])
        self.assertEqual(numbers, [2, 4])
        self.assertIn("rolls", prompt)
        self.assertNotIn("breaks", prompt)
        self.assertEqual(ds.idea_source(2)["url"], f"https://youtu.be/{VID}?t=65")
        self.assertEqual(ds.idea_source(4)["action"], "rolls")
        self.assertIsNone(ds.idea_source(1))
        self.assertEqual(ds.get_manage_row(4)["idea_source"]["start"], "0:04")
        shown = web_ui.h_clips_get({"project": [PROJECT]}, {})["lists"][0]["clips"]
        self.assertEqual([c["used"] for c in shown], [True, False, True])

    def test_the_clip_follows_a_new_title_and_reaches_the_script(self):
        self.keep([clip("0:04", "rolls")])
        self.add([0], [{"title": "Roll", "idea": "A lamp rolls", "line": "Wee"}])
        ds.set_concept_idea(2, "Rolling", "A lamp rolls", "Wee")
        self.assertEqual(ds.idea_source(2)["action"], "rolls")
        payload = ds.build_row_spec_payload(2, {}, None, "t2v")
        self.assertEqual(payload["clip"]["action"], "rolls")
        self.assertIn("clip describes", payload["instructions"])
        self.assertNotIn("clip", ds.build_row_spec_payload(1, {}, None, "t2v"))

    def test_a_wrong_pick_costs_nothing(self):
        self.keep([clip("0:04")])
        with mock.patch.object(ds, "_creative_completion") as ai:
            for vid, picked in ((VID, []), (VID, [1]), (VID, [-1]), ("gonevideo11", [0])):
                with self.assertRaises(SystemExit):
                    ds.add_clip_ideas(PROJECT, vid, picked)
            ai.assert_not_called()


def finished(key):
    for _ in range(300):
        now = clip_ideas.work(key)
        if now and "step" not in now:
            return now
        time.sleep(0.01)
    raise AssertionError("still working")


class GuidesTest(ProjectCase):
    """Several ticked videos, one idea from each."""
    def run_guides(self, watch, links, answer=None):
        clip_ideas._WORK.clear()
        with mock.patch.object(web_ui, "_clips_on", return_value=True), mock.patch.object(clip_ideas, "watch", side_effect=watch) as watched, \
                mock.patch.object(ds, "_creative_completion", return_value=(answer or [], [])) as ai:
            web_ui.h_clips_guides({}, {"project": PROJECT, "links": links})
            return finished((PROJECT, "guides")), watched, ai

    def test_one_idea_from_each_and_a_kept_video_is_not_paid_for_again(self):
        self.keep([clip("0:00", "rolls"), clip("0:05", "breaks")])
        now, watched, ai = self.run_guides(lambda vid: [clip("0:00", "sings")], [VID, "https://youtu.be/othervideo1"],
                                           [{"clip": 1, "title": "Roll", "idea": "A lamp rolls", "line": "Wee"}, {"clip": 2, "title": "Song", "idea": "A lamp sings", "line": "La"}])
        self.assertEqual(now["result"], {"numbers": [2, 4], "failed": [], "pick": []})
        watched.assert_called_once_with("othervideo1")
        self.assertIn("rolls Then: breaks", ai.call_args.args[0])
        self.assertEqual(ds.idea_source(2)["video_id"], VID)
        self.assertEqual(ds.idea_source(4)["video_id"], "othervideo1")

    def test_a_compilation_is_left_to_pick_from(self):
        now, _, ai = self.run_guides(lambda vid: [clip(f"0:{i:02d}") for i in range(clip_ideas.ONE_STORY + 1)], [VID])
        self.assertEqual(now["result"], {"numbers": [], "failed": [], "pick": [VID]})
        ai.assert_not_called()

    def test_one_that_fails_does_not_stop_the_others(self):
        def watch(vid):
            if vid == VID:
                raise RuntimeError("private")
            return [clip("0:00")]
        now, _, _ = self.run_guides(watch, [VID, "othervideo1"], [{"title": "A", "idea": "A lamp", "line": "La"}])
        self.assertEqual(now["result"]["failed"], [{"video_id": VID, "error": "private"}])
        self.assertEqual(now["result"]["numbers"], [2])

    def test_too_many_none_or_no_gemini_costs_nothing(self):
        with mock.patch.object(clip_ideas, "begin") as begin:
            for on, links in ((True, []), (True, ["nonsense"]), (True, [f"video_{i:05d}" for i in range(clip_ideas.AT_ONCE + 1)]), (False, [VID])):
                with mock.patch.object(web_ui, "_clips_on", return_value=on), self.assertRaises(ValueError):
                    web_ui.h_clips_guides({}, {"project": PROJECT, "links": links})
            begin.assert_not_called()

    def test_a_second_request_waits_for_the_first(self):
        clip_ideas._WORK.clear()
        clip_ideas._WORK["k"] = {"since": time.time(), "step": 1, "of": 1}
        with self.assertRaises(ValueError):
            clip_ideas.begin("k", 1, lambda at: None)
        clip_ideas.forget("k")
        self.assertEqual(clip_ideas.work("k")["step"], 1)


class LookTest(ProjectCase):
    def test_each_video_is_one_call_and_nothing_is_kept(self):
        clip_ideas._WORK.clear()
        said = {"opening": "A cup", "cuts": "None", "speech": "Nobody speaks", "ending": "It falls"}
        with mock.patch.object(web_ui, "_clips_on", return_value=True), mock.patch.object(gemini_image, "load_api_key", return_value="k"), \
                mock.patch.object(gemini_text, "_post", return_value=gemini_says(said)) as post:
            web_ui.h_youtube_look({}, {"project": PROJECT, "links": [VID, "othervideo1"]})
            now = finished((PROJECT, "look"))
        self.assertEqual(now["result"], [{"video_id": VID, **said}, {"video_id": "othervideo1", **said}])
        self.assertEqual(post.call_count, 2)
        self.assertEqual(list(self.folder.iterdir()), [])


class RewriteTest(ProjectCase):
    SPEC = {"number": 1, "title": "First", "premise": "p", "positive_prompt": "Old script", "description": "d", "tags": "t",
            "negative_prompt": "n", "workflow": "fp8_t2v"}

    def setUp(self):
        super().setUp()
        clip_ideas._WORK.clear()
        self.path = ds.DATA_DIR / "spec_001.json"
        self.path.write_text(json.dumps(self.SPEC), encoding="utf-8")

    def ask(self, result=None, **body):
        result = result or {"kind": "revision", "content": {**self.SPEC, "positive_prompt": "New script"}, "change_summary": "Shorter."}
        with mock.patch.object(web_ui, "_clips_on", return_value=True), \
                mock.patch.object(ds, "generate_feedback_revision", return_value=(result, "m")) as ai:
            web_ui.h_rewrite({}, {"project": PROJECT, "number": 1, **body})
            finished((PROJECT, "rewrite", 1))
        return ai, web_ui.h_rewrite_get({"project": [PROJECT], "number": ["1"]}, {})["rewrite"]

    def script(self):
        return json.loads(self.path.read_text(encoding="utf-8"))["positive_prompt"]

    def test_nothing_changes_until_it_is_chosen(self):
        ai, now = self.ask(mode="joke")
        self.assertTrue(ai.call_args.kwargs["keep_title"])
        self.assertEqual((now["result"]["script"], now["result"]["summary"], self.script()), ("New script", "Shorter.", "Old script"))
        with mock.patch.object(ds, "do_write_spec") as write:
            web_ui.h_rewrite_choose({}, {"project": PROJECT, "number": 1})
            write.assert_not_called()
        self.assertIsNone(clip_ideas.work((PROJECT, "rewrite", 1)))

    def test_the_new_one_is_written_when_chosen(self):
        self.ask(mode="words", words="Make it shorter")
        with mock.patch.object(ds, "do_write_spec") as write:
            web_ui.h_rewrite_choose({}, {"project": PROJECT, "number": 1, "use": True})
        self.assertEqual(json.loads(write.call_args.args[1])["positive_prompt"], "New script")

    def test_a_script_changed_meanwhile_is_not_overwritten(self):
        self.ask(mode="joke")
        self.path.write_text(json.dumps({**self.SPEC, "positive_prompt": "Typed by hand"}), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "changed after"):
            web_ui.h_rewrite_choose({}, {"project": PROJECT, "number": 1, "use": True})
        self.assertEqual(self.script(), "Typed by hand")

    def test_a_video_guides_it_by_its_clip(self):
        self.keep([clip("0:00", "rolls")])
        ai, _ = self.ask(mode="video", link=VID)
        self.assertIn("rolls", ai.call_args.args[3])

    def test_not_for_an_approved_uploaded_or_unwritten_one(self):
        self.assertIsNone(ds.rewrite_refusal(1))
        self.assertIn("no script", ds.rewrite_refusal(3))
        with mock.patch.object(ds, "_published_numbers", return_value={1}):
            self.assertIn("on YouTube", ds.rewrite_refusal(1))
        with mock.patch.object(ds, "list_media_folders", return_value=[{"number": 1, "location": "reviewed"}]):
            with self.assertRaisesRegex(ValueError, "approved"):
                web_ui.h_rewrite({}, {"project": PROJECT, "number": 1, "mode": "joke"})

    def test_an_incomplete_request_is_not_sent(self):
        with mock.patch.object(clip_ideas, "begin") as begin:
            for body in ({"mode": "words", "words": " "}, {"mode": "video", "link": ""}, {"mode": "x"}):
                with self.assertRaises(ValueError):
                    web_ui.h_rewrite({}, {"project": PROJECT, "number": 1, **body})
            begin.assert_not_called()


class TopVideosTest(unittest.TestCase):
    def client(self):
        c = mock.MagicMock()
        c.search().list().execute.return_value = {"items": [{"id": {"videoId": "a"}}, {"id": {"videoId": "b"}}, {"id": {}}]}
        c.videos().list().execute.return_value = {"items": [
            {"id": "a", "snippet": {"title": "A"}, "statistics": {"viewCount": "5"}, "contentDetails": {"duration": "PT28M27S"}},
            {"id": "b", "snippet": {"title": "B"}, "statistics": {"viewCount": "9", "likeCount": "0"}, "contentDetails": {"duration": "P0D"}}]}
        return c

    def test_most_views_first_and_hidden_is_not_zero(self):
        c = self.client()
        found = youtube_analytics.top_videos(c, " funny   cats ", "month", "short", "15")
        self.assertEqual([v["video_id"] for v in found], ["b", "a"])
        self.assertEqual((found[0]["likes"], found[1]["likes"]), (0, None))
        self.assertEqual(found[1]["seconds"], 1707)
        asked = c.search().list.call_args.kwargs
        self.assertEqual((asked["q"], asked["order"], asked["videoDuration"], asked["videoCategoryId"]), ("funny cats", "viewCount", "short", "15"))
        self.assertRegex(asked["publishedAfter"], r"Z$")

    def test_any_time_any_length_any_category(self):
        c = self.client()
        youtube_analytics.top_videos(c, "cats", "any", "any")
        for key in ("publishedAfter", "videoDuration", "videoCategoryId"):
            self.assertNotIn(key, c.search().list.call_args.kwargs)

    def test_an_empty_search_is_not_sent(self):
        c = mock.MagicMock()
        with self.assertRaises(ValueError):
            youtube_analytics.top_videos(c, "  ")
        c.search.assert_not_called()


if __name__ == "__main__":
    unittest.main()
