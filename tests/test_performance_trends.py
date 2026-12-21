"""Performance trends: the Numbers page's findings, the same for every project.

Run from the repo root:  python -m unittest discover -s tests

Add ideas (with performance trends) and script writing used to be given
each project's 8 videos with the most lifetime views, which favours the
oldest videos and the few that went viral, while the AI review on Numbers
judged by stay rate. Now all three use one pick: best by stay rate among
videos with 30 or more views (by 7-day views when fewer than 5 have that
many). The AI review is saved on Numbers, given to the request, and made
again only when the numbers were refreshed after it.
"""
import json
import shutil
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _test_root import ROOT as _ROOT  # noqa: E402  (before dream_step, see there)

import dream_step as ds  # noqa: E402

try:
    import youtube_analytics as ya  # noqa: E402
except ImportError:   # the google packages aren't installed here
    ya = None

PAGE = (Path(__file__).resolve().parent.parent / "_pipeline" / "web_ui.py").read_text(encoding="utf-8")


def tearDownModule():
    shutil.rmtree(_ROOT, ignore_errors=True)


def video(i, views, stay, views_d7=None):
    return {"video_id": f"v{i}", "title": f"Video {i}", "published_at": "2026-11-01T15:00:00Z",
            "privacy_status": "public", "views": views, "likes": 1, "comments": 0,
            "engagement_rate": 0.01, "stay_rate": stay, "views_d7": views_d7, "tags": ["dream"]}


# v1 went viral but few stayed; v2 has 12 views, too few to trust its 90%.
STAYED = [video(1, 5000, 0.10, 900), video(2, 12, 0.90, 12)] + \
         [video(i, 100 + i, 0.20 + i / 100, 40 + i) for i in range(3, 9)]


@unittest.skipIf(ya is None, "google packages not installed")
class BestVideosTest(unittest.TestCase):
    def summary(self, videos):
        return ya.build_numbers_summary(videos, {}, {})

    def ids(self, lst):
        return [v["video_id"] for v in lst["videos"]]

    def test_by_stay_rate_among_videos_with_enough_views(self):
        [stay] = ya.best_lists(self.summary(STAYED), "stay")
        self.assertEqual(stay["ranked_by"], "stay_rate")
        self.assertEqual(self.ids(stay)[0], "v8")
        self.assertNotIn("v2", self.ids(stay))    # 12 views
        self.assertEqual(self.ids(stay)[-1], "v1")  # most views, fewest stayed

    def test_by_reach_compares_the_first_7_days(self):
        [reach] = ya.best_lists(self.summary(STAYED), "reach")
        self.assertEqual(reach["ranked_by"], "views_d7")
        self.assertEqual(self.ids(reach)[0], "v1")

    def test_both_gives_both_lists_and_is_the_default(self):
        lists = ya.best_lists(self.summary(STAYED))
        self.assertEqual([lst["ranked_by"] for lst in lists], ["stay_rate", "views_d7"])
        self.assertEqual(ya.DEFAULT_JUDGE_BY, "both")

    def test_with_too_few_trusted_videos_only_reach_is_given(self):
        videos = [video(1, 5000, 0.1, 50), video(2, 40, 0.5, 300), video(3, 10, 0.9, 10)]
        for judge_by in ("stay", "both"):
            [only] = ya.best_lists(self.summary(videos), judge_by)
            self.assertEqual(only["ranked_by"], "views_d7")
            self.assertEqual(self.ids(only), ["v2", "v1", "v3"])

    def test_the_ai_review_is_given_the_same_best_videos(self):
        seen = {}

        def fake(prompt):
            seen["prompt"] = prompt
            return {"summary": "s", "whats_working": [], "suggestions": []}, []
        real, ds._creative_completion = ds._creative_completion, fake
        try:
            cache = {"videos": STAYED, "summary": self.summary(STAYED)}
            review = ya.run_ai_review(cache, "P", "reach")
        finally:
            ds._creative_completion = real
        payload = json.loads(seen["prompt"].split("\n\n", 1)[1].rsplit("\n\nIMPORTANT", 1)[0])
        self.assertEqual(payload["best"], ya.best_lists(cache["summary"], "reach"))
        self.assertNotIn("top_by_views", payload)
        self.assertEqual(review["judged_by"], "reach")

    def test_a_review_older_than_the_refresh_or_judged_otherwise_is_not_current(self):
        review = {"generated_at": "2026-12-20T10:00:00", "judged_by": "both"}
        self.assertTrue(ya.review_is_current({"fetched_at": "2026-12-20T09:00:00", "ai_review": review}))
        self.assertFalse(ya.review_is_current({"fetched_at": "2026-12-20T09:00:00", "ai_review": review}, "stay"))
        self.assertFalse(ya.review_is_current({"fetched_at": "2026-12-20T11:00:00", "ai_review": review}))
        self.assertFalse(ya.review_is_current({"fetched_at": "2026-12-20T11:00:00"}))


@unittest.skipIf(ya is None, "google packages not installed")
class TwoProjectsTest(unittest.TestCase):
    """Dreams and Animals, each with its own numbers; ideas for Dreams."""

    def setUp(self):
        shutil.rmtree(_ROOT, ignore_errors=True)
        (_ROOT / "config").mkdir(parents=True)
        (_ROOT / "config" / "config.json").write_text(json.dumps({
            "projects_root": str(_ROOT / "projects"),
            "ollama_url": "http://127.0.0.1:9", "comfyui_url": "http://127.0.0.1:9",
            "creative_model": "none", "vision_model": "none"}), encoding="utf-8")
        for name in ("Dreams", "Animals"):
            youtube = _ROOT / "projects" / name / "_data" / "youtube"
            youtube.mkdir(parents=True)
            (youtube.parent / "index.json").write_text("[]", encoding="utf-8")
            ya.save_cache(youtube, {"fetched_at": "2026-12-20T09:00:00", "videos": STAYED,
                                    "correlation": {}, "daily_trend": [], "ai_review": None})
        ds.resolve_project_globals("Dreams")
        self.calls = []

        def fake(prompt):
            self.calls.append(prompt)
            return {"summary": "Eerie ones keep viewers.", "whats_working": ["eerie"],
                    "suggestions": ["more corridors"]}, []
        self.real, ds._creative_completion = ds._creative_completion, fake

    def tearDown(self):
        ds._creative_completion = self.real

    def cache(self, name):
        return ya.load_cache(_ROOT / "projects" / name / "_data" / "youtube")

    def test_both_projects_are_read_the_same_way(self):
        dreams, animals = ds._project_performance("Dreams"), ds._project_performance("Animals")
        self.assertEqual(dreams["judged_by"], "both")
        self.assertEqual(dreams["best"], animals["best"])
        self.assertEqual(animals["project"], "Animals")

    def test_each_project_is_judged_its_own_way(self):
        ds.set_judge_best_by("reach")                               # Dreams is open
        self.assertEqual(ds.judge_best_by("Dreams"), "reach")
        self.assertEqual(ds.judge_best_by("Animals"), "both")
        self.assertEqual([lst["ranked_by"] for lst in ds._project_performance("Dreams")["best"]], ["views_d7"])
        with self.assertRaises(ValueError):
            ds.set_judge_best_by("lifetime views")

    def test_changing_the_choice_makes_the_saved_review_stale(self):
        ds.ensure_current_review("Dreams")
        ds.set_judge_best_by("stay")
        self.assertFalse(ds._project_performance("Dreams")["review_current"])
        self.assertTrue(ds.ensure_current_review("Dreams"))
        self.assertEqual(self.cache("Dreams")["ai_review"]["judged_by"], "stay")

    def test_the_review_is_made_once_saved_on_numbers_and_reused(self):
        self.assertTrue(ds.ensure_current_review("Dreams"))
        self.assertEqual(self.cache("Dreams")["ai_review"]["suggestions"], ["more corridors"])
        self.assertFalse(ds.ensure_current_review("Dreams"))       # no second call
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(ds._project_performance("Dreams")["review"]["summary"], "Eerie ones keep viewers.")
        self.assertTrue(ds._project_performance("Dreams")["review_current"])

    def test_after_a_refresh_it_is_made_again(self):
        ds.ensure_current_review("Dreams")
        cache = self.cache("Dreams")
        cache["fetched_at"] = "2999-01-01T00:00:00"
        ya.save_cache(_ROOT / "projects" / "Dreams" / "_data" / "youtube", cache)
        self.assertTrue(ds.ensure_current_review("Dreams"))
        self.assertEqual(len(self.calls), 2)

    def test_add_ideas_with_trends_uses_each_chosen_projects_review(self):
        payload = ds.build_concepts_request_payload("Dreams", 2, web_search_available=True,
                                                    use_trends=True, trend_projects=["Animals"])
        projects = payload["trend_context"]["projects"]
        self.assertEqual([p["project"] for p in projects], ["Dreams", "Animals"])
        self.assertTrue(all(p["review"]["suggestions"] == ["more corridors"] for p in projects))
        self.assertEqual(len(self.calls), 2)                        # one review each
        ds.build_concepts_request_payload("Dreams", 2, web_search_available=True,
                                          use_trends=True, trend_projects=["Animals"])
        self.assertEqual(len(self.calls), 2)                        # reused
        self.assertIn("stay_rate", payload["instructions"])

    def test_without_trends_no_review_is_made(self):
        ds.build_concepts_request_payload("Dreams", 2, web_search_available=True)
        self.assertEqual(self.calls, [])
        self.assertIsNone(self.cache("Dreams")["ai_review"])


class NumbersPageTest(unittest.TestCase):
    def test_the_review_card_says_whether_it_matches_the_numbers(self):
        self.assertIn("analyticsAiReviewHtml(a.ai_review, hasData, a.ai_review_current, a.judge_best_by)", PAGE)
        self.assertIn("The numbers were refreshed after it.", PAGE)
        self.assertIn("before the choice below existed", PAGE)   # a review saved before v1.10.4
        self.assertIn('"ai_review_current": youtube_analytics.review_is_current(cache, judge_by)', PAGE)
        self.assertIn('data-nb-judge="${v}"', PAGE)
        self.assertIn("('POST', '/api/youtube/judge-best-by'", PAGE)


if __name__ == "__main__":
    unittest.main()
