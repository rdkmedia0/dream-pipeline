"""The Numbers page: stay rate, same-age views and medians with their counts.

Run from the repo root:  python -m unittest discover -s tests

Stay rate (engaged views / views) is the channel's main measure, so it is
fetched with the other per-video figures and leads the page. Tales are
compared on their first 7 and 30 days, and a window only counts once
YouTube's reporting covers all of it. Every figure is a median over public
videos, carries the number of videos behind it, and a group with fewer than
5 is marked as too few to compare.
"""
import shutil
import sys
import unittest
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _test_root import ROOT as _ROOT  # noqa: E402  (before dream_step, see there)

try:
    import youtube_analytics as ya  # noqa: E402
except ImportError:   # the google packages aren't installed here
    ya = None

PAGE = (Path(__file__).resolve().parent.parent / "_pipeline" / "web_ui.py").read_text(encoding="utf-8")
TODAY = date(2026, 12, 20)


def tearDownModule():
    shutil.rmtree(_ROOT, ignore_errors=True)


def vid(i, views, engaged=None, published="2026-11-01", privacy="public", tags=("comedy",), **extra):
    v = {"video_id": f"v{i}", "title": f"Tale #{i} Title {i}", "published_at": f"{published}T15:00:00Z",
         "privacy_status": privacy, "views": views, "likes": 1, "comments": 0, "tags": list(tags),
         "stay_rate": ya.stay_rate(engaged, views) if ya else None}
    v.update(extra)
    return v


@unittest.skipIf(ya is None, "google packages not installed")
class StayRateTest(unittest.TestCase):
    def test_stay_rate_is_engaged_over_views(self):
        self.assertEqual(ya.stay_rate(30, 100), 0.3)

    def test_unknown_stays_unknown_rather_than_zero(self):
        self.assertIsNone(ya.stay_rate(None, 100))
        self.assertIsNone(ya.stay_rate(5, 0))


@unittest.skipIf(ya is None, "google packages not installed")
class EarlyWindowTest(unittest.TestCase):
    def rows(self, start, days, views=10, engaged=3):
        return [{"day": date.fromordinal(start.toordinal() + i).isoformat(), "views": views, "engagedViews": engaged}
                for i in range(days)]

    def test_sums_only_the_days_inside_each_window(self):
        published = date(2026, 10, 1)
        out = ya.early_window_figures(self.rows(published, 40), published, TODAY)
        self.assertEqual(out["views_d7"], 70)
        self.assertEqual(out["views_d30"], 300)
        self.assertEqual(out["stay_d7"], 0.3)

    def test_a_window_not_fully_reported_is_left_out(self):
        # Published 10 days ago: day 7 is reported (lag 3), day 30 is not.
        published = date(2026, 12, 10)
        out = ya.early_window_figures(self.rows(published, 8), published, TODAY)
        self.assertIn("views_d7", out)
        self.assertNotIn("views_d30", out)
        # Published 8 days ago: day 7 is inside the 3-day reporting lag.
        published = date(2026, 12, 12)
        out = ya.early_window_figures(self.rows(published, 6), published, TODAY)
        self.assertEqual([k for k in out if k != "views_curve"], [])

    def test_the_curve_runs_day_by_day_and_stops_at_reported_days(self):
        published = date(2026, 10, 1)
        self.assertEqual(ya.early_window_figures(self.rows(published, 40), published, TODAY)["views_curve"],
                         [10 * (i + 1) for i in range(30)])
        # 10 days old: days 1-8 are reported (3-day lag), and a missing day adds nothing.
        published = date(2026, 12, 10)
        rows = [r for r in self.rows(published, 10) if r["day"] != "2026-12-12"]
        self.assertEqual(ya.early_window_figures(rows, published, TODAY)["views_curve"],
                         [10, 20, 20, 30, 40, 50, 60, 70])

    def test_no_engaged_views_means_no_stay_rate(self):
        published = date(2026, 10, 1)
        rows = [{"day": r["day"], "views": r["views"]} for r in self.rows(published, 30)]
        out = ya.early_window_figures(rows, published, TODAY)
        self.assertEqual(out["views_d7"], 70)
        self.assertIsNone(out["stay_d7"])


class _FakeReports:
    def __init__(self, refuse_engaged=False):
        self.calls = []
        self.refuse_engaged = refuse_engaged

    def reports(self):
        return self

    def query(self, **kw):
        self.calls.append(kw)
        self._kw = kw
        return self

    def execute(self):
        kw = self._kw
        if self.refuse_engaged and "engagedViews" in kw["metrics"]:
            raise RuntimeError("Unknown identifier (engagedViews) given in field parameters.metrics.")
        metrics = kw["metrics"].split(",")
        if kw.get("dimensions") == "day":
            return {"columnHeaders": [{"name": "day"}] + [{"name": m} for m in metrics],
                    "rows": [["2026-10-01"] + [5] * len(metrics)]}
        ids = kw["filters"][len("video=="):].split(",")
        return {"columnHeaders": [{"name": "video"}] + [{"name": m} for m in metrics],
                "rows": [[i] + [10] * len(metrics) for i in ids]}


@unittest.skipIf(ya is None, "google packages not installed")
class FetchTest(unittest.TestCase):
    def test_per_video_query_asks_for_engaged_views(self):
        client = _FakeReports()
        rows = ya._query_analytics_rows(client, ["a", "b"])
        self.assertIn("engagedViews", client.calls[0]["metrics"])
        self.assertEqual(rows["a"]["engagedViews"], 10)

    def test_an_account_without_engaged_views_still_refreshes(self):
        client = _FakeReports(refuse_engaged=True)
        rows = ya._query_analytics_rows(client, ["a"])
        self.assertNotIn("engagedViews", rows["a"])
        self.assertEqual(rows["a"]["views"], 10)

    def test_final_windows_are_reused_not_fetched_again(self):
        client = _FakeReports()
        old = {"video_id": "v1", "early_final": True, "views_d7": 70, "stay_d7": 0.3,
               "views_d30": 300, "stay_d30": 0.31, "views_curve": [10] * 30}
        videos = [{"video_id": "v1", "privacy_status": "public", "published_at": "2026-09-01T15:00:00Z"},
                  {"video_id": "v2", "privacy_status": "public", "published_at": "2026-12-15T15:00:00Z"},
                  {"video_id": "v3", "privacy_status": "private", "published_at": "2026-12-01T15:00:00Z"}]
        ya.fetch_early_figures(client, videos, [old], today=TODAY)
        self.assertEqual(videos[0]["views_d30"], 300)
        self.assertEqual([c["filters"] for c in client.calls], ["video==v2"])   # v1 reused, v3 not public
        self.assertFalse(videos[1]["early_final"])

    def test_figures_from_before_the_curve_are_fetched_once_more(self):
        client = _FakeReports()
        old = {"video_id": "v1", "early_final": True, "views_d7": 70, "stay_d7": 0.3,
               "views_d30": 300, "stay_d30": 0.31}
        videos = [{"video_id": "v1", "privacy_status": "public", "published_at": "2026-09-01T15:00:00Z"}]
        ya.fetch_early_figures(client, videos, [old], today=TODAY)
        self.assertEqual(len(client.calls), 1)
        self.assertIn("views_curve", videos[0])


@unittest.skipIf(ya is None, "google packages not installed")
class SummaryTest(unittest.TestCase):
    def summary(self, videos, numbers=None, workflows=None):
        return ya.build_numbers_summary(videos, numbers or {}, workflows or {}, today=TODAY)

    def test_medians_over_public_videos_only_with_counts(self):
        videos = [vid(1, 100, 30), vid(2, 1000, 500), vid(3, 50, 10),
                  vid(4, 0, None, privacy="private")]
        h = self.summary(videos)["headline"]
        self.assertEqual(h["count"], 3)
        self.assertEqual(h["views"], 100)              # median, not the mean of 383
        self.assertEqual(h["stay_rate"], 0.3)          # median of 0.2, 0.3, 0.5
        self.assertEqual(h["stay_rate_count"], 3)

    def test_stay_rate_leaves_out_videos_with_too_few_views(self):
        # 12 views with 9 staying reads 75%: too few people to say anything.
        videos = [vid(1, 100, 30), vid(2, 200, 60), vid(3, 12, 9), vid(4, 20, 18)]
        sm = self.summary(videos)
        self.assertEqual(sm["headline"]["stay_rate"], 0.3)
        self.assertEqual(sm["headline"]["stay_rate_count"], 2)
        self.assertEqual(sm["headline"]["count"], 4)   # still counted for views
        self.assertEqual(sm["stay_min_views"], 30)

    def test_a_group_with_few_trustworthy_stay_rates_is_not_ranked_by_it(self):
        # "otter": 5 videos, only one with enough views, staying 90%.
        videos = [vid(i, 10, 9, tags=("otter",)) for i in range(4)] + [vid(4, 100, 90, tags=("otter",))]
        videos += [vid(10 + i, 100, 30, tags=("pigeon",)) for i in range(5)]
        tags = self.summary(videos)["by_tag"]
        self.assertEqual([g["name"] for g in tags], ["pigeon", "otter"])
        self.assertFalse(tags[1]["stay_enough"])
        self.assertTrue(tags[0]["stay_enough"])

    def test_same_age_views_count_only_videos_that_have_them(self):
        videos = [vid(1, 100, 30, views_d7=40), vid(2, 90, 30, views_d7=60), vid(3, 5, 1)]
        h = self.summary(videos)["headline"]
        self.assertEqual(h["views_d7"], 50)
        self.assertEqual(h["views_d7_count"], 2)

    def test_small_groups_are_marked_and_sorted_last(self):
        videos = [vid(i, 100, 20, tags=("comedy", "otter" if i == 0 else "pigeon")) for i in range(6)]
        videos[0]["stay_rate"] = 0.9   # the lone otter video stays best
        tags = self.summary(videos)["by_tag"]
        names = [g["name"] for g in tags]
        self.assertEqual(names[-1], "otter")
        self.assertFalse(tags[-1]["enough"])
        self.assertTrue(tags[0]["enough"])

    def test_a_tag_on_nearly_every_video_is_left_out(self):
        videos = [vid(i, 100, 20, tags=("dream pipeline", "comedy" if i % 2 else "cute")) for i in range(10)]
        sm = self.summary(videos)
        self.assertNotIn("dream pipeline", [g["name"] for g in sm["by_tag"]])
        self.assertEqual(sm["left_out_tags"], ["dream pipeline"])

    def test_tale_number_from_the_index_else_the_title(self):
        videos = [vid(7, 10, 2), {**vid(8, 10, 2), "title": "No number here"}]
        tales = self.summary(videos, numbers={"v8": 108})["tales"]
        self.assertEqual([t["number"] for t in tales], [7, 108])

    def test_groups_by_workflow_from_the_index(self):
        videos = [vid(i, 100, 30) for i in range(3)]
        sm = self.summary(videos, workflows={"v0": "i2v", "v1": "i2v"})
        self.assertEqual([(g["name"], g["count"]) for g in sm["by_workflow"]], [("i2v", 2)])


class NumbersPageTest(unittest.TestCase):
    def body(self, name):
        i = PAGE.index(f"function {name}(")
        return PAGE[i:PAGE.index("\n}\n", i)]

    def test_page_leads_with_stay_rate_then_tales_then_groups(self):
        body = self.body("renderAnalyticsTab")
        order = [body.index(k) for k in ("numbersFreshHtml", "numbersTilesHtml", "numbersDailyHtml",
                                         "numbersTalesHtml", "'age'", "'scatter'", "'bynumber'",
                                         "numbersGroupsHtml", "analyticsAiReviewHtml")]
        self.assertEqual(order, sorted(order))
        self.assertIn("drawNumbersCharts()", body)   # drawn once the cards have a width
        self.assertLess(self.body("numbersTilesHtml").index("Stay rate"),
                        self.body("numbersTilesHtml").index("-day views"))

    def test_charts_leave_out_tales_with_too_few_views_to_trust(self):
        self.assertIn("NUMBERS_FEW_VIEWS", self.body("nbStayTales"))
        for name in ("nbDrawScatter", "nbDrawByNumber"):
            self.assertIn("nbStayTales(", self.body(name))

    def test_the_old_trend_controls_are_gone(self):
        for old in ("analyticsTrendHtml", "Compare with another", "Period type"):
            self.assertNotIn(old, PAGE)

    def test_no_averages_or_engagement_leaderboard_left(self):
        self.assertNotIn("Avg views", PAGE)
        self.assertNotIn("Best Engagement Rate", PAGE)

    def test_refresh_never_takes_the_trend_dates(self):
        # Refresh is the full refresh; the trend card's own Load takes a range.
        self.assertNotIn("analytics-range-from", self.body("refreshAnalytics"))
        self.assertIn("analytics-trend-range", self.body("loadAnalyticsRange"))

    def test_a_tale_opened_from_numbers_is_opened_by_the_tales_view(self):
        # Opening it straight away raced the Tales view's own reload, which
        # then opened the first Tale that needs you instead.
        self.assertIn("state.tales.want = n", self.body("openTaleFromNumbers"))
        self.assertNotIn("openTale(", self.body("openTaleFromNumbers"))
        self.assertIn("state.tales.want", self.body("renderTalesView"))
        self.assertIn("const waiting = state.tales.want && !want", self.body("renderTalesView"))
        self.assertIn("t.want", self.body("loadOlderTales"))
        # A number with no row (an early upload the project never had)
        # offers YouTube instead of quietly opening another Tale.
        self.assertIn("taleWantMissing", self.body("loadOlderTales"))
        self.assertIn("Open on YouTube", self.body("taleWantMissing"))

    def test_stale_numbers_are_flagged(self):
        self.assertIn("is-stale", self.body("numbersFreshHtml"))


if __name__ == "__main__":
    unittest.main()
