"""Set up from the channel: settings worked out from a channel's own videos.

Run from the repo root:  python -m unittest discover -s tests

A project can start from nothing but a channel link. The import keeps the
numbers the channel's titles already use ("Tale #12"); the setup page then
reads the videos for the video name, the days and time they go out and the
first number's date, drafts a premise from the best of them, and writes
none of it until the person approves it.
"""
import json
import shutil
import sys
import unittest
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _test_root import ROOT as _ROOT  # noqa: E402  (before dream_step, see there)

import dream_step as ds  # noqa: E402

PROJECT = "SetupTest"
PAGE = (Path(__file__).resolve().parent.parent / "_pipeline" / "web_ui.py").read_text(encoding="utf-8")


def setUpModule():
    # Windows has no time-zone database unless the tzdata package is
    # installed; Linux, where CI and the live tool run, has one.
    from zoneinfo import ZoneInfo
    try:
        ZoneInfo("Europe/Zurich")
    except Exception:
        raise unittest.SkipTest("no time-zone data here (pip install tzdata)")


def tearDownModule():
    shutil.rmtree(_ROOT, ignore_errors=True)


def video(vid, title, when, scheduled=False):
    status = {"privacyStatus": "private" if scheduled else "public"}
    if scheduled:
        status["publishAt"] = when
    return {"id": vid, "status": status, "snippet": {"title": title, "publishedAt": when, "tags": []}}


def daily(n, start=date(2026, 9, 1), hour_utc=13):
    """Entries for #1..#n, one a day at 15:00 Zurich (13:00 UTC in summer)."""
    return [{"number": i, "title": f"Tale #{i} Thing {i}",
             "when": f"{date.fromordinal(start.toordinal() + i - 1).isoformat()}T{hour_utc:02d}:00:00Z"}
            for i in range(1, n + 1)]


class ProjectCase(unittest.TestCase):
    def setUp(self):
        shutil.rmtree(_ROOT, ignore_errors=True)
        (_ROOT / "config").mkdir(parents=True)
        self.data = _ROOT / "projects" / PROJECT / "_data"
        (self.data / "youtube").mkdir(parents=True)
        (_ROOT / "config" / "config.json").write_text(json.dumps({
            "projects_root": str(_ROOT / "projects"),
            "ollama_url": "http://127.0.0.1:9", "comfyui_url": "http://127.0.0.1:9",
            "creative_model": "none", "vision_model": "none"}), encoding="utf-8")
        self.write_template({"channel_handle": "@chan", "episode_label": "Video", "kind": "manage",
                             "credit_dream_pipeline": False,
                             "schedule": {"enabled": False, "anchor_number": 1, "anchor_date": "",
                                          "days_of_week": [], "time_of_day_local": "00:00:00",
                                          "timezone": "Europe/Zurich"}})
        (self.data / "index.json").write_text("[]", encoding="utf-8")
        ds.resolve_project_globals(PROJECT)

    def write_template(self, t):
        (self.data / "youtube" / "upload_template.json").write_text(json.dumps(t), encoding="utf-8")

    def template(self):
        return json.loads((self.data / "youtube" / "upload_template.json").read_text(encoding="utf-8"))


class TitleNumberTest(unittest.TestCase):
    def test_the_word_most_titles_number_with(self):
        titles = ["Tale #1 A", "Tale #2 B", "Top #1 hits", "Tale #3 C"]
        self.assertEqual(ds.numbered_title_word(titles), "Tale")
        self.assertIsNone(ds.title_number("Top #1 hits", "Tale"))
        self.assertEqual(ds.title_number("Tale #12 Otter", "Tale"), 12)

    def test_no_word_when_few_titles_are_numbered(self):
        self.assertIsNone(ds.numbered_title_word(["Tale #1 A", "B", "C"]))


class ImportKeepsTitleNumbersTest(ProjectCase):
    def test_titled_numbers_are_kept_and_the_rest_follow_the_highest(self):
        channel = [video("V3", "Tale #3 Three", "2026-09-03T13:00:00Z"),
                   video("V1", "Tale #1 One", "2026-09-01T13:00:00Z"),
                   video("VX", "Behind the scenes", "2026-09-02T13:00:00Z"),
                   video("V7", "Tale #7 Seven", "2026-09-07T13:00:00Z")]
        plan = ds.import_channel_videos(write=True, fetch=lambda: channel)
        self.assertEqual([(p["number"], p["video_id"]) for p in plan["new"]],
                         [(1, "V1"), (3, "V3"), (7, "V7"), (8, "VX")])

    def test_a_number_already_taken_here_is_not_reused(self):
        (self.data / "spec_003.json").write_text("{}", encoding="utf-8")
        channel = [video("V3", "Tale #3 Three", "2026-09-03T13:00:00Z"),
                   video("V4", "Tale #4 Four", "2026-09-04T13:00:00Z")]
        plan = ds.import_channel_videos(write=False, fetch=lambda: channel)
        self.assertEqual(sorted((p["number"], p["video_id"]) for p in plan["new"]), [(4, "V4"), (5, "V3")])


class InferTest(unittest.TestCase):
    def test_a_daily_channel(self):
        out = ds.infer_channel_settings(daily(20), today=date(2026, 9, 15))
        f = out["fields"]
        self.assertEqual(f["episode_label"], "Tale")
        self.assertEqual(f["days_of_week"], list(ds.WEEKDAYS))
        self.assertEqual(f["time_of_day"], "15:00")
        self.assertEqual((f["anchor_number"], f["anchor_date"]), (1, "2026-09-01"))
        self.assertEqual((f["next_number"], f["next_date"]), (21, "2026-09-21"))
        self.assertIn("20 of 20", out["why"]["anchor"])

    def test_a_lapsed_schedule_restarts_at_the_next_number(self):
        # #1-#20 went out daily until 20 Sep; on 20 Dec #21's slot is long gone.
        out = ds.infer_channel_settings(daily(20), today=date(2026, 12, 20))
        self.assertEqual(out["fields"]["anchor_number"], 21)
        self.assertEqual(out["fields"]["anchor_date"], "2026-12-20")
        self.assertIn("starts the schedule again", out["why"]["anchor"])

    def test_today_is_skipped_once_its_time_has_gone(self):
        from datetime import datetime, timezone
        before = ds.infer_channel_settings(daily(20), now=datetime(2026, 12, 20, 13, 0, tzinfo=timezone.utc))
        after = ds.infer_channel_settings(daily(20), now=datetime(2026, 12, 20, 21, 0, tzinfo=timezone.utc))
        self.assertEqual(before["fields"]["anchor_date"], "2026-12-20")   # 14:00 Zurich, before 15:00
        self.assertEqual(after["fields"]["anchor_date"], "2026-12-21")

    def test_two_days_a_week(self):
        # Mondays and Thursdays from Mon 7 Sep 2026.
        days = [date(2026, 9, 7), date(2026, 9, 10), date(2026, 9, 14), date(2026, 9, 17), date(2026, 9, 21)]
        entries = [{"number": i + 1, "title": f"Ep #{i + 1} x", "when": f"{d.isoformat()}T16:30:00Z"}
                   for i, d in enumerate(days)]
        f = ds.infer_channel_settings(entries, today=date(2026, 9, 21))["fields"]
        self.assertEqual(f["days_of_week"], ["Monday", "Thursday"])
        self.assertEqual(f["time_of_day"], "18:30")
        self.assertEqual(f["anchor_date"], "2026-09-07")

    def test_an_irregular_channel_starts_at_the_next_number(self):
        entries = [{"number": n, "title": f"Clip {n}", "when": w} for n, w in (
            (1, "2026-09-01T13:00:00Z"), (2, "2026-09-09T09:00:00Z"), (3, "2026-10-20T13:00:00Z"))]
        out = ds.infer_channel_settings(entries, today=date(2026, 12, 20))
        f = out["fields"]
        self.assertEqual(f["episode_label"], "Video")
        self.assertEqual(f["anchor_number"], 4)
        self.assertGreaterEqual(f["anchor_date"], "2026-12-20")   # never in the past
        self.assertIn("first free day", out["why"]["anchor"])


class ProposalAndApplyTest(ProjectCase):
    def import_daily(self, n=10):
        channel = [video(f"V{i}", e["title"], e["when"]) for i, e in enumerate(daily(n))]
        ds.import_channel_videos(write=True, fetch=lambda: channel)
        ds.save_json(self.data / "youtube" / "channel.json", {"title": "Chat Animals"})

    def test_the_proposal_reads_only_what_is_here(self):
        self.import_daily()
        p = ds.channel_setup_proposal()
        self.assertEqual(p["imported"], 10)
        self.assertEqual(p["fields"]["name"], "Chat Animals")
        self.assertEqual(p["fields"]["episode_label"], "Tale")
        self.assertIsNone(p["draft"])
        self.assertEqual(self.template()["kind"], "manage")   # nothing written

    def test_a_name_given_on_the_form_is_kept(self):
        self.import_daily()
        ds.set_name_from_channel(False)
        p = ds.channel_setup_proposal()
        self.assertEqual(p["fields"]["name"], PROJECT)
        self.assertEqual(p["why"]["name"], "The name you gave it")

    def fields(self, **kw):
        f = {"name": PROJECT, "episode_label": "Tale", "make_videos": True, "anchor_number": 1,
             "anchor_date": "2026-09-01", "days_of_week": list(ds.WEEKDAYS), "time_of_day": "15:00",
             "credit_dream_pipeline": True, "premise": "Animals with human jobs.", "genre": "Comedy",
             "style1": "Documentary", "style2": ""}
        f.update(kw)
        return f

    def test_apply_switches_to_making_videos_with_the_schedule_and_premise(self):
        self.import_daily()
        ds.apply_channel_setup(self.fields())
        t = self.template()
        self.assertEqual((t["kind"], t["episode_label"], t["credit_dream_pipeline"]), ("make", "Tale", True))
        self.assertEqual(t["schedule"]["anchor_date"], "2026-09-01")
        self.assertEqual(t["schedule"]["time_of_day_local"], "15:00:00")
        self.assertTrue(t["schedule"]["enabled"])
        self.assertEqual(ds.creative_fields()["concept_directive"], "Animals with human jobs.")
        self.assertIn("applied_at", json.loads((self.data / "youtube" / "channel_setup.json").read_text(encoding="utf-8")))

    def test_only_the_name_and_label_when_not_making_videos(self):
        ds.apply_channel_setup(self.fields(make_videos=False, premise="", episode_label="Clip"))
        t = self.template()
        self.assertEqual((t["kind"], t["episode_label"]), ("manage", "Clip"))
        self.assertFalse(t["schedule"]["enabled"])

    def test_nothing_is_written_when_a_field_is_wrong(self):
        before = self.template()
        for bad in (self.fields(anchor_date="2026-09-01", days_of_week=["Monday"]),   # a Tuesday
                    self.fields(days_of_week=[]), self.fields(time_of_day="3pm"),
                    self.fields(premise=" "), self.fields(episode_label="Two words")):
            with self.assertRaises(ValueError):
                ds.apply_channel_setup(bad)
        self.assertEqual(self.template(), before)

    def test_a_new_name_renames_the_project_last(self):
        out = ds.apply_channel_setup(self.fields(name="Chat Animals"))
        self.assertEqual(out["name"], "Chat Animals")
        self.assertTrue((_ROOT / "projects" / "Chat Animals" / "_data" / "youtube" / "upload_template.json").exists())
        self.assertFalse((_ROOT / "projects" / PROJECT).exists())


class PremiseTest(ProjectCase):
    def setUp(self):
        super().setUp()
        videos = [{"video_id": f"V{i}", "title": f"Tale #{i} T{i}", "privacy_status": "public",
                   "views": 100, "stay_rate": i / 100, "tags": []} for i in range(1, 11)]
        ds.save_json(self.data / "youtube" / "analytics_cache.json", {"videos": videos})
        self.prompts = []
        self.real = ds._creative_completion

        def fake(prompt, retries=3, model=None):
            self.prompts.append(prompt)
            return {"premise": "Deadpan animals.", "whats_working": ["#10 holds viewers"],
                    "genre": "Comedy", "style1": "Mockumentary", "style2": ""}, []
        ds._creative_completion = fake

    def tearDown(self):
        ds._creative_completion = self.real

    def test_drafted_from_the_best_by_stay_rate_and_saved(self):
        d = ds.draft_channel_premise()
        self.assertEqual(d["premise"], "Deadpan animals.")
        self.assertTrue(d["best_by"].startswith("stay rate"))
        sent = self.prompts[0]
        self.assertLess(sent.index("Tale #10 T10"), sent.index("Tale #9 T9"))   # best first
        self.assertEqual(ds.channel_setup_proposal()["draft"]["premise"], "Deadpan animals.")

    def test_a_comment_revises_the_last_draft(self):
        ds.draft_channel_premise()
        ds.draft_channel_premise("shorter, and about birds")
        self.assertIn("shorter, and about birds", self.prompts[1])
        self.assertIn("Deadpan animals.", self.prompts[1])
        self.assertNotIn("change_requested\": \"", self.prompts[0])


class SetupPageTest(unittest.TestCase):
    def body(self, name):
        i = PAGE.index(f"function {name}(")
        return PAGE[i:PAGE.index("\n}\n", i)]

    def test_a_channel_project_asks_only_for_the_link_then_opens_setup(self):
        body = self.body("submitNewProject")
        self.assertIn("openChannelSetup()", body)
        self.assertIn("body.name = body.name || handle", body)
        self.assertIn("body.name_from_channel = !body.name", body)
        self.assertIn("Start a channel", PAGE)

    def test_settings_are_written_only_by_set_up_project(self):
        self.assertNotIn("channel-setup/apply", self.body("runChannelSetup"))
        self.assertIn("channel-setup/apply", self.body("applyChannelSetup"))

    def test_steps_run_in_order(self):
        order = [k for k, _ in (("connect", 0), ("import", 0), ("numbers", 0), ("premise", 0))]
        steps = PAGE[PAGE.index("const CS_STEPS = ["):PAGE.index("];", PAGE.index("const CS_STEPS = ["))]
        self.assertEqual([k for k in order], [k for k in order if f"'{k}'" in steps])
        self.assertLess(steps.index("'import'"), steps.index("'numbers'"))
        self.assertLess(steps.index("'numbers'"), steps.index("'premise'"))

    def test_a_set_up_channel_with_nothing_planned_points_to_its_videos(self):
        body = self.body("taleListEmptyHtml")
        self.assertIn("t.filter === 'todo'", body)
        self.assertIn('data-tl-filter="published"', body)

    def test_a_recorded_link_is_folded_away_and_an_imported_one_has_no_box(self):
        body = self.body("taleLinkHtml")
        self.assertIn("row.imported && row.youtube_id", body)
        self.assertIn("Change link", body)
        self.assertIn('row["imported"] = True', PAGE)
        # Saving replaces the whole box, not just the form inside <details>.
        self.assertIn("form.closest('.tp-link-wrap').outerHTML", PAGE)

    def test_every_setting_shows_why(self):
        body = self.body("channelSetupReviewHtml")
        for key in ("why.name", "why.episode_label", "why.anchor", "why.days_of_week", "why.time_of_day"):
            self.assertIn(key, body)


if __name__ == "__main__":
    unittest.main()
