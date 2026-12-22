"""Help on the Creative page, and the Publish page (v1.13.0).

Run from the repo root:  python -m unittest discover -s tests

Creative: each field has a ? that says what it does, which AI requests
get it, and what happens when it is empty, and a draft that leaves a
rule empty says why. Until then a rule said "leave it blank if it does
not apply" while the draft filled every one.

Publish: the videos ready to upload are a list to tick, each with the
date it goes out, with the gaps that have no approved video; the
settings are a page of their own with one Save. Until then it was a typed
number range under the whole upload template. The page's own JavaScript
is run under Node (skipped where Node is missing).
"""
import json
import re
import shutil
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _test_root import ROOT as _ROOT  # noqa: E402  (before dream_step, see there)

import dream_step as ds  # noqa: E402
import web_ui  # noqa: E402

PROJECT = "PublishPageTest"
SOURCE = Path(web_ui.__file__).read_text(encoding="utf-8")
SECTIONS = json.loads((Path(web_ui.__file__).parent / "golden_rules_sections.json").read_text(encoding="utf-8"))
KEYS = [key for key, _l, _h in ds.golden_rules_section_defs()]


def tearDownModule():
    shutil.rmtree(_ROOT, ignore_errors=True)


def js_function(name):
    """One top-level function of the page, up to its closing brace."""
    m = re.search(rf"^(async )?function {name}\(", SOURCE, re.M)
    return SOURCE[m.start():SOURCE.index("\n}\n", m.start()) + 3]


def js_const(name):
    m = re.search(rf"^const {name} = ", SOURCE, re.M)
    return SOURCE[m.start():SOURCE.index(";\n", m.start()) + 2]


def run_js(functions, consts, setup, expr):
    code = ("const esc = s => String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;');\n"
            + "".join(js_const(c) for c in consts) + "".join(js_function(f) for f in functions)
            + setup + f"\nconsole.log(JSON.stringify({expr}));")
    out = subprocess.run(["node", "-e", code], capture_output=True, text=True, timeout=30)
    if out.returncode:
        raise AssertionError(out.stderr)
    return json.loads(out.stdout)


EVERY_DAY = {"enabled": True, "anchor_number": 1, "anchor_date": "2026-09-01", "time_of_day_local": "15:00:00",
             "timezone": "Europe/Zurich",
             "days_of_week": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]}


class CreativeHelpTest(unittest.TestCase):
    def setUp(self):
        shutil.rmtree(_ROOT, ignore_errors=True)
        (_ROOT / "config").mkdir(parents=True)
        (_ROOT / "projects" / PROJECT / "_data").mkdir(parents=True)
        (_ROOT / "config" / "config.json").write_text(json.dumps({
            "projects_root": str(_ROOT / "projects"), "creative_backend": "gemini",
            "ollama_url": "http://127.0.0.1:9", "comfyui_url": "http://127.0.0.1:9",
            "creative_model": "none", "vision_model": "none"}), encoding="utf-8")
        ds.resolve_project_globals(PROJECT)

    def test_a_rule_says_what_it_is_for_not_to_leave_it_blank(self):
        for s in SECTIONS:
            self.assertNotIn("blank", s["hint"].lower(), s["key"])
            self.assertLess(len(s["hint"].split()), 25, s["key"])
        self.assertNotIn("Leave it blank if it does not apply", SOURCE)

    def test_only_an_empty_negative_baseline_means_more_than_nothing_sent(self):
        self.assertEqual(list(ds.golden_rules_section_if_empty()), ["negative_prompt_baseline"])
        defs = {d["key"]: d for d in web_ui.h_creative_page_get({"project": [PROJECT]}, {})["section_defs"]}
        self.assertIn("from scratch", defs["negative_prompt_baseline"]["if_empty"])
        self.assertEqual(defs["dialogue_audio"]["if_empty"], "")

    def test_a_draft_may_leave_a_rule_empty_and_says_why(self):
        answer = {"sections": {KEYS[0]: "A rule.", KEYS[1]: "", KEYS[2]: ""},
                  "empty_reasons": {KEYS[0]: "Not empty, so no reason.", KEYS[1]: "No one speaks on this channel."}}
        with mock.patch.object(ds, "_creative_completion", return_value=(answer, [])) as call:
            draft = ds.draft_creative_page("Silent cats.", ["rules"], {})
        self.assertIn('"empty_reasons"', call.call_args[0][0])
        # Only an empty rule has a reason; an empty one without a reason is
        # a missing answer, and the page keeps its text.
        self.assertEqual(draft["empty_reasons"], {KEYS[1]: "No one speaks on this channel."})
        self.assertEqual(draft["sections"][KEYS[1]], "")

    def test_the_page_clears_a_rule_only_when_the_draft_says_why(self):
        apply = js_function("applyCreativeDraft")
        self.assertIn("else if (reason) { ta.value = ''; creativePage.emptyReasons[key] = reason; }", apply)
        self.assertIn("if (text) ta.value = text;", apply)

    @unittest.skipUnless(shutil.which("node"), "needs Node")
    def test_each_rules_help_says_which_requests_get_it(self):
        consts = ["CP_USES"]
        tip = lambda d: run_js(["cpRuleTip"], consts, "", f"cpRuleTip({json.dumps(d)})")
        self.assertEqual(tip({"hint": "Who speaks.", "uses": ["scripts"]}), "Who speaks. Sent with scripts.")
        self.assertEqual(tip({"hint": "Tone.", "uses": ["scripts", "ideas"]}), "Tone. Sent with ideas and scripts.")
        self.assertEqual(tip({"hint": "Looks.", "uses": ["pictures", "scripts", "ideas"]}),
                         "Looks. Sent with ideas, scripts and picture descriptions.")
        self.assertEqual(tip({"hint": "Words.", "uses": ["scripts"], "if_empty": "If empty, X."}),
                         "Words. Sent with scripts. If empty, X.")

    @unittest.skipUnless(shutil.which("node"), "needs Node")
    def test_a_closed_rule_says_why_it_is_empty(self):
        setup = "const creativePage = { emptyReasons: { b: 'No one speaks.' } };"
        p = lambda k, t: run_js(["cpRulePreview"], [], setup, f"cpRulePreview({json.dumps(k)}, {json.dumps(t)})")
        self.assertEqual(p("a", "Some rule"), {"text": "Some rule", "cls": ""})
        self.assertEqual(p("a", "  "), {"text": "Empty, so nothing is sent.", "cls": "is-empty"})
        self.assertEqual(p("b", ""), {"text": "Left empty by the draft: No one speaks.", "cls": "is-reason"})

    def test_every_field_has_help_and_a_new_project_is_told_how_the_page_works(self):
        page = js_function("creativePageHtml")
        for key in ("genre", "looks", "directive", "length", "size", "weights"):
            self.assertIn(f"cpQ('{key}'", page)
            self.assertIn(f"cpTip('{key}', CP_TIPS.{key})", page)
        self.assertIn("How this page works", page)
        self.assertIn("creativePage.onboarding ? `<section class=\"cp-card cp-how\"", page)
        self.assertIn('<span class="cp-optional">Optional</span>', page)
        # A button inside <summary> would be a button inside a button.
        rule = js_function("cpRuleHtml")
        self.assertLess(rule.index("</details>"), rule.index("cpQ("))


@unittest.skipUnless(shutil.which("node"), "needs Node")
class PublishListTest(unittest.TestCase):
    FUNCS = ["taleVideo", "pbItems"]

    def items(self, videos, uploaded):
        setup = (f"const state = {{ videos: {json.dumps(videos)}, status: {{ uploaded: {json.dumps(uploaded)} }} }};")
        return run_js(self.FUNCS, [], setup, "pbItems()")

    def test_ready_videos_with_the_gaps_between_them(self):
        # As ChatAiMals on 22 Dec: #1-140 on YouTube, 8 approved, #150
        # rendered and waiting to be watched, the rest not rendered.
        vid = lambda n, where: {"number": n, "video_file": f"{n}.mp4", "location": where}
        videos = [vid(n, "reviewed") for n in (141, 142, 143, 144, 145, 146, 149, 159)] + [vid(150, "active")]
        videos += [vid(130, "reviewed")]   # on YouTube already: not listed
        r = self.items(videos, list(range(1, 141)))
        self.assertEqual(r["ready"], [141, 142, 143, 144, 145, 146, 149, 159])
        self.assertEqual((r["start"], r["last"]), (141, 159))
        shape = [it["n"] if it["kind"] == "tale" else (it["why"], it["from"], it["to"]) for it in r["items"]]
        self.assertEqual(shape, [141, 142, 143, 144, 145, 146, ("none", 147, 148), 149, ("watch", 150, 150),
                                 ("none", 151, 158), 159])

    def test_a_gap_before_the_first_ready_video_is_shown(self):
        vid = {"number": 12, "video_file": "12.mp4", "location": "reviewed"}
        r = self.items([vid], list(range(1, 10)))
        self.assertEqual([it.get("from", it.get("n")) for it in r["items"]], [10, 12])

    def test_a_re_render_waiting_to_be_watched_is_not_ready(self):
        videos = [{"number": 5, "video_file": "a.mp4", "location": "reviewed"},
                  {"number": 5, "video_file": "b.mp4", "location": "active"}]
        r = self.items(videos, [1, 2, 3, 4])
        self.assertEqual(r["ready"], [])
        self.assertEqual(r["items"], [])

    def test_nothing_uploaded_starts_at_the_first_ready_video(self):
        r = self.items([{"number": 3, "video_file": "3.mp4", "location": "reviewed"}], [])
        self.assertEqual((r["start"], r["items"]), (3, [{"kind": "tale", "n": 3}]))


@unittest.skipUnless(shutil.which("node"), "needs Node")
class PublishScheduleTest(unittest.TestCase):
    def date(self, sch, n):
        return run_js(["scheduleDate"], [], "", f"(d => d && d.toISOString().slice(0, 10))(scheduleDate({json.dumps(sch)}, {n}))")

    def test_dates_count_from_the_anchor_on_the_chosen_days(self):
        self.assertEqual(self.date(EVERY_DAY, 1), "2026-09-01")
        self.assertEqual(self.date(EVERY_DAY, 141), "2027-01-19")
        mon_thu = {**EVERY_DAY, "anchor_date": "2026-08-31", "days_of_week": ["Monday", "Thursday"]}
        self.assertEqual([self.date(mon_thu, n) for n in (1, 2, 3)], ["2026-08-31", "2026-09-03", "2026-09-07"])

    def test_no_date_without_a_usable_schedule(self):
        self.assertIsNone(self.date({**EVERY_DAY, "enabled": False}, 5))
        self.assertIsNone(self.date({**EVERY_DAY, "days_of_week": ["Funday"]}, 5))
        self.assertIsNone(self.date({**EVERY_DAY, "anchor_number": 10}, 5))

    def test_scheduled_means_its_moment_is_still_ahead_by_the_schedules_clock(self):
        funcs = ["scheduleDate", "talePublishDate", "pbSchedule", "pbTime", "pbStillAhead"]
        setup = (f"const sch = {json.dumps(EVERY_DAY)};"
                 "const publishPage = { template: { schedule: sch }, rows: [] };"
                 "const state = { schedule: sch, scheduleCache: {} };")
        # 22 Dec 2026, 14:30 UTC is 15:30 in Zurich: #113 (that day) is out.
        ahead = lambda n, now: run_js(funcs, [], setup, f"pbStillAhead({n}, new Date('{now}'))")
        self.assertFalse(ahead(113, "2026-12-22T14:30:00Z"))
        self.assertTrue(ahead(113, "2026-12-22T13:30:00Z"))   # 14:30 in Zurich
        self.assertTrue(ahead(114, "2026-12-22T14:30:00Z"))
        self.assertFalse(ahead(20, "2026-12-22T14:30:00Z"))

    def test_settings_rows_say_the_schedule_in_words(self):
        funcs = ["pbTime", "pbSchedule", "pbScheduleLine"]
        setup = "const publishPage = {}; " + js_const("PB_DAYS")
        line = lambda t: run_js(funcs, [], setup, f"pbScheduleLine({json.dumps(t)})")
        self.assertEqual(line({"schedule": EVERY_DAY}), "Every day at 15:00, Zurich time")
        week = {**EVERY_DAY, "days_of_week": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"],
                "timezone": "America/New_York"}
        self.assertEqual(line({"schedule": week}), "Weekdays at 15:00, New York time")
        two = {**EVERY_DAY, "days_of_week": ["Thursday", "monday"]}
        self.assertEqual(line({"schedule": two}), "Mon, Thu at 15:00, Zurich time")
        self.assertEqual(line({"schedule": {**EVERY_DAY, "enabled": False}, "privacy_status": "unlisted"}),
                         "Off. Videos go up unlisted at once")

    def test_save_is_held_back_until_the_schedule_is_whole(self):
        problem = lambda **f: run_js(["pbsProblem"], [], "", f"pbsProblem({json.dumps(f)})")
        good = dict(channel_handle="@x", episode_label="Tale", schedule_enabled=True, schedule_days="Monday",
                    schedule_time_of_day="15:00:00", schedule_anchor_number="1", schedule_anchor_date="2026-09-01",
                    schedule_timezone="Europe/Zurich")
        self.assertEqual(problem(**good), "")
        self.assertEqual(problem(**{**good, "schedule_days": ""}), "Pick at least one day.")
        self.assertEqual(problem(**{**good, "schedule_anchor_number": "0"}), "The number it counts from must be 1 or more.")
        self.assertEqual(problem(**{**good, "channel_handle": ""}), "Add the channel handle.")
        self.assertEqual(problem(**{**good, "schedule_enabled": False, "schedule_days": ""}), "")


class PublishScriptTest(unittest.TestCase):
    def test_the_typed_range_and_the_long_template_form_are_gone(self):
        for gone in ('id="upload-numbers"', 'id="upload-reschedule"', "function uploadTemplateSection(",
                     "function saveUploadTemplate(", "function submitUpload(", "function submitUpdateMetadata("):
            self.assertNotIn(gone, SOURCE)

    def test_a_save_keeps_what_the_page_does_not_show(self):
        # write_upload_template resets embeddable and license when they are not sent.
        collect = js_function("pbCollect")
        self.assertIn("embeddable: t.embeddable !== false", collect)
        self.assertIn("license: t.license || 'youtube'", collect)
        self.assertEqual(SOURCE.count("api('POST', '/api/upload-template'"), 1)

    def test_upload_and_update_ask_first_and_use_the_old_flows(self):
        upload = js_function("pbConfirmUpload")
        self.assertLess(upload.index("await pbSheet("), upload.index("runUploadNumbers("))
        update = js_function("pbChooseAndUpdate")
        self.assertLess(update.index("await pbSheet("), update.index("/api/upload/update-metadata"))
        self.assertIn("reschedule: move", update)

    def test_leaving_unsaved_settings_asks_first(self):
        self.assertIn("publishSettingsChanges()", js_function("leaveTaleOk"))
        self.assertIn("publishSettingsChanges()", js_function("pbBack"))

    def test_each_settings_row_opens_its_own_part(self):
        # v1.13.1: every row opened the same page at its top (user, 22 Dec).
        main = js_function("publishMainHtml")
        settings = js_function("publishSettingsHtml")
        sections = dict(re.findall(r"(\w+): '(pb-h-\w+)'", js_const("PB_SECTIONS")))
        self.assertEqual(set(sections), {"channel", "schedule", "details", "description"})
        for section, heading in sections.items():
            self.assertIn(f"setRow('{section}'", main)
            self.assertIn(f'id="{heading}"', settings)
        self.assertIn("pbOpenSettings(b.dataset.section)", js_function("wirePublish"))
        self.assertIn("pbShowSection(section)", js_function("pbOpenSettings"))
        self.assertIn("scrollIntoView({ block: 'start' })", js_function("pbShowSection"))

    def test_the_way_back_stays_in_view_and_returns_to_where_publish_was(self):
        self.assertIn('<div class="pb-backbar"><button type="button" class="pb-back" data-pb="back">',
                      js_function("publishSettingsHtml"))
        css = (Path(web_ui.__file__).parent / "static" / "app.css").read_text(encoding="utf-8")
        bar = css[css.index(".pb-backbar {"):]
        self.assertIn("position: sticky; top: var(--app-head, 0px);", bar[:bar.index("}")])
        self.assertIn("setProperty('--app-head'", SOURCE)
        self.assertIn("publishPage.mainScroll = window.scrollY", js_function("pbOpenSettings"))
        self.assertIn("window.scrollTo(0, publishPage.mainScroll || 0)", js_function("pbBack"))

    def test_reconnect_from_the_header_opens_the_settings(self):
        self.assertIn("state.connectOnLoad || publishPage.error", js_function("loadUploadTab"))
        self.assertIn("publishPage.view = 'settings'", js_function("startConnectProjectChannel"))


if __name__ == "__main__":
    unittest.main()
