"""The Creative tab as one page with one Save (v1.12.0).

Run from the repo root:  python -m unittest discover -s tests

Until v1.12.0 the fields and the rules had a Save each, saving the fields
reloaded the page and lost rule edits, the rules draft needed the fields
saved first, and a finished render outside 18-30 s was thrown away as
broken, so a project set to 60 s could never render. Lengths now go up to
a whole film: a stronger GPU or a paid ComfyUI service can render them.
"""
import json
import shutil
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _test_root import ROOT as _ROOT  # noqa: E402  (before dream_step, see there)

import dream_step as ds  # noqa: E402
import generate_dream as gd  # noqa: E402
import web_ui  # noqa: E402

PROJECT = "CreativePageTest"
SOURCE = Path(web_ui.__file__).read_text(encoding="utf-8")
CSS = (Path(web_ui.__file__).parent / "static" / "app.css").read_text(encoding="utf-8")
KEYS = [key for key, _l, _h in ds.golden_rules_section_defs()]


def tearDownModule():
    shutil.rmtree(_ROOT, ignore_errors=True)


def js_function(name):
    start = SOURCE.index(f"function {name}(")
    end = SOURCE.find("\nfunction ", start + 1)
    return SOURCE[start:end]


class PageFixture(unittest.TestCase):
    def setUp(self):
        shutil.rmtree(_ROOT, ignore_errors=True)
        (_ROOT / "config").mkdir(parents=True)
        self.data = _ROOT / "projects" / PROJECT / "_data"
        self.data.mkdir(parents=True)
        (_ROOT / "config" / "config.json").write_text(json.dumps({
            "projects_root": str(_ROOT / "projects"), "creative_backend": "gemini",
            "ollama_url": "http://127.0.0.1:9", "comfyui_url": "http://127.0.0.1:9",
            "creative_model": "none", "vision_model": "none"}), encoding="utf-8")
        ds.resolve_project_globals(PROJECT)
        ds.save_creative_fields(PROJECT, "Comedy", "Look one", "Look two", 24, "512x896", "OLD-DIRECTIVE")
        ds.save_golden_rules_sections({KEYS[0]: "OLD-RULE"})

    def fields(self, **change):
        f = {"genre": "Drama", "styles": ["Look A", "Look B", "Look C"], "concept_directive": "Every idea has a cat.",
             "duration_s": 5400, "resolution": "1080x1920"}
        f.update(change)
        return f


class LengthAndSizeTest(unittest.TestCase):
    def test_lengths_go_past_a_minute_up_to_youtubes_limit(self):
        self.assertGreaterEqual(max(ds.DURATION_OPTIONS), 5400)
        for value, seconds in ((24, 24), ("5400", 5400), (43200, 43200), (60.0, 60)):
            self.assertEqual(ds.clean_duration_s(value), seconds)
        for bad in (0, 43201, 2.5, "", None, "ten"):
            with self.assertRaises(ValueError):
                ds.clean_duration_s(bad)

    def test_any_size_in_pixels(self):
        self.assertEqual(ds.clean_resolution("512x896"), "512x896")
        self.assertEqual(ds.clean_resolution(" 1440 × 2560 "), "1440x2560")
        for bad in ("big", "8x8", "10000x10", "", None):
            with self.assertRaises(ValueError):
                ds.clean_resolution(bad)

    def test_a_finished_video_is_judged_by_the_projects_length(self):
        self.assertEqual(gd.duration_band(24), (18, 30))
        self.assertEqual(gd.duration_band(5400), (4050, 6750))


class FinishedVideoTest(PageFixture):
    def probe(self, seconds):
        video = self.data / "out.mp4"
        video.write_bytes(b"x")
        container = mock.Mock(streams=[mock.Mock(type="video")], duration=int(seconds * 1_000_000))
        with mock.patch.object(gd.av, "open", return_value=container):
            return gd.ffprobe_check(video)

    def test_a_minute_long_video_passes_for_a_minute_long_project(self):
        with self.assertRaises(RuntimeError):
            self.probe(60)    # the project is 24 s
        ds.save_creative_fields(PROJECT, "Comedy", "Look one", "", 60, "512x896", "")
        self.assertEqual(self.probe(60), 60)


class SaveTest(PageFixture):
    def test_one_save_writes_the_fields_the_rules_and_the_weights(self):
        rules = {KEYS[0]: "NEW-RULE", KEYS[1]: "SECOND-RULE"}
        ds.save_creative_page(PROJECT, self.fields(), rules, {"first": 0.55, "middle": 0.7, "last": 0.9})
        cf = ds.creative_fields()
        self.assertEqual(cf["genre"], "Drama")
        self.assertEqual(cf["styles"], ["Look A", "Look B", "Look C"])
        self.assertEqual(cf["duration_s"], 5400)
        self.assertEqual(cf["resolution"], "1080x1920")
        self.assertEqual(cf["concept_directive"], "Every idea has a cat.")
        self.assertEqual(cf["guide_strengths"], {"first": 0.55, "middle": 0.7, "last": 0.9})
        self.assertIsNotNone(cf["saved_at"])
        self.assertEqual(ds.golden_rules_sections()[KEYS[1]], "SECOND-RULE")
        self.assertEqual(ds.project_render_settings(), (1080, 1920, 5400))

    def test_nothing_is_written_when_one_part_is_wrong(self):
        before = (self.data / "CREATIVE.md").read_text(encoding="utf-8")
        too_long = {KEYS[0]: "word " * (ds.GOLDEN_RULES_WORD_LIMIT + 1)}
        for fields, rules, weights in ((self.fields(), too_long, {}), (self.fields(genre=" "), {}, {}),
                                       (self.fields(styles=["", " "]), {}, {}), (self.fields(duration_s=0), {}, {}),
                                       (self.fields(resolution="big"), {}, {}), (self.fields(), {}, {"first": 1.5})):
            with self.assertRaises(ValueError):
                ds.save_creative_page(PROJECT, fields, rules, weights)
        self.assertEqual((self.data / "CREATIVE.md").read_text(encoding="utf-8"), before)
        self.assertEqual(ds.golden_rules_sections()[KEYS[0]], "OLD-RULE")
        self.assertFalse((self.data / "video_defaults.json").exists())

    def test_the_word_limit_counts_the_rules_not_their_headings(self):
        words = ds.GOLDEN_RULES_WORD_LIMIT // len(KEYS)
        ds.save_golden_rules_sections({key: "word " * words for key in KEYS})

    def test_the_ai_is_not_sent_the_weights(self):
        ds.save_creative_page(PROJECT, self.fields(), {KEYS[0]: "NEW-RULE"}, {"first": 0.55})
        for kind in ("ideas", "scripts"):
            text = ds.project_rules_text(kind)
            self.assertIn("Every idea has a cat.", text)
            self.assertNotIn("0.55", text)

    def test_the_chat_keeps_a_third_look(self):
        ds.save_creative_page(PROJECT, self.fields(), {}, {})
        ds._chat_save_creative_fields(style1="Look Z")
        self.assertEqual(ds.creative_fields()["styles"], ["Look Z", "Look B", "Look C"])

    def test_the_chat_hears_about_rules_over_the_limit(self):
        # It catches Exception; SystemExit, as raised until v1.12.0, got past it.
        with self.assertRaises(ValueError):
            ds._chat_save_golden_rules({KEYS[0]: "word " * (ds.GOLDEN_RULES_WORD_LIMIT + 1)})


class WeightsTest(PageFixture):
    def test_a_render_uses_the_tales_weights_over_the_projects(self):
        self.assertIsNone(ds.render_guide_strengths({}))
        self.assertEqual(ds.project_guide_strengths(), {"first": 0.4, "middle": 0.7, "last": 1.0})
        ds.save_creative_page(PROJECT, self.fields(), {}, {"first": 0.3, "middle": 0.6, "last": 0.9})
        self.assertEqual(ds.render_guide_strengths({}), {"first": 0.3, "middle": 0.6, "last": 0.9})
        # A Tale saves only the picture it changed.
        self.assertEqual(ds.render_guide_strengths({"fml2v_guide_strengths": {"middle": 0.8}}),
                         {"first": 0.3, "middle": 0.8, "last": 0.9})


class LongScriptTest(PageFixture):
    def test_a_two_hour_script_passes_the_format_check(self):
        ds.save_creative_fields(PROJECT, "Comedy", "Look one", "", 7200, "512x896", "")
        text = ds.script_format_text()
        self.assertIn("120:00", text)
        spec = {"title": "t", "premise": "p", "negative_prompt": "text", "description": "d",
                "tags": "a", "workflow": "fp8_t2v", "positive_prompt": text[text.index("[Scene Setup]:"):]}
        ds._validate_and_normalize_spec(4, spec)


class DraftTest(PageFixture):
    current = {"genre": "OLD-GENRE", "styles": ["OLD-LOOK"], "concept_directive": "KEEP-DIRECTIVE",
               "duration_s": 24, "sections": {KEYS[0]: "KEEP-RULE"}}
    answer = {"genre": "Drama", "styles": ["Look A", "Look B"], "concept_directive": "NEW-DIRECTIVE",
              "sections": {KEYS[0]: "NEW-RULE"}}

    def draft(self, parts):
        with mock.patch.object(ds, "_creative_completion", return_value=(self.answer, [])) as call:
            result = ds.draft_creative_page("Proud animals.", parts, self.current)
        return result, call.call_args[0][0]

    def test_one_call_fills_only_the_ticked_parts(self):
        result, prompt = self.draft(["channel"])
        self.assertEqual(result, {"genre": "Drama", "styles": ["Look A", "Look B"]})
        self.assertIn("Proud animals.", prompt)
        self.assertIn("KEEP-DIRECTIVE", prompt)
        self.assertIn("KEEP-RULE", prompt)
        self.assertNotIn("OLD-GENRE", prompt)   # a ticked part is drafted afresh
        self.assertNotIn("OLD-LOOK", prompt)

    def test_everything_at_once_and_nothing_written(self):
        before = (self.data / "CREATIVE.md").read_text(encoding="utf-8")
        result, prompt = self.draft(["channel", "directive", "rules"])
        self.assertEqual(result["concept_directive"], "NEW-DIRECTIVE")
        self.assertEqual(result["sections"][KEYS[0]], "NEW-RULE")
        self.assertEqual(set(result["sections"]), set(KEYS))
        self.assertNotIn("KEEP-DIRECTIVE", prompt)
        self.assertNotIn("OLD-RULE", prompt)    # the saved rules are not sent either
        self.assertEqual((self.data / "CREATIVE.md").read_text(encoding="utf-8"), before)
        self.assertEqual(ds.golden_rules_sections()[KEYS[0]], "OLD-RULE")

    def test_nothing_ticked(self):
        with self.assertRaises(ValueError):
            ds.draft_creative_page("x", [], self.current)


class PageApiTest(PageFixture):
    def test_the_page_loads_in_one_call(self):
        data = web_ui.h_creative_page_get({"project": [PROJECT]}, {})
        self.assertEqual(data["backend"], "gemini")
        self.assertEqual(data["max_duration_s"], ds.MAX_DURATION_S)
        self.assertEqual([d["key"] for d in data["section_defs"]], KEYS)
        self.assertTrue(all(d["uses"] for d in data["section_defs"]))
        self.assertEqual(data["sections"][KEYS[0]], "OLD-RULE")

    def test_one_save_route_and_no_old_ones(self):
        routes = set(web_ui.ROUTES)
        for route in (("GET", "/api/creative-page"), ("POST", "/api/creative-page"),
                      ("POST", "/api/creative-page/draft"), ("POST", "/api/golden-rules/discuss"),
                      ("GET", "/api/creative-fields"), ("GET", "/api/golden-rules")):
            self.assertIn(route, routes)
        for route in (("POST", "/api/creative-fields"), ("POST", "/api/golden-rules"),
                      ("POST", "/api/golden-rules/generate"), ("POST", "/api/creative-draft")):
            self.assertNotIn(route, routes)

    def test_save_answers_with_the_page(self):
        data = web_ui.h_creative_page_save({}, {"project": PROJECT, "fields": self.fields(),
                                                "sections": {KEYS[0]: "NEW-RULE"}, "guide_strengths": {}})
        self.assertEqual(data["duration_s"], 5400)
        self.assertEqual(data["sections"][KEYS[0]], "NEW-RULE")


class PageScriptTest(unittest.TestCase):
    def test_one_save_and_drafts_only_fill_the_form(self):
        self.assertEqual(SOURCE.count('data-cp="save"'), 1)
        for gone in ("saveGoldenRules(", "saveCreativeFields(", "generateCreativeDraft(", "/api/golden-rules/generate"):
            self.assertNotIn(gone, SOURCE)
        self.assertNotIn("api('POST'", js_function("applyCreativeDraft"))
        self.assertNotIn("/api/golden-rules'", js_function("goldenRulesReviewModal"))

    def test_lengths_have_custom_and_long_lengths_a_note(self):
        page = js_function("creativePageHtml")
        self.assertIn('value="custom"', page)
        self.assertIn("unit('h', 'h'", page)   # hours, minutes and seconds boxes
        self.assertIn("cp-long-note", page)

    def test_leaving_with_changes_asks_first(self):
        self.assertIn("creativePageChanges()", js_function("leaveTaleOk"))
        self.assertIn("beforeunload", SOURCE)

    def test_a_new_projects_setup_lets_go_of_it(self):
        self.assertIn("state.pendingNewProject = null", js_function("finishCreativeSetup"))
        self.assertNotIn("pendingNewProject", js_function("goldenRulesReviewModal"))

    def test_only_an_error_is_red_in_the_ai_chats(self):
        # A clean-up made every bubble red, in the rules check and the
        # video review alike (1f8e96a).
        bubble = js_function("feedbackChatLogHtml")
        self.assertNotIn('class="text-danger chat-msg', bubble)
        self.assertIn("msg.isError ? ' text-danger' : ''", bubble)

    def test_phone(self):
        self.assertIn(".cp-bar { bottom: calc(var(--bar, 0px) + 8px)", CSS)
        self.assertIn(".cp-sheet-wrap { align-items: flex-end;", CSS)
        self.assertIn("font-size: 16px; }", CSS[CSS.index("/* 16 px text in a field, or the phone zooms in on it. */"):])


if __name__ == "__main__":
    unittest.main()
