"""Fixes from the live flow review of 2026-12-21 (docs/reviews/).

Run from the repo root:  python -m unittest discover -s tests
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

PROJECT = "ReviewFixesTest"
PAGE = web_ui.INDEX_HTML
CSS = (Path(web_ui.__file__).parent / "static" / "app.css").read_text(encoding="utf-8")


def tearDownModule():
    shutil.rmtree(_ROOT, ignore_errors=True)


class IdeasTest(unittest.TestCase):
    def setUp(self):
        shutil.rmtree(_ROOT, ignore_errors=True)
        (_ROOT / "config").mkdir(parents=True)
        (_ROOT / "projects" / PROJECT / "_data").mkdir(parents=True)
        (_ROOT / "config" / "config.json").write_text(json.dumps({
            "projects_root": str(_ROOT / "projects"),
            "ollama_url": "http://127.0.0.1:9", "comfyui_url": "http://127.0.0.1:9",
            "creative_model": "none", "vision_model": "none"}), encoding="utf-8")
        ds.resolve_project_globals(PROJECT)
        ds.commit_concepts_response(PROJECT, 2, [
            {"title": "Bungee Tongue Strike", "idea": "A chameleon's tongue slingshots him", "line": "Boing."},
            {"title": "The Quote", "idea": "A line in quotes", "line": '"No matter what."'}])

    def test_the_line_is_quoted_once(self):
        raw = next(e["raw"] for e in ds.list_concept_entries() if e["number"] == 2)
        self.assertTrue(raw.endswith('. "No matter what."'), raw)

    def test_a_removed_idea_is_not_asked_for_again(self):
        ds.remove_concept_entries([1])
        self.assertEqual(len(ds.turned_down_ideas()), 1)
        self.assertIn("Bungee Tongue Strike", ds.turned_down_ideas()[0])
        payload = ds.build_concepts_request_payload(PROJECT, 1, web_search_available=False)
        self.assertEqual(payload["numbers"], [1])    # the empty slot is filled first
        self.assertTrue(any("Bungee Tongue Strike" in t for t in payload["replacing"]))
        self.assertIn("turned down", payload["instructions"])

    def test_a_rewritten_idea_is_remembered_too(self):
        ds.commit_concepts_response(PROJECT, 1, [{"title": "New", "idea": "Other", "line": "Hi."}], numbers=[2])
        self.assertTrue(any("The Quote" in t for t in ds.turned_down_ideas()))


class PageTest(unittest.TestCase):
    def test_clear_says_what_it_does(self):
        self.assertIn('>Clear script</button>', PAGE)
        self.assertIn('title="Deletes the script. The idea stays."', PAGE)
        self.assertNotIn("Empties the title, idea, script and tags", PAGE)

    def test_empty_slots_offer_no_script(self):
        self.assertIn("function writableNumbers()", PAGE)
        self.assertIn("empty: '',", PAGE)
        self.assertIn("page.classList.toggle('tp-empty-slot', taleStage(row) === 'empty')", PAGE)
        self.assertIn("#tale-page.tp-empty-slot .mf-actions, #tale-page.tp-empty-slot .mf-actions > * { display: none; }", CSS)

    def test_select_shows_for_a_single_idea(self):
        self.assertIn("rows.length > (writing ? 0 : 1)", PAGE)

    def test_ideas_refresh_the_plan_and_start_at_the_empty_slots(self):
        self.assertIn("await reloadTalesRows();", PAGE)
        self.assertIn('value="${empty || 5}"', PAGE)
        self.assertIn("go.disabled = true", PAGE)
        self.assertNotIn("CREATIVE.md for tone", PAGE)

    def test_renders_have_a_status_bar_and_lock_their_buttons(self):
        self.assertIn("function renderBarFrom(jobs)", PAGE)
        self.assertIn("if (rendering) { renderBarFrom(jobs); setRenderBusy(active.length > 0); }", PAGE)
        self.assertIn("j.kind === 'generate' || j.kind === 'rework'", PAGE)

    def test_the_review_page_uses_the_project_word(self):
        self.assertIn("--unit-label", PAGE)
        self.assertIn('content: var(--unit-label, "Tale #") attr(data-number)', CSS)
        self.assertNotIn("${rows.length} Tales:", PAGE)

    def test_projects_page_shows_where_you_came_from(self):
        self.assertIn("p === state.cameFrom ? ' selected' : ''", PAGE)
        self.assertIn('id="project-back"', PAGE)


class ScriptChecksTest(unittest.TestCase):
    """ChatAiMals scripts failed every try (review 2026-12-21): a dung
    beetle's "mandibles" weren't a mouth, and a near-miss header was
    'missing'."""

    BEATS = ("[Scene Setup]: A dung beetle on a dune at dusk.\n\n"
             "{timeline}\n"
             "00:00-00:04:\n- Video: The beetle's mandibles click open as it shouts.\n"
             "- Audio: Voice A [Beetle]: \"Star map loaded, baby!\"\n"
             "00:04-00:08:\n- Video: Its jaws snap shut as the ball rolls away.\n"
             "- Audio: Voice A [Beetle]: \"Wait. Wrong galaxy.\"\n")

    def setUp(self):
        shutil.rmtree(_ROOT, ignore_errors=True)
        (_ROOT / "config").mkdir(parents=True)
        self.data = _ROOT / "projects" / PROJECT / "_data"
        self.data.mkdir(parents=True)
        (_ROOT / "config" / "config.json").write_text(json.dumps({
            "projects_root": str(_ROOT / "projects"),
            "ollama_url": "http://127.0.0.1:9", "comfyui_url": "http://127.0.0.1:9",
            "creative_model": "none", "vision_model": "none"}), encoding="utf-8")
        ds.resolve_project_globals(PROJECT)
        path = ds._project_golden_rules_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("Dialogue beats show the beak/mouth moving.\n", encoding="utf-8")

    def spec(self, timeline="[Timeline & Audio Sync]:"):
        return {"title": "Star Map", "premise": "p", "negative_prompt": "text", "description": "d",
                "tags": "a", "workflow": "fp8_t2v", "positive_prompt": self.BEATS.format(timeline=timeline)}

    def test_mandibles_and_jaws_count_as_the_mouth(self):
        ds._validate_and_normalize_spec(201, self.spec())   # raised before: no "mouth"

    def test_the_rule_still_holds_without_any_mouth(self):
        spec = self.spec()
        spec["positive_prompt"] = spec["positive_prompt"].replace("mandibles click open", "eyes widen") \
            .replace("jaws snap shut", "legs shake")
        with self.assertRaises(SystemExit) as e:
            ds._validate_and_normalize_spec(201, spec)
        self.assertIn("beak, bill, jaws, mandibles", str(e.exception))

    def test_a_near_miss_header_is_written_right(self):
        for near in ("**Timeline and Audio Sync:**", "[Timeline & Audio Sync]", "Timeline & Audio Sync:"):
            spec = ds._validate_and_normalize_spec(202, self.spec(near))
            self.assertIn("[Timeline & Audio Sync]:\n00:00-00:04:", spec["positive_prompt"], near)

    def test_each_attempt_is_recorded(self):
        ds.record_script_check(201, 1, SystemExit("[dream_step] no mouth"))
        ds.record_script_check(201, 2, None)
        checks = ds.script_checks()
        self.assertEqual([(c["number"], c["attempt"], c["ok"], c["error"]) for c in checks],
                         [(201, 1, False, "no mouth"), (201, 2, True, None)])
        self.assertEqual(web_ui.h_script_checks({"project": [PROJECT]}, {})["checks"], checks)


class UnquotedLinesTest(ScriptChecksTest):
    """ChatAiMals' rules say spoken lines go WITHOUT quote marks; the check
    counted only quoted ones, so #201-202 failed every try (22 Dec 2026).
    Runs ScriptChecksTest's own tests too, with the quotes taken out."""

    BEATS = ScriptChecksTest.BEATS.replace('"', "")

    def test_an_empty_voice_tag_is_not_a_line(self):
        spec = self.spec()
        spec["positive_prompt"] = spec["positive_prompt"].replace("Star map loaded, baby!", "") \
            .replace("Wait. Wrong galaxy.", "")
        with self.assertRaises(SystemExit) as e:
            ds._validate_and_normalize_spec(201, spec)
        self.assertIn("only 0/2 beats contain a spoken line", str(e.exception))

    def test_a_beat_with_no_voice_and_no_quotes_is_silent(self):
        self.assertFalse(ds.has_spoken_line("- Video: Waves.\n- Audio: Soft waves, no voice at all.\n"))
        self.assertFalse(ds.has_spoken_line("- Audio: It's quiet, don't move.\n"))

    def test_the_example_passes_every_check_it_is_shown_with(self):
        spec = self.spec()
        spec["positive_prompt"] = ds.BEAT_FORMAT_EXAMPLE
        ds._validate_and_normalize_spec(201, spec)
        self.assertNotIn('"', ds.BEAT_FORMAT_EXAMPLE)

    def test_the_writer_is_not_asked_for_quotes(self):
        self.assertNotIn("quoted", ds.SPEC_SCHEMA_HINT["positive_prompt"])
        self.assertNotIn("quoted", ds.CHAT_TOOL_BRIEFING)


class NegativeTermsTest(unittest.TestCase):
    """Dream #96 had burned-in subtitles: its negative prompt had no
    "subtitles" or "text overlay" (review 2026-12-21)."""

    def test_missing_terms_are_added_in_front(self):
        self.assertEqual(ds.ensure_negative_terms("cartoon, blurry, deformed lips"),
                         "text overlay, subtitles, cartoon, blurry, deformed lips")

    def test_a_negative_that_mentions_text_is_kept_as_written(self):
        for neg in ("blurry, text", "morphing, text, watermark", "blurry image,text overlay,subtitles"):
            self.assertEqual(ds.ensure_negative_terms(neg), neg)

if __name__ == "__main__":
    unittest.main()
