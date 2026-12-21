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


if __name__ == "__main__":
    unittest.main()
