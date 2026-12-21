"""Research & add ideas on a project set up from a channel.

Run from the repo root:  python -m unittest discover -s tests

The case behind it: DreamCatchAi was set up from its channel, so its 91
imported videos are #1..#91 and its concepts.md was empty. New ideas were
numbered from the concept list alone, landed on #1..#5, showed as used
and never reached the Ideas list. They also came back as "A Barn Owl
Insomniac Archivist", because the request always asked for an animal and
a job, ChatAiMals' own format.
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

PROJECT = "ConceptsTest"


def tearDownModule():
    shutil.rmtree(_ROOT, ignore_errors=True)


class ImportedChannelTest(unittest.TestCase):
    """Three imported videos, #1..#3, each with a script; no concepts.md."""

    def setUp(self):
        shutil.rmtree(_ROOT, ignore_errors=True)
        (_ROOT / "config").mkdir(parents=True)
        self.data = _ROOT / "projects" / PROJECT / "_data"
        self.data.mkdir(parents=True)
        (_ROOT / "config" / "config.json").write_text(json.dumps({
            "projects_root": str(_ROOT / "projects"),
            "ollama_url": "http://127.0.0.1:9", "comfyui_url": "http://127.0.0.1:9",
            "creative_model": "none", "vision_model": "none"}), encoding="utf-8")
        titles = ["Corridors", "Falling", "Being Chased"]
        (self.data / "index.json").write_text(json.dumps([
            {"number": i + 1, "title": t, "youtube_id": f"yt{i}", "published": True, "imported": True}
            for i, t in enumerate(titles)]), encoding="utf-8")
        for i, t in enumerate(titles):
            (self.data / f"spec_{i + 1:03d}.json").write_text(json.dumps({"number": i + 1, "title": t}),
                                                              encoding="utf-8")
        ds.resolve_project_globals(PROJECT)

    def payload(self, count=2):
        return ds.build_concepts_request_payload(PROJECT, count, web_search_available=True)

    def test_request_numbers_after_the_imported_videos(self):
        p = self.payload()
        self.assertEqual(p["start_at"], 4)
        self.assertIn("numbered 4 through 5", p["instructions"])

    def test_request_lists_the_channel_titles_and_asks_for_no_animal(self):
        p = self.payload()
        self.assertEqual(p["recent_titles"], ["#1 Corridors", "#2 Falling", "#3 Being Chased"])
        self.assertNotIn("animal", json.dumps(p["schema_hint"]))
        self.assertNotIn("animal", p["instructions"])

    def test_new_ideas_land_after_the_imported_videos_and_show_as_ideas(self):
        # The model's own numbers are ignored: #1 is taken.
        ds.commit_concepts_response(PROJECT, 2, [
            {"number": 1, "title": "The Endless Staircase", "idea": "A sleeper climbs stairs that never end",
             "line": "One more floor."},
            {"number": 2, "title": "The Silent Exam", "idea": "A dreamer sits an exam with no questions.",
             "line": "Pens down."}])
        entries = ds.list_concept_entries()
        self.assertEqual([e["number"] for e in entries], [4, 5])
        self.assertFalse(any(e["has_spec"] for e in entries))
        self.assertEqual(entries[0]["title"], "The Endless Staircase")
        self.assertEqual(entries[1]["raw"], 'The Silent Exam — A dreamer sits an exam with no questions. "Pens down."')
        self.assertEqual(ds.plan_end_number(), 6)

    def test_the_research_button_adds_ideas_after_the_imported_videos(self):
        # The web handler end to end, with the model call faked.
        seen = {}

        def fake(prompt):
            seen["prompt"] = prompt
            return [{"number": 1, "title": "The Endless Staircase", "idea": "A sleeper climbs", "line": "Up."}], []
        real, ds.tool_completion = ds.tool_completion, fake
        try:
            self.assertEqual(web_ui.h_concepts({}, {"project": PROJECT, "count": 1}), {"ok": True, "count": 1})
        finally:
            ds.tool_completion = real
        self.assertIn("Being Chased", seen["prompt"])
        self.assertEqual([e["number"] for e in ds.list_concept_entries()], [4])

    def stray_ideas(self):
        """The ideas DreamCatchAi got before v1.10.2: on imported #1 and #2,
        plus #4, a real idea that owns its number."""
        (self.data / "concepts.md").write_text(
            'Tale #1: The Archivist\'s Echo — A barn owl archivist. "Breathe."\n'
            'Tale #2: Pressure Depth — A manta ray diver. "Deeper."\n'
            'Tale #4: The Endless Staircase — A sleeper climbs. "Up."\n', encoding="utf-8")

    def test_ideas_on_imported_numbers_are_marked_taken(self):
        self.stray_ideas()
        taken = {e["number"]: e["taken_by"] for e in ds.list_concept_entries()}
        self.assertEqual(taken, {1: "Corridors", 2: "Falling", 4: None})

    def test_moving_puts_them_at_the_end_of_the_plan_where_ideas_show(self):
        self.stray_ideas()
        moved = web_ui.h_concept_list_move({}, {"project": PROJECT, "numbers": [2, 1]})["moved"]
        self.assertEqual(moved, {1: 5, 2: 6})                       # after #4, in their own order
        entries = {e["number"]: e for e in ds.list_concept_entries()}
        self.assertEqual(sorted(entries), [4, 5, 6])
        self.assertEqual(entries[5]["title"], "The Archivist's Echo")
        self.assertFalse(entries[5]["has_spec"] or entries[5]["taken_by"])
        [kept] = list((self.data / "replaced").glob("concepts_*.md"))   # the list before the move
        self.assertIn("Tale #1: The Archivist", kept.read_text(encoding="utf-8"))

    def test_removing_leaves_no_gap(self):
        self.stray_ideas()
        web_ui.h_concept_list_remove({}, {"project": PROJECT, "number": 1})
        self.assertEqual([e["number"] for e in ds.list_concept_entries()], [2, 4])
        self.assertEqual(ds.plan_end_number(), 5)

    def test_an_idea_that_owns_its_number_is_never_moved_or_removed(self):
        self.stray_ideas()
        with self.assertRaises(SystemExit):
            ds.remove_concept_entry(4)
        with self.assertRaises(SystemExit):
            ds.move_concept_entry_to_end(4)
        with self.assertRaises(SystemExit):                          # nothing moves if one is refused
            ds.move_concept_entries_to_end([1, 4])
        self.assertIn(4, [e["number"] for e in ds.list_concept_entries()])

    def test_the_older_animal_shape_is_still_written(self):
        ds.commit_concepts_response(PROJECT, 1, [
            {"number": 4, "title": "The Pigeon's Critique", "animal": "Pigeon", "role": "Fashion Critic",
             "line": "Darling, no."}])
        self.assertEqual(ds.list_concept_entries()[0]["raw"],
                         'The Pigeon\'s Critique — A Pigeon Fashion Critic. "Darling, no."')

    def test_an_entry_with_no_idea_writes_nothing(self):
        with self.assertRaises(SystemExit):
            ds.commit_concepts_response(PROJECT, 2, [
                {"title": "Fine", "idea": "A fine idea", "line": "ok"}, {"title": "Empty"}])
        self.assertFalse((self.data / "concepts.md").exists())


if __name__ == "__main__":
    unittest.main()
