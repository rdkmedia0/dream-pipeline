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
        self.assertEqual(p["numbers"], [4, 5])
        self.assertIn("numbered 4, 5", p["instructions"])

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

    def test_an_idea_that_owns_its_number_is_never_moved(self):
        self.stray_ideas()
        with self.assertRaises(SystemExit):
            ds.move_concept_entry_to_end(4)
        with self.assertRaises(SystemExit):                          # nothing moves if one is refused
            ds.move_concept_entries_to_end([1, 4])
        self.assertIn(4, [e["number"] for e in ds.list_concept_entries()])

    def plan(self):
        """#4 an idea, #5 an idea with a script, #6 an idea with a video
        not yet out, #7 an idea that went out."""
        (self.data / "concepts.md").write_text(
            'Tale #4: The Endless Staircase — A sleeper climbs. "Up."\n'
            'Tale #5: The Silent Exam — A dreamer sits an exam. "Pens down."\n'
            'Tale #6: The Melting Clock — Time drips. "Late."\n'
            'Tale #7: The Open Door — A door to nowhere. "In."\n', encoding="utf-8")
        (self.data / "spec_005.json").write_text(json.dumps({"number": 5, "title": "The Silent Exam"}), encoding="utf-8")
        folder = _ROOT / "projects" / PROJECT / "Dream #6 The Melting Clock"
        folder.mkdir()
        (folder / "Dream #6 The Melting Clock.mp4").write_bytes(b"video")
        index = json.loads((self.data / "index.json").read_text(encoding="utf-8"))
        index.append({"number": 7, "title": "The Open Door", "published": True, "youtube_video_id": "yt7"})
        (self.data / "index.json").write_text(json.dumps(index), encoding="utf-8")

    def test_removing_an_idea_leaves_an_empty_slot_and_nothing_moves(self):
        self.plan()
        self.assertTrue(web_ui.h_concept_list_remove({}, {"project": PROJECT, "number": 4})["emptied"])
        entries = {e["number"]: e for e in ds.list_concept_entries()}
        self.assertEqual(sorted(entries), [4, 5, 6, 7])
        self.assertTrue(entries[4]["empty"])
        self.assertEqual(ds.empty_concept_slots(), [4])
        row = ds.get_manage_row(4)
        self.assertTrue(row["empty_slot"])
        self.assertEqual(row["title"], "")
        self.assertEqual(ds.plan_end_number(), 8)

    def test_removing_an_idea_with_a_script_removes_the_script_too_and_keeps_a_copy(self):
        self.plan()
        ds.remove_concept_entry(5)
        self.assertFalse((self.data / "spec_005.json").exists())
        self.assertTrue(list((self.data / "replaced").glob("spec_005*")))
        self.assertTrue(list((self.data / "replaced").glob("concepts_*.md")))
        self.assertEqual(ds.empty_concept_slots(), [5])

    def test_an_idea_with_a_video_or_that_went_out_stays(self):
        self.plan()
        for number in (6, 7):
            with self.assertRaises(SystemExit):
                ds.remove_concept_entry(number)
        self.assertEqual(ds.empty_concept_slots(), [])

    def test_new_ideas_fill_empty_slots_first(self):
        self.plan()
        ds.remove_concept_entry(5)
        ds.remove_concept_entry(4)
        self.assertEqual(self.payload(3)["numbers"], [4, 5, 8])
        ds.commit_concepts_response(PROJECT, 3, [
            {"title": f"Idea {i}", "idea": f"A dream {i}", "line": "x"} for i in range(3)])
        entries = {e["number"]: e["title"] for e in ds.list_concept_entries()}
        self.assertEqual(entries, {4: "Idea 0", 5: "Idea 1", 6: "The Melting Clock",
                                   7: "The Open Door", 8: "Idea 2"})
        self.assertEqual(ds.empty_concept_slots(), [])
        lines = (self.data / "concepts.md").read_text(encoding="utf-8").splitlines()
        self.assertEqual(lines[0], 'Tale #4: Idea 0 — A dream 0. "x"')   # in its old place

    def test_typing_an_idea_fills_the_slot(self):
        self.plan()
        ds.remove_concept_entry(4)
        ds.replace_concept_entry(4, 'The Long Hall — A sleeper walks. "On."')
        self.assertEqual(ds.empty_concept_slots(), [])
        self.assertEqual(ds.get_manage_row(4)["title"], "The Long Hall")

    def test_an_idea_is_edited_on_its_page(self):
        self.plan()
        row = ds.get_manage_row(4)
        self.assertEqual(row["concept"], {"title": "The Endless Staircase", "idea": "A sleeper climbs", "line": "Up."})
        out = web_ui.h_concept_list_idea({}, {"project": PROJECT, "number": 4, "title": "The Endless Ladder",
                                               "idea": "A sleeper climbs a ladder.", "line": 'Say "up"'})
        self.assertEqual(out["row"]["title"], "The Endless Ladder")
        lines = (self.data / "concepts.md").read_text(encoding="utf-8").splitlines()
        self.assertEqual(lines[0], "Tale #4: The Endless Ladder — A sleeper climbs a ladder. \"Say 'up'\"")
        self.assertEqual(ds.get_manage_row(4)["concept"]["line"], "Say 'up'")
        self.assertFalse((self.data / "spec_004.json").exists())   # still an idea
        self.assertTrue(list((self.data / "replaced").glob("concepts_*.md")))

    def test_an_empty_slot_is_filled_on_its_page(self):
        self.plan()
        ds.remove_concept_entry(4)
        self.assertEqual(ds.get_manage_row(4)["concept"], {"title": "", "idea": "", "line": ""})
        ds.set_concept_idea(4, "The Long Hall", "A sleeper walks a hall", "")
        self.assertEqual(ds.empty_concept_slots(), [])
        self.assertEqual(ds.get_manage_row(4)["title"], "The Long Hall")

    def test_an_idea_with_a_script_or_video_or_no_title_is_not_saved(self):
        self.plan()
        for number in (5, 6, 7):
            with self.assertRaises(SystemExit):
                ds.set_concept_idea(number, "New", "New idea")
        with self.assertRaises(SystemExit):
            ds.set_concept_idea(4, "", "No title")
        with self.assertRaises(SystemExit):
            ds.set_concept_idea(4, "A — B", "Dash in title")
        self.assertIn("The Endless Staircase", (self.data / "concepts.md").read_text(encoding="utf-8"))

    def test_an_odd_line_comes_back_whole_as_the_idea(self):
        self.assertEqual(ds.concept_parts("Tale #9: just some notes"), {"title": "", "idea": "just some notes", "line": ""})

    def test_several_ideas_are_removed_at_once_with_one_copy(self):
        self.plan()
        (self.data / "concepts.md").write_text(
            (self.data / "concepts.md").read_text(encoding="utf-8") + 'Tale #8: The Last Train — A sleeper misses it. "Wait."\n',
            encoding="utf-8")
        out = web_ui.h_concept_list_remove({}, {"project": PROJECT, "numbers": [8, 4, 5]})
        self.assertEqual(out["emptied"], [4, 5, 8])
        self.assertEqual(ds.empty_concept_slots(), [4, 5, 8])
        self.assertEqual(len(list((self.data / "replaced").glob("concepts_*.md"))), 1)
        self.assertFalse((self.data / "spec_005.json").exists())

    def test_a_batch_with_one_that_went_out_removes_nothing(self):
        self.plan()
        with self.assertRaises(SystemExit):
            ds.remove_concept_entries([4, 7])
        self.assertEqual(ds.empty_concept_slots(), [])
        self.assertIn("The Endless Staircase", (self.data / "concepts.md").read_text(encoding="utf-8"))

    def rewrite(self, numbers, answer):
        seen = {}

        def fake(prompt):
            seen["prompt"] = prompt
            return answer, []
        real, ds.tool_completion = ds.tool_completion, fake
        try:
            return web_ui.h_concepts({}, {"project": PROJECT, "count": 99, "replace": numbers}), seen
        finally:
            ds.tool_completion = real

    def test_new_ideas_replace_the_chosen_ones_on_the_same_numbers(self):
        self.plan()
        out, seen = self.rewrite([5, 4], [{"title": f"Fresh {i}", "idea": f"A new dream {i}", "line": "x"} for i in range(2)])
        self.assertEqual(out["count"], 2)
        self.assertIn("The Endless Staircase", seen["prompt"])   # told what was turned down
        self.assertIn("numbered 4, 5", seen["prompt"])
        lines = (self.data / "concepts.md").read_text(encoding="utf-8").splitlines()
        self.assertEqual(lines[0], 'Tale #4: Fresh 0 — A new dream 0. "x"')
        self.assertEqual(lines[1], 'Tale #5: Fresh 1 — A new dream 1. "x"')
        self.assertEqual(len(lines), 4)
        self.assertFalse((self.data / "spec_005.json").exists())   # its script was for the old idea
        self.assertTrue(list((self.data / "replaced").glob("concepts_*.md")))
        self.assertEqual(ds.plan_end_number(), 8)

    def test_a_bad_answer_changes_nothing(self):
        self.plan()
        with self.assertRaises(SystemExit):
            self.rewrite([4, 5], [{"title": "Only one", "idea": "x", "line": ""}])
        self.assertTrue((self.data / "spec_005.json").exists())
        self.assertIn("The Endless Staircase", (self.data / "concepts.md").read_text(encoding="utf-8"))

    def test_ideas_with_a_video_or_on_an_imported_number_are_not_rewritten(self):
        self.plan()
        for numbers in ([4, 6], [4, 7]):
            with self.assertRaises(SystemExit):
                self.rewrite(numbers, [])
        self.stray_ideas()
        with self.assertRaises(SystemExit):
            self.rewrite([1], [])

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
