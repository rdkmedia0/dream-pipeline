"""The joke comes first (v1.25.0): see _pipeline/jokes.py.

Run from the repo root:  python -m unittest discover -s tests
"""
import contextlib
import io
import json
import shutil
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _test_root import ROOT as _ROOT  # noqa: E402  (before dream_step, see there)

import dream_step as ds  # noqa: E402
import jokes  # noqa: E402
import web_ui  # noqa: E402

PROJECT = "JokesTest"
N = 7
IDEAS = {"jokes": [{"shape": "denial", "we_see": "A chair breaks.", "last_line": "I like it low.", "truth": "x"},
                   {"shape": "mix-up", "we_see": "A man waves.", "last_line": "Friendly people here.", "truth": "y"}]}
MARKS = {"marks": [{"joke": 1, "clear": 1, "caused": 1, "surprise": 0, "natural": 1},
                   {"joke": 2, "clear": 3, "caused": 2, "surprise": 2, "natural": 3}]}


def tearDownModule():
    shutil.rmtree(_ROOT, ignore_errors=True)


class JokesFixture(unittest.TestCase):
    genre = "Comedy"

    def setUp(self):
        shutil.rmtree(_ROOT, ignore_errors=True)
        (_ROOT / "config").mkdir(parents=True)
        (_ROOT / "projects" / PROJECT / "_data").mkdir(parents=True)
        (_ROOT / "config" / "config.json").write_text(json.dumps({
            "projects_root": str(_ROOT / "projects"), "creative_backend": "ollama",
            "ollama_url": "http://127.0.0.1:9", "comfyui_url": "http://127.0.0.1:9",
            "creative_model": "none", "vision_model": "none"}), encoding="utf-8")
        ds.resolve_project_globals(PROJECT)
        self.save()

    def save(self, **change):
        fields = {"genre": self.genre, "styles": ["Look"], "concept_directive": "", "duration_s": 24,
                  "resolution": "512x896", **change}
        return ds.save_creative_page(PROJECT, fields, {}, {})

    def add(self, answers, note="a chair", **payload):
        """(payload, the prompts sent, the log) after add_joke."""
        p = {**ds.build_row_spec_payload(N, {}, note, "fp8_t2v"), **payload}
        out = io.StringIO()
        with mock.patch.object(ds, "_creative_completion", side_effect=answers) as call, contextlib.redirect_stdout(out):
            ds.add_joke(N, p)
        return p, [c.args[0] for c in call.call_args_list], out.getvalue()


class SwitchTest(JokesFixture):
    def test_follows_the_genre_until_set(self):
        self.assertTrue(ds.project_jokes())
        self.assertTrue(self.save(genre="Dark comedy")["jokes"])
        self.assertFalse(self.save(genre="Documentary")["jokes"])
        self.assertTrue(ds.creative_fields()["jokes_follow_genre"])

    def test_own_choice_wins_and_stays(self):
        self.assertTrue(self.save(genre="Documentary", jokes=True)["jokes"])
        self.assertFalse(ds.creative_fields()["jokes_follow_genre"])
        self.assertTrue(self.save(genre="Documentary")["jokes"])     # a save that doesn't name it
        self.assertFalse(self.save(genre="Comedy", jokes=False)["jokes"])

    def test_the_genres_own_answer_is_not_pinned(self):
        self.save(genre="Comedy", jokes=True)
        self.assertFalse(self.save(genre="Documentary")["jokes"])


    def test_a_tap_on_the_page_is_noted_before_the_page_redraws(self):
        # On "change" it came after the page had set the switch back to the genre's answer.
        source = Path(web_ui.__file__).read_text(encoding="utf-8")
        self.assertIn('oninput="creativePage.jokesSet = true"', source)


class ShapesTest(JokesFixture):
    """The project chooses the kinds of joke (v1.32.0)."""

    def test_all_on_until_one_is_switched_off(self):
        self.assertTrue(all(s["on"] for s in ds.creative_fields()["joke_shapes"]))
        shown = self.save(joke_shapes_off=["denial", "unknown"])["joke_shapes"]
        self.assertEqual([s["id"] for s in shown if not s["on"]], ["denial"])
        self.assertEqual(ds.project_joke_shapes_off(), ["denial"])
        self.save()                                         # a save that doesn't name them
        self.assertEqual(ds.project_joke_shapes_off(), ["denial"])
        self.save(joke_shapes_off=[])
        self.assertEqual(ds.project_joke_shapes_off(), [])

    def test_one_stays_on(self):
        with self.assertRaisesRegex(ValueError, "at least one"):
            self.save(joke_shapes_off=jokes.shape_names())
        self.assertEqual(ds.project_joke_shapes_off(), [])

    def test_a_shape_that_is_off_is_not_asked_for(self):
        self.save(joke_shapes_off=["denial"])
        _, prompts, _ = self.add([(IDEAS, []), (MARKS, [])])
        self.assertNotIn("denial", prompts[0])
        self.assertIn("mix-up", prompts[0])
        self.assertIn("one in each of these shapes", jokes.ideas_task())
        self.assertIn("all in this shape", jokes.ideas_task(jokes.shape_names()[1:]))


class RepeatsTest(unittest.TestCase):
    """#150, 25 December 2026: six jokes on the same last line."""
    ideas = [{"last_line": "Home, please."}, {"last_line": "home please"}, {"last_line": "Not again."}]

    def test_one_joke_per_last_line(self):
        self.assertEqual([i["last_line"] for i in jokes.without_repeats(self.ideas)], ["Home, please.", "Not again."])

    def test_a_line_the_person_asked_for_may_repeat(self):
        self.assertEqual(jokes.without_repeats(self.ideas, 'It ends with "Home, please."'), self.ideas)


class AddJokeTest(JokesFixture):
    def test_two_requests_then_the_script_is_built_on_the_winner(self):
        payload, prompts, log = self.add([(IDEAS, []), (MARKS, [])])
        self.assertEqual(len(prompts), 2)
        self.assertIn("a chair", prompts[0])
        self.assertIn("Genre: Comedy", prompts[0])
        self.assertEqual(payload["joke"]["last_line"], "Friendly people here.")
        self.assertIn("Friendly people here.", log)
        self.assertIn("[clear 1, caused 1, surprise 0, natural 1]", log)
        self.assertNotIn("marks", payload["joke"])
        prompt = ds._render_creative_prompt(payload)
        self.assertIn("HOW A JOKE WORKS", prompt)
        self.assertEqual(prompt.count("Everything before the last line prepares it"), 1)
        self.assertIn("A man waves.", prompt)
        self.assertNotIn("A chair breaks.", prompt)

    def test_nothing_changes_without_jokes(self):
        self.save(genre="Documentary")
        payload, prompts, _ = self.add([])
        self.assertEqual(prompts, [])
        self.assertNotIn("HOW A JOKE WORKS", ds._render_creative_prompt(payload))

    def test_a_script_a_person_wrote_gets_no_joke(self):
        payload, prompts, _ = self.add([], schema_hint={"tags": "x"})
        self.assertEqual((prompts, "joke_method" in payload), ([], False))

    def test_a_revision_keeps_its_own_joke(self):
        payload, prompts, _ = self.add([], existing_content={"positive_prompt": "old"})
        self.assertEqual(prompts, [])
        self.assertNotIn("joke", payload)
        self.assertIn("HOW A JOKE WORKS", ds._render_creative_prompt(payload))

    def test_the_script_is_still_written_without_a_usable_joke(self):
        for answers in ([({"jokes": "none"}, [])], [(IDEAS, []), ({"marks": []}, [])], [RuntimeError("down")]):
            payload, _, log = self.add(answers)
            self.assertNotIn("joke", payload)
            self.assertIn("without one", log)
            self.assertIn("HOW A JOKE WORKS", ds._render_creative_prompt(payload))


class WriteTest(JokesFixture):
    def test_writing_a_script_uses_the_joke(self):
        blank = {k: "" for k in ds.ROW_SPEC_FIELDS}
        with mock.patch.object(ds, "_creative_completion", side_effect=[(IDEAS, []), (MARKS, [])]), \
                mock.patch.object(ds, "_generate_and_write_spec", return_value=True) as write, \
                contextlib.redirect_stdout(io.StringIO()):
            ds.write_row_spec(N, "fp8_t2v", blank, "a chair")
        self.assertIn("Friendly people here.", write.call_args.args[1])


class ReadTest(unittest.TestCase):
    def test_ideas_need_a_picture_and_a_line(self):
        self.assertEqual(len(jokes.read_ideas(IDEAS)), 2)
        self.assertEqual(len(jokes.read_ideas(IDEAS["jokes"])), 2)
        for bad in (None, "x", {}, {"jokes": ["x", {"we_see": "a"}, {"last_line": "b"}]}):
            self.assertEqual(jokes.read_ideas(bad), [])

    def test_a_tie_goes_to_the_surprising_one(self):
        ideas = jokes.read_ideas(IDEAS)
        row = {"clear": 1, "caused": 1, "surprise": 1, "natural": 1}
        tie = {"marks": [{"joke": 1, **row}, {"joke": 2, **row, "caused": 0, "natural": 0, "surprise": 2}]}
        self.assertIs(jokes.read_pick(tie, ideas), ideas[1])

    def test_surprise_counts_double_and_a_joke_nobody_gets_loses(self):
        ideas = jokes.read_ideas(IDEAS)
        tidy = {"joke": 1, "clear": 3, "caused": 3, "surprise": 0, "natural": 1}
        turn = {"joke": 2, "clear": 1, "caused": 1, "surprise": 3, "natural": 2}
        self.assertIs(jokes.read_pick({"marks": [tidy, turn]}, ideas), ideas[1])
        self.assertIs(jokes.read_pick({"marks": [tidy, {**turn, "clear": 0}]}, ideas), ideas[0])
        self.assertEqual(ideas[0]["marks"], "clear 3, caused 3, surprise 0, natural 1")

    def test_odd_marks(self):
        ideas = jokes.read_ideas(IDEAS)
        odd = {"marks": ["x", {"joke": 9, "clear": 3}, {"joke": "one"}, {"joke": "1", "clear": "2", "surprise": None}]}
        self.assertIs(jokes.read_pick(odd, ideas), ideas[0])
        for none in (None, {}, {"marks": []}, {"marks": 3}):
            self.assertIsNone(jokes.read_pick(none, ideas))


if __name__ == "__main__":
    unittest.main()
