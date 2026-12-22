"""Each project's scripts follow its own premise, and nothing else.

Run from the repo root:  python -m unittest discover -s tests

The case behind it: DreamCatchAi (psychological surrealism, dreams) got
ideas like "A Barn Owl Insomniac Archivist", because the fixed text the
tool sends with every request still asked for an animal and a job, for
punchlines and "a genuinely funny Tale" -- ChatAiMals' own premise,
carried into every project. The fixed text now only says how to write;
what to write about, and in what tone, comes from the project's own
CREATIVE.md and approved videos.
"""
import json
import re
import shutil
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _test_root import ROOT as _ROOT  # noqa: E402  (before dream_step, see there)

import dream_step as ds  # noqa: E402

PROJECT = "PremiseTest"
# Words that belong to one channel's premise, never to the tool's own text.
CARRIED_OVER = re.compile(r"\b(animals?|species|funny|comedic|comedy|punchlines?|jokes?|porcupine|melon)\b",
                          re.IGNORECASE)
DREAM_DIRECTIVE = ("A short dream sequence follows a lone dreamer caught in an uncanny "
                   "sensory paradox. Intimate, eerie, emotionally charged.")


def tearDownModule():
    shutil.rmtree(_ROOT, ignore_errors=True)


class PremiseFixture(unittest.TestCase):
    directive = DREAM_DIRECTIVE
    genre = "Psychological Surrealism"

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
        ds.save_creative_fields(PROJECT, self.genre, "Dreamcore aesthetic", "Cinematic surrealism",
                                24, "512x896", self.directive)
        (self.data / "concepts.md").write_text(
            'Tale #4: The Endless Staircase — A sleeper climbs stairs that never end. "One more floor."\n',
            encoding="utf-8")

    def requests(self):
        """Every script request the tool can send for #4, as text."""
        return {
            "new script": ds._render_creative_prompt(ds.build_spec_request_payload(4)),
            "row script": ds._render_creative_prompt(ds.build_row_spec_payload(4, {}, None, None)),
            "row script with a note": ds._render_creative_prompt(
                ds.build_row_spec_payload(4, {"title": "The Endless Staircase"}, "Make it slower", None)),
            "ideas": ds._render_creative_prompt(
                ds.build_concepts_request_payload(PROJECT, 2, True), rules_for="ideas"),
        }


class DreamProjectTest(PremiseFixture):
    def test_no_request_carries_another_channels_premise(self):
        for name, text in self.requests().items():
            with self.subTest(name):
                self.assertIsNone(CARRIED_OVER.search(text), CARRIED_OVER.findall(text))

    def test_the_projects_own_premise_is_sent(self):
        text = self.requests()["new script"]
        self.assertIn("uncanny sensory paradox", text)
        self.assertIn("Psychological Surrealism", text)

    def test_the_format_names_no_subject(self):
        self.assertIsNone(CARRIED_OVER.search(ds.script_format_text()))

    def test_golden_rule_hints_name_no_subject(self):
        self.assertIsNone(CARRIED_OVER.search(json.dumps(ds.golden_rules_section_defs())))


class AnimalComedyProjectTest(PremiseFixture):
    """ChatAiMals keeps its animals and its jokes: they come from its own premise."""
    directive = "Funny talking animals with human jobs, each with one quotable punchline."
    genre = "Comedy"

    def test_its_own_premise_still_asks_for_funny_animals(self):
        text = self.requests()["new script"]
        self.assertIn("Funny talking animals with human jobs", text)
        self.assertIn("Comedy", text)


class PhotoSearchTest(unittest.TestCase):
    def test_the_episode_label_is_not_searched_for(self):
        self.assertEqual(ds.guess_animal_query("Dream #01 Corridors"), "Corridors")
        self.assertEqual(ds.guess_animal_query("The Pigeon's Fashion Critique"), "Pigeon")
        self.assertEqual(ds.guess_animal_query("Tale #17 The Otter's Tax Return"), "Otter")


if __name__ == "__main__":
    unittest.main()
