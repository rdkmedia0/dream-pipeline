"""Where a request's rules come from (v1.11.0).

Run from the repo root:  python -m unittest discover -s tests

Each project's rules are its Creative tab: its fields and its rules form.
They drive its ideas and its scripts. The tool adds only the script's
layout, the same for every project, said once (SCRIPT FORMAT). Until
v1.11.0 Gemini got none of the Creative tab when a Tale's title was filled
in (#201-202), the rules form went out labelled as the tool's own format
rules, a Tale with nothing filled in got a different prompt (the editable
template), and three random approved Tales were sent as examples.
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

PROJECT = "RulesSourcesTest"
SOURCE = Path(web_ui.__file__).read_text(encoding="utf-8")
RULES = {
    "premise_atmosphere_tone": "TONE-RULE: dry and quick.",
    "variety_exclusions": "VARIETY-RULE: a new place every time.",
    "dialogue_audio": "DIALOGUE-RULE: the animal talks on camera.",
    "structure_action_timing": "STRUCTURE-RULE: one locked-off shot, silent last $duration_timestamp.",
    "anatomy": "ANATOMY-RULE: count the toes in every picture.",
    "fml2v_prompts": "PICTURE-RULE: middle and last change one thing.",
    "negative_prompt_baseline": "NEGATIVE-RULE: blurry, watermark",
}


def tearDownModule():
    shutil.rmtree(_ROOT, ignore_errors=True)


class RulesFixture(unittest.TestCase):
    backend = "ollama"
    duration = 24

    def setUp(self):
        shutil.rmtree(_ROOT, ignore_errors=True)
        (_ROOT / "config").mkdir(parents=True)
        self.data = _ROOT / "projects" / PROJECT / "_data"
        self.data.mkdir(parents=True)
        self.set_backend(self.backend)
        ds.resolve_project_globals(PROJECT)
        ds.save_creative_fields(PROJECT, "Comedy", "Pixar-style animation", "", self.duration,
                                "512x896", "DIRECTIVE: animals with human jobs.")
        ds.save_golden_rules_sections(RULES)
        (self.data / "concepts.md").write_text(
            'Tale #4: The Booby Bouncer — A booby guards a rock. "Name\'s not down."\n', encoding="utf-8")

    def set_backend(self, backend):
        (_ROOT / "config" / "config.json").write_text(json.dumps({
            "projects_root": str(_ROOT / "projects"), "creative_backend": backend,
            "ollama_url": "http://127.0.0.1:9", "comfyui_url": "http://127.0.0.1:9",
            "creative_model": "none", "vision_model": "none"}), encoding="utf-8")

    def script_request(self, locked=None, note=None):
        return ds._render_creative_prompt(ds.build_row_spec_payload(4, locked or {}, note, "fp8_t2v"),
                                          rules_for="scripts")


class ScriptRequestTest(RulesFixture):
    backend = "gemini"

    def test_gemini_gets_the_creative_tab_with_the_title_filled_in(self):
        text = self.script_request({"title": "The Booby Bouncer", "premise": "A booby guards a rock."})
        for part in ("DIRECTIVE: animals with human jobs.", "Comedy", "Pixar-style animation"):
            self.assertIn(part, text)
        for rule in RULES.values():
            self.assertIn(rule.replace("$duration_timestamp", "00:24"), text)

    def test_the_rules_are_the_projects_and_the_format_is_the_tools(self):
        text = self.script_request()
        self.assertIn("=== THIS PROJECT'S RULES", text)
        self.assertIn("=== SCRIPT FORMAT (the tool's own, the same for every project) ===", text)
        self.assertNotIn("FORMAT RULES -- mechanical", text)
        self.assertLess(text.index("THIS PROJECT'S RULES"), text.index("SCRIPT FORMAT"))

    def test_one_prompt_whichever_boxes_are_filled_and_whichever_backend(self):
        blank = self.script_request()
        self.assertIn("SCRIPT FORMAT", blank)        # a blank Tale used to get the template instead
        self.set_backend("ollama")
        self.assertEqual(self.script_request(), blank)

    def test_no_example_tales_are_sent(self):
        payload = ds.build_row_spec_payload(4, {}, None, "fp8_t2v")
        self.assertNotIn("reviewed_examples", payload)
        self.assertFalse(hasattr(ds, "reviewed_spec_examples"))

    def test_the_style_comes_from_the_creative_tab(self):
        self.assertEqual(ds.build_row_spec_payload(4, {}, None, "fp8_t2v")["visual_style"],
                         "Pixar-style animation")

    def test_a_placeholder_in_the_rules_gets_the_clip_length(self):
        self.assertIn("silent last 00:24.", self.script_request())
        self.assertNotIn("$duration_timestamp", self.script_request())


class OtherRequestsTest(RulesFixture):
    def test_ideas_get_tone_and_variety_but_no_format(self):
        text = ds._render_creative_prompt(ds.build_concepts_request_payload(PROJECT, 2, True),
                                          rules_for="ideas")
        self.assertIn("DIRECTIVE: animals with human jobs.", text)
        self.assertIn(RULES["premise_atmosphere_tone"], text)
        self.assertIn(RULES["variety_exclusions"], text)
        for key in ("dialogue_audio", "structure_action_timing", "anatomy", "negative_prompt_baseline"):
            self.assertNotIn(RULES[key], text)
        self.assertNotIn("SCRIPT FORMAT", text)
        self.assertNotIn("reviewed_examples", text)

    def test_pictures_get_the_look_rules(self):
        text = ds.project_rules_text("pictures")
        self.assertIn(RULES["anatomy"], text)
        self.assertIn(RULES["fml2v_prompts"], text)
        self.assertNotIn(RULES["premise_atmosphere_tone"], text)

    def test_drafting_the_creative_tab_sends_none_of_it(self):
        text = ds._render_creative_prompt(ds.build_creative_draft_payload(PROJECT, ""), rules_for=None)
        self.assertNotIn("DIRECTIVE", text)
        self.assertNotIn("TONE-RULE", text)

    def test_every_section_says_what_it_is_for(self):
        uses = ds.golden_rules_section_uses()
        self.assertEqual(set(uses), {key for key, _l, _h in ds.golden_rules_section_defs()})
        for key, kinds in uses.items():
            self.assertTrue(kinds <= set(ds.RULE_USES), key)
            self.assertIn("scripts", kinds, key)


class LongerClipTest(RulesFixture):
    duration = 30

    def test_the_format_and_its_example_follow_the_clip_length(self):
        text = ds.script_format_text()
        self.assertIn("ending at exactly 00:30", text)
        example = text[text.index("[Scene Setup]:"):]
        spec = {"title": "t", "premise": "p", "negative_prompt": "text", "description": "d",
                "tags": "a", "workflow": "fp8_t2v", "positive_prompt": example}
        ds._validate_and_normalize_spec(4, spec)


class FormatSaidOnceTest(RulesFixture):
    def test_only_the_format_text_describes_the_layout(self):
        self.assertNotIn("[Scene Setup]", ds.SPEC_SCHEMA_HINT["positive_prompt"])
        self.assertNotIn("[Scene Setup]", ds.CHAT_TOOL_BRIEFING)
        self.assertFalse((Path(ds.__file__).parent / "spec_prompt_template.md").exists())

    def test_the_format_has_no_content_rules(self):
        text = ds.script_format_text()
        for word in ("mouth", "beak", "most beats", "60%", "quote"):
            self.assertNotIn(word, text)


class OldCreativeFileTest(RulesFixture):
    """A CREATIVE.md saved before v1.11.0 still has its prompt template."""

    def setUp(self):
        super().setUp()
        path = self.data / "CREATIVE.md"
        path.write_text(path.read_text(encoding="utf-8")
                        + "\n## Prompt template\n\nThis is the prompt.\n\n```\nOLD TEMPLATE $rules\n```\n",
                        encoding="utf-8")

    def test_the_template_is_not_sent_or_shown(self):
        self.assertNotIn("OLD TEMPLATE", self.script_request())
        self.assertNotIn("template", ds.creative_fields())
        self.assertEqual(ds.project_concept_directive(), "DIRECTIVE: animals with human jobs.")

    def test_the_next_save_leaves_it_out(self):
        cf = ds.creative_fields()
        ds.save_creative_fields(PROJECT, cf["genre"], cf["style1"], cf["style2"], cf["duration_s"],
                                cf["resolution"], cf["concept_directive"])
        self.assertNotIn("Prompt template", (self.data / "CREATIVE.md").read_text(encoding="utf-8"))


class CreativeTabPageTest(unittest.TestCase):
    def test_no_template_box_and_no_self_saving_draft(self):
        self.assertNotIn("cf-template", SOURCE)
        self.assertNotIn("autoGenerateGoldenRules", SOURCE)
        self.assertIn("'Draft with AI'", SOURCE)


if __name__ == "__main__":
    unittest.main()
