"""The Creative tab's Script format: timeline, paragraph or screenplay.

Run from the repo root:  python -m unittest discover -s tests

What matters: the timeline is untouched and stays the default; the writer is
told one layout and checked against that one; a person's own script and one
that is already saved are never refused for being in another format.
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
import script_formats as sf  # noqa: E402
import web_ui  # noqa: E402

PROJECT = "ScriptFormatTest"
NEW = ("paragraph", "screenplay")


def tearDownModule():
    shutil.rmtree(_ROOT, ignore_errors=True)


class Fixture(unittest.TestCase):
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
        self.save()

    def save(self, **change):
        fields = {"genre": "Drama", "styles": ["Look A"], "concept_directive": "", "duration_s": 24,
                  "resolution": "512x896", **change}
        return ds.save_creative_page(PROJECT, fields, {}, {})

    def spec(self, script):
        return {"title": "t", "premise": "p", "negative_prompt": "text", "description": "d",
                "tags": "a", "workflow": "fp8_t2v", "positive_prompt": script}

    def check(self, script, **kw):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            spec = ds._validate_and_normalize_spec(7, self.spec(script), **kw)
        return spec["positive_prompt"], out.getvalue()


class SettingTest(Fixture):
    def test_a_project_starts_with_the_timeline(self):
        self.assertEqual(ds.project_script_format(), "timeline")
        self.assertIn("[Timeline & Audio Sync]:", ds.script_format_text())

    def test_it_is_saved_kept_and_set_back(self):
        self.assertEqual(self.save(script_format="paragraph")["script_format"], "paragraph")
        self.assertEqual(self.save()["script_format"], "paragraph")        # not sent: stays
        self.assertEqual(self.save(script_format="timeline")["script_format"], "timeline")

    def test_an_unknown_one_is_refused_and_nothing_is_written(self):
        before = (self.data / "CREATIVE.md").read_text(encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Timeline, Paragraph, Screenplay"):
            self.save(script_format="haiku", genre="Comedy")
        self.assertEqual((self.data / "CREATIVE.md").read_text(encoding="utf-8"), before)

    def test_a_format_this_version_does_not_know_falls_back(self):
        (self.data / "video_defaults.json").write_text('{"script_format": "haiku"}', encoding="utf-8")
        self.assertEqual(ds.project_script_format(), "timeline")

    def test_the_page_offers_every_format(self):
        page = web_ui.h_creative_page_get({"project": [PROJECT]}, {})
        self.assertEqual([f["id"] for f in page["script_formats"]], list(sf.IDS))
        self.assertTrue(all(f["label"] and f["help"] for f in page["script_formats"]))


class WriterTest(Fixture):
    def test_the_writer_is_told_only_the_chosen_layout(self):
        for kind in NEW:
            self.save(script_format=kind, duration_s=37)
            prompt = ds._render_creative_prompt({"instructions": "Write.", "schema_hint": {}}, rules_for="scripts")
            self.assertIn(sf.example(kind), prompt)
            self.assertIn("37 seconds", prompt)
            self.assertIn(ds.POSITIVE_PROMPT_PURPOSE.strip(), prompt)
            self.assertNotIn("[Timeline & Audio Sync]", prompt)

    def test_a_draft_follows_the_format_on_the_form(self):
        with mock.patch.object(ds, "_creative_completion", return_value=({"genre": "Drama"}, [])) as call:
            ds.draft_creative_page("Owls.", ["channel"], {"script_format": "screenplay"})
        self.assertIn("INT. DIM BARN", call.call_args[0][0])


class CheckTest(Fixture):
    def test_each_example_passes_its_own_check_and_no_other(self):
        examples = {"timeline": ds.BEAT_FORMAT_EXAMPLE, **{k: sf.example(k) for k in NEW}}
        for kind in sf.IDS:
            self.save(script_format=kind)
            for other, text in examples.items():
                self.assertEqual(sf.of_text(text), other)
                if other == kind:
                    self.assertEqual(self.check(text)[0], text)
                else:
                    with self.assertRaises(SystemExit, msg=f"{other} in a {kind} project"):
                        self.check(text)

    def test_line_breaks_in_an_ai_paragraph_are_joined(self):
        self.save(script_format="paragraph")
        self.assertEqual(self.check("An owl sits.\n\nIt blinks.\n")[0], "An owl sits. It blinks.")

    def test_the_error_says_what_was_found(self):
        self.save(script_format="paragraph")
        with self.assertRaisesRegex(SystemExit, "00:00-00:06"):
            self.check("An owl sits. 00:00-00:06 it blinks.")
        with self.assertRaisesRegex(SystemExit, "two sentences"):
            self.check("An owl")

    def test_a_clock_time_in_a_spoken_line_is_no_timestamp(self):
        self.save(script_format="paragraph")
        self.check('An owl says, "23:14. All quiet." It blinks.')

    def test_a_persons_own_format_is_kept_without_a_warning(self):
        for project_kind in sf.IDS:
            self.save(script_format=project_kind)
            for text in (ds.BEAT_FORMAT_EXAMPLE, sf.example("paragraph"), "An owl sits.\n\nIt blinks."):
                saved, log = self.check(text, positive_prompt_is_human=True)
                self.assertEqual(saved, text)
                self.assertNotIn("WARNING", log)

    def test_a_saved_script_in_another_format_can_still_be_saved(self):
        ds.do_write_spec(7, json.dumps(self.spec(ds.BEAT_FORMAT_EXAMPLE)))
        self.save(script_format="paragraph")
        self.check(ds.BEAT_FORMAT_EXAMPLE)
        with self.assertRaises(SystemExit):                 # a rewrite follows the project
            self.check(ds.BEAT_FORMAT_EXAMPLE.replace("blinks once", "blinks twice"))

    def test_a_script_that_is_not_text_is_refused(self):
        with self.assertRaisesRegex(SystemExit, "must be text"):
            self.check(["An owl."])


class VideoFormatTest(Fixture):
    """A video's own format, picked on its page (the user, 25 Dec 2026:
    "available under creative but not on the videos themselves")."""
    fields = {"title": "t", "premise": "p", "negative_prompt": "text", "description": "d", "tags": "a"}

    def write(self, script="", **kw):
        with contextlib.redirect_stdout(io.StringIO()):
            ds.write_row_spec(7, "fp8_t2v", {**self.fields, "positive_prompt": script}, None, **kw)

    def saved(self):
        return json.loads((self.data / "spec_007.json").read_text(encoding="utf-8"))

    def test_the_ai_writes_in_the_videos_format(self):
        answer = ({"positive_prompt": sf.example("paragraph")}, [])
        with mock.patch.object(ds, "_creative_completion", return_value=answer) as call:
            self.write(script_format="paragraph")
        self.assertIn(sf.example("paragraph"), call.call_args[0][0])
        self.assertNotIn("[Timeline & Audio Sync]", call.call_args[0][0])
        self.assertNotIn('"script_format"', call.call_args[0][0])
        self.assertEqual((self.saved()["script_format"], self.saved()["positive_prompt"]),
                         ("paragraph", sf.example("paragraph")))
        self.assertEqual(ds.project_script_format(), "timeline")

    def test_it_stays_until_changed_and_goes_back_to_the_projects(self):
        self.write(ds.BEAT_FORMAT_EXAMPLE, script_format="screenplay", text_only=True)
        self.write(ds.BEAT_FORMAT_EXAMPLE, text_only=True)                       # not sent: stays
        self.assertEqual(ds.get_manage_row(7)["script_format"], "screenplay")
        self.write(ds.BEAT_FORMAT_EXAMPLE, script_format="", text_only=True)
        self.assertEqual(ds.get_manage_row(7)["script_format"], "")
        self.save(script_format="paragraph")
        self.assertEqual(ds.video_script_format(self.saved()), "paragraph")

    def test_an_ai_rewrite_keeps_the_choice(self):
        self.write(sf.example("paragraph"), script_format="paragraph", text_only=True)
        with mock.patch.object(ds, "_creative_completion", return_value=({"positive_prompt": sf.example("paragraph")}, [])):
            self.write()
        self.assertEqual(self.saved()["script_format"], "paragraph")

    def test_feedback_is_answered_in_the_videos_format(self):
        self.write(sf.example("paragraph"), script_format="paragraph", text_only=True)
        new = sf.example("paragraph").replace("blinks once", "blinks twice")
        with mock.patch.object(ds, "_creative_completion",
                               return_value=({"response_type": "revision", "positive_prompt": new}, [])) as call:
            result, _ = ds.generate_feedback_revision(7, "fp8_t2v", {**self.fields, "positive_prompt": sf.example("paragraph")},
                                                      "Blink twice.")
        self.assertNotIn("[Timeline & Audio Sync]", call.call_args[0][0])
        self.assertEqual(result["content"]["positive_prompt"], new)

    def test_feedback_keeps_the_format_the_script_is_in(self):
        self.write(sf.example("paragraph"), text_only=True)            # no choice saved, the project writes timelines
        with mock.patch.object(ds, "_creative_completion", return_value=(
                {"response_type": "revision", "positive_prompt": sf.example("paragraph")}, [])) as call:
            result, _ = ds.generate_feedback_revision(
                7, "fp8_t2v", {**self.fields, "positive_prompt": sf.example("paragraph")}, "Blink.")
        self.assertNotIn("[Timeline & Audio Sync]", call.call_args[0][0])
        self.assertEqual(result["kind"], "revision")

    def test_one_script_and_several_pass_it_on(self):
        with mock.patch.object(ds, "write_row_spec") as write:
            web_ui.h_spec_row_save({}, {"project": PROJECT, "number": 7, "type": "t2v", "script_format": "paragraph"})
            self.assertEqual(write.call_args.kwargs["script_format"], "paragraph")
            web_ui.JOBS["formats"] = {"cancelled": False}
            self.addCleanup(web_ui.JOBS.pop, "formats", None)
            with contextlib.redirect_stdout(io.StringIO()):
                web_ui._write_scripts_job("formats", [{"number": 7, "type": "t2v", "script_format": "screenplay"}])
            self.assertEqual(write.call_args.kwargs["script_format"], "screenplay")

    def test_the_page_gets_the_formats(self):
        rows = web_ui.h_manage_rows({"project": [PROJECT], "numbers": ["7"]}, {})
        self.assertEqual(rows["script_format"], "timeline")
        self.assertEqual([f["id"] for f in rows["script_formats"]], list(sf.IDS))


TIMELINE = """[Scene Setup]: A meadow. A collie on the right.

[Timeline & Audio Sync]:
00:00-00:10:
- Video: Three ducks stop in a row. The collie speaks.
- Audio: Voice A [brisk young man]: "Three."

00:10-00:24:
- Video: A cat joins the row
- Audio: No speech. Soft quacking."""


class SwitchTest(Fixture):
    """Another layout for the same words, by rule (the user, 25 Dec 2026:
    "if switched from timeline to paragraph it removes the times")."""

    def test_a_timeline_loses_times_and_labels(self):
        self.assertEqual(sf.convert(TIMELINE, "paragraph", 24),
                         'A meadow. A collie on the right. Three ducks stop in a row. The collie speaks. '
                         'Voice A (brisk young man) says, "Three." A cat joins the row. Soft quacking.')
        self.assertEqual(sf.convert(TIMELINE, "screenplay", 24),
                         'INT./EXT. SCENE\n\nA meadow. A collie on the right.\n\nThree ducks stop in a row. The collie '
                         'speaks.\n\nVOICE A (brisk young man)\n"Three."\n\nA cat joins the row. Soft quacking.')

    def test_without_times_it_is_one_step_from_the_start(self):
        text = "A cat sits on a mat. It says, \"Mine.\" It stays."
        self.assertEqual(sf.convert(text, "timeline", 24), f"[Timeline & Audio Sync]:\n00:00-00:24:\n- Video: {text}")
        self.assertIn("00:00-01:30:", sf.convert(sf.example("screenplay"), "timeline", 90))
        self.assertIn('- Audio: Voice A [owl, low, slow voice]: "Nine o\'clock. All quiet."',
                      sf.convert(sf.example("screenplay"), "timeline", 24))

    def test_every_way_round_and_back_to_the_very_script(self):
        for start in (TIMELINE, ds.BEAT_FORMAT_EXAMPLE, sf.example("paragraph"), sf.example("screenplay")):
            for first in sf.IDS:
                for second in sf.IDS:
                    text, source = sf.switch(start, first, "", 24)
                    text, source = sf.switch(text, second, source, 24)
                    self.assertEqual(sf.of_text(text), second)
                    self.assertEqual(sf.switch(text, sf.of_text(start), source, 24), (start, ""))

    def test_an_edited_script_wins_over_the_one_it_came_from(self):
        text, source = sf.switch(TIMELINE, "paragraph", "", 24)
        text, source = sf.switch(text.replace("Three.", "Four."), "timeline", source, 24)
        self.assertIn("Four.", text)
        self.assertNotIn("00:10", text)
        self.assertNotIn("00:10", source)

    def test_a_time_inside_the_text_is_refused(self):
        with self.assertRaisesRegex(ValueError, "Take that out"):
            sf.convert(TIMELINE.replace("A cat", "At 0:05-0:07 a cat"), "paragraph", 24)

    def test_only_the_shown_format_is_the_positive_prompt(self):
        fields = {"title": "t", "premise": "p", "negative_prompt": "text", "description": "d", "tags": "a"}
        shown = web_ui.h_switch_format({}, {"project": PROJECT, "text": TIMELINE, "script_format": "paragraph"})
        with contextlib.redirect_stdout(io.StringIO()):
            ds.write_row_spec(7, "fp8_t2v", {**fields, "positive_prompt": shown["text"]}, None, text_only=True,
                              script_format="paragraph", script_source=shown["source"])
        spec = json.loads((self.data / "spec_007.json").read_text(encoding="utf-8"))
        self.assertEqual(spec["positive_prompt"], shown["text"])
        row = ds.get_manage_row(7)
        self.assertEqual(row["script_source"], TIMELINE)
        self.assertEqual(ds.switch_script_format(row["positive_prompt"], "timeline", row["script_source"])[0], TIMELINE)
        self.assertNotIn("00:10", json.dumps(ds.build_spec_request_payload(7)))
        # Another script saved: the old one is no longer kept.
        with contextlib.redirect_stdout(io.StringIO()):
            ds.write_row_spec(7, "fp8_t2v", {**fields, "positive_prompt": "A dog runs. It stops."}, None, text_only=True)
        self.assertNotIn("script_source", json.loads((self.data / "spec_007.json").read_text(encoding="utf-8")))


if __name__ == "__main__":
    unittest.main()
