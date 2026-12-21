"""Titles stay bare; the upload puts "<label> #N" in front.

Run from the repo root:  python -m unittest discover -s tests

The case behind it: DreamCatchAi's 91 imported videos are titled
"Dream #01 Corridors" and so on, because that is their YouTube title. The
ideas request showed the model those titles, and it wrote #92 as
"Dream #92 The Closed Loop", which would have gone out as
"Dream #92 Dream #92 The Closed Loop". #93-#95 came back bare.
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
import web_ui  # noqa: E402

try:
    import upload_dream  # noqa: E402
except ImportError:
    upload_dream = None

PROJECT = "TitlesTest"


def tearDownModule():
    shutil.rmtree(_ROOT, ignore_errors=True)


class BareTitleTest(unittest.TestCase):
    def test_label_and_number_come_off(self):
        for raw in ("Dream #92 The Closed Loop", "dream #92: The Closed Loop",
                    "Dream #7 - The Closed Loop", "Dream#92 \u2014 The Closed Loop",
                    "  Dream # 92  The Closed Loop "):
            self.assertEqual(ds.bare_title(raw, "Dream"), "The Closed Loop", raw)

    def test_other_titles_stay_as_they_are(self):
        for raw in ("The Velvet Switchboard", "Dreaming #2 of the Sea", "Tale #3 Otter",
                    "Operation Wildflower Rush"):
            self.assertEqual(ds.bare_title(raw, "Dream"), raw.strip())
        self.assertEqual(ds.bare_title("Tale #3 Otter", "Tale"), "Otter")


@unittest.skipIf(upload_dream is None, "needs the google packages")
class UploadTitleTest(unittest.TestCase):
    def test_label_is_added_once(self):
        self.assertEqual(upload_dream.numbered_title("Dream", 93, "The Velvet Switchboard"),
                         "Dream #93 The Velvet Switchboard")
        self.assertEqual(upload_dream.numbered_title("Dream", 92, "Dream #92 The Closed Loop"),
                         "Dream #92 The Closed Loop")


class SavedTitlesTest(unittest.TestCase):
    """A project labelled Dream, with two imported videos #1-#2."""

    def setUp(self):
        shutil.rmtree(_ROOT, ignore_errors=True)
        (_ROOT / "config").mkdir(parents=True)
        self.data = _ROOT / "projects" / PROJECT / "_data"
        (self.data / "youtube").mkdir(parents=True)
        (_ROOT / "config" / "config.json").write_text(json.dumps({
            "projects_root": str(_ROOT / "projects"),
            "ollama_url": "http://127.0.0.1:9", "comfyui_url": "http://127.0.0.1:9",
            "creative_model": "none", "vision_model": "none"}), encoding="utf-8")
        (self.data / "youtube" / "upload_template.json").write_text(
            json.dumps({"episode_label": "Dream"}), encoding="utf-8")
        titles = ["Dream #01 Corridors", "Dream #02 Falling"]
        (self.data / "index.json").write_text(json.dumps([
            {"number": i + 1, "title": t, "youtube_id": f"yt{i}", "published": True, "imported": True}
            for i, t in enumerate(titles)]), encoding="utf-8")
        for i, t in enumerate(titles):
            (self.data / f"spec_{i + 1:03d}.json").write_text(
                json.dumps({"number": i + 1, "title": t, "source": "youtube"}), encoding="utf-8")
        ds.resolve_project_globals(PROJECT)

    def test_new_ideas_are_saved_bare(self):
        ds.commit_concepts_response(PROJECT, 2, [
            {"title": "Dream #3 The Closed Loop", "idea": "A loop", "line": "Again."},
            {"title": "The Velvet Switchboard", "idea": "A switchboard", "line": "Hello."}])
        self.assertEqual([e["title"] for e in ds.list_concept_entries()],
                         ["The Closed Loop", "The Velvet Switchboard"])

    def test_an_idea_typed_with_the_label_is_saved_bare(self):
        ds.commit_concepts_response(PROJECT, 1, [{"title": "A", "idea": "B", "line": "C"}])
        ds.set_concept_idea(3, "Dream #3: The Closed Loop", "A loop", "Again.")
        self.assertEqual(ds.list_concept_entries()[0]["title"], "The Closed Loop")

    def test_the_model_is_shown_bare_titles(self):
        p = ds.build_concepts_request_payload(PROJECT, 1, web_search_available=False)
        text = json.dumps(p)
        self.assertIn("#1 Corridors", text)
        self.assertNotIn("Dream #01", text)
        self.assertEqual([e["title"] for e in ds.recent_titles_for_dedup()], ["Corridors", "Falling"])

    def test_a_script_title_is_saved_bare_but_an_imported_one_is_kept(self):
        spec = {"title": "Dream #3 The Closed Loop"}
        try:
            ds._validate_and_normalize_spec(3, spec)
        except SystemExit:
            pass   # missing fields: the title is settled before those checks
        self.assertEqual(spec["title"], "The Closed Loop")
        imported = {"title": "Dream #01 Corridors", "source": "youtube"}
        try:
            ds._validate_and_normalize_spec(1, imported)
        except SystemExit:
            pass
        self.assertEqual(imported["title"], "Dream #01 Corridors")


class ListTitleTest(unittest.TestCase):
    def test_the_list_shows_titles_without_the_label(self):
        page = web_ui.INDEX_HTML
        body = re.search(r"function taleTitle\(row\) \{.*?\n\}", page, re.S).group(0)
        self.assertIn("videoLabel()", body)
        self.assertIn("new RegExp", body)

    def test_needs_you_uses_the_project_word(self):
        self.assertIn("${videoLabel(toRender.length !== 1)} ready to render", web_ui.INDEX_HTML)
        self.assertNotIn("Tale${toRender.length", web_ui.INDEX_HTML)


if __name__ == "__main__":
    unittest.main()
