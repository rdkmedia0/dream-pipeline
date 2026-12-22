"""F, M and L pictures on a Tale not yet saved as fml, and picture prompts
written one at a time or all at once (v1.13.2).

Run from the repo root:  python -m unittest discover -s tests

The user (22 December 2026): on a Tale saved as Text only, Generate F, a
prompt, Generate now: it ran, but no picture showed. Auto-generate missing
content then wrote the picture prompts and the F picture appeared. The
picture was there all along; the row looked for F/M/L pictures only when
the saved script said fml. And: "There should be an option to generate
single prompts or all for the images".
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
import web_ui  # noqa: E402

PROJECT = "PicturePromptsTest"
NUMBER = 205
SCRIPT = ("[Scene Setup]: A hedgehog on a garden wall at dawn.\n\n"
          "[Timeline & Audio Sync]:\n"
          "00:00-00:06:\n- Video: The hedgehog's mouth opens as it shouts at the sun.\n"
          "- Audio: Voice A [Hedgehog]: \"Too bright!\"\n")
PAGE = Path(web_ui.__file__).read_text(encoding="utf-8")


def tearDownModule():
    shutil.rmtree(_ROOT, ignore_errors=True)


class _Case(unittest.TestCase):
    def setUp(self):
        shutil.rmtree(_ROOT, ignore_errors=True)
        (_ROOT / "config").mkdir(parents=True)
        self.data = _ROOT / "projects" / PROJECT / "_data"
        self.data.mkdir(parents=True)
        (_ROOT / "config" / "config.json").write_text(json.dumps({
            "projects_root": str(_ROOT / "projects"), "ollama_url": "http://127.0.0.1:9",
            "comfyui_url": "http://127.0.0.1:9", "creative_model": "none", "vision_model": "none"}),
            encoding="utf-8")
        ds.resolve_project_globals(PROJECT)
        self.spec_path = self.data / f"spec_{NUMBER}.json"
        self.spec_path.write_text(json.dumps({
            "number": NUMBER, "title": "Too Bright", "premise": "p", "positive_prompt": SCRIPT,
            "negative_prompt": "text overlay, subtitles", "description": "d", "tags": "t",
            "workflow": "fp8_t2v"}), encoding="utf-8")

    def row(self):
        return web_ui.h_manage_rows({"project": [PROJECT], "numbers": [str(NUMBER)]}, {})["rows"][0]


class PictureShowsTest(_Case):
    def test_a_new_f_picture_shows_on_a_tale_saved_as_text_only(self):
        ds.replace_slot_image(NUMBER, "first", b"new F", ".png")
        row = self.row()
        self.assertEqual(row["workflow"], "fp8_t2v")          # still saved as Text only
        self.assertEqual(row["slot_has_image"], {"first": True, "middle": False, "last": False})
        self.assertEqual(ds.resolve_slot_image_lenient(NUMBER, "fp8_t2v", "first").read_bytes(), b"new F")


class WritePromptsTest(_Case):
    def answer(self, kf):
        return mock.patch.object(ds, "_creative_completion",
                                 return_value=({"fml2v_keyframe_prompts": kf}, []))

    def draft(self, slots, fields=None, type_="fml"):
        return web_ui.h_draft_keyframe_prompts({}, {
            "project": PROJECT, "number": NUMBER, "type": type_, "slots": slots, "fields": fields or {}})

    def test_one_prompt_comes_back_and_the_others_are_kept(self):
        with self.answer({"first": "AI first"}) as call:
            r = self.draft(["first"], {"first": "", "middle": "it squints", "last": "it sleeps"})
        self.assertEqual(r, {"prompts": {"first": "AI first"}})
        sent = call.call_args[0][0]
        self.assertIn("already written: ['middle', 'last']", sent)

    def test_all_three_come_back(self):
        kf = {"first": "F", "middle": "M", "last": "L"}
        with self.answer(kf):
            r = self.draft(["first", "middle", "last"], {"first": "old", "middle": "", "last": ""})
        self.assertEqual(r["prompts"], kf)

    def test_nothing_is_saved(self):
        before = self.spec_path.read_text(encoding="utf-8")
        with self.answer({"first": "F", "middle": "M", "last": "L"}):
            self.draft(["middle"])
        self.assertEqual(self.spec_path.read_text(encoding="utf-8"), before)

    def test_needs_a_script_and_pictures(self):
        self.spec_path.unlink()
        with self.assertRaises(SystemExit) as e:
            self.draft(["first"])
        self.assertIn("write the script first", str(e.exception))
        with self.assertRaises(SystemExit):
            self.draft(["first"], type_="t2v")

    def test_the_page_offers_one_or_all(self):
        # The user (22 December): "Instead of the extra button for write all
        # prompts and Write prompt. Add another tick box next to Generate F,
        # M, L for Write Prompt." Generate now writes the ticked ones first.
        self.assertIn('("POST", "/api/manage/draft-keyframe-prompts"): h_draft_keyframe_prompts', PAGE)
        self.assertIn("chip('mf-write-tick', 'write', 'Write prompt',", PAGE)
        self.assertIn("async function writeSlotPrompts(number, slots)", PAGE)
        self.assertIn("const ok = await writeSlotPrompts(number, toWrite);", PAGE)
        self.assertIn("if (write && !await writeSlotPrompts(number, [slot])) return;", PAGE)
        self.assertNotIn("mf-write-all-prompts-btn", PAGE)
        self.assertNotIn("mf-write-prompt-btn", PAGE)
        self.assertNotIn("Write all prompts", PAGE)

    def test_previous_image(self):
        # The user: "Earlier (1) should be previous image".
        # v1.13.13: a history badge on the picture, with the count.
        self.assertIn("corner('mf-pic-hist', 'history', `Previous images, ${picture.earlier}`", PAGE)
        self.assertNotIn("under Earlier", PAGE)


class WorkflowHowTest(unittest.TestCase):
    """The user (22 December): "1 picture and 3 pictures are missing info
    about how they work in manage". Text only said what it does; the other
    two said nothing, and the ? was a tooltip a phone never shows."""

    def test_each_picture_type_says_how_it_works(self):
        self.assertIn("const WORKFLOW_HOW = {", PAGE)
        self.assertIn("'One key frame guides the video: it starts from this picture. '", PAGE)
        self.assertIn("'Three key frames guide the video: First (F), Middle (M) and Last (L). '", PAGE)
        self.assertIn("'Weight sets how closely the video matches each picture. '", PAGE)
        self.assertIn('<p class="mf-wf-none mf-wf-how muted">${WORKFLOW_HOW[type]}</p>', PAGE)
        self.assertIn('aria-label="Weight: how closely the video matches this picture, 0 to 1"', PAGE)


class OneGenerateTest(unittest.TestCase):
    """The user (22 December): "what is the point of having both of the
    generate buttons, i think the single generate now is enough since it
    generates the selected frame". Online photo drew F with Gemini; Generate
    now draws it with whatever draws F (Settings or the Tale), Gemini
    included, and says which before it starts."""

    def test_no_online_photo(self):
        self.assertNotIn("mf-online-photo-btn", PAGE)
        self.assertNotIn("fetchSlotReferencePhoto", PAGE)
        self.assertNotIn("/api/manage/reference-photo", PAGE)
        self.assertFalse(hasattr(ds, "generate_reference_image_to_slot"))
        self.assertIn('onclick="generateTickedKeyframes(${row.number})"', PAGE)


class StartFromTest(_Case):
    """The user (22 December), after Tale #147's L drifted from F once and
    every redraw from that L kept the drift, then on the Start from menus:
    "this is confusing maybe change it for another tick box called
    reference image, if it is selected then all generations use that for
    the base, only one can be selected at a time, if none selected it uses
    either F or last render as available."
    """

    def setUp(self):
        super().setUp()
        for slot in ("first", "middle", "last"):
            ds.replace_slot_image(NUMBER, slot, slot.encode(), ".png")

    def base(self, slot, base=None):
        path = ds.keyframe_base_path(NUMBER, "fml2v", slot, base)
        return path.read_bytes() if path else None

    def test_defaults(self):
        self.assertEqual(self.base("first"), b"first")       # F: its own picture
        self.assertEqual(self.base("middle"), b"first")      # M and L: F
        self.assertEqual(self.base("last"), b"first")
        ds.delete_slot_image(NUMBER, "first")
        self.assertIsNone(self.base("first"))                # no F picture: its prompt

    def test_choices(self):
        self.assertEqual(self.base("last", "middle"), b"middle")
        self.assertEqual(self.base("first", "last"), b"last")      # any frame can be the reference
        self.assertEqual(self.base("middle", "last"), b"last")
        self.assertEqual(self.base("last", "own"), b"last")
        self.assertEqual(self.base("last", "last"), b"last")
        self.assertIsNone(self.base("first", "prompt"))

    def test_refused(self):
        for slot, base in (("middle", "prompt"), ("image", "first"), ("middle", "x")):
            with self.assertRaises(SystemExit):
                self.base(slot, base)
        ds.delete_slot_image(NUMBER, "middle")
        with self.assertRaises(SystemExit) as e:
            self.base("last", "middle")
        self.assertIn("M has no picture to start from", str(e.exception))
        ds.delete_slot_image(NUMBER, "first")
        with self.assertRaises(SystemExit):
            self.base("last")                                # M and L need an F

    def test_generate_now_draws_from_it(self):
        import generate_dream
        seen = {}

        def draw(spec, role, prompt_text, dest_path, reference_path=None):
            seen["from"] = reference_path.read_bytes() if reference_path else None
            Path(dest_path).write_bytes(b"new L")
        with mock.patch.object(generate_dream, "generate_one_keyframe_candidate", draw):
            web_ui.h_manage_generate_keyframe_image({}, {
                "project": PROJECT, "number": NUMBER, "type": "fml", "slot": "last",
                "prompt_text": "Keep everything, but dig.", "base": "middle"})
            self.assertEqual(seen["from"], b"middle")
            web_ui.h_manage_generate_keyframe_image({}, {
                "project": PROJECT, "number": NUMBER, "type": "fml", "slot": "last",
                "prompt_text": "Keep everything, but dig."})
            self.assertEqual(seen["from"], b"first")
        self.assertEqual(ds.resolve_slot_image_lenient(NUMBER, "fml2v", "last").read_bytes(), b"new L")

    def test_the_page(self):
        self.assertIn("chip('mf-ref-tick', 'pin', 'Reference',", PAGE)
        self.assertIn('<input type="checkbox" class="${cls}" data-slot="${slot}"${attrs}>', PAGE)
        self.assertIn("el.checked = on && el.dataset.slot === slot;", PAGE)       # one at a time
        self.assertIn("if (ref) return ref === slot ? 'own' : ref;", PAGE)
        self.assertIn("return 'first';", PAGE)
        self.assertNotIn("mf-base-row", PAGE)
        self.assertIn("base: bases[slots[i]],", PAGE)
        self.assertIn("prompt_text: promptText, base,", PAGE)


class ReservePointsToTheTalePageTest(unittest.TestCase):
    """The user (22 December), on the render question: "what does this
    mean, where is videos so that one can be restored?" The Reserve list
    is on the Tale's page, under its video; the old Videos tab is gone."""

    def test_no_videos_tab_in_the_wording(self):
        self.assertNotIn("under the player in Videos", PAGE)
        self.assertNotIn("(Videos, under the player)", PAGE)
        self.assertNotIn("Select it in Videos", PAGE)
        self.assertIn("'s page`", PAGE)
        self.assertIn("under the video (Reserve). ` +", PAGE)


class PreviousImageButtonsTest(unittest.TestCase):
    """The user (22 December), on the previous-images window: "this menu is
    a little confusing, which will it delete?" Use and Delete act on the
    previous picture, so they sit under it and say so; Close stays apart."""

    def test_buttons_under_the_previous_picture(self):
        i = PAGE.index('<img src="${address(p)}" alt="The previous image">')
        j = PAGE.index('</figure>', i)
        under = PAGE[i:j]
        # "This should just say use and delete": where they sit says which picture.
        self.assertIn('id="earlier-use" class="btn-primary" aria-label="Use the previous picture">Use</button>', under)
        self.assertIn('id="earlier-delete" aria-label="Delete the previous picture">Delete</button>', under)
        self.assertNotIn("earlier-close", under)
        self.assertNotIn(">Use this one<", PAGE)


if __name__ == "__main__":
    unittest.main()


class FrameButtonsTest(unittest.TestCase):
    """The user (22 December): "instead of use as. we could have an arrow on
    the image ... to move the images left or right", "Previous image button
    could also appear on the image as an icon for history and a number",
    "the X to delete could be an X or trash can top right of each image"."""

    def test_the_picture_carries_its_buttons(self):
        self.assertNotIn("Use as...</option>", PAGE)
        self.assertIn("corner('mf-pic-del', 'trash', 'Remove this picture',", PAGE)
        self.assertIn("`Swap with ${SLOT_LETTER[to]}`", PAGE)
        self.assertIn("renameSlotImage(${number}, '${workflow}', '${slot}', '${to}')", PAGE)
        # F has no left arrow and L no right one: there is nothing there.
        self.assertIn("const to = FML2V_SLOTS[at + dir];", PAGE)
        self.assertIn("return fml && hasImage && to", PAGE)
        # The Reference is a picture, so a swap takes it along.
        self.assertIn("state.refSlot[number] = ref === fromSlot ? toSlot : fromSlot;", PAGE)

    def test_chips_are_still_the_ticks_generate_now_reads(self):
        self.assertIn("chip('mf-gen-tick', 'draw', 'Draw',", PAGE)
        self.assertIn("const ticked = tickedOf('mf-gen-tick');", PAGE)
        self.assertIn('<input type="range" min="0" max="1" step="0.05"', PAGE)
        self.assertNotIn('<input type="number" min="0" max="1" step="0.05"', PAGE)

    def test_a_phone_shows_one_frames_settings(self):
        self.assertIn("function selectSlot(number, slot)", PAGE)
        self.assertIn("getComputedStyle(slotEl).display === 'contents'", PAGE)
        css = (Path(web_ui.__file__).parent / "static" / "app.css").read_text(encoding="utf-8")
        self.assertIn("#tale-page .mf-wf-fml .mf-slot { display: contents; }", css)
        # v1.13.17: by the Workflow box's own width, so a narrow box beside
        # the idea on a wide screen gets this layout too.
        self.assertIn("#tale-page td.mf-images { container: wfbox / inline-size; }", css)
        self.assertIn("@container wfbox (width <= 600px) {\n  #tale-page .mf-wf-fml { gap: 6px 8px; }", css)
        self.assertIn("@container wfbox (width > 600px) {\n  #tale-page .mf-wf-fml { row-gap: 0; }", css)
        self.assertIn("#tale-page .mf-wf-fml .mf-slot.mf-sel > .mf-ctl { display: flex; }", css)


class ReferenceSaysWhatItDoesTest(unittest.TestCase):
    """The user (22 December): "i dont think it will be clear to a first
    time user. Reference info may be better as 'all new images will be
    generated from this reference.'" and "lets remove the remove all
    pictures"."""

    def test_reference_says_it_in_words(self):
        self.assertIn("const REF_NOTE = 'All new images will be generated from this reference.';", PAGE)
        self.assertIn("chip('mf-ref-tick', 'pin', 'Reference', REF_NOTE,", PAGE)
        self.assertIn('<p class="mf-ref-note">${REF_NOTE}</p>', PAGE)
        css = (Path(web_ui.__file__).parent / "static" / "app.css").read_text(encoding="utf-8")
        # Off, it takes no room. Side by side it is on the picture itself
        # ("maybe the text could appear on the image itself") and the three
        # frames share rows, so the prompts stay level.
        self.assertIn(".mf-slot:has(.mf-ref-tick:checked) .mf-ref-note { display: block; }", css)
        self.assertIn(".mf-ref-note { display: none;", css)
        self.assertIn('<span class="mf-pic-ref-long">${REF_NOTE}</span>', PAGE)
        self.assertIn("#tale-page .mf-wf-fml .mf-pic-ref-long { display: inline; }", css)
        self.assertIn("#tale-page .mf-wf-fml .mf-slot { display: grid; grid-template-rows: subgrid; grid-template-columns: minmax(0, 1fr); grid-row: span 6;", css)
        self.assertIn("#tale-page .mf-wf-fml .mf-slot > .mf-ctl { display: contents; }", css)
        self.assertIn("const refNote = fml ? `<p class=\"mf-ref-note\">${REF_NOTE}</p>` : '';", PAGE)

    def test_no_remove_all_pictures(self):
        self.assertNotIn("Remove all pictures\n", PAGE)
        self.assertNotIn("deleteSlotImagesBulk", PAGE)
        self.assertNotIn("getRowImageItems", PAGE)

