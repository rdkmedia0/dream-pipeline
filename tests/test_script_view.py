"""The Script's formatted reading view on a Tale's page.

Run from the repo root:  python -m unittest discover -s tests

The parser is the page's own JavaScript, run under Node (skipped where Node
is missing). What matters: a script in the golden rules' shape becomes a
scene and timed beats, every line of text shows somewhere, and anything
without timed beats falls back to the plain text.
"""
import json
import shutil
import subprocess
import unittest
from pathlib import Path

PAGE = (Path(__file__).resolve().parent.parent / "_pipeline" / "web_ui.py").read_text(encoding="utf-8")

SCRIPT = """[Scene Setup]: Warm 3D animation of a birdcage in morning light.
A lime-green budgie sits on a wooden perch.

[Timeline & Audio Sync]:
00:00-00:06:
- Video: The camera dollies in; the budgie stares ahead.
- Audio: Voice A [Awkward Budgie]: "So... nice cage today."
00:06-00:12:
- Video: The budgie shifts its weight.
- Audio: Seed rattles in the tray.
00:12 - 00:24: The budgie gives up and looks at the camera.
- Audio: Voice A (deadpan): Anyway.
"""


def js_block(start, end):
    i = PAGE.index(start)
    return PAGE[i:PAGE.index(end, i)]


@unittest.skipUnless(shutil.which("node"), "needs Node")
class ScriptViewTest(unittest.TestCase):
    def run_js(self, expr):
        code = (
            "const esc = s => String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;');\n"
            + js_block("const SCRIPT_TIME", "// The form behind \"Add a section\"")
            + f"\nconsole.log(JSON.stringify({expr}));"
        )
        out = subprocess.run(["node", "-e", code], capture_output=True, text=True, timeout=30)
        self.assertEqual(out.returncode, 0, out.stderr)
        return json.loads(out.stdout)

    def test_a_script_becomes_scene_and_beats(self):
        p = self.run_js(f"parseScript({json.dumps(SCRIPT)})")
        texts = lambda parts: [x["text"] for x in parts]
        self.assertEqual(texts(p["scene"]), ["Warm 3D animation of a birdcage in morning light.",
                                             "A lime-green budgie sits on a wooden perch."])
        self.assertEqual([(b["start"], b["end"]) for b in p["beats"]],
                         [("00:00", "00:06"), ("00:06", "00:12"), ("00:12", "00:24")])
        say = p["beats"][0]["audio"][0]
        self.assertEqual((say["voice"]["name"], say["voice"]["tone"], say["voice"]["text"], say["line"]["text"]),
                         ("Voice A", "Awkward Budgie", "Voice A [Awkward Budgie]", "So... nice cage today."))
        self.assertTrue(say["line"]["quoted"])                       # edited inside its quotes
        self.assertIsNone(p["beats"][1]["audio"][0]["voice"])      # a sound, not a voice
        self.assertEqual(texts(p["beats"][2]["video"]), ["The budgie gives up and looks at the camera."])
        self.assertEqual(p["beats"][2]["audio"][0]["voice"]["tone"], "deadpan")
        self.assertEqual(p["beats"][2]["time"]["text"], "00:12 - 00:24")
        self.assertEqual(p["extra"], [])

    def test_no_line_is_lost(self):
        text = "A note before the scene.\n" + SCRIPT + "- Something odd inside the last beat"
        html = self.run_js(f"scriptHtml(parseScript({json.dumps(text)}))")
        for line in ("A note before the scene.", "Something odd inside the last beat", "So... nice cage today.",
                     "Seed rattles in the tray.", "A lime-green budgie sits on a wooden perch."):
            self.assertIn(line, html)

    def test_an_untagged_opening_is_the_scene(self):
        p = self.run_js("parseScript('Cinematic badger at its burrow.\\n00:00-00:06:\\n- Video: It digs.')")
        self.assertEqual([x["text"] for x in p["scene"]], ["Cinematic badger at its burrow."])
        self.assertEqual(p["extra"], [])

    def test_every_part_points_at_its_own_text(self):
        # A tap edits text by these positions, so each must hold exactly the
        # part shown -- otherwise an edit would land in the wrong place.
        text = SCRIPT.replace("\n", "\r\n")
        out = self.run_js(
            "(t => { const L = t.split('\\n'); const p = parseScript(t); const all = [];"
            " const add = x => all.push([x.text, L[x.at[0]].slice(x.at[1], x.at[2])]);"
            " p.scene.forEach(add); p.extra.forEach(add);"
            " p.beats.forEach(b => { add(b.time); b.video.forEach(add); b.audio.forEach(a => { if (a.voice) add(a.voice); add(a.line); }); });"
            " return all; })(" + json.dumps(text) + ")")
        self.assertGreater(len(out), 10)
        for shown, at in out:
            self.assertEqual(shown, at)

    def test_text_without_timed_beats_stays_plain(self):
        self.assertIsNone(self.run_js("parseScript('Just a paragraph about a budgie.')"))
        self.assertIsNone(self.run_js("parseScript('')"))

    def test_text_is_escaped(self):
        html = self.run_js(f"scriptHtml(parseScript({json.dumps('00:00-00:06:' + chr(10) + '- Video: <b>bold</b>')}))")
        self.assertIn("&lt;b>bold&lt;/b>", html)
        self.assertNotIn("<b>bold", html)


class ScriptViewWiringTest(unittest.TestCase):
    def test_only_the_tale_pages_script_is_formatted_and_a_tap_still_edits(self):
        start = PAGE.index("function manageCellPreviewHtml(value, field)")
        body = PAGE[start:PAGE.index("\nfunction ", start + 1)]
        self.assertIn("full && field === 'positive_prompt'", body)
        self.assertIn('onclick="expandManageCell(this)"', body)   # editing is the plain text, as before


if __name__ == "__main__":
    unittest.main()
