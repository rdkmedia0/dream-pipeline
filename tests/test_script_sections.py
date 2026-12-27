"""Adding and removing a section of a script (v1.41.0).

Run from the repo root:  python -m unittest discover -s tests

Nobody should have to know how a format is written: the form asks what
happens and what is said, and the page's own JavaScript (run under Node here)
puts it into the script as that format wants it. What it writes is checked
against script_formats.py, which decides what a script's format is.
"""
import json
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "_pipeline"))
import script_formats  # noqa: E402

PAGE = (ROOT / "_pipeline" / "web_ui.py").read_text(encoding="utf-8")

TIMELINE = """[Scene Setup]: A barn at night.

[Timeline & Audio Sync]:
00:00-00:06:
- Video: The owl sits still.
- Audio: Voice A [the owl, low voice]: "All quiet."
00:06-00:12:
- Video: It blinks.
- Audio: A low hum."""
PLAY = script_formats.example("screenplay")
FLOW = script_formats.example("paragraph")


def js_block(start, end):
    i = PAGE.index(start)
    return PAGE[i:PAGE.index(end, i)]


@unittest.skipUnless(shutil.which("node"), "needs Node")
class ScriptSectionsTest(unittest.TestCase):
    def js(self, name, *args):
        code = ("const esc = s => String(s);\n" + js_block("const SCRIPT_TIME", "// The form behind \"Add a section\"")
                + f"\nlet out; try {{ out = {{ ok: {name}(...{json.dumps(args)}) }}; }} catch (e) {{ out = {{ error: e.message }}; }}"
                + "\nconsole.log(JSON.stringify(out));")
        run = subprocess.run(["node", "-"], input=code, capture_output=True, text=True, encoding="utf-8", timeout=30)
        self.assertEqual(run.returncode, 0, run.stderr)
        return json.loads(run.stdout)

    def add(self, text, kind, seconds=24, after=None, **sec):
        return self.js("addScriptSection", text, kind, sec, seconds, after)

    def test_a_step_is_added_at_the_end_with_both_lines(self):
        out = self.add(TIMELINE, "timeline", **{"from": 12, "to": 24}, seen="It flies off")["ok"]
        self.assertEqual(out, TIMELINE + "\n00:12-00:24:\n- Video: It flies off.\n- Audio: No speech.")

    def test_the_steps_around_a_new_one_make_room(self):
        out = self.add(TIMELINE, "timeline", **{"from": 4, "to": 8}, seen="A mouse runs by.", words="Hello", who="the mouse", how="squeaky")["ok"]
        self.assertIn("00:00-00:04:\n- Video: The owl sits still.", out)
        self.assertIn('00:04-00:08:\n- Video: A mouse runs by.\n- Audio: Voice B [mouse, squeaky]: "Hello"\n00:08-00:12:\n- Video: It blinks.', out)

    def test_a_speaker_the_script_has_keeps_its_voice(self):
        speakers = self.js("scriptSpeakers", TIMELINE, "timeline")["ok"]
        self.assertEqual([s["head"] for s in speakers], ["Voice A [the owl, low voice]"])
        out = self.add(TIMELINE, "timeline", **{"from": 12, "to": 24}, seen="It nods.", words='Still "quiet".', voice=speakers[0]["head"])["ok"]
        self.assertTrue(out.endswith("- Audio: Voice A [the owl, low voice]: \"Still 'quiet'.\""))

    def test_times_that_cannot_work_say_why(self):
        for times, said in (((6, 6), "after the start"), ((12, 30), "ends at 0:24"), ((None, 6), "minutes and seconds"), ((0, 12), "already a step at 0:00\u20130:06")):
            got = self.add(TIMELINE, "timeline", **{"from": times[0], "to": times[1]}, seen="x")
            self.assertIn(said, got.get("error", ""), times)

    def test_the_offered_times(self):
        self.assertEqual(self.js("scriptNextTimes", "", 24)["ok"], {"from": 0, "to": 24})
        self.assertEqual(self.js("scriptNextTimes", TIMELINE, 24)["ok"], {"from": 12, "to": 24})
        self.assertEqual(self.js("scriptNextTimes", TIMELINE, 12)["ok"], {"from": 9, "to": 12})

    def test_a_paragraph_turned_into_a_timeline_takes_a_section(self):
        # One step over the whole length: a new one gets its second half.
        text = script_formats.convert(FLOW, "timeline", 24)
        times = self.js("scriptNextTimes", text, 24)["ok"]
        out = self.add(text, "timeline", **times, seen="It sleeps.", scene="A barn")["ok"]
        self.assertTrue(out.startswith("[Scene Setup]: A barn.\n\n[Timeline & Audio Sync]:\n00:00-00:12:"))
        self.assertIn("\n00:12-00:24:\n- Video: It sleeps.", out)

    def test_a_screenplay_section(self):
        chunks = self.js("scriptChunks", PLAY, "screenplay")["ok"]
        self.assertEqual(len(chunks), 6)      # heading, action, OWL, action, OWL, action
        speakers = self.js("scriptSpeakers", PLAY, "screenplay")["ok"]
        self.assertEqual([s["head"] for s in speakers], ["OWL (low, slow voice)"])
        out = self.add(PLAY, "screenplay", after=2, seen="A mouse runs by", words="Hi", who="the mouse", how="squeaky")["ok"]
        self.assertIn('"Nine o\'clock. All quiet."\n\nA mouse runs by.\n\nMOUSE (squeaky)\n"Hi"\n\nThe owl blinks once', out)
        self.assertIsNone(script_formats.problem("screenplay", out))

    def test_a_paragraph_section_goes_after_its_sentence(self):
        chunks = [c["text"] for c in self.js("scriptChunks", FLOW, "paragraph")["ok"]]
        self.assertIn('It blinks once, unhurried.', chunks)
        self.assertTrue(chunks[1].endswith('"Nine o\'clock. All quiet."'))      # a quote isn't cut in two
        out = self.add(FLOW, "paragraph", after=2, seen="A mouse runs by", words="Hi", who="mouse", how="squeaky")["ok"]
        self.assertIn('It blinks once, unhurried. A mouse runs by. The mouse (squeaky) says, "Hi" Then it tilts', out)
        self.assertIsNone(script_formats.problem("paragraph", out))
        # What it wrote can still be changed into the other formats.
        self.assertIn('MOUSE (squeaky)\n"Hi"', script_formats.convert(out, "screenplay", 24))

    def test_an_empty_script_starts_in_its_format(self):
        sec = dict(scene="A barn at night", seen="An owl blinks. It nods", words="Hi", who="owl", how="low")
        for kind in script_formats.IDS:
            out = self.add("", kind, **{"from": 0, "to": 24}, **sec)["ok"]
            self.assertEqual(script_formats.of_text(out), kind)
            for words in ("A barn at night.", "It nods.", "Hi"):
                self.assertIn(words, out)

    def test_removing_a_step_gives_its_time_to_the_one_before(self):
        lines = TIMELINE.split("\n")
        out = self.js("removeScriptPart", TIMELINE, "timeline", lines.index("00:06-00:12:"), "step")["ok"]
        self.assertNotIn("It blinks", out)
        self.assertIn("00:00-00:12:", out)
        out = self.js("removeScriptPart", TIMELINE, "timeline", lines.index("00:00-00:06:"), "step")["ok"]
        self.assertIn("[Timeline & Audio Sync]:\n00:00-00:12:\n- Video: It blinks.", out)

    def test_a_step_keeps_an_audio_line_when_its_words_go(self):
        i = next(k for k, line in enumerate(TIMELINE.split("\n")) if "Voice A" in line)
        out = self.js("removeScriptPart", TIMELINE, "timeline", i, "line")["ok"]
        self.assertIn("- Video: The owl sits still.\n- Audio: No speech.\n00:06", out)

    def test_a_spoken_line_in_a_screenplay_goes_with_its_name(self):
        i = PLAY.split("\n").index('"Nine o\'clock. All quiet."')
        out = self.js("removeScriptPart", PLAY, "screenplay", i, "line")["ok"]
        self.assertEqual(out.count("OWL ("), 1)
        self.assertNotIn("\n\n\n", out)

    def test_times_as_people_type_them(self):
        for typed, seconds in (("6", 6), ("0:06", 6), ("00:12", 12), ("1:05", 65), ("0:75", None), ("six", None), ("", None)):
            self.assertEqual(self.js("scSeconds", typed)["ok"], seconds, typed)


if __name__ == "__main__":
    unittest.main()
