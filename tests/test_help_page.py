"""Help (v1.14.0).

Run from the repo root:  python -m unittest discover -s tests

Help is one part per page of the tool, as numbered steps with screenshots
in light and dark (sandbox/help_shots.mjs takes them). Settings links into
it, so a renamed id or a missing picture would show as a dead link or an
empty frame on a phone, where nobody sees a console.
"""
import email.utils
import re
import shutil
import subprocess
import sys
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _test_root import ROOT as _ROOT  # noqa: E402  (before dream_step, see there)

import dream_step as ds  # noqa: E402
import web_ui  # noqa: E402

HELP = (ds.PIPELINE_DIR / "help.html").read_text(encoding="utf-8")
PICTURES = ds.PIPELINE_DIR / "help"
SOURCE = Path(web_ui.__file__).read_text(encoding="utf-8")
IDS = set(re.findall(r'\sid="([^"]+)"', HELP))


def webp_size(path):
    """(width, height) of a WebP file, read from its header: lossy (VP8),
    lossless (VP8L) or extended (VP8X)."""
    data = Path(path).read_bytes()[:30]
    kind = data[12:16]
    if kind == b"VP8 ":
        return (int.from_bytes(data[26:28], "little") & 0x3FFF, int.from_bytes(data[28:30], "little") & 0x3FFF)
    if kind == b"VP8L":
        bits = int.from_bytes(data[21:25], "little")
        return ((bits & 0x3FFF) + 1, ((bits >> 14) & 0x3FFF) + 1)
    if kind == b"VP8X":
        return (int.from_bytes(data[24:27], "little") + 1, int.from_bytes(data[27:30], "little") + 1)
    raise ValueError(f"{path} is not a WebP file")


class HelpLinks(unittest.TestCase):
    def test_every_settings_link_lands_on_a_part(self):
        anchors = set(re.findall(r"stHelpLink\('([a-z0-9-]+)'", SOURCE))
        self.assertTrue({"setup-comfyui", "setup-gemini", "setup-youtube"} <= anchors)
        self.assertEqual(anchors - IDS, set())

    def test_every_link_inside_help_lands(self):
        targets = set(re.findall(r'href="#([^"]+)"', HELP))
        self.assertEqual(targets - IDS, set())

    def test_a_chip_for_every_part_in_order(self):
        chips = re.findall(r'<a href="#([a-z-]+)">', HELP[HELP.index("<nav"):HELP.index("</nav>")])
        parts = re.findall(r'<section id="([a-z-]+)">', HELP)
        self.assertEqual(chips, parts)
        self.assertEqual(len(parts), 11)
        self.assertEqual(parts[-1], "faq")

    def test_no_id_twice(self):
        ids = re.findall(r'\sid="([^"]+)"', HELP)
        self.assertEqual(sorted(ids), sorted(set(ids)))

    def test_every_control_has_a_name_and_says_what_it_does(self):
        # What Find lists: a row without one of the two would be an empty hit.
        rows = HELP.count("<dt>")
        self.assertGreater(rows, 100)
        self.assertEqual(len(re.findall(r"<div><dt>.+?</dt><dd>.+?</dd></div>", HELP)), rows)

    def test_every_question_has_an_answer(self):
        questions = re.findall(r'<details class="faq"><summary>(.*?)</summary><p>(.*?)</p></details>', HELP)
        self.assertGreaterEqual(len(questions), 20)
        for question, answer in questions:
            with self.subTest(question=question):
                self.assertTrue(question.endswith("?") and answer.strip())

    def test_the_place_a_control_is_in_exists(self):
        # Help names these; a renamed button would send people looking for it.
        for name in ("Research & add ideas", "Edit the list", "Rewrite this", "Change number", "Use for all unapproved",
                     "Move to the schedule's dates", "Compare with YouTube", "Get AI review", "Check files again",
                     "Previous renders kept", "Learn from top videos", "Use as guides", "New motion"):
            with self.subTest(name=name):
                self.assertTrue(name in SOURCE or name.replace("&", "&amp;") in SOURCE)


class HelpPictures(unittest.TestCase):
    def test_every_picture_exists_in_light_and_dark(self):
        names = set(re.findall(r'/help/([a-z0-9-]+)-(?:light|dark)\.webp', HELP))
        self.assertGreaterEqual(len(names), 10)
        for name in sorted(names):
            for scheme in ("light", "dark"):
                with self.subTest(picture=f"{name}-{scheme}"):
                    self.assertTrue((PICTURES / f"{name}-{scheme}.webp").is_file())
                    self.assertIn(f"/help/{name}-{scheme}.webp", HELP)

    def test_dark_is_chosen_by_the_device(self):
        # The <source> must come before its <img>, or a dark phone gets the
        # light picture.
        for block in re.findall(r"<picture>.*?</picture>", HELP, re.S):
            with self.subTest(block=block[:60]):
                self.assertRegex(block, r'^<picture><source srcset="/help/[a-z0-9-]+-dark\.webp" '
                                        r'media="\(prefers-color-scheme: dark\)"><img src="/help/[a-z0-9-]+-light\.webp"')
                self.assertIn('alt="', block)

    def test_each_picture_has_its_own_size(self):
        # The page keeps the room for each picture before it loads, and a
        # picture taken again at another size is not shown squashed.
        for src, width, height in re.findall(r'<img src="/help/([a-z0-9-]+\.webp)" width="(\d+)" height="(\d+)"', HELP):
            with self.subTest(picture=src):
                self.assertEqual(webp_size(PICTURES / src), (int(width), int(height)))
                dark = PICTURES / src.replace("-light.", "-dark.")
                self.assertEqual(webp_size(dark), (int(width), int(height)))
        self.assertEqual(len(re.findall(r"<img ", HELP)), len(re.findall(r'<img src="/help/[a-z0-9-]+\.webp" width="\d+" height="\d+"', HELP)))

    def test_no_picture_left_over(self):
        used = set(re.findall(r'/help/([a-z0-9-]+\.webp)', HELP))
        on_disk = {p.name for p in PICTURES.glob("*.webp")}
        self.assertEqual(on_disk - used, set())


class HelpPictureRoute(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # A real server on a free port, reading a throwaway config only.
        assert ds.CONFIG_PATH.is_relative_to(_ROOT), ds.CONFIG_PATH
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), web_ui.Handler)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()
        cls.base = f"http://127.0.0.1:{cls.server.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def get(self, path, headers=None):
        try:
            with urllib.request.urlopen(urllib.request.Request(self.base + path, headers=headers or {}), timeout=10) as r:
                return r.status, r.headers, r.read()
        except urllib.error.HTTPError as e:
            return e.code, e.headers, e.read()

    def test_serves_a_picture(self):
        name = sorted(PICTURES.glob("*.webp"))[0].name
        status, headers, data = self.get(f"/help/{name}")
        self.assertEqual(status, 200)
        self.assertEqual(headers["Content-Type"], "image/webp")
        self.assertEqual(data, (PICTURES / name).read_bytes())

    def test_a_kept_picture_is_asked_about_not_kept_blindly(self):
        # A retaken picture keeps its name: a browser must ask, and gets the
        # new file once the one on disk is newer than its copy.
        name = sorted(PICTURES.glob("*.webp"))[0].name
        status, headers, _ = self.get(f"/help/{name}")
        self.assertEqual(headers["Cache-Control"], "no-cache")
        kept = headers["Last-Modified"]
        status, _, data = self.get(f"/help/{name}", {"If-Modified-Since": kept})
        self.assertEqual((status, data), (304, b""))
        older = email.utils.formatdate(int((PICTURES / name).stat().st_mtime) - 60, usegmt=True)
        status, _, data = self.get(f"/help/{name}", {"If-Modified-Since": older})
        self.assertEqual(status, 200)
        self.assertEqual(self.get(f"/help/{name}", {"If-Modified-Since": "not a date"})[0], 200)

    def test_missing_picture_is_404(self):
        self.assertEqual(self.get("/help/no-such-picture.webp")[0], 404)

    def test_only_a_bare_name_is_served(self):
        for path in ("/help/..%2Fhelp.html", "/help/../web_ui.py", "/help/%2e%2e%2fweb_ui.py",
                     "/help/x.webp/../../web_ui.py", "/help/help.html"):
            with self.subTest(path=path):
                status, _headers, data = self.get(path)
                self.assertNotEqual(status, 200)
                self.assertNotIn(b"BaseHTTPRequestHandler", data)

    def test_help_page_itself(self):
        status, headers, data = self.get("/help")
        self.assertEqual(status, 200)
        self.assertIn(b'id="setup-youtube"', data)


@unittest.skipUnless(shutil.which("node"), "Node is not installed")
class HelpScript(unittest.TestCase):
    def test_scripts_parse(self):
        scripts = re.findall(r"<script>(.*?)</script>", HELP, re.S)
        self.assertEqual(len(scripts), 2)
        for script in scripts:
            r = subprocess.run(["node", "--check", "-"], input=script, capture_output=True,
                               text=True, encoding="utf-8")
            self.assertEqual(r.returncode, 0, r.stderr)


if __name__ == "__main__":
    unittest.main()
