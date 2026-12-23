"""The phone layout lives half in app.css and half in web_ui.py's script.
These catch the ways the two can drift apart without anything looking
wrong on a desktop."""
import re
import unittest
from pathlib import Path

PIPELINE = Path(__file__).resolve().parent.parent / "_pipeline"
CSS = (PIPELINE / "static" / "app.css").read_text(encoding="utf-8")
PAGE = (PIPELINE / "web_ui.py").read_text(encoding="utf-8")


class PhoneLayoutTest(unittest.TestCase):
    def test_script_and_styles_switch_at_the_same_width(self):
        script = re.search(r"phoneLayout = window\.matchMedia\('\(max-width: (\d+)px\)'\)", PAGE).group(1)
        self.assertEqual({script}, set(re.findall(r"@media[^{]*max-width: (\d+)px\) \{", CSS)))

    def test_every_hover_style_is_for_a_mouse_only(self):
        """On a touch screen a hover style sticks after the tap."""
        loose = [line.strip() for line in CSS.splitlines()
                 if re.match(r"\s*[^/*@\s][^{]*:hover[^{]*[{,]", line) and "scrollbar" not in line]
        # A rule's second selector line follows the one that opens the query.
        self.assertEqual([".manage-table tbody tr:hover td:nth-child(2) { background: "
                          "color-mix(in srgb, var(--accent) 12%, var(--card-bg)); } }"], loose)

    def test_the_page_can_use_the_whole_phone_screen_and_still_zoom(self):
        viewport = re.search(r'<meta name="viewport" content="([^"]+)"', PAGE).group(1)
        self.assertIn("viewport-fit=cover", viewport)
        self.assertNotIn("maximum-scale", viewport)
        self.assertNotIn("user-scalable", viewport)

    def test_videos_play_in_the_page_on_an_iphone(self):
        player = re.search(r"state\.playerHtml = `<video ([^>]+)>", PAGE).group(1)
        self.assertIn("playsinline", player)


if __name__ == "__main__":
    unittest.main()
