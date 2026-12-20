"""The Tales layout (v1.6.0): a list of Tales beside one Tale's page, four
places plus More, and the old layout kept as Classic. Its editor and player
are Manage's and the side panel's own code, moved; these catch the ways that
reuse can break, and the old layout being lost."""
import re
import unittest
from pathlib import Path

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "_pipeline"))

PIPELINE = Path(__file__).resolve().parent.parent / "_pipeline"
CSS = (PIPELINE / "static" / "app.css").read_text(encoding="utf-8")
PAGE = (PIPELINE / "web_ui.py").read_text(encoding="utf-8")


def function_body(name):
    start = PAGE.index(f"function {name}(")
    end = PAGE.find("\nfunction ", start + 1)
    return PAGE[start:end]


class TalesLayoutTest(unittest.TestCase):
    def test_tales_opens_first_and_classic_keeps_manage(self):
        menu = function_body("renderMenu")
        self.assertIn("activeKey = 'tales'", menu)
        self.assertIn("isClassicLayout()", menu)
        # The classic branch still defaults to Manage, as before 1.6.0.
        self.assertIn("visible.some(v => v.key === 'manage') ? 'manage'", menu)
        self.assertIn("setLayout('new')", menu)
        self.assertIn("data-more=\"${action}\"", function_body("toggleMoreMenu"))
        self.assertIn("item('classic'", function_body("toggleMoreMenu"))

    def test_every_place_in_the_menu_has_a_screen(self):
        nav = function_body("renderMainNav")
        places = set(re.findall(r"place\('(\w+)'", nav))
        self.assertEqual(places, {"tales", "analytics", "upload"})
        allowed = set(re.search(r"const NEW_PLACES = new Set\(\[([^\]]+)\]\)", PAGE).group(1).replace("'", "").replace(" ", "").split(","))
        self.assertTrue(places <= allowed)
        more = set(re.findall(r"item\('(\w+)'", function_body("toggleMoreMenu")))
        self.assertEqual(more, {"creative", "settings", "help", "projects", "classic"})

    def test_the_editor_reloads_without_the_numbers_box(self):
        """Saving on a Tale's page reloads through loadManageTable, which read
        a box only Manage has."""
        body = function_body("loadManageTable")
        self.assertIn("const numbersInput = document.getElementById('manage-numbers');", body)
        self.assertNotIn("document.getElementById('manage-numbers').value", body)

    def test_the_tale_page_uses_manages_own_row(self):
        body = function_body("renderTalePage")
        self.assertIn('<div id="manage-table-wrap"></div>', body)
        self.assertIn("renderManageTable();", body)

    def test_the_player_works_outside_the_side_panel(self):
        self.assertIn("if (!listCard) return;", function_body("renderListCard"))
        self.assertIn("app.addEventListener('click', onTaleVideo(onMediaClick));", PAGE)
        self.assertIn("app.addEventListener('input', onTaleVideo(onMediaInput));", PAGE)
        # Only one player card at a time: the new layout's panel is Chat only.
        side = function_body("renderSidebar")
        self.assertLess(side.index("if (inNewShell())"), side.index("sidebar-player-card"))

    def test_a_refresh_leaves_unsaved_edits_alone(self):
        body = function_body("refreshTales")
        self.assertNotIn("renderTalePage(", body)
        self.assertIn("refreshTaleHead(row)", body)

    def test_every_stage_has_a_label_and_a_colour(self):
        stages = re.findall(r"^\s+(\w+):\s+\{ label: '[^']+',\s+step: \d, cls: '(st-\w+)' \}", PAGE, re.M)
        self.assertEqual([s for s, _ in stages], ["idea", "script", "render", "watch", "ready", "published"])
        for _, cls in stages:
            if cls != "st-idea":
                self.assertIn(f".{cls} ", CSS)

    def test_publish_dates_count_like_the_upload(self):
        """talePublishDate walks the calendar as upload_dream does; the JS
        weekday list must start on Sunday, as Date.getUTCDay does."""
        body = function_body("talePublishDate")
        self.assertIn("['sunday', 'monday', 'tuesday', 'wednesday', 'thursday', 'friday', 'saturday']", body)
        # Index 0 is the anchor date itself, as in compute_schedule_date.
        self.assertIn("index = n - (sch.anchor_number || 1)", body)
        self.assertIn("if (count === index) return", body)

    def test_the_new_layout_leaves_the_classic_one_alone(self):
        block = CSS[CSS.index("/* ---- The Tales layout (v1.6.0)"):]
        for line in block.splitlines():
            rule = line.split("{")[-2] if line.count("{") > 1 else line.split("{")[0]
            if re.search(r"\.manage-table|\.mf-", rule) and "{" in line:
                self.assertIn("#tale-page", rule, line)


if __name__ == "__main__":
    unittest.main()
