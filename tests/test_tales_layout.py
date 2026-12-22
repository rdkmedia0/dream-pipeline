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
        self.assertEqual([s for s, _ in stages], ["empty", "idea", "script", "render", "watch", "ready", "published"])
        for _, cls in stages:
            if cls != "st-idea":
                self.assertIn(f".{cls} ", CSS)

    def test_publish_dates_count_like_the_upload(self):
        """scheduleDate (talePublishDate's count, v1.13.0) walks the
        calendar as upload_dream does; the JS weekday list must start on
        Sunday, as Date.getUTCDay does."""
        self.assertIn("scheduleDate(state.schedule, n)", function_body("talePublishDate"))
        body = function_body("scheduleDate")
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


class UploadedTaleTest(unittest.TestCase):
    """An uploaded Tale leads with its YouTube text; the workflow and script
    fold away, and Update YouTube shows only while the sign-in works."""

    def test_youtube_fields_lead_and_the_rest_folds(self):
        self.assertIn("page.classList.toggle('tp-uploaded', uploaded);", PAGE)
        self.assertIn('#tale-page.tp-uploaded .manage-table tbody tr td[data-field="title"] { order: 1; }', CSS)
        self.assertIn("#tale-page.tp-uploaded:not(.tp-show-details) .manage-table tbody tr td.mf-images { display: none; }", CSS)

    def test_update_youtube_only_when_connected_and_asks_first(self):
        start = PAGE.index("function syncYouTubeUpdate()")
        self.assertIn("h.youtube.state === 'ok'", PAGE[start:start + 900])
        start = PAGE.index("async function updateTaleOnYouTube()")
        body = PAGE[start:PAGE.index("\n}", start)]
        self.assertIn("confirmModal(", body)
        self.assertIn("reschedule: false", body)          # never moves the schedule
        self.assertLess(body.index("confirmModal("), body.index("/api/upload/update-metadata"))


class WriteSeveralTest(unittest.TestCase):
    """Several scripts at once: pick ideas, write them with the usual
    confirm, then read them on the review page before rendering."""

    def test_ideas_can_be_picked_and_written_together(self):
        self.assertIn("const pickable = ['render', 'idea'].includes(t.filter);", PAGE)
        self.assertIn("writing ? 'Select'", PAGE)
        self.assertIn("data-tl-idea-remove", PAGE)
        self.assertIn("replace: numbers", PAGE)
        self.assertIn("openRenderReview(t.filter === 'idea' ? writableNumbers() : [...t.pick].sort((a, b) => a - b), t.filter === 'idea')", PAGE)
        start = PAGE.index("async function openRenderReview(numbers, write = false)")
        body = PAGE[start:PAGE.index("\n}", start)]
        self.assertIn("if (write) handleManagePrimaryClick();", body)   # goes through the billing confirm

    def test_select_ticks_one_several_or_all(self):
        # One, several or all: Select starts with none ticked, All ticks
        # every row shown (ideas and empty slots), and each action asks
        # first with the count, so ticking costs nothing by itself.
        self.assertIn("t.pick = t.pick ? null : new Set();", PAGE)
        self.assertIn("const stages = t.filter === 'idea' ? ['idea', 'empty'] : [t.filter];", PAGE)
        self.assertIn("`All ${pickableNumbers().length}`", PAGE)
        self.assertNotIn("WRITE_BATCH", PAGE)

    def test_the_review_page_reloads_its_own_tales(self):
        self.assertIn("reviewing ? (state.tales.reviewNumbers || []).join(',')", PAGE)

    def test_ideas_due_soon_need_you(self):
        self.assertIn("group: 'write'", PAGE)


class WorkflowBoxTest(unittest.TestCase):
    """The Workflow box opens on the Tale's saved type and is laid out to
    the size of the boxes around it, not Manage's tall stacked form."""

    def test_tabs_open_on_the_saved_type(self):
        start = PAGE.index("function manageSlotsHtml(row, type)")
        body = PAGE[start:PAGE.index("\n}", start)]
        self.assertIn('aria-checked="${value === type}"', body)
        self.assertIn("const type = workflowToType(row.workflow);", PAGE)

    def test_pictures_are_laid_out_compactly(self):
        self.assertIn('<div class="mf-wf-body mf-wf-${type}">', PAGE)
        self.assertIn("#tale-page .mf-wf-fml { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr))", CSS)
        # v1.13.13: each picture fills its column; on a phone the three
        # stay in one row and one frame's settings show below them.
        self.assertIn("#tale-page .mf-wf-body .mf-pic { width: 100%; }", CSS)


class RenderingFromTalesTest(unittest.TestCase):
    def test_a_tale_to_render_opens_with_its_text_showing(self):
        # The script is read before Render: folded only elsewhere.
        self.assertIn("t.details = taleStage(row) === 'render'", function_body("openTale"))

    def test_several_tales_render_through_manages_own_button(self):
        review = function_body("openRenderReview")
        self.assertIn("state.manageRows = rows", review)
        self.assertIn("renderManageTable()", review)
        self.assertIn("leaveTaleOk()", review)
        # Every row on the page is checked for unsaved edits, not just the first.
        self.assertIn("(state.manageRows || []).filter(", function_body("leaveTaleOk"))

    def test_the_filter_chips_wrap_rather_than_hide(self):
        rule = re.search(r"^\.tl-filters \{[^}]*\}", CSS, re.M).group(0)
        self.assertIn("flex-wrap: wrap", rule)
        self.assertNotIn("overflow-x", rule)

    def test_older_uploads_are_fetched_for_the_uploaded_filter(self):
        self.assertIn("loadOlderTales();", function_body("renderTalesView"))
        self.assertIn("numbers=1-${from - 1}", function_body("loadOlderTales"))

    def test_workflow_tabs_set_the_rows_own_type(self):
        # The tabs are only a face on Manage's .mf-type select: saving, the
        # unsaved-changes check and Render all read that select.
        tabs = function_body("manageSlotsHtml")
        self.assertIn("state.view === 'tales' && inNewShell()", tabs)
        self.assertIn("return manageSlotsInnerHtml(row, type)", tabs)   # classic Manage unchanged
        self.assertIn("row.uploaded", tabs)
        start = PAGE.index("const tab = ev.target.closest('#tale-page [data-wf]')")
        handler = PAGE[start:start + 500]
        self.assertIn("querySelector('.mf-type')", handler)
        self.assertIn("dispatchEvent(new Event('change', { bubbles: true }))", handler)


    def test_a_tale_page_reads_idea_prompts_then_youtube(self):
        order = {m.group(1): int(m.group(2)) for m in re.finditer(
            r'#tale-page td\[data-field="(\w+)"\] \{ order: (\d+); \}', CSS)}
        group = int(re.search(r"td\.tp-group-head \{ order: (\d+);", CSS).group(1))
        self.assertLess(order["premise"], order["positive_prompt"])
        self.assertEqual(order["negative_prompt"], order["positive_prompt"] + 1)   # the two prompts together
        self.assertLess(order["negative_prompt"], group)
        self.assertTrue(group < order["title"] < order["description"] < order["tags"])
        self.assertIn('class="tp-group-head"', PAGE)
        self.assertIn('class="tp-idea"', function_body("taleHeadHtml"))

    def test_ai_direction_shows_only_when_something_is_written(self):
        self.assertIn('#tale-page .manage-table tbody tr td[data-field="note"] { display: none; }', CSS)
        self.assertIn('#tale-page:has(#manage-run-video-btn[data-mode="generate"]) .manage-table tbody tr td[data-field="note"] { display: block; }', CSS)




class ProjectTabTest(unittest.TestCase):
    """Tales is the project's tab in every view: its icon is the project's
    initials, and Tales again on its own list opens the project list."""

    def test_the_tales_tab_carries_the_project(self):
        body = function_body("renderMainNav")
        self.assertIn('<span class="nav-project" aria-hidden="true">${esc(projectInitials(state.project))}</span>', body)
        self.assertNotIn('nav-mark', PAGE)          # no second project square on the rail
        self.assertNotIn('.nav-mark', CSS)
        self.assertIn('.nav-project {', CSS)

    def test_tales_again_opens_the_projects(self):
        self.assertIn("if (key === 'tales' && state.view === 'tales' && document.body.dataset.pane !== 'panel'\n"
                      "      && !(phoneLayout.matches && state.tales && state.tales.open)) { toggleProjectSwitcher(btn); return; }", PAGE)
        self.assertIn('data-more="switch" data-switch-to=', PAGE)
        self.assertIn("await selectProject(to);", PAGE)

    def test_more_switches_too(self):
        # More > Switch project opens the same one-tap list, not the Projects page.
        self.assertIn("${item('projects', 'Switch project', esc(state.project))}", PAGE)
        self.assertIn("if (action === 'projects') { toggleProjectSwitcher(document.querySelector('[data-nav=\"more\"]')); return; }", PAGE)
        body = function_body("toggleProjectSwitcher")
        self.assertIn('data-more="manage-projects"', body)
        self.assertIn("if (!phoneLayout.matches) {", body)   # the phone sheet's place comes from app.css
        self.assertIn("if (action === 'manage-projects') { document.body.classList.remove('chat-open'); goToProjectList(); return; }", PAGE)


if __name__ == "__main__":
    unittest.main()
