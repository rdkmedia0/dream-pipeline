"""The video player's own controls (v1.5.0) live in web_ui.py's script and
app.css. These catch the ways they can drift apart, or quietly fall back to
what the user found unclear: the browser's controls, a Review mode to
switch on first, a Full screen button outside the bar."""
import re
import unittest
from pathlib import Path

PIPELINE = Path(__file__).resolve().parent.parent / "_pipeline"
CSS = (PIPELINE / "static" / "app.css").read_text(encoding="utf-8")
PAGE = (PIPELINE / "web_ui.py").read_text(encoding="utf-8")
RENDER = (PIPELINE / "generate_dream.py").read_text(encoding="utf-8")


def function_body(name):
    """The text of one top-level JS function in the page, up to the next."""
    start = PAGE.index(f"function {name}(")
    end = PAGE.find("\nfunction ", start + 1)
    return PAGE[start:end]


class PlayerTest(unittest.TestCase):
    def test_the_video_has_no_browser_controls(self):
        """Two sets of controls was the confusion; the tool's bar replaces them."""
        video = re.search(r"state\.playerHtml = `<video ([^>]+)>", PAGE).group(1)
        self.assertNotIn("controls", video)

    def test_one_frame_is_one_frame_of_the_render(self):
        rendered = set(re.findall(r'"fps": (\d+)', RENDER))
        self.assertEqual(rendered, {re.search(r"const PLAYER_FPS = (\d+);", PAGE).group(1)})

    def test_no_review_mode_to_switch_on(self):
        self.assertNotIn("reviewMode", PAGE)
        self.assertNotIn("fs-review-toggle", PAGE)

    def test_full_screen_is_opened_from_the_bar_only(self):
        bar = PAGE[PAGE.index('<div class="pl-bar">'):PAGE.index("// The note box: opened by the bar's Note button")]
        self.assertIn('data-action="pl-full"', bar)
        self.assertEqual(1, PAGE.count('data-action="pl-full"'))
        self.assertNotIn('data-action="fullscreen"', PAGE)

    def test_every_bar_button_has_a_handler(self):
        buttons = set(re.findall(r'data-action="(pl-[a-z-]+)"', PAGE))
        handled = set(re.findall(r"action === '(pl-[a-z-]+)'", PAGE))
        self.assertTrue(buttons)
        self.assertEqual(buttons, handled)

    def test_ids_the_bar_is_synced_through_exist_in_its_markup(self):
        synced = set(re.findall(r"getElementById\('(pl-[a-z]+)'\)", function_body("syncPlayerBar")))
        markup = set(re.findall(r'id="(pl-[a-z]+)"', PAGE))
        self.assertTrue(synced)
        self.assertLessEqual(synced, markup)

    def test_a_slider_that_was_let_go_follows_the_video_again(self):
        """The user (27 December 2026): the knob "doesnt always resume movement
        when playing". It stood still for as long as it had the focus."""
        sync = function_body("syncPlayerBar")
        self.assertNotIn("activeElement", sync)
        self.assertIn("playerHeld !== range", sync)
        self.assertIn("playerHeld !== volume", sync)
        release = function_body("releasePlayerSlider")
        self.assertLess(release.index("playerHeld = null"), release.index("syncPlayerBar()"))
        self.assertIn("['pointerup', 'pointercancel', 'touchend', 'touchcancel', 'blur']) window.addEventListener(e, releasePlayerSlider)", PAGE)

    def test_syncing_the_bar_never_replaces_an_unchanged_icon(self):
        """It runs several times a second during playback. An icon replaced
        between press and release loses the click."""
        self.assertNotIn(".innerHTML", function_body("syncPlayerBar"))
        draw = function_body("setPlayerIcon")
        self.assertLess(draw.index("dataset.icon === html) return"), draw.index("button.innerHTML = html"))

    def test_full_screen_falls_back_to_covering_the_page(self):
        """Refused, or never answered (the desktop app's browser), the
        button must still do something."""
        enter = function_body("enterPlayerFull")
        self.assertIn(".catch(", enter)
        self.assertIn("setTimeout(fallback", enter)
        self.assertIn("coverPageWithPlayer(wrap)", enter)

    def test_back_and_escape_close_the_covering_player(self):
        self.assertIn("history.pushState({ playerFull: true }", function_body("coverPageWithPlayer"))
        self.assertIn("addEventListener('popstate'", PAGE)
        self.assertRegex(PAGE, r"ev\.key === 'Escape' && document\.body\.classList\.contains\('player-is-full'\)\) exitPlayerFull\(\)")

    def test_the_close_button_shows_in_full_screen_only(self):
        """button.pl-btn sets display, so the hiding rule must be at least as specific."""
        self.assertIn("button.pl-btn.pl-close { display: none; }", CSS)
        self.assertIn(".player-fs-wrap:is(:fullscreen, .is-full) button.pl-btn.pl-close { display: inline-flex; }", CSS)

    def test_the_bars_fade_only_where_they_cover_the_picture(self):
        """Full screen stacks them around the picture (1.5.2); only a phone
        on its side lays them over it, and only there may they fade."""
        poke = function_body("pokePlayer")
        self.assertIn("isPlayerFull(w) && playerOverlay.matches && !v.paused && !state.noteOpen", poke)
        query = re.search(r"const playerOverlay = window\.matchMedia\('([^']+)'\)", PAGE).group(1)
        self.assertIn(f"@media {query} {{", CSS)
        self.assertIn(".player-fs-wrap.pl-idle :is(.pl-top, .pl-bar)", CSS[CSS.index(f"@media {query} {{"):])

    def test_full_screen_stacks_the_picture_between_its_bars(self):
        self.assertIn(".player-fs-wrap:is(:fullscreen, .is-full) .pl-top { order: 0;", CSS)
        self.assertIn(".player-fs-wrap:is(:fullscreen, .is-full) .pl-bar { order: 3;", CSS)

    def test_approve_in_full_screen_stays_in_full_screen(self):
        """moveVideo rebuilds the side panel, which ends full screen."""
        self.assertIn("action === 'fs-move') approveInFull();", PAGE)
        approve = function_body("approveInFull")
        self.assertNotIn("moveVideo(", approve)
        self.assertIn("playVideo(next.folder", approve)
        self.assertNotIn('data-action="delete"', PAGE[PAGE.index('<div class="pl-top">'):PAGE.index('<div class="pl-bar">')])

    def test_sound_can_be_muted_and_stays_as_chosen(self):
        """Missing in 1.5.0: the browser's bar had the only volume control."""
        bar = PAGE[PAGE.index('<div class="pl-bar">'):PAGE.index("// The note box: opened by the bar's Note button")]
        self.assertIn('data-action="pl-mute"', bar)
        self.assertIn('id="pl-volume"', bar)
        bind = function_body("bindPlayer")
        self.assertIn("video.muted = state.player.muted", bind)
        self.assertIn("'volumechange'", bind)
        self.assertIn("m: togglePlayerMute", PAGE)

    def test_unmuting_at_zero_volume_is_not_silent(self):
        self.assertIn("if (!state.player.muted && state.player.volume === 0) state.player.volume = 1;",
                      function_body("togglePlayerMute"))

    def test_one_tap_pauses_even_when_the_bars_have_faded(self):
        tap = function_body("onPlayerVideoClick")
        self.assertIn("togglePlayerPlay();", tap)
        self.assertNotIn("return; }", tap.split("togglePlayerPlay")[0].split("playerSwipedAt < 400) return;")[1])

    def test_the_covering_player_is_above_the_page_header(self):
        self.assertIn("body.player-is-full .sidebar { z-index: 61; }", CSS)

    def test_the_bar_fits_a_320_px_phone(self):
        """At 360 px the bar has 294 px; seven 44 px buttons cut off full
        screen (phone check of v1.5.2). They may narrow, Play excepted."""
        m = re.search(r"\.pl-buttons button\.pl-btn \{ flex: 0 1 44px; min-width: (\d+)px; \}", CSS)
        self.assertIsNotNone(m)
        bar_at_320 = 294 - 40  # the bar loses the same 40 px as the screen
        gaps = 5 * 3.2  # 0.2rem between the buttons of each group
        self.assertLessEqual(6 * int(m.group(1)) + 44 + gaps, bar_at_320)
        self.assertIn(".pl-buttons button.pl-btn.pl-play { flex: none; min-width: 44px; }", CSS)

    def test_a_touch_screen_gets_a_volume_slider(self):
        """With no hover the slider could not be opened; a tap only muted."""
        self.assertIn("action === 'pl-mute') { onPlayerSoundButton();", PAGE)
        self.assertIn("if (!playerSoundSlides()) { togglePlayerMute(); return; }", function_body("onPlayerSoundButton"))
        self.assertIn(".pl-sound.pl-sound-open .pl-volume { display: block; }", CSS)
        self.assertIn("v.volume = 0.5; return v.volume === 0.5;", PAGE)

    def test_turning_the_phone_opens_full_screen_and_back_closes_it(self):
        """Sideways the small player's video is about 180 px high."""
        turn = PAGE[PAGE.index("playerOverlay.addEventListener('change'"):]
        turn = turn[:turn.index("});") + 3]
        self.assertIn("playerTouch.matches && wrap && state.playerHtml && !isPlayerFull(wrap)", turn)
        self.assertIn("enterPlayerFull();", turn)
        self.assertIn("else if (state.player.turnedFull)", turn)
        self.assertIn("state.player.turnedFull = false;", function_body("exitPlayerFull"))

    def test_a_note_starts_with_its_moment(self):
        self.assertIn("`At ${fmtPlayerTime(t)} (frame ${playerFrame(t)}): `", function_body("openPlayerNote"))


if __name__ == "__main__":
    unittest.main()
